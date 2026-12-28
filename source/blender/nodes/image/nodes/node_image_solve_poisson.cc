/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>
#include <memory>
#include <vector>

#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"

#include "BLT_translation.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "NOD_menu_value.hh"
#include "RNA_types.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_solve_poisson_cc {

enum class SolverMethod : int {
  Multigrid = 0,
  JacobiSOR = 1,
};

static const EnumPropertyItem method_items[] = {
    {int(SolverMethod::Multigrid),
     "MULTIGRID",
     0,
     N_("Multigrid V-Cycle"),
     N_("Hierarchical multigrid V-cycle solver for fast global convergence")},
    {int(SolverMethod::JacobiSOR),
     "JACOBI_SOR",
     0,
     N_("Jacobi-SOR"),
     N_("Red-Black Successive Over-Relaxation iterative solver")},
};

static void node_declare(NodeDeclarationBuilder &b)
{

  b.add_input<decl::Color>("RHS"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 0.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Right-hand side field f of the Poisson equation laplacian(u) = f");
  b.add_output<decl::Color>("Result"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Solved scalar or color field u");

  b.add_input<decl::Color>("Boundary Value"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Dirichlet boundary values enforced where Boundary Mask > 0.5");
  b.add_input<decl::Float>("Boundary Mask"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .structure_type(StructureType::Dynamic)
      .description("Mask (> 0.5 fixes pixels to Boundary Value; <= 0.5 solved freely)");
  b.add_input<decl::Menu>("Method"_ustr)
      .default_value(SolverMethod::Multigrid)
      .static_items(method_items)
      .structure_type(StructureType::Single)
      .description("Poisson solver algorithm");
  b.add_input<decl::Int>("Iterations"_ustr)
      .default_value(32)
      .min(1)
      .max(512)
      .structure_type(StructureType::Single)
      .description("Number of solver iterations (or smoothing budget for Multigrid V-cycles)");
  b.add_input<decl::Float>("Step Size"_ustr)
      .default_value(1.0f)
      .min(0.001f)
      .max(1000.0f)
      .structure_type(StructureType::Single)
      .description("Grid spacing h in discrete Laplacian (u_neighbors - 4u) / h^2 = RHS");
}

using namespace blender::compositor;

class SolvePoissonOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &rhs = this->get_input("RHS"_ustr);
    const Result &bval = this->get_input("Boundary Value"_ustr);
    const Result &bmask = this->get_input("Boundary Mask"_ustr);
    if (!rhs.is_single_value()) {
      return rhs.domain();
    }
    if (!bval.is_single_value()) {
      return bval.domain();
    }
    if (!bmask.is_single_value()) {
      return bmask.domain();
    }
    return this->context().get_compositing_domain();
  }

  static void gpu_barrier()
  {
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH |
                       GPU_BARRIER_TEXTURE_UPDATE);
  }

  Result make_single_gpu_color(const float4 &val)
  {
    Result r = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    r.allocate_texture(Domain(int2(1)));
    GPU_texture_clear(r, GPU_DATA_FLOAT, &val);
    return r;
  }

  Result make_single_gpu_float(const float val)
  {
    Result r = this->context().create_result(ResultType::Float, ResultPrecision::Full);
    r.allocate_texture(Domain(int2(1)));
    GPU_texture_clear(r, GPU_DATA_FLOAT, &val);
    return r;
  }

  void dispatch_pass(gpu::Shader *shader,
                     const int2 domain_size,
                     const int2 aux_size,
                     const int pass_mode,
                     const int rb_phase,
                     const float omega,
                     const float h2,
                     const Result &u_in,
                     const Result &rhs_in,
                     const Result &bval_in,
                     const Result &bmask_in,
                     Result &out)
  {
    GPU_shader_bind(shader);
    GPU_shader_uniform_2iv(shader, "domain_size", domain_size);
    GPU_shader_uniform_2iv(shader, "aux_size", aux_size);
    GPU_shader_uniform_1i(shader, "pass_mode", pass_mode);
    GPU_shader_uniform_1i(shader, "rb_phase", rb_phase);
    GPU_shader_uniform_1f(shader, "omega", omega);
    GPU_shader_uniform_1f(shader, "h2", h2);

    u_in.bind_as_texture(shader, "u_tx");
    rhs_in.bind_as_texture(shader, "rhs_tx");
    bval_in.bind_as_texture(shader, "bval_tx");
    bmask_in.bind_as_texture(shader, "bmask_tx");
    out.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain_size);

    u_in.unbind_as_texture();
    rhs_in.unbind_as_texture();
    bval_in.unbind_as_texture();
    bmask_in.unbind_as_texture();
    out.unbind_as_image();
    GPU_shader_unbind();
    gpu_barrier();
  }

  void run_rb_sor(gpu::Shader *shader,
                  Result *&u_a,
                  Result *&u_b,
                  const Result &rhs_in,
                  const Result &bval_in,
                  const Result &bmask_in,
                  const int2 size,
                  const float h2,
                  const int steps,
                  const float omega)
  {
    for (int i = 0; i < steps; i++) {
      this->dispatch_pass(
          shader, size, size, 1, 1, omega, h2, *u_a, rhs_in, bval_in, bmask_in, *u_b);
      this->dispatch_pass(
          shader, size, size, 1, 2, omega, h2, *u_b, rhs_in, bval_in, bmask_in, *u_a);
    }
  }

  void execute() override
  {
    Result &output = this->get_result("Result"_ustr);
    if (!this->is_result_needed("Result"_ustr)) {
      return;
    }

    const Result &rhs = this->get_input("RHS"_ustr);
    const Result &bval = this->get_input("Boundary Value"_ustr);
    const Result &bmask = this->get_input("Boundary Mask"_ustr);

    if (rhs.is_single_value() && bval.is_single_value() && bmask.is_single_value()) {
      const float m = bmask.get_single_value_default<float>();
      output.allocate_single_value();
      if (m > 0.5f) {
        output.set_single_value(bval.get_single_value_default<Color>());
      }
      else {
        output.set_single_value(Color(0.0f, 0.0f, 0.0f, 1.0f));
      }
      return;
    }

    if (this->context().use_gpu() &&
        GPU_shader_create_info_get("compositor_solve_poisson") != nullptr)
    {
      gpu::Shader *shader = this->context().get_shader("compositor_solve_poisson",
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

    const Result &rhs_in = this->get_input("RHS"_ustr);
    const Result &bval_in = this->get_input("Boundary Value"_ustr);
    const Result &bmask_in = this->get_input("Boundary Mask"_ustr);

    const SolverMethod method = SolverMethod(
        this->get_input("Method"_ustr).get_single_value_default<MenuValue>().value);
    const int iterations = math::clamp(
        this->get_input("Iterations"_ustr).get_single_value_default<int>(), 1, 512);
    const float step_size = math::max(
        this->get_input("Step Size"_ustr).get_single_value_default<float>(), 1e-3f);
    const float h2 = step_size * step_size;

    Result dummy_rhs = rhs_in.is_single_value() ?
                           this->make_single_gpu_color(
                               float4(rhs_in.get_single_value_default<Color>())) :
                           this->context().create_result(ResultType::Color, ResultPrecision::Full);
    Result dummy_bval = bval_in.is_single_value() ?
                            this->make_single_gpu_color(
                                float4(bval_in.get_single_value_default<Color>())) :
                            this->context().create_result(ResultType::Color, ResultPrecision::Full);
    Result dummy_bmask = bmask_in.is_single_value() ?
                             this->make_single_gpu_float(
                                 bmask_in.get_single_value_default<float>()) :
                             this->context().create_result(ResultType::Float,
                                                           ResultPrecision::Full);
    Result zero_color = this->make_single_gpu_color(float4(0.0f));

    const Result *rhs_tex = rhs_in.is_single_value() ? &dummy_rhs : &rhs_in;
    const Result *bval_tex = bval_in.is_single_value() ? &dummy_bval : &bval_in;
    const Result *bmask_tex = bmask_in.is_single_value() ? &dummy_bmask : &bmask_in;

    Result u_buf0 = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    Result u_buf1 = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    u_buf0.allocate_texture(domain);
    u_buf1.allocate_texture(domain);
    Result *u_a = &u_buf0;
    Result *u_b = &u_buf1;

    /* Pass 0: initialize u_a from boundary values. */
    this->dispatch_pass(
        shader, size, size, 0, 0, 1.0f, h2, zero_color, *rhs_tex, *bval_tex, *bmask_tex, *u_a);

    if (method == SolverMethod::JacobiSOR) {
      this->run_rb_sor(
          shader, u_a, u_b, *rhs_tex, *bval_tex, *bmask_tex, size, h2, iterations, 1.6f);
    }
    else {
      /* Build multigrid hierarchy down to <= 8x8. */
      struct MGLevel {
        int2 size;
        float h2;
        Result u_buf0;
        Result u_buf1;
        Result rhs;
        Result mask;
        Result *u;
        Result *u_tmp;

        MGLevel(Context &ctx, const int2 sz, const float h2_val)
            : size(sz),
              h2(h2_val),
              u_buf0(ctx.create_result(ResultType::Color, ResultPrecision::Full)),
              u_buf1(ctx.create_result(ResultType::Color, ResultPrecision::Full)),
              rhs(ctx.create_result(ResultType::Color, ResultPrecision::Full)),
              mask(ctx.create_result(ResultType::Color, ResultPrecision::Full)),
              u(&u_buf0),
              u_tmp(&u_buf1)
        {
          const Domain d(sz);
          u_buf0.allocate_texture(d);
          u_buf1.allocate_texture(d);
          rhs.allocate_texture(d);
          mask.allocate_texture(d);
        }

        void release()
        {
          u_buf0.reset();
          u_buf1.reset();
          rhs.reset();
          mask.reset();
        }
      };

      std::vector<std::unique_ptr<MGLevel>> levels;
      int2 cur_size = size;
      float cur_h2 = h2;
      while (math::min(cur_size.x, cur_size.y) >= 16 && levels.size() < 8) {
        int2 next_size(math::max(cur_size.x / 2, 1), math::max(cur_size.y / 2, 1));
        cur_h2 *= 4.0f;
        levels.push_back(std::make_unique<MGLevel>(this->context(), next_size, cur_h2));
        cur_size = next_size;
      }

      /* Restrict boundary mask once across hierarchy. */
      for (size_t l = 0; l < levels.size(); l++) {
        const Result &src_mask = (l == 0) ? *bmask_tex : levels[l - 1]->mask;
        const int2 src_sz = (l == 0) ? size : levels[l - 1]->size;
        this->dispatch_pass(shader,
                            levels[l]->size,
                            src_sz,
                            3,
                            1,
                            1.0f,
                            levels[l]->h2,
                            src_mask,
                            zero_color,
                            zero_color,
                            zero_color,
                            levels[l]->mask);
      }

      Result fine_res = this->context().create_result(ResultType::Color, ResultPrecision::Full);
      fine_res.allocate_texture(domain);

      const int num_cycles = math::clamp(iterations / 4, 1, 24);
      const int pre_smooth = 3;
      const int post_smooth = 3;

      for (int c = 0; c < num_cycles; c++) {
        /* Pre-smooth finest level. */
        this->run_rb_sor(
            shader, u_a, u_b, *rhs_tex, *bval_tex, *bmask_tex, size, h2, pre_smooth, 1.4f);

        if (!levels.empty()) {
          /* Fine residual -> restrict to level 0. */
          this->dispatch_pass(
              shader, size, size, 2, 0, 1.0f, h2, *u_a, *rhs_tex, *bval_tex, *bmask_tex, fine_res);
          this->dispatch_pass(shader,
                              levels[0]->size,
                              size,
                              3,
                              0,
                              1.0f,
                              levels[0]->h2,
                              fine_res,
                              zero_color,
                              zero_color,
                              zero_color,
                              levels[0]->rhs);

          /* Downward sweep. */
          for (size_t l = 0; l < levels.size(); l++) {
            MGLevel &lvl = *levels[l];
            /* Zero initial guess for error equation. */
            this->dispatch_pass(shader,
                                lvl.size,
                                lvl.size,
                                0,
                                0,
                                1.0f,
                                lvl.h2,
                                zero_color,
                                lvl.rhs,
                                zero_color,
                                lvl.mask,
                                *lvl.u);
            const int s_iters = (l + 1 == levels.size()) ? 16 : pre_smooth;
            this->run_rb_sor(shader,
                             lvl.u,
                             lvl.u_tmp,
                             lvl.rhs,
                             zero_color,
                             lvl.mask,
                             lvl.size,
                             lvl.h2,
                             s_iters,
                             1.4f);

            if (l + 1 < levels.size()) {
              /* Residual into lvl.u_tmp, restrict to levels[l + 1]->rhs. */
              this->dispatch_pass(shader,
                                  lvl.size,
                                  lvl.size,
                                  2,
                                  0,
                                  1.0f,
                                  lvl.h2,
                                  *lvl.u,
                                  lvl.rhs,
                                  zero_color,
                                  lvl.mask,
                                  *lvl.u_tmp);
              this->dispatch_pass(shader,
                                  levels[l + 1]->size,
                                  lvl.size,
                                  3,
                                  0,
                                  1.0f,
                                  levels[l + 1]->h2,
                                  *lvl.u_tmp,
                                  zero_color,
                                  zero_color,
                                  zero_color,
                                  levels[l + 1]->rhs);
            }
          }

          /* Upward sweep. */
          for (int l = int(levels.size()) - 2; l >= 0; l--) {
            MGLevel &lvl = *levels[l];
            MGLevel &coarse = *levels[l + 1];
            this->dispatch_pass(shader,
                                lvl.size,
                                coarse.size,
                                4,
                                0,
                                1.0f,
                                lvl.h2,
                                *lvl.u,
                                *coarse.u,
                                zero_color,
                                lvl.mask,
                                *lvl.u_tmp);
            std::swap(lvl.u, lvl.u_tmp);
            this->run_rb_sor(shader,
                             lvl.u,
                             lvl.u_tmp,
                             lvl.rhs,
                             zero_color,
                             lvl.mask,
                             lvl.size,
                             lvl.h2,
                             post_smooth,
                             1.4f);
          }

          /* Prolongate level 0 correction to finest grid. */
          this->dispatch_pass(shader,
                              size,
                              levels[0]->size,
                              4,
                              0,
                              1.0f,
                              h2,
                              *u_a,
                              *levels[0]->u,
                              *bval_tex,
                              *bmask_tex,
                              *u_b);
          std::swap(u_a, u_b);
        }

        /* Post-smooth finest level. */
        this->run_rb_sor(
            shader, u_a, u_b, *rhs_tex, *bval_tex, *bmask_tex, size, h2, post_smooth, 1.4f);
      }

      fine_res.reset();
      for (std::unique_ptr<MGLevel> &lvl : levels) {
        lvl->release();
      }
    }

    Result &output = this->get_result("Result"_ustr);
    output.share_data(*u_a);
    u_buf0.reset();
    u_buf1.reset();
    zero_color.reset();
    if (rhs_in.is_single_value()) {
      dummy_rhs.reset();
    }
    if (bval_in.is_single_value()) {
      dummy_bval.reset();
    }
    if (bmask_in.is_single_value()) {
      dummy_bmask.reset();
    }
  }

  void execute_cpu()
  {
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    const int count = size.x * size.y;

    const Result &rhs = this->get_input("RHS"_ustr);
    const Result &bval = this->get_input("Boundary Value"_ustr);
    const Result &bmask = this->get_input("Boundary Mask"_ustr);
    const int iterations = math::clamp(
        this->get_input("Iterations"_ustr).get_single_value_default<int>(), 1, 512);
    const float step_size = math::max(
        this->get_input("Step Size"_ustr).get_single_value_default<float>(), 1e-3f);
    const float h2 = step_size * step_size;

    std::vector<float4> u(count, float4(0.0f, 0.0f, 0.0f, 1.0f));
    std::vector<float4> rhs_buf(count);
    std::vector<float4> bval_buf(count);
    std::vector<uint8_t> fixed(count, 0);

    for (int y = 0; y < size.y; y++) {
      for (int x = 0; x < size.x; x++) {
        const int idx = y * size.x + x;
        const int2 p(x, y);
        rhs_buf[idx] = float4(rhs.load_pixel_extended<Color>(p));
        bval_buf[idx] = float4(bval.load_pixel_extended<Color>(p));
        const float m = bmask.load_pixel_extended<float>(p);
        if (m > 0.5f) {
          fixed[idx] = 1;
          u[idx] = bval_buf[idx];
        }
      }
    }

    const float omega = 1.5f;
    for (int it = 0; it < iterations; it++) {
      for (int color = 0; color < 2; color++) {
        for (int y = 0; y < size.y; y++) {
          for (int x = (y + color) & 1; x < size.x; x += 2) {
            const int idx = y * size.x + x;
            if (fixed[idx]) {
              continue;
            }
            const int xl = math::max(x - 1, 0);
            const int xr = math::min(x + 1, size.x - 1);
            const int yd = math::max(y - 1, 0);
            const int yu = math::min(y + 1, size.y - 1);
            const float4 u_new = 0.25f * (u[y * size.x + xl] + u[y * size.x + xr] +
                                          u[yd * size.x + x] + u[yu * size.x + x] -
                                          h2 * rhs_buf[idx]);
            u[idx] = math::interpolate(u[idx], u_new, omega);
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
  return new SolvePoissonOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeSolvePoisson"_ustr);
  ntype.ui_name = "Solve Poisson";
  ntype.ui_description =
      "Solve the 2D Poisson equation laplacian(u) = RHS with Dirichlet boundary conditions on GPU";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_solve_poisson_cc
