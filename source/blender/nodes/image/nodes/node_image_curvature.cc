/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>

#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"

#include "BLT_translation.hh"

#include "GPU_shader.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "NOD_menu_value.hh"
#include "RNA_types.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_curvature_cc {

enum class CurvatureMethod : int {
  Mean = 0,
  Gaussian = 1,
  Laplacian = 2,
};

static const EnumPropertyItem method_items[] = {
    {int(CurvatureMethod::Mean),
     "MEAN",
     0,
     N_("Mean"),
     N_("Mean surface curvature (positive on ridges/peaks, negative in valleys)")},
    {int(CurvatureMethod::Gaussian),
     "GAUSSIAN",
     0,
     N_("Gaussian"),
     N_("Gaussian surface curvature (positive on domes/bowls, negative on saddles)")},
    {int(CurvatureMethod::Laplacian),
     "LAPLACIAN",
     0,
     N_("Laplacian"),
     N_("Second-order Laplacian curvature approximation")},
};

static void node_declare(NodeDeclarationBuilder &b)
{

  b.add_input<decl::Float>("Height"_ustr)
      .default_value(0.5f)
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Input heightfield");
  b.add_output<decl::Float>("Curvature"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Signed surface curvature");
  b.add_output<decl::Float>("Convexity"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Positive (convex ridge/peak) curvature component");
  b.add_output<decl::Float>("Concavity"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Negative (concave valley/crevice) curvature magnitude");

  b.add_input<decl::Float>("Scale"_ustr)
      .default_value(10.0f)
      .min(0.0f)
      .max(1000.0f)
      .structure_type(StructureType::Single)
      .description("Height scale multiplier");
  b.add_input<decl::Float>("Radius"_ustr)
      .default_value(1.0f)
      .min(0.5f)
      .max(32.0f)
      .structure_type(StructureType::Single)
      .description("Sampling radius in pixels for derivative estimation");
  b.add_input<decl::Menu>("Method"_ustr)
      .default_value(CurvatureMethod::Mean)
      .static_items(method_items)
      .structure_type(StructureType::Single)
      .description("Curvature formulation");
}

using namespace blender::compositor;

class CurvatureOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &h = this->get_input("Height"_ustr);
    if (!h.is_single_value()) {
      return h.domain();
    }
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    Result &curv_out = this->get_result("Curvature"_ustr);
    Result &conv_out = this->get_result("Convexity"_ustr);
    Result &conc_out = this->get_result("Concavity"_ustr);
    if (!this->is_result_needed("Curvature"_ustr) && !this->is_result_needed("Convexity"_ustr) && !this->is_result_needed("Concavity"_ustr)) {
      return;
    }

    const Result &h = this->get_input("Height"_ustr);
    if (h.is_single_value()) {
      if (this->is_result_needed("Curvature"_ustr)) {
        curv_out.allocate_single_value();
        curv_out.set_single_value(0.0f);
      }
      if (this->is_result_needed("Convexity"_ustr)) {
        conv_out.allocate_single_value();
        conv_out.set_single_value(0.0f);
      }
      if (this->is_result_needed("Concavity"_ustr)) {
        conc_out.allocate_single_value();
        conc_out.set_single_value(0.0f);
      }
      return;
    }

    if (this->context().use_gpu() &&
        GPU_shader_create_info_get("compositor_curvature") != nullptr)
    {
      gpu::Shader *shader = this->context().get_shader("compositor_curvature");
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

    const Result &h_in = this->get_input("Height"_ustr);
    const float scale = math::max(
        this->get_input("Scale"_ustr).get_single_value_default<float>(), 0.0f);
    const float radius = math::clamp(
        this->get_input("Radius"_ustr).get_single_value_default<float>(), 0.5f, 32.0f);
    const int method = this->get_input("Method"_ustr).get_single_value_default<MenuValue>().value;

    Result &curv_out = this->get_result("Curvature"_ustr);
    Result &conv_out = this->get_result("Convexity"_ustr);
    Result &conc_out = this->get_result("Concavity"_ustr);

    Result dummy = this->context().create_result(ResultType::Float);
    const bool need_dummy = !this->is_result_needed("Curvature"_ustr) || !this->is_result_needed("Convexity"_ustr) ||
                            !this->is_result_needed("Concavity"_ustr);
    if (need_dummy) {
      dummy.allocate_texture(Domain(int2(1)));
    }

    int write_mask = 0;
    if (this->is_result_needed("Curvature"_ustr)) {
      curv_out.allocate_texture(domain);
      write_mask |= 1;
    }
    if (this->is_result_needed("Convexity"_ustr)) {
      conv_out.allocate_texture(domain);
      write_mask |= 2;
    }
    if (this->is_result_needed("Concavity"_ustr)) {
      conc_out.allocate_texture(domain);
      write_mask |= 4;
    }

    GPU_shader_bind(shader);
    GPU_shader_uniform_2iv(shader, "domain_size", size);
    GPU_shader_uniform_1i(shader, "method", method);
    GPU_shader_uniform_1i(shader, "write_mask", write_mask);
    GPU_shader_uniform_1f(shader, "scale", scale);
    GPU_shader_uniform_1f(shader, "radius", radius);

    h_in.bind_as_texture(shader, "height_tx");
    Result &curv_dst = this->is_result_needed("Curvature"_ustr) ? curv_out : dummy;
    Result &conv_dst = this->is_result_needed("Convexity"_ustr) ? conv_out : dummy;
    Result &conc_dst = this->is_result_needed("Concavity"_ustr) ? conc_out : dummy;
    curv_dst.bind_as_image(shader, "curvature_img");
    conv_dst.bind_as_image(shader, "convexity_img");
    conc_dst.bind_as_image(shader, "concavity_img");

    compute_dispatch_threads_at_least(shader, size);

    h_in.unbind_as_texture();
    curv_dst.unbind_as_image();
    conv_dst.unbind_as_image();
    conc_dst.unbind_as_image();
    GPU_shader_unbind();

    if (need_dummy) {
      dummy.reset();
    }
  }

  void execute_cpu()
  {
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    const Result &h_in = this->get_input("Height"_ustr);
    const float scale = math::max(
        this->get_input("Scale"_ustr).get_single_value_default<float>(), 0.0f);
    const float r = math::clamp(
        this->get_input("Radius"_ustr).get_single_value_default<float>(), 0.5f, 32.0f);
    const int method = this->get_input("Method"_ustr).get_single_value_default<MenuValue>().value;

    Result &curv_out = this->get_result("Curvature"_ustr);
    Result &conv_out = this->get_result("Convexity"_ustr);
    Result &conc_out = this->get_result("Concavity"_ustr);
    if (this->is_result_needed("Curvature"_ustr)) {
      curv_out.allocate_texture(domain);
    }
    if (this->is_result_needed("Convexity"_ustr)) {
      conv_out.allocate_texture(domain);
    }
    if (this->is_result_needed("Concavity"_ustr)) {
      conc_out.allocate_texture(domain);
    }

    auto sample_h = [&](const float x, const float y) -> float {
      const float cx = math::clamp(x, 0.0f, float(size.x - 1));
      const float cy = math::clamp(y, 0.0f, float(size.y - 1));
      const int x0 = int(std::floor(cx));
      const int y0 = int(std::floor(cy));
      const int x1 = math::min(x0 + 1, size.x - 1);
      const int y1 = math::min(y0 + 1, size.y - 1);
      const float fx = cx - float(x0);
      const float fy = cy - float(y0);
      const float h00 = h_in.load_pixel<float>(int2(x0, y0));
      const float h10 = h_in.load_pixel<float>(int2(x1, y0));
      const float h01 = h_in.load_pixel<float>(int2(x0, y1));
      const float h11 = h_in.load_pixel<float>(int2(x1, y1));
      return math::interpolate(math::interpolate(h00, h10, fx),
                               math::interpolate(h01, h11, fx),
                               fy) *
             scale;
    };

    const float inv_2r = 0.5f / r;
    const float inv_r2 = 1.0f / (r * r);

    parallel_for(size, [&](const int2 p) {
      const float fx = float(p.x);
      const float fy = float(p.y);
      const float hc = sample_h(fx, fy);
      const float hl = sample_h(fx - r, fy);
      const float hr = sample_h(fx + r, fy);
      const float hd = sample_h(fx, fy - r);
      const float hu = sample_h(fx, fy + r);
      const float h_ld = sample_h(fx - r, fy - r);
      const float h_rd = sample_h(fx + r, fy - r);
      const float h_lu = sample_h(fx - r, fy + r);
      const float h_ru = sample_h(fx + r, fy + r);

      const float hx = (hr - hl) * inv_2r;
      const float hy = (hu - hd) * inv_2r;
      const float hxx = (hr - 2.0f * hc + hl) * inv_r2;
      const float hyy = (hu - 2.0f * hc + hd) * inv_r2;
      const float hxy = (h_ru - h_lu - h_rd + h_ld) * (0.25f * inv_r2);

      float curv = 0.0f;
      if (method == 0) {
        const float denom = std::pow(1.0f + hx * hx + hy * hy, 1.5f);
        const float num = (1.0f + hy * hy) * hxx - 2.0f * hx * hy * hxy + (1.0f + hx * hx) * hyy;
        curv = -0.5f * num / math::max(denom, 1e-6f);
      }
      else if (method == 1) {
        const float denom = 1.0f + hx * hx + hy * hy;
        curv = (hxx * hyy - hxy * hxy) / math::max(denom * denom, 1e-6f);
      }
      else {
        curv = -(hxx + hyy);
      }

      if (this->is_result_needed("Curvature"_ustr)) {
        curv_out.store_pixel(p, curv);
      }
      if (this->is_result_needed("Convexity"_ustr)) {
        conv_out.store_pixel(p, math::max(curv, 0.0f));
      }
      if (this->is_result_needed("Concavity"_ustr)) {
        conc_out.store_pixel(p, math::max(-curv, 0.0f));
      }
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new CurvatureOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeCurvature"_ustr);
  ntype.ui_name = "Curvature";
  ntype.ui_description =
      "Compute Mean, Gaussian, or Laplacian curvature, convexity, and concavity from a height map";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_curvature_cc
