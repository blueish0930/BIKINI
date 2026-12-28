/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>

#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"

#include "GPU_shader.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_height_to_ao_cc {

static void node_declare(NodeDeclarationBuilder &b)
{

  b.add_input<decl::Float>("Height"_ustr)
      .default_value(0.5f)
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Input heightfield");
  b.add_output<decl::Float>("AO"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Horizon-based ambient occlusion factor (1 = unoccluded, 0 = occluded)");

  b.add_input<decl::Float>("Height Scale"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("Vertical height scale in image-space units (1.0 = full image width)");
  b.add_input<decl::Float>("Radius"_ustr)
      .default_value(0.2f)
      .min(0.005f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .structure_type(StructureType::Single)
      .description("Horizon search radius as a fraction of image size");
  b.add_input<decl::Int>("Directions"_ustr)
      .default_value(20)
      .min(4)
      .max(64)
      .structure_type(StructureType::Single)
      .description("Number of azimuthal horizon ray directions");
  b.add_input<decl::Int>("Steps"_ustr)
      .default_value(32)
      .min(2)
      .max(128)
      .structure_type(StructureType::Single)
      .description("Raymarch steps per direction");
  b.add_input<decl::Float>("Bias"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .structure_type(StructureType::Single)
      .description("Minimum horizon slope threshold to ignore shallow slopes");
}

using namespace blender::compositor;

class HeightToAOOperation : public NodeOperation {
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
    Result &output = this->get_result("AO"_ustr);
    if (!this->is_result_needed("AO"_ustr)) {
      return;
    }

    const Result &h = this->get_input("Height"_ustr);
    if (h.is_single_value()) {
      output.allocate_single_value();
      output.set_single_value(1.0f);
      return;
    }

    if (this->context().use_gpu() &&
        GPU_shader_create_info_get("compositor_height_to_ao") != nullptr)
    {
      gpu::Shader *shader = this->context().get_shader("compositor_height_to_ao");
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
    const float height_scale = math::max(
        this->get_input("Height Scale"_ustr).get_single_value_default<float>(), 0.0f);
    const float radius = math::clamp(
        this->get_input("Radius"_ustr).get_single_value_default<float>(), 0.005f, 1.0f);
    const int directions = math::clamp(
        this->get_input("Directions"_ustr).get_single_value_default<int>(), 4, 64);
    const int steps = math::clamp(
        this->get_input("Steps"_ustr).get_single_value_default<int>(), 2, 128);
    const float bias = math::clamp(
        this->get_input("Bias"_ustr).get_single_value_default<float>(), 0.0f, 1.0f);

    Result &output = this->get_result("AO"_ustr);
    output.allocate_texture(domain);

    GPU_shader_bind(shader);
    GPU_shader_uniform_2iv(shader, "domain_size", size);
    GPU_shader_uniform_1f(shader, "height_scale", height_scale);
    GPU_shader_uniform_1f(shader, "radius", radius);
    GPU_shader_uniform_1i(shader, "directions", directions);
    GPU_shader_uniform_1i(shader, "steps", steps);
    GPU_shader_uniform_1f(shader, "bias", bias);

    h_in.bind_as_texture(shader, "height_tx");
    output.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, size);

    h_in.unbind_as_texture();
    output.unbind_as_image();
    GPU_shader_unbind();
  }

  void execute_cpu()
  {
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    const Result &h_in = this->get_input("Height"_ustr);
    const float height_scale = math::max(
        this->get_input("Height Scale"_ustr).get_single_value_default<float>(), 0.0f);
    const float radius = math::clamp(
        this->get_input("Radius"_ustr).get_single_value_default<float>(), 0.005f, 1.0f);
    const int directions = math::clamp(
        this->get_input("Directions"_ustr).get_single_value_default<int>(), 4, 64);
    const int steps = math::clamp(
        this->get_input("Steps"_ustr).get_single_value_default<int>(), 2, 128);
    const float bias = math::clamp(
        this->get_input("Bias"_ustr).get_single_value_default<float>(), 0.0f, 1.0f);

    Result &output = this->get_result("AO"_ustr);
    output.allocate_texture(domain);

    const float scale_px = float(math::max(size.x, size.y));
    const float rad_px = math::max(radius * scale_px, 1.0f);
    const float step_px = rad_px / float(steps);
    constexpr float two_pi = 6.28318530718f;
    constexpr float half_pi = 1.57079632679f;

    parallel_for(size, [&](const int2 p) {
      const float hc = h_in.load_pixel<float>(p);

      float ao_sum = 0.0f;
      for (int d = 0; d < directions; d++) {
        const float angle = float(d) * (two_pi / float(directions));
        const float dx = std::cos(angle);
        const float dy = std::sin(angle);
        float max_slope = bias;

        for (int s = 1; s <= steps; s++) {
          const float dist_px = float(s) * step_px;
          const float dist_uv = dist_px / scale_px;
          const int qx = math::clamp(int(std::round(float(p.x) + dx * dist_px)), 0, size.x - 1);
          const int qy = math::clamp(int(std::round(float(p.y) + dy * dist_px)), 0, size.y - 1);
          const float hq = h_in.load_pixel<float>(int2(qx, qy));
          const float dh = (hq - hc) * height_scale;
          const float slope = dh / math::max(dist_uv, 1e-6f);
          if (slope > max_slope) {
            max_slope = slope;
          }
        }
        const float horiz_angle = half_pi - std::atan(max_slope);
        ao_sum += horiz_angle / half_pi;
      }

      output.store_pixel(p, math::clamp(ao_sum / float(directions), 0.0f, 1.0f));
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new HeightToAOOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeHeightToAO"_ustr);
  ntype.ui_name = "Height to AO";
  ntype.ui_description = "Compute GPU horizon-based ambient occlusion from a height map";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_height_to_ao_cc
