/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>

#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "GPU_shader.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_streak_blur_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Input image for directional streak blur");
  b.add_output<decl::Color>("Image"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .optional_label()
      .description("Streak-blurred output image");

  b.add_input<decl::Float>("Angle"_ustr)
      .default_value(0.0f)
      .subtype(PROP_ANGLE)
      .structure_type(StructureType::Single)
      .description("Streak direction angle in radians");
  b.add_input<decl::Float>("Length"_ustr)
      .default_value(0.1f)
      .min(0.0f)
      .max(2.0f)
      .structure_type(StructureType::Single)
      .description("Half-length of streak in UV units");
  b.add_input<decl::Float>("Decay"_ustr)
      .default_value(0.6f)
      .min(0.01f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .structure_type(StructureType::Single)
      .description("Exponential falloff along the streak");
  b.add_input<decl::Int>("Samples"_ustr)
      .default_value(16)
      .min(1)
      .max(128)
      .structure_type(StructureType::Single)
      .description("Number of samples per side along the streak");
  b.add_input<decl::Float>("Threshold"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("Luminance threshold; above 0 adds bright streaks on top of the image");
}

using namespace blender::compositor;

static float4 bilinear_clamped_cpu(const Result &src, const float2 uv, const int2 size)
{
  if (src.is_single_value()) {
    return float4(src.get_single_value<Color>());
  }
  const float2 pos = uv * float2(size) - float2(0.5f);
  const int2 p0(int(std::floor(pos.x)), int(std::floor(pos.y)));
  const float2 f = pos - float2(p0);
  auto load = [&](int2 q) {
    return float4(src.load_pixel<Color>(math::clamp(q, int2(0), size - int2(1))));
  };
  return math::interpolate(math::interpolate(load(p0), load(p0 + int2(1, 0)), f.x),
                           math::interpolate(load(p0 + int2(0, 1)), load(p0 + int2(1, 1)), f.x),
                           f.y);
}

class StreakBlurOperation : public NodeOperation {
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
    if (src.is_single_value()) {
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
    gpu::Shader *shader = this->context().get_shader("compositor_streak_blur");
    GPU_shader_bind(shader);

    const Domain domain = this->compute_domain();
    const float angle = this->get_input("Angle"_ustr).get_single_value_default<float>();
    const float length = math::max(this->get_input("Length"_ustr).get_single_value_default<float>(),
                                   0.0f);
    const float decay = math::clamp(
        this->get_input("Decay"_ustr).get_single_value_default<float>(), 0.01f, 1.0f);
    const int samples = math::clamp(
        this->get_input("Samples"_ustr).get_single_value_default<int>(), 1, 128);
    const float threshold = math::max(
        this->get_input("Threshold"_ustr).get_single_value_default<float>(), 0.0f);

    const float2 dir(std::cos(angle), std::sin(angle));
    const Result &src = this->get_input("Image"_ustr);

    GPU_shader_uniform_2iv(shader, "output_size", domain.data_size);
    GPU_shader_uniform_2fv(shader, "streak_dir", dir);
    GPU_shader_uniform_1f(shader, "streak_length", length);
    GPU_shader_uniform_1f(shader, "decay", decay);
    GPU_shader_uniform_1i(shader, "sample_count", samples);
    GPU_shader_uniform_1f(shader, "threshold", threshold);
    GPU_shader_uniform_1i(shader, "input_is_single", src.is_single_value() ? 1 : 0);

    gpu::Texture *single_tx = src.bind_as_texture_or_single_value(shader, "source_tx");

    Result &output = this->get_result("Image"_ustr);
    output.allocate_texture(domain);
    output.bind_as_image(shader, "result_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    src.unbind_as_texture_or_single_value(single_tx);
    output.unbind_as_image();
    GPU_shader_unbind();
  }

  void execute_cpu()
  {
    const Domain domain = this->compute_domain();
    const int2 out_size = domain.data_size;
    const Result &src = this->get_input("Image"_ustr);
    const int2 src_size = src.is_single_value() ? int2(1) : src.domain().data_size;

    const float angle = this->get_input("Angle"_ustr).get_single_value_default<float>();
    const float length = math::max(this->get_input("Length"_ustr).get_single_value_default<float>(),
                                   0.0f);
    const float decay = math::clamp(
        this->get_input("Decay"_ustr).get_single_value_default<float>(), 0.01f, 1.0f);
    const int count = math::clamp(
        this->get_input("Samples"_ustr).get_single_value_default<int>(), 1, 128);
    const float threshold = math::max(
        this->get_input("Threshold"_ustr).get_single_value_default<float>(), 0.0f);
    const float2 step_uv = float2(std::cos(angle), std::sin(angle)) * (length / float(count));

    Result &output = this->get_result("Image"_ustr);
    output.allocate_texture(domain);

    parallel_for(out_size, [&](const int2 texel) {
      const float2 uv = (float2(texel) + float2(0.5f)) / float2(out_size);
      const float4 base_col = bilinear_clamped_cpu(src, uv, src_size);
      float4 accum(0.0f);
      float w_sum = 0.0f;
      for (int i = -count; i <= count; i++) {
        const float d = std::abs(float(i)) / float(count);
        const float w = std::pow(decay, d * 4.0f);
        float4 c = bilinear_clamped_cpu(src, uv + step_uv * float(i), src_size);
        if (threshold > 0.0f) {
          const float lum = c.x * 0.2126f + c.y * 0.7152f + c.z * 0.0722f;
          const float keep = math::max(lum - threshold, 0.0f) / math::max(lum, 1e-5f);
          c.x *= keep;
          c.y *= keep;
          c.z *= keep;
        }
        accum += c * w;
        w_sum += w;
      }
      const float4 blurred = accum / math::max(w_sum, 1e-5f);
      if (threshold > 0.0f) {
        output.store_pixel(
            texel,
            Color(base_col.x + blurred.x, base_col.y + blurred.y, base_col.z + blurred.z, base_col.w));
      }
      else {
        output.store_pixel(texel, Color(blurred));
      }
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new StreakBlurOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeStreakBlur"_ustr);
  ntype.ui_name = "Streak Blur";
  ntype.ui_description = "Directional streak blur with exponential decay and optional threshold";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_streak_blur_cc
