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

namespace blender::nodes::node_image_star_glow_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Input HDR or LDR image");
  b.add_output<decl::Color>("Image"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .optional_label()
      .description("Image with multi-ray diffraction star glow");

  b.add_input<decl::Float>("Threshold"_ustr)
      .default_value(0.8f)
      .min(0.0f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("Luminance threshold for star emission");
  b.add_input<decl::Int>("Rays"_ustr)
      .default_value(6)
      .min(2)
      .max(16)
      .structure_type(StructureType::Single)
      .description("Number of diffraction rays");
  b.add_input<decl::Float>("Angle"_ustr)
      .default_value(0.2617994f)
      .subtype(PROP_ANGLE)
      .structure_type(StructureType::Single)
      .description("Star rotation offset in radians");
  b.add_input<decl::Float>("Length"_ustr)
      .default_value(0.15f)
      .min(0.001f)
      .max(2.0f)
      .structure_type(StructureType::Single)
      .description("Ray length in normalized UV units");
  b.add_input<decl::Float>("Intensity"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("Star glow brightness multiplier");
  b.add_input<decl::Float>("Decay"_ustr)
      .default_value(0.55f)
      .min(0.01f)
      .max(0.999f)
      .subtype(PROP_FACTOR)
      .structure_type(StructureType::Single)
      .description("Falloff rate along each diffraction ray");
  b.add_input<decl::Float>("Mix"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .structure_type(StructureType::Single)
      .description("Blend factor between original image and star glow result");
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

class StarGlowOperation : public NodeOperation {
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
    if (this->context().use_gpu()) {
      this->execute_gpu();
    }
    else {
      this->execute_cpu();
    }
  }

  void execute_gpu()
  {
    gpu::Shader *shader = this->context().get_shader("compositor_star_glow");
    GPU_shader_bind(shader);

    const Domain domain = this->compute_domain();
    const float threshold = math::max(
        this->get_input("Threshold"_ustr).get_single_value_default<float>(), 0.0f);
    const int rays = math::clamp(this->get_input("Rays"_ustr).get_single_value_default<int>(), 2, 16);
    const float angle = this->get_input("Angle"_ustr).get_single_value_default<float>();
    const float length = math::max(this->get_input("Length"_ustr).get_single_value_default<float>(),
                                   0.001f);
    const float intensity = math::max(
        this->get_input("Intensity"_ustr).get_single_value_default<float>(), 0.0f);
    const float decay = math::clamp(
        this->get_input("Decay"_ustr).get_single_value_default<float>(), 0.01f, 0.999f);
    const float mix_val = math::clamp(
        this->get_input("Mix"_ustr).get_single_value_default<float>(), 0.0f, 1.0f);

    const Result &src = this->get_input("Image"_ustr);

    GPU_shader_uniform_2iv(shader, "output_size", domain.data_size);
    GPU_shader_uniform_1f(shader, "threshold", threshold);
    GPU_shader_uniform_1i(shader, "ray_count", rays);
    GPU_shader_uniform_1f(shader, "angle_offset", angle);
    GPU_shader_uniform_1f(shader, "ray_length", length);
    GPU_shader_uniform_1f(shader, "intensity", intensity);
    GPU_shader_uniform_1f(shader, "decay", decay);
    GPU_shader_uniform_1f(shader, "mix_factor", mix_val);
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

    const float threshold = math::max(
        this->get_input("Threshold"_ustr).get_single_value_default<float>(), 0.0f);
    const int rays = math::clamp(this->get_input("Rays"_ustr).get_single_value_default<int>(), 2, 16);
    const float angle = this->get_input("Angle"_ustr).get_single_value_default<float>();
    const float length = math::max(this->get_input("Length"_ustr).get_single_value_default<float>(),
                                   0.001f);
    const float intensity = math::max(
        this->get_input("Intensity"_ustr).get_single_value_default<float>(), 0.0f);
    const float decay = math::clamp(
        this->get_input("Decay"_ustr).get_single_value_default<float>(), 0.01f, 0.999f);
    const float mix_val = math::clamp(
        this->get_input("Mix"_ustr).get_single_value_default<float>(), 0.0f, 1.0f);

    Result &output = this->get_result("Image"_ustr);
    output.allocate_texture(domain);

    constexpr float two_pi = 6.283185307179586f;
    constexpr int taps = 16;

    parallel_for(out_size, [&](const int2 texel) {
      const float2 uv = (float2(texel) + float2(0.5f)) / float2(out_size);
      const float4 base_col = bilinear_clamped_cpu(src, uv, src_size);
      float3 glow(0.0f);
      float w_sum = 0.0f;
      for (int r = 0; r < rays; r++) {
        const float theta = angle + (two_pi * float(r)) / float(rays);
        const float2 step_uv = float2(std::cos(theta), std::sin(theta)) * (length / float(taps));
        for (int i = 1; i <= taps; i++) {
          const float t = float(i) / float(taps);
          const float w = std::pow(decay, t * 6.0f);
          const float4 c = bilinear_clamped_cpu(src, uv + step_uv * float(i), src_size);
          const float lum = c.x * 0.2126f + c.y * 0.7152f + c.z * 0.0722f;
          const float keep = math::max(lum - threshold, 0.0f) / math::max(lum, 1e-5f);
          glow += float3(c.x, c.y, c.z) * (keep * w);
          w_sum += w;
        }
      }
      const float3 star = (glow / math::max(w_sum, 1e-5f)) * (intensity * float(rays));
      const float3 rgb = math::interpolate(
          float3(base_col.x, base_col.y, base_col.z),
          float3(base_col.x, base_col.y, base_col.z) + star,
          mix_val);
      output.store_pixel(texel, Color(rgb.x, rgb.y, rgb.z, base_col.w));
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new StarGlowOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeStarGlow"_ustr);
  ntype.ui_name = "Star Glow";
  ntype.ui_description = "Generate multi-ray diffraction star glow from bright highlights";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_star_glow_cc
