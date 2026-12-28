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

namespace blender::nodes::node_image_swirl_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Input image to swirl");
  b.add_output<decl::Color>("Image"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .optional_label()
      .description("Swirled output image");

  b.add_input<decl::Vector>("Center"_ustr)
      .default_value({0.5f, 0.5f, 0.0f})
      .structure_type(StructureType::Single)
      .description("Swirl center in normalized UV space");
  b.add_input<decl::Float>("Radius"_ustr)
      .default_value(0.5f)
      .min(0.001f)
      .max(10.0f)
      .structure_type(StructureType::Single)
      .description("Outer radius of swirl influence in UV units");
  b.add_input<decl::Float>("Angle"_ustr)
      .default_value(1.5707963f)
      .min(-6.2831853f * 10.0f)
      .max(6.2831853f * 10.0f)
      .subtype(PROP_ANGLE)
      .structure_type(StructureType::Single)
      .description("Maximum rotation angle at the center");
  b.add_input<decl::Float>("Falloff"_ustr)
      .default_value(2.0f)
      .min(0.01f)
      .max(16.0f)
      .structure_type(StructureType::Single)
      .description("Radial falloff exponent");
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

class SwirlOperation : public NodeOperation {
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
    gpu::Shader *shader = this->context().get_shader("compositor_swirl");
    GPU_shader_bind(shader);

    const Domain domain = this->compute_domain();
    const float3 center3 = this->get_input("Center"_ustr).get_single_value_default<float3>();
    const float radius = math::max(this->get_input("Radius"_ustr).get_single_value_default<float>(),
                                   1e-5f);
    const float angle = this->get_input("Angle"_ustr).get_single_value_default<float>();
    const float falloff = math::max(this->get_input("Falloff"_ustr).get_single_value_default<float>(),
                                    0.01f);

    const Result &src = this->get_input("Image"_ustr);
    const float2 center_uv(center3.x, center3.y);

    GPU_shader_uniform_2iv(shader, "output_size", domain.data_size);
    GPU_shader_uniform_2fv(shader, "center_uv", center_uv);
    GPU_shader_uniform_1f(shader, "radius", radius);
    GPU_shader_uniform_1f(shader, "swirl_angle", angle);
    GPU_shader_uniform_1f(shader, "falloff_exp", falloff);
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

    const float3 center3 = this->get_input("Center"_ustr).get_single_value_default<float3>();
    const float2 center_uv(center3.x, center3.y);
    const float radius = math::max(this->get_input("Radius"_ustr).get_single_value_default<float>(),
                                   1e-5f);
    const float angle = this->get_input("Angle"_ustr).get_single_value_default<float>();
    const float falloff = math::max(this->get_input("Falloff"_ustr).get_single_value_default<float>(),
                                    0.01f);

    Result &output = this->get_result("Image"_ustr);
    output.allocate_texture(domain);

    parallel_for(out_size, [&](const int2 texel) {
      const float2 uv = (float2(texel) + float2(0.5f)) / float2(out_size);
      const float2 delta = uv - center_uv;
      const float dist = math::length(delta);
      float2 src_uv = uv;
      if (dist < radius) {
        const float t = math::clamp(1.0f - dist / radius, 0.0f, 1.0f);
        const float theta = angle * std::pow(t, falloff);
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        src_uv = center_uv + float2(delta.x * c - delta.y * s, delta.x * s + delta.y * c);
      }
      output.store_pixel(texel, Color(bilinear_clamped_cpu(src, src_uv, src_size)));
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new SwirlOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeSwirl"_ustr);
  ntype.ui_name = "Swirl";
  ntype.ui_description = "Apply a rotational swirl distortion around a center point";
  ntype.nclass = NODE_CLASS_DISTORT;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_swirl_cc
