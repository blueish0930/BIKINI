/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>

#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "BLT_translation.hh"

#include "GPU_shader.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_bend_cc {

enum class ExtendMode : int {
  Zero = 0,
  Clamp = 1,
  Repeat = 2,
  Mirror = 3,
};

static const EnumPropertyItem extend_mode_items[] = {
    {int(ExtendMode::Zero), "ZERO", 0, N_("Zero"), N_("Return transparent black outside bounds")},
    {int(ExtendMode::Clamp), "CLAMP", 0, N_("Clamp"), N_("Extend border pixels")},
    {int(ExtendMode::Repeat), "REPEAT", 0, N_("Repeat"), N_("Tile the image seamlessly")},
    {int(ExtendMode::Mirror), "MIRROR", 0, N_("Mirror"), N_("Mirror-tile outside bounds")},
};

static void node_declare(NodeDeclarationBuilder &b)
{

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Input image to bend");
  b.add_output<decl::Color>("Result"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Bent output image");

  b.add_input<decl::Float>("Angle"_ustr)
      .default_value(0.5f)
      .min(-6.2831853f * 4.0f)
      .max(6.2831853f * 4.0f)
      .subtype(PROP_ANGLE)
      .structure_type(StructureType::Single)
      .description("Total bend angle in radians");
  b.add_input<decl::Vector>("Center"_ustr)
      .default_value({0.5f, 0.5f, 0.0f})
      .structure_type(StructureType::Single)
      .description("Pivot center in normalized UV space");
  b.add_input<decl::Vector>("Direction"_ustr)
      .default_value({0.0f, 1.0f, 0.0f})
      .structure_type(StructureType::Single)
      .description("Primary axis direction along which the image bends");
  b.add_input<decl::Float>("Length"_ustr)
      .default_value(1.0f)
      .min(0.001f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("Reference arc length in UV units");
  b.add_input<decl::Menu>("Extend Mode"_ustr)
      .default_value(ExtendMode::Zero)
      .static_items(extend_mode_items)
      .structure_type(StructureType::Single)
      .description("Out-of-bounds sampling behavior");
}

using namespace blender::compositor;

static float4 fetch_extended_cpu(const Result &src, const int2 coord, const int2 size, const int mode)
{
  if (src.is_single_value()) {
    return float4(src.get_single_value<Color>());
  }
  if (mode == int(ExtendMode::Zero)) {
    if (coord.x < 0 || coord.y < 0 || coord.x >= size.x || coord.y >= size.y) {
      return float4(0.0f);
    }
    return float4(src.load_pixel<Color>(coord));
  }
  if (mode == int(ExtendMode::Clamp)) {
    return float4(src.load_pixel<Color>(math::clamp(coord, int2(0), size - int2(1))));
  }
  if (mode == int(ExtendMode::Repeat)) {
    const int2 w(((coord.x % size.x) + size.x) % size.x, ((coord.y % size.y) + size.y) % size.y);
    return float4(src.load_pixel<Color>(w));
  }
  const int2 period = 2 * size;
  int2 m(((coord.x % period.x) + period.x) % period.x,
         ((coord.y % period.y) + period.y) % period.y);
  m = math::min(m, period - int2(1) - m);
  return float4(src.load_pixel<Color>(math::clamp(m, int2(0), size - int2(1))));
}

static float4 bilinear_cpu(const Result &src, const float2 uv, const int2 size, const int mode)
{
  if (src.is_single_value()) {
    return float4(src.get_single_value<Color>());
  }
  const float2 pos = uv * float2(size) - float2(0.5f);
  const int2 p0(int(std::floor(pos.x)), int(std::floor(pos.y)));
  const float2 f = pos - float2(p0);
  const float4 c00 = fetch_extended_cpu(src, p0, size, mode);
  const float4 c10 = fetch_extended_cpu(src, p0 + int2(1, 0), size, mode);
  const float4 c01 = fetch_extended_cpu(src, p0 + int2(0, 1), size, mode);
  const float4 c11 = fetch_extended_cpu(src, p0 + int2(1, 1), size, mode);
  return math::interpolate(math::interpolate(c00, c10, f.x), math::interpolate(c01, c11, f.x), f.y);
}

class BendOperation : public NodeOperation {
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
    Result &output = this->get_result("Result"_ustr);
    if (!this->is_result_needed("Result"_ustr)) {
      return;
    }

    const Result &src = this->get_input("Image"_ustr);
    const float angle = this->get_input("Angle"_ustr).get_single_value_default<float>();
    if (src.is_single_value() && std::abs(angle) < 1e-5f) {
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
    gpu::Shader *shader = this->context().get_shader("compositor_bend");
    GPU_shader_bind(shader);

    const Domain domain = this->compute_domain();
    const float angle = this->get_input("Angle"_ustr).get_single_value_default<float>();
    const float3 center3 = this->get_input("Center"_ustr).get_single_value_default<float3>();
    const float3 dir3 = this->get_input("Direction"_ustr).get_single_value_default<float3>();
    const float length = math::max(this->get_input("Length"_ustr).get_single_value_default<float>(),
                                   0.001f);
    const int extend_mode = this->get_input("Extend Mode"_ustr).get_single_value_default<MenuValue>().value;

    const Result &src = this->get_input("Image"_ustr);
    GPU_shader_uniform_2iv(shader, "output_size", domain.data_size);
    GPU_shader_uniform_1f(shader, "angle_rad", angle);
    const float2 center_uv(center3.x, center3.y);
    const float2 dir_vec(dir3.x, dir3.y);
    GPU_shader_uniform_2fv(shader, "center_uv", center_uv);
    GPU_shader_uniform_2fv(shader, "dir_vec", dir_vec);
    GPU_shader_uniform_1f(shader, "bend_length", length);
    GPU_shader_uniform_1i(shader, "extend_mode", extend_mode);
    GPU_shader_uniform_1i(shader, "input_is_single", src.is_single_value() ? 1 : 0);

    gpu::Texture *single_tx = src.bind_as_texture_or_single_value(shader, "source_tx");

    Result &output = this->get_result("Result"_ustr);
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
    const float3 center3 = this->get_input("Center"_ustr).get_single_value_default<float3>();
    const float3 dir3 = this->get_input("Direction"_ustr).get_single_value_default<float3>();
    const float length = math::max(this->get_input("Length"_ustr).get_single_value_default<float>(),
                                   0.001f);
    const int extend_mode = this->get_input("Extend Mode"_ustr).get_single_value_default<MenuValue>().value;

    const float2 center_uv(center3.x, center3.y);
    const float2 d(dir3.x, dir3.y);
    const float d_len = math::length(d);
    const float2 axis = (d_len > 1e-6f) ? (d / d_len) : float2(0.0f, 1.0f);
    const float2 perp(-axis.y, axis.x);

    Result &output = this->get_result("Result"_ustr);
    output.allocate_texture(domain);

    parallel_for(out_size, [&](const int2 texel) {
      const float2 uv = (float2(texel) + float2(0.5f)) / float2(out_size);
      if (std::abs(angle) < 1e-5f) {
        output.store_pixel(texel, Color(bilinear_cpu(src, uv, src_size, extend_mode)));
        return;
      }
      const float2 rel = uv - center_uv;
      const float u_dst = math::dot(rel, axis);
      const float v_dst = math::dot(rel, perp);
      const float radius = length / angle;
      const float dx = u_dst;
      const float dy = v_dst - radius;
      const float radial = std::hypot(dx, dy);
      const float sgn = (angle >= 0.0f) ? 1.0f : -1.0f;
      const float phi = std::atan2(dx, -dy * sgn);
      const float signed_r = (angle >= 0.0f) ? radial : -radial;
      const float u_src = phi * std::abs(radius);
      const float v_src = radius - signed_r;
      const float2 src_uv = center_uv + axis * u_src + perp * v_src;
      output.store_pixel(texel, Color(bilinear_cpu(src, src_uv, src_size, extend_mode)));
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new BendOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeBend"_ustr);
  ntype.ui_name = "Bend";
  ntype.ui_description = "Bend a 2D image along a circular arc";
  ntype.nclass = NODE_CLASS_DISTORT;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_bend_cc
