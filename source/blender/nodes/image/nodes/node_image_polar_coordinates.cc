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

namespace blender::nodes::node_image_polar_coordinates_cc {

enum class PolarMode : int {
  UVToPolar = 0,
  PolarToUV = 1,
};

enum class ExtendMode : int {
  Zero = 0,
  Clamp = 1,
  Repeat = 2,
  Mirror = 3,
};

static const EnumPropertyItem polar_mode_items[] = {
    {int(PolarMode::UVToPolar),
     "UV_TO_POLAR",
     0,
     N_("UV to Polar"),
     N_("Convert Cartesian image into polar coordinates (U = angle, V = radius)")},
    {int(PolarMode::PolarToUV),
     "POLAR_TO_UV",
     0,
     N_("Polar to UV"),
     N_("Unwrap polar-space image (U = angle, V = radius) back to Cartesian UV")},
};

static const EnumPropertyItem extend_mode_items[] = {
    {int(ExtendMode::Zero), "ZERO", 0, N_("Zero"), N_("Transparent black outside bounds")},
    {int(ExtendMode::Clamp), "CLAMP", 0, N_("Clamp"), N_("Extend border pixels")},
    {int(ExtendMode::Repeat), "REPEAT", 0, N_("Repeat"), N_("Tile seamlessly")},
    {int(ExtendMode::Mirror), "MIRROR", 0, N_("Mirror"), N_("Mirror-tile outside bounds")},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_output<decl::Color>("Result"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Converted output image");
  b.add_output<decl::Vector>("UV"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Computed sampling coordinates");

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Input image to convert between Cartesian UV and polar coordinates");
  b.add_input<decl::Menu>("Mode"_ustr)
      .default_value(PolarMode::UVToPolar)
      .static_items(polar_mode_items)
      .structure_type(StructureType::Single)
      .description("Conversion direction: UV to Polar or Polar to UV");
  b.add_input<decl::Vector>("Center"_ustr)
      .default_value({0.5f, 0.5f, 0.0f})
      .structure_type(StructureType::Single)
      .description("Center of polar projection in normalized UV space");
  b.add_input<decl::Float>("Angle Offset"_ustr)
      .default_value(0.0f)
      .subtype(PROP_ANGLE)
      .structure_type(StructureType::Single)
      .description("Rotation offset in radians");
  b.add_input<decl::Float>("Scale"_ustr)
      .default_value(1.0f)
      .min(0.001f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("Radial scale factor");
  b.add_input<decl::Menu>("Extend Mode"_ustr)
      .default_value(ExtendMode::Clamp)
      .static_items(extend_mode_items)
      .structure_type(StructureType::Single)
      .description("Out-of-bounds sampling behavior");
}

using namespace blender::compositor;

static float4 fetch_extended_cpu(const Result &src,
                                 const int2 coord,
                                 const int2 size,
                                 const int mode)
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

class PolarCoordinatesOperation : public NodeOperation {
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
    Result &res_out = this->get_result("Result"_ustr);
    Result &uv_out = this->get_result("UV"_ustr);
    if (!this->is_result_needed("Result"_ustr) && !this->is_result_needed("UV"_ustr)) {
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
    gpu::Shader *shader = this->context().get_shader("compositor_polar_coordinates");
    GPU_shader_bind(shader);

    const Domain domain = this->compute_domain();
    const int polar_mode = this->get_input("Mode"_ustr).get_single_value_default<MenuValue>().value;
    const float3 center3 = this->get_input("Center"_ustr).get_single_value_default<float3>();
    const float angle_offset = this->get_input("Angle Offset"_ustr).get_single_value_default<float>();
    const float radial_scale = math::max(
        this->get_input("Scale"_ustr).get_single_value_default<float>(), 0.001f);
    const int extend_mode =
        this->get_input("Extend Mode"_ustr).get_single_value_default<MenuValue>().value;

    const Result &src = this->get_input("Image"_ustr);
    Result &res_out = this->get_result("Result"_ustr);
    Result &uv_out = this->get_result("UV"_ustr);
    const bool do_res = this->is_result_needed("Result"_ustr);
    const bool do_uv = this->is_result_needed("UV"_ustr);

    const float2 center_uv(center3.x, center3.y);
    GPU_shader_uniform_2iv(shader, "output_size", domain.data_size);
    GPU_shader_uniform_2fv(shader, "center_uv", center_uv);
    GPU_shader_uniform_1f(shader, "angle_offset", angle_offset);
    GPU_shader_uniform_1f(shader, "radial_scale", radial_scale);
    GPU_shader_uniform_1i(shader, "polar_mode", polar_mode);
    GPU_shader_uniform_1i(shader, "extend_mode", extend_mode);
    GPU_shader_uniform_1i(shader, "input_is_single", src.is_single_value() ? 1 : 0);
    GPU_shader_uniform_1i(shader, "write_result", do_res ? 1 : 0);
    GPU_shader_uniform_1i(shader, "write_uv", do_uv ? 1 : 0);

    gpu::Texture *single_tx = src.bind_as_texture_or_single_value(shader, "source_tx");

    Result dummy_res = this->context().create_result(ResultType::Color);
    Result dummy_uv = this->context().create_result(ResultType::Float3);
    if (do_res) {
      res_out.allocate_texture(domain);
      res_out.bind_as_image(shader, "result_img");
    }
    else {
      dummy_res.allocate_texture(Domain(int2(1)));
      dummy_res.bind_as_image(shader, "result_img");
    }
    if (do_uv) {
      uv_out.allocate_texture(domain);
      uv_out.bind_as_image(shader, "uv_img");
    }
    else {
      dummy_uv.allocate_texture(Domain(int2(1)));
      dummy_uv.bind_as_image(shader, "uv_img");
    }

    compute_dispatch_threads_at_least(shader, domain.data_size);

    src.unbind_as_texture_or_single_value(single_tx);
    if (do_res) {
      res_out.unbind_as_image();
    }
    else {
      dummy_res.unbind_as_image();
      dummy_res.reset();
    }
    if (do_uv) {
      uv_out.unbind_as_image();
    }
    else {
      dummy_uv.unbind_as_image();
      dummy_uv.reset();
    }
    GPU_shader_unbind();
  }

  void execute_cpu()
  {
    const Domain domain = this->compute_domain();
    const int2 out_size = domain.data_size;
    const Result &src = this->get_input("Image"_ustr);
    const int2 src_size = src.is_single_value() ? int2(1) : src.domain().data_size;

    const int polar_mode = this->get_input("Mode"_ustr).get_single_value_default<MenuValue>().value;
    const float3 center3 = this->get_input("Center"_ustr).get_single_value_default<float3>();
    const float2 center_uv(center3.x, center3.y);
    const float angle_offset = this->get_input("Angle Offset"_ustr).get_single_value_default<float>();
    const float radial_scale = math::max(
        this->get_input("Scale"_ustr).get_single_value_default<float>(), 0.001f);
    const int extend_mode =
        this->get_input("Extend Mode"_ustr).get_single_value_default<MenuValue>().value;

    Result &res_out = this->get_result("Result"_ustr);
    Result &uv_out = this->get_result("UV"_ustr);
    const bool do_res = this->is_result_needed("Result"_ustr);
    const bool do_uv = this->is_result_needed("UV"_ustr);
    if (do_res) {
      res_out.allocate_texture(domain);
    }
    if (do_uv) {
      uv_out.allocate_texture(domain);
    }

    constexpr float two_pi = 6.283185307179586f;
    parallel_for(out_size, [&](const int2 texel) {
      const float2 uv = (float2(texel) + float2(0.5f)) / float2(out_size);
      float2 sample_uv;
      if (polar_mode == int(PolarMode::UVToPolar)) {
        const float theta = uv.x * two_pi + angle_offset;
        const float radius = uv.y * 0.5f * radial_scale;
        sample_uv = center_uv + float2(std::cos(theta), std::sin(theta)) * radius;
      }
      else {
        const float2 delta = uv - center_uv;
        const float radius = math::length(delta) * 2.0f / radial_scale;
        const float theta = std::atan2(delta.y, delta.x) - angle_offset;
        float u_polar = theta / two_pi;
        u_polar = u_polar - std::floor(u_polar);
        sample_uv = float2(u_polar, radius);
      }
      if (do_uv) {
        uv_out.store_pixel(texel, float3(sample_uv.x, sample_uv.y, 0.0f));
      }
      if (do_res) {
        res_out.store_pixel(texel, Color(bilinear_cpu(src, sample_uv, src_size, extend_mode)));
      }
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new PolarCoordinatesOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodePolarCoordinates"_ustr);
  ntype.ui_name = "Polar Coordinates";
  ntype.ui_description = "Convert between Cartesian UV and polar coordinates (U = angle, V = radius)";
  ntype.nclass = NODE_CLASS_DISTORT;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_polar_coordinates_cc
