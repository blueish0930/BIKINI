/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>

#include "BLI_math_base.hh"
#include "BLI_math_euler.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "BLT_translation.hh"

#include "GPU_shader.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_sphere_sample_cc {

enum class ProjectionMode : int {
  Equirectangular = 0,
  MirrorBall = 1,
  AngularMap = 2,
};

static const EnumPropertyItem projection_items[] = {
    {int(ProjectionMode::Equirectangular),
     "EQUIRECTANGULAR",
     0,
     N_("Equirectangular"),
     N_("Latitude-longitude 360x180 environment map")},
    {int(ProjectionMode::MirrorBall),
     "MIRROR_BALL",
     0,
     N_("Mirror Ball"),
     N_("Spherical chrome ball projection")},
    {int(ProjectionMode::AngularMap),
     "ANGULAR_MAP",
     0,
     N_("Angular Map"),
     N_("Light probe angular map projection")},
};

static void node_declare(NodeDeclarationBuilder &b)
{

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Spherical / equirectangular environment map");
  b.add_output<decl::Color>("Color"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Sampled environment color");

  b.add_input<decl::Vector>("Direction"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .compositor_realization_mode(CompositorInputRealizationMode::None)
      .description("3D lookup direction or normal; unlinked generates directions from domain UV");
  b.add_input<decl::Vector>("Rotation"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .subtype(PROP_EULER)
      .structure_type(StructureType::Single)
      .description("Euler XYZ rotation applied to lookup directions");
  b.add_input<decl::Menu>("Projection"_ustr)
      .default_value(ProjectionMode::Equirectangular)
      .static_items(projection_items)
      .structure_type(StructureType::Single)
      .description("Environment map projection type");
}

using namespace blender::compositor;

static float4 bilinear_env_cpu(const Result &env, const float2 uv, const int2 size)
{
  if (env.is_single_value()) {
    return float4(env.get_single_value<Color>());
  }
  const float2 pos = uv * float2(size) - float2(0.5f);
  const int2 p0(int(std::floor(pos.x)), int(std::floor(pos.y)));
  const float2 f = pos - float2(p0);
  const int x0 = ((p0.x % size.x) + size.x) % size.x;
  const int x1 = (((p0.x + 1) % size.x) + size.x) % size.x;
  const int y0 = math::clamp(p0.y, 0, size.y - 1);
  const int y1 = math::clamp(p0.y + 1, 0, size.y - 1);
  const float4 c00(env.load_pixel<Color>(int2(x0, y0)));
  const float4 c10(env.load_pixel<Color>(int2(x1, y0)));
  const float4 c01(env.load_pixel<Color>(int2(x0, y1)));
  const float4 c11(env.load_pixel<Color>(int2(x1, y1)));
  return math::interpolate(math::interpolate(c00, c10, f.x), math::interpolate(c01, c11, f.x), f.y);
}

class SphereSampleOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &dir = this->get_input("Direction"_ustr);
    if (!dir.is_single_value() && dir.is_allocated()) {
      return dir.domain();
    }
    const Result &env = this->get_input("Image"_ustr);
    if (!env.is_single_value() && env.is_allocated()) {
      return env.domain();
    }
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    Result &output = this->get_result("Color"_ustr);
    if (!this->is_result_needed("Color"_ustr)) {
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
    gpu::Shader *shader = this->context().get_shader("compositor_sphere_sample");
    GPU_shader_bind(shader);

    const Domain domain = this->compute_domain();
    const float3 rot_euler = this->get_input("Rotation"_ustr).get_single_value_default<float3>();
    const float3x3 rot_mat = math::from_rotation<float3x3>(math::EulerXYZ(rot_euler));
    const int proj = this->get_input("Projection"_ustr).get_single_value_default<MenuValue>().value;

    const Result &env = this->get_input("Image"_ustr);
    const Result &dir_in = this->get_input("Direction"_ustr);
    const bool dir_single = dir_in.is_single_value() || !dir_in.is_allocated();

    const float4 c0(rot_mat[0], 0.0f);
    const float4 c1(rot_mat[1], 0.0f);
    const float4 c2(rot_mat[2], 0.0f);

    GPU_shader_uniform_2iv(shader, "output_size", domain.data_size);
    GPU_shader_uniform_4fv(shader, "rot_col0", c0);
    GPU_shader_uniform_4fv(shader, "rot_col1", c1);
    GPU_shader_uniform_4fv(shader, "rot_col2", c2);
    GPU_shader_uniform_1i(shader, "projection_mode", proj);
    GPU_shader_uniform_1i(shader, "dir_is_single", dir_single ? 1 : 0);
    GPU_shader_uniform_1i(shader, "input_is_single", env.is_single_value() ? 1 : 0);

    gpu::Texture *single_env = env.bind_as_texture_or_single_value(shader, "env_tx");
    gpu::Texture *single_dir = dir_in.bind_as_texture_or_single_value(shader, "dir_tx");

    Result &output = this->get_result("Color"_ustr);
    output.allocate_texture(domain);
    output.bind_as_image(shader, "result_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    env.unbind_as_texture_or_single_value(single_env);
    dir_in.unbind_as_texture_or_single_value(single_dir);
    output.unbind_as_image();
    GPU_shader_unbind();
  }

  void execute_cpu()
  {
    const Domain domain = this->compute_domain();
    const int2 out_size = domain.data_size;
    const Result &env = this->get_input("Image"_ustr);
    const Result &dir_in = this->get_input("Direction"_ustr);
    const int2 env_size = env.is_single_value() ? int2(1) : env.domain().data_size;
    const bool dir_single = dir_in.is_single_value() || !dir_in.is_allocated();

    const float3 rot_euler = this->get_input("Rotation"_ustr).get_single_value_default<float3>();
    const float3x3 rot_mat = math::from_rotation<float3x3>(math::EulerXYZ(rot_euler));
    const int proj = this->get_input("Projection"_ustr).get_single_value_default<MenuValue>().value;

    Result &output = this->get_result("Color"_ustr);
    output.allocate_texture(domain);

    constexpr float pi = 3.141592653589793f;
    constexpr float two_pi = 6.283185307179586f;

    parallel_for(out_size, [&](const int2 texel) {
      float3 dir;
      if (dir_single) {
        const float2 uv = (float2(texel) + float2(0.5f)) / float2(out_size);
        const float phi = (uv.x - 0.5f) * two_pi;
        const float theta = (uv.y - 0.5f) * pi;
        const float ct = std::cos(theta);
        dir = float3(ct * std::cos(phi), ct * std::sin(phi), std::sin(theta));
      }
      else {
        const float3 raw_dir = dir_in.load_pixel_extended<float3>(texel);
        const float len_sq = math::length_squared(raw_dir);
        dir = (len_sq > 1e-12f) ? (raw_dir / std::sqrt(len_sq)) : float3(0.0f, 0.0f, 1.0f);
      }

      dir = math::normalize(rot_mat * dir);
      float2 env_uv;
      if (proj == int(ProjectionMode::Equirectangular)) {
        env_uv = float2(std::atan2(dir.y, dir.x) / two_pi + 0.5f,
                        std::asin(math::clamp(dir.z, -1.0f, 1.0f)) / pi + 0.5f);
      }
      else if (proj == int(ProjectionMode::MirrorBall)) {
        const float3 d = math::normalize(dir + float3(0.0f, 1.0f, 0.0f));
        env_uv = float2(d.x * 0.5f + 0.5f, d.z * 0.5f + 0.5f);
      }
      else {
        const float r_xy = std::hypot(dir.x, dir.z);
        const float r = (r_xy > 1e-6f) ?
                            (std::acos(math::clamp(-dir.y, -1.0f, 1.0f)) / (two_pi * r_xy)) :
                            0.0f;
        env_uv = float2(0.5f + dir.x * r, 0.5f + dir.z * r);
      }
      output.store_pixel(texel, Color(bilinear_env_cpu(env, env_uv, env_size)));
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new SphereSampleOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeSphereSample"_ustr);
  ntype.ui_name = "Sphere Sample";
  ntype.ui_description = "Sample a spherical or equirectangular environment map by 3D direction";
  ntype.nclass = NODE_CLASS_TEXTURE;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_sphere_sample_cc
