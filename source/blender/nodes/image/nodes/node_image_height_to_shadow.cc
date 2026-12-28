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

namespace blender::nodes::node_image_height_to_shadow_cc {

static void node_declare(NodeDeclarationBuilder &b)
{

  b.add_input<decl::Float>("Height"_ustr)
      .default_value(0.5f)
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Input heightfield");
  b.add_output<decl::Float>("Shadow"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Raymarched heightfield shadow mask (1 = lit, 0 = shadowed)");

  b.add_input<decl::Float>("Height Scale"_ustr)
      .default_value(24.0f)
      .min(0.0f)
      .max(1000.0f)
      .structure_type(StructureType::Single)
      .description("Vertical height scale in pixels");
  b.add_input<decl::Float>("Azimuth"_ustr)
      .default_value(45.0f)
      .min(-360.0f)
      .max(360.0f)
      .structure_type(StructureType::Single)
      .description("Light azimuth angle in degrees");
  b.add_input<decl::Float>("Elevation"_ustr)
      .default_value(30.0f)
      .min(1.0f)
      .max(89.0f)
      .structure_type(StructureType::Single)
      .description("Light elevation angle in degrees above the horizon");
  b.add_input<decl::Float>("Max Distance"_ustr)
      .default_value(128.0f)
      .min(1.0f)
      .max(1024.0f)
      .structure_type(StructureType::Single)
      .description("Maximum raymarch distance in pixels");
  b.add_input<decl::Float>("Softness"_ustr)
      .default_value(0.1f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .structure_type(StructureType::Single)
      .description("Penumbra angular softness (0 = crisp hard shadow)");
  b.add_input<decl::Int>("Steps"_ustr)
      .default_value(64)
      .min(4)
      .max(256)
      .structure_type(StructureType::Single)
      .description("Number of raymarch steps");
}

using namespace blender::compositor;

class HeightToShadowOperation : public NodeOperation {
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
    Result &output = this->get_result("Shadow"_ustr);
    if (!this->is_result_needed("Shadow"_ustr)) {
      return;
    }

    const Result &h = this->get_input("Height"_ustr);
    if (h.is_single_value()) {
      output.allocate_single_value();
      output.set_single_value(1.0f);
      return;
    }

    if (this->context().use_gpu() &&
        GPU_shader_create_info_get("compositor_height_to_shadow") != nullptr)
    {
      gpu::Shader *shader = this->context().get_shader("compositor_height_to_shadow");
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
    const float az_deg = this->get_input("Azimuth"_ustr).get_single_value_default<float>();
    const float el_deg = math::clamp(
        this->get_input("Elevation"_ustr).get_single_value_default<float>(), 1.0f, 89.0f);
    const float max_dist = math::clamp(
        this->get_input("Max Distance"_ustr).get_single_value_default<float>(), 1.0f, 1024.0f);
    const float softness = math::clamp(
        this->get_input("Softness"_ustr).get_single_value_default<float>(), 0.0f, 1.0f);
    const int steps = math::clamp(
        this->get_input("Steps"_ustr).get_single_value_default<int>(), 4, 256);

    constexpr float deg_to_rad = 3.14159265359f / 180.0f;
    const float az = az_deg * deg_to_rad;
    const float el = el_deg * deg_to_rad;
    const float2 ray_dir(std::cos(az), std::sin(az));
    const float tan_elev = std::tan(el);

    Result &output = this->get_result("Shadow"_ustr);
    output.allocate_texture(domain);

    GPU_shader_bind(shader);
    GPU_shader_uniform_2iv(shader, "domain_size", size);
    GPU_shader_uniform_2fv(shader, "ray_dir", ray_dir);
    GPU_shader_uniform_1f(shader, "tan_elev", tan_elev);
    GPU_shader_uniform_1f(shader, "height_scale", height_scale);
    GPU_shader_uniform_1f(shader, "max_distance", max_dist);
    GPU_shader_uniform_1f(shader, "softness", softness);
    GPU_shader_uniform_1i(shader, "steps", steps);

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
    const float az_deg = this->get_input("Azimuth"_ustr).get_single_value_default<float>();
    const float el_deg = math::clamp(
        this->get_input("Elevation"_ustr).get_single_value_default<float>(), 1.0f, 89.0f);
    const float max_dist = math::clamp(
        this->get_input("Max Distance"_ustr).get_single_value_default<float>(), 1.0f, 1024.0f);
    const float softness = math::clamp(
        this->get_input("Softness"_ustr).get_single_value_default<float>(), 0.0f, 1.0f);
    const int steps = math::clamp(
        this->get_input("Steps"_ustr).get_single_value_default<int>(), 4, 256);

    constexpr float deg_to_rad = 3.14159265359f / 180.0f;
    const float az = az_deg * deg_to_rad;
    const float el = el_deg * deg_to_rad;
    const float dx = std::cos(az);
    const float dy = std::sin(az);
    const float tan_elev = std::tan(el);
    const float step_len = max_dist / float(steps);

    Result &output = this->get_result("Shadow"_ustr);
    output.allocate_texture(domain);

    parallel_for(size, [&](const int2 p) {
      const float h0 = h_in.load_pixel<float>(p) * height_scale;
      float vis = 1.0f;
      for (int s = 1; s <= steps; s++) {
        const float dist = float(s) * step_len;
        const float qx = float(p.x) + dx * dist;
        const float qy = float(p.y) + dy * dist;
        if (qx < 0.0f || qy < 0.0f || qx > float(size.x - 1) || qy > float(size.y - 1)) {
          break;
        }
        const int ix = math::clamp(int(std::round(qx)), 0, size.x - 1);
        const int iy = math::clamp(int(std::round(qy)), 0, size.y - 1);
        const float hs = h_in.load_pixel<float>(int2(ix, iy)) * height_scale;
        const float ray_h = h0 + dist * tan_elev;
        if (softness <= 1e-4f) {
          if (hs > ray_h) {
            vis = 0.0f;
            break;
          }
        }
        else {
          const float occ = (hs - ray_h) / (dist * softness + 1e-5f);
          vis = math::min(vis, math::clamp(1.0f - occ, 0.0f, 1.0f));
          if (vis <= 0.001f) {
            vis = 0.0f;
            break;
          }
        }
      }
      output.store_pixel(p, vis);
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new HeightToShadowOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeHeightToShadow"_ustr);
  ntype.ui_name = "Height to Shadow";
  ntype.ui_description = "Raymarch hard or soft shadows across a heightfield on GPU";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_height_to_shadow_cc
