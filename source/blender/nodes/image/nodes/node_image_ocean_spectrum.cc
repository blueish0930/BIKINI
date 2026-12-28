/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>

#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_task.hh"

#include "BLT_translation.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "GPU_shader.hh"
#include "GPU_texture.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_ocean_spectrum_cc {

enum class OceanSpectrumModel : int {
  JONSWAP = 0,
  Phillips = 1,
};

static const EnumPropertyItem model_items[] = {
    {int(OceanSpectrumModel::JONSWAP),
     "JONSWAP",
     0,
     N_("JONSWAP"),
     N_("JONSWAP sharp-peaked ocean wave spectrum")},
    {int(OceanSpectrumModel::Phillips),
     "PHILLIPS",
     0,
     N_("Phillips"),
     N_("Classic Phillips wind-driven ocean wave spectrum")},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Menu>("Model"_ustr)
      .default_value(OceanSpectrumModel::JONSWAP)
      .static_items(model_items)
      .structure_type(StructureType::Single)
      .description("Ocean wave energy spectrum model");
  b.add_input<decl::Float>("Patch Size"_ustr)
      .default_value(100.0f)
      .min(1.0f)
      .max(10000.0f)
      .structure_type(StructureType::Single)
      .description("Physical tile size of the ocean patch in meters");
  b.add_input<decl::Float>("Wind Speed"_ustr)
      .default_value(15.0f)
      .min(0.1f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("Wind speed in meters per second");
  b.add_input<decl::Float>("Wind Direction"_ustr)
      .default_value(0.0f)
      .subtype(PROP_ANGLE)
      .structure_type(StructureType::Single)
      .description("Wind direction angle");
  b.add_input<decl::Float>("Chop"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(5.0f)
      .structure_type(StructureType::Single)
      .description("Spectrum amplitude scale");
  b.add_input<decl::Float>("Depth"_ustr)
      .default_value(200.0f)
      .min(0.5f)
      .max(10000.0f)
      .structure_type(StructureType::Single)
      .description("Water depth in meters for wave dispersion");
  b.add_input<decl::Int>("Seed"_ustr)
      .default_value(0)
      .structure_type(StructureType::Single)
      .description("Random seed for wave phase initialization");
  b.add_input<decl::Float>("Time"_ustr)
      .default_value(0.0f)
      .structure_type(StructureType::Single)
      .description("Simulation time in seconds");

  b.add_output<decl::Color>("Spectrum"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Complex ocean spectrum (RG = H(k,t), BA = H0(k)) for Ocean Evaluate");
}

using namespace blender::compositor;

static float2 hash_gauss_cpu(const int2 coord, const int s)
{
  uint32_t h1 = uint32_t(coord.x) * 374761393u + uint32_t(coord.y) * 668265263u +
                uint32_t(s) * 2246822519u + 1u;
  h1 = (h1 ^ (h1 >> 13u)) * 1274126177u;
  h1 = h1 ^ (h1 >> 16u);

  uint32_t h2 = uint32_t(coord.x) * 668265263u + uint32_t(coord.y) * 2147483647u +
                uint32_t(s) * 3266489917u + 7u;
  h2 = (h2 ^ (h2 >> 13u)) * 1274126177u;
  h2 = h2 ^ (h2 >> 16u);

  const float u1 = math::max(float(h1 & 0x00FFFFFFu) / 16777216.0f, 1e-6f);
  const float u2 = float(h2 & 0x00FFFFFFu) / 16777216.0f;
  const float r = std::sqrt(-2.0f * std::log(u1));
  const float theta = 6.28318530718f * u2;
  return float2(r * std::cos(theta), r * std::sin(theta));
}

static float spectrum_amp_cpu(const float2 k_vec,
                              const float L,
                              const float V,
                              const float2 wind_dir,
                              const float d,
                              const int model)
{
  const float k = math::length(k_vec);
  if (k < 1e-5f) {
    return 0.0f;
  }
  constexpr float g = 9.81f;
  const float2 k_hat = k_vec / k;
  const float kw = math::dot(k_hat, wind_dir);
  const float dir_factor = (kw < 0.0f) ? (kw * kw * 0.25f) : (kw * kw);
  const float k2 = k * k;
  const float k4 = k2 * k2;
  const float L_wind = (V * V) / g;

  float phillips = std::exp(-1.0f / math::max(k2 * L_wind * L_wind, 1e-6f)) /
                   math::max(k4, 1e-8f);
  const float l_small = L * 0.001f;
  phillips *= std::exp(-k2 * l_small * l_small);

  float energy = phillips * dir_factor;
  if (model == 0) {
    const float omega = std::sqrt(g * k * std::tanh(math::min(k * math::max(d, 0.5f), 20.0f)));
    const float omega_p = 0.877f * g / math::max(V, 0.1f);
    const float sigma = (omega <= omega_p) ? 0.07f : 0.09f;
    const float r_exp = (omega - omega_p) / math::max(sigma * omega_p, 1e-4f);
    energy *= std::pow(3.3f, std::exp(-0.5f * r_exp * r_exp));
  }
  const float dk = 6.28318530718f / math::max(L, 1.0f);
  return std::sqrt(math::max(energy, 0.0f) * dk * dk * 0.5f);
}

class OceanSpectrumOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    Result &out = this->get_result("Spectrum"_ustr);
    if (!this->is_result_needed("Spectrum"_ustr)) {
      return;
    }

    const Domain domain = this->compute_domain();
    if (domain.data_size.x < 1 || domain.data_size.y < 1) {
      out.allocate_invalid();
      return;
    }

    const int model = this->get_input("Model"_ustr).get_single_value_default<MenuValue>().value;
    const float patch_size = math::max(
        this->get_input("Patch Size"_ustr).get_single_value_default<float>(), 1.0f);
    const float wind_speed = math::max(
        this->get_input("Wind Speed"_ustr).get_single_value_default<float>(), 0.1f);
    const float wind_dir_ang = this->get_input("Wind Direction"_ustr).get_single_value_default<float>();
    const float chop = math::max(this->get_input("Chop"_ustr).get_single_value_default<float>(), 0.0f);
    const float depth = math::max(this->get_input("Depth"_ustr).get_single_value_default<float>(),
                                  0.5f);
    const int seed = this->get_input("Seed"_ustr).get_single_value_default<int>();
    const float time_val = this->get_input("Time"_ustr).get_single_value_default<float>();

    if (this->context().use_gpu() &&
        GPU_shader_create_info_get("compositor_ocean_spectrum") != nullptr)
    {
      if (gpu::Shader *shader = this->context().get_shader("compositor_ocean_spectrum")) {
        out.allocate_texture(domain);
        GPU_shader_bind(shader);
        GPU_shader_uniform_1i(shader, "model", model);
        GPU_shader_uniform_1f(shader, "patch_size", patch_size);
        GPU_shader_uniform_1f(shader, "wind_speed", wind_speed);
        GPU_shader_uniform_1f(shader, "wind_direction", wind_dir_ang);
        GPU_shader_uniform_1f(shader, "chop", chop);
        GPU_shader_uniform_1f(shader, "depth", depth);
        GPU_shader_uniform_1i(shader, "seed", seed);
        GPU_shader_uniform_1f(shader, "time_val", time_val);
        out.bind_as_image(shader, "spectrum_img");
        compute_dispatch_threads_at_least(shader, domain.data_size);
        out.unbind_as_image();
        GPU_shader_unbind();
        return;
      }
    }

    out.allocate_texture(domain);
    const int2 size = domain.data_size;
    const float2 wind_dir(std::cos(wind_dir_ang), std::sin(wind_dir_ang));
    const float scale_factor = chop * float(size.x) * 0.25f;

    parallel_for(size, [&](const int2 texel) {
      int2 n_pos = texel;
      if (n_pos.x >= size.x / 2) { n_pos.x -= size.x; }
      if (n_pos.y >= size.y / 2) { n_pos.y -= size.y; }

      const float2 k_vec = float2(n_pos) * (6.28318530718f / patch_size);
      const float amp_pos = spectrum_amp_cpu(k_vec, patch_size, wind_speed, wind_dir, depth, model);
      const float amp_neg = spectrum_amp_cpu(-k_vec, patch_size, wind_speed, wind_dir, depth, model);

      const float2 h0_pos = hash_gauss_cpu(n_pos, seed) * (amp_pos * scale_factor);
      const float2 h0_neg = hash_gauss_cpu(-n_pos, seed) * (amp_neg * scale_factor);
      const float2 h0_neg_conj(h0_neg.x, -h0_neg.y);

      const float k = math::length(k_vec);
      const float omega = std::sqrt(9.81f * k * std::tanh(math::min(k * depth, 20.0f)));
      const float phase = omega * time_val;
      const float c = std::cos(phase);
      const float s = std::sin(phase);
      const float2 ht(
          (h0_pos.x * c - h0_pos.y * s) + (h0_neg_conj.x * c + h0_neg_conj.y * s),
          (h0_pos.x * s + h0_pos.y * c) + (-h0_neg_conj.x * s + h0_neg_conj.y * c));
      out.store_pixel(texel, Color(ht.x, ht.y, h0_pos.x, h0_pos.y));
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new OceanSpectrumOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeOceanSpectrum"_ustr);
  ntype.ui_name = "Ocean Spectrum";
  ntype.ui_description =
      "Generate a GPU JONSWAP or Phillips complex ocean wave spectrum (H0 / Ht)";
  ntype.nclass = NODE_CLASS_TEXTURE;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_ocean_spectrum_cc
