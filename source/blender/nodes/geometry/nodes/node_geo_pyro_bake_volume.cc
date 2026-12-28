/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>
#include <memory>

#include "BKE_volume.hh"
#include "BKE_volume_grid.hh"

#include "BLI_color.hh"
#include "BLI_math_vector.hh"

#include "RNA_enum_types.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_pyro_bake_volume_cc {

static const EnumPropertyItem bake_preset_items[] = {
    {0, "CUSTOM", 0, N_("Custom"), N_("Manually adjust Smoke, Fire, Scatter, and Lighting panels")},
    {1, "FIRE", 0, N_("Fire"), N_("Natural crisp orange-gold open flame with light wispy smoke")},
    {2,
     "EXPLOSION",
     0,
     N_("Explosion"),
     N_("Cinematic mushroom-cloud explosion with dark billowing soot and hot glowing core")},
    {3,
     "FINE_SMOKE",
     0,
     N_("Fine Smoke"),
     N_("Delicate silky cigarette or incense smoke wisps without fire emission")},
    {4,
     "DENSE_SMOKE",
     0,
     N_("Dense Smoke"),
     N_("Thick heavy dry-ice or stage fog smoke with soft white multiple scattering")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem fire_source_items[] = {
    {0, "FLAME", 0, N_("Flame"), N_("Drive fire emission directly from the flame field")},
    {1, "TEMPERATURE", 0, N_("Temperature"), N_("Drive fire emission from the temperature field")},
    {2, "COMBUSTION", 0, N_("Combustion"), N_("Combine flame and temperature fields for broad glow")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem fire_color_mode_items[] = {
    {0, "BLACKBODY", 0, N_("Blackbody"), N_("Physical blackbody color mapped from temperature")},
    {1, "COLOR_RAMP", 0, N_("Color Ramp"), N_("Custom 3-stop gradient (Edge, Mid, Core colors)")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void fill_ramp_lut(float lut[32][3],
                          const float3 &c_edge,
                          const float3 &c_mid,
                          const float3 &c_core,
                          const float mid_pos)
{
  const float mp = std::clamp(mid_pos, 0.05f, 0.95f);
  for (int i = 0; i < 32; ++i) {
    const float t = float(i) / 31.0f;
    float3 c;
    if (t <= mp) {
      const float s = t / mp;
      c = math::interpolate(c_edge, c_mid, s);
    }
    else {
      const float s = (t - mp) / (1.0f - mp);
      c = math::interpolate(c_mid, c_core, s);
    }
    lut[i][0] = std::max(0.0f, c.x);
    lut[i][1] = std::max(0.0f, c.y);
    lut[i][2] = std::max(0.0f, c.z);
  }
}

class PyroShadingDisplaySource final : public bke::volume_grid::VolumeGpuDisplaySource {
 private:
  std::shared_ptr<const bke::volume_grid::VolumeGpuDisplaySource> inner_;
  bke::volume_grid::VolumeGpuShadingParams shading_;

 public:
  PyroShadingDisplaySource(std::shared_ptr<const bke::volume_grid::VolumeGpuDisplaySource> inner,
                           const bke::volume_grid::VolumeGpuShadingParams &shading)
      : inner_(std::move(inner)), shading_(shading)
  {
  }

  std::shared_ptr<const bke::volume_grid::VolumeGpuDisplaySource> inner_shared() const
  {
    return inner_;
  }

  bool get_desc(bke::volume_grid::VolumeGpuDisplayDesc &r_desc) const override
  {
    return inner_ ? inner_->get_desc(r_desc) : false;
  }

  bool copy_to_gl_pbo(int64_t gl_pbo_handle, size_t byte_size) const override
  {
    return inner_ ? inner_->copy_to_gl_pbo(gl_pbo_handle, byte_size) : false;
  }

  bool copy_to_vk_buffer(int64_t vk_win32_handle,
                         size_t alloc_size,
                         size_t byte_size) const override
  {
    return inner_ ? inner_->copy_to_vk_buffer(vk_win32_handle, alloc_size, byte_size) : false;
  }

  bool copy_to_mapped_pbo(void *mapped_ptr, size_t byte_size) const override
  {
    return inner_ ? inner_->copy_to_mapped_pbo(mapped_ptr, byte_size) : false;
  }

  const void *brick_pool_handle() const override
  {
    return inner_ ? inner_->brick_pool_handle() : nullptr;
  }

  bool get_brick_domain(float r_domain_min[3],
                        float r_domain_max[3],
                        int &r_resolution,
                        float &r_detail) const override
  {
    return inner_ ? inner_->get_brick_domain(r_domain_min, r_domain_max, r_resolution, r_detail) :
                    false;
  }

  bool get_shading_params(bke::volume_grid::VolumeGpuShadingParams &r_params) const override
  {
    r_params = shading_;
    return true;
  }

  const VolumeGpuDisplaySource *unwrap_base_source() const override
  {
    return inner_ ? inner_->unwrap_base_source() : this;
  }

  int brick_channel_index() const override
  {
    return inner_ ? inner_->brick_channel_index() : -1;
  }

  bool sample_points_gpu(const int interpolation,
                         const float *positions_xyz,
                         const int count,
                         float *r_values) const override
  {
    return inner_ ? inner_->sample_points_gpu(interpolation, positions_xyz, count, r_values) :
                    false;
  }

  bool scatter_points_gpu(const int mode,
                          const float density_or_threshold,
                          const float spacing_xyz[3],
                          const int seed,
                          const int max_points,
                          std::vector<float> &r_positions_xyz) const override
  {
    return inner_ ? inner_->scatter_points_gpu(
                        mode, density_or_threshold, spacing_xyz, seed, max_points, r_positions_xyz) :
                    false;
  }
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Geometry>("Volume"_ustr)
      .supported_type(GeometryComponent::Type::Volume)
      .description("Pyro Volume from Pyro Extract Volume to shade in the 3D Viewport");
  b.add_output<decl::Geometry>("Volume"_ustr)
      .propagate_all_geometry()
      .align_with_previous()
      .description("Shaded Pyro Volume with live Solid and EEVEE viewport look controls");

  b.add_input<decl::Menu>("Preset"_ustr)
      .static_items(bake_preset_items)
      .default_value(MenuValue(0))
      .optional_label()
      .description(
          "Viewport look preset (Custom uses all panel parameters below; named presets apply "
          "curated Pyro look profiles)");

  {
    auto &smoke = b.add_panel("Smoke"_ustr)
                      .default_closed(false)
                      .description("Smoke albedo color, optical density, self-shadowing, and haze cutoff");
    smoke.add_input<decl::Bool>("Enable Smoke"_ustr)
        .default_value(true)
        .panel_toggle()
        .description("Enable smoke scattering and absorption in viewport preview")
        .usage_by_menu("Preset"_ustr, 0);
    smoke.add_input<decl::Color>("Color"_ustr, "Smoke Color"_ustr)
        .default_value(ColorGeometry4f(0.55f, 0.56f, 0.58f, 1.0f))
        .description(
            "WYSIWYG smoke albedo (dark = explosion soot, mid gray = fine smoke, bright white = "
            "dry ice / steam with automatic soft multiple scattering)")
        .usage_by_menu("Preset"_ustr, 0);
    smoke.add_input<decl::Float>("Density"_ustr, "Density Scale"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(10.0f)
        .description("Smoke thickness (0.3 = wispy smoke, 1.0 = balanced, 2.5+ = thick dry-ice/soot)")
        .usage_by_menu("Preset"_ustr, 0);
    smoke.add_input<decl::Float>("Shadow"_ustr, "Shadow Density"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(5.0f)
        .description(
            "Self-shadowing contrast relative to Density (0.3 = airy/milky, 1.0 = natural, 1.5+ = "
            "deep dark billows)")
        .usage_by_menu("Preset"_ustr, 0);
    smoke.add_input<decl::Float>("Cutoff"_ustr, "Density Min"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("Trim faint low-density background haze below this threshold")
        .usage_by_menu("Preset"_ustr, 0);
  }

  {
    auto &fire = b.add_panel("Fire"_ustr)
                     .default_closed(false)
                     .description(
                         "Fire brightness, source field, edge sharpness, and Blackbody or Color "
                         "Ramp mapping");
    fire.add_input<decl::Bool>("Enable Fire"_ustr)
        .default_value(true)
        .panel_toggle()
        .description("Enable fire and blackbody emission in viewport preview")
        .usage_by_menu("Preset"_ustr, 0);
    fire.add_input<decl::Float>("Intensity"_ustr, "Fire Intensity"_ustr)
        .default_value(1.2f)
        .min(0.0f)
        .max(10.0f)
        .description("Fire emission brightness (1.0 = natural bright fire, decoupled from Smoke Density)")
        .usage_by_menu("Preset"_ustr, 0);
    fire.add_input<decl::Menu>("Source"_ustr, "Source Field"_ustr)
        .static_items(fire_source_items)
        .default_value(MenuValue(0))
        .optional_label()
        .description("Simulation field driving fire (Flame = open fire, Combustion = explosion core)")
        .usage_by_menu("Preset"_ustr, 0);
    fire.add_input<decl::Float>("Threshold"_ustr, "Range Min"_ustr)
        .default_value(0.15f)
        .min(0.0f)
        .max(2.0f)
        .description("Lower field cutoff below which fire fades cleanly to zero")
        .usage_by_menu("Preset"_ustr, 0);
    fire.add_input<decl::Float>("Sharpness"_ustr, "Edge Sharpness"_ustr)
        .default_value(1.25f)
        .min(0.2f)
        .max(4.0f)
        .description("Flame edge crispness and core concentration (higher = sharper tongues)")
        .usage_by_menu("Preset"_ustr, 0);
    fire.add_input<decl::Menu>("Color Mode"_ustr)
        .static_items(fire_color_mode_items)
        .default_value(MenuValue(0))
        .optional_label()
        .description("Physical Blackbody temperature or custom 3-stop Color Ramp")
        .usage_by_menu("Preset"_ustr, 0);
    fire.add_input<decl::Float>("Temperature"_ustr)
        .default_value(1400.0f)
        .min(500.0f)
        .max(4000.0f)
        .description("Blackbody peak temperature in Kelvin (900 = deep ember, 1400 = golden fire, 2200 = white-hot)")
        .usage_by_menu("Color Mode"_ustr, 0);
    fire.add_input<decl::Color>("Edge Color"_ustr)
        .default_value(ColorGeometry4f(0.85f, 0.08f, 0.01f, 1.0f))
        .description("Flame color at the outer reaction edge (Color Ramp mode)")
        .usage_by_menu("Color Mode"_ustr, 1);
    fire.add_input<decl::Color>("Mid Color"_ustr)
        .default_value(ColorGeometry4f(1.0f, 0.42f, 0.03f, 1.0f))
        .description("Flame color in the mid-body region (Color Ramp mode)")
        .usage_by_menu("Color Mode"_ustr, 1);
    fire.add_input<decl::Color>("Core Color"_ustr)
        .default_value(ColorGeometry4f(1.0f, 0.94f, 0.65f, 1.0f))
        .description("Flame color in the hottest inner core (Color Ramp mode)")
        .usage_by_menu("Color Mode"_ustr, 1);
    fire.add_input<decl::Float>("Mid Position"_ustr)
        .default_value(0.45f)
        .min(0.05f)
        .max(0.95f)
        .subtype(PROP_FACTOR)
        .description("Normalized position of the Mid Color stop between Edge and Core")
        .usage_by_menu("Color Mode"_ustr, 1);
  }

  {
    auto &scatter = b.add_panel("Scatter"_ustr)
                        .default_closed(true)
                        .description("Internal fire-light scattering illuminating surrounding smoke");
    scatter.add_input<decl::Bool>("Enable Scatter"_ustr)
        .default_value(true)
        .panel_toggle()
        .description("Enable fire glow scattering into neighboring smoke")
        .usage_by_menu("Preset"_ustr, 0);
    scatter.add_input<decl::Float>("Intensity"_ustr, "Scatter Intensity"_ustr)
        .default_value(0.8f)
        .min(0.0f)
        .max(5.0f)
        .description("Strength of internal fire glow scattering across smoke")
        .usage_by_menu("Preset"_ustr, 0);
    scatter.add_input<decl::Color>("Color"_ustr, "Scatter Color"_ustr)
        .default_value(ColorGeometry4f(1.0f, 0.30f, 0.04f, 1.0f))
        .description("Tint of the fire light scattered through surrounding smoke")
        .usage_by_menu("Preset"_ustr, 0);
    scatter.add_input<decl::Float>("Radius"_ustr, "Scatter Radius"_ustr)
        .default_value(0.15f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("Falloff distance of fire-to-smoke scattering glow")
        .usage_by_menu("Preset"_ustr, 0);
  }

  {
    auto &lighting = b.add_panel("Lighting"_ustr)
                         .default_closed(true)
                         .description("Viewport key/ambient lighting balance and raymarch quality");
    lighting.add_input<decl::Float>("Key Light"_ustr, "Light Scale"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(5.0f)
        .description("Brightness multiplier for directional sun/key light on smoke");
    lighting.add_input<decl::Float>("Ambient"_ustr, "Ambient Scale"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(5.0f)
        .description("Brightness multiplier for ambient sky fill lifting smoke shadows");
    lighting.add_input<decl::Float>("Steps"_ustr, "Quality Steps"_ustr)
        .default_value(176.0f)
        .min(48.0f)
        .max(384.0f)
        .description("Target raymarch step count across the volume domain (higher = finer detail)");
  }
}

static void apply_preset_params(const int preset,
                                bke::volume_grid::VolumeGpuShadingParams &sh)
{
  if (preset == 1) {
    /* Fire: vivid luminous bright golden-orange campfire/wood flame with incandescent yellow-white
     * heart, crisp cool blue-violet outer reaction sheath, and subtle clean dark smoke wisps. */
    sh.enable_smoke = true;
    sh.smoke_color[0] = 0.12f;
    sh.smoke_color[1] = 0.118f;
    sh.smoke_color[2] = 0.115f;
    sh.density_scale = 0.065f * 16.0f;
    sh.shadow_density = 0.065f * 0.50f * 32.0f;
    sh.density_min = 0.05f;
    sh.density_max = 1.0f;
    sh.enable_fire = true;
    sh.fire_source = 0; /* Flame (with automatic cool blue-violet outer reaction rim) */
    sh.fire_color_mode = 0; /* Calibrated HDR Blackbody */
    sh.fire_intensity = 4.20f;
    sh.fire_temp_scale = 1620.0f / 1450.0f;
    sh.fire_range_min = 0.14f;
    sh.fire_range_max = 0.14f + 1.05f;
    sh.fire_sharpness = 1.25f;
    sh.enable_scatter = true;
    sh.scatter_intensity = 0.65f;
    sh.scatter_color[0] = 1.0f;
    sh.scatter_color[1] = 0.25f;
    sh.scatter_color[2] = 0.01f;
    sh.scatter_radius = 0.14f;
  }
  else if (preset == 2) {
    /* Explosion: very thick, heavy, opaque billowing charcoal-black soot clouds with blazing
     * incandescent golden-yellow & vivid orange fire erupting violently out of the interior core
     * and deep crevices. */
    sh.enable_smoke = true;
    sh.smoke_color[0] = 0.095f;
    sh.smoke_color[1] = 0.090f;
    sh.smoke_color[2] = 0.088f;
    sh.density_scale = 5.40f * 16.0f;
    sh.shadow_density = 5.40f * 1.35f * 32.0f;
    sh.density_min = 0.018f;
    sh.density_max = 1.0f;
    sh.enable_fire = true;
    sh.fire_source = 2; /* Combustion (thick opaque black outer soot + blazing core fissures) */
    sh.fire_color_mode = 0; /* Calibrated HDR Blackbody (vivid orange -> blazing yellow-white) */
    sh.fire_intensity = 4.40f;
    sh.fire_temp_scale = 1780.0f / 1450.0f;
    sh.fire_range_min = 0.48f;
    sh.fire_range_max = 0.48f + 1.15f;
    sh.fire_sharpness = 1.65f;
    sh.enable_scatter = true;
    sh.scatter_intensity = 0.90f;
    sh.scatter_color[0] = 1.0f;
    sh.scatter_color[1] = 0.24f;
    sh.scatter_color[2] = 0.012f;
    sh.scatter_radius = 0.16f;
  }
  else if (preset == 3) {
    /* Fine Smoke: delicate translucent silky cigarette / incense wisps, pure smoke without fire. */
    sh.enable_smoke = true;
    sh.smoke_color[0] = 0.70f;
    sh.smoke_color[1] = 0.78f;
    sh.smoke_color[2] = 0.88f;
    sh.density_scale = 0.22f * 16.0f;
    sh.shadow_density = 0.22f * 0.30f * 32.0f;
    sh.density_min = 0.0f;
    sh.density_max = 1.0f;
    sh.enable_fire = false;
    sh.fire_intensity = 0.0f;
    sh.enable_scatter = false;
    sh.scatter_intensity = 0.0f;
  }
  else if (preset == 4) {
    /* Dense Smoke: thick heavy dry-ice / stage fog with luminous soft white multiple scattering. */
    sh.enable_smoke = true;
    sh.smoke_color[0] = 0.90f;
    sh.smoke_color[1] = 0.93f;
    sh.smoke_color[2] = 0.96f;
    sh.density_scale = 2.80f * 16.0f;
    sh.shadow_density = 2.80f * 0.35f * 32.0f;
    sh.density_min = 0.0f;
    sh.density_max = 1.0f;
    sh.enable_fire = false;
    sh.fire_intensity = 0.0f;
    sh.enable_scatter = false;
    sh.scatter_intensity = 0.0f;
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geo = params.extract_input<GeometrySet>("Volume"_ustr);
  if (!geo.has_volume()) {
    params.set_output("Volume"_ustr, std::move(geo));
    return;
  }

  const int preset = int(params.extract_input<MenuValue>("Preset"_ustr).value);

  bke::volume_grid::VolumeGpuShadingParams sh{};
  sh.active = true;
  sh.light_scale = std::max(0.0f, params.extract_input<float>("Light Scale"_ustr));
  sh.ambient_scale = std::max(0.0f, params.extract_input<float>("Ambient Scale"_ustr));
  sh.steps = std::clamp(params.extract_input<float>("Quality Steps"_ustr), 48.0f, 384.0f);

  if (preset != 0) {
    apply_preset_params(preset, sh);
  }
  else {
    sh.enable_smoke = params.extract_input<bool>("Enable Smoke"_ustr);
    const ColorGeometry4f sc = params.extract_input<ColorGeometry4f>("Smoke Color"_ustr);
    sh.smoke_color[0] = std::max(0.0f, sc.r);
    sh.smoke_color[1] = std::max(0.0f, sc.g);
    sh.smoke_color[2] = std::max(0.0f, sc.b);
    const float density = std::max(0.0f, params.extract_input<float>("Density Scale"_ustr));
    const float shadow = std::max(0.0f, params.extract_input<float>("Shadow Density"_ustr));
    sh.density_scale = density * 16.0f;
    sh.shadow_density = density * shadow * 32.0f;
    sh.density_min = std::max(0.0f, params.extract_input<float>("Density Min"_ustr));
    sh.density_max = 1.0f;

    sh.enable_fire = params.extract_input<bool>("Enable Fire"_ustr);
    sh.fire_intensity = std::max(0.0f, params.extract_input<float>("Fire Intensity"_ustr));
    sh.fire_source = std::clamp(int(params.extract_input<MenuValue>("Source Field"_ustr).value), 0, 2);
    sh.fire_range_min = std::max(0.0f, params.extract_input<float>("Range Min"_ustr));
    sh.fire_range_max = sh.fire_range_min + 1.65f;
    sh.fire_sharpness = std::clamp(params.extract_input<float>("Edge Sharpness"_ustr), 0.2f, 4.0f);
    sh.fire_color_mode = std::clamp(
        int(params.extract_input<MenuValue>("Color Mode"_ustr).value), 0, 1);
    const float temp_k = std::clamp(params.extract_input<float>("Temperature"_ustr), 500.0f, 4000.0f);
    sh.fire_temp_scale = temp_k / 1450.0f;
    const ColorGeometry4f c_edge = params.extract_input<ColorGeometry4f>("Edge Color"_ustr);
    const ColorGeometry4f c_mid = params.extract_input<ColorGeometry4f>("Mid Color"_ustr);
    const ColorGeometry4f c_core = params.extract_input<ColorGeometry4f>("Core Color"_ustr);
    const float mid_pos = params.extract_input<float>("Mid Position"_ustr);
    fill_ramp_lut(sh.fire_ramp_rgb,
                  float3(c_edge.r, c_edge.g, c_edge.b),
                  float3(c_mid.r, c_mid.g, c_mid.b),
                  float3(c_core.r, c_core.g, c_core.b),
                  mid_pos);

    sh.enable_scatter = params.extract_input<bool>("Enable Scatter"_ustr);
    sh.scatter_intensity = std::max(0.0f, params.extract_input<float>("Scatter Intensity"_ustr));
    const ColorGeometry4f scc = params.extract_input<ColorGeometry4f>("Scatter Color"_ustr);
    sh.scatter_color[0] = std::max(0.0f, scc.r);
    sh.scatter_color[1] = std::max(0.0f, scc.g);
    sh.scatter_color[2] = std::max(0.0f, scc.b);
    sh.scatter_radius = std::max(0.0f, params.extract_input<float>("Scatter Radius"_ustr));
  }

  /* Attach shading decorator directly to the Volume's density grid GPU display source
   * (zero CPU OpenVDB readback, zero voxel copy, live in both Solid and EEVEE viewports). */
  const Volume *vol = geo.get_volume();
  if (vol != nullptr) {
    const bke::VolumeGridData *d_grid = BKE_volume_grid_find(vol, "density");
    if (!d_grid) {
      d_grid = BKE_volume_grid_active_get_for_read(vol);
    }
    if (d_grid != nullptr) {
      std::shared_ptr<const bke::volume_grid::VolumeGpuDisplaySource> cur =
          d_grid->gpu_display_source();
      if (cur) {
        /* Avoid stacking wrappers when evaluated repeatedly on cached frames. */
        while (const auto *prev_sh = dynamic_cast<const PyroShadingDisplaySource *>(cur.get())) {
          cur = prev_sh->inner_shared();
        }
        if (cur) {
          d_grid->set_gpu_display_source(std::make_shared<PyroShadingDisplaySource>(cur, sh));
        }
      }
    }
  }

  params.set_output("Volume"_ustr, std::move(geo));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodePyroBakeVolume"_ustr, GEO_NODE_PYRO_BAKE_VOLUME);
  ntype.ui_name = "Pyro Lighting";
  ntype.ui_description =
      "Control live 3D Viewport (Solid & EEVEE) smoke, fire blackbody/color ramp, and scatter "
      "shading for Pyro volumes without CPU readback";
  ntype.enum_name_legacy = "PYRO_BAKE_VOLUME";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_pyro_bake_volume_cc
