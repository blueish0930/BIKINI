/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

#include "BKE_compute_contexts.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"

#include "BLI_hash.hh"
#include "BLI_math_vector.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "GEO_pyro_solver.hh"
#include "GEO_realize_instances.hh"

#include "NOD_geometry_exec.hh"
#include "NOD_geometry_nodes_bundle.hh"

namespace blender::nodes::pyro_world {

inline constexpr StringRefNull prefix_domain = "pyro_domain_";
inline constexpr StringRefNull prefix_source = "pyro_source_";
inline constexpr StringRefNull prefix_combustion = "pyro_combustion_";
inline constexpr StringRefNull prefix_shaping = "pyro_shaping_";
inline constexpr StringRefNull prefix_collider = "pyro_collider_";

inline constexpr StringRefNull key_state = "PyroState";
inline constexpr StringRefNull key_volume = "Volume";
inline constexpr StringRefNull key_previous_colliders = "PyroPreviousColliders";
inline constexpr StringRefNull key_carried_world = "PyroCarriedWorld";

inline std::string make_unique_pyro_key(const StringRef prefix, const GeoNodeExecParams &params)
{
  uint64_t ctx_hash = 0;
  if (const ComputeContext *ctx = params.user_data() ? params.user_data()->compute_context :
                                                       nullptr)
  {
    ctx_hash = ctx->hash().hash();
  }
  const int32_t nid = std::abs(params.node().identifier);
  return std::string(prefix) + std::to_string(nid) + "_" + std::to_string(ctx_hash);
}

inline void bundle_set_type(Bundle &b, const StringRef type_name)
{
  if (const std::optional<BundleKey> k = BundleKey::from_str("Type")) {
    b.add_override(*k, std::string(type_name));
  }
}

template<typename T>
inline void bundle_set_val(Bundle &b,
                           const StringRef key_name,
                           const eNodeSocketDatatype sock_type,
                           const T &value)
{
  const std::optional<BundleKey> k = BundleKey::from_str(key_name);
  if (!k) {
    return;
  }
  const bke::bNodeSocketType *st = bke::node_socket_type_find_static(sock_type);
  if (!st) {
    return;
  }
  b.add_override(*k, BundleItemValue{BundleItemSocketValue{st, bke::SocketValueVariant::From(value)}});
}

inline void bundle_set_nested(Bundle &b, const StringRef key_name, BundlePtr child)
{
  if (const std::optional<BundleKey> k = BundleKey::from_str(key_name)) {
    b.add_override(*k, std::move(child));
  }
}

template<typename T>
inline T bundle_read_val(const Bundle &b, const StringRef key_name, const T &fallback)
{
  if (const std::optional<BundleKey> k = BundleKey::from_str(key_name)) {
    if (const std::optional<T> val = b.lookup<T>(*k)) {
      return *val;
    }
  }
  return fallback;
}

inline GeometrySet realize_geometry_for_pyro(GeometrySet geo)
{
  if (geo.is_empty()) {
    return geo;
  }
  if (geo.has_instances()) {
    geometry::RealizeInstancesOptions options;
    geo = geometry::realize_instances(std::move(geo), options).geometry;
  }
  geo.ensure_owns_direct_data();
  return geo;
}

struct PyroDomainData {
  bool present = false;
  int bounds_mode = 0; /* 0 = Box Size/Center, 1 = Geometry Bounds, 2 = Min/Max */
  float3 size = float3(4.0f, 4.0f, 4.0f);
  float3 center = float3(0.0f, 0.0f, 2.0f);
  float3 domain_min = float3(-2.0f, -2.0f, 0.0f);
  float3 domain_max = float3(2.0f, 2.0f, 4.0f);
  GeometrySet geometry;
  int closed_walls = 0;
  float voxel_size = 0.05f;
  bool ground_collision = true;
  float ground_height = 0.0f;
  bool clip_to_domain = true;
  int tile_padding = 1;
};

struct PyroSourceData {
  std::string source_key;
  bool enable = true;
  GeometrySet geometry;
  int shape = 0; /* 0 = Auto (Geom if linked else Sphere), 1 = Sphere, 2 = Box */
  int mode = 0;  /* 0 = Add, 1 = Maximum, 2 = Set */
  bool continuous = true;
  float3 center = float3(0.0f, 0.0f, 0.4f);
  float3 radius = float3(0.35f, 0.35f, 0.35f);
  float density = 1.0f;
  float temperature = 2.0f;
  float fuel = 1.0f;
  float flame = 0.0f;
  float divergence = 0.0f;
  float3 velocity = float3(0.0f);
  float radial_speed = 0.0f;
  float noise_amount = 0.25f;
  float noise_scale = 4.0f;
  float noise_speed = 1.0f;
  float seed = 0.0f;
  float falloff = 0.35f;
  float shell_thickness = 0.0f;

  /* Burst emitter fields (used when shape == 3). */
  int burst_preset = 0; /* 0 = Ground Blast, 1 = Column, 2 = Ground Burst, 3 = Airburst, 4 = Ground Explosion */
  float3 burst_origin = float3(0.0f, 0.0f, 0.3f);
  int burst_start_frame = 1;
  int burst_duration = 6;
  int burst_seed = 23;
  int burst_fragments = 12;
  float burst_scale = 0.78f;
  float burst_tilt = 14.0f;
  float burst_spread = 0.81f;
  float burst_impulse = 0.88f;
  float burst_smoke = 1.07f;
  float burst_fire = 0.70f;
  float burst_breakup = 1.32f;
  float burst_afterburn = 1.0f;
  int burst_centers = 3;
  int burst_stagger = 2;
  float burst_center_spread = 0.04f;
  int burst_trail_count = 11;
  int burst_trail_life = 9;
  float burst_trail_smoke = 0.42f;
  float burst_flame_life = 1.78f;
  float burst_burn_expansion = 0.70f;
  float burst_shredding = 5.0f;
  float burst_micro_detail = 1.14f;
};

struct PyroCombustionData {
  bool present = false;
  bool enable = true;
  float ignition_temp = 0.8f;
  float burn_rate = 3.5f;
  float burn_efficiency = 0.9f;
  float fuel_inefficiency = 0.05f;
  float heat_emit = 4.5f;
  float smoke_emit = 1.5f;
  float expansion_rate = 1.8f;
  float flame_emit = 1.5f;
  float flame_decay = 4.0f;
  float cooling_rate = 0.5f;
  float ambient_temp = 0.0f;
};

struct PyroColliderData {
  std::string collider_key;
  std::string source_object_name;
  bool source_transform_relative = true;
  bool from_carried_world = false;
  bool enable = true;
  GeometrySet geometry;
  GeometrySet previous_geometry;
  int motion_mode = 0; /* 0 = Auto, 1 = Static, 2 = Animated */
  float friction = 0.0f;
  float solid_offset = 0.0f;
  bool volume_collide = false;
  float voxel_size = 0.05f;
};

struct PyroStateData {
  bool present = false;
  int step_index = 0;
  float last_time = 0.0f;
  int total_substeps = 0;
  int last_pressure_iterations = 0;
  int cache_salt = 0;
};

struct PyroWorldExtracted {
  PyroDomainData domain;
  Vector<PyroSourceData> sources;
  Vector<PyroCombustionData> combustions;
  Vector<geometry::PyroShapingSettings> shapings;
  Vector<geometry::PyroShapingSettings> combined_shapings;
  Vector<geometry::PyroShapingSettings> dedicated_shapings;
  Vector<PyroColliderData> colliders;
  PyroStateData state;
  GeometrySet volume;
  Map<std::string, GeometrySet> previous_collider_geos;
};

inline void finalize_pyro_shapings(PyroWorldExtracted &ext)
{
  ext.shapings.clear();
  bool has_ded_buoy = false;
  bool has_ded_vort = false;
  bool has_ded_turb = false;
  bool has_ded_dist = false;
  bool has_ded_diss = false;
  for (const geometry::PyroShapingSettings &d : ext.dedicated_shapings) {
    has_ded_buoy |= d.enable_buoyancy;
    has_ded_vort |= d.enable_vorticity;
    has_ded_turb |= d.enable_turbulence;
    has_ded_dist |= d.enable_disturbance;
    has_ded_diss |= d.enable_dissipation;
  }
  for (geometry::PyroShapingSettings sh : ext.combined_shapings) {
    if (has_ded_buoy) {
      sh.enable_buoyancy = false;
    }
    if (has_ded_vort) {
      sh.enable_vorticity = false;
    }
    if (has_ded_turb) {
      sh.enable_turbulence = false;
    }
    if (has_ded_dist) {
      sh.enable_disturbance = false;
    }
    if (has_ded_diss) {
      sh.enable_dissipation = false;
    }
    ext.shapings.append(sh);
  }
  for (const geometry::PyroShapingSettings &d : ext.dedicated_shapings) {
    ext.shapings.append(d);
  }
}

inline void resolve_domain_bounds(const PyroDomainData &dom, float3 &r_min, float3 &r_max)
{
  if (dom.bounds_mode == 1 && !dom.geometry.is_empty()) {
    if (const std::optional<Bounds<float3>> b = dom.geometry.compute_boundbox_without_instances(false))
    {
      r_min = b->min;
      r_max = math::max(b->max, b->min + float3(dom.voxel_size * 4.0f));
      return;
    }
  }
  r_min = math::min(dom.domain_min, dom.domain_max);
  r_max = math::max(dom.domain_min, dom.domain_max);
  for (int i = 0; i < 3; ++i) {
    if (r_max[i] - r_min[i] < dom.voxel_size * 2.0f) {
      r_max[i] = r_min[i] + dom.voxel_size * 2.0f;
    }
  }
}

inline void parse_bundle_recursive(const Bundle &b, PyroWorldExtracted &ext)
{
  const std::optional<StringRef> btype_opt = b.type();
  if (btype_opt.has_value()) {
    const StringRef t = *btype_opt;
    if (t == "PyroDomain") {
      ext.domain.present = true;
      ext.domain.bounds_mode = bundle_read_val<int>(b, "Bounds Mode", 0);
      ext.domain.domain_min = bundle_read_val<float3>(b, "Domain Min", float3(-2.0f, -2.0f, 0.0f));
      ext.domain.domain_max = bundle_read_val<float3>(b, "Domain Max", float3(2.0f, 2.0f, 4.0f));
      ext.domain.geometry = bundle_read_val<GeometrySet>(b, "Geometry", GeometrySet());
      ext.domain.closed_walls = bundle_read_val<int>(b, "Closed Walls", 0);
      ext.domain.voxel_size = std::max(bundle_read_val<float>(b, "Voxel Size", 0.05f), 0.002f);
      ext.domain.ground_collision = bundle_read_val<bool>(b, "Ground Collision", true);
      ext.domain.ground_height = bundle_read_val<float>(b, "Ground Height", 0.0f);
      ext.domain.clip_to_domain = bundle_read_val<bool>(b, "Clip to Domain", true);
      ext.domain.tile_padding = std::clamp(bundle_read_val<int>(b, "Tile Padding", 1), 0, 3);
      return;
    }
    if (t == "PyroSource") {
      PyroSourceData src;
      src.source_key = bundle_read_val<std::string>(b, "Source Key", "");
      src.geometry = bundle_read_val<GeometrySet>(b, "Geometry", GeometrySet());
      src.enable = bundle_read_val<bool>(b, "Enable", true);
      src.shape = bundle_read_val<int>(b, "Shape", 0);
      src.mode = bundle_read_val<int>(b, "Emission Mode", 0);
      src.continuous = bundle_read_val<bool>(b, "Continuous", true);
      src.center = bundle_read_val<float3>(b, "Center", float3(0.0f, 0.0f, 0.4f));
      src.radius = math::max(bundle_read_val<float3>(b, "Radius", float3(0.35f)), float3(0.01f));
      src.density = bundle_read_val<float>(b, "Density", 1.0f);
      src.temperature = bundle_read_val<float>(b, "Temperature", 2.0f);
      src.fuel = bundle_read_val<float>(b, "Fuel", 1.0f);
      src.flame = bundle_read_val<float>(b, "Flame", 0.0f);
      src.divergence = bundle_read_val<float>(b, "Divergence", 0.0f);
      src.velocity = bundle_read_val<float3>(b, "Velocity", float3(0.0f));
      src.radial_speed = bundle_read_val<float>(b, "Radial Speed", 0.0f);
      src.noise_amount = std::max(bundle_read_val<float>(b, "Noise Amount", 0.25f), 0.0f);
      src.noise_scale = std::max(bundle_read_val<float>(b, "Noise Scale", 4.0f), 0.01f);
      src.noise_speed = bundle_read_val<float>(b, "Noise Speed", 1.0f);
      src.seed = bundle_read_val<float>(b, "Seed", 0.0f);
      src.falloff = std::clamp(bundle_read_val<float>(b, "Falloff", 0.35f), 0.01f, 0.99f);
      src.shell_thickness = std::max(bundle_read_val<float>(b, "Shell Thickness", 0.0f), 0.0f);
      src.burst_preset = std::clamp(bundle_read_val<int>(b, "Burst Preset", 0), 0, 4);
      src.burst_origin = bundle_read_val<float3>(b, "Burst Origin", float3(0.0f, 0.0f, 0.3f));
      src.burst_start_frame = bundle_read_val<int>(b, "Burst Start Frame", 1);
      src.burst_duration = std::clamp(bundle_read_val<int>(b, "Burst Duration", 6), 1, 120);
      src.burst_seed = std::clamp(bundle_read_val<int>(b, "Burst Seed", 23), 0, 65535);
      src.burst_fragments = std::clamp(bundle_read_val<int>(b, "Burst Fragments", 12), 0, 32);
      src.burst_scale = std::clamp(bundle_read_val<float>(b, "Burst Scale", 0.78f), 0.01f, 5.0f);
      src.burst_tilt = bundle_read_val<float>(b, "Burst Tilt", 14.0f);
      src.burst_spread = std::max(bundle_read_val<float>(b, "Burst Spread", 0.81f), 0.0f);
      src.burst_impulse = std::max(bundle_read_val<float>(b, "Burst Impulse", 0.88f), 0.0f);
      src.burst_smoke = std::max(bundle_read_val<float>(b, "Burst Smoke", 1.07f), 0.0f);
      src.burst_fire = std::max(bundle_read_val<float>(b, "Burst Fire", 0.70f), 0.0f);
      src.burst_breakup = std::clamp(bundle_read_val<float>(b, "Burst Breakup", 1.32f), 0.0f, 3.0f);
      src.burst_afterburn = std::clamp(bundle_read_val<float>(b, "Burst Afterburn", 1.0f), 0.0f, 3.0f);
      src.burst_centers = std::clamp(bundle_read_val<int>(b, "Burst Centers", 3), 1, 12);
      src.burst_stagger = std::clamp(bundle_read_val<int>(b, "Burst Stagger", 2), 0, 24);
      src.burst_center_spread = std::max(bundle_read_val<float>(b, "Burst Center Spread", 0.04f), 0.0f);
      src.burst_trail_count = std::clamp(bundle_read_val<int>(b, "Burst Trail Count", 11), 0, 48);
      src.burst_trail_life = std::clamp(bundle_read_val<int>(b, "Burst Trail Life", 9), 1, 120);
      src.burst_trail_smoke = std::max(bundle_read_val<float>(b, "Burst Trail Smoke", 0.42f), 0.0f);
      src.burst_flame_life = std::max(bundle_read_val<float>(b, "Burst Flame Life", 1.78f), 0.04f);
      src.burst_burn_expansion = std::max(bundle_read_val<float>(b, "Burst Burn Expansion", 0.70f), 0.0f);
      src.burst_shredding = std::max(bundle_read_val<float>(b, "Burst Shredding", 5.0f), 0.0f);
      src.burst_micro_detail = std::max(bundle_read_val<float>(b, "Burst Micro Detail", 1.14f), 0.0f);
      ext.sources.append(std::move(src));
      return;
    }
    if (t == "PyroCombustion") {
      PyroCombustionData c;
      c.present = true;
      c.enable = bundle_read_val<bool>(b, "Enable", true);
      c.ignition_temp = bundle_read_val<float>(b, "Ignition Temp", 0.8f);
      c.burn_rate = std::max(bundle_read_val<float>(b, "Burn Rate", 3.5f), 0.0f);
      c.burn_efficiency = std::max(bundle_read_val<float>(b, "Burn Efficiency", 0.9f), 0.0f);
      c.fuel_inefficiency = std::max(bundle_read_val<float>(b, "Fuel Inefficiency", 0.05f), 0.0f);
      c.heat_emit = std::max(bundle_read_val<float>(b, "Heat Emit", 4.5f), 0.0f);
      c.smoke_emit = std::max(bundle_read_val<float>(b, "Smoke Emit", 1.5f), 0.0f);
      c.expansion_rate = bundle_read_val<float>(b, "Expansion Rate", 1.8f);
      c.flame_emit = std::max(bundle_read_val<float>(b, "Flame Emit", 1.5f), 0.0f);
      c.flame_decay = std::max(bundle_read_val<float>(b, "Flame Decay", 4.0f), 0.0f);
      c.cooling_rate = std::max(bundle_read_val<float>(b, "Cooling Rate", 0.5f), 0.0f);
      c.ambient_temp = bundle_read_val<float>(b, "Ambient Temp", 0.0f);
      ext.combustions.append(c);
      return;
    }
    if (t == "PyroShaping") {
      geometry::PyroShapingSettings sh;
      sh.enable_buoyancy = bundle_read_val<bool>(b, "Enable Buoyancy", true);
      sh.buoyancy_lift = bundle_read_val<float>(b, "Buoyancy Lift", 3.5f);
      sh.density_weight = bundle_read_val<float>(b, "Density Weight", 0.4f);
      sh.up_axis = bundle_read_val<float3>(b, "Up Axis", float3(0.0f, 0.0f, 1.0f));
      sh.enable_vorticity = bundle_read_val<bool>(b, "Enable Vorticity", true);
      sh.vorticity = std::max(bundle_read_val<float>(b, "Vorticity", 0.35f), 0.0f);
      sh.enable_turbulence = bundle_read_val<bool>(b, "Enable Turbulence", false);
      sh.turbulence_strength = std::max(bundle_read_val<float>(b, "Turbulence Strength", 0.0f), 0.0f);
      sh.turbulence_scale = std::max(bundle_read_val<float>(b, "Turbulence Scale", 1.2f), 0.01f);
      sh.turbulence_octaves = std::clamp(bundle_read_val<int>(b, "Turbulence Octaves", 3), 1, 6);
      sh.turbulence_roughness = std::clamp(
          bundle_read_val<float>(b, "Turbulence Roughness", 0.5f), 0.1f, 0.95f);
      sh.turbulence_speed = bundle_read_val<float>(b, "Turbulence Speed", 1.0f);
      sh.turbulence_influence_temp = std::max(
          bundle_read_val<float>(b, "Temp Influence", 0.0f), 0.0f);
      sh.turbulence_influence_density = std::max(
          bundle_read_val<float>(b, "Density Influence", 0.5f), 0.0f);
      sh.enable_disturbance = bundle_read_val<bool>(b, "Enable Disturbance", false);
      sh.disturbance_strength = std::max(
          bundle_read_val<float>(b, "Disturbance Strength", 0.0f), 0.0f);
      sh.disturbance_scale = std::max(bundle_read_val<float>(b, "Disturbance Scale", 2.0f), 0.01f);
      sh.disturbance_threshold = std::max(
          bundle_read_val<float>(b, "Disturbance Threshold", 0.02f), 0.0f);
      sh.disturbance_octaves = std::clamp(bundle_read_val<int>(b, "Disturbance Octaves", 2), 1, 5);
      sh.disturbance_rotate_only = bundle_read_val<bool>(b, "Rotate Only", true);
      sh.disturbance_density_edge = bundle_read_val<bool>(b, "Density Edge", true);
      sh.shredding = std::max(bundle_read_val<float>(b, "Shredding", 0.0f), 0.0f);
      sh.micro_detail = std::max(bundle_read_val<float>(b, "Micro Detail", 1.0f), 0.0f);
      sh.enable_dissipation = bundle_read_val<bool>(b, "Enable Dissipation", true);
      sh.density_dissipation = std::max(
          bundle_read_val<float>(b, "Density Dissipation", 0.15f), 0.0f);
      sh.temperature_dissipation = std::max(
          bundle_read_val<float>(b, "Temperature Dissipation", 0.35f), 0.0f);
      sh.fuel_dissipation = std::max(bundle_read_val<float>(b, "Fuel Dissipation", 0.0f), 0.0f);
      sh.flame_dissipation = std::max(bundle_read_val<float>(b, "Flame Dissipation", 1.5f), 0.0f);
      sh.velocity_dissipation = std::max(
          bundle_read_val<float>(b, "Velocity Dissipation", 0.02f), 0.0f);
      ext.combined_shapings.append(sh);
      return;
    }
    if (t == "PyroBuoyancy") {
      geometry::PyroShapingSettings sh{};
      sh.enable_buoyancy = true;
      sh.enable_vorticity = false;
      sh.enable_turbulence = false;
      sh.enable_disturbance = false;
      sh.enable_dissipation = false;
      sh.buoyancy_lift = bundle_read_val<float>(b, "Buoyancy Lift", 3.5f);
      sh.density_weight = bundle_read_val<float>(b, "Density Weight", 0.4f);
      sh.up_axis = bundle_read_val<float3>(b, "Up Axis", float3(0.0f, 0.0f, 1.0f));
      sh.thermal_roll = std::clamp(bundle_read_val<float>(b, "Thermal Roll", 0.0f), 0.0f, 1.0f);
      sh.thermal_radius = std::max(bundle_read_val<float>(b, "Thermal Radius", 0.0f), 0.0f);
      ext.dedicated_shapings.append(sh);
      return;
    }
    if (t == "PyroVorticity") {
      geometry::PyroShapingSettings sh{};
      sh.enable_buoyancy = false;
      sh.enable_vorticity = true;
      sh.enable_turbulence = false;
      sh.enable_disturbance = false;
      sh.enable_dissipation = false;
      sh.vorticity = std::max(bundle_read_val<float>(b, "Strength", 0.35f), 0.0f);
      ext.dedicated_shapings.append(sh);
      return;
    }
    if (t == "PyroTurbulence") {
      geometry::PyroShapingSettings sh{};
      sh.enable_buoyancy = false;
      sh.enable_vorticity = false;
      sh.enable_turbulence = true;
      sh.enable_disturbance = false;
      sh.enable_dissipation = false;
      sh.turbulence_strength = std::max(bundle_read_val<float>(b, "Strength", 0.2f), 0.0f);
      sh.turbulence_scale = std::max(bundle_read_val<float>(b, "Scale", 1.2f), 0.01f);
      sh.turbulence_octaves = std::clamp(bundle_read_val<int>(b, "Octaves", 3), 1, 6);
      sh.turbulence_roughness = std::clamp(
          bundle_read_val<float>(b, "Roughness", 0.5f), 0.1f, 0.95f);
      sh.turbulence_speed = bundle_read_val<float>(b, "Speed", 1.0f);
      sh.turbulence_influence_temp = std::max(bundle_read_val<float>(b, "Temp Influence", 0.0f),
                                              0.0f);
      sh.turbulence_influence_density = std::max(
          bundle_read_val<float>(b, "Density Influence", 0.5f), 0.0f);
      ext.dedicated_shapings.append(sh);
      return;
    }
    if (t == "PyroDisturbance") {
      geometry::PyroShapingSettings sh{};
      sh.enable_buoyancy = false;
      sh.enable_vorticity = false;
      sh.enable_turbulence = false;
      sh.enable_disturbance = true;
      sh.enable_dissipation = false;
      sh.disturbance_strength = std::max(bundle_read_val<float>(b, "Strength", 0.25f), 0.0f);
      sh.disturbance_scale = std::max(bundle_read_val<float>(b, "Scale", 2.0f), 0.01f);
      sh.disturbance_threshold = std::max(bundle_read_val<float>(b, "Threshold", 0.02f), 0.0f);
      sh.disturbance_octaves = std::clamp(bundle_read_val<int>(b, "Octaves", 2), 1, 5);
      sh.disturbance_rotate_only = bundle_read_val<bool>(b, "Rotate Only", true);
      sh.disturbance_density_edge = bundle_read_val<bool>(b, "Density Edge", true);
      sh.shredding = std::max(bundle_read_val<float>(b, "Shredding", 0.0f), 0.0f);
      sh.micro_detail = std::max(bundle_read_val<float>(b, "Micro Detail", 1.0f), 0.0f);
      ext.dedicated_shapings.append(sh);
      return;
    }
    if (t == "PyroDissipation") {
      geometry::PyroShapingSettings sh{};
      sh.enable_buoyancy = false;
      sh.enable_vorticity = false;
      sh.enable_turbulence = false;
      sh.enable_disturbance = false;
      sh.enable_dissipation = true;
      sh.density_dissipation = std::max(bundle_read_val<float>(b, "Density", 0.15f), 0.0f);
      sh.temperature_dissipation = std::max(bundle_read_val<float>(b, "Temperature", 0.35f), 0.0f);
      sh.velocity_dissipation = std::max(bundle_read_val<float>(b, "Velocity", 0.02f), 0.0f);
      sh.fuel_dissipation = std::max(bundle_read_val<float>(b, "Fuel", 0.0f), 0.0f);
      sh.flame_dissipation = std::max(bundle_read_val<float>(b, "Flame", 1.5f), 0.0f);
      ext.dedicated_shapings.append(sh);
      return;
    }
    if (t == "PyroCollider" || t == "FlipCollider") {
      PyroColliderData col;
      col.collider_key = bundle_read_val<std::string>(b, "Collider Key", "");
      col.source_object_name = bundle_read_val<std::string>(b, "Source Object Name", "");
      col.source_transform_relative = bundle_read_val<bool>(
          b, "Source Transform Relative", true);
      col.geometry = bundle_read_val<GeometrySet>(b, "Geometry", GeometrySet());
      col.previous_geometry = bundle_read_val<GeometrySet>(b, "Previous Geometry", GeometrySet());
      col.enable = bundle_read_val<bool>(b, "Enable", true);
      col.motion_mode = bundle_read_val<int>(b, "Motion Mode", 0);
      col.friction = std::clamp(bundle_read_val<float>(b, "Friction", 0.0f), 0.0f, 1.0f);
      col.solid_offset = bundle_read_val<float>(b, "Solid Offset", 0.0f);
      col.volume_collide = bundle_read_val<bool>(b, "Volume Collide", false);
      col.voxel_size = std::max(bundle_read_val<float>(b, "Voxel Size", 0.05f), 1.0e-4f);
      ext.colliders.append(std::move(col));
      return;
    }
    if (t == "PyroState") {
      ext.state.present = true;
      ext.state.step_index = bundle_read_val<int>(b, "Step Index", 0);
      ext.state.last_time = bundle_read_val<float>(b, "Last Time", 0.0f);
      ext.state.total_substeps = bundle_read_val<int>(b, "Total Substeps", 0);
      ext.state.last_pressure_iterations = bundle_read_val<int>(
          b, "Last Pressure Iterations", 0);
      ext.state.cache_salt = bundle_read_val<int>(b, "Cache Salt", 0);
      return;
    }
  }

  /* Recurse into child bundles (handles Join Bundle and arbitrary nested Worlds). */
  for (const auto item : b.items()) {
    const StringRef key_str(item.key.ustr().c_str());
    if (key_str == key_carried_world || key_str == key_previous_colliders) {
      continue;
    }
    const std::optional<BundlePtr> sub = item.value.as<BundlePtr>();
    if (sub.has_value() && *sub) {
      parse_bundle_recursive(**sub, ext);
    }
  }
}

inline PyroWorldExtracted extract_pyro_world(const Bundle *world)
{
  PyroWorldExtracted ext;
  if (!world) {
    return ext;
  }
  if (const std::optional<BundleKey> kv = BundleKey::from_str(key_volume)) {
    if (const std::optional<GeometrySet> vol = world->lookup<GeometrySet>(*kv)) {
      ext.volume = *vol;
    }
  }
  if (const std::optional<BundleKey> kpc = BundleKey::from_str(key_previous_colliders)) {
    if (const std::optional<BundlePtr> prev_b = world->lookup<BundlePtr>(*kpc)) {
      if (*prev_b) {
        for (const auto item : (*prev_b)->items()) {
          if (const std::optional<GeometrySet> pg = item.value.as<GeometrySet>()) {
            ext.previous_collider_geos.add_overwrite(std::string(item.key.ustr().c_str()), *pg);
          }
        }
      }
    }
  }
  parse_bundle_recursive(*world, ext);
  finalize_pyro_shapings(ext);
  /* Fallback to carried-over World config when the user wired Domain/Sources/Colliders
   * before Simulation Input; any live per-frame nodes joined inside the Simulation Zone
   * take precedence cleanly regardless of Join Bundle socket order. */
  if (const std::optional<BundleKey> kcw = BundleKey::from_str(key_carried_world)) {
    if (const std::optional<BundlePtr> carried_b = world->lookup<BundlePtr>(*kcw)) {
      if (*carried_b) {
        PyroWorldExtracted carried;
        parse_bundle_recursive(**carried_b, carried);
        finalize_pyro_shapings(carried);
        if (!ext.domain.present && carried.domain.present) {
          ext.domain = carried.domain;
        }
        if (!carried.sources.is_empty()) {
          for (PyroSourceData &cs : carried.sources) {
            bool exists = false;
            if (!cs.source_key.empty()) {
              for (const PyroSourceData &es : ext.sources) {
                if (es.source_key == cs.source_key) {
                  exists = true;
                  break;
                }
              }
            }
            else if (!ext.sources.is_empty()) {
              exists = true;
            }
            if (!exists) {
              ext.sources.append(std::move(cs));
            }
          }
        }
        if (ext.combustions.is_empty() && !carried.combustions.is_empty()) {
          ext.combustions = std::move(carried.combustions);
        }
        if (ext.shapings.is_empty() && !carried.shapings.is_empty()) {
          ext.shapings = std::move(carried.shapings);
        }
        if (!carried.colliders.is_empty()) {
          for (PyroColliderData &cc : carried.colliders) {
            bool exists = false;
            if (!cc.collider_key.empty()) {
              for (const PyroColliderData &ec : ext.colliders) {
                if (ec.collider_key == cc.collider_key) {
                  exists = true;
                  break;
                }
              }
            }
            else if (!ext.colliders.is_empty()) {
              exists = true;
            }
            if (!exists) {
              cc.from_carried_world = true;
              ext.colliders.append(std::move(cc));
            }
          }
        }
      }
    }
  }
  return ext;
}

inline void write_pyro_state_to_bundle(Bundle &world, const PyroStateData &state)
{
  BundlePtr sb_ptr = Bundle::create();
  Bundle &sb = sb_ptr.ensure_mutable_inplace();
  bundle_set_type(sb, "PyroState");
  bundle_set_val<int>(sb, "Step Index", SOCK_INT, state.step_index);
  bundle_set_val<float>(sb, "Last Time", SOCK_FLOAT, state.last_time);
  bundle_set_val<int>(sb, "Total Substeps", SOCK_INT, state.total_substeps);
  bundle_set_val<int>(sb, "Last Pressure Iterations", SOCK_INT, state.last_pressure_iterations);
  bundle_set_val<int>(sb, "Cache Salt", SOCK_INT, state.cache_salt);
  sb.ensure_owns_direct_data();
  bundle_set_nested(world, key_state, std::move(sb_ptr));
}

}  // namespace blender::nodes::pyro_world
