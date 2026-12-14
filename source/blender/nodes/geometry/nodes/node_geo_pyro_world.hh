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
  Vector<PyroColliderData> colliders;
  PyroStateData state;
  GeometrySet volume;
  Map<std::string, GeometrySet> previous_collider_geos;
};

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
      sh.enable_dissipation = bundle_read_val<bool>(b, "Enable Dissipation", true);
      sh.density_dissipation = std::max(
          bundle_read_val<float>(b, "Density Dissipation", 0.15f), 0.0f);
      sh.temperature_dissipation = std::max(
          bundle_read_val<float>(b, "Temperature Dissipation", 0.35f), 0.0f);
      sh.fuel_dissipation = std::max(bundle_read_val<float>(b, "Fuel Dissipation", 0.0f), 0.0f);
      sh.flame_dissipation = std::max(bundle_read_val<float>(b, "Flame Dissipation", 1.5f), 0.0f);
      sh.velocity_dissipation = std::max(
          bundle_read_val<float>(b, "Velocity Dissipation", 0.02f), 0.0f);
      ext.shapings.append(sh);
      return;
    }
    if (t == "PyroCollider" || t == "FlipCollider") {
      PyroColliderData col;
      col.collider_key = bundle_read_val<std::string>(b, "Collider Key", "");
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
