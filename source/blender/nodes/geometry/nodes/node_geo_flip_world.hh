/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <set>
#include <string>

#include <fmt/format.h>

#include "BLI_bounds.hh"
#include "BLI_compute_context.hh"
#include "BLI_math_vector.hh"

#include "BKE_geometry_fields.hh"
#include "BKE_geometry_set.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_socket_value.hh"
#include "BKE_pointcloud.hh"
#include "BKE_volume.hh"

#include "NOD_geometry_exec.hh"
#include "NOD_geometry_nodes_bundle.hh"
#include "NOD_geometry_nodes_flip_bundles.hh"

#include "GEO_flip_solver.hh"
#include "GEO_flip_surface.hh"

namespace blender::nodes::flip_world {

inline constexpr StringRefNull key_fluid = "fluid";
inline constexpr StringRefNull key_domain = "flip_domain";
inline constexpr StringRefNull key_viscosity = "flip_viscosity";
inline constexpr StringRefNull key_surface_tension = "flip_surface_tension";
inline constexpr StringRefNull key_particle_control = "flip_particle_control";
inline constexpr StringRefNull key_state = "flip_state";
inline constexpr StringRefNull key_previous_colliders = "previous_colliders";
inline constexpr StringRefNull key_carried_world = "flip_carried_world";

inline constexpr StringRefNull prefix_source = "flip_source_";
inline constexpr StringRefNull prefix_boundary = "flip_boundary_";
inline constexpr StringRefNull prefix_collider = "flip_collider_";
inline constexpr StringRefNull prefix_force = "flip_force_";

inline uint64_t flip_compute_context_hash(const GeoNodeExecParams &params)
{
  const GeoNodesUserData *ud = params.user_data();
  if (ud && ud->compute_context) {
    return ud->compute_context->hash().hash();
  }
  return 0;
}

inline std::string make_unique_flip_key(const StringRef prefix, const GeoNodeExecParams &params)
{
  const uint32_t node_id = uint32_t(params.node().identifier);
  const uint64_t ctx_hash = flip_compute_context_hash(params);
  return fmt::format("{}{:08x}_{:016x}", prefix, node_id, ctx_hash);
}

template<typename T>
inline void bundle_set_val(Bundle &bundle,
                           const StringRef key,
                           const eNodeSocketDatatype stype,
                           const T &value)
{
  const bke::bNodeSocketType *type = bke::node_socket_type_find_static(stype);
  BLI_assert(type);
  if (!Bundle::is_valid_path(key)) {
    BLI_assert_unreachable();
    return;
  }
  bundle.add_path_override(key, BundleItemSocketValue{type, bke::SocketValueVariant::from(value)});
}

inline void bundle_set_variant(Bundle &bundle,
                               const StringRef key,
                               const eNodeSocketDatatype stype,
                               bke::SocketValueVariant value)
{
  const bke::bNodeSocketType *type = bke::node_socket_type_find_static(stype);
  BLI_assert(type);
  if (!Bundle::is_valid_path(key)) {
    BLI_assert_unreachable();
    return;
  }
  bundle.add_path_override(key, BundleItemSocketValue{type, std::move(value)});
}

inline void bundle_set_type(Bundle &bundle, const StringRefNull type_name)
{
  const bke::bNodeSocketType *type = bke::node_socket_type_find_static(SOCK_STRING);
  BLI_assert(type);
  bundle.add_override(
      Bundle::type_item_name(),
      BundleItemSocketValue{type, bke::SocketValueVariant::from(std::string(type_name))});
}

inline void bundle_set_nested(Bundle &outer, const StringRef key, BundlePtr inner)
{
  const bke::bNodeSocketType *type = bke::node_socket_type_find_static(SOCK_BUNDLE);
  BLI_assert(type);
  if (!Bundle::is_valid_path(key)) {
    BLI_assert_unreachable();
    return;
  }
  outer.add_path_override(
      key, BundleItemSocketValue{type, bke::SocketValueVariant::from(std::move(inner))});
}

template<typename T>
inline T bundle_get_val(const Bundle &bundle, const StringRef key, const T &fallback)
{
  if (!Bundle::is_valid_path(key)) {
    BLI_assert_unreachable();
    return fallback;
  }
  const BundleItemValue *item = bundle.lookup_path(key);
  if (!item) {
    return fallback;
  }
  return item->as<T>().value_or(fallback);
}

inline std::optional<bke::SocketValueVariant> bundle_get_variant(const Bundle &bundle,
                                                                 const StringRef key)
{
  if (!Bundle::is_valid_path(key)) {
    BLI_assert_unreachable();
    return std::nullopt;
  }
  const BundleItemValue *item = bundle.lookup_path(key);
  if (!item) {
    return std::nullopt;
  }
  if (const auto *sv = std::get_if<BundleItemSocketValue>(&item->value)) {
    return sv->value;
  }
  return std::nullopt;
}

struct FlipDomainData {
  bool present = false;
  int bounds_mode = 0; /* 0 = Box, 1 = From Geometry */
  float3 domain_min = float3(-1.0f, -1.0f, 0.0f);
  float3 domain_max = float3(1.0f, 1.0f, 2.0f);
  bke::GeometrySet geometry;
  uint8_t closed_walls = geometry::FLIP_BOUND_ALL_CLOSED;
  float particle_separation = 0.03f;
  float grid_scale = 2.0f;
  bool kill_outside = true;
};

struct FlipSourceData {
  std::string source_key;
  bke::GeometrySet geometry;
  int emit_mode = 0;    /* 0 = Initial Fill, 1 = Continuous Emitter, 2 = Drain (Sink), 3 = Water Tank */
  int boundary_type = 0; /* 0 = None, 1 = Velocity, 2 = Pressure, 3 = Waterline */
  float3 velocity = float3(0.0f);
  float particle_separation = 0.0f;
  float jitter = 0.25f;
  float water_level = 0.0f;
  int fill_method = 0; /* 0 = Volume, 1 = Surface */
  bool enable_narrow_band = false;
  float narrow_band_width = 3.0f;
  bool override_viscosity = false;
  float viscosity = 0.0f;
  bool override_density = false;
  float density = 1000.0f;
  int packing = 0;
  int seed = 0;
  float3 domain_min = float3(-1.0f, -1.0f, 0.0f);
  float3 domain_max = float3(1.0f, 1.0f, 2.0f);
};

struct FlipColliderData {
  std::string collider_key;
  bke::GeometrySet geometry;
  bke::GeometrySet previous_geometry;
  bool enable = true;
  int motion_mode = 0; /* 0 = Auto, 1 = Static, 2 = Animated */
  float friction = 0.0f;
  float bounce = 0.0f;
  float stick = 0.0f;
  bool kill_particles = false;
  float solid_offset = 0.0f;
  bool volume_collide = false;
  float voxel_size = 0.05f;
};

struct FlipForceData {
  bool enable = true;
  int mode = 0; /* 0 = Gravity & Drag, 1 = Custom Field, 2 = Volume Force */
  float3 gravity = float3(0.0f, 0.0f, -9.81f);
  float drag = 0.0f;
  float vorticity_confinement = 0.0f;
  bke::SocketValueVariant custom_force;
  bool has_custom_force = false;
  bke::GeometrySet volume_force;
  float strength = 1.0f;
};

struct FlipViscosityData {
  bool present = false;
  bool enable = false;
  bke::SocketValueVariant viscosity;
  bool has_viscosity = false;
  float wall_slip = 0.0f;
  int max_iterations = 150;
  float tolerance = 1.0e-4f;
  bool pre_project = false;
};

struct FlipSurfaceTensionData {
  bool present = false;
  bool enable = false;
  float surface_tension = 0.0f;
  float curvature_blur = 0.5f;
  float blur_radius = 2.0f;
};

struct FlipParticleControlData {
  bool present = false;
  bool enable_reseeding = false;
  int min_particles_per_cell = 4;
  int target_particles_per_cell = 8;
  int max_particles_per_cell = 16;
  bool enable_separation = false;
  float separation_strength = 1.0f;
  bool detect_droplets = false;
  bool enable_narrow_band = false;
  float narrow_band_width = 3.0f;
};

struct FlipWorldStateData {
  bool present = false;
  int step_index = 0;
  float last_time = 0.0f;
  int total_substeps = 0;
  int last_p_iter = 0;
  std::set<std::string> seeded_sources;
};

struct FlipWorldExtracted {
  FlipDomainData domain;
  Vector<FlipSourceData> sources;
  Vector<bke::GeometrySet> boundaries;
  Vector<FlipColliderData> colliders;
  Vector<FlipForceData> forces;
  FlipViscosityData viscosity;
  FlipSurfaceTensionData surface_tension;
  FlipParticleControlData particle_control;
  FlipWorldStateData state;
  bke::GeometrySet fluid;
  BundlePtr previous_colliders;
};

inline std::set<std::string> parse_seeded_sources(const StringRef text)
{
  std::set<std::string> out;
  size_t start = 0;
  while (start < size_t(text.size())) {
    const size_t sep = text.find('\n', start);
    const StringRef token = (sep == StringRef::not_found) ?
                                text.substr(start) :
                                text.substr(start, sep - start);
    if (!token.is_empty()) {
      out.insert(std::string(token));
    }
    if (sep == StringRef::not_found) {
      break;
    }
    start = sep + 1;
  }
  return out;
}

inline std::string serialize_seeded_sources(const std::set<std::string> &keys)
{
  std::string out;
  bool first = true;
  for (const std::string &k : keys) {
    if (!first) {
      out.push_back('\n');
    }
    first = false;
    out.append(k);
  }
  return out;
}

inline FlipWorldExtracted extract_flip_world(const Bundle *world)
{
  FlipWorldExtracted res;
  if (!world) {
    return res;
  }

  if (const BundleItemValue *fluid_item = world->lookup_path(key_fluid)) {
    res.fluid = fluid_item->as<bke::GeometrySet>().value_or(bke::GeometrySet());
  }
  if (const BundleItemValue *prev_col_item = world->lookup_path(key_previous_colliders)) {
    res.previous_colliders = prev_col_item->as<BundlePtr>().value_or(nullptr);
  }

  auto read_bundle_typed = [&](const Bundle &b) {
    const std::optional<StringRef> btype = b.type();
    if (!btype.has_value()) {
      return;
    }
    const StringRef t = *btype;
    if (t == "FlipDomain" && !res.domain.present) {
      res.domain.present = true;
      res.domain.bounds_mode = bundle_get_val<int>(b, "Bounds Mode", 0);
      res.domain.domain_min = bundle_get_val<float3>(b, "Domain Min", float3(-1.0f, -1.0f, 0.0f));
      res.domain.domain_max = bundle_get_val<float3>(b, "Domain Max", float3(1.0f, 1.0f, 2.0f));
      res.domain.geometry = bundle_get_val<bke::GeometrySet>(b, "Geometry", bke::GeometrySet());
      res.domain.closed_walls = uint8_t(
          bundle_get_val<int>(b, "Closed Walls", int(geometry::FLIP_BOUND_ALL_CLOSED)) & 0x3F);
      res.domain.particle_separation = std::max(
          bundle_get_val<float>(b, "Particle Separation", 0.03f), 1.0e-4f);
      res.domain.grid_scale = std::max(bundle_get_val<float>(b, "Grid Scale", 2.0f), 0.25f);
      res.domain.kill_outside = bundle_get_val<bool>(b, "Kill Outside", true);
    }
    else if (t == "FlipSource") {
      FlipSourceData s;
      s.source_key = bundle_get_val<std::string>(b, "Source Key", std::string());
      s.geometry = bundle_get_val<bke::GeometrySet>(b, "Geometry", bke::GeometrySet());
      s.emit_mode = bundle_get_val<int>(b, "Emit Mode", 0);
      s.boundary_type = bundle_get_val<int>(b, "Boundary Type", 0);
      s.velocity = bundle_get_val<float3>(b, "Velocity", float3(0.0f));
      s.particle_separation = bundle_get_val<float>(b, "Particle Separation", 0.0f);
      s.jitter = bundle_get_val<float>(b, "Jitter", 0.25f);
      s.water_level = bundle_get_val<float>(b, "Water Level", 0.0f);
      s.fill_method = bundle_get_val<int>(b, "Fill Method", 0);
      s.enable_narrow_band = bundle_get_val<bool>(b, "Enable Narrow Band", false);
      s.narrow_band_width = bundle_get_val<float>(b, "Narrow Band Width", 3.0f);
      s.override_viscosity = bundle_get_val<bool>(b, "Override Viscosity", false);
      s.viscosity = bundle_get_val<float>(b, "Viscosity", 0.0f);
      s.override_density = bundle_get_val<bool>(b, "Override Density", false);
      s.density = std::max(bundle_get_val<float>(b, "Density", 1000.0f), 1.0f);
      s.packing = bundle_get_val<int>(b, "Packing", 0);
      s.seed = bundle_get_val<int>(b, "Seed", 0);
      s.domain_min = bundle_get_val<float3>(b, "Domain Min", float3(-1.0f, -1.0f, 0.0f));
      s.domain_max = bundle_get_val<float3>(b, "Domain Max", float3(1.0f, 1.0f, 2.0f));
      res.sources.append(std::move(s));
    }
    else if (t == "FlipBoundary") {
      bke::GeometrySet bg = bundle_get_val<bke::GeometrySet>(b, "Geometry", bke::GeometrySet());
      if (!bg.is_empty()) {
        res.boundaries.append(std::move(bg));
      }
    }
    else if (t == "FlipCollider") {
      FlipColliderData c;
      c.collider_key = bundle_get_val<std::string>(b, "Collider Key", std::string());
      c.geometry = bundle_get_val<bke::GeometrySet>(b, "Geometry", bke::GeometrySet());
      c.previous_geometry = bundle_get_val<bke::GeometrySet>(
          b, "Previous Geometry", bke::GeometrySet());
      c.enable = bundle_get_val<bool>(b, "Enable", true);
      c.motion_mode = bundle_get_val<int>(b, "Motion Mode", 0);
      c.friction = bundle_get_val<float>(b, "Friction", 0.0f);
      c.bounce = bundle_get_val<float>(b, "Bounce", 0.0f);
      c.stick = bundle_get_val<float>(b, "Stick", 0.0f);
      c.kill_particles = bundle_get_val<bool>(b, "Kill Particles", false);
      c.solid_offset = bundle_get_val<float>(b, "Solid Offset", 0.0f);
      c.volume_collide = bundle_get_val<bool>(b, "Volume Collide", false);
      c.voxel_size = bundle_get_val<float>(b, "Voxel Size", 0.05f);
      res.colliders.append(std::move(c));
    }
    else if (t == "FlipForce") {
      FlipForceData f;
      f.enable = bundle_get_val<bool>(b, "Enable", true);
      f.mode = bundle_get_val<int>(b, "Mode", 0);
      f.gravity = bundle_get_val<float3>(b, "Gravity", float3(0.0f, 0.0f, -9.81f));
      f.drag = bundle_get_val<float>(b, "Drag", 0.0f);
      f.vorticity_confinement = bundle_get_val<float>(b, "Vorticity Confinement", 0.0f);
      if (std::optional<bke::SocketValueVariant> cf = bundle_get_variant(b, "Custom Force")) {
        f.custom_force = std::move(*cf);
        f.has_custom_force = true;
      }
      f.volume_force = bundle_get_val<bke::GeometrySet>(b, "Volume Force", bke::GeometrySet());
      f.strength = bundle_get_val<float>(b, "Strength", 1.0f);
      res.forces.append(std::move(f));
    }
    else if (t == "FlipViscosity" && !res.viscosity.present) {
      res.viscosity.present = true;
      res.viscosity.enable = bundle_get_val<bool>(b, "Enable", true);
      if (std::optional<bke::SocketValueVariant> vv = bundle_get_variant(b, "Viscosity")) {
        res.viscosity.viscosity = std::move(*vv);
        res.viscosity.has_viscosity = true;
      }
      res.viscosity.wall_slip = bundle_get_val<float>(b, "Wall Slip", 0.0f);
      res.viscosity.max_iterations = bundle_get_val<int>(b, "Max Iterations", 150);
      res.viscosity.tolerance = bundle_get_val<float>(b, "Tolerance", 1.0e-4f);
      res.viscosity.pre_project = bundle_get_val<bool>(b, "PreProject", false);
    }
    else if (t == "FlipSurfaceTension" && !res.surface_tension.present) {
      res.surface_tension.present = true;
      res.surface_tension.enable = bundle_get_val<bool>(b, "Enable", true);
      res.surface_tension.surface_tension = bundle_get_val<float>(b, "Surface Tension", 0.0f);
      res.surface_tension.curvature_blur = bundle_get_val<float>(b, "Curvature Blur", 0.5f);
      res.surface_tension.blur_radius = bundle_get_val<float>(b, "Blur Radius", 2.0f);
    }
    else if (t == "FlipParticleControl" && !res.particle_control.present) {
      res.particle_control.present = true;
      res.particle_control.enable_reseeding = bundle_get_val<bool>(b, "Enable Reseeding", true);
      res.particle_control.min_particles_per_cell = bundle_get_val<int>(
          b, "Min Particles Per Cell", 4);
      res.particle_control.target_particles_per_cell = bundle_get_val<int>(
          b, "Target Particles Per Cell", 8);
      res.particle_control.max_particles_per_cell = bundle_get_val<int>(
          b, "Max Particles Per Cell", 16);
      res.particle_control.enable_separation = bundle_get_val<bool>(
          b, "Enable Separation", false);
      res.particle_control.separation_strength = bundle_get_val<float>(
          b, "Separation Strength", 1.0f);
      res.particle_control.detect_droplets = bundle_get_val<bool>(b, "Detect Droplets", false);
      res.particle_control.enable_narrow_band = bundle_get_val<bool>(
          b, "Enable Narrow Band", false);
      res.particle_control.narrow_band_width = bundle_get_val<float>(
          b, "Narrow Band Width", 3.0f);
    }
    else if (t == "FlipState" && !res.state.present) {
      res.state.present = true;
      res.state.step_index = bundle_get_val<int>(b, "Step Index", 0);
      res.state.last_time = bundle_get_val<float>(b, "Last Time", 0.0f);
      res.state.total_substeps = bundle_get_val<int>(b, "Total Substeps", 0);
      res.state.last_p_iter = bundle_get_val<int>(b, "Last Pressure Iterations", 0);
      res.state.seeded_sources = parse_seeded_sources(
          bundle_get_val<std::string>(b, "Seeded Sources", std::string()));
    }
  };

  /* Handle case where someone plugs a typed bundle directly without Join Bundle.
   * Read live top-level keys first; fall back to `flip_carried_world` only for config types
   * not supplied on the current frame (so live per-frame nodes inside a Simulation Zone
   * override Frame-1 config cleanly without Duplicate keys warnings in NodeJoinBundle). */
  if (world->type().has_value()) {
    read_bundle_typed(*world);
  }
  else {
    BundlePtr carried_world_ptr;
    if (const std::optional<BundleKey> kcw = BundleKey::from_str(key_carried_world)) {
      carried_world_ptr = world->lookup<BundlePtr>(*kcw).value_or(nullptr);
    }
    foreach_nested_bundle_item(
        *world, [&](const Span<BundleKey> path, const BundleItemValue &value) {
          if (!path.is_empty() && StringRef(path[0].ustr().c_str()) == key_carried_world) {
            return;
          }
          if (const BundlePtr *child_ptr = value.as_pointer<BundlePtr>()) {
            if (*child_ptr) {
              read_bundle_typed(**child_ptr);
            }
          }
        });
    if (carried_world_ptr) {
      const bool had_sources = !res.sources.is_empty();
      const bool had_boundaries = !res.boundaries.is_empty();
      const bool had_colliders = !res.colliders.is_empty();
      const bool had_forces = !res.forces.is_empty();
      foreach_nested_bundle_item(
          *carried_world_ptr, [&](const Span<BundleKey> /*path*/, const BundleItemValue &value) {
            if (const BundlePtr *child_ptr = value.as_pointer<BundlePtr>()) {
              if (!*child_ptr) {
                return;
              }
              const std::optional<StringRef> bt = (*child_ptr)->type();
              if (!bt.has_value()) {
                return;
              }
              const StringRef t = *bt;
              if ((t == "FlipSource" && had_sources) ||
                  (t == "FlipBoundary" && had_boundaries) ||
                  (t == "FlipCollider" && had_colliders) ||
                  (t == "FlipForce" && had_forces))
              {
                return;
              }
              read_bundle_typed(**child_ptr);
            }
          });
    }
  }

  return res;
}

inline void write_flip_state_to_bundle(Bundle &world, const FlipWorldStateData &state)
{
  BundlePtr state_ptr = Bundle::create();
  Bundle &state_b = state_ptr.ensure_mutable_inplace();
  bundle_set_type(state_b, "FlipState");
  bundle_set_val<int>(state_b, "Step Index", SOCK_INT, state.step_index);
  bundle_set_val<float>(state_b, "Last Time", SOCK_FLOAT, state.last_time);
  bundle_set_val<int>(state_b, "Total Substeps", SOCK_INT, state.total_substeps);
  bundle_set_val<int>(state_b, "Last Pressure Iterations", SOCK_INT, state.last_p_iter);
  bundle_set_val<std::string>(
      state_b, "Seeded Sources", SOCK_STRING, serialize_seeded_sources(state.seeded_sources));
  bundle_set_nested(world, key_state, std::move(state_ptr));
}

inline bool resolve_domain_bounds(const FlipDomainData &domain,
                                  float3 &r_min,
                                  float3 &r_max)
{
  if (domain.bounds_mode == 1 && !domain.geometry.is_empty()) {
    if (std::optional<Bounds<float3>> bb = domain.geometry.compute_boundbox_without_instances()) {
      r_min = bb->min;
      r_max = bb->max;
      return true;
    }
  }
  r_min = domain.domain_min;
  r_max = domain.domain_max;
  for (int axis = 0; axis < 3; ++axis) {
    if (r_max[axis] <= r_min[axis]) {
      r_max[axis] = r_min[axis] + 1.0f;
    }
  }
  return false;
}

inline float estimate_mean_nn_separation(const PointCloud &pc)
{
  const Span<float3> positions = pc.positions();
  const int n = positions.size();
  if (n < 2) {
    return 0.03f;
  }
  const auto pscale_reader = pc.attributes().lookup<float>("pscale", AttrDomain::Point);
  if (pscale_reader) {
    const VArraySpan<float> pscale(pscale_reader.varray);
    if (!pscale.is_empty() && pscale[0] > 1.0e-5f) {
      return pscale[0] * 2.0f;
    }
  }
  /* Fast sample against first 64 points to estimate spacing without O(N^2) work. */
  const int probe = std::min(n, 64);
  double min_d2 = 1e18;
  for (int i = 0; i < std::min(probe, 8); ++i) {
    for (int j = i + 1; j < std::min(n, 256); ++j) {
      const float d2 = math::distance_squared(positions[i], positions[j]);
      if (d2 > 1.0e-10f && d2 < min_d2) {
        min_d2 = d2;
      }
    }
  }
  if (min_d2 < 1e17) {
    return std::clamp(float(std::sqrt(min_d2)), 0.002f, 0.5f);
  }
  return 0.03f;
}

}  // namespace blender::nodes::flip_world
