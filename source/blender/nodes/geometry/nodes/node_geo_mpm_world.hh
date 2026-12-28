/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/**
 * Shared MPM World State Bundle helpers for the 7-Node Sparse MLS-MPM Simulation Suite
 * (Container, Material, Source, Collider, Force, Solver, Extract).
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>

#include <fmt/format.h>

#include "BLI_bounds.hh"
#include "BLI_compute_context.hh"
#include "BLI_math_vector.hh"
#include "BLI_string_ref.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "BKE_attribute.hh"
#include "BKE_geometry_set.hh"
#include "BKE_mesh.h"
#include "BKE_mesh.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_socket_value.hh"
#include "BKE_pointcloud.hh"

#include "GEO_mpm_solver.hh"
#include "GEO_realize_instances.hh"

#include "NOD_geometry_exec.hh"
#include "NOD_geometry_nodes_bundle.hh"
#include "NOD_geometry_nodes_mpm_bundles.hh"

namespace blender::nodes::mpm_world {

inline constexpr StringRefNull key_particles = "mpm_particles";
inline constexpr StringRefNull key_active_bricks = "mpm_active_bricks";
inline constexpr StringRefNull key_container = "mpm_container";
inline constexpr StringRefNull key_state = "mpm_state";
inline constexpr StringRefNull key_previous_colliders = "mpm_previous_colliders";
inline constexpr StringRefNull key_carried_world = "mpm_carried_world";
inline constexpr StringRefNull key_resident_handle = "__mpm_cuda_resident";

inline constexpr StringRefNull prefix_material = "mpm_mat_";
inline constexpr StringRefNull prefix_source = "mpm_src_";
inline constexpr StringRefNull prefix_collider = "mpm_col_";
inline constexpr StringRefNull prefix_force = "mpm_force_";

inline uint64_t mpm_compute_context_hash(const GeoNodeExecParams &params)
{
  const GeoNodesUserData *ud = params.user_data();
  if (ud && ud->compute_context) {
    return ud->compute_context->hash().hash();
  }
  return 0;
}

inline std::string make_unique_mpm_key(const StringRef prefix, const GeoNodeExecParams &params)
{
  const uint32_t node_id = uint32_t(params.node().identifier);
  const uint64_t ctx_hash = mpm_compute_context_hash(params);
  return fmt::format("{}{:08x}_{:016x}", prefix, node_id, ctx_hash);
}

inline bke::GeometrySet realize_geometry_for_mpm(bke::GeometrySet geo)
{
  if (geo.is_empty()) {
    return geo;
  }
  if (geo.has_instances()) {
    geometry::RealizeInstancesOptions opts;
    opts.keep_original_ids = true;
    opts.realize_instance_attributes = true;
    geo = geometry::realize_instances(std::move(geo), opts).geometry;
  }
  geo.ensure_owns_direct_data();
  return geo;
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

class MpmResidentBundleItem : public BundleItemInternalValueMixin {
 public:
  std::shared_ptr<const geometry::MpmResidentHandle> handle;

  explicit MpmResidentBundleItem(std::shared_ptr<const geometry::MpmResidentHandle> handle_in)
      : handle(std::move(handle_in))
  {
  }

  StringRefNull type_name() const override
  {
    return "MPM CUDA Resident State";
  }

 private:
  void delete_self() override
  {
    delete this;
  }
};

inline void write_resident_mpm_bundle(
    Bundle &world, std::shared_ptr<const geometry::MpmResidentHandle> handle)
{
  if (!handle) {
    if (const std::optional<BundleKey> key = BundleKey::from_str(key_resident_handle)) {
      world.remove(*key);
    }
    return;
  }
  auto *item = new MpmResidentBundleItem(std::move(handle));
  ImplicitSharingPtr<MpmResidentBundleItem> ptr{item};
  if (const std::optional<BundleKey> key = BundleKey::from_str(key_resident_handle)) {
    world.add_override(*key, std::move(ptr));
  }
}

inline std::shared_ptr<const geometry::MpmResidentHandle> read_resident_mpm_bundle(
    const Bundle &world)
{
  if (const std::optional<BundleKey> key = BundleKey::from_str(key_resident_handle)) {
    if (const auto item_opt = world.lookup<ImplicitSharingPtr<MpmResidentBundleItem>>(*key)) {
      if (*item_opt) {
        return (*item_opt)->handle;
      }
    }
  }
  return nullptr;
}

inline void write_mpm_material_to_bundle(Bundle &b,
                                         const std::string &mat_key,
                                         const geometry::MpmMaterialDesc &m)
{
  bundle_set_type(b, "MpmMaterial");
  bundle_set_val<std::string>(b, "Material Key", SOCK_STRING, mat_key);
  bundle_set_val<int>(b, "Material ID", SOCK_INT, m.material_id);
  bundle_set_val<std::string>(b, "Tag", SOCK_STRING, m.tag);
  bundle_set_val<int>(b, "Preset", SOCK_INT, int(m.preset));
  bundle_set_val<int>(b, "Elasticity Model", SOCK_INT, int(m.elasticity_model));
  bundle_set_val<float>(b, "Density", SOCK_FLOAT, m.density);
  bundle_set_val<float>(b, "Youngs Modulus", SOCK_FLOAT, m.youngs_modulus);
  bundle_set_val<float>(b, "Poissons Ratio", SOCK_FLOAT, m.poissons_ratio);
  bundle_set_val<float>(b, "Bulk Modulus", SOCK_FLOAT, m.bulk_modulus);
  bundle_set_val<float>(b, "Dynamic Viscosity", SOCK_FLOAT, m.dynamic_viscosity);
  bundle_set_val<float>(b, "Tensile Clamp", SOCK_FLOAT, m.tensile_clamp);
  bundle_set_val<float>(b, "Friction Angle", SOCK_FLOAT, m.friction_angle_deg);
  bundle_set_val<float>(b, "Cohesion", SOCK_FLOAT, m.cohesion);
  bundle_set_val<bool>(b, "Breakable Cohesion", SOCK_BOOLEAN, m.breakable_cohesion);
  bundle_set_val<float>(b, "Cohesion Break Strain", SOCK_FLOAT, m.cohesion_break_strain);
  bundle_set_val<float>(b, "Volume Correction", SOCK_FLOAT, m.volume_correction);
  bundle_set_val<float>(b, "Critical Compression", SOCK_FLOAT, m.critical_compression);
  bundle_set_val<float>(b, "Critical Stretch", SOCK_FLOAT, m.critical_stretch);
  bundle_set_val<float>(b, "Hardening", SOCK_FLOAT, m.hardening);
  bundle_set_val<float>(b, "Yield Stress", SOCK_FLOAT, m.yield_stress);
  bundle_set_val<bool>(b, "Enable Sleeping", SOCK_BOOLEAN, m.enable_sleeping);
  bundle_set_val<float>(b, "Sleep Velocity", SOCK_FLOAT, m.sleep_velocity);
  bundle_set_val<int>(b, "Sleep Frames", SOCK_INT, m.sleep_frames);
}

inline geometry::MpmMaterialDesc read_mpm_material_from_bundle(const Bundle &b)
{
  geometry::MpmMaterialDesc m;
  m.material_id = bundle_get_val<int>(b, "Material ID", 0);
  m.tag = bundle_get_val<std::string>(b, "Tag", std::string());
  m.preset = geometry::MpmMaterialPreset(
      std::clamp(bundle_get_val<int>(b, "Preset", int(m.preset)), 0, 4));
  m.elasticity_model = geometry::MpmElasticityModel(
      std::clamp(bundle_get_val<int>(b, "Elasticity Model", int(m.elasticity_model)), 0, 1));
  m.density = std::max(bundle_get_val<float>(b, "Density", m.density), 1.0f);
  m.youngs_modulus = std::max(bundle_get_val<float>(b, "Youngs Modulus", m.youngs_modulus), 1.0f);
  m.poissons_ratio = std::clamp(
      bundle_get_val<float>(b, "Poissons Ratio", m.poissons_ratio), 0.0f, 0.495f);
  m.bulk_modulus = std::max(bundle_get_val<float>(b, "Bulk Modulus", m.bulk_modulus), 1.0f);
  m.dynamic_viscosity = std::max(
      bundle_get_val<float>(b, "Dynamic Viscosity", m.dynamic_viscosity), 0.0f);
  m.tensile_clamp = std::max(bundle_get_val<float>(b, "Tensile Clamp", m.tensile_clamp), 0.0f);
  m.friction_angle_deg = std::clamp(
      bundle_get_val<float>(b, "Friction Angle", m.friction_angle_deg), 0.0f, 85.0f);
  m.cohesion = std::max(bundle_get_val<float>(b, "Cohesion", m.cohesion), 0.0f);
  m.breakable_cohesion = bundle_get_val<bool>(b, "Breakable Cohesion", m.breakable_cohesion);
  m.cohesion_break_strain = std::max(
      bundle_get_val<float>(b, "Cohesion Break Strain", m.cohesion_break_strain), 0.0f);
  m.volume_correction = std::clamp(
      bundle_get_val<float>(b, "Volume Correction", m.volume_correction), 0.0f, 1.0f);
  m.critical_compression = std::clamp(
      bundle_get_val<float>(b, "Critical Compression", m.critical_compression), 1e-4f, 0.9f);
  m.critical_stretch = std::clamp(
      bundle_get_val<float>(b, "Critical Stretch", m.critical_stretch), 1e-4f, 1.0f);
  m.hardening = std::max(bundle_get_val<float>(b, "Hardening", m.hardening), 0.0f);
  m.yield_stress = std::max(bundle_get_val<float>(b, "Yield Stress", m.yield_stress), 1.0f);
  m.enable_sleeping = bundle_get_val<bool>(b, "Enable Sleeping", m.enable_sleeping);
  m.sleep_velocity = std::max(bundle_get_val<float>(b, "Sleep Velocity", m.sleep_velocity), 0.0f);
  m.sleep_frames = std::max(bundle_get_val<int>(b, "Sleep Frames", m.sleep_frames), 1);
  return m;
}

struct MpmSourceEntry {
  std::string source_key;
  geometry::MpmSourceDesc desc;
};

struct MpmColliderEntry {
  std::string collider_key;
  geometry::MpmColliderDesc desc;
};

struct MpmWorldStateData {
  bool present = false;
  int step_index = 0;
  float sim_time = 0.0f;
  std::string world_token;
  int particle_count = 0;
  int solid_count = 0;
  int active_bricks = 0;
  int internal_substeps = 0;
  float step_ms = 0.0f;
  bool used_gpu = false;
  int64_t next_id = 0;
  int sim_frame = 0;
  bool initialized = false;
  std::set<std::string> seeded_sources;
};

struct MpmWorldExtracted {
  geometry::MpmContainerDesc container;
  Vector<geometry::MpmMaterialDesc> materials;
  Vector<MpmSourceEntry> sources;
  Vector<MpmColliderEntry> colliders;
  Vector<geometry::MpmForceDesc> forces;
  MpmWorldStateData state;
  bke::GeometrySet particles_geo;
  bke::GeometrySet active_bricks_geo;
  std::shared_ptr<const geometry::MpmResidentHandle> resident_handle;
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

inline void write_mpm_state_to_bundle(Bundle &world, const MpmWorldStateData &state)
{
  BundlePtr state_ptr = Bundle::create();
  Bundle &sb = state_ptr.ensure_mutable_inplace();
  bundle_set_type(sb, "MpmState");
  bundle_set_val<int>(sb, "Step Index", SOCK_INT, state.step_index);
  bundle_set_val<float>(sb, "Sim Time", SOCK_FLOAT, state.sim_time);
  bundle_set_val<std::string>(sb, "World Token", SOCK_STRING, state.world_token);
  bundle_set_val<int>(sb, "Particle Count", SOCK_INT, state.particle_count);
  bundle_set_val<int>(sb, "Solid Count", SOCK_INT, state.solid_count);
  bundle_set_val<int>(sb, "Active Bricks", SOCK_INT, state.active_bricks);
  bundle_set_val<int>(sb, "Internal Substeps", SOCK_INT, state.internal_substeps);
  bundle_set_val<float>(sb, "Step MS", SOCK_FLOAT, state.step_ms);
  bundle_set_val<bool>(sb, "Used GPU", SOCK_BOOLEAN, state.used_gpu);
  bundle_set_val<int>(
      sb,
      "Next ID",
      SOCK_INT,
      int(std::clamp<int64_t>(state.next_id, 0, std::numeric_limits<int>::max())));
  bundle_set_val<int>(sb, "Sim Frame", SOCK_INT, state.sim_frame);
  bundle_set_val<bool>(sb, "Initialized", SOCK_BOOLEAN, state.initialized);
  bundle_set_val<std::string>(
      sb, "Seeded Sources", SOCK_STRING, serialize_seeded_sources(state.seeded_sources));
  sb.ensure_owns_direct_data();
  bundle_set_nested(world, key_state, std::move(state_ptr));
}

inline MpmWorldExtracted extract_mpm_world(const Bundle *world)
{
  MpmWorldExtracted res;
  if (!world) {
    return res;
  }

  if (const BundleItemValue *p_item = world->lookup_path(key_particles)) {
    res.particles_geo = p_item->as<bke::GeometrySet>().value_or(bke::GeometrySet());
  }
  if (const BundleItemValue *b_item = world->lookup_path(key_active_bricks)) {
    res.active_bricks_geo = b_item->as<bke::GeometrySet>().value_or(bke::GeometrySet());
  }
  if (const BundleItemValue *prev_col_item = world->lookup_path(key_previous_colliders)) {
    res.previous_colliders = prev_col_item->as<BundlePtr>().value_or(nullptr);
  }
  res.resident_handle = read_resident_mpm_bundle(*world);

  auto read_bundle_typed = [&](const Bundle &b) {
    const std::optional<StringRef> btype = b.type();
    if (!btype.has_value()) {
      return;
    }
    const StringRef t = *btype;
    if (t == "MpmContainer" && !res.container.present) {
      res.container.present = true;
      res.container.bounds_mode = geometry::MpmBoundsMode(
          std::clamp(bundle_get_val<int>(b, "Bounds Mode", 0), 0, 2));
      res.container.domain_min = bundle_get_val<float3>(
          b, "Domain Min", float3(-1.0f, -1.0f, 0.0f));
      res.container.domain_max = bundle_get_val<float3>(
          b, "Domain Max", float3(1.0f, 1.0f, 2.0f));
      res.container.bounds_geometry = bundle_get_val<bke::GeometrySet>(
          b, "Geometry", bke::GeometrySet());
      res.container.particle_separation = std::max(
          bundle_get_val<float>(b, "Particle Separation", 0.02f), 1.0e-4f);
      res.container.grid_scale = std::max(bundle_get_val<float>(b, "Grid Scale", 2.0f), 0.25f);
      res.container.kill_outside = bundle_get_val<bool>(b, "Kill Outside", true);
      res.container.closed_bounds_mask = uint8_t(
          bundle_get_val<int>(b, "Closed Walls", int(geometry::MPM_BOUND_ALL_CLOSED)) & 0x3F);
      res.container.boundary_friction = std::max(
          bundle_get_val<float>(b, "Boundary Friction", 0.0f), 0.0f);
      res.container.boundary_padding = std::max(
          bundle_get_val<float>(b, "Boundary Padding", 0.0f), 0.0f);
    }
    else if (t == "MpmMaterial") {
      res.materials.append(read_mpm_material_from_bundle(b));
    }
    else if (t == "MpmSource") {
      MpmSourceEntry entry;
      entry.source_key = bundle_get_val<std::string>(b, "Source Key", std::string());
      entry.desc.geometry = bundle_get_val<bke::GeometrySet>(b, "Geometry", bke::GeometrySet());
      entry.desc.has_explicit_material = bundle_get_val<bool>(b, "Has Explicit Material", false);
      if (const std::optional<BundleKey> mk = BundleKey::from_str("Material")) {
        if (const std::optional<BundlePtr> mat_b = b.lookup<BundlePtr>(*mk)) {
          if (*mat_b && (*mat_b)->type() == std::optional<StringRef>("MpmMaterial")) {
            entry.desc.material = read_mpm_material_from_bundle(**mat_b);
            entry.desc.has_explicit_material = true;
          }
        }
      }
      entry.desc.emit_mode = geometry::MpmEmitMode(
          std::clamp(bundle_get_val<int>(b, "Emit Mode", 0), 0, 2));
      entry.desc.fill_method = geometry::MpmFillMethod(
          std::clamp(bundle_get_val<int>(b, "Fill Method", 0), 0, 2));
      entry.desc.packing = geometry::MpmPackingMode(
          std::clamp(bundle_get_val<int>(b, "Packing", 0), 0, 1));
      entry.desc.initial_velocity = bundle_get_val<float3>(b, "Velocity", float3(0.0f));
      entry.desc.particle_separation_override = std::max(
          bundle_get_val<float>(b, "Particle Separation", 0.0f), 0.0f);
      entry.desc.jitter = std::clamp(bundle_get_val<float>(b, "Jitter", 0.25f), 0.0f, 1.0f);
      entry.desc.surface_thickness = std::max(
          bundle_get_val<float>(b, "Surface Thickness", 0.05f), 1.0e-4f);
      entry.desc.seed = bundle_get_val<int>(b, "Seed", 0);
      entry.desc.max_particles = std::max(bundle_get_val<int>(b, "Max Particles", 5000000), 1);
      res.sources.append(std::move(entry));
    }
    else if (t == "MpmCollider") {
      MpmColliderEntry entry;
      entry.collider_key = bundle_get_val<std::string>(b, "Collider Key", std::string());
      entry.desc.geometry = bundle_get_val<bke::GeometrySet>(b, "Geometry", bke::GeometrySet());
      entry.desc.previous_geometry = bundle_get_val<bke::GeometrySet>(
          b, "Previous Geometry", bke::GeometrySet());
      entry.desc.enable = bundle_get_val<bool>(b, "Enable", true);
      entry.desc.motion_mode = geometry::MpmColliderMotionMode(
          std::clamp(bundle_get_val<int>(b, "Motion Mode", 0), 0, 3));
      entry.desc.collision_type = geometry::MpmCollisionType(
          std::clamp(bundle_get_val<int>(b, "Collision Type", 0), 0, 2));
      entry.desc.friction = std::max(bundle_get_val<float>(b, "Friction", 0.4f), 0.0f);
      entry.desc.bounce = std::max(bundle_get_val<float>(b, "Bounce", 0.0f), 0.0f);
      entry.desc.adhesion = std::clamp(bundle_get_val<float>(b, "Adhesion", 0.0f), 0.0f, 1.0f);
      entry.desc.kill_particles = bundle_get_val<bool>(b, "Kill Particles", false);
      entry.desc.thickness_margin = std::max(
          bundle_get_val<float>(b, "Thickness Margin", 0.0f), 0.0f);
      entry.desc.voxel_size = std::max(bundle_get_val<float>(b, "Voxel Size", 0.0f), 0.0f);
      entry.desc.collider_id = uint64_t(res.colliders.size() + 1);
      res.colliders.append(std::move(entry));
    }
    else if (t == "MpmForce") {
      geometry::MpmForceDesc f;
      f.type = geometry::MpmForceType(
          std::clamp(bundle_get_val<int>(b, "Force Type", 0), 0, 4));
      f.enable = bundle_get_val<bool>(b, "Enable", true);
      f.material_tag = bundle_get_val<std::string>(b, "Material Tag", std::string());
      f.vector = bundle_get_val<float3>(b, "Vector", float3(0.0f, 0.0f, -9.81f));
      f.center = bundle_get_val<float3>(b, "Center", float3(0.0f));
      f.axis = bundle_get_val<float3>(b, "Axis", float3(0.0f, 0.0f, 1.0f));
      f.strength = bundle_get_val<float>(b, "Strength", 1.0f);
      f.frequency = std::max(bundle_get_val<float>(b, "Frequency", 1.0f), 0.0f);
      f.speed = bundle_get_val<float>(b, "Speed", 1.0f);
      f.enable_falloff = bundle_get_val<bool>(b, "Enable Falloff", false);
      f.falloff_radius = std::max(bundle_get_val<float>(b, "Falloff Radius", 1.0f), 1.0e-4f);
      f.falloff_power = std::max(bundle_get_val<float>(b, "Falloff Power", 2.0f), 0.1f);
      res.forces.append(std::move(f));
    }
    else if (t == "MultiPhysicsForce") {
      /* Universal Physics Force node (`GeometryNodeMultiPhysicsForce`):
       * 0=Gravity, 1=Wind, 2=Drag, 3=Turbulence, 4=Vortex, 5=Radial. */
      const int mode = bundle_get_val<int>(b, "mode", 0);
      const float strength = bundle_get_val<float>(b, "strength", 1.0f);
      const float3 vec = bundle_get_val<float3>(b, "vector", float3(0.0f, 0.0f, -9.81f));
      const float3 pos = bundle_get_val<float3>(b, "position", float3(0.0f));
      const float radius = std::max(bundle_get_val<float>(b, "radius", 0.0f), 0.0f);
      const float freq = std::max(bundle_get_val<float>(b, "frequency", 1.0f), 1.0e-3f);

      geometry::MpmForceDesc f;
      f.enable = true;
      f.strength = strength;
      f.vector = vec;
      f.center = pos;
      f.axis = vec;
      f.frequency = freq;
      f.speed = 1.0f;
      f.enable_falloff = (radius > 1.0e-5f);
      f.falloff_radius = (radius > 1.0e-5f) ? radius : 1.0f;
      f.falloff_power = 2.0f;

      switch (mode) {
        case 0: /* Gravity */
        case 1: /* Wind */
          f.type = geometry::MpmForceType::GravityWind;
          break;
        case 2: /* Drag */
          f.type = geometry::MpmForceType::Drag;
          break;
        case 3: /* Turbulence */
          f.type = geometry::MpmForceType::Turbulence;
          break;
        case 4: /* Vortex */
          f.type = geometry::MpmForceType::Vortex;
          break;
        case 5: /* Radial */
          f.type = geometry::MpmForceType::Radial;
          break;
        default:
          f.type = geometry::MpmForceType::GravityWind;
          break;
      }
      res.forces.append(std::move(f));
    }
    else if (t == "Blender.Collider.Mesh") {
      MpmColliderEntry entry;
      entry.collider_key = fmt::format("blender_col_{}", res.colliders.size());
      entry.desc.geometry = realize_geometry_for_mpm(
          bundle_get_val<bke::GeometrySet>(b, "geometry", bke::GeometrySet()));
      entry.desc.enable = true;
      entry.desc.motion_mode = bundle_get_val<bool>(b, "deforming", false) ?
                                   geometry::MpmColliderMotionMode::AnimatedDeforming :
                                   geometry::MpmColliderMotionMode::Auto;
      entry.desc.collision_type = geometry::MpmCollisionType::Separating;
      entry.desc.thickness_margin = std::max(bundle_get_val<float>(b, "margin", 0.0f), 0.0f);
      entry.desc.friction = std::max(bundle_get_val<float>(b, "friction", 0.4f), 0.0f);
      entry.desc.collider_id = uint64_t(res.colliders.size() + 1);
      if (!entry.desc.geometry.is_empty()) {
        res.colliders.append(std::move(entry));
      }
    }
    else if (t == "Blender.Damping") {
      geometry::MpmForceDesc f;
      f.enable = true;
      f.type = geometry::MpmForceType::Drag;
      f.material_tag = bundle_get_val<std::string>(b, "filter", std::string());
      f.strength = std::max(bundle_get_val<float>(b, "linear_damping", 0.0f), 0.0f);
      if (f.strength > 0.0f) {
        res.forces.append(std::move(f));
      }
    }
    else if (t == "MpmState" && !res.state.present) {
      res.state.present = true;
      res.state.step_index = bundle_get_val<int>(b, "Step Index", 0);
      res.state.sim_time = bundle_get_val<float>(b, "Sim Time", 0.0f);
      res.state.world_token = bundle_get_val<std::string>(b, "World Token", std::string());
      res.state.particle_count = bundle_get_val<int>(b, "Particle Count", 0);
      res.state.solid_count = bundle_get_val<int>(b, "Solid Count", 0);
      res.state.active_bricks = bundle_get_val<int>(b, "Active Bricks", 0);
      res.state.internal_substeps = bundle_get_val<int>(b, "Internal Substeps", 0);
      res.state.step_ms = bundle_get_val<float>(b, "Step MS", 0.0f);
      res.state.used_gpu = bundle_get_val<bool>(b, "Used GPU", false);
      res.state.next_id = int64_t(std::max(0, bundle_get_val<int>(b, "Next ID", 0)));
      res.state.sim_frame = bundle_get_val<int>(b, "Sim Frame", 0);
      res.state.initialized = bundle_get_val<bool>(b, "Initialized", false);
      res.state.seeded_sources = parse_seeded_sources(
          bundle_get_val<std::string>(b, "Seeded Sources", std::string()));
    }
  };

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
      const bool had_container = res.container.present;
      const bool had_sources = !res.sources.is_empty();
      const bool had_colliders = !res.colliders.is_empty();
      const bool had_forces = !res.forces.is_empty();
      const bool had_materials = !res.materials.is_empty();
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
              if ((t == "MpmContainer" && had_container) || (t == "MpmSource" && had_sources) ||
                  (t == "MpmCollider" && had_colliders) || (t == "MpmForce" && had_forces) ||
                  (t == "MpmMaterial" && had_materials))
              {
                return;
              }
              read_bundle_typed(**child_ptr);
            }
          });
    }
  }

  /* Populate missing previous_geometry on colliders from World history. */
  for (MpmColliderEntry &ce : res.colliders) {
    if (ce.desc.previous_geometry.is_empty() && res.previous_colliders && !ce.collider_key.empty())
    {
      ce.desc.previous_geometry = bundle_get_val<bke::GeometrySet>(
          *res.previous_colliders, ce.collider_key, bke::GeometrySet());
    }
  }

  return res;
}

inline bool resolve_container_bounds(const geometry::MpmContainerDesc &container,
                                     float3 &r_min,
                                     float3 &r_max)
{
  if (container.bounds_mode == geometry::MpmBoundsMode::FromGeometry &&
      !container.bounds_geometry.is_empty())
  {
    if (std::optional<Bounds<float3>> bb =
            container.bounds_geometry.compute_boundbox_without_instances())
    {
      r_min = bb->min - float3(container.boundary_padding);
      r_max = bb->max + float3(container.boundary_padding);
      return true;
    }
  }
  r_min = container.domain_min - float3(container.boundary_padding);
  r_max = container.domain_max + float3(container.boundary_padding);
  for (int axis = 0; axis < 3; ++axis) {
    if (r_max[axis] <= r_min[axis]) {
      r_max[axis] = r_min[axis] + 1.0f;
    }
  }
  return false;
}

inline Mesh *create_wire_box_mesh(const float3 &bmin, const float3 &bmax)
{
  Mesh *mesh = BKE_mesh_new_nomain(8, 12, 0, 0);
  MutableSpan<float3> verts = mesh->vert_positions_for_write();
  verts[0] = float3(bmin.x, bmin.y, bmin.z);
  verts[1] = float3(bmax.x, bmin.y, bmin.z);
  verts[2] = float3(bmax.x, bmax.y, bmin.z);
  verts[3] = float3(bmin.x, bmax.y, bmin.z);
  verts[4] = float3(bmin.x, bmin.y, bmax.z);
  verts[5] = float3(bmax.x, bmin.y, bmax.z);
  verts[6] = float3(bmax.x, bmax.y, bmax.z);
  verts[7] = float3(bmin.x, bmax.y, bmax.z);

  MutableSpan<int2> edges = mesh->edges_for_write();
  edges[0] = int2(0, 1);
  edges[1] = int2(1, 2);
  edges[2] = int2(2, 3);
  edges[3] = int2(3, 0);
  edges[4] = int2(4, 5);
  edges[5] = int2(5, 6);
  edges[6] = int2(6, 7);
  edges[7] = int2(7, 4);
  edges[8] = int2(0, 4);
  edges[9] = int2(1, 5);
  edges[10] = int2(2, 6);
  edges[11] = int2(3, 7);
  return mesh;
}

inline Mesh *build_active_bricks_mesh(const Span<geometry::MpmActiveBrickBox> bricks)
{
  if (bricks.is_empty()) {
    return nullptr;
  }
  const int n = int(bricks.size());
  Mesh *mesh = BKE_mesh_new_nomain(n * 8, n * 12, 0, 0);
  MutableSpan<float3> verts = mesh->vert_positions_for_write();
  MutableSpan<int2> edges = mesh->edges_for_write();

  bke::MutableAttributeAccessor attrs = mesh->attributes_for_write();
  auto state_w = attrs.lookup_or_add_for_write_span<int>(
      "mpm_brick_state", bke::AttrDomain::Point);

  threading::parallel_for(IndexRange(n), 1024, [&](const IndexRange r) {
    for (const int i : r) {
      const geometry::MpmActiveBrickBox &box = bricks[i];
      const int v0 = i * 8;
      const int e0 = i * 12;
      verts[v0 + 0] = float3(box.bmin.x, box.bmin.y, box.bmin.z);
      verts[v0 + 1] = float3(box.bmax.x, box.bmin.y, box.bmin.z);
      verts[v0 + 2] = float3(box.bmax.x, box.bmax.y, box.bmin.z);
      verts[v0 + 3] = float3(box.bmin.x, box.bmax.y, box.bmin.z);
      verts[v0 + 4] = float3(box.bmin.x, box.bmin.y, box.bmax.z);
      verts[v0 + 5] = float3(box.bmax.x, box.bmin.y, box.bmax.z);
      verts[v0 + 6] = float3(box.bmax.x, box.bmax.y, box.bmax.z);
      verts[v0 + 7] = float3(box.bmin.x, box.bmax.y, box.bmax.z);

      edges[e0 + 0] = int2(v0 + 0, v0 + 1);
      edges[e0 + 1] = int2(v0 + 1, v0 + 2);
      edges[e0 + 2] = int2(v0 + 2, v0 + 3);
      edges[e0 + 3] = int2(v0 + 3, v0 + 0);
      edges[e0 + 4] = int2(v0 + 4, v0 + 5);
      edges[e0 + 5] = int2(v0 + 5, v0 + 6);
      edges[e0 + 6] = int2(v0 + 6, v0 + 7);
      edges[e0 + 7] = int2(v0 + 7, v0 + 4);
      edges[e0 + 8] = int2(v0 + 0, v0 + 4);
      edges[e0 + 9] = int2(v0 + 1, v0 + 5);
      edges[e0 + 10] = int2(v0 + 2, v0 + 6);
      edges[e0 + 11] = int2(v0 + 3, v0 + 7);

      if (state_w) {
        for (int k = 0; k < 8; ++k) {
          state_w.span[v0 + k] = box.state;
        }
      }
    }
  });
  if (state_w) {
    state_w.finish();
  }
  return mesh;
}

template<typename T>
inline void write_mpm_attr_channel(bke::MutableAttributeAccessor &attrs,
                                   const StringRef name,
                                   const Span<T> values)
{
  if (values.is_empty()) {
    return;
  }
  if (auto w = attrs.lookup_or_add_for_write_span<T>(name, bke::AttrDomain::Point)) {
    if (w.span.size() == values.size()) {
      if (values.size() >= 32768) {
        T *dst_ptr = w.span.data();
        const T *src_ptr = values.data();
        threading::parallel_for(values.index_range(), 32768, [&](const IndexRange r) {
          std::memcpy(dst_ptr + r.start(), src_ptr + r.start(), size_t(r.size()) * sizeof(T));
        });
      }
      else {
        w.span.copy_from(values);
      }
    }
    w.finish();
  }
}

inline PointCloud *build_mpm_pointcloud(const geometry::MpmParticleData &particles,
                                        const float default_radius,
                                        const geometry::MpmExtractOptions &opts)
{
  const int count = int(particles.positions.size());
  PointCloud *pc = BKE_pointcloud_new_nomain(PointCloudType::Points, count);
  if (pc == nullptr || count == 0) {
    return pc;
  }

  if (count >= 32768) {
    float3 *pos_dst = pc->positions_for_write().data();
    const float3 *pos_src = particles.positions.data();
    threading::parallel_for(IndexRange(count), 32768, [&](const IndexRange r) {
      std::memcpy(pos_dst + r.start(), pos_src + r.start(), size_t(r.size()) * sizeof(float3));
    });
  }
  else {
    pc->positions_for_write().copy_from(particles.positions.as_span());
  }
  pc->tag_positions_changed();

  bke::MutableAttributeAccessor dst = pc->attributes_for_write();

  if (opts.export_velocity && particles.velocities.size() == count) {
    write_mpm_attr_channel<float3>(
        dst, geometry::mpm_names::attr_velocity, particles.velocities.as_span());
  }
  if (particles.radii.size() == count) {
    write_mpm_attr_channel<float>(
        dst, geometry::mpm_names::attr_radius, particles.radii.as_span());
  }
  else {
    dst.add_override(geometry::mpm_names::attr_radius,
                     bke::AttrDomain::Point,
                     bke::AttrType::Float,
                     bke::AttributeInitValue(default_radius));
  }
  if (particles.ids.size() == count) {
    if (auto id_w = dst.lookup_or_add_for_write_span<int>(geometry::mpm_names::attr_id,
                                                          bke::AttrDomain::Point))
    {
      threading::parallel_for(IndexRange(count), 16384, [&](const IndexRange r) {
        for (const int i : r) {
          id_w.span[i] = int(std::clamp<int64_t>(
              particles.ids[i], std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
        }
      });
      id_w.finish();
    }
  }
  if (opts.export_material_id && particles.material_ids.size() == count) {
    write_mpm_attr_channel<int>(
        dst, geometry::mpm_names::attr_material_id, particles.material_ids.as_span());
  }
  if (opts.export_volume_ratio && particles.volume_ratios.size() == count) {
    write_mpm_attr_channel<float>(
        dst, geometry::mpm_names::attr_volume_ratio, particles.volume_ratios.as_span());
  }
  if (opts.export_plastic_strain && particles.plastic_strains.size() == count) {
    write_mpm_attr_channel<float>(
        dst, geometry::mpm_names::attr_plastic_strain, particles.plastic_strains.as_span());
  }
  if (opts.export_internal_state) {
    if (particles.masses.size() == count) {
      write_mpm_attr_channel<float>(
          dst, geometry::mpm_names::attr_mass, particles.masses.as_span());
    }
    if (particles.flags.size() == count) {
      if (auto fl_w = dst.lookup_or_add_for_write_span<int>(
              geometry::mpm_names::attr_internal_flags, bke::AttrDomain::Point))
      {
        threading::parallel_for(IndexRange(count), 16384, [&](const IndexRange r) {
          for (const int i : r) {
            fl_w.span[i] = int(particles.flags[i]);
          }
        });
        fl_w.finish();
      }
    }
    if (particles.sleep_counters.size() == count) {
      if (auto sl_w = dst.lookup_or_add_for_write_span<int>(
              geometry::mpm_names::attr_sleep, bke::AttrDomain::Point))
      {
        threading::parallel_for(IndexRange(count), 16384, [&](const IndexRange r) {
          for (const int i : r) {
            sl_w.span[i] = int(particles.sleep_counters[i]);
          }
        });
        sl_w.finish();
      }
    }
    if (particles.def_F_r0.size() == count && particles.def_F_r1.size() == count &&
        particles.def_F_r2.size() == count)
    {
      write_mpm_attr_channel<float3>(
          dst, geometry::mpm_names::attr_internal_F0, particles.def_F_r0.as_span());
      write_mpm_attr_channel<float3>(
          dst, geometry::mpm_names::attr_internal_F1, particles.def_F_r1.as_span());
      write_mpm_attr_channel<float3>(
          dst, geometry::mpm_names::attr_internal_F2, particles.def_F_r2.as_span());
    }
    if (particles.apic_c_r0.size() == count && particles.apic_c_r1.size() == count &&
        particles.apic_c_r2.size() == count)
    {
      write_mpm_attr_channel<float3>(
          dst, geometry::mpm_names::attr_internal_C0, particles.apic_c_r0.as_span());
      write_mpm_attr_channel<float3>(
          dst, geometry::mpm_names::attr_internal_C1, particles.apic_c_r1.as_span());
      write_mpm_attr_channel<float3>(
          dst, geometry::mpm_names::attr_internal_C2, particles.apic_c_r2.as_span());
    }
  }
  return pc;
}

}  // namespace blender::nodes::mpm_world
