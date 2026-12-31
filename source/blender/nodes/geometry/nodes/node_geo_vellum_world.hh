/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/**
 * Shared Vellum World State Bundle helpers for Declarative Vellum Simulation Nodes
 * (Cloth, Softbody, Balloon, Hair, Grains, Constraints, Colliders, Forces, Solver, Extract).
 */

#include <algorithm>
#include <cmath>
#include <string>

#include <fmt/format.h>

#include "RNA_enum_types.hh"

#include "BLI_compute_context.hh"
#include "BLI_map.hh"
#include "BLI_math_vector.hh"
#include "BLI_set.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "BKE_geometry_set.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_socket_value.hh"

#include "GEO_deformable_solver.hh"
#include "GEO_realize_instances.hh"

#include "NOD_geometry_exec.hh"
#include "NOD_geometry_nodes_bundle.hh"
#include "NOD_geometry_nodes_vellum_bundles.hh"

namespace blender::nodes::vellum_world {

inline const EnumPropertyItem stiffness_scale_items[] = {
    {-10, "E_M10", 0, N_("×1e-10"), N_("Multiply stiffness by 10^-10 (ultra-sheer liquid silk)")},
    {-9, "E_M9", 0, N_("×1e-9"), N_("Multiply stiffness by 10^-9")},
    {-8, "E_M8", 0, N_("×1e-8"), N_("Multiply stiffness by 10^-8 (liquid silk)")},
    {-7, "E_M7", 0, N_("×1e-7"), N_("Multiply stiffness by 10^-7 (soft silk)")},
    {-6, "E_M6", 0, N_("×1e-6"), N_("Multiply stiffness by 10^-6 (fine silk / chiffon)")},
    {-5, "E_M5", 0, N_("×1e-5"), N_("Multiply stiffness by 10^-5 (soft cotton)")},
    {-4, "E_M4", 0, N_("×1e-4"), N_("Multiply stiffness by 10^-4 (medium cotton / linen)")},
    {-3, "E_M3", 0, N_("×1e-3"), N_("Multiply stiffness by 10^-3 (heavy denim / canvas)")},
    {-2, "E_M2", 0, N_("×1e-2"), N_("Multiply stiffness by 10^-2 (leather / felt)")},
    {-1, "E_M1", 0, N_("×1e-1"), N_("Multiply stiffness by 10^-1 (stiff rubber / foam)")},
    {0, "E_0", 0, N_("×1"), N_("Multiply stiffness by 1 (10^0)")},
    {1, "E_P1", 0, N_("×1e+1"), N_("Multiply stiffness by 10^1")},
    {2, "E_P2", 0, N_("×1e+2"), N_("Multiply stiffness by 10^2")},
    {3, "E_P3", 0, N_("×1e+3"), N_("Multiply stiffness by 10^3")},
    {4, "E_P4", 0, N_("×1e+4"), N_("Multiply stiffness by 10^4")},
    {5, "E_P5", 0, N_("×1e+5"), N_("Multiply stiffness by 10^5")},
    {6, "E_P6", 0, N_("×1e+6"), N_("Multiply stiffness by 10^6")},
    {7, "E_P7", 0, N_("×1e+7"), N_("Multiply stiffness by 10^7")},
    {8, "E_P8", 0, N_("×1e+8"), N_("Multiply stiffness by 10^8 (inextensible fabric / pins)")},
    {9, "E_P9", 0, N_("×1e+9"), N_("Multiply stiffness by 10^9")},
    {10, "E_P10", 0, N_("×1e+10"), N_("Multiply stiffness by 10^10 (rigid XPBD limit)")},
};

inline float stiffness_scale_mult(const int exponent)
{
  return std::pow(10.0f, float(std::clamp(exponent, -10, 10)));
}

inline constexpr StringRefNull key_combined = "vellum_geometry";
inline constexpr StringRefNull key_cloth = "vellum_cloth";
inline constexpr StringRefNull key_softbody = "vellum_softbody";
inline constexpr StringRefNull key_hair = "vellum_hair";
inline constexpr StringRefNull key_grains = "vellum_grains";
inline constexpr StringRefNull key_constraints_geo = "vellum_constraints_geo";
inline constexpr StringRefNull key_state = "vellum_state";
inline constexpr StringRefNull key_prev_colliders = "vellum_prev_colliders";
inline constexpr StringRefNull key_carried_world = "vellum_carried_world";

inline constexpr StringRefNull prefix_body = "vellum_body_";
inline constexpr StringRefNull prefix_constraint = "vellum_cons_";
inline constexpr StringRefNull prefix_collider = "vellum_col_";
inline constexpr StringRefNull prefix_force = "vellum_force_";
inline constexpr StringRefNull prefix_property = "vellum_prop_";

inline uint64_t vellum_compute_context_hash(const GeoNodeExecParams &params)
{
  const GeoNodesUserData *ud = params.user_data();
  if (ud && ud->compute_context) {
    return ud->compute_context->hash().hash();
  }
  return 0;
}

inline std::string make_unique_vellum_key(const StringRef prefix, const GeoNodeExecParams &params)
{
  const uint32_t node_id = uint32_t(params.node().identifier);
  const uint64_t ctx_hash = vellum_compute_context_hash(params);
  return fmt::format("{}{:08x}_{:016x}", prefix, node_id, ctx_hash);
}

inline bke::GeometrySet realize_geometry_for_vellum(bke::GeometrySet geo)
{
  if (geo.is_empty()) {
    return geo;
  }
  if (geo.has_instances()) {
    geometry::RealizeInstancesOptions opts;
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

inline BundlePtr wrap_body_bundle(const std::string &key, const geometry::DeformableBodyDesc &b)
{
  BundlePtr inner_ptr = Bundle::create();
  Bundle &in = inner_ptr.ensure_mutable_inplace();
  bundle_set_type(in, "VellumBody");
  bundle_set_val<std::string>(in, "Body Key", SOCK_STRING, key);
  bundle_set_val<std::string>(in, "Tag", SOCK_STRING, b.tag);
  bundle_set_val<int>(in, "Kind", SOCK_INT, int(b.kind));
  bundle_set_val<bke::GeometrySet>(in, "Geometry", SOCK_GEOMETRY, b.geometry);
  bundle_set_val<float>(in, "Density", SOCK_FLOAT, b.density);
  bundle_set_val<float>(in, "Thickness", SOCK_FLOAT, b.thickness);
  bundle_set_val<float>(in, "Damping", SOCK_FLOAT, b.damping);
  bundle_set_val<float>(in, "Friction Static", SOCK_FLOAT, b.friction_static);
  bundle_set_val<float>(in, "Friction Dynamic", SOCK_FLOAT, b.friction_dynamic);
  bundle_set_val<int>(in, "Collision Group", SOCK_INT, b.collision_group);
  bundle_set_val<bool>(in, "Self Collision", SOCK_BOOLEAN, b.self_collision);
  bundle_set_val<float3>(in, "Initial Velocity", SOCK_VECTOR, b.initial_velocity);
  bundle_set_val<float>(in, "Stretch Stiffness", SOCK_FLOAT, b.stretch_stiffness);
  bundle_set_val<float>(in, "Compress Stiffness", SOCK_FLOAT, b.compress_stiffness);
  bundle_set_val<float>(in, "Stretch Damping", SOCK_FLOAT, b.stretch_damping);
  bundle_set_val<float>(in, "Shear Stiffness", SOCK_FLOAT, b.shear_stiffness);
  bundle_set_val<float>(in, "Bend Stiffness", SOCK_FLOAT, b.bend_stiffness);
  bundle_set_val<float>(in, "Bend Damping", SOCK_FLOAT, b.bend_damping);
  bundle_set_val<float>(in, "Poisson Ratio", SOCK_FLOAT, b.poisson_ratio);
  bundle_set_val<float>(in, "Rest Length Scale", SOCK_FLOAT, b.rest_length_scale);
  bundle_set_val<int>(in, "Softbody Mode", SOCK_INT, int(b.softbody_mode));
  bundle_set_val<float>(in, "Softbody Stiffness", SOCK_FLOAT, b.softbody_stiffness);
  bundle_set_val<bool>(in, "Preserve Volume", SOCK_BOOLEAN, b.preserve_volume);
  bundle_set_val<float>(in, "Youngs Modulus", SOCK_FLOAT, b.youngs_modulus);
  bundle_set_val<float>(in, "Tet Voxel Size", SOCK_FLOAT, b.tet_voxel_size);
  bundle_set_val<float>(in, "Volume Preservation", SOCK_FLOAT, b.volume_preservation);
  bundle_set_val<float>(in, "Fiber Contraction", SOCK_FLOAT, b.fiber_contraction);
  bundle_set_val<float>(in, "Shape Match Stiffness", SOCK_FLOAT, b.shape_match_stiffness);
  bundle_set_val<float>(in, "Overpressure", SOCK_FLOAT, b.overpressure);
  bundle_set_val<float>(in, "Pressure Stiffness", SOCK_FLOAT, b.pressure_stiffness);
  bundle_set_val<float>(in, "Hair Bend Stiffness", SOCK_FLOAT, b.hair_bend_stiffness);
  bundle_set_val<float>(in, "Hair Twist Stiffness", SOCK_FLOAT, b.hair_twist_stiffness);
  bundle_set_val<bool>(in, "Hair Pin Roots", SOCK_BOOLEAN, b.hair_pin_roots);
  bundle_set_val<bool>(in, "Grains Fill Volume", SOCK_BOOLEAN, b.grains_fill_volume);
  bundle_set_val<float>(in, "Grain Radius", SOCK_FLOAT, b.grain_radius);
  bundle_set_val<float>(in, "Grain Jitter", SOCK_FLOAT, b.grain_jitter);
  bundle_set_val<float>(in, "Grain Cohesion", SOCK_FLOAT, b.grain_cohesion);
  bundle_set_val<float>(in, "Grain Attraction Stiffness", SOCK_FLOAT, b.grain_attraction_stiffness);
  bundle_set_val<float>(in, "Grain Repulsion Stiffness", SOCK_FLOAT, b.grain_repulsion_stiffness);
  bundle_set_val<float>(in, "Grain Repulsion Weight", SOCK_FLOAT, b.grain_repulsion_weight);
  bundle_set_val<bool>(in, "Grain Mass Shock", SOCK_BOOLEAN, b.grain_mass_shock);
  bundle_set_val<float>(in, "Grain Mass Shock Power", SOCK_FLOAT, b.grain_mass_shock_power);
  bundle_set_val<float>(in, "Grain Clump Stiffness", SOCK_FLOAT, b.grain_clump_stiffness);
  bundle_set_val<int>(in, "Grain Seed", SOCK_INT, b.grain_seed);
  bundle_set_val<bool>(in, "Enable Plasticity", SOCK_BOOLEAN, b.enable_plasticity);
  bundle_set_val<float>(in, "Plastic Yield", SOCK_FLOAT, b.plastic_yield);
  bundle_set_val<float>(in, "Plastic Rate", SOCK_FLOAT, b.plastic_rate);
  bundle_set_val<float>(in, "Plastic Hardening", SOCK_FLOAT, b.plastic_hardening);
  bundle_set_val<bool>(in, "Enable Tearing", SOCK_BOOLEAN, b.enable_tearing);
  bundle_set_val<float>(in, "Tear Threshold", SOCK_FLOAT, b.tear_threshold);
  in.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  bundle_set_nested(outer, key, std::move(inner_ptr));
  outer.ensure_owns_direct_data();
  return outer_ptr;
}

struct VellumStateInfo {
  bool present = false;
  int step_index = 0;
  float sim_time = 0.0f;
  std::string world_token;
  int total_particles = 0;
  int active_contacts = 0;
  int torn_elements = 0;
  float step_ms = 0.0f;
  bool used_cuda = false;
  bool used_ipc = false;
};

struct VellumWorldExtracted {
  Vector<geometry::DeformableBodyDesc> bodies;
  Vector<geometry::DeformableBodyDesc> live_bodies;
  Vector<geometry::DeformableConstraintDesc> constraints;
  Vector<geometry::DeformableColliderDesc> colliders;
  Vector<geometry::DeformableForceDesc> forces;
  Vector<geometry::DeformablePropertyOverrideDesc> property_overrides;
  VellumStateInfo state;
  bke::GeometrySet combined_geo;
  bke::GeometrySet cloth_geo;
  bke::GeometrySet softbody_geo;
  bke::GeometrySet hair_geo;
  bke::GeometrySet grains_geo;
  bke::GeometrySet constraints_geo;
  Map<std::string, bke::GeometrySet> prev_colliders;
};

inline void parse_vellum_bundle_recursive(const Bundle &b,
                                          VellumWorldExtracted &ext,
                                          const bool include_unified_effectors = true)
{
  const std::optional<StringRef> btype_opt = b.type();
  if (btype_opt.has_value()) {
    const StringRef t = *btype_opt;
    if (t == "VellumBody") {
      geometry::DeformableBodyDesc bd;
      bd.body_key = bundle_get_val<std::string>(b, "Body Key", "");
      bd.tag = bundle_get_val<std::string>(b, "Tag", "");
      bd.kind = geometry::DeformableBodyKind(bundle_get_val<int>(b, "Kind", 0));
      bd.geometry = bundle_get_val<bke::GeometrySet>(b, "Geometry", bke::GeometrySet());
      bd.density = bundle_get_val<float>(b, "Density", 500.0f);
      bd.thickness = bundle_get_val<float>(b, "Thickness", 0.0f);
      bd.damping = bundle_get_val<float>(b, "Damping", 0.0f);
      bd.friction_static = bundle_get_val<float>(b, "Friction Static", 0.5f);
      bd.friction_dynamic = bundle_get_val<float>(b, "Friction Dynamic", 0.1f);
      bd.collision_group = bundle_get_val<int>(b, "Collision Group", 0);
      bd.self_collision = bundle_get_val<bool>(b, "Self Collision", true);
      bd.initial_velocity = bundle_get_val<float3>(b, "Initial Velocity", float3(0.0f));
      bd.stretch_stiffness = bundle_get_val<float>(b, "Stretch Stiffness", 1e10f);
      bd.compress_stiffness = bundle_get_val<float>(b, "Compress Stiffness", 1000.0f);
      bd.stretch_damping = bundle_get_val<float>(b, "Stretch Damping", 0.001f);
      bd.shear_stiffness = bundle_get_val<float>(b, "Shear Stiffness", 500.0f);
      bd.bend_stiffness = bundle_get_val<float>(b, "Bend Stiffness", 1e-4f);
      bd.bend_damping = bundle_get_val<float>(b, "Bend Damping", 0.01f);
      bd.poisson_ratio = bundle_get_val<float>(b, "Poisson Ratio", 0.35f);
      bd.rest_length_scale = bundle_get_val<float>(b, "Rest Length Scale", 1.0f);
      bd.softbody_mode = geometry::DeformableSoftbodyMode(
          bundle_get_val<int>(b, "Softbody Mode", 0));
      bd.softbody_stiffness = bundle_get_val<float>(b, "Softbody Stiffness", 1000.0f);
      bd.preserve_volume = bundle_get_val<bool>(b, "Preserve Volume", true);
      bd.youngs_modulus = bundle_get_val<float>(b, "Youngs Modulus", 50000.0f);
      bd.tet_voxel_size = bundle_get_val<float>(b, "Tet Voxel Size", 0.1f);
      bd.volume_preservation = bundle_get_val<float>(b, "Volume Preservation", 1.0f);
      bd.fiber_contraction = bundle_get_val<float>(b, "Fiber Contraction", 1.0f);
      bd.shape_match_stiffness = bundle_get_val<float>(b, "Shape Match Stiffness", 0.8f);
      bd.overpressure = bundle_get_val<float>(b, "Overpressure", 1.2f);
      bd.pressure_stiffness = bundle_get_val<float>(b, "Pressure Stiffness", 600.0f);
      bd.hair_bend_stiffness = bundle_get_val<float>(b, "Hair Bend Stiffness", 1e-3f);
      bd.hair_twist_stiffness = bundle_get_val<float>(b, "Hair Twist Stiffness", 1e-3f);
      bd.hair_pin_roots = bundle_get_val<bool>(b, "Hair Pin Roots", true);
      bd.grains_fill_volume = bundle_get_val<bool>(b, "Grains Fill Volume", false);
      bd.grain_radius = bundle_get_val<float>(b, "Grain Radius", 0.025f);
      bd.grain_jitter = bundle_get_val<float>(b, "Grain Jitter", 0.15f);
      bd.grain_cohesion = bundle_get_val<float>(b, "Grain Cohesion", 0.0f);
      bd.grain_attraction_stiffness = bundle_get_val<float>(b, "Grain Attraction Stiffness", 10.0f);
      bd.grain_repulsion_stiffness = bundle_get_val<float>(b, "Grain Repulsion Stiffness", 10000.0f);
      bd.grain_repulsion_weight = bundle_get_val<float>(b, "Grain Repulsion Weight", 1.0f);
      bd.grain_mass_shock = bundle_get_val<bool>(b, "Grain Mass Shock", true);
      bd.grain_mass_shock_power = bundle_get_val<float>(b, "Grain Mass Shock Power", 1.0f);
      bd.grain_clump_stiffness = bundle_get_val<float>(b, "Grain Clump Stiffness", 0.0f);
      bd.grain_seed = bundle_get_val<int>(b, "Grain Seed", 0);
      bd.enable_plasticity = bundle_get_val<bool>(b, "Enable Plasticity", false);
      bd.plastic_yield = bundle_get_val<float>(b, "Plastic Yield", 15.0f);
      bd.plastic_rate = bundle_get_val<float>(b, "Plastic Rate", 1.0f);
      bd.plastic_hardening = bundle_get_val<float>(b, "Plastic Hardening", 1.0f);
      bd.enable_tearing = bundle_get_val<bool>(b, "Enable Tearing", false);
      bd.tear_threshold = bundle_get_val<float>(b, "Tear Threshold", 1.5f);
      if (!bd.geometry.is_empty()) {
        ext.bodies.append(std::move(bd));
      }
      return;
    }
    if (t == "VellumConstraint") {
      geometry::DeformableConstraintDesc cd;
      cd.constraint_key = bundle_get_val<std::string>(b, "Constraint Key", "");
      cd.constraint_name = bundle_get_val<std::string>(b, "Constraint Name", "");
      cd.kind = geometry::DeformableConstraintKind(bundle_get_val<int>(b, "Kind", 0));
      cd.enable = bundle_get_val<bool>(b, "Enable", true);
      cd.body_tag = bundle_get_val<std::string>(b, "Body Tag", "");
      cd.target_body_tag = bundle_get_val<std::string>(b, "Target Body Tag", "");
      cd.target_geometry = bundle_get_val<bke::GeometrySet>(
          b, "Target Geometry", bke::GeometrySet());
      cd.previous_target_geometry = bundle_get_val<bke::GeometrySet>(
          b, "Previous Target Geometry", bke::GeometrySet());
      cd.selection_attribute = bundle_get_val<std::string>(b, "Selection Attribute", "");
      cd.stiffness = bundle_get_val<float>(b, "Stiffness", 10000.0f);
      cd.damping = bundle_get_val<float>(b, "Damping", 0.05f);
      cd.search_radius = bundle_get_val<float>(b, "Search Radius", 0.05f);
      cd.rest_length_scale = bundle_get_val<float>(b, "Rest Length Scale", 1.0f);
      cd.max_neighbors = bundle_get_val<int>(b, "Max Neighbors", 4);
      cd.slide_on_surface = bundle_get_val<bool>(b, "Slide On Surface", false);
      cd.affect_target = bundle_get_val<bool>(b, "Affect Target", true);
      cd.breakable = bundle_get_val<bool>(b, "Breakable", false);
      cd.break_threshold = bundle_get_val<float>(b, "Break Threshold", 5.0f);
      ext.constraints.append(std::move(cd));
      return;
    }
    if (t == "VellumCollider") {
      geometry::DeformableColliderDesc col;
      col.collider_key = bundle_get_val<std::string>(b, "Collider Key", "");
      col.enable = bundle_get_val<bool>(b, "Enable", true);
      col.geometry = bundle_get_val<bke::GeometrySet>(b, "Geometry", bke::GeometrySet());
      col.previous_geometry = bundle_get_val<bke::GeometrySet>(
          b, "Previous Geometry", bke::GeometrySet());
      col.motion_mode = bundle_get_val<int>(b, "Motion Mode", 0);
      col.thickness = bundle_get_val<float>(b, "Thickness", 0.005f);
      col.friction_static = bundle_get_val<float>(b, "Friction Static", 0.5f);
      col.friction_dynamic = bundle_get_val<float>(b, "Friction Dynamic", 0.35f);
      col.bounce = bundle_get_val<float>(b, "Bounce", 0.0f);
      col.sticky = bundle_get_val<float>(b, "Sticky", 0.0f);
      col.double_sided = bundle_get_val<bool>(b, "Double Sided", true);
      if (!col.geometry.is_empty()) {
        ext.colliders.append(std::move(col));
      }
      return;
    }
    if (t == "VellumForce") {
      geometry::DeformableForceDesc fd;
      fd.enable = bundle_get_val<bool>(b, "Enable", true);
      fd.kind = geometry::DeformableForceKind(bundle_get_val<int>(b, "Kind", 0));
      fd.body_tag = bundle_get_val<std::string>(b, "Body Tag", "");
      fd.gravity = bundle_get_val<float3>(b, "Gravity", float3(0.0f, 0.0f, -9.80665f));
      fd.wind_velocity = bundle_get_val<float3>(b, "Wind Velocity", float3(0.0f));
      fd.air_drag = bundle_get_val<float>(b, "Air Drag", 0.05f);
      fd.air_lift = bundle_get_val<float>(b, "Air Lift", 0.02f);
      fd.turbulence_strength = bundle_get_val<float>(b, "Turbulence Strength", 0.0f);
      fd.turbulence_scale = bundle_get_val<float>(b, "Turbulence Scale", 2.0f);
      fd.turbulence_speed = bundle_get_val<float>(b, "Turbulence Speed", 1.0f);
      fd.center = bundle_get_val<float3>(b, "Center", float3(0.0f));
      fd.axis = bundle_get_val<float3>(b, "Axis", float3(0.0f, 0.0f, 1.0f));
      fd.strength = bundle_get_val<float>(b, "Strength", 5.0f);
      fd.pull_strength = bundle_get_val<float>(b, "Pull Strength", 0.0f);
      fd.falloff_radius = bundle_get_val<float>(b, "Falloff Radius", 0.0f);
      fd.custom_force = bundle_get_val<float3>(b, "Custom Force", float3(0.0f));
      ext.forces.append(std::move(fd));
      return;
    }
    if (t == "MultiPhysicsForce") {
      if (!include_unified_effectors) {
        return;
      }
      const int mode = bundle_get_val<int>(b, "mode", 0);
      const float strength = bundle_get_val<float>(b, "strength", 1.0f);
      const float3 vec = bundle_get_val<float3>(b, "vector", float3(0.0f, 0.0f, -9.81f));
      const float3 pos = bundle_get_val<float3>(b, "position", float3(0.0f));
      const float radius = std::max(bundle_get_val<float>(b, "radius", 0.0f), 0.0f);
      const float freq = std::max(bundle_get_val<float>(b, "frequency", 2.0f), 0.01f);
      geometry::DeformableForceDesc fd;
      fd.enable = true;
      switch (mode) {
        case 0: /* Gravity */
          fd.kind = geometry::DeformableForceKind::GravityWind;
          fd.gravity = vec * strength;
          fd.air_drag = 0.0f;
          fd.air_lift = 0.0f;
          break;
        case 1: /* Wind */
          fd.kind = geometry::DeformableForceKind::GravityWind;
          fd.gravity = float3(0.0f);
          fd.wind_velocity = vec * strength;
          fd.air_drag = 0.5f;
          fd.air_lift = 0.1f;
          break;
        case 2: /* Drag */
          fd.kind = geometry::DeformableForceKind::Drag;
          fd.strength = std::max(strength, 0.0f);
          break;
        case 3: /* Turbulence */
          fd.kind = geometry::DeformableForceKind::Turbulence;
          fd.turbulence_strength = strength;
          fd.turbulence_scale = freq;
          fd.turbulence_speed = 1.0f;
          break;
        case 4: /* Vortex */
          fd.kind = geometry::DeformableForceKind::Vortex;
          fd.center = pos;
          fd.axis = (math::length_squared(vec) > 1.0e-8f) ? math::normalize(vec) :
                                                            float3(0.0f, 0.0f, 1.0f);
          fd.strength = strength;
          fd.falloff_radius = radius;
          break;
        case 5: /* Radial */
        default:
          fd.kind = geometry::DeformableForceKind::Radial;
          fd.center = pos;
          fd.strength = strength;
          fd.falloff_radius = radius;
          break;
      }
      ext.forces.append(std::move(fd));
      return;
    }
    if (t == "VellumProperty") {
      geometry::DeformablePropertyOverrideDesc pd;
      pd.enable = bundle_get_val<bool>(b, "Enable", true);
      pd.body_tag = bundle_get_val<std::string>(b, "Body Tag", "");
      pd.attr_geometry = bundle_get_val<bke::GeometrySet>(
          b, "Attribute Geometry", bke::GeometrySet());
      pd.set_rest_length_scale = bundle_get_val<bool>(b, "Set Rest Length Scale", false);
      pd.rest_length_scale = bundle_get_val<float>(b, "Rest Length Scale", 1.0f);
      pd.set_overpressure = bundle_get_val<bool>(b, "Set Overpressure", false);
      pd.overpressure = bundle_get_val<float>(b, "Overpressure", 1.2f);
      pd.set_stretch_stiffness = bundle_get_val<bool>(b, "Set Stretch Stiffness", false);
      pd.stretch_stiffness = bundle_get_val<float>(b, "Stretch Stiffness", 1e10f);
      pd.set_compress_stiffness = bundle_get_val<bool>(b, "Set Compress Stiffness", false);
      pd.compress_stiffness = bundle_get_val<float>(b, "Compress Stiffness", 1000.0f);
      pd.set_bend_stiffness = bundle_get_val<bool>(b, "Set Bend Stiffness", false);
      pd.bend_stiffness = bundle_get_val<float>(b, "Bend Stiffness", 1e-4f);
      pd.set_damping = bundle_get_val<bool>(b, "Set Damping", false);
      pd.damping = bundle_get_val<float>(b, "Damping", 0.0f);
      pd.set_friction = bundle_get_val<bool>(b, "Set Friction", false);
      pd.friction_static = bundle_get_val<float>(b, "Friction Static", 0.5f);
      pd.friction_dynamic = bundle_get_val<float>(b, "Friction Dynamic", 0.1f);
      pd.set_grain_cohesion = bundle_get_val<bool>(b, "Set Grain Cohesion", false);
      pd.grain_cohesion = bundle_get_val<float>(b, "Grain Cohesion", 0.0f);
      pd.set_tear_threshold = bundle_get_val<bool>(b, "Set Tear Threshold", false);
      pd.tear_threshold = bundle_get_val<float>(b, "Tear Threshold", 1.5f);
      pd.set_rest_blend = bundle_get_val<bool>(b, "Set Rest Blend", false);
      pd.rest_blend_geometry = bundle_get_val<bke::GeometrySet>(
          b, "Rest Blend Geometry", bke::GeometrySet());
      pd.rest_blend_weight = bundle_get_val<float>(b, "Rest Blend Weight", 0.5f);
      pd.rest_blend_sample_mode = bundle_get_val<int>(b, "Rest Blend Sample Mode", 0);
      pd.rest_blend_edges = bundle_get_val<bool>(b, "Rest Blend Edges", true);
      pd.rest_blend_bends = bundle_get_val<bool>(b, "Rest Blend Bends", true);
      pd.rest_blend_positions = bundle_get_val<bool>(b, "Rest Blend Positions", false);
      ext.property_overrides.append(std::move(pd));
      return;
    }
    if (t == "VellumPack") {
      geometry::DeformablePropertyOverrideDesc pd;
      pd.enable = true;
      pd.attr_geometry = bundle_get_val<bke::GeometrySet>(
          b, "Attribute Geometry", bke::GeometrySet());
      pd.has_constraints_override = bundle_get_val<bool>(b, "Has Constraints", false);
      pd.constraints_geometry = bundle_get_val<bke::GeometrySet>(
          b, "Constraints Geometry", bke::GeometrySet());
      ext.property_overrides.append(std::move(pd));
      return;
    }
    /* Official Blender Dynamics Effector compatibility (Collider / Damping bundles). */
    if (t == "Blender.Collider.Mesh") {
      if (!include_unified_effectors) {
        return;
      }
      geometry::DeformableColliderDesc col;
      col.collider_key = fmt::format("blender_col_{}", ext.colliders.size());
      col.enable = true;
      col.geometry = realize_geometry_for_vellum(
          bundle_get_val<bke::GeometrySet>(b, "geometry", bke::GeometrySet()));
      col.motion_mode = bundle_get_val<bool>(b, "deforming", false) ? 2 : 0;
      col.thickness = std::max(bundle_get_val<float>(b, "margin", 0.002f), 0.0f);
      col.friction_static = std::max(bundle_get_val<float>(b, "friction", 0.5f), 0.0f);
      col.friction_dynamic = col.friction_static * 0.25f;
      col.double_sided = true;
      if (!col.geometry.is_empty()) {
        ext.colliders.append(std::move(col));
      }
      return;
    }
    if (t == "Blender.Damping") {
      geometry::DeformableForceDesc fd;
      fd.enable = true;
      fd.kind = geometry::DeformableForceKind::Drag;
      fd.body_tag = bundle_get_val<std::string>(b, "filter", "");
      fd.strength = std::max(bundle_get_val<float>(b, "linear_damping", 0.0f), 0.0f);
      if (fd.strength > 0.0f) {
        ext.forces.append(std::move(fd));
      }
      return;
    }
    if (t == "VellumState" && !ext.state.present) {
      ext.state.present = true;
      ext.state.step_index = bundle_get_val<int>(b, "Step Index", 0);
      ext.state.sim_time = bundle_get_val<float>(b, "Sim Time", 0.0f);
      ext.state.world_token = bundle_get_val<std::string>(b, "World Token", "");
      ext.state.total_particles = bundle_get_val<int>(b, "Total Particles", 0);
      ext.state.active_contacts = bundle_get_val<int>(b, "Active Contacts", 0);
      ext.state.torn_elements = bundle_get_val<int>(b, "Torn Elements", 0);
      ext.state.step_ms = bundle_get_val<float>(b, "Step MS", 0.0f);
      ext.state.used_cuda = bundle_get_val<bool>(b, "Used CUDA", false);
      ext.state.used_ipc = bundle_get_val<bool>(b, "Used IPC", false);
      return;
    }
  }

  for (const auto &item : b.items()) {
    const StringRef key = item.key.ustr().ref();
    if (key == key_combined) {
      ext.combined_geo = item.value.as<bke::GeometrySet>().value_or(bke::GeometrySet());
    }
    else if (key == key_cloth) {
      ext.cloth_geo = item.value.as<bke::GeometrySet>().value_or(bke::GeometrySet());
    }
    else if (key == key_softbody) {
      ext.softbody_geo = item.value.as<bke::GeometrySet>().value_or(bke::GeometrySet());
    }
    else if (key == key_hair) {
      ext.hair_geo = item.value.as<bke::GeometrySet>().value_or(bke::GeometrySet());
    }
    else if (key == key_grains) {
      ext.grains_geo = item.value.as<bke::GeometrySet>().value_or(bke::GeometrySet());
    }
    else if (key == key_constraints_geo) {
      ext.constraints_geo = item.value.as<bke::GeometrySet>().value_or(bke::GeometrySet());
    }
    else if (key == key_prev_colliders) {
      if (const std::optional<BundlePtr> prev_b = item.value.as<BundlePtr>()) {
        if (*prev_b) {
          for (const auto &pc : (*prev_b)->items()) {
            if (const std::optional<bke::GeometrySet> g = pc.value.as<bke::GeometrySet>()) {
              ext.prev_colliders.add_overwrite(std::string(pc.key.ustr().ref()), *g);
            }
          }
        }
      }
    }
    else if (key == key_carried_world) {
      continue;
    }
    else if (const std::optional<BundlePtr> nested = item.value.as<BundlePtr>()) {
      if (*nested) {
        parse_vellum_bundle_recursive(**nested, ext, include_unified_effectors);
      }
    }
  }
}

inline VellumWorldExtracted extract_vellum_world(const Bundle *world,
                                                 const bool include_unified_effectors = true)
{
  VellumWorldExtracted ext;
  if (!world) {
    return ext;
  }

  Set<UString> live_top_keys;
  for (const auto &item : world->items()) {
    const StringRef key = item.key.ustr().ref();
    if (key == key_combined || key == key_cloth || key == key_softbody || key == key_hair ||
        key == key_grains || key == key_constraints_geo || key == key_state ||
        key == key_prev_colliders || key == key_carried_world)
    {
      continue;
    }
    live_top_keys.add(item.key.ustr());
  }

  parse_vellum_bundle_recursive(*world, ext, include_unified_effectors);

  /* Once the simulation state exists (Frame 2+), any VellumBody joined at the top level of World
   * inside the Simulation Zone is a live mid-simulation spawn, while initial rest bodies live in
   * `vellum_carried_world`. */
  if (ext.state.present && !ext.bodies.is_empty()) {
    ext.live_bodies = std::move(ext.bodies);
    ext.bodies.clear();
  }

  /* Merge carried-over World config from Frame 1; any live per-frame nodes joined at top level
   * inside the Simulation Zone override matching keys cleanly without Duplicate keys warnings. */
  if (const std::optional<BundleKey> kcw = BundleKey::from_str(key_carried_world)) {
    if (const std::optional<BundlePtr> carried_b = world->lookup<BundlePtr>(*kcw)) {
      if (*carried_b) {
        for (const auto &item : (*carried_b)->items()) {
          const std::optional<BundlePtr> nested = item.value.as<BundlePtr>();
          if (!nested || !*nested) {
            continue;
          }
          const bool is_body = ((*nested)->type() == std::optional<StringRef>("VellumBody"));
          if (is_body && ext.state.present) {
            parse_vellum_bundle_recursive(**nested, ext, include_unified_effectors);
          }
          else if (!live_top_keys.contains(item.key.ustr())) {
            parse_vellum_bundle_recursive(**nested, ext, include_unified_effectors);
          }
        }
      }
    }
  }

  /* Sort bodies deterministically by (tag, body_key) so Join Bundle hash order never shuffles layers. */
  std::stable_sort(ext.bodies.begin(),
                   ext.bodies.end(),
                   [](const geometry::DeformableBodyDesc &a, const geometry::DeformableBodyDesc &b) {
                     if (a.tag != b.tag) {
                       return a.tag < b.tag;
                     }
                     return a.body_key < b.body_key;
                   });
  /* Populate missing previous_geometry on colliders from World history. */
  for (geometry::DeformableColliderDesc &col : ext.colliders) {
    if (col.previous_geometry.is_empty()) {
      if (const bke::GeometrySet *prev = ext.prev_colliders.lookup_ptr(col.collider_key)) {
        col.previous_geometry = *prev;
      }
    }
  }
  return ext;
}

}  // namespace blender::nodes::vellum_world
