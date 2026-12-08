/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * Shared GeometrySet Bundle schemas (`Blender.FlipContainer`, `Blender.FlipState`),
 * dual-alias PointCloud attribute helpers, and common utilities for the 6-node
 * Houdini-aligned SOP FLIP Geometry Nodes suite.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "BLI_math_vector_types.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "BKE_attribute.hh"
#include "BKE_geometry_set.hh"

#include "NOD_geometry_nodes_bundle.hh"

#include "GEO_flip_solver.hh"
#include "GEO_flip_surface.hh"

namespace blender::nodes::flip_node_common {

struct FlipStateMetadata {
  int64_t next_id = 0;
  bool initialized = false;
  int sim_frame = 0;
  float rest_ratio = 0.0f;
  float rest2_ratio = 0.5f;
};

inline bool finite_float3(const float3 v)
{
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline Vector<std::string> split_delimited_names(const StringRef text)
{
  Vector<std::string> out;
  std::string cur;
  for (const char c : text) {
    if (c == ' ' || c == ',' || c == ';' || c == '\t' || c == '\n' || c == '\r') {
      if (!cur.empty()) {
        out.append(cur);
        cur.clear();
      }
    }
    else {
      cur.push_back(c);
    }
  }
  if (!cur.empty()) {
    out.append(cur);
  }
  return out;
}

template<typename T>
inline void bundle_set(Bundle &bundle, const StringRef key_str, T &&value)
{
  if (const std::optional<BundleKey> key = BundleKey::from_str(key_str)) {
    bundle.add_override(*key, std::forward<T>(value));
  }
}

template<typename T>
inline std::optional<T> bundle_get(const Bundle &bundle, const StringRef key_str)
{
  if (const std::optional<BundleKey> key = BundleKey::from_str(key_str)) {
    return bundle.lookup<T>(*key);
  }
  return std::nullopt;
}

inline void write_container_bundle(bke::GeometrySet &container_geo,
                                   const geometry::FlipContainerDescriptor &desc)
{
  Bundle &bundle = container_geo.bundle_for_write();
  bundle_set(bundle, "Type", std::string("Blender.FlipContainer"));
  bundle_set(bundle, "particle_separation", float(desc.particle_separation));
  bundle_set(bundle, "grid_scale", float(desc.grid_scale));
  bundle_set(bundle, "radius_scale", float(desc.radius_scale));
  bundle_set(bundle, "implicit_box", bool(desc.domain_shape == geometry::FlipDomainShape::ImplicitBox));
  bundle_set(bundle, "domain_min", float3(desc.domain_min));
  bundle_set(bundle, "domain_max", float3(desc.domain_max));
  bundle_set(bundle, "closed_bounds_mask", int(desc.closed_bounds_mask));
  bundle_set(bundle, "density", float(desc.density));
  bundle_set(bundle, "varying_density", bool(desc.varying_density));
  bundle_set(bundle, "gravity", float3(desc.gravity));
  bundle_set(bundle, "viscosity", float(desc.viscosity));
  bundle_set(bundle, "varying_viscosity", bool(desc.varying_viscosity));
  bundle_set(bundle, "enable_slip", bool(desc.enable_slip));
  bundle_set(bundle, "slip_scale", float(desc.slip_scale));
  bundle_set(bundle, "surface_tension", float(desc.surface_tension));
  bundle_set(bundle, "curvature_blur", bool(desc.curvature_blur));
  bundle_set(bundle, "curvature_blur_radius", float(desc.curvature_blur_radius));
  bundle_set(bundle, "enable_id", bool(desc.enable_id));
  bundle_set(bundle, "enable_age", bool(desc.enable_age));
  bundle_set(bundle, "enable_vorticity", bool(desc.enable_vorticity));
  bundle_set(bundle, "enable_rest", bool(desc.enable_rest));
  bundle_set(bundle, "dual_rest", bool(desc.dual_rest));
  bundle_set(bundle, "rest_frame_delay", float(desc.rest_frame_delay));
  bundle_set(bundle, "paired_attributes", std::string(desc.paired_attributes));
}

inline bool read_container_bundle(const bke::GeometrySet &container_geo,
                                  geometry::FlipContainerDescriptor &r_desc)
{
  const Bundle *bundle = container_geo.bundle();
  if (bundle == nullptr) {
    return false;
  }
  const std::optional<std::string> type_str = bundle_get<std::string>(*bundle, "Type");
  if (!type_str || *type_str != "Blender.FlipContainer") {
    return false;
  }

  if (auto v = bundle_get<float>(*bundle, "particle_separation")) {
    r_desc.particle_separation = *v;
  }
  if (auto v = bundle_get<float>(*bundle, "grid_scale")) {
    r_desc.grid_scale = *v;
  }
  if (auto v = bundle_get<float>(*bundle, "radius_scale")) {
    r_desc.radius_scale = *v;
  }
  if (auto v = bundle_get<bool>(*bundle, "implicit_box")) {
    r_desc.domain_shape = (*v) ? geometry::FlipDomainShape::ImplicitBox :
                                 geometry::FlipDomainShape::CustomGeometry;
  }
  if (auto v = bundle_get<float3>(*bundle, "domain_min")) {
    r_desc.domain_min = *v;
  }
  if (auto v = bundle_get<float3>(*bundle, "domain_max")) {
    r_desc.domain_max = *v;
  }
  if (auto v = bundle_get<int>(*bundle, "closed_bounds_mask")) {
    r_desc.closed_bounds_mask = uint8_t((*v) & 0x3F);
  }
  if (auto v = bundle_get<float>(*bundle, "density")) {
    r_desc.density = *v;
  }
  if (auto v = bundle_get<bool>(*bundle, "varying_density")) {
    r_desc.varying_density = *v;
  }
  if (auto v = bundle_get<float3>(*bundle, "gravity")) {
    r_desc.gravity = *v;
  }
  if (auto v = bundle_get<float>(*bundle, "viscosity")) {
    r_desc.viscosity = *v;
  }
  if (auto v = bundle_get<bool>(*bundle, "varying_viscosity")) {
    r_desc.varying_viscosity = *v;
  }
  if (auto v = bundle_get<bool>(*bundle, "enable_slip")) {
    r_desc.enable_slip = *v;
  }
  if (auto v = bundle_get<float>(*bundle, "slip_scale")) {
    r_desc.slip_scale = *v;
  }
  if (auto v = bundle_get<float>(*bundle, "surface_tension")) {
    r_desc.surface_tension = *v;
  }
  if (auto v = bundle_get<bool>(*bundle, "curvature_blur")) {
    r_desc.curvature_blur = *v;
  }
  if (auto v = bundle_get<float>(*bundle, "curvature_blur_radius")) {
    r_desc.curvature_blur_radius = *v;
  }
  if (auto v = bundle_get<bool>(*bundle, "enable_id")) {
    r_desc.enable_id = *v;
  }
  if (auto v = bundle_get<bool>(*bundle, "enable_age")) {
    r_desc.enable_age = *v;
  }
  if (auto v = bundle_get<bool>(*bundle, "enable_vorticity")) {
    r_desc.enable_vorticity = *v;
  }
  if (auto v = bundle_get<bool>(*bundle, "enable_rest")) {
    r_desc.enable_rest = *v;
  }
  if (auto v = bundle_get<bool>(*bundle, "dual_rest")) {
    r_desc.dual_rest = *v;
  }
  if (auto v = bundle_get<float>(*bundle, "rest_frame_delay")) {
    r_desc.rest_frame_delay = *v;
  }
  if (auto v = bundle_get<std::string>(*bundle, "paired_attributes")) {
    r_desc.paired_attributes = *v;
  }
  return true;
}

inline void write_state_bundle(bke::GeometrySet &particles_geo, const FlipStateMetadata &state)
{
  Bundle &bundle = particles_geo.bundle_for_write();
  bundle_set(bundle, "Type", std::string("Blender.FlipState"));
  const int next_id_i32 = int(std::clamp<int64_t>(
      state.next_id, 0, std::numeric_limits<int>::max()));
  bundle_set(bundle, "next_id", next_id_i32);
  bundle_set(bundle, "initialized", bool(state.initialized));
  bundle_set(bundle, "sim_frame", int(state.sim_frame));
  bundle_set(bundle, "rest_ratio", float(state.rest_ratio));
  bundle_set(bundle, "rest2_ratio", float(state.rest2_ratio));
}

inline bool read_state_bundle(const bke::GeometrySet &particles_geo, FlipStateMetadata &r_state)
{
  const Bundle *bundle = particles_geo.bundle();
  if (bundle == nullptr) {
    return false;
  }
  const std::optional<std::string> type_str = bundle_get<std::string>(*bundle, "Type");
  if (!type_str || *type_str != "Blender.FlipState") {
    return false;
  }
  if (auto v = bundle_get<int>(*bundle, "next_id")) {
    r_state.next_id = int64_t(std::max(0, *v));
  }
  if (auto v = bundle_get<bool>(*bundle, "initialized")) {
    r_state.initialized = *v;
  }
  if (auto v = bundle_get<int>(*bundle, "sim_frame")) {
    r_state.sim_frame = *v;
  }
  if (auto v = bundle_get<float>(*bundle, "rest_ratio")) {
    r_state.rest_ratio = *v;
  }
  if (auto v = bundle_get<float>(*bundle, "rest2_ratio")) {
    r_state.rest2_ratio = *v;
  }
  return true;
}

template<typename T>
inline bke::AttributeReader<T> lookup_point_attr_dual(const bke::AttributeAccessor &attrs,
                                                      const StringRef canonical,
                                                      const StringRef alias)
{
  if (auto reader = attrs.lookup<T>(canonical, bke::AttrDomain::Point)) {
    return reader;
  }
  if (!alias.is_empty()) {
    return attrs.lookup<T>(alias, bke::AttrDomain::Point);
  }
  return {};
}

}  // namespace blender::nodes::flip_node_common
