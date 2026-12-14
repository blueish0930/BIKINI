/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * Shared utilities, PointCloud dual-attribute helpers, and internal runtime state bundle
 * helpers for the native Option A FLIP Geometry Nodes suite (`FLIP Solver`, `FLIP Source`,
 * `FLIP Emit / Sink`, `FLIP Collider`, `FLIP Surface`).
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>

#include "BLI_math_vector_types.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "BKE_attribute.hh"
#include "BKE_geometry_set.hh"

#include "GEO_flip_solver.hh"
#include "GEO_flip_surface.hh"
#include "GEO_realize_instances.hh"

#include "NOD_geometry_nodes_bundle.hh"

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

inline void write_state_bundle(bke::GeometrySet &particles_geo, const FlipStateMetadata &state)
{
  Bundle &bundle = particles_geo.bundle_for_write();
  bundle_set(bundle, "Type", std::string("Blender.FlipState"));
  const int next_id_i32 = int(
      std::clamp<int64_t>(state.next_id, 0, std::numeric_limits<int>::max()));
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

class FlipResidentFluidBundleItem : public BundleItemInternalValueMixin {
 public:
  std::shared_ptr<const geometry::FlipResidentFluidHandle> handle;

  explicit FlipResidentFluidBundleItem(
      std::shared_ptr<const geometry::FlipResidentFluidHandle> handle_in)
      : handle(std::move(handle_in))
  {
  }

  StringRefNull type_name() const override
  {
    return "FLIP CUDA Resident Fluid";
  }

 private:
  void delete_self() override
  {
    delete this;
  }
};

inline void write_resident_fluid_bundle(
    bke::GeometrySet &fluid_geo,
    std::shared_ptr<const geometry::FlipResidentFluidHandle> handle)
{
  if (!handle) {
    if (fluid_geo.has_bundle()) {
      if (const std::optional<BundleKey> key = BundleKey::from_str("__flip_cuda_resident")) {
        fluid_geo.bundle_for_write().remove(*key);
      }
    }
    return;
  }
  Bundle &bundle = fluid_geo.bundle_for_write();
  auto *item = new FlipResidentFluidBundleItem(std::move(handle));
  ImplicitSharingPtr<FlipResidentFluidBundleItem> ptr{item};
  bundle_set(bundle, "__flip_cuda_resident", std::move(ptr));
}

inline std::shared_ptr<const geometry::FlipResidentFluidHandle> read_resident_fluid_bundle(
    const bke::GeometrySet &fluid_geo)
{
  const Bundle *bundle = fluid_geo.bundle();
  if (bundle == nullptr) {
    return nullptr;
  }
  if (const auto item_opt =
          bundle_get<ImplicitSharingPtr<FlipResidentFluidBundleItem>>(*bundle, "__flip_cuda_resident"))
  {
    if (*item_opt) {
      return (*item_opt)->handle;
    }
  }
  return nullptr;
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

inline bke::GeometrySet realize_geometry_for_flip(const bke::GeometrySet &geo)
{
  if (!geo.has_instances()) {
    return geo;
  }
  geometry::RealizeInstancesOptions opts;
  opts.keep_original_ids = true;
  opts.realize_instance_attributes = true;
  return geometry::realize_instances(geo, opts).geometry;
}

}  // namespace blender::nodes::flip_node_common
