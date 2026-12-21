/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Shared Rigid Body World State Bundle helpers for Box Solver (Box2D / Box3D) and Jolt Solver.
 *
 * Follows the same World State Bundle pattern as FLIP and Pyro:
 *   - Setup nodes (Set Rigid Body, Set Constraint) emit typed RbdBodies / RbdConstraints bundles
 *     wrapped under unique node+context keys so multiple nodes can be combined with Join Bundle.
 *   - Solver nodes consume `World` (RbdWorld bundle) and optional direct `Geometry` / `Constraints`
 *     sockets, advance the physics world, and emit the updated `World` bundle + `Geometry`.
 *   - `RbdState` inside the bundle tracks `Step Index`, `Sim Time`, `World Token`, and live
 *     `Active Bodies` / `Sleeping Bodies` counts, enabling deterministic warm-start cache matching
 *     without brittle pose-diff world rebuilds.
 */

#pragma once

#include <string>

#include <fmt/format.h>

#include "BLI_compute_context.hh"
#include "BLI_set.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "BKE_attribute.hh"
#include "BKE_geometry_set.hh"
#include "BKE_instances.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_socket_value.hh"
#include "BKE_pointcloud.hh"

#include "DNA_meshdata_types.h"
#include "DNA_pointcloud_types.h"

#include "GEO_join_geometries.hh"

#include "NOD_geometry_exec.hh"
#include "NOD_geometry_nodes_bundle.hh"
#include "NOD_geometry_nodes_rbd_bundles.hh"

#include "box_engine_shared.hh"

namespace blender::nodes::rbd_world {

inline constexpr StringRefNull key_bodies = "bodies";
inline constexpr StringRefNull key_constraints = "constraints";
inline constexpr StringRefNull key_state = "rbd_state";

inline constexpr StringRefNull prefix_bodies = "rbd_bodies_";
inline constexpr StringRefNull prefix_constraints = "rbd_constraints_";

inline uint64_t rbd_compute_context_hash(const GeoNodeExecParams &params)
{
  const GeoNodesUserData *ud = params.user_data();
  if (ud && ud->compute_context) {
    return ud->compute_context->hash().hash();
  }
  return 0;
}

inline std::string make_unique_rbd_key(const StringRef prefix, const GeoNodeExecParams &params)
{
  const uint32_t node_id = uint32_t(params.node().identifier);
  const uint64_t ctx_hash = rbd_compute_context_hash(params);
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

inline void bundle_set_type(Bundle &bundle, const StringRefNull type_name)
{
  const bke::bNodeSocketType *type = bke::node_socket_type_find_static(SOCK_STRING);
  BLI_assert(type);
  bundle.add_override(
      Bundle::type_item_name,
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

struct RbdBodiesEntry {
  std::string body_key;
  bke::GeometrySet geometry;
  std::string engine;
};

struct RbdConstraintsEntry {
  std::string constraint_key;
  bke::GeometrySet constraints;
  std::string engine;
};

struct RbdWorldState {
  bool present = false;
  int step_index = 0;
  float sim_time = 0.0f;
  float last_scene_time = -1.0e30f;
  int total_substeps = 0;
  int active_bodies = 0;
  int sleeping_bodies = 0;
  std::string engine;
  std::string world_token;
};

struct RbdWorldExtracted {
  bke::GeometrySet state_bodies;
  bke::GeometrySet state_constraints;
  Vector<RbdBodiesEntry> body_entries;
  Vector<RbdConstraintsEntry> constraint_entries;
  RbdWorldState state;
};

/** Wrap a GeometrySet of tagged rigid bodies into an RbdWorld-compatible bundle. */
inline BundlePtr make_bodies_world_bundle(const GeoNodeExecParams &params,
                                          const bke::GeometrySet &geometry,
                                          const StringRef engine_name)
{
  const std::string key = make_unique_rbd_key(prefix_bodies, params);
  BundlePtr inner_ptr = Bundle::create();
  Bundle &inner = inner_ptr.ensure_mutable_inplace();
  bundle_set_type(inner, "RbdBodies");
  bundle_set_val<std::string>(inner, "Body Key", SOCK_STRING, key);
  bundle_set_val<bke::GeometrySet>(inner, "Geometry", SOCK_GEOMETRY, geometry);
  bundle_set_val<std::string>(inner, "Engine", SOCK_STRING, std::string(engine_name));
  inner.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  bundle_set_nested(outer, key, std::move(inner_ptr));
  outer.ensure_owns_direct_data();
  return outer_ptr;
}

/** Wrap a GeometrySet of constraints into an RbdWorld-compatible bundle. */
inline BundlePtr make_constraints_world_bundle(const GeoNodeExecParams &params,
                                               const bke::GeometrySet &constraints,
                                               const StringRef engine_name)
{
  const std::string key = make_unique_rbd_key(prefix_constraints, params);
  BundlePtr inner_ptr = Bundle::create();
  Bundle &inner = inner_ptr.ensure_mutable_inplace();
  bundle_set_type(inner, "RbdConstraints");
  bundle_set_val<std::string>(inner, "Constraint Key", SOCK_STRING, key);
  bundle_set_val<bke::GeometrySet>(inner, "Constraints", SOCK_GEOMETRY, constraints);
  bundle_set_val<std::string>(inner, "Engine", SOCK_STRING, std::string(engine_name));
  inner.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  bundle_set_nested(outer, key, std::move(inner_ptr));
  outer.ensure_owns_direct_data();
  return outer_ptr;
}

inline RbdWorldExtracted extract_rbd_world(const Bundle *world)
{
  RbdWorldExtracted res;
  if (!world) {
    return res;
  }

  if (const BundleItemValue *bodies_item = world->lookup_path(key_bodies)) {
    res.state_bodies = bodies_item->as<bke::GeometrySet>().value_or(bke::GeometrySet());
  }
  if (const BundleItemValue *cons_item = world->lookup_path(key_constraints)) {
    res.state_constraints = cons_item->as<bke::GeometrySet>().value_or(bke::GeometrySet());
  }

  auto read_bundle_typed = [&](const Bundle &b) {
    const std::optional<StringRef> btype = b.type();
    if (!btype.has_value()) {
      return;
    }
    const StringRef t = *btype;
    if (t == "RbdBodies") {
      RbdBodiesEntry e;
      e.body_key = bundle_get_val<std::string>(b, "Body Key", std::string());
      e.geometry = bundle_get_val<bke::GeometrySet>(b, "Geometry", bke::GeometrySet());
      e.engine = bundle_get_val<std::string>(b, "Engine", std::string());
      if (!e.geometry.is_empty()) {
        res.body_entries.append(std::move(e));
      }
    }
    else if (t == "RbdConstraints") {
      RbdConstraintsEntry e;
      e.constraint_key = bundle_get_val<std::string>(b, "Constraint Key", std::string());
      e.constraints = bundle_get_val<bke::GeometrySet>(b, "Constraints", bke::GeometrySet());
      e.engine = bundle_get_val<std::string>(b, "Engine", std::string());
      if (!e.constraints.is_empty()) {
        res.constraint_entries.append(std::move(e));
      }
    }
    else if (t == "RbdState" && !res.state.present) {
      res.state.present = true;
      res.state.step_index = bundle_get_val<int>(b, "Step Index", 0);
      res.state.sim_time = bundle_get_val<float>(b, "Sim Time", 0.0f);
      res.state.last_scene_time = bundle_get_val<float>(b, "Last Scene Time", -1.0e30f);
      res.state.total_substeps = bundle_get_val<int>(b, "Total Substeps", 0);
      res.state.active_bodies = bundle_get_val<int>(b, "Active Bodies", 0);
      res.state.sleeping_bodies = bundle_get_val<int>(b, "Sleeping Bodies", 0);
      res.state.engine = bundle_get_val<std::string>(b, "Engine", std::string());
      res.state.world_token = bundle_get_val<std::string>(b, "World Token", std::string());
    }
  };

  if (world->type().has_value()) {
    read_bundle_typed(*world);
  }
  else {
    foreach_nested_bundle_item(
        *world, [&](const Span<BundleKey> /*path*/, const BundleItemValue &value) {
          if (const BundlePtr *child_ptr = value.as_pointer<BundlePtr>()) {
            if (*child_ptr) {
              read_bundle_typed(**child_ptr);
            }
          }
        });
  }

  return res;
}

/**
 * Deduplicate `body_name` across joined instances or points so two separate Set Rigid Body
 * nodes both using prefix "Body" never collide when joined into one World Bundle.
 */
inline void deduplicate_body_names(bke::GeometrySet &geo)
{
  auto dedup_domain = [](bke::MutableAttributeAccessor attributes,
                         const bke::AttrDomain domain,
                         const int size) {
    if (size <= 0 || !attributes.contains(box_engine::attr_body_name)) {
      return;
    }
    bke::SpanAttributeWriter<MStringProperty> names =
        attributes.lookup_or_add_for_write_span<MStringProperty>(box_engine::attr_body_name,
                                                                 domain);
    if (!names) {
      return;
    }
    Set<std::string> used;
    for (const int i : IndexRange(size)) {
      std::string cur = box_engine::mstring_to_std(names.span[i]);
      if (cur.empty()) {
        continue;
      }
      if (!used.contains(cur)) {
        used.add(cur);
        continue;
      }
      for (int serial = 1; serial < 1000000; serial++) {
        const std::string candidate = fmt::format("{}.{:03d}", cur, serial);
        if (!used.contains(candidate)) {
          used.add(candidate);
          box_engine::std_to_mstring(names.span[i], candidate);
          break;
        }
      }
    }
    names.finish();
  };

  if (bke::Instances *instances = geo.get_instances_for_write()) {
    dedup_domain(
        instances->attributes_for_write(), bke::AttrDomain::Instance, instances->instances_num());
  }
  if (PointCloud *points = geo.get_pointcloud_for_write()) {
    dedup_domain(points->attributes_for_write(), bke::AttrDomain::Point, points->totpoint);
  }
}

/**
 * Resolve the active bodies GeometrySet from World bundle + optional direct Geometry input.
 *
 * Rules:
 *   1. If `world_ext.state.present && world_ext.state.step_index > 0 && !world_ext.state_bodies.is_empty()`:
 *      the World bundle already carries live simulated bodies (from the previous frame).
 *   2. Otherwise (frame 0 / initial setup / direct mode):
 *      join all `RbdBodies` entries from the World bundle (and direct `direct_geo` if non-empty).
 *   3. If World bundle has no bodies at all, fall back to `direct_geo`.
 */
inline bke::GeometrySet resolve_world_bodies(const RbdWorldExtracted &world_ext,
                                             bke::GeometrySet direct_geo)
{
  /* Once the solver has initialized top-level `bodies` (including on frame 1 when dt == 0),
   * never re-join the static `RbdBodies` setup entries on top of it. */
  if (!world_ext.state_bodies.is_empty()) {
    return world_ext.state_bodies;
  }

  Vector<bke::GeometrySet> parts;
  for (const RbdBodiesEntry &e : world_ext.body_entries) {
    if (!e.geometry.is_empty()) {
      parts.append(e.geometry);
    }
  }
  if (!direct_geo.is_empty()) {
    parts.append(std::move(direct_geo));
  }
  if (parts.is_empty()) {
    return bke::GeometrySet();
  }
  if (parts.size() == 1) {
    return std::move(parts[0]);
  }
  bke::GeometrySet joined = geometry::join_geometries(parts, {});
  deduplicate_body_names(joined);
  return joined;
}

/** Resolve the combined Constraints GeometrySet from World bundle + optional direct Constraints. */
inline bke::GeometrySet resolve_world_constraints(const RbdWorldExtracted &world_ext,
                                                  bke::GeometrySet direct_constraints)
{
  if (!world_ext.state_constraints.is_empty()) {
    if (direct_constraints.is_empty()) {
      return world_ext.state_constraints;
    }
    Vector<bke::GeometrySet> parts;
    parts.append(world_ext.state_constraints);
    parts.append(std::move(direct_constraints));
    return geometry::join_geometries(parts, {});
  }
  Vector<bke::GeometrySet> parts;
  for (const RbdConstraintsEntry &e : world_ext.constraint_entries) {
    if (!e.constraints.is_empty()) {
      parts.append(e.constraints);
    }
  }
  if (!direct_constraints.is_empty()) {
    parts.append(std::move(direct_constraints));
  }
  if (parts.is_empty()) {
    return bke::GeometrySet();
  }
  if (parts.size() == 1) {
    return std::move(parts[0]);
  }
  return geometry::join_geometries(parts, {});
}

inline void write_rbd_state_to_bundle(Bundle &world, const RbdWorldState &state)
{
  BundlePtr state_ptr = Bundle::create();
  Bundle &state_b = state_ptr.ensure_mutable_inplace();
  bundle_set_type(state_b, "RbdState");
  bundle_set_val<int>(state_b, "Step Index", SOCK_INT, state.step_index);
  bundle_set_val<float>(state_b, "Sim Time", SOCK_FLOAT, state.sim_time);
  bundle_set_val<float>(state_b, "Last Scene Time", SOCK_FLOAT, state.last_scene_time);
  bundle_set_val<int>(state_b, "Total Substeps", SOCK_INT, state.total_substeps);
  bundle_set_val<int>(state_b, "Active Bodies", SOCK_INT, state.active_bodies);
  bundle_set_val<int>(state_b, "Sleeping Bodies", SOCK_INT, state.sleeping_bodies);
  bundle_set_val<std::string>(state_b, "Engine", SOCK_STRING, state.engine);
  bundle_set_val<std::string>(state_b, "World Token", SOCK_STRING, state.world_token);
  state_b.ensure_owns_direct_data();
  bundle_set_nested(world, key_state, std::move(state_ptr));
}

inline BundlePtr build_output_world_bundle(const Bundle *world_in,
                                           const bke::GeometrySet &bodies_out,
                                           const bke::GeometrySet &constraints_out,
                                           const RbdWorldState &state_out)
{
  BundlePtr out_ptr = world_in ? world_in->copy() : Bundle::create();
  Bundle &w = out_ptr.ensure_mutable_inplace();
  bundle_set_val<bke::GeometrySet>(w, key_bodies, SOCK_GEOMETRY, bodies_out);
  if (!constraints_out.is_empty()) {
    bundle_set_val<bke::GeometrySet>(w, key_constraints, SOCK_GEOMETRY, constraints_out);
  }
  write_rbd_state_to_bundle(w, state_out);
  w.ensure_owns_direct_data();
  return out_ptr;
}

}  // namespace blender::nodes::rbd_world
