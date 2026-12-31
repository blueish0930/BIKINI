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

#include <algorithm>
#include <cmath>
#include <string>

#include <fmt/format.h>

#include "BLI_compute_context.hh"
#include "BLI_map.hh"
#include "BLI_set.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "BKE_attribute.hh"
#include "BKE_geometry_set.hh"
#include "BKE_instances.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_edges.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_socket_value.hh"
#include "BKE_pointcloud.hh"

#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"

#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_pointcloud_types.h"

#include "GEO_join_geometries.hh"

#include "NOD_geometry_exec.hh"
#include "NOD_geometry_nodes_bundle.hh"
#include "NOD_geometry_nodes_rbd_bundles.hh"

#include "box_engine_shared.hh"
#include "node_geo_solver_stepping.hh"

namespace blender::nodes::rbd_world {

inline constexpr StringRefNull key_bodies = "bodies";
inline constexpr StringRefNull key_constraints = "constraints";
inline constexpr StringRefNull key_state = "rbd_state";

inline constexpr StringRefNull prefix_bodies = "rbd_bodies_";
inline constexpr StringRefNull prefix_constraints = "rbd_constraints_";

/** Shared Box2D / Box3D domain step invoked by unified RBD Solver & Multi-Physics Solver. */
RbdDomainStepResult step_box_engine_domain(
    GeoNodeExecParams &params,
    BundlePtr world_in,
    const RbdDomainStepOptions &opts,
    Span<geometry::coupling::CouplingBodyWrench> external_wrenches = {},
    Span<SharedColliderProxy> extra_colliders = {},
    Span<BundlePtr> effector_bundles = {});

/** Shared Box2D / Box3D backend invoked by unified RBD Solver when Engine is Box3D or Box2D. */
void execute_box_engine_from_rbd_solver(GeoNodeExecParams &params,
                                        BundlePtr world_in,
                                        bool is_box2d,
                                        const float3 &gravity,
                                        const fn::Field<float3> &force_field,
                                        const fn::Field<float3> &torque_field,
                                        float dt,
                                        int substeps,
                                        float contact_hertz,
                                        float contact_damping,
                                        bool ccd,
                                        bool allow_sleeping,
                                        float sleep_threshold,
                                        bool reset_btn);

/**
 * Create a lightweight evaluated Mesh GeometrySet transformed by `xform` from a cached base mesh.
 */
inline bke::GeometrySet make_transformed_mesh_geo(const Mesh &base_mesh, const float4x4 &xform)
{
  if (base_mesh.verts_num == 0) {
    return bke::GeometrySet();
  }
  Mesh *copy = BKE_mesh_copy_for_eval(base_mesh);
  MutableSpan<float3> verts = copy->vert_positions_for_write();
  for (float3 &v : verts) {
    v = math::transform_point(xform, v);
  }
  copy->tag_positions_changed();
  return bke::GeometrySet::from_mesh(copy);
}

/**
 * Create a lightweight primitive collision proxy Mesh (icosahedron for sphere, box otherwise)
 * for PointCloud RBD bodies that have no referenced Mesh.
 */
inline bke::GeometrySet make_primitive_proxy_mesh_geo(const int shape_type,
                                                      const float3 &shape_size,
                                                      const float3 &pos,
                                                      const math::Quaternion &rot)
{
  const float4x4 xform = math::from_loc_rot<float4x4>(pos, rot);
  if (shape_type == 0) {
    /* Sphere -> 12-vertex, 20-triangle icosahedron scaled by radius. */
    const float r = math::max(shape_size.x, 1.0e-4f);
    const float t = (1.0f + std::sqrt(5.0f)) * 0.5f;
    const float inv_len = r / std::sqrt(1.0f + t * t);
    const float a = inv_len;
    const float b = t * inv_len;
    const float3 raw_verts[12] = {
        float3(-a, b, 0.0f),
        float3(a, b, 0.0f),
        float3(-a, -b, 0.0f),
        float3(a, -b, 0.0f),
        float3(0.0f, -a, b),
        float3(0.0f, a, b),
        float3(0.0f, -a, -b),
        float3(0.0f, a, -b),
        float3(b, 0.0f, -a),
        float3(b, 0.0f, a),
        float3(-b, 0.0f, -a),
        float3(-b, 0.0f, a),
    };
    static constexpr int tris[20][3] = {
        {0, 11, 5}, {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11},
        {1, 5, 9},  {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
        {3, 9, 4},  {3, 4, 2},  {3, 2, 6},   {3, 6, 8},  {3, 8, 9},
        {4, 9, 5},  {2, 4, 11}, {6, 2, 10},  {8, 6, 7},  {9, 8, 1},
    };
    Mesh *mesh = BKE_mesh_new_nomain(12, 0, 20, 60);
    MutableSpan<float3> verts = mesh->vert_positions_for_write();
    for (int i = 0; i < 12; ++i) {
      verts[i] = math::transform_point(xform, raw_verts[i]);
    }
    MutableSpan<int> face_offsets = mesh->face_offsets_for_write();
    MutableSpan<int> corner_verts = mesh->corner_verts_for_write();
    for (int f = 0; f < 20; ++f) {
      face_offsets[f] = f * 3;
      corner_verts[f * 3 + 0] = tris[f][0];
      corner_verts[f * 3 + 1] = tris[f][1];
      corner_verts[f * 3 + 2] = tris[f][2];
    }
    face_offsets[20] = 60;
    bke::mesh_calc_edges(*mesh, false, false);
    mesh->tag_positions_changed();
    return bke::GeometrySet::from_mesh(mesh);
  }

  /* Box / BoundingBox / Capsule / Cylinder -> oriented 8-vertex, 6-quad box. */
  const float3 h = math::max(shape_size, float3(1.0e-4f));
  const float3 raw_verts[8] = {
      float3(-h.x, -h.y, -h.z),
      float3(h.x, -h.y, -h.z),
      float3(h.x, h.y, -h.z),
      float3(-h.x, h.y, -h.z),
      float3(-h.x, -h.y, h.z),
      float3(h.x, -h.y, h.z),
      float3(h.x, h.y, h.z),
      float3(-h.x, h.y, h.z),
  };
  static constexpr int quads[6][4] = {
      {0, 3, 2, 1},
      {4, 5, 6, 7},
      {0, 1, 5, 4},
      {2, 3, 7, 6},
      {1, 2, 6, 5},
      {3, 0, 4, 7},
  };
  Mesh *mesh = BKE_mesh_new_nomain(8, 0, 6, 24);
  MutableSpan<float3> verts = mesh->vert_positions_for_write();
  for (int i = 0; i < 8; ++i) {
    verts[i] = math::transform_point(xform, raw_verts[i]);
  }
  MutableSpan<int> face_offsets = mesh->face_offsets_for_write();
  MutableSpan<int> corner_verts = mesh->corner_verts_for_write();
  for (int f = 0; f < 6; ++f) {
    face_offsets[f] = f * 4;
    for (int c = 0; c < 4; ++c) {
      corner_verts[f * 4 + c] = quads[f][c];
    }
  }
  face_offsets[6] = 24;
  bke::mesh_calc_edges(*mesh, false, false);
  mesh->tag_positions_changed();
  return bke::GeometrySet::from_mesh(mesh);
}

inline bool matrices_nearly_equal(const float4x4 &a, const float4x4 &b)
{
  for (int c = 0; c < 4; ++c) {
    for (int r = 0; r < 4; ++r) {
      if (std::fabs(a[c][r] - b[c][r]) > 1.0e-6f) {
        return false;
      }
    }
  }
  return true;
}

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

  std::stable_sort(res.body_entries.begin(),
                   res.body_entries.end(),
                   [](const RbdBodiesEntry &a, const RbdBodiesEntry &b) {
                     return a.body_key < b.body_key;
                   });
  std::stable_sort(res.constraint_entries.begin(),
                   res.constraint_entries.end(),
                   [](const RbdConstraintsEntry &a, const RbdConstraintsEntry &b) {
                     return a.constraint_key < b.constraint_key;
                   });

  return res;
}

/**
 * Deduplicate `body_name` across joined instances and points so separate Set Rigid Body nodes
 * (including bodies emitted mid-simulation) never collide on name in the physics world.
 *
 * Existing simulated bodies (`[0, existing_instances)` and `[0, existing_points)`) reserve their
 * names first across both domains so their persistent Jolt/Box identities never change when new
 * bodies are appended.
 */
inline void deduplicate_body_names(bke::GeometrySet &geo,
                                   const int existing_instances = 0,
                                   const int existing_points = 0)
{
  Set<std::string> used;
  Map<std::string, int> next_serial;

  auto dedup_range = [&](bke::SpanAttributeWriter<MStringProperty> &names,
                         const int start,
                         const int end) {
    if (!names || start >= end) {
      return;
    }
    for (int i = start; i < end; i++) {
      std::string cur = box_engine::mstring_to_std(names.span[i]);
      if (cur.empty()) {
        continue;
      }
      if (!used.contains(cur)) {
        used.add(cur);
        continue;
      }
      int &serial = next_serial.lookup_or_add(cur, 1);
      for (; serial < 10000000; serial++) {
        const std::string candidate = fmt::format("{}.{:03d}", cur, serial);
        if (!used.contains(candidate)) {
          used.add(candidate);
          box_engine::std_to_mstring(names.span[i], candidate);
          serial++;
          break;
        }
      }
    }
  };

  bke::Instances *instances = geo.get_instances_for_write();
  PointCloud *points = geo.get_pointcloud_for_write();
  const int inst_num = instances ? instances->instances_num() : 0;
  const int pt_num = points ? points->totpoint : 0;
  const int keep_inst = std::clamp(existing_instances, 0, inst_num);
  const int keep_pt = std::clamp(existing_points, 0, pt_num);

  bke::SpanAttributeWriter<MStringProperty> inst_names;
  if (instances && inst_num > 0 &&
      instances->attributes().contains(box_engine::attr_body_name))
  {
    inst_names = instances->attributes_for_write().lookup_or_add_for_write_span<MStringProperty>(
        box_engine::attr_body_name, bke::AttrDomain::Instance);
  }
  bke::SpanAttributeWriter<MStringProperty> pt_names;
  if (points && pt_num > 0 && points->attributes().contains(box_engine::attr_body_name)) {
    pt_names = points->attributes_for_write().lookup_or_add_for_write_span<MStringProperty>(
        box_engine::attr_body_name, bke::AttrDomain::Point);
  }

  /* Pass 1: preserve existing simulated body names across both domains. */
  dedup_range(inst_names, 0, keep_inst);
  dedup_range(pt_names, 0, keep_pt);

  /* Pass 2: assign unique names to newly joined / emitted bodies. */
  dedup_range(inst_names, keep_inst, inst_num);
  dedup_range(pt_names, keep_pt, pt_num);

  if (inst_names) {
    inst_names.finish();
  }
  if (pt_names) {
    pt_names.finish();
  }
}

/**
 * Merge per-frame `RbdBodies` and `RbdConstraints` passed via `Effectors` into the active
 * simulation `geometry_set` and `constraints_set`.
 *
 * - Matching-name `RbdBodies` instances update their transform & kinematic/animated state
 *   in-place (so animated Kinematic bodies driven by `Scene Time -> Transform Geometry` outside
 *   the Simulation Zone update cleanly every frame without spawning duplicates).
 * - Non-matching `RbdBodies` are appended as newly spawned rigid bodies.
 * - Matching `(body_a, body_b, joint_type)` constraints update their live parameters (such as
 *   `motor_target`, `motor_force`, `motor_state`, limits, anchor/axis) in-place; non-matching
 *   constraints are appended.
 */
inline void merge_effector_rbd_updates_and_spawns(
    bke::GeometrySet &geometry_set,
    bke::GeometrySet &constraints_set,
    const Span<BundlePtr> effector_bundles,
    const Span<BundlePtr> passthrough_bundles = {})
{
  Vector<bke::GeometrySet> eff_body_geos;
  Vector<bke::GeometrySet> eff_con_geos;
  auto collect_rbd_eff = [&](const Bundle *b) {
    if (b == nullptr) {
      return;
    }
    const RbdWorldExtracted eff_ext = extract_rbd_world(b);
    for (const RbdBodiesEntry &be : eff_ext.body_entries) {
      if (!be.geometry.is_empty()) {
        eff_body_geos.append(be.geometry);
      }
    }
    for (const RbdConstraintsEntry &ce : eff_ext.constraint_entries) {
      if (!ce.constraints.is_empty()) {
        eff_con_geos.append(ce.constraints);
      }
    }
  };
  for (const BundlePtr &eb : effector_bundles) {
    collect_rbd_eff(eb.get());
  }
  for (const BundlePtr &pt : passthrough_bundles) {
    collect_rbd_eff(pt.get());
  }

  /* 1. RbdBodies: update existing matching-name instances in-place; append only truly new ones. */
  if (!eff_body_geos.is_empty()) {
    Map<std::string, int> existing_inst_by_name;
    if (const bke::Instances *dst_inst_ro = geometry_set.get_instances()) {
      const bke::AttributeAccessor dst_attrs = dst_inst_ro->attributes();
      if (dst_attrs.contains(box_engine::attr_body_name)) {
        const VArray<MStringProperty> names = *dst_attrs.lookup<MStringProperty>(
            box_engine::attr_body_name, bke::AttrDomain::Instance);
        for (const int i : IndexRange(dst_inst_ro->instances_num())) {
          std::string nm = box_engine::mstring_to_std(names[i]);
          if (!nm.empty()) {
            existing_inst_by_name.add(std::move(nm), i);
          }
        }
      }
    }

    Vector<bke::GeometrySet> spawn_body_geos;
    for (const bke::GeometrySet &sg : eff_body_geos) {
      const bke::Instances *src_inst = sg.get_instances();
      if (src_inst == nullptr || src_inst->instances_num() == 0 ||
          existing_inst_by_name.is_empty())
      {
        spawn_body_geos.append(sg);
        continue;
      }
      const bke::AttributeAccessor src_attrs = src_inst->attributes();
      if (!src_attrs.contains(box_engine::attr_body_name)) {
        spawn_body_geos.append(sg);
        continue;
      }
      const VArray<MStringProperty> src_names = *src_attrs.lookup<MStringProperty>(
          box_engine::attr_body_name, bke::AttrDomain::Instance);
      const VArray<bool> src_anim = *src_attrs.lookup_or_default<bool>(
          "animated", bke::AttrDomain::Instance, false);
      const VArray<int> src_btype = *src_attrs.lookup_or_default<int>(
          "body_type", bke::AttrDomain::Instance, 2);
      const Span<float4x4> src_xforms = src_inst->transforms();

      int matched_count = 0;
      const int src_n = src_inst->instances_num();
      bke::Instances *dst_inst = nullptr;
      bke::SpanAttributeWriter<bool> dst_anim;
      bke::SpanAttributeWriter<int> dst_btype;

      for (const int si : IndexRange(src_n)) {
        const std::string nm = box_engine::mstring_to_std(src_names[si]);
        const int *dst_idx_ptr = nm.empty() ? nullptr : existing_inst_by_name.lookup_ptr(nm);
        if (dst_idx_ptr == nullptr) {
          continue;
        }
        matched_count++;
        if (dst_inst == nullptr) {
          dst_inst = geometry_set.get_instances_for_write();
          if (dst_inst == nullptr) {
            break;
          }
          dst_anim = dst_inst->attributes_for_write().lookup_or_add_for_write_span<bool>(
              "animated", bke::AttrDomain::Instance);
          dst_btype = dst_inst->attributes_for_write().lookup_or_add_for_write_span<int>(
              "body_type", bke::AttrDomain::Instance);
        }
        const int di = *dst_idx_ptr;
        const bool is_kin_or_anim = src_anim[si] || (src_btype[si] == 1);
        if (is_kin_or_anim || src_btype[si] == 0) {
          dst_inst->transforms_for_write()[di] = src_xforms[si];
        }
        if (dst_anim) {
          dst_anim.span[di] = is_kin_or_anim;
        }
        if (dst_btype && is_kin_or_anim) {
          dst_btype.span[di] = 1;
        }
      }
      if (dst_anim) {
        dst_anim.finish();
      }
      if (dst_btype) {
        dst_btype.finish();
      }
      if (matched_count == 0) {
        spawn_body_geos.append(sg);
      }
    }

    if (!spawn_body_geos.is_empty()) {
      const int existing_inst = geometry_set.has_instances() ?
                                    geometry_set.get_instances()->instances_num() :
                                    0;
      const int existing_pts = geometry_set.has_pointcloud() ?
                                   geometry_set.get_pointcloud()->totpoint :
                                   0;
      Vector<bke::GeometrySet> parts;
      if (!geometry_set.is_empty()) {
        parts.append(geometry_set);
      }
      for (const bke::GeometrySet &sg : spawn_body_geos) {
        parts.append(sg);
      }
      geometry_set = (parts.size() == 1) ? parts[0] : geometry::join_geometries(parts, {});
      deduplicate_body_names(geometry_set, existing_inst, existing_pts);
    }
  }

  /* 2. RbdConstraints: update matching (body_a, body_b, joint_type) in-place; append new ones. */
  if (!eff_con_geos.is_empty()) {
    Map<std::string, int> existing_con_by_key;
    if (const PointCloud *dst_pc_ro = constraints_set.get_pointcloud()) {
      const bke::AttributeAccessor dst_attrs = dst_pc_ro->attributes();
      if (dst_attrs.contains("body_a") && dst_attrs.contains("joint_type")) {
        const VArray<MStringProperty> ba = *dst_attrs.lookup<MStringProperty>(
            "body_a", bke::AttrDomain::Point);
        const VArray<MStringProperty> bb = *dst_attrs.lookup_or_default<MStringProperty>(
            "body_b", bke::AttrDomain::Point, MStringProperty{});
        const VArray<int> jt = *dst_attrs.lookup<int>("joint_type", bke::AttrDomain::Point);
        for (const int i : IndexRange(dst_pc_ro->totpoint)) {
          std::string key = fmt::format("{}\x1f{}\x1f{}",
                                        box_engine::mstring_to_std(ba[i]),
                                        box_engine::mstring_to_std(bb[i]),
                                        jt[i]);
          existing_con_by_key.add(std::move(key), i);
        }
      }
    }

    Vector<bke::GeometrySet> spawn_con_geos;
    for (const bke::GeometrySet &cg : eff_con_geos) {
      const PointCloud *src_pc = cg.get_pointcloud();
      if (src_pc == nullptr || src_pc->totpoint == 0 || existing_con_by_key.is_empty()) {
        spawn_con_geos.append(cg);
        continue;
      }
      const bke::AttributeAccessor src_attrs = src_pc->attributes();
      if (!src_attrs.contains("body_a") || !src_attrs.contains("joint_type")) {
        spawn_con_geos.append(cg);
        continue;
      }
      const VArray<MStringProperty> s_ba = *src_attrs.lookup<MStringProperty>(
          "body_a", bke::AttrDomain::Point);
      const VArray<MStringProperty> s_bb = *src_attrs.lookup_or_default<MStringProperty>(
          "body_b", bke::AttrDomain::Point, MStringProperty{});
      const VArray<int> s_jt = *src_attrs.lookup<int>("joint_type", bke::AttrDomain::Point);
      const Span<float3> s_pos = src_pc->positions();

      int matched_count = 0;
      PointCloud *dst_pc = nullptr;

      auto copy_f = [&](const StringRef name, const int si, const int di) {
        if (!src_attrs.contains(name)) {
          return;
        }
        const VArray<float> sv = *src_attrs.lookup<float>(name, bke::AttrDomain::Point);
        auto dw = dst_pc->attributes_for_write().lookup_or_add_for_write_span<float>(
            name, bke::AttrDomain::Point);
        if (dw) {
          dw.span[di] = sv[si];
          dw.finish();
        }
      };
      auto copy_i = [&](const StringRef name, const int si, const int di) {
        if (!src_attrs.contains(name)) {
          return;
        }
        const VArray<int> sv = *src_attrs.lookup<int>(name, bke::AttrDomain::Point);
        auto dw = dst_pc->attributes_for_write().lookup_or_add_for_write_span<int>(
            name, bke::AttrDomain::Point);
        if (dw) {
          dw.span[di] = sv[si];
          dw.finish();
        }
      };
      auto copy_v = [&](const StringRef name, const int si, const int di) {
        if (!src_attrs.contains(name)) {
          return;
        }
        const VArray<float3> sv = *src_attrs.lookup<float3>(name, bke::AttrDomain::Point);
        auto dw = dst_pc->attributes_for_write().lookup_or_add_for_write_span<float3>(
            name, bke::AttrDomain::Point);
        if (dw) {
          dw.span[di] = sv[si];
          dw.finish();
        }
      };

      for (const int si : IndexRange(src_pc->totpoint)) {
        const std::string key = fmt::format("{}\x1f{}\x1f{}",
                                            box_engine::mstring_to_std(s_ba[si]),
                                            box_engine::mstring_to_std(s_bb[si]),
                                            s_jt[si]);
        const int *dst_idx_ptr = existing_con_by_key.lookup_ptr(key);
        if (dst_idx_ptr == nullptr) {
          continue;
        }
        matched_count++;
        if (dst_pc == nullptr) {
          dst_pc = constraints_set.get_pointcloud_for_write();
          if (dst_pc == nullptr) {
            break;
          }
        }
        const int di = *dst_idx_ptr;
        dst_pc->positions_for_write()[di] = s_pos[si];
        copy_i("motor_state", si, di);
        copy_f("motor_target", si, di);
        copy_f("motor_force", si, di);
        copy_f("min_limit", si, di);
        copy_f("max_limit", si, di);
        copy_f("min_limit2", si, di);
        copy_f("max_limit2", si, di);
        copy_f("ratio", si, di);
        copy_f("frequency", si, di);
        copy_f("damping", si, di);
        copy_v("axis", si, di);
        copy_v("axis2", si, di);
        copy_v("anchor2", si, di);
        copy_v("pulley1", si, di);
        copy_v("pulley2", si, di);
        copy_i("has_pulley_points", si, di);
      }
      if (matched_count == 0) {
        spawn_con_geos.append(cg);
      }
    }

    if (!spawn_con_geos.is_empty()) {
      Vector<bke::GeometrySet> cparts;
      if (!constraints_set.is_empty()) {
        cparts.append(constraints_set);
      }
      for (const bke::GeometrySet &cg : spawn_con_geos) {
        cparts.append(cg);
      }
      constraints_set = (cparts.size() == 1) ? cparts[0] : geometry::join_geometries(cparts, {});
    }
  }
}

/**
 * Resolve the active bodies GeometrySet from World bundle + optional direct Geometry input.
 *
 * Rules:
 *   1. Start with live simulated bodies (`world_ext.state_bodies`) if present.
 *   2. Append any newly joined `RbdBodies` staging entries (from initial setup before the zone,
 *      or from mid-simulation `Set Rigid Body -> Join Bundle` emission inside the zone) and any
 *      non-empty `direct_geo`.
 *   3. Consumed `RbdBodies` entries are stripped when writing the output World bundle, so initial
 *      setup entries are absorbed once and per-frame emitters cleanly append new bodies every step.
 */
inline bke::GeometrySet resolve_world_bodies(const RbdWorldExtracted &world_ext,
                                             bke::GeometrySet direct_geo)
{
  Vector<bke::GeometrySet> parts;
  int existing_instances = 0;
  int existing_points = 0;
  if (!world_ext.state_bodies.is_empty()) {
    if (const bke::Instances *instances = world_ext.state_bodies.get_instances()) {
      existing_instances = instances->instances_num();
    }
    if (const PointCloud *points = world_ext.state_bodies.get_pointcloud()) {
      existing_points = points->totpoint;
    }
    parts.append(world_ext.state_bodies);
  }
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
  deduplicate_body_names(joined, existing_instances, existing_points);
  return joined;
}

/** Resolve the combined Constraints GeometrySet from World bundle + optional direct Constraints. */
inline bke::GeometrySet resolve_world_constraints(const RbdWorldExtracted &world_ext,
                                                  bke::GeometrySet direct_constraints)
{
  Vector<bke::GeometrySet> parts;
  if (!world_ext.state_constraints.is_empty()) {
    parts.append(world_ext.state_constraints);
  }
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

/**
 * Remove consumed `RbdBodies` / `RbdConstraints` staging sub-bundles from a World bundle so they
 * are not re-added on subsequent simulation steps and do not collide with same-node emitters in
 * `Join Bundle`.
 */
inline void strip_consumed_entries(Bundle &bundle,
                                   const bool strip_bodies,
                                   const bool strip_constraints)
{
  if (!strip_bodies && !strip_constraints) {
    return;
  }
  Vector<Vector<BundleKey>> paths_to_remove;
  foreach_nested_bundle_item(
      bundle, [&](const Span<BundleKey> path, const BundleItemValue &value) {
        if (path.is_empty()) {
          return;
        }
        const BundlePtr *child_ptr = value.as_pointer<BundlePtr>();
        if (!child_ptr || !*child_ptr) {
          return;
        }
        const std::optional<StringRef> btype = (*child_ptr)->type();
        if (!btype.has_value()) {
          return;
        }
        if ((strip_bodies && *btype == "RbdBodies") ||
            (strip_constraints && *btype == "RbdConstraints"))
        {
          paths_to_remove.append(Vector<BundleKey>(path));
        }
      });
  for (const Vector<BundleKey> &path : paths_to_remove) {
    bundle.remove_path(path);
  }
}

inline BundlePtr copy_world_bundle_without_consumed(const Bundle *world_in,
                                                    const bool strip_bodies,
                                                    const bool strip_constraints)
{
  if (!world_in) {
    return Bundle::create();
  }
  if (const std::optional<StringRef> root_type = world_in->type()) {
    if ((strip_bodies && *root_type == "RbdBodies") ||
        (strip_constraints && *root_type == "RbdConstraints"))
    {
      return Bundle::create();
    }
  }
  BundlePtr out_ptr = world_in->copy();
  strip_consumed_entries(out_ptr.ensure_mutable_inplace(), strip_bodies, strip_constraints);
  return out_ptr;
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
  BundlePtr out_ptr = copy_world_bundle_without_consumed(world_in, true, true);
  Bundle &w = out_ptr.ensure_mutable_inplace();
  bundle_set_val<bke::GeometrySet>(w, key_bodies, SOCK_GEOMETRY, bodies_out);
  if (!constraints_out.is_empty()) {
    bundle_set_val<bke::GeometrySet>(w, key_constraints, SOCK_GEOMETRY, constraints_out);
  }
  write_rbd_state_to_bundle(w, state_out);
  w.ensure_owns_direct_data();
  return out_ptr;
}

struct RbdWorldForceOverrides {
  float3 gravity = float3(0.0f);
  bool has_gravity_override = false;
  float3 extra_force = float3(0.0f);
  float3 extra_torque = float3(0.0f);
};

/**
 * Inspect `world` for optional `"RbdForce"`, `"VellumForce"`, `"FlipForce"`, or `"Gravity"`
 * keys/bundles so RBD Solver uses physical default gravity `(0, 0, -9.81)` unless overridden via
 * the World bundle.
 */
inline RbdWorldForceOverrides extract_world_force_overrides(
    const Bundle *world,
    const float3 &base_gravity,
    const bool skip_multi_physics_force = false)
{
  RbdWorldForceOverrides out;
  out.gravity = base_gravity;
  if (!world) {
    return out;
  }

  int gravity_priority = 0; /* 3 = RbdForce, 2 = top-level Gravity/Force, 1 = Vellum/FlipForce */
  auto set_gravity = [&](const float3 &g, const int priority) {
    if (std::isfinite(g.x) && std::isfinite(g.y) && std::isfinite(g.z) &&
        priority >= gravity_priority)
    {
      out.gravity = g;
      out.has_gravity_override = true;
      gravity_priority = priority;
    }
  };

  auto sanitize_f3 = [](const float3 &v) -> float3 {
    return float3(std::isfinite(v.x) ? v.x : 0.0f,
                  std::isfinite(v.y) ? v.y : 0.0f,
                  std::isfinite(v.z) ? v.z : 0.0f);
  };

  if (const BundleItemValue *grav_item = world->lookup_path("Gravity")) {
    if (const std::optional<float3> g = grav_item->as<float3>()) {
      set_gravity(*g, 2);
    }
  }
  if (const BundleItemValue *force_item = world->lookup_path("Force")) {
    if (const std::optional<float3> f = force_item->as<float3>()) {
      out.extra_force += sanitize_f3(*f);
    }
  }
  if (const BundleItemValue *torque_item = world->lookup_path("Torque")) {
    if (const std::optional<float3> t = torque_item->as<float3>()) {
      out.extra_torque += sanitize_f3(*t);
    }
  }

  auto inspect_force_bundle = [&](const Bundle &b, const StringRef key_hint) {
    const std::optional<StringRef> btype = b.type();
    const StringRef tag = btype.value_or(key_hint);
    if (tag != "RbdForce" && tag != "VellumForce" && tag != "FlipForce" && tag != "Gravity" &&
        tag != "MultiPhysicsForce")
    {
      return;
    }
    if (!bundle_get_val<bool>(b, "enable", true) || !bundle_get_val<bool>(b, "Enable", true)) {
      return;
    }
    if (tag == "MultiPhysicsForce") {
      if (skip_multi_physics_force) {
        return;
      }
      const int mode = bundle_get_val<int>(b, "mode", 0);
      const float strength = bundle_get_val<float>(b, "strength", 1.0f);
      const float3 vec = sanitize_f3(
          bundle_get_val<float3>(b, "vector", float3(0.0f, 0.0f, -9.81f)));
      if (mode == 0) {
        /* Gravity */
        set_gravity(vec * strength, 2);
      }
      else if (mode == 1) {
        /* Wind */
        out.extra_force += vec * strength;
      }
      return;
    }
    if (tag == "Gravity") {
      if (const BundleItemValue *gv = b.lookup_path("Gravity")) {
        if (const std::optional<float3> g = gv->as<float3>()) {
          set_gravity(*g, 2);
        }
      }
      return;
    }
    if (tag == "RbdForce") {
      if (const BundleItemValue *gv = b.lookup_path("Gravity")) {
        if (const std::optional<float3> g = gv->as<float3>()) {
          set_gravity(*g, 3);
        }
      }
      const float strength = bundle_get_val<float>(b, "Strength", 1.0f);
      if (const BundleItemValue *fv = b.lookup_path("Force")) {
        if (const std::optional<float3> f = fv->as<float3>()) {
          out.extra_force += sanitize_f3(*f) * strength;
        }
      }
      if (const BundleItemValue *cfv = b.lookup_path("Custom Force")) {
        if (const std::optional<float3> f = cfv->as<float3>()) {
          out.extra_force += sanitize_f3(*f) * strength;
        }
      }
      if (const BundleItemValue *tv = b.lookup_path("Torque")) {
        if (const std::optional<float3> t = tv->as<float3>()) {
          out.extra_torque += sanitize_f3(*t) * strength;
        }
      }
      return;
    }
    if (tag == "VellumForce") {
      const int kind = bundle_get_val<int>(b, "Kind", 0);
      if (kind == 0) {
        if (const BundleItemValue *gv = b.lookup_path("Gravity")) {
          if (const std::optional<float3> g = gv->as<float3>()) {
            set_gravity(*g, 1);
          }
        }
      }
      if (const BundleItemValue *cfv = b.lookup_path("Custom Force")) {
        if (const std::optional<float3> f = cfv->as<float3>()) {
          out.extra_force += sanitize_f3(*f);
        }
      }
      return;
    }
    if (tag == "FlipForce") {
      const int mode = bundle_get_val<int>(b, "Mode", 0);
      if (mode == 0) {
        if (const BundleItemValue *gv = b.lookup_path("Gravity")) {
          if (const std::optional<float3> g = gv->as<float3>()) {
            set_gravity(*g, 1);
          }
        }
      }
    }
  };

  if (world->type().has_value()) {
    inspect_force_bundle(*world, *world->type());
  }
  else {
    foreach_nested_bundle_item(
        *world, [&](const Span<BundleKey> path, const BundleItemValue &value) {
          if (const BundlePtr *child_ptr = value.as_pointer<BundlePtr>()) {
            if (*child_ptr) {
              const StringRef key_hint = path.is_empty() ? StringRef() : path.last().ustr().ref();
              inspect_force_bundle(**child_ptr, key_hint);
            }
          }
        });
  }

  return out;
}

}  // namespace blender::nodes::rbd_world
