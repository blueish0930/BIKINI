/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "BLI_map.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_vector.hh"
#include "BLI_vector.hh"

#include "BKE_attribute.hh"
#include "BKE_geometry_set.hh"
#include "BKE_instances.hh"
#include "BKE_list.hh"
#include "BKE_pointcloud.hh"

#include "DEG_depsgraph_query.hh"

#include "DNA_object_types.h"

#include "GEO_deformable_solver.hh"
#include "GEO_join_geometries.hh"
#include "GEO_multi_physics_coupling.hh"
#include "GEO_realize_instances.hh"

#include "NOD_geometry_nodes_bundle.hh"
#include "NOD_geometry_nodes_multi_physics_bundles.hh"

#include "RNA_enum_types.hh"

#include "node_geo_multi_physics_world.hh"
#include "node_geo_rbd_world.hh"
#include "node_geo_solver_stepping.hh"
#include "node_geo_vellum_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_multi_physics_solver_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  /* Single output "World" does not match multi-input "Worlds": keep output above all inputs. */
  b.add_output<decl::Bundle>("World"_ustr)
      .bundle_type(multi_physics_bundles::multi_physics_world_bundle_type())
      .description(
          "Updated Multi-Physics World bundle containing coupled advanced states for all active "
          "domains");

  b.add_input<decl::Bundle>("Worlds"_ustr)
      .multi_input()
      .description(
          "Any mix of Simulation Input Multi-World, deferred solver worlds (RBD, Vellum, FLIP, "
          "Pyro, MPM), or per-frame effectors plugged in any order");
  b.add_input<decl::Bundle>("Effectors"_ustr)
      .multi_input()
      .description(
          "Per-frame Effectors: Physics Force, Physics Collider, Physics Property, Physics Custom "
          "Effector, dynamic sources, or animated targets (works with direct links, Join Bundle, "
          "and Combine Bundle)");
  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .subtype(PROP_TIME_ABSOLUTE)
      .description(
          "Simulation time step duration in seconds, typically connected from Simulation Input");
  b.add_input<decl::Float>("Time Scale"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .description("Global multiplier applied to Delta Time across all coupled domains");

  {
    auto &solver = b.add_panel("Solver"_ustr)
                       .default_closed(true)
                       .description("Multi-physics coupling substep controls");
    solver.add_input<decl::Int>("Coupling Substeps"_ustr)
        .default_value(1)
        .min(1)
        .max(16)
        .description(
            "Number of staggered physical coupling macro-steps per frame across active domains");
  }
}

/* -------------------------------------------------------------------- */
/** \name Persistent Cross-Frame Coupling Cache
 * \{ */

struct CarriedCouplingCacheEntry {
  std::vector<geometry::coupling::CouplingBodyWrench> rbd_wrenches;
  Vector<float> body_masses;
  Vector<geometry::coupling::CouplingVec3> body_vels;
  bke::GeometrySet prev_vellum_geo;
  bke::GeometrySet prev_xpbd_geo;
  std::unordered_map<std::string, bke::GeometrySet> prev_kinematic_geos;
  int last_step_index = -1;
  int last_sub_max_step = -1;
  float last_scene_frame = -1.0e9f;
};

static std::mutex &coupling_cache_mutex()
{
  static std::mutex m;
  return m;
}

static std::unordered_map<std::string, CarriedCouplingCacheEntry> &coupling_cache_map()
{
  static std::unordered_map<std::string, CarriedCouplingCacheEntry> cache;
  return cache;
}

static bool load_carried_coupling_state(const std::string &world_token,
                                        const bool has_state,
                                        const bool recovered_from_subworlds,
                                        const int prev_step_index,
                                        const int prev_sub_max_step,
                                        const bool has_scene_frame,
                                        const float scene_frame,
                                        const bool reset,
                                        CarriedCouplingCacheEntry &r_out)
{
  std::lock_guard<std::mutex> lock(coupling_cache_mutex());
  auto &cache = coupling_cache_map();
  auto it = cache.find(world_token);
  if (it == cache.end()) {
    return false;
  }

  const CarriedCouplingCacheEntry &entry = it->second;
  const bool frame_jumped = has_scene_frame && entry.last_scene_frame > -1.0e8f &&
                            (scene_frame < entry.last_scene_frame - 0.5f ||
                             scene_frame > entry.last_scene_frame + 5.5f);
  const bool step_mismatch =
      !has_state || (recovered_from_subworlds ? (entry.last_sub_max_step != prev_sub_max_step) :
                                                (entry.last_step_index != prev_step_index));

  if (reset || frame_jumped || step_mismatch) {
    cache.erase(it);
    return false;
  }

  r_out = entry;
  return true;
}

static void store_carried_coupling_state(const std::string &world_token,
                                         CarriedCouplingCacheEntry &&entry)
{
  std::lock_guard<std::mutex> lock(coupling_cache_mutex());
  auto &cache = coupling_cache_map();
  if (cache.size() > 64 && cache.find(world_token) == cache.end()) {
    cache.clear();
  }
  cache[world_token] = std::move(entry);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Domain Helpers & State Recovery
 * \{ */

static bke::GeometrySet realize_if_instances(bke::GeometrySet geo)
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

static int detect_rbd_engine_from_world(const Bundle *rbd_world)
{
  if (!rbd_world) {
    return 0;
  }
  const rbd_world::RbdWorldExtracted ext = rbd_world::extract_rbd_world(rbd_world);
  auto engine_str_to_int = [](const StringRef name) -> int {
    if (name == "Box3D") {
      return 1;
    }
    if (name == "Box2D") {
      return 2;
    }
    return 0;
  };
  if (ext.state.present && !ext.state.engine.empty()) {
    return engine_str_to_int(ext.state.engine);
  }
  for (const rbd_world::RbdBodiesEntry &e : ext.body_entries) {
    if (!e.engine.empty()) {
      return engine_str_to_int(e.engine);
    }
  }
  return 0;
}

static bke::GeometrySet extract_static_vellum_geometry(const Bundle *vellum_world)
{
  if (!vellum_world) {
    return {};
  }
  const vellum_world::VellumWorldExtracted ext = vellum_world::extract_vellum_world(vellum_world);
  if (!ext.combined_geo.is_empty()) {
    return realize_if_instances(ext.combined_geo);
  }
  Vector<bke::GeometrySet> parts;
  for (const geometry::DeformableBodyDesc &bd : ext.bodies) {
    if (!bd.geometry.is_empty()) {
      parts.append(bd.geometry);
    }
  }
  if (parts.is_empty()) {
    return {};
  }
  if (parts.size() == 1) {
    return realize_if_instances(std::move(parts[0]));
  }
  return realize_if_instances(geometry::join_geometries(parts, {}));
}

static void collect_xpbd_geometries_recursive(const Bundle &b, Vector<bke::GeometrySet> &r_parts)
{
  if (const std::optional<StringRef> btype = b.type()) {
    if (*btype != "Blender.XPBDSolverWorld") {
      return;
    }
  }
  for (const auto &item : b.items()) {
    if (const std::optional<bke::GeometrySet> geo = item.value.as<bke::GeometrySet>()) {
      if (!geo->is_empty()) {
        r_parts.append(*geo);
      }
    }
    else if (const BundlePtr *child = item.value.as_pointer<BundlePtr>()) {
      if (*child) {
        collect_xpbd_geometries_recursive(**child, r_parts);
      }
    }
  }
}

static bke::GeometrySet extract_static_xpbd_geometry(const Bundle *xpbd_world)
{
  if (!xpbd_world) {
    return {};
  }
  Vector<bke::GeometrySet> parts;
  collect_xpbd_geometries_recursive(*xpbd_world, parts);
  if (parts.is_empty()) {
    return {};
  }
  if (parts.size() == 1) {
    return realize_if_instances(std::move(parts[0]));
  }
  return realize_if_instances(geometry::join_geometries(parts, {}));
}

static int compute_subworld_max_step(const multi_physics_world::MultiPhysicsWorldData &world,
                                     float *r_max_time = nullptr,
                                     bool *r_any_stepped = nullptr)
{
  bool any_stepped = false;
  int max_step = -1;
  float max_time = 0.0f;

  auto check_state_bundle = [&](const Bundle *subworld,
                                const StringRef state_key,
                                const StringRef time_key) {
    if (!subworld) {
      return;
    }
    if (const std::optional<BundlePtr> st = subworld->lookup_path<BundlePtr>(state_key);
        st && *st)
    {
      any_stepped = true;
      max_step = std::max(max_step,
                          multi_physics_world::bundle_get_val<int>(**st, "Step Index", 0));
      max_time = std::max(max_time,
                          multi_physics_world::bundle_get_val<float>(**st, time_key, 0.0f));
    }
  };

  check_state_bundle(world.rbd_world.get(), "rbd_state", "Sim Time");
  check_state_bundle(world.vellum_world.get(), "vellum_state", "Sim Time");
  check_state_bundle(world.flip_world.get(), "flip_state", "Last Time");
  check_state_bundle(world.pyro_world.get(), "PyroState", "Last Time");
  check_state_bundle(world.mpm.get(), "mpm_state", "Sim Time");

  if (r_max_time) {
    *r_max_time = max_time;
  }
  if (r_any_stepped) {
    *r_any_stepped = any_stepped;
  }
  return max_step;
}

static bool recover_state_from_subworlds_if_needed(
    multi_physics_world::MultiPhysicsWorldData &world)
{
  if (world.state.present) {
    return false;
  }
  bool any_stepped = false;
  float max_time = 0.0f;
  const int max_step = compute_subworld_max_step(world, &max_time, &any_stepped);
  if (any_stepped) {
    world.state.present = true;
    world.state.step_index = max_step;
    world.state.sim_time = max_time;
    return true;
  }
  return false;
}

static void join_colliding_geometry_key(Bundle &dst,
                                        const Bundle &src,
                                        const StringRef key,
                                        const bool deduplicate_rbd = false)
{
  const BundleItemValue *dst_item = dst.lookup_path(key);
  const BundleItemValue *src_item = src.lookup_path(key);
  if (!dst_item || !src_item) {
    return;
  }
  const std::optional<bke::GeometrySet> g_dst = dst_item->as<bke::GeometrySet>();
  const std::optional<bke::GeometrySet> g_src = src_item->as<bke::GeometrySet>();
  if (!g_dst || !g_src || g_dst->is_empty() || g_src->is_empty()) {
    return;
  }
  int existing_inst = 0;
  int existing_pts = 0;
  if (deduplicate_rbd) {
    if (const bke::Instances *inst = g_dst->get_instances()) {
      existing_inst = inst->instances_num();
    }
    if (const PointCloud *pts = g_dst->get_pointcloud()) {
      existing_pts = pts->totpoint;
    }
  }
  bke::GeometrySet joined = geometry::join_geometries({*g_dst, *g_src}, {});
  if (deduplicate_rbd) {
    rbd_world::deduplicate_body_names(joined, existing_inst, existing_pts);
  }
  multi_physics_world::bundle_set_val<bke::GeometrySet>(dst, key, SOCK_GEOMETRY, joined);
}

static void merge_same_frame_inputs(multi_physics_world::MultiPhysicsWorldData &dst,
                                    const multi_physics_world::MultiPhysicsWorldData &src)
{
  auto merge_sub = [](BundlePtr &d,
                      const BundlePtr &s,
                      const StringRef geo_key,
                      const StringRef extra_key,
                      const bool dedup_rbd) {
    if (!s || s->is_empty()) {
      return;
    }
    if (!d) {
      d = s->copy();
      return;
    }
    Bundle &db = d.ensure_mutable_inplace();
    bke::GeometrySet saved_geo;
    bke::GeometrySet saved_extra;
    if (!geo_key.is_empty()) {
      if (const BundleItemValue *it = db.lookup_path(geo_key);
          it && s->lookup_path(geo_key) != nullptr)
      {
        saved_geo = it->as<bke::GeometrySet>().value_or(bke::GeometrySet());
      }
    }
    if (!extra_key.is_empty()) {
      if (const BundleItemValue *it = db.lookup_path(extra_key);
          it && s->lookup_path(extra_key) != nullptr)
      {
        saved_extra = it->as<bke::GeometrySet>().value_or(bke::GeometrySet());
      }
    }
    db.merge_override(*s);
    if (!saved_geo.is_empty()) {
      Bundle tmp;
      multi_physics_world::bundle_set_val<bke::GeometrySet>(
          tmp, geo_key, SOCK_GEOMETRY, saved_geo);
      join_colliding_geometry_key(db, tmp, geo_key, dedup_rbd);
    }
    if (!saved_extra.is_empty()) {
      Bundle tmp;
      multi_physics_world::bundle_set_val<bke::GeometrySet>(
          tmp, extra_key, SOCK_GEOMETRY, saved_extra);
      join_colliding_geometry_key(db, tmp, extra_key, false);
    }
  };

  merge_sub(dst.rbd_world, src.rbd_world, "bodies", "constraints", true);
  merge_sub(dst.vellum_world, src.vellum_world, "vellum_geometry", "", false);
  merge_sub(dst.flip_world, src.flip_world, "fluid", "", false);
  merge_sub(dst.pyro_world, src.pyro_world, "Volume", "", false);
  merge_sub(dst.mpm, src.mpm, "mpm_particles", "", false);
  if (src.has_xpbd()) {
    if (!dst.xpbd_world) {
      dst.xpbd_world = src.xpbd_world->copy();
    }
    else {
      for (const auto &item : src.xpbd_world->items()) {
        multi_physics_world::add_item_to_subworld(dst.xpbd_world, item.key, item.value, true);
      }
    }
  }
  for (const BundlePtr &force : src.shared_forces) {
    if (force) {
      dst.shared_forces.append(force);
    }
  }
}

static void preserve_solver_config(BundlePtr &subworld,
                                   const StringRef config_key,
                                   const BundlePtr &raw_config)
{
  if (!subworld || !raw_config) {
    return;
  }
  Bundle &dst = subworld.ensure_mutable_inplace();
  if (dst.lookup_path(config_key) == nullptr) {
    BundlePtr copy = raw_config->copy();
    Bundle &cfg = copy.ensure_mutable_inplace();
    if (cfg.lookup_path("reset") != nullptr) {
      multi_physics_world::bundle_set_val<bool>(cfg, "reset", SOCK_BOOLEAN, false);
    }
    cfg.ensure_owns_direct_data();
    multi_physics_world::bundle_set_nested(dst, config_key, std::move(copy));
  }
}

static bool subworld_has_reset_flag(const Bundle *subworld, const StringRef config_key)
{
  if (!subworld) {
    return false;
  }
  if (const std::optional<BundlePtr> cfg = subworld->lookup_path<BundlePtr>(config_key);
      cfg && *cfg)
  {
    return multi_physics_world::bundle_get_val<bool>(**cfg, "reset", false);
  }
  return false;
}

static void strip_initial_subbundles_by_type(Bundle &b,
                                             const StringRef type_a,
                                             const StringRef type_b)
{
  Vector<BundleKey> to_remove;
  for (const auto &item : b.items()) {
    if (const BundlePtr *child = item.value.as_pointer<BundlePtr>()) {
      if (*child) {
        if (const std::optional<StringRef> ct = (*child)->type()) {
          if (*ct == type_a || *ct == type_b) {
            to_remove.append(item.key);
          }
        }
      }
    }
  }
  for (const BundleKey k : to_remove) {
    b.remove(k);
  }
}

static void strip_raw_geometries(Bundle &b)
{
  Vector<BundleKey> to_remove;
  for (const auto &item : b.items()) {
    if (item.value.as<bke::GeometrySet>().has_value()) {
      to_remove.append(item.key);
    }
  }
  for (const BundleKey k : to_remove) {
    b.remove(k);
  }
}

/**
 * Sync non-dynamic (Kinematic/Static) RBD body poses and reference meshes from incoming
 * `RbdBodies` setup bundles into carried `"bodies"` so animated kinematic bodies (like a
 * rotating fan) continue moving on Frame 2+ without re-spawning dynamic bodies.
 */
static void strip_transient_multi_effectors(Bundle &b)
{
  Vector<BundleKey> to_remove;
  for (const auto &item : b.items()) {
    const StringRef key_str = item.key.ustr().ref();
    if (key_str.startswith("__multi_effector_") || key_str.startswith("__deferred_effector_") ||
        key_str.startswith("multi_physics_force_"))
    {
      to_remove.append(item.key);
      continue;
    }
    if (const BundlePtr *child = item.value.as_pointer<BundlePtr>()) {
      if (*child) {
        if (const std::optional<StringRef> ct = (*child)->type()) {
          if (*ct == multi_physics_world::force_bundle_type_name ||
              *ct == multi_physics_world::collider_bundle_type_name ||
              *ct == multi_physics_world::property_bundle_type_name ||
              *ct == multi_physics_world::custom_effector_bundle_type_name ||
              *ct == "Blender.Collider.Mesh" || *ct == "Blender.Force" ||
              *ct == "Blender.CustomEffector.Geometry" || *ct == "Blender.CustomEffector.World")
          {
            to_remove.append(item.key);
          }
        }
      }
    }
  }
  for (const BundleKey k : to_remove) {
    b.remove(k);
  }
}

static void extract_deferred_effectors_from_subworld(BundlePtr &subworld,
                                                     Vector<BundlePtr> &r_out)
{
  if (!subworld || subworld->is_empty()) {
    return;
  }
  Vector<BundleKey> to_remove;
  for (const auto &item : subworld->items()) {
    if (item.key.ustr().ref().startswith("__deferred_effector_")) {
      if (const BundlePtr *child = item.value.as_pointer<BundlePtr>()) {
        if (*child) {
          r_out.append(*child);
        }
      }
      to_remove.append(item.key);
    }
  }
  if (!to_remove.is_empty()) {
    Bundle &mut = subworld.ensure_mutable_inplace();
    for (const BundleKey k : to_remove) {
      mut.remove(k);
    }
  }
}

static bool is_universal_effector_bundle_type(const StringRef t)
{
  return t == multi_physics_world::force_bundle_type_name ||
         t == multi_physics_world::collider_bundle_type_name ||
         t == multi_physics_world::property_bundle_type_name ||
         t == multi_physics_world::custom_effector_bundle_type_name ||
         t == "Blender.Collider.Mesh" || t == "Blender.Force" ||
         t == "Blender.CustomEffector.Geometry" || t == "Blender.CustomEffector.World";
}

static void collect_leaf_effectors_for_domain(const BundlePtr &bundle_ptr,
                                              const uint32_t domain_bit,
                                              Vector<BundlePtr> &r_leaves,
                                              Set<const Bundle *> &visited)
{
  if (!bundle_ptr || bundle_ptr->is_empty() || !visited.add(bundle_ptr.get())) {
    return;
  }
  const Bundle &b = *bundle_ptr;
  if (const std::optional<StringRef> btype = b.type()) {
    const StringRef t = *btype;
    if (is_universal_effector_bundle_type(t)) {
      const int target_domain = multi_physics_world::bundle_get_val<int>(b, "target_domain", 0);
      if (multi_physics_world::matches_domain(target_domain, domain_bit)) {
        r_leaves.append(bundle_ptr);
      }
      return;
    }
    const uint32_t dom = multi_physics_world::classify_bundle_type_domain(t);
    if ((dom & domain_bit) != 0) {
      r_leaves.append(bundle_ptr);
      return;
    }
    if (t == multi_physics_world::world_bundle_type_name) {
      for (const auto &item : b.items()) {
        if (const BundlePtr *child = item.value.as_pointer<BundlePtr>()) {
          collect_leaf_effectors_for_domain(*child, domain_bit, r_leaves, visited);
        }
      }
      return;
    }
    return;
  }
  for (const auto &item : b.items()) {
    if (const BundlePtr *child = item.value.as_pointer<BundlePtr>()) {
      collect_leaf_effectors_for_domain(*child, domain_bit, r_leaves, visited);
    }
  }
}

static void attach_matching_effectors_to_subworld(BundlePtr &subworld,
                                                  const Span<BundlePtr> raw_effectors,
                                                  const Span<BundlePtr> deferred_effectors,
                                                  const uint32_t domain_bit)
{
  if (!subworld || subworld->is_empty()) {
    return;
  }
  Vector<BundlePtr> leaves;
  Set<const Bundle *> visited;
  for (const BundlePtr &b : raw_effectors) {
    collect_leaf_effectors_for_domain(b, domain_bit, leaves, visited);
  }
  for (const BundlePtr &b : deferred_effectors) {
    collect_leaf_effectors_for_domain(b, domain_bit, leaves, visited);
  }
  if (leaves.is_empty()) {
    return;
  }
  Bundle &dst = subworld.ensure_mutable_inplace();
  for (const int i : leaves.index_range()) {
    BundlePtr copy = leaves[i]->copy();
    copy.ensure_mutable_inplace().ensure_owns_direct_data();
    multi_physics_world::bundle_set_nested(
        dst, fmt::format("__multi_effector_{}", i), std::move(copy));
  }
}

static void sync_kinematic_rbd_bodies(Bundle &carried_rbd_world, const Bundle &incoming_rbd_world)
{
  const BundleItemValue *bodies_item = carried_rbd_world.lookup_path(rbd_world::key_bodies);
  if (!bodies_item) {
    return;
  }
  bke::GeometrySet state_geo = bodies_item->as<bke::GeometrySet>().value_or(bke::GeometrySet());
  if (state_geo.is_empty()) {
    return;
  }

  const rbd_world::RbdWorldExtracted anim_ext = rbd_world::extract_rbd_world(&incoming_rbd_world);
  if (anim_ext.body_entries.is_empty()) {
    return;
  }
  Vector<bke::GeometrySet> anim_parts;
  for (const rbd_world::RbdBodiesEntry &e : anim_ext.body_entries) {
    if (!e.geometry.is_empty()) {
      anim_parts.append(e.geometry);
    }
  }
  if (anim_parts.is_empty()) {
    return;
  }
  bke::GeometrySet anim_geo = (anim_parts.size() == 1) ?
                                  anim_parts[0] :
                                  geometry::join_geometries(anim_parts, {});
  if (anim_parts.size() > 1) {
    rbd_world::deduplicate_body_names(anim_geo, 0, 0);
  }

  bool modified = false;

  if (state_geo.has_instances() && anim_geo.has_instances()) {
    bke::Instances &state_inst = *state_geo.get_instances_for_write();
    const bke::Instances &anim_inst = *anim_geo.get_instances();
    const int n_state = state_inst.instances_num();
    const int n_anim = anim_inst.instances_num();
    if (n_state > 0 && n_anim > 0) {
      const bke::AttributeAccessor anim_attrs = anim_inst.attributes();
      const VArray<int> anim_types = *anim_attrs.lookup_or_default<int>(
          "body_type", bke::AttrDomain::Instance, 2);
      const VArray<MStringProperty> anim_names = *anim_attrs.lookup_or_default<MStringProperty>(
          box_engine::attr_body_name, bke::AttrDomain::Instance, MStringProperty{});
      const VArray<float3> anim_shape_sizes = *anim_attrs.lookup_or_default<float3>(
          "shape_size", bke::AttrDomain::Instance, float3(0.25f));
      const bool anim_has_shape_size = anim_attrs.contains("shape_size");

      Map<std::string, int> anim_by_name;
      for (const int j : IndexRange(n_anim)) {
        const std::string name = box_engine::mstring_to_std(anim_names[j]);
        if (!name.empty()) {
          anim_by_name.add(name, j);
        }
      }

      bke::MutableAttributeAccessor state_attrs = state_inst.attributes_for_write();
      const VArray<MStringProperty> state_names = *state_attrs.lookup_or_default<MStringProperty>(
          box_engine::attr_body_name, bke::AttrDomain::Instance, MStringProperty{});
      bke::SpanAttributeWriter<int> state_types = state_attrs.lookup_or_add_for_write_span<int>(
          "body_type",
          bke::AttrDomain::Instance,
          bke::AttributeInitVArray(VArray<int>::from_single(2, n_state)));
      bke::SpanAttributeWriter<float3> prev_pos =
          state_attrs.lookup_or_add_for_write_span<float3>("prev_position",
                                                           bke::AttrDomain::Instance);
      bke::SpanAttributeWriter<math::Quaternion> prev_rot =
          state_attrs.lookup_or_add_for_write_span<math::Quaternion>("prev_rotation",
                                                                     bke::AttrDomain::Instance);
      bke::SpanAttributeWriter<bool> has_prev = state_attrs.lookup_or_add_for_write_span<bool>(
          "has_prev", bke::AttrDomain::Instance);
      bke::SpanAttributeWriter<float3> state_shape_sizes;
      if (anim_has_shape_size) {
        state_shape_sizes = state_attrs.lookup_or_add_for_write_span<float3>(
            "shape_size", bke::AttrDomain::Instance);
      }

      MutableSpan<float4x4> state_tfs = state_inst.transforms_for_write();
      const Span<float4x4> anim_tfs = anim_inst.transforms();
      MutableSpan<int> state_handles = state_inst.reference_handles_for_write();
      const Span<int> anim_handles = anim_inst.reference_handles();
      const Span<bke::InstanceReference> anim_refs = anim_inst.references();
      bool refs_changed = false;

      for (const int i : IndexRange(n_state)) {
        const std::string name = box_engine::mstring_to_std(state_names[i]);
        const int j = !name.empty() ? anim_by_name.lookup_default(name, -1) :
                                      ((anim_by_name.is_empty() && i < n_anim) ? i : -1);
        if (j < 0) {
          continue;
        }
        const int cur_type = state_types ? state_types.span[i] : 2;
        const int new_type = anim_types[j];
        if (cur_type == 2 && new_type == 2) {
          continue;
        }
        if (state_types && cur_type != new_type) {
          state_types.span[i] = new_type;
        }
        if (new_type == 2) {
          continue;
        }

        if (prev_pos && prev_rot && has_prev) {
          prev_pos.span[i] = state_tfs[i].location();
          prev_rot.span[i] = math::normalize(
              math::to_quaternion(math::normalize(state_tfs[i])));
          has_prev.span[i] = true;
        }
        state_tfs[i] = anim_tfs[j];

        if (state_shape_sizes && anim_has_shape_size) {
          state_shape_sizes.span[i] = anim_shape_sizes[j];
        }

        const int ah = anim_handles[j];
        if (ah >= 0 && ah < anim_refs.size() &&
            anim_refs[ah].type() == bke::InstanceReference::Type::GeometrySet)
        {
          const int new_h = state_inst.add_reference(anim_refs[ah]);
          if (state_handles[i] != new_h) {
            state_handles[i] = new_h;
            refs_changed = true;
          }
        }
        modified = true;
      }

      state_types.finish();
      prev_pos.finish();
      prev_rot.finish();
      has_prev.finish();
      if (state_shape_sizes) {
        state_shape_sizes.finish();
      }
      if (refs_changed) {
        state_inst.remove_unused_references();
        state_inst.tag_reference_handles_changed();
      }
    }
  }

  if (state_geo.has_pointcloud() && anim_geo.has_pointcloud()) {
    PointCloud &state_pts = *state_geo.get_pointcloud_for_write();
    const PointCloud &anim_pts = *anim_geo.get_pointcloud();
    const int n_state = state_pts.totpoint;
    const int n_anim = anim_pts.totpoint;
    if (n_state > 0 && n_anim > 0) {
      const bke::AttributeAccessor anim_attrs = anim_pts.attributes();
      const VArray<int> anim_types = *anim_attrs.lookup_or_default<int>(
          "body_type", bke::AttrDomain::Point, 2);
      const VArray<MStringProperty> anim_names = *anim_attrs.lookup_or_default<MStringProperty>(
          box_engine::attr_body_name, bke::AttrDomain::Point, MStringProperty{});
      const Span<float3> anim_pos = anim_pts.positions();
      const VArray<math::Quaternion> anim_rot = *anim_attrs.lookup_or_default<math::Quaternion>(
          "rotation", bke::AttrDomain::Point, math::Quaternion::identity());

      Map<std::string, int> anim_by_name;
      for (const int j : IndexRange(n_anim)) {
        const std::string name = box_engine::mstring_to_std(anim_names[j]);
        if (!name.empty()) {
          anim_by_name.add(name, j);
        }
      }

      bke::MutableAttributeAccessor state_attrs = state_pts.attributes_for_write();
      const VArray<MStringProperty> state_names = *state_attrs.lookup_or_default<MStringProperty>(
          box_engine::attr_body_name, bke::AttrDomain::Point, MStringProperty{});
      bke::SpanAttributeWriter<int> state_types = state_attrs.lookup_or_add_for_write_span<int>(
          "body_type",
          bke::AttrDomain::Point,
          bke::AttributeInitVArray(VArray<int>::from_single(2, n_state)));
      bke::SpanAttributeWriter<math::Quaternion> state_rot =
          state_attrs.lookup_or_add_for_write_span<math::Quaternion>(
              "rotation",
              bke::AttrDomain::Point,
              bke::AttributeInitVArray(
                  VArray<math::Quaternion>::from_single(math::Quaternion::identity(), n_state)));
      bke::SpanAttributeWriter<float3> prev_pos =
          state_attrs.lookup_or_add_for_write_span<float3>("prev_position", bke::AttrDomain::Point);
      bke::SpanAttributeWriter<math::Quaternion> prev_rot =
          state_attrs.lookup_or_add_for_write_span<math::Quaternion>("prev_rotation",
                                                                     bke::AttrDomain::Point);
      bke::SpanAttributeWriter<bool> has_prev = state_attrs.lookup_or_add_for_write_span<bool>(
          "has_prev", bke::AttrDomain::Point);
      MutableSpan<float3> state_pos = state_pts.positions_for_write();

      bool pts_changed = false;
      for (const int i : IndexRange(n_state)) {
        const std::string name = box_engine::mstring_to_std(state_names[i]);
        const int j = !name.empty() ? anim_by_name.lookup_default(name, -1) :
                                      ((anim_by_name.is_empty() && i < n_anim) ? i : -1);
        if (j < 0) {
          continue;
        }
        const int cur_type = state_types ? state_types.span[i] : 2;
        const int new_type = anim_types[j];
        if (cur_type == 2 && new_type == 2) {
          continue;
        }
        if (state_types && cur_type != new_type) {
          state_types.span[i] = new_type;
        }
        if (new_type == 2) {
          continue;
        }

        if (prev_pos && prev_rot && has_prev && state_rot) {
          prev_pos.span[i] = state_pos[i];
          prev_rot.span[i] = state_rot.span[i];
          has_prev.span[i] = true;
        }
        state_pos[i] = anim_pos[j];
        if (state_rot) {
          state_rot.span[i] = anim_rot[j];
        }
        pts_changed = true;
        modified = true;
      }

      state_types.finish();
      state_rot.finish();
      prev_pos.finish();
      prev_rot.finish();
      has_prev.finish();
      if (pts_changed) {
        state_pts.tag_positions_changed();
      }
    }
  }

  if (modified) {
    state_geo.ensure_owns_direct_data();
    multi_physics_world::bundle_set_val<bke::GeometrySet>(
        carried_rbd_world, rbd_world::key_bodies, SOCK_GEOMETRY, state_geo);
  }
}

/** \} */

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("World"_ustr)) {
    return;
  }

  using Clock = std::chrono::steady_clock;
  const auto total_t0 = Clock::now();

  const bool reset_btn = false;

  multi_physics_world::MultiPhysicsWorldData world;
  multi_physics_world::MultiPhysicsWorldData frame_inputs;

  Vector<BundlePtr> raw_effectors;
  List<BundlePtr> effectors_list = params.extract_input<List<BundlePtr>>("Effectors"_ustr);
  if (!effectors_list.is_empty()) {
    MutableSpan<BundlePtr> effs = effectors_list.ensure_span_for_write();
    for (BundlePtr &eb : effs) {
      if (eb && !eb->is_empty()) {
        raw_effectors.append(eb);
      }
    }
  }

  /* Two-pass ingestion of `Worlds` so MultiWorld carried states are always established first
   * and same-frame deferred solver worlds / per-frame effectors merge cleanly without key growth. */
  List<BundlePtr> worlds_list = params.extract_input<List<BundlePtr>>("Worlds"_ustr);
  if (!worlds_list.is_empty()) {
    MutableSpan<BundlePtr> worlds = worlds_list.ensure_span_for_write();
    for (BundlePtr &b : worlds) {
      if (!b) {
        continue;
      }
      const std::optional<StringRef> btype = b->type();
      const bool is_multi = (btype && *btype == multi_physics_world::world_bundle_type_name) ||
                            (!btype && multi_physics_world::has_canonical_multi_world_keys(*b));
      if (is_multi) {
        multi_physics_world::route_effector_bundle_by_type(*b, world, false);
      }
    }
    for (BundlePtr &b : worlds) {
      if (!b) {
        continue;
      }
      const std::optional<StringRef> btype = b->type();
      if (btype && is_universal_effector_bundle_type(*btype)) {
        raw_effectors.append(b);
        continue;
      }
      const bool is_multi = (btype && *btype == multi_physics_world::world_bundle_type_name) ||
                            (!btype && multi_physics_world::has_canonical_multi_world_keys(*b));
      if (!is_multi) {
        multi_physics_world::MultiPhysicsWorldData single_in;
        multi_physics_world::route_effector_bundle_by_type(*b, single_in, true);
        merge_same_frame_inputs(frame_inputs, single_in);
      }
    }
  }

  /* Clear previous frame's broadcast effectors from carried sub-worlds so unplugged effectors
   * stop applying and animated effectors replace cleanly without accumulation. */
  auto strip_carried_effectors = [](BundlePtr &sub) {
    if (sub && !sub->is_empty()) {
      strip_transient_multi_effectors(sub.ensure_mutable_inplace());
    }
  };
  strip_carried_effectors(world.rbd_world);
  strip_carried_effectors(world.vellum_world);
  strip_carried_effectors(world.xpbd_world);
  strip_carried_effectors(world.flip_world);
  strip_carried_effectors(world.pyro_world);
  strip_carried_effectors(world.mpm);

  const bool rbd_reset_req =
      reset_btn ||
      subworld_has_reset_flag(frame_inputs.rbd_world.get(),
                              multi_physics_world::key_rbd_solver_config);
  const bool vellum_reset_req =
      reset_btn ||
      subworld_has_reset_flag(frame_inputs.vellum_world.get(),
                              multi_physics_world::key_vellum_solver_config);
  const bool flip_reset_req =
      reset_btn ||
      subworld_has_reset_flag(frame_inputs.flip_world.get(),
                              multi_physics_world::key_flip_solver_config);
  const bool pyro_reset_req =
      reset_btn ||
      subworld_has_reset_flag(frame_inputs.pyro_world.get(),
                              multi_physics_world::key_pyro_solver_config);
  const bool mpm_reset_req =
      reset_btn ||
      subworld_has_reset_flag(frame_inputs.mpm.get(), multi_physics_world::key_mpm_solver_config);

  /* Merge Pass-2 inputs onto carried MultiWorld:
   * - If a domain is already stepped and incoming deferred solver bundle is stateless (Frame-1
   *   setup wired alongside Simulation Input), strip initial body/constraint/geometry entries so
   *   they are never re-spawned on every frame while still updating live SolverConfig & effectors.
   * - If Reset is requested, replace the carried domain state cleanly with fresh frame_inputs. */
  if (frame_inputs.has_rbd()) {
    const bool carried_stepped =
        world.rbd_world &&
        (world.rbd_world->lookup_path("rbd_state") != nullptr ||
         world.rbd_world->lookup_path("bodies") != nullptr);
    const bool incoming_stateless_deferred =
        frame_inputs.rbd_world->lookup_path(multi_physics_world::key_rbd_solver_config) !=
            nullptr &&
        frame_inputs.rbd_world->lookup_path("rbd_state") == nullptr &&
        frame_inputs.rbd_world->lookup_path("bodies") == nullptr;
    if (rbd_reset_req) {
      world.rbd_world = frame_inputs.rbd_world;
    }
    else {
      if (carried_stepped && incoming_stateless_deferred) {
        sync_kinematic_rbd_bodies(world.rbd_world.ensure_mutable_inplace(),
                                  *frame_inputs.rbd_world);
        strip_initial_subbundles_by_type(
            frame_inputs.rbd_world.ensure_mutable_inplace(), "RbdBodies", "RbdConstraints");
      }
      else if (frame_inputs.rbd_world->lookup_path("rbd_state") != nullptr &&
               frame_inputs.rbd_world->lookup_path("bodies") != nullptr)
      {
        /* Also handle `Sim Input -> RBD Solver -> Worlds` paired with external `RbdBodies`:
         * sync animated Kinematic/Static transforms and prevent Frame-1 body duplication. */
        sync_kinematic_rbd_bodies(frame_inputs.rbd_world.ensure_mutable_inplace(),
                                  *frame_inputs.rbd_world);
        strip_initial_subbundles_by_type(
            frame_inputs.rbd_world.ensure_mutable_inplace(), "RbdBodies", "RbdConstraints");
      }
      multi_physics_world::merge_into_subworld(world.rbd_world, *frame_inputs.rbd_world);
    }
  }

  if (frame_inputs.has_vellum()) {
    const bool carried_stepped =
        world.vellum_world &&
        (world.vellum_world->lookup_path("vellum_state") != nullptr ||
         world.vellum_world->lookup_path("vellum_geometry") != nullptr);
    const bool incoming_stateless_deferred =
        frame_inputs.vellum_world->lookup_path(multi_physics_world::key_vellum_solver_config) !=
            nullptr &&
        frame_inputs.vellum_world->lookup_path("vellum_state") == nullptr &&
        frame_inputs.vellum_world->lookup_path("vellum_geometry") == nullptr;
    if (vellum_reset_req) {
      world.vellum_world = frame_inputs.vellum_world;
    }
    else {
      if (carried_stepped && incoming_stateless_deferred) {
        strip_initial_subbundles_by_type(frame_inputs.vellum_world.ensure_mutable_inplace(),
                                         "VellumBody",
                                         "VellumConstraint");
      }
      multi_physics_world::merge_into_subworld(world.vellum_world, *frame_inputs.vellum_world);
    }
  }

  if (frame_inputs.has_xpbd()) {
    const bool carried_stepped =
        world.xpbd_world && world.xpbd_world->lookup_path("xpbd_multi_stepped") != nullptr;
    const bool incoming_stateless_deferred =
        frame_inputs.xpbd_world->lookup_path(multi_physics_world::key_xpbd_solver_config) !=
            nullptr &&
        frame_inputs.xpbd_world->lookup_path("xpbd_multi_stepped") == nullptr;
    if (reset_btn) {
      world.xpbd_world = frame_inputs.xpbd_world;
    }
    else {
      if (carried_stepped && incoming_stateless_deferred) {
        strip_raw_geometries(frame_inputs.xpbd_world.ensure_mutable_inplace());
      }
      multi_physics_world::merge_into_subworld(world.xpbd_world, *frame_inputs.xpbd_world);
    }
  }

  if (frame_inputs.has_flip()) {
    if (flip_reset_req) {
      world.flip_world = frame_inputs.flip_world;
    }
    else {
      multi_physics_world::merge_into_subworld(world.flip_world, *frame_inputs.flip_world);
    }
  }

  if (frame_inputs.has_pyro()) {
    if (pyro_reset_req) {
      world.pyro_world = frame_inputs.pyro_world;
    }
    else {
      multi_physics_world::merge_into_subworld(world.pyro_world, *frame_inputs.pyro_world);
    }
  }

  if (frame_inputs.has_mpm()) {
    if (mpm_reset_req) {
      world.mpm = frame_inputs.mpm;
    }
    else {
      multi_physics_world::merge_into_subworld(world.mpm, *frame_inputs.mpm);
    }
  }

  /* Broadcast all current-frame MultiPhysicsForce bundles to every active sub-world now that
   * all domain worlds from Pass 1 and Pass 2 have been established (independent of link order). */
  if (!frame_inputs.shared_forces.is_empty()) {
    world.shared_forces = std::move(frame_inputs.shared_forces);
    multi_physics_world::apply_shared_forces_to_active_subworlds(world);
  }

  /* Extract any "__deferred_effector_*" bundles attached by deferred single-domain solvers and
   * distribute unified Effectors (Physics Collider / Force / Property / Custom Effector) cleanly
   * into each active sub-world. */
  Vector<BundlePtr> rbd_deferred_effs;
  Vector<BundlePtr> vellum_deferred_effs;
  Vector<BundlePtr> flip_deferred_effs;
  Vector<BundlePtr> pyro_deferred_effs;
  Vector<BundlePtr> mpm_deferred_effs;
  extract_deferred_effectors_from_subworld(world.rbd_world, rbd_deferred_effs);
  extract_deferred_effectors_from_subworld(world.vellum_world, vellum_deferred_effs);
  extract_deferred_effectors_from_subworld(world.flip_world, flip_deferred_effs);
  extract_deferred_effectors_from_subworld(world.pyro_world, pyro_deferred_effs);
  extract_deferred_effectors_from_subworld(world.mpm, mpm_deferred_effs);

  attach_matching_effectors_to_subworld(
      world.rbd_world, raw_effectors, rbd_deferred_effs, multi_physics_world::MULTI_DOMAIN_RBD);
  attach_matching_effectors_to_subworld(
      world.flip_world, raw_effectors, flip_deferred_effs, multi_physics_world::MULTI_DOMAIN_FLIP);
  attach_matching_effectors_to_subworld(
      world.pyro_world, raw_effectors, pyro_deferred_effs, multi_physics_world::MULTI_DOMAIN_PYRO);
  attach_matching_effectors_to_subworld(
      world.mpm, raw_effectors, mpm_deferred_effs, multi_physics_world::MULTI_DOMAIN_MPM);

  const bool recovered_from_subworlds = recover_state_from_subworlds_if_needed(world);

  /* Core timing & Solver panel controls. */
  const float delta_time = std::max(0.0f, params.extract_input<float>("Delta Time"_ustr));
  const float time_scale = std::max(0.0f, params.extract_input<float>("Time Scale"_ustr));
  const float total_dt = delta_time * time_scale;

  const int coupling_substeps = std::clamp(
      params.extract_input<int>("Coupling Substeps"_ustr), 1, 16);
  constexpr geometry::DeformableDeviceMode device_mode = geometry::DeformableDeviceMode::Auto;

  /* Pure-physics coupling parameters (100% physical properties, no arbitrary scaling sliders). */
  constexpr bool solid_fluid_feedback = true;
  constexpr bool liquid_gas_coupling = true;
  constexpr bool thermal_coupling = true;
  constexpr float feedback_relaxation = 1.0f;
  constexpr float max_delta_v = 50.0f;
  constexpr float porous_cloth_liquid_drag = 2.0f;
  constexpr float liquid_buoyancy = 1.0f;
  constexpr float gas_solid_aerodynamics = 1.0f;
  constexpr float gas_blast_scale = 1.0f;

  /* Read optional deferred SolverConfigs attached by upstream solver nodes. */
  rbd_world::RbdDomainStepOptions rbd_cfg{};
  rbd_cfg.engine = detect_rbd_engine_from_world(world.rbd_world.get());
  BundlePtr rbd_cfg_bundle;
  const bool has_rbd_cfg = multi_physics_world::read_rbd_solver_config(
      world.rbd_world.get(), rbd_cfg, &rbd_cfg_bundle);

  vellum_world::VellumDomainStepOptions vellum_cfg{};
  vellum_cfg.settings.device = device_mode;
  vellum_cfg.settings.iterations = 60;
  vellum_cfg.settings.smoothing_iterations = 6;
  vellum_cfg.settings.collision_passes = 4;
  vellum_cfg.settings.post_collision_passes = 2;
  BundlePtr vellum_deferred_effectors;
  BundlePtr vellum_cfg_bundle;
  const bool has_vellum_cfg = multi_physics_world::read_vellum_solver_config(
      world.vellum_world.get(), vellum_cfg, &vellum_deferred_effectors, &vellum_cfg_bundle);
  if (has_vellum_cfg && device_mode != geometry::DeformableDeviceMode::Auto) {
    vellum_cfg.settings.device = device_mode;
  }
  if (world.vellum_world &&
      world.vellum_world->lookup_path(multi_physics_world::key_vellum_deferred_effectors) !=
          nullptr)
  {
    world.vellum_world.ensure_mutable_inplace().remove_path(
        multi_physics_world::key_vellum_deferred_effectors);
  }

  /* Build combined Vellum effectors bundle (deferred Vellum effectors + matching unified Effectors). */
  {
    Vector<BundlePtr> vellum_leaves;
    Set<const Bundle *> vellum_visited;
    for (const BundlePtr &b : raw_effectors) {
      collect_leaf_effectors_for_domain(
          b, multi_physics_world::MULTI_DOMAIN_VELLUM, vellum_leaves, vellum_visited);
    }
    for (const BundlePtr &b : vellum_deferred_effs) {
      collect_leaf_effectors_for_domain(
          b, multi_physics_world::MULTI_DOMAIN_VELLUM, vellum_leaves, vellum_visited);
    }
    if (!vellum_leaves.is_empty()) {
      BundlePtr combined = vellum_deferred_effectors ? vellum_deferred_effectors->copy() :
                                                       Bundle::create();
      Bundle &cb = combined.ensure_mutable_inplace();
      for (const int i : vellum_leaves.index_range()) {
        BundlePtr copy = vellum_leaves[i]->copy();
        copy.ensure_mutable_inplace().ensure_owns_direct_data();
        multi_physics_world::bundle_set_nested(
            cb, fmt::format("__multi_effector_{}", i), std::move(copy));
      }
      cb.ensure_owns_direct_data();
      vellum_deferred_effectors = std::move(combined);
    }
  }

  xpbd_world::XpbdDomainStepOptions xpbd_cfg{};
  xpbd_cfg.substeps = 5;
  xpbd_cfg.constraint_iterations = 1;
  BundlePtr xpbd_cfg_bundle;
  const bool has_xpbd_cfg = multi_physics_world::read_xpbd_solver_config(
      world.xpbd_world.get(), xpbd_cfg, &xpbd_cfg_bundle);

  flip_world::FlipDomainStepOptions flip_cfg{};
  BundlePtr flip_cfg_bundle;
  const bool has_flip_cfg = multi_physics_world::read_flip_solver_config(
      world.flip_world.get(), flip_cfg, &flip_cfg_bundle);

  pyro_world::PyroDomainStepOptions pyro_cfg{};
  BundlePtr pyro_cfg_bundle;
  const bool has_pyro_cfg = multi_physics_world::read_pyro_solver_config(
      world.pyro_world.get(), pyro_cfg, &pyro_cfg_bundle);

  mpm_world::MpmDomainStepOptions mpm_cfg{};
  BundlePtr mpm_cfg_bundle;
  const bool has_mpm_cfg = multi_physics_world::read_mpm_solver_config(
      world.mpm.get(), mpm_cfg, &mpm_cfg_bundle);

  const bool rbd_active = world.has_rbd();
  const bool vellum_active = world.has_vellum();
  const bool xpbd_active = world.has_xpbd();
  const bool flip_active = world.has_flip();
  const bool pyro_active = world.has_pyro();
  const bool mpm_active = world.has_mpm();

  uint32_t active_mask = multi_physics_world::MULTI_DOMAIN_NONE;
  if (rbd_active) {
    active_mask |= multi_physics_world::MULTI_DOMAIN_RBD;
  }
  if (vellum_active) {
    active_mask |= multi_physics_world::MULTI_DOMAIN_VELLUM;
  }
  if (xpbd_active) {
    active_mask |= multi_physics_world::MULTI_DOMAIN_XPBD;
  }
  if (flip_active) {
    active_mask |= multi_physics_world::MULTI_DOMAIN_FLIP;
  }
  if (pyro_active) {
    active_mask |= multi_physics_world::MULTI_DOMAIN_PYRO;
  }
  if (mpm_active) {
    active_mask |= multi_physics_world::MULTI_DOMAIN_MPM;
  }

  /* Resolve stable world token for persistent cross-frame coupling cache. */
  std::string world_token = world.state.world_token;
  if (world_token.empty()) {
    const std::string obj_prefix = (params.self_object() != nullptr) ?
                                       std::string(params.self_object()->id.name) + "_" :
                                       std::string();
    world_token = obj_prefix +
                  multi_physics_world::make_unique_multi_key("multi_world_", params);
  }

  bool has_scene_frame = false;
  float scene_frame = 0.0f;
  if (const Depsgraph *depsgraph = params.depsgraph()) {
    scene_frame = float(DEG_get_ctime(depsgraph));
    has_scene_frame = true;
  }

  const bool any_domain_reset = reset_btn || rbd_cfg.reset || vellum_cfg.reset || flip_cfg.reset ||
                                pyro_cfg.reset || mpm_cfg.reset;
  const bool effective_reset = any_domain_reset || !world.state.present;
  const int prev_step_index = world.state.present ? world.state.step_index : -1;
  const int prev_sub_max_step = compute_subworld_max_step(world);
  const float prev_sim_time = effective_reset ? 0.0f : world.state.sim_time;
  const int next_step_index = effective_reset ? 0 : (world.state.step_index + 1);

  CarriedCouplingCacheEntry carried;
  const bool has_carried = load_carried_coupling_state(world_token,
                                                       world.state.present,
                                                       recovered_from_subworlds,
                                                       prev_step_index,
                                                       prev_sub_max_step,
                                                       has_scene_frame,
                                                       scene_frame,
                                                       any_domain_reset,
                                                       carried);

  /* Early out only if no time elapses on an already-initialized world, or no domain is active.
   * On Frame 1 (`effective_reset`), always run 1 initialization pass (`macro_dt = 0.0f`) so
   * FLIP water tanks, Pyro sources, Vellum, XPBD, and RBD initialize visible Frame-1 geometry. */
  if ((total_dt <= 0.0f && !effective_reset) ||
      active_mask == multi_physics_world::MULTI_DOMAIN_NONE)
  {
    world.state.present = true;
    world.state.active_domains_mask = int(active_mask);
    world.state.world_token = world_token;
    world.state.last_macro_steps = 0;
    world.state.coupling_iterations = 0;
    world.state.total_step_ms = 0.0f;
    world.state.rbd_step_ms = 0.0f;
    world.state.vellum_step_ms = 0.0f;
    world.state.xpbd_step_ms = 0.0f;
    world.state.flip_step_ms = 0.0f;
    world.state.pyro_step_ms = 0.0f;
    world.state.mpm_step_ms = 0.0f;
    params.set_output("World"_ustr, multi_physics_world::build_multi_physics_world(world));
    return;
  }

  /* Seed previous deformable geometries for swept velocity colliders on macro-step 0. */
  bke::GeometrySet prev_vellum_geo = has_carried ? carried.prev_vellum_geo : bke::GeometrySet();
  if (vellum_active && prev_vellum_geo.is_empty()) {
    prev_vellum_geo = extract_static_vellum_geometry(world.vellum_world.get());
  }
  bke::GeometrySet prev_xpbd_geo = has_carried ? carried.prev_xpbd_geo : bke::GeometrySet();
  if (xpbd_active && prev_xpbd_geo.is_empty()) {
    prev_xpbd_geo = extract_static_xpbd_geometry(world.xpbd_world.get());
  }

  std::vector<geometry::coupling::CouplingBodyWrench> pending_rbd_wrenches =
      has_carried ? std::move(carried.rbd_wrenches) :
                    std::vector<geometry::coupling::CouplingBodyWrench>{};
  Vector<float> last_body_masses = has_carried ? std::move(carried.body_masses) : Vector<float>{};
  Vector<geometry::coupling::CouplingVec3> last_body_vels =
      has_carried ? std::move(carried.body_vels) : Vector<geometry::coupling::CouplingVec3>{};

  const int num_macro_steps = (total_dt <= 0.0f) ? 1 : coupling_substeps;
  const float macro_dt = (total_dt <= 0.0f) ? 0.0f : (total_dt / float(num_macro_steps));

  std::unordered_map<std::string, bke::GeometrySet> prev_kinematic_geos =
      has_carried ? std::move(carried.prev_kinematic_geos) :
                    std::unordered_map<std::string, bke::GeometrySet>{};

  geometry::coupling::MultiCudaFieldView prev_flip_view{};
  geometry::coupling::MultiCudaFieldView prev_pyro_view{};

  float rbd_step_ms_total = 0.0f;
  float vellum_step_ms_total = 0.0f;
  float xpbd_step_ms_total = 0.0f;
  float flip_step_ms_total = 0.0f;
  float pyro_step_ms_total = 0.0f;
  float mpm_step_ms_total = 0.0f;

  /* Collect World-type Physics Custom Effectors across all effector inputs. */
  multi_physics_world::UnifiedEffectors world_custom_effs;
  {
    Vector<BundlePtr> all_eff_inputs = raw_effectors;
    all_eff_inputs.extend(rbd_deferred_effs);
    all_eff_inputs.extend(vellum_deferred_effs);
    all_eff_inputs.extend(flip_deferred_effs);
    all_eff_inputs.extend(pyro_deferred_effs);
    all_eff_inputs.extend(mpm_deferred_effs);
    multi_physics_world::collect_unified_effectors(
        all_eff_inputs,
        multi_physics_world::MULTI_DOMAIN_RBD | multi_physics_world::MULTI_DOMAIN_VELLUM |
            multi_physics_world::MULTI_DOMAIN_FLIP | multi_physics_world::MULTI_DOMAIN_PYRO |
            multi_physics_world::MULTI_DOMAIN_MPM,
        world_custom_effs);
  }

  /* Execute Pre-Solve World-type Physics Custom Effectors if present. */
  if (!world_custom_effs.custom_effectors.is_empty()) {
    bool has_pre_world = false;
    for (const auto &ce : world_custom_effs.custom_effectors) {
      if (ce.enable && ce.type == 1 && ce.stage == 0 && ce.closure) {
        has_pre_world = true;
        break;
      }
    }
    if (has_pre_world) {
      BundlePtr mw_pre = multi_physics_world::build_multi_physics_world(world);
      multi_physics_world::evaluate_physics_world_custom_effectors(
          params, world_custom_effs.custom_effectors, 0, mw_pre, prev_sim_time, total_dt);
      if (mw_pre) {
        world = multi_physics_world::extract_multi_physics_world(mw_pre.get());
        if (world.state.world_token.empty()) {
          world.state.world_token = world_token;
        }
      }
    }
  }

  /* ------------------------------------------------------------------ */
  /* Staggered Multi-Physics Coupling Macro-Step Loop                   */
  /* ------------------------------------------------------------------ */
  for (int k = 0; k < num_macro_steps; ++k) {
    const bool step_reset = effective_reset && (k == 0);
    std::vector<geometry::coupling::CouplingBodyWrench> next_rbd_wrenches;

    Vector<SharedColliderProxy> rbd_proxies;
    Vector<geometry::coupling::CouplingVec3> rbd_body_coms_by_id;
    Vector<geometry::coupling::CouplingVec3> rbd_body_extents_by_id;
    Vector<geometry::coupling::CouplingVec3> rbd_body_vels_by_id;

    /* 1. RBD domain step (receives stabilized feedback wrenches from previous macro-step). */
    if (rbd_active) {
      if (solid_fluid_feedback && !pending_rbd_wrenches.empty()) {
        const int32_t num_known_bodies = int32_t(last_body_masses.size());
        const float *masses_ptr = (num_known_bodies > 0) ? last_body_masses.data() : nullptr;
        const geometry::coupling::CouplingVec3 *vels_ptr =
            (last_body_vels.size() == last_body_masses.size() && num_known_bodies > 0) ?
                last_body_vels.data() :
                nullptr;
        geometry::coupling::stabilize_body_wrenches(masses_ptr,
                                                    vels_ptr,
                                                    num_known_bodies,
                                                    macro_dt,
                                                    feedback_relaxation,
                                                    max_delta_v,
                                                    pending_rbd_wrenches);
      }
      else {
        pending_rbd_wrenches.clear();
      }

      rbd_world::RbdDomainStepOptions rbd_opts = rbd_cfg;
      rbd_opts.dt = macro_dt;
      rbd_opts.reset = step_reset;
      rbd_opts.extract_collider_proxies = (vellum_active || xpbd_active || mpm_active ||
                                           flip_active || pyro_active);

      Vector<SharedColliderProxy> rbd_extra_colliders;
      if (vellum_active && !prev_vellum_geo.is_empty()) {
        SharedColliderProxy vp;
        vp.key = "multi_vellum_body";
        vp.rbd_body_id = -1;
        auto prev_it = prev_kinematic_geos.find(vp.key);
        vp.prev_geo = (prev_it != prev_kinematic_geos.end() && !prev_it->second.is_empty()) ?
                          prev_it->second :
                          prev_vellum_geo;
        vp.curr_geo = prev_vellum_geo;
        prev_kinematic_geos[vp.key] = prev_vellum_geo;
        rbd_extra_colliders.append(std::move(vp));
      }
      if (xpbd_active && !prev_xpbd_geo.is_empty()) {
        SharedColliderProxy xp;
        xp.key = "multi_xpbd_body";
        xp.rbd_body_id = -1;
        auto prev_it = prev_kinematic_geos.find(xp.key);
        xp.prev_geo = (prev_it != prev_kinematic_geos.end() && !prev_it->second.is_empty()) ?
                          prev_it->second :
                          prev_xpbd_geo;
        xp.curr_geo = prev_xpbd_geo;
        prev_kinematic_geos[xp.key] = prev_xpbd_geo;
        rbd_extra_colliders.append(std::move(xp));
      }

      rbd_world::RbdDomainStepResult rbd_res = rbd_world::step_rbd_domain(
          params,
          world.rbd_world,
          rbd_opts,
          Span<geometry::coupling::CouplingBodyWrench>(pending_rbd_wrenches.data(),
                                                      pending_rbd_wrenches.size()),
          rbd_extra_colliders.as_span());

      world.rbd_world = std::move(rbd_res.world_out);
      rbd_step_ms_total += rbd_res.step_ms;
      rbd_proxies = std::move(rbd_res.body_proxies);
      last_body_masses = std::move(rbd_res.body_masses);
      last_body_vels = std::move(rbd_res.body_vels);

      for (SharedColliderProxy &p : rbd_proxies) {
        if (p.mass <= 0.0f && !p.curr_geo.is_empty()) {
          auto prev_it = prev_kinematic_geos.find(p.key);
          if (prev_it != prev_kinematic_geos.end() && !prev_it->second.is_empty()) {
            p.prev_geo = prev_it->second;
          }
          prev_kinematic_geos[p.key] = p.curr_geo;
        }
      }

      int32_t num_rbd_bodies = int32_t(last_body_masses.size());
      for (const SharedColliderProxy &p : rbd_proxies) {
        if (p.rbd_body_id >= num_rbd_bodies) {
          num_rbd_bodies = p.rbd_body_id + 1;
        }
      }
      if (num_rbd_bodies > 0) {
        rbd_body_coms_by_id.resize(num_rbd_bodies, geometry::coupling::CouplingVec3{});
        rbd_body_extents_by_id.resize(
            num_rbd_bodies, geometry::coupling::CouplingVec3{0.25f, 0.25f, 0.25f});
        rbd_body_vels_by_id.resize(num_rbd_bodies, geometry::coupling::CouplingVec3{});
        const int32_t copy_vels = std::min(num_rbd_bodies, int32_t(last_body_vels.size()));
        for (int32_t i = 0; i < copy_vels; ++i) {
          rbd_body_vels_by_id[i] = last_body_vels[i];
        }
        for (const SharedColliderProxy &p : rbd_proxies) {
          if (p.rbd_body_id >= 0 && p.rbd_body_id < num_rbd_bodies) {
            rbd_body_coms_by_id[p.rbd_body_id] = geometry::coupling::CouplingVec3{
                p.com.x, p.com.y, p.com.z};
            rbd_body_extents_by_id[p.rbd_body_id] = geometry::coupling::CouplingVec3{
                p.half_extents.x, p.half_extents.y, p.half_extents.z};
            if (p.rbd_body_id >= copy_vels) {
              rbd_body_vels_by_id[p.rbd_body_id] = geometry::coupling::CouplingVec3{
                  p.lin_vel.x, p.lin_vel.y, p.lin_vel.z};
            }
          }
        }
      }
    }

    const Vector<SharedColliderProxy> &solid_colliders = rbd_proxies;
    Vector<SharedColliderProxy> fluid_colliders = solid_colliders;

    std::vector<geometry::coupling::CouplingMomentumDeposit> flip_porous_deposits;
    std::vector<geometry::coupling::CouplingMomentumDeposit> pyro_thermal_deposits;

    /* 2. Vellum domain step (RBD colliders + FLIP/Pyro field views -> collider, wrenches, deposits). */
    if (vellum_active) {
      vellum_world::VellumDomainStepOptions v_opts = vellum_cfg;
      v_opts.dt = macro_dt;
      v_opts.reset = step_reset;

      Vector<int32_t> col_rbd_ids;
      Vector<geometry::coupling::CouplingVec3> col_coms;
      col_rbd_ids.reserve(solid_colliders.size());
      col_coms.reserve(solid_colliders.size());
      for (const SharedColliderProxy &p : solid_colliders) {
        col_rbd_ids.append(p.rbd_body_id);
        col_coms.append(geometry::coupling::CouplingVec3{p.com.x, p.com.y, p.com.z});
      }

      geometry::DeformableCouplingInputs v_cpl_in{};
      v_cpl_in.collider_rbd_ids = col_rbd_ids.is_empty() ? nullptr : col_rbd_ids.data();
      v_cpl_in.collider_coms = col_coms.is_empty() ? nullptr : col_coms.data();
      v_cpl_in.num_colliders = int32_t(solid_colliders.size());
      if (prev_flip_view.valid) {
        v_cpl_in.flip_field = &prev_flip_view;
        v_cpl_in.porous_drag = porous_cloth_liquid_drag;
        v_cpl_in.buoyancy_scale = liquid_buoyancy;
      }
      if (prev_pyro_view.valid) {
        v_cpl_in.pyro_field = &prev_pyro_view;
        v_cpl_in.aero_drag = gas_solid_aerodynamics;
        v_cpl_in.aero_lift = gas_solid_aerodynamics * 0.25f;
        v_cpl_in.burn_rate = thermal_coupling ? 0.5f : 0.0f;
        v_cpl_in.ignition_temp = 0.8f;
      }

      geometry::DeformableCouplingOutputs v_cpl_out;
      vellum_world::VellumDomainStepResult v_res = vellum_world::step_vellum_domain(
          params,
          world.vellum_world,
          (k == 0) ? vellum_deferred_effectors : BundlePtr{},
          v_opts,
          solid_colliders.as_span(),
          &v_cpl_in,
          &v_cpl_out);

      world.vellum_world = std::move(v_res.world_out);
      vellum_step_ms_total += v_res.step_ms;

      if (!v_res.combined_geo.is_empty()) {
        SharedColliderProxy vellum_proxy;
        vellum_proxy.key = "multi_vellum_body";
        vellum_proxy.rbd_body_id = -1;
        vellum_proxy.prev_geo = prev_vellum_geo.is_empty() ? v_res.combined_geo : prev_vellum_geo;
        vellum_proxy.curr_geo = v_res.combined_geo;
        fluid_colliders.append(std::move(vellum_proxy));
        prev_vellum_geo = std::move(v_res.combined_geo);
      }

      if (solid_fluid_feedback && !v_cpl_out.rbd_wrenches.empty()) {
        geometry::coupling::accumulate_body_wrenches(
            v_cpl_out.rbd_wrenches, next_rbd_wrenches, 1.0f);
      }
      if (solid_fluid_feedback && !v_cpl_out.flip_porous_deposits.empty()) {
        flip_porous_deposits.insert(flip_porous_deposits.end(),
                                    v_cpl_out.flip_porous_deposits.begin(),
                                    v_cpl_out.flip_porous_deposits.end());
      }
      if (thermal_coupling && !v_cpl_out.pyro_thermal_deposits.empty()) {
        pyro_thermal_deposits.insert(pyro_thermal_deposits.end(),
                                     v_cpl_out.pyro_thermal_deposits.begin(),
                                     v_cpl_out.pyro_thermal_deposits.end());
      }
    }

    /* 3. XPBD domain step (RBD colliders + FLIP/Pyro field views -> collider, wrenches, deposits). */
    if (xpbd_active) {
      xpbd_world::XpbdDomainStepOptions x_opts = xpbd_cfg;
      x_opts.dt = macro_dt;
      x_opts.flip_drag = porous_cloth_liquid_drag;
      x_opts.flip_buoyancy = liquid_buoyancy;
      x_opts.pyro_drag = gas_solid_aerodynamics;

      xpbd_world::XpbdDomainStepResult x_res = xpbd_world::step_xpbd_domain(
          params,
          world.xpbd_world,
          x_opts,
          solid_colliders.as_span(),
          prev_flip_view.valid ? &prev_flip_view : nullptr,
          prev_pyro_view.valid ? &prev_pyro_view : nullptr);

      world.xpbd_world = std::move(x_res.world_out);
      if (world.xpbd_world) {
        multi_physics_world::bundle_set_val<bool>(
            world.xpbd_world.ensure_mutable_inplace(), "xpbd_multi_stepped", SOCK_BOOLEAN, true);
      }
      xpbd_step_ms_total += x_res.step_ms;

      if (!x_res.combined_geo.is_empty()) {
        SharedColliderProxy xpbd_proxy;
        xpbd_proxy.key = "multi_xpbd_body";
        xpbd_proxy.rbd_body_id = -1;
        xpbd_proxy.prev_geo = prev_xpbd_geo.is_empty() ? x_res.combined_geo : prev_xpbd_geo;
        xpbd_proxy.curr_geo = x_res.combined_geo;
        fluid_colliders.append(std::move(xpbd_proxy));
        prev_xpbd_geo = std::move(x_res.combined_geo);
      }

      if (solid_fluid_feedback && !x_res.rbd_wrenches.empty()) {
        geometry::coupling::accumulate_body_wrenches(x_res.rbd_wrenches, next_rbd_wrenches, 1.0f);
      }
      if (solid_fluid_feedback && !x_res.fluid_deposits.empty()) {
        flip_porous_deposits.insert(flip_porous_deposits.end(),
                                    x_res.fluid_deposits.begin(),
                                    x_res.fluid_deposits.end());
      }
    }

    /* 4. MPM domain step (RBD+Vellum+XPBD colliders + FLIP/Pyro fields -> wrenches, deposits). */
    if (mpm_active) {
      mpm_world::MpmDomainStepOptions m_opts = mpm_cfg;
      m_opts.delta_time = macro_dt;
      m_opts.time_scale = 1.0f;
      m_opts.reset = step_reset;

      mpm_world::MpmDomainStepResult m_res = mpm_world::step_mpm_domain(
          params,
          world.mpm,
          m_opts,
          fluid_colliders.as_span(),
          prev_flip_view.valid ? &prev_flip_view : nullptr,
          prev_pyro_view.valid ? &prev_pyro_view : nullptr);

      world.mpm = std::move(m_res.world_out);
      mpm_step_ms_total += float(m_res.step_ms);

      if (solid_fluid_feedback && !m_res.rbd_wrenches.empty()) {
        geometry::coupling::accumulate_body_wrenches(
            m_res.rbd_wrenches, next_rbd_wrenches, 1.0f);
      }
      if (solid_fluid_feedback && !m_res.fluid_deposits.empty()) {
        flip_porous_deposits.insert(flip_porous_deposits.end(),
                                    m_res.fluid_deposits.begin(),
                                    m_res.fluid_deposits.end());
      }
      if ((liquid_gas_coupling || thermal_coupling) && !m_res.pyro_deposits.empty()) {
        pyro_thermal_deposits.insert(pyro_thermal_deposits.end(),
                                     m_res.pyro_deposits.begin(),
                                     m_res.pyro_deposits.end());
      }
      if (!m_res.particles_geo.is_empty()) {
        const PointCloud *pc = m_res.particles_geo.get_pointcloud();
        if (m_res.particles_geo.has_mesh() || (pc != nullptr && pc->totpoint > 0)) {
          SharedColliderProxy mpm_proxy;
          mpm_proxy.key = "multi_mpm_body";
          mpm_proxy.rbd_body_id = -1;
          auto prev_it = prev_kinematic_geos.find(mpm_proxy.key);
          mpm_proxy.prev_geo = (prev_it != prev_kinematic_geos.end() && !prev_it->second.is_empty()) ?
                                   prev_it->second :
                                   m_res.particles_geo;
          mpm_proxy.curr_geo = m_res.particles_geo;
          prev_kinematic_geos[mpm_proxy.key] = m_res.particles_geo;
          fluid_colliders.append(std::move(mpm_proxy));
        }
      }
    }

    /* 5. FLIP liquid domain step (RBD+Vellum+XPBD+MPM colliders + porous deposits + Pyro field). */
    if (flip_active) {
      flip_world::FlipDomainStepOptions f_opts = flip_cfg;
      f_opts.delta_time = macro_dt;
      f_opts.time_scale = 1.0f;
      f_opts.reset = step_reset;

      geometry::FlipCouplingInputs f_cpl_in{};
      if (!rbd_body_coms_by_id.is_empty()) {
        f_cpl_in.collider_coms = rbd_body_coms_by_id.data();
        f_cpl_in.num_collider_bodies = int32_t(rbd_body_coms_by_id.size());
      }
      if (!flip_porous_deposits.empty()) {
        f_cpl_in.porous_deposits = flip_porous_deposits.data();
        f_cpl_in.num_porous_deposits = flip_porous_deposits.size();
      }
      if (liquid_gas_coupling && prev_pyro_view.valid) {
        f_cpl_in.pyro_field = &prev_pyro_view;
        f_cpl_in.pyro_blast_scale = gas_blast_scale;
        f_cpl_in.pyro_evap_rate = thermal_coupling ? 0.25f : 0.0f;
      }
      f_cpl_in.want_collider_wrenches = (solid_fluid_feedback && rbd_active);
      f_cpl_in.want_field_view = (vellum_active || xpbd_active || mpm_active ||
                                  (pyro_active && liquid_gas_coupling));

      geometry::FlipCouplingOutputs f_cpl_out;
      flip_world::FlipDomainStepResult f_res = flip_world::step_flip_domain(
          params,
          world.flip_world,
          f_opts,
          fluid_colliders.as_span(),
          &f_cpl_in,
          &f_cpl_out);

      world.flip_world = std::move(f_res.world_out);
      flip_step_ms_total += f_res.step_ms;
      prev_flip_view = f_cpl_out.field_view;

      if (solid_fluid_feedback && !f_cpl_out.collider_wrenches.empty()) {
        geometry::coupling::accumulate_body_wrenches(
            f_cpl_out.collider_wrenches, next_rbd_wrenches, 1.0f);
      }
      if ((liquid_gas_coupling || thermal_coupling) && !f_cpl_out.pyro_spray_emissions.empty()) {
        pyro_thermal_deposits.insert(pyro_thermal_deposits.end(),
                                     f_cpl_out.pyro_spray_emissions.begin(),
                                     f_cpl_out.pyro_spray_emissions.end());
      }
    }

    /* 6. Pyro gas/fire domain step (RBD+Vellum+XPBD+MPM colliders + FLIP field + thermal/spray + RBD bounds). */
    if (pyro_active) {
      pyro_world::PyroDomainStepOptions p_opts = pyro_cfg;
      p_opts.delta_time = macro_dt;
      p_opts.time_scale = 1.0f;
      p_opts.reset = step_reset;

      geometry::PyroCouplingInputs p_cpl_in{};
      if (liquid_gas_coupling && prev_flip_view.valid) {
        p_cpl_in.flip_field = &prev_flip_view;
      }
      if (!pyro_thermal_deposits.empty()) {
        p_cpl_in.thermal_deposits = pyro_thermal_deposits.data();
        p_cpl_in.num_thermal_deposits = pyro_thermal_deposits.size();
      }
      if (rbd_active && solid_fluid_feedback && !rbd_body_coms_by_id.is_empty()) {
        p_cpl_in.rbd_body_coms = rbd_body_coms_by_id.data();
        p_cpl_in.rbd_body_extents = rbd_body_extents_by_id.data();
        p_cpl_in.rbd_body_vels = rbd_body_vels_by_id.data();
        p_cpl_in.num_rbd_bodies = int32_t(rbd_body_coms_by_id.size());
        p_cpl_in.blast_scale = gas_blast_scale;
        p_cpl_in.drag_coeff = gas_solid_aerodynamics;
      }
      p_cpl_in.want_field_view = (vellum_active || xpbd_active || mpm_active ||
                                  (flip_active && liquid_gas_coupling));

      geometry::PyroCouplingOutputs p_cpl_out;
      pyro_world::PyroDomainStepResult p_res = pyro_world::step_pyro_domain(
          params,
          world.pyro_world,
          p_opts,
          fluid_colliders.as_span(),
          &p_cpl_in,
          &p_cpl_out);

      world.pyro_world = std::move(p_res.world_out);
      pyro_step_ms_total += p_res.step_ms;
      prev_pyro_view = p_cpl_out.field_view;

      if (solid_fluid_feedback && !p_cpl_out.rbd_blast_wrenches.empty()) {
        geometry::coupling::accumulate_body_wrenches(
            p_cpl_out.rbd_blast_wrenches, next_rbd_wrenches, 1.0f);
      }
    }

    pending_rbd_wrenches = std::move(next_rbd_wrenches);
  }

  /* Preserve deferred solver configs across frames inside Simulation Zones. */
  if (has_rbd_cfg) {
    preserve_solver_config(
        world.rbd_world, multi_physics_world::key_rbd_solver_config, rbd_cfg_bundle);
  }
  if (has_vellum_cfg) {
    preserve_solver_config(
        world.vellum_world, multi_physics_world::key_vellum_solver_config, vellum_cfg_bundle);
  }
  if (has_xpbd_cfg) {
    preserve_solver_config(
        world.xpbd_world, multi_physics_world::key_xpbd_solver_config, xpbd_cfg_bundle);
  }
  if (has_flip_cfg) {
    preserve_solver_config(
        world.flip_world, multi_physics_world::key_flip_solver_config, flip_cfg_bundle);
  }
  if (has_pyro_cfg) {
    preserve_solver_config(
        world.pyro_world, multi_physics_world::key_pyro_solver_config, pyro_cfg_bundle);
  }
  if (has_mpm_cfg) {
    preserve_solver_config(
        world.mpm, multi_physics_world::key_mpm_solver_config, mpm_cfg_bundle);
  }

  /* Persist end-of-frame wrenches and deformable geometries for frame N+1 macro-step k=0. */
  CarriedCouplingCacheEntry save_entry;
  save_entry.rbd_wrenches = std::move(pending_rbd_wrenches);
  save_entry.body_masses = std::move(last_body_masses);
  save_entry.body_vels = std::move(last_body_vels);
  save_entry.prev_vellum_geo = std::move(prev_vellum_geo);
  save_entry.prev_xpbd_geo = std::move(prev_xpbd_geo);
  save_entry.prev_kinematic_geos = std::move(prev_kinematic_geos);
  save_entry.last_step_index = next_step_index;
  save_entry.last_sub_max_step = compute_subworld_max_step(world);
  save_entry.last_scene_frame = has_scene_frame ? scene_frame : -1.0e9f;
  store_carried_coupling_state(world_token, std::move(save_entry));

  const float total_ms = std::chrono::duration<float, std::milli>(Clock::now() - total_t0).count();

  world.state.present = true;
  world.state.step_index = next_step_index;
  world.state.sim_time = prev_sim_time + total_dt;
  world.state.last_macro_steps = num_macro_steps;
  world.state.coupling_iterations = num_macro_steps;
  world.state.active_domains_mask = int(active_mask);
  world.state.total_step_ms = total_ms;
  world.state.rbd_step_ms = rbd_step_ms_total;
  world.state.vellum_step_ms = vellum_step_ms_total;
  world.state.xpbd_step_ms = xpbd_step_ms_total;
  world.state.flip_step_ms = flip_step_ms_total;
  world.state.pyro_step_ms = pyro_step_ms_total;
  world.state.mpm_step_ms = mpm_step_ms_total;
  world.state.world_token = world_token;

  /* Strip transient per-frame effector attachments before outputting MultiWorld. */
  strip_carried_effectors(world.rbd_world);
  strip_carried_effectors(world.vellum_world);
  strip_carried_effectors(world.xpbd_world);
  strip_carried_effectors(world.flip_world);
  strip_carried_effectors(world.pyro_world);
  strip_carried_effectors(world.mpm);

  BundlePtr mw_out = multi_physics_world::build_multi_physics_world(world);
  if (!world_custom_effs.custom_effectors.is_empty()) {
    multi_physics_world::evaluate_physics_world_custom_effectors(params,
                                                                 world_custom_effs.custom_effectors,
                                                                 1,
                                                                 mw_out,
                                                                 prev_sim_time + total_dt,
                                                                 total_dt);
  }
  params.set_output("World"_ustr, std::move(mw_out));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeMultiPhysicsSolver"_ustr);
  ntype.ui_name = "Multi-Physics Solver";
  ntype.ui_description =
      "Pure-physics coupled multi-physics solver orchestrating RBD, Vellum, XPBD, FLIP liquid, "
      "and Pyro fire/smoke domains from any mix of solver worlds and effectors";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.default_width = 220;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_multi_physics_solver_cc
