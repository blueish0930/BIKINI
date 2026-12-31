/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * Shared Multi-Physics World State Bundle helpers for Pack Multi-World,
 * Unpack Multi-World, and Multi-Physics Solver.
 */

#pragma once

#include <cstdint>
#include <string>

#include <fmt/format.h>

#include "BLI_compute_context.hh"
#include "BLI_set.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "DNA_node_types.h"

#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_socket_value.hh"

#include "NOD_geometry_exec.hh"
#include "NOD_geometry_nodes_bundle.hh"
#include "NOD_geometry_nodes_closure.hh"
#include "NOD_geometry_nodes_closure_eval.hh"
#include "NOD_geometry_nodes_multi_physics_bundles.hh"

#include "node_geo_solver_stepping.hh"

namespace blender::nodes::multi_physics_world {

inline constexpr StringRefNull key_rbd = "rbd";
inline constexpr StringRefNull key_vellum = "vellum";
inline constexpr StringRefNull key_xpbd = "xpbd";
inline constexpr StringRefNull key_flip = "flip";
inline constexpr StringRefNull key_pyro = "pyro";
inline constexpr StringRefNull key_mpm = "mpm";
inline constexpr StringRefNull key_state = "multi_state";

inline constexpr StringRefNull key_rbd_solver_config = "rbd_solver_config";
inline constexpr StringRefNull key_vellum_solver_config = "vellum_solver_config";
inline constexpr StringRefNull key_vellum_deferred_effectors = "vellum_deferred_effectors";
inline constexpr StringRefNull key_xpbd_solver_config = "xpbd_solver_config";
inline constexpr StringRefNull key_flip_solver_config = "flip_solver_config";
inline constexpr StringRefNull key_pyro_solver_config = "pyro_solver_config";
inline constexpr StringRefNull key_mpm_solver_config = "mpm_solver_config";

inline constexpr StringRefNull world_bundle_type_name = "Blender.MultiPhysicsWorld";
inline constexpr StringRefNull state_bundle_type_name = "MultiPhysicsState";
inline constexpr StringRefNull force_bundle_type_name = "MultiPhysicsForce";
inline constexpr StringRefNull collider_bundle_type_name = "PhysicsCollider";
inline constexpr StringRefNull property_bundle_type_name = "PhysicsProperty";
inline constexpr StringRefNull custom_effector_bundle_type_name = "PhysicsCustomEffector";

enum class PhysicsTargetDomain : int {
  All = 0,
  FLIP = 1,
  Pyro = 2,
  Vellum = 3,
  RBD = 4,
  MPM = 5,
};

enum MultiPhysicsDomainMask : uint32_t {
  MULTI_DOMAIN_NONE = 0u,
  MULTI_DOMAIN_RBD = 1u << 0,
  MULTI_DOMAIN_VELLUM = 1u << 1,
  MULTI_DOMAIN_XPBD = 1u << 2,
  MULTI_DOMAIN_FLIP = 1u << 3,
  MULTI_DOMAIN_PYRO = 1u << 4,
  MULTI_DOMAIN_MPM = 1u << 5,
};

struct MultiPhysicsStateData {
  bool present = false;
  int step_index = 0;
  float sim_time = 0.0f;
  int last_macro_steps = 0;
  int coupling_iterations = 0;
  int active_domains_mask = 0;
  float total_step_ms = 0.0f;
  float rbd_step_ms = 0.0f;
  float vellum_step_ms = 0.0f;
  float xpbd_step_ms = 0.0f;
  float flip_step_ms = 0.0f;
  float pyro_step_ms = 0.0f;
  float mpm_step_ms = 0.0f;
  std::string world_token;
};

struct MultiPhysicsWorldData {
  BundlePtr rbd_world;
  BundlePtr vellum_world;
  BundlePtr xpbd_world;
  BundlePtr flip_world;
  BundlePtr pyro_world;
  BundlePtr mpm;
  MultiPhysicsStateData state;
  Vector<BundlePtr> shared_forces;

  bool has_rbd() const
  {
    return rbd_world && !rbd_world->is_empty();
  }
  bool has_vellum() const
  {
    return vellum_world && !vellum_world->is_empty();
  }
  bool has_xpbd() const
  {
    return xpbd_world && !xpbd_world->is_empty();
  }
  bool has_flip() const
  {
    return flip_world && !flip_world->is_empty();
  }
  bool has_pyro() const
  {
    return pyro_world && !pyro_world->is_empty();
  }
  bool has_mpm() const
  {
    return mpm && !mpm->is_empty();
  }

  uint32_t present_domains_mask() const
  {
    uint32_t mask = MULTI_DOMAIN_NONE;
    if (this->has_rbd()) {
      mask |= MULTI_DOMAIN_RBD;
    }
    if (this->has_vellum()) {
      mask |= MULTI_DOMAIN_VELLUM;
    }
    if (this->has_xpbd()) {
      mask |= MULTI_DOMAIN_XPBD;
    }
    if (this->has_flip()) {
      mask |= MULTI_DOMAIN_FLIP;
    }
    if (this->has_pyro()) {
      mask |= MULTI_DOMAIN_PYRO;
    }
    if (this->has_mpm()) {
      mask |= MULTI_DOMAIN_MPM;
    }
    return mask;
  }
};

inline uint64_t multi_physics_compute_context_hash(const GeoNodeExecParams &params)
{
  const GeoNodesUserData *ud = params.user_data();
  if (ud && ud->compute_context) {
    return ud->compute_context->hash().hash();
  }
  return 0;
}

inline std::string make_unique_multi_key(const StringRef prefix, const GeoNodeExecParams &params)
{
  const uint32_t node_id = uint32_t(params.node().identifier);
  const uint64_t ctx_hash = multi_physics_compute_context_hash(params);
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

inline void add_item_to_subworld(BundlePtr &dst,
                                 const BundleKey key,
                                 const BundleItemValue &val,
                                 const bool disambiguate_colliding_geometry = false)
{
  if (!dst) {
    dst = Bundle::create();
  }
  Bundle &target = dst.ensure_mutable_inplace();
  if (disambiguate_colliding_geometry && target.contains(key) &&
      val.as<bke::GeometrySet>().has_value())
  {
    const StringRef key_ref = key.ustr().ref();
    const std::string base_key = std::string(key_ref);
    int suffix = 1;
    while (true) {
      const std::string candidate = fmt::format("{}_{}", base_key, suffix++);
      if (const std::optional<BundleKey> cand_key = BundleKey::from_str(candidate)) {
        if (!target.contains(*cand_key)) {
          target.add_override(*cand_key, val);
          return;
        }
      }
    }
  }
  target.add_override(key, val);
}

inline void merge_into_subworld(BundlePtr &dst, const Bundle &src)
{
  if (!dst) {
    dst = src.copy();
    return;
  }
  dst.ensure_mutable_inplace().merge_override(src);
}

inline void add_typed_bundle_to_subworld(BundlePtr &dst,
                                         const StringRef fallback_key,
                                         BundlePtr child)
{
  if (!child) {
    return;
  }
  if (!dst) {
    dst = Bundle::create();
  }
  Bundle &target = dst.ensure_mutable_inplace();
  const std::string base_key = (!fallback_key.is_empty() && BundleKey::is_valid_key(fallback_key)) ?
                                   std::string(fallback_key) :
                                   std::string("item");
  std::string key_str = base_key;
  int suffix = int(target.size());
  while (const std::optional<BundleKey> existing = BundleKey::from_str(key_str)) {
    if (!target.contains(*existing)) {
      break;
    }
    key_str = fmt::format("{}_{}", base_key, suffix++);
  }
  bundle_set_nested(target, key_str, std::move(child));
}

inline MultiPhysicsStateData read_state_bundle(const Bundle &b)
{
  MultiPhysicsStateData s;
  s.present = true;
  s.step_index = bundle_get_val<int>(b, "step_index", 0);
  s.sim_time = bundle_get_val<float>(b, "sim_time", 0.0f);
  s.last_macro_steps = bundle_get_val<int>(b, "last_macro_steps", 0);
  s.coupling_iterations = bundle_get_val<int>(b, "coupling_iterations", 0);
  s.active_domains_mask = bundle_get_val<int>(b, "active_domains_mask", 0);
  s.total_step_ms = bundle_get_val<float>(b, "total_step_ms", 0.0f);
  s.rbd_step_ms = bundle_get_val<float>(b, "rbd_step_ms", 0.0f);
  s.vellum_step_ms = bundle_get_val<float>(b, "vellum_step_ms", 0.0f);
  s.xpbd_step_ms = bundle_get_val<float>(b, "xpbd_step_ms", 0.0f);
  s.flip_step_ms = bundle_get_val<float>(b, "flip_step_ms", 0.0f);
  s.pyro_step_ms = bundle_get_val<float>(b, "pyro_step_ms", 0.0f);
  s.mpm_step_ms = bundle_get_val<float>(b, "mpm_step_ms", 0.0f);
  s.world_token = bundle_get_val<std::string>(b, "world_token", std::string());
  return s;
}

inline BundlePtr write_state_bundle(const MultiPhysicsStateData &s)
{
  BundlePtr state_ptr = Bundle::create();
  Bundle &sb = state_ptr.ensure_mutable_inplace();
  bundle_set_type(sb, state_bundle_type_name);
  bundle_set_val<int>(sb, "step_index", SOCK_INT, s.step_index);
  bundle_set_val<float>(sb, "sim_time", SOCK_FLOAT, s.sim_time);
  bundle_set_val<int>(sb, "last_macro_steps", SOCK_INT, s.last_macro_steps);
  bundle_set_val<int>(sb, "coupling_iterations", SOCK_INT, s.coupling_iterations);
  bundle_set_val<int>(sb, "active_domains_mask", SOCK_INT, s.active_domains_mask);
  bundle_set_val<float>(sb, "total_step_ms", SOCK_FLOAT, s.total_step_ms);
  bundle_set_val<float>(sb, "rbd_step_ms", SOCK_FLOAT, s.rbd_step_ms);
  bundle_set_val<float>(sb, "vellum_step_ms", SOCK_FLOAT, s.vellum_step_ms);
  bundle_set_val<float>(sb, "xpbd_step_ms", SOCK_FLOAT, s.xpbd_step_ms);
  bundle_set_val<float>(sb, "flip_step_ms", SOCK_FLOAT, s.flip_step_ms);
  bundle_set_val<float>(sb, "pyro_step_ms", SOCK_FLOAT, s.pyro_step_ms);
  bundle_set_val<float>(sb, "mpm_step_ms", SOCK_FLOAT, s.mpm_step_ms);
  bundle_set_val<std::string>(sb, "world_token", SOCK_STRING, s.world_token);
  sb.ensure_owns_direct_data();
  return state_ptr;
}

/** Classify a known bundle type string into a domain mask (0 if unrecognized). */
inline uint32_t classify_bundle_type_domain(const StringRef type_name)
{
  if (type_name.startswith("Rbd")) {
    return MULTI_DOMAIN_RBD;
  }
  if (type_name.startswith("Vellum")) {
    return MULTI_DOMAIN_VELLUM;
  }
  if (type_name.startswith("Flip")) {
    return MULTI_DOMAIN_FLIP;
  }
  if (type_name.startswith("Pyro")) {
    return MULTI_DOMAIN_PYRO;
  }
  if (type_name.startswith("Mpm") || type_name.startswith("Blender.Mpm")) {
    return MULTI_DOMAIN_MPM;
  }
  if (type_name == world_bundle_type_name || type_name == state_bundle_type_name ||
      type_name == force_bundle_type_name || type_name == collider_bundle_type_name ||
      type_name == property_bundle_type_name || type_name == custom_effector_bundle_type_name)
  {
    return MULTI_DOMAIN_NONE;
  }
  if (type_name.startswith("Blender.")) {
    return MULTI_DOMAIN_XPBD;
  }
  return MULTI_DOMAIN_NONE;
}

/** Detect whether an untyped bundle is a stepped/assembled single-domain world by its root keys. */
inline uint32_t detect_untyped_world_domain_mask(const Bundle &b)
{
  uint32_t mask = MULTI_DOMAIN_NONE;
  for (const auto &item : b.items()) {
    const StringRef k = item.key.ustr().ref();
    if (k == "bodies" || k == "rbd_state" || k.startswith("rbd_bodies_") ||
        k.startswith("rbd_constraints_"))
    {
      mask |= MULTI_DOMAIN_RBD;
    }
    else if (k == "vellum_geometry" || k == "vellum_state" || k == "vellum_carried_world" ||
             k.startswith("vellum_"))
    {
      mask |= MULTI_DOMAIN_VELLUM;
    }
    else if (k == "fluid" || k == "flip_state" || k == "flip_carried_world" ||
             k.startswith("flip_"))
    {
      mask |= MULTI_DOMAIN_FLIP;
    }
    else if (k == "Volume" || k == "PyroState" || k == "PyroCarriedWorld" || k.startswith("pyro_"))
    {
      mask |= MULTI_DOMAIN_PYRO;
    }
    else if (k == "mpm_particles" || k == "mpm_state" || k == "mpm_carried_world" ||
             k.startswith("mpm_"))
    {
      mask |= MULTI_DOMAIN_MPM;
    }
    else if (const BundlePtr *sub = item.value.as_pointer<BundlePtr>()) {
      if (*sub) {
        if (const std::optional<StringRef> st = (*sub)->type()) {
          mask |= classify_bundle_type_domain(*st);
        }
      }
    }
  }
  return mask;
}

inline bool has_canonical_multi_world_keys(const Bundle &b)
{
  return b.lookup_path(key_rbd) != nullptr || b.lookup_path(key_vellum) != nullptr ||
         b.lookup_path(key_xpbd) != nullptr || b.lookup_path(key_flip) != nullptr ||
         b.lookup_path(key_pyro) != nullptr || b.lookup_path(key_mpm) != nullptr ||
         b.lookup_path(key_state) != nullptr;
}

inline void apply_shared_forces_to_active_subworlds(MultiPhysicsWorldData &io_world)
{
  if (io_world.shared_forces.is_empty()) {
    return;
  }
  auto attach_all = [&](BundlePtr &subworld) {
    if (!subworld || subworld->is_empty()) {
      return;
    }
    Bundle &dst = subworld.ensure_mutable_inplace();
    for (const int i : io_world.shared_forces.index_range()) {
      const BundlePtr &force = io_world.shared_forces[i];
      if (!force) {
        continue;
      }
      BundlePtr copy = force->copy();
      copy.ensure_mutable_inplace().ensure_owns_direct_data();
      bundle_set_nested(dst, fmt::format("multi_physics_force_{}", i), std::move(copy));
    }
  };
  if (io_world.has_rbd()) {
    attach_all(io_world.rbd_world);
  }
  if (io_world.has_vellum()) {
    attach_all(io_world.vellum_world);
  }
  if (io_world.has_xpbd()) {
    attach_all(io_world.xpbd_world);
  }
  if (io_world.has_flip()) {
    attach_all(io_world.flip_world);
  }
  if (io_world.has_pyro()) {
    attach_all(io_world.pyro_world);
  }
  if (io_world.has_mpm()) {
    attach_all(io_world.mpm);
  }
  io_world.shared_forces.clear();
}

/**
 * Route an arbitrary input/effector bundle (flat typed sub-bundle, single-domain world,
 * `Join Bundle` container, or `Blender.MultiPhysicsWorld`) into target sub-worlds inside `io_world`.
 *
 * When `broadcast_shared_effectors` is true (used for `Multi-Physics Solver` Effectors),
 * shared effector types like `Blender.Collider.Mesh` and `Blender.Damping` are also routed to
 * Vellum if `io_world.has_vellum()`, and `FlipCollider` is also routed to Pyro if
 * `io_world.has_pyro()`.
 */
inline void route_effector_bundle_by_type(const Bundle &input,
                                          MultiPhysicsWorldData &io_world,
                                          const bool broadcast_shared_effectors = false)
{
  const std::optional<StringRef> root_type = input.type();
  if (root_type.has_value()) {
    const StringRef t = *root_type;
    if (t == state_bundle_type_name) {
      io_world.state = read_state_bundle(input);
      return;
    }
    if (t == force_bundle_type_name) {
      io_world.shared_forces.append(input.copy());
      return;
    }
    if (t == world_bundle_type_name) {
      if (const std::optional<BundlePtr> rbd = input.lookup_path<BundlePtr>(key_rbd);
          rbd && *rbd)
      {
        merge_into_subworld(io_world.rbd_world, **rbd);
      }
      if (const std::optional<BundlePtr> vellum = input.lookup_path<BundlePtr>(key_vellum);
          vellum && *vellum)
      {
        merge_into_subworld(io_world.vellum_world, **vellum);
      }
      if (const std::optional<BundlePtr> xpbd = input.lookup_path<BundlePtr>(key_xpbd);
          xpbd && *xpbd)
      {
        merge_into_subworld(io_world.xpbd_world, **xpbd);
      }
      if (const std::optional<BundlePtr> flip = input.lookup_path<BundlePtr>(key_flip);
          flip && *flip)
      {
        merge_into_subworld(io_world.flip_world, **flip);
      }
      if (const std::optional<BundlePtr> pyro = input.lookup_path<BundlePtr>(key_pyro);
          pyro && *pyro)
      {
        merge_into_subworld(io_world.pyro_world, **pyro);
      }
      if (const std::optional<BundlePtr> mpm_b = input.lookup_path<BundlePtr>(key_mpm);
          mpm_b && *mpm_b)
      {
        merge_into_subworld(io_world.mpm, **mpm_b);
      }
      if (const std::optional<BundlePtr> st = input.lookup_path<BundlePtr>(key_state);
          st && *st)
      {
        io_world.state = read_state_bundle(**st);
      }
      return;
    }

    if (t == "RbdWorld") {
      merge_into_subworld(io_world.rbd_world, input);
      return;
    }
    if (t == "VellumWorld") {
      merge_into_subworld(io_world.vellum_world, input);
      return;
    }
    if (t == "FlipWorld") {
      merge_into_subworld(io_world.flip_world, input);
      return;
    }
    if (t == "PyroWorld") {
      merge_into_subworld(io_world.pyro_world, input);
      return;
    }
    if (t == "MpmWorld" || t == "Blender.MpmWorld") {
      merge_into_subworld(io_world.mpm, input);
      return;
    }
    if (t == "Blender.XPBDSolverWorld" || t == "XPBDSolverWorld") {
      merge_into_subworld(io_world.xpbd_world, input);
      return;
    }

    const uint32_t dom = classify_bundle_type_domain(t);
    if (dom == MULTI_DOMAIN_RBD) {
      add_typed_bundle_to_subworld(io_world.rbd_world, "rbd_item", input.copy());
      return;
    }
    if (dom == MULTI_DOMAIN_VELLUM) {
      add_typed_bundle_to_subworld(io_world.vellum_world, "vellum_item", input.copy());
      return;
    }
    if (dom == MULTI_DOMAIN_FLIP) {
      add_typed_bundle_to_subworld(io_world.flip_world, "flip_item", input.copy());
      if (broadcast_shared_effectors && t == "FlipCollider" && io_world.has_pyro()) {
        add_typed_bundle_to_subworld(io_world.pyro_world, "flip_collider", input.copy());
      }
      return;
    }
    if (dom == MULTI_DOMAIN_PYRO) {
      add_typed_bundle_to_subworld(io_world.pyro_world, "pyro_item", input.copy());
      return;
    }
    if (dom == MULTI_DOMAIN_MPM) {
      add_typed_bundle_to_subworld(io_world.mpm, "mpm_item", input.copy());
      return;
    }
    if (dom == MULTI_DOMAIN_XPBD) {
      add_typed_bundle_to_subworld(io_world.xpbd_world, "xpbd_item", input.copy());
      if (broadcast_shared_effectors && io_world.has_vellum() &&
          (t == "Blender.Collider.Mesh" || t == "Blender.Damping"))
      {
        add_typed_bundle_to_subworld(io_world.vellum_world, "blender_eff", input.copy());
      }
      return;
    }
  }

  /* Untyped container carrying canonical multi-world keys. */
  if (has_canonical_multi_world_keys(input)) {
    if (const std::optional<BundlePtr> rbd = input.lookup_path<BundlePtr>(key_rbd); rbd && *rbd) {
      merge_into_subworld(io_world.rbd_world, **rbd);
    }
    if (const std::optional<BundlePtr> vellum = input.lookup_path<BundlePtr>(key_vellum);
        vellum && *vellum)
    {
      merge_into_subworld(io_world.vellum_world, **vellum);
    }
    if (const std::optional<BundlePtr> xpbd = input.lookup_path<BundlePtr>(key_xpbd);
        xpbd && *xpbd)
    {
      merge_into_subworld(io_world.xpbd_world, **xpbd);
    }
    if (const std::optional<BundlePtr> flip = input.lookup_path<BundlePtr>(key_flip);
        flip && *flip)
    {
      merge_into_subworld(io_world.flip_world, **flip);
    }
    if (const std::optional<BundlePtr> pyro = input.lookup_path<BundlePtr>(key_pyro);
        pyro && *pyro)
    {
      merge_into_subworld(io_world.pyro_world, **pyro);
    }
    if (const std::optional<BundlePtr> mpm_b = input.lookup_path<BundlePtr>(key_mpm);
        mpm_b && *mpm_b)
    {
      merge_into_subworld(io_world.mpm, **mpm_b);
    }
    if (const std::optional<BundlePtr> st = input.lookup_path<BundlePtr>(key_state); st && *st) {
      io_world.state = read_state_bundle(**st);
    }
    return;
  }

  /* Untyped single-domain world bundle (e.g., direct output of RBD/Vellum/FLIP/Pyro/XPBD Solver). */
  const uint32_t detected_mask = detect_untyped_world_domain_mask(input);
  if (detected_mask == MULTI_DOMAIN_RBD) {
    merge_into_subworld(io_world.rbd_world, input);
    return;
  }
  if (detected_mask == MULTI_DOMAIN_VELLUM) {
    merge_into_subworld(io_world.vellum_world, input);
    return;
  }
  if (detected_mask == MULTI_DOMAIN_FLIP) {
    merge_into_subworld(io_world.flip_world, input);
    return;
  }
  if (detected_mask == MULTI_DOMAIN_PYRO) {
    merge_into_subworld(io_world.pyro_world, input);
    return;
  }
  if (detected_mask == MULTI_DOMAIN_MPM) {
    merge_into_subworld(io_world.mpm, input);
    return;
  }
  if (detected_mask == MULTI_DOMAIN_XPBD) {
    merge_into_subworld(io_world.xpbd_world, input);
    return;
  }

  /* Mixed untyped container (e.g., Join Bundle combining sub-bundles from multiple domains):
   * dispatch each item individually while preserving its original key. */
  for (const auto &item : input.items()) {
    const StringRef k = item.key.ustr().ref();
    if (const BundlePtr *child_ptr = item.value.as_pointer<BundlePtr>()) {
      if (!*child_ptr) {
        continue;
      }
      const Bundle &child = **child_ptr;
      if (const std::optional<StringRef> ct = child.type()) {
        const StringRef t = *ct;
        if (t == state_bundle_type_name) {
          io_world.state = read_state_bundle(child);
          continue;
        }
        if (t == force_bundle_type_name) {
          io_world.shared_forces.append(child.copy());
          continue;
        }
        if (t == world_bundle_type_name) {
          route_effector_bundle_by_type(child, io_world, broadcast_shared_effectors);
          continue;
        }
        const uint32_t dom = classify_bundle_type_domain(t);
        if (dom == MULTI_DOMAIN_RBD) {
          add_item_to_subworld(io_world.rbd_world, item.key, item.value);
          continue;
        }
        if (dom == MULTI_DOMAIN_VELLUM) {
          add_item_to_subworld(io_world.vellum_world, item.key, item.value);
          continue;
        }
        if (dom == MULTI_DOMAIN_FLIP) {
          add_item_to_subworld(io_world.flip_world, item.key, item.value);
          if (broadcast_shared_effectors && t == "FlipCollider" && io_world.has_pyro()) {
            add_item_to_subworld(io_world.pyro_world, item.key, item.value);
          }
          continue;
        }
        if (dom == MULTI_DOMAIN_PYRO) {
          add_item_to_subworld(io_world.pyro_world, item.key, item.value);
          continue;
        }
        if (dom == MULTI_DOMAIN_MPM) {
          add_item_to_subworld(io_world.mpm, item.key, item.value);
          continue;
        }
        if (dom == MULTI_DOMAIN_XPBD) {
          add_item_to_subworld(io_world.xpbd_world, item.key, item.value);
          if (broadcast_shared_effectors && io_world.has_vellum() &&
              (t == "Blender.Collider.Mesh" || t == "Blender.Damping"))
          {
            add_item_to_subworld(io_world.vellum_world, item.key, item.value);
          }
          continue;
        }
      }
      route_effector_bundle_by_type(child, io_world, broadcast_shared_effectors);
      continue;
    }

    /* Non-bundle root entries: route known domain state keys or fall back to XPBD geometry. */
    if (k == "bodies" || k == "constraints") {
      add_item_to_subworld(io_world.rbd_world, item.key, item.value);
    }
    else if (k.startswith("vellum_")) {
      add_item_to_subworld(io_world.vellum_world, item.key, item.value);
    }
    else if (k == "fluid") {
      add_item_to_subworld(io_world.flip_world, item.key, item.value);
    }
    else if (k == "Volume") {
      add_item_to_subworld(io_world.pyro_world, item.key, item.value);
    }
    else if (k.startswith("mpm_")) {
      add_item_to_subworld(io_world.mpm, item.key, item.value);
    }
    else {
      add_item_to_subworld(io_world.xpbd_world, item.key, item.value, true);
    }
  }
}

inline MultiPhysicsWorldData extract_multi_physics_world(const Bundle *world)
{
  MultiPhysicsWorldData data;
  if (!world) {
    return data;
  }
  route_effector_bundle_by_type(*world, data, false);
  apply_shared_forces_to_active_subworlds(data);
  return data;
}

inline BundlePtr build_multi_physics_world(const MultiPhysicsWorldData &data)
{
  BundlePtr out_ptr = Bundle::create();
  Bundle &out = out_ptr.ensure_mutable_inplace();
  bundle_set_type(out, world_bundle_type_name);

  auto attach_subworld = [&](const StringRef key, const BundlePtr &src) {
    BundlePtr sub = src->copy();
    Bundle &sb = sub.ensure_mutable_inplace();
    /* Keep Type only on the root MultiWorld so Get Nested Bundle Paths recurses into domains. */
    sb.remove(Bundle::type_item_name());
    sb.ensure_owns_direct_data();
    bundle_set_nested(out, key, std::move(sub));
  };

  if (data.has_rbd()) {
    attach_subworld(key_rbd, data.rbd_world);
  }
  if (data.has_vellum()) {
    attach_subworld(key_vellum, data.vellum_world);
  }
  if (data.has_xpbd()) {
    attach_subworld(key_xpbd, data.xpbd_world);
  }
  if (data.has_flip()) {
    attach_subworld(key_flip, data.flip_world);
  }
  if (data.has_pyro()) {
    attach_subworld(key_pyro, data.pyro_world);
  }
  if (data.has_mpm()) {
    attach_subworld(key_mpm, data.mpm);
  }

  MultiPhysicsStateData state = data.state;
  if (state.active_domains_mask == 0) {
    state.active_domains_mask = int(data.present_domains_mask());
  }
  bundle_set_nested(out, key_state, write_state_bundle(state));

  out.ensure_owns_direct_data();
  return out_ptr;
}

/* -------------------------------------------------------------------- */
/** \name Deferred Solver Detection & Config Serialization
 * \{ */

/**
 * Inspect `node`'s `"World"` output socket (or output 0) downstream links, following
 * `NODE_REROUTE`, muted nodes, switches, `Join Bundle`, `Pack Multi-World`, and
 * `Simulation Input` nodes. Returns `true` if any downstream target is
 * `"GeometryNodeMultiPhysicsSolver"`, signalling the individual solver node to defer
 * execution and forward its world + solver config instead of stepping standalone.
 */
inline bool is_world_output_deferred_to_multi_solver(const bNode &node)
{
  if (!bke::node_tree_runtime::topology_cache_is_available(node)) {
    return false;
  }

  const bNodeSocket *world_sock = node.output_by_identifier("World"_ustr);
  if (world_sock == nullptr && !node.output_sockets().is_empty()) {
    world_sock = &node.output_socket(0);
  }
  if (world_sock == nullptr || !world_sock->is_available()) {
    return false;
  }

  Vector<const bNodeSocket *> stack;
  Set<const bNodeSocket *> visited;
  auto enqueue = [&](const bNodeSocket *out_sock) {
    if (out_sock != nullptr && out_sock->is_available() && visited.add(out_sock)) {
      stack.append(out_sock);
    }
  };
  enqueue(world_sock);

  while (!stack.is_empty()) {
    const bNodeSocket *cur = stack.pop_last();
    for (const bNodeSocket *in_sock : cur->directly_linked_sockets()) {
      if (in_sock == nullptr || !in_sock->is_available()) {
        continue;
      }
      const bNode &dst = in_sock->owner_node();
      if (&dst == &node) {
        continue;
      }
      if (dst.is_type("GeometryNodeMultiPhysicsSolver"_ustr)) {
        return true;
      }
      if (dst.is_muted()) {
        for (const bNodeInternalLink &il : dst.internal_links()) {
          if (il.in == in_sock && il.out != nullptr) {
            enqueue(il.out);
          }
        }
        continue;
      }
      if (dst.is_reroute() || dst.is_type("NodeJoinBundle"_ustr) ||
          dst.is_type("NodeCombineBundle"_ustr))
      {
        if (!dst.output_sockets().is_empty()) {
          enqueue(&dst.output_socket(0));
        }
        continue;
      }
      if (ELEM(dst.type_legacy, GEO_NODE_SWITCH, GEO_NODE_MENU_SWITCH)) {
        if (in_sock->index() >= 1 && !dst.output_sockets().is_empty()) {
          enqueue(&dst.output_socket(0));
        }
        continue;
      }
      if (dst.type_legacy == GEO_NODE_SIMULATION_INPUT) {
        if (const bNodeSocket *matching_out = dst.output_by_identifier(UString(in_sock->identifier)))
        {
          enqueue(matching_out);
        }
        continue;
      }
    }
  }
  return false;
}

inline BundlePtr write_rbd_solver_config_bundle(const rbd_world::RbdDomainStepOptions &opts)
{
  BundlePtr cfg_ptr = Bundle::create();
  Bundle &cfg = cfg_ptr.ensure_mutable_inplace();
  bundle_set_type(cfg, "RbdSolverConfig");
  bundle_set_val<int>(cfg, "engine", SOCK_INT, opts.engine);
  bundle_set_val<float3>(cfg, "gravity", SOCK_VECTOR, opts.gravity);
  bundle_set_variant(cfg, "force", SOCK_VECTOR, bke::SocketValueVariant::from(opts.force_field));
  bundle_set_variant(
      cfg, "torque", SOCK_VECTOR, bke::SocketValueVariant::from(opts.torque_field));
  bundle_set_val<float>(cfg, "delta_time", SOCK_FLOAT, opts.dt);
  bundle_set_val<int>(cfg, "substeps", SOCK_INT, opts.substeps);
  bundle_set_val<int>(cfg, "velocity_steps", SOCK_INT, opts.velocity_steps);
  bundle_set_val<int>(cfg, "position_steps", SOCK_INT, opts.position_steps);
  bundle_set_val<float>(cfg, "contact_hertz", SOCK_FLOAT, opts.contact_hertz);
  bundle_set_val<float>(cfg, "contact_damping", SOCK_FLOAT, opts.contact_damping);
  bundle_set_val<bool>(cfg, "ccd", SOCK_BOOLEAN, opts.ccd);
  bundle_set_val<bool>(cfg, "allow_sleeping", SOCK_BOOLEAN, opts.allow_sleeping);
  bundle_set_val<float>(cfg, "sleep_threshold", SOCK_FLOAT, opts.sleep_threshold);
  bundle_set_val<float>(cfg, "penetration_slop", SOCK_FLOAT, opts.penetration_slop);
  bundle_set_val<bool>(cfg, "reset", SOCK_BOOLEAN, opts.reset);
  cfg.ensure_owns_direct_data();
  return cfg_ptr;
}

inline bool read_rbd_solver_config(const Bundle *rbd_world,
                                   rbd_world::RbdDomainStepOptions &r_opts,
                                   BundlePtr *r_raw_config = nullptr)
{
  if (!rbd_world) {
    return false;
  }
  const std::optional<BundlePtr> cfg_opt = rbd_world->lookup_path<BundlePtr>(
      key_rbd_solver_config);
  if (!cfg_opt || !*cfg_opt) {
    return false;
  }
  const Bundle &cfg = **cfg_opt;
  r_opts.engine = bundle_get_val<int>(cfg, "engine", r_opts.engine);
  r_opts.gravity = bundle_get_val<float3>(cfg, "gravity", r_opts.gravity);
  if (std::optional<bke::SocketValueVariant> fv = bundle_get_variant(cfg, "force")) {
    r_opts.force_field = fv->extract<fn::Field<float3>>();
  }
  if (std::optional<bke::SocketValueVariant> tv = bundle_get_variant(cfg, "torque")) {
    r_opts.torque_field = tv->extract<fn::Field<float3>>();
  }
  r_opts.dt = bundle_get_val<float>(cfg, "delta_time", r_opts.dt);
  r_opts.substeps = bundle_get_val<int>(cfg, "substeps", r_opts.substeps);
  r_opts.velocity_steps = bundle_get_val<int>(cfg, "velocity_steps", r_opts.velocity_steps);
  r_opts.position_steps = bundle_get_val<int>(cfg, "position_steps", r_opts.position_steps);
  r_opts.contact_hertz = bundle_get_val<float>(cfg, "contact_hertz", r_opts.contact_hertz);
  r_opts.contact_damping = bundle_get_val<float>(cfg, "contact_damping", r_opts.contact_damping);
  r_opts.ccd = bundle_get_val<bool>(cfg, "ccd", r_opts.ccd);
  r_opts.allow_sleeping = bundle_get_val<bool>(cfg, "allow_sleeping", r_opts.allow_sleeping);
  r_opts.sleep_threshold = bundle_get_val<float>(cfg, "sleep_threshold", r_opts.sleep_threshold);
  r_opts.penetration_slop = bundle_get_val<float>(cfg, "penetration_slop", r_opts.penetration_slop);
  r_opts.reset = bundle_get_val<bool>(cfg, "reset", r_opts.reset);
  if (r_raw_config) {
    *r_raw_config = *cfg_opt;
  }
  return true;
}

inline BundlePtr make_deferred_rbd_world(BundlePtr world_in,
                                         const rbd_world::RbdDomainStepOptions &opts)
{
  BundlePtr out_ptr = world_in ? world_in->copy() : Bundle::create();
  Bundle &out = out_ptr.ensure_mutable_inplace();
  bundle_set_nested(out, key_rbd_solver_config, write_rbd_solver_config_bundle(opts));
  out.ensure_owns_direct_data();
  return out_ptr;
}

inline BundlePtr write_vellum_solver_config_bundle(const vellum_world::VellumDomainStepOptions &opts)
{
  BundlePtr cfg_ptr = Bundle::create();
  Bundle &cfg = cfg_ptr.ensure_mutable_inplace();
  bundle_set_type(cfg, "VellumSolverConfig");
  const geometry::DeformableSolverSettings &s = opts.settings;
  bundle_set_val<float>(cfg, "delta_time", SOCK_FLOAT, opts.dt);
  bundle_set_val<bool>(cfg, "reset", SOCK_BOOLEAN, opts.reset);
  bundle_set_val<int>(cfg, "engine", SOCK_INT, int(s.engine));
  bundle_set_val<int>(cfg, "device", SOCK_INT, int(s.device));
  bundle_set_val<int>(cfg, "substeps", SOCK_INT, s.substeps);
  bundle_set_val<int>(cfg, "iterations", SOCK_INT, s.iterations);
  bundle_set_val<int>(cfg, "smoothing_iterations", SOCK_INT, s.smoothing_iterations);
  bundle_set_val<int>(cfg, "collision_passes", SOCK_INT, s.collision_passes);
  bundle_set_val<int>(cfg, "post_collision_passes", SOCK_INT, s.post_collision_passes);
  bundle_set_val<bool>(cfg, "second_order", SOCK_BOOLEAN, s.second_order_integration);
  bundle_set_val<float>(cfg, "max_acceleration", SOCK_FLOAT, s.max_acceleration);
  bundle_set_val<float>(cfg, "air_resistance", SOCK_FLOAT, s.air_resistance);
  bundle_set_val<float>(cfg, "warm_start", SOCK_FLOAT, s.warm_start_factor);
  bundle_set_val<float>(cfg, "global_damping", SOCK_FLOAT, s.global_damping);
  bundle_set_val<float>(cfg, "max_velocity", SOCK_FLOAT, s.max_velocity);
  bundle_set_val<bool>(cfg, "self_collision", SOCK_BOOLEAN, s.enable_self_collision);
  bundle_set_val<float>(cfg, "layer_shock", SOCK_FLOAT, s.layer_shock);
  bundle_set_val<float>(cfg, "static_threshold", SOCK_FLOAT, s.static_threshold);
  bundle_set_val<float>(cfg, "dynamic_scale", SOCK_FLOAT, s.dynamic_scale);
  bundle_set_val<float>(cfg, "collision_margin", SOCK_FLOAT, s.collision_margin);
  bundle_set_val<bool>(cfg, "ground_plane", SOCK_BOOLEAN, s.ground_plane);
  bundle_set_val<float>(cfg, "ground_height", SOCK_FLOAT, s.ground_height);
  bundle_set_val<float>(cfg, "ground_friction", SOCK_FLOAT, s.ground_friction);
  bundle_set_val<std::string>(cfg, "nedo_weights_path", SOCK_STRING, s.nedo_weights_path);
  bundle_set_val<int>(cfg, "nedo_iterations", SOCK_INT, s.nedo_iterations);
  bundle_set_val<bool>(cfg, "nedo_dat", SOCK_BOOLEAN, s.nedo_enable_dat);
  bundle_set_val<float>(cfg, "nedo_query_radius", SOCK_FLOAT, s.nedo_query_radius);
  cfg.ensure_owns_direct_data();
  return cfg_ptr;
}

inline bool read_vellum_solver_config(const Bundle *vellum_world,
                                      vellum_world::VellumDomainStepOptions &r_opts,
                                      BundlePtr *r_effectors = nullptr,
                                      BundlePtr *r_raw_config = nullptr)
{
  if (!vellum_world) {
    return false;
  }
  if (r_effectors) {
    if (const std::optional<BundlePtr> eff_opt = vellum_world->lookup_path<BundlePtr>(
            key_vellum_deferred_effectors);
        eff_opt && *eff_opt)
    {
      *r_effectors = *eff_opt;
    }
  }
  std::optional<BundlePtr> cfg_opt = vellum_world->lookup_path<BundlePtr>(
      key_vellum_solver_config);
  if (!cfg_opt || !*cfg_opt) {
    if (const std::optional<BundlePtr> carried = vellum_world->lookup_path<BundlePtr>(
            "vellum_carried_world");
        carried && *carried)
    {
      cfg_opt = (*carried)->lookup_path<BundlePtr>(key_vellum_solver_config);
    }
  }
  if (!cfg_opt || !*cfg_opt) {
    return false;
  }
  const Bundle &cfg = **cfg_opt;
  geometry::DeformableSolverSettings &s = r_opts.settings;
  r_opts.dt = bundle_get_val<float>(cfg, "delta_time", r_opts.dt);
  r_opts.reset = bundle_get_val<bool>(cfg, "reset", r_opts.reset);
  s.engine = geometry::DeformableEngineMode(bundle_get_val<int>(cfg, "engine", int(s.engine)));
  s.device = geometry::DeformableDeviceMode(bundle_get_val<int>(cfg, "device", int(s.device)));
  s.substeps = bundle_get_val<int>(cfg, "substeps", s.substeps);
  s.iterations = bundle_get_val<int>(cfg, "iterations", s.iterations);
  s.smoothing_iterations = bundle_get_val<int>(
      cfg, "smoothing_iterations", s.smoothing_iterations);
  s.collision_passes = bundle_get_val<int>(cfg, "collision_passes", s.collision_passes);
  s.post_collision_passes = bundle_get_val<int>(
      cfg, "post_collision_passes", s.post_collision_passes);
  s.second_order_integration = bundle_get_val<bool>(
      cfg, "second_order", s.second_order_integration);
  s.max_acceleration = bundle_get_val<float>(cfg, "max_acceleration", s.max_acceleration);
  s.air_resistance = bundle_get_val<float>(cfg, "air_resistance", s.air_resistance);
  s.warm_start_factor = bundle_get_val<float>(cfg, "warm_start", s.warm_start_factor);
  s.global_damping = bundle_get_val<float>(cfg, "global_damping", s.global_damping);
  s.max_velocity = bundle_get_val<float>(cfg, "max_velocity", s.max_velocity);
  s.enable_self_collision = bundle_get_val<bool>(cfg, "self_collision", s.enable_self_collision);
  s.layer_shock = bundle_get_val<float>(cfg, "layer_shock", s.layer_shock);
  s.static_threshold = bundle_get_val<float>(cfg, "static_threshold", s.static_threshold);
  s.dynamic_scale = bundle_get_val<float>(cfg, "dynamic_scale", s.dynamic_scale);
  s.collision_margin = bundle_get_val<float>(cfg, "collision_margin", s.collision_margin);
  s.ground_plane = bundle_get_val<bool>(cfg, "ground_plane", s.ground_plane);
  s.ground_height = bundle_get_val<float>(cfg, "ground_height", s.ground_height);
  s.ground_friction = bundle_get_val<float>(cfg, "ground_friction", s.ground_friction);
  s.nedo_weights_path = bundle_get_val<std::string>(
      cfg, "nedo_weights_path", s.nedo_weights_path);
  s.nedo_iterations = bundle_get_val<int>(cfg, "nedo_iterations", s.nedo_iterations);
  s.nedo_enable_dat = bundle_get_val<bool>(cfg, "nedo_dat", s.nedo_enable_dat);
  s.nedo_query_radius = bundle_get_val<float>(cfg, "nedo_query_radius", s.nedo_query_radius);
  if (r_raw_config) {
    *r_raw_config = *cfg_opt;
  }
  return true;
}

inline BundlePtr make_deferred_vellum_world(BundlePtr world_in,
                                            BundlePtr effectors_in,
                                            const vellum_world::VellumDomainStepOptions &opts)
{
  BundlePtr out_ptr = world_in ? world_in->copy() : Bundle::create();
  Bundle &out = out_ptr.ensure_mutable_inplace();
  bundle_set_nested(out, key_vellum_solver_config, write_vellum_solver_config_bundle(opts));
  if (effectors_in && !effectors_in->is_empty()) {
    BundlePtr eff_copy = effectors_in->copy();
    eff_copy.ensure_mutable_inplace().ensure_owns_direct_data();
    bundle_set_nested(out, key_vellum_deferred_effectors, std::move(eff_copy));
  }
  out.ensure_owns_direct_data();
  return out_ptr;
}

inline BundlePtr write_xpbd_solver_config_bundle(const xpbd_world::XpbdDomainStepOptions &opts)
{
  BundlePtr cfg_ptr = Bundle::create();
  Bundle &cfg = cfg_ptr.ensure_mutable_inplace();
  bundle_set_type(cfg, "Blender.XpbdSolverConfig");
  bundle_set_val<float>(cfg, "delta_time", SOCK_FLOAT, opts.dt);
  bundle_set_val<int>(cfg, "substeps", SOCK_INT, opts.substeps);
  bundle_set_val<int>(cfg, "constraint_iterations", SOCK_INT, opts.constraint_iterations);
  bundle_set_val<float>(cfg, "begin", SOCK_FLOAT, opts.interpolation_begin);
  bundle_set_val<float>(cfg, "end", SOCK_FLOAT, opts.interpolation_end);
  bundle_set_val<std::string>(cfg, "filter", SOCK_STRING, opts.geometry_tag_filter);
  bundle_set_val<float4x4>(cfg, "simulation_to_world", SOCK_MATRIX, opts.simulation_to_world);
  bundle_set_val<std::string>(cfg, "solver_path", SOCK_STRING, opts.solver_path);
  cfg.ensure_owns_direct_data();
  return cfg_ptr;
}

inline bool read_xpbd_solver_config(const Bundle *xpbd_world,
                                    xpbd_world::XpbdDomainStepOptions &r_opts,
                                    BundlePtr *r_raw_config = nullptr)
{
  if (!xpbd_world) {
    return false;
  }
  const std::optional<BundlePtr> cfg_opt = xpbd_world->lookup_path<BundlePtr>(
      key_xpbd_solver_config);
  if (!cfg_opt || !*cfg_opt) {
    return false;
  }
  const Bundle &cfg = **cfg_opt;
  r_opts.dt = bundle_get_val<float>(cfg, "delta_time", r_opts.dt);
  r_opts.substeps = bundle_get_val<int>(cfg, "substeps", r_opts.substeps);
  r_opts.constraint_iterations = bundle_get_val<int>(
      cfg, "constraint_iterations", r_opts.constraint_iterations);
  r_opts.interpolation_begin = bundle_get_val<float>(cfg, "begin", r_opts.interpolation_begin);
  r_opts.interpolation_end = bundle_get_val<float>(cfg, "end", r_opts.interpolation_end);
  r_opts.geometry_tag_filter = bundle_get_val<std::string>(
      cfg, "filter", r_opts.geometry_tag_filter);
  r_opts.simulation_to_world = bundle_get_val<float4x4>(
      cfg, "simulation_to_world", r_opts.simulation_to_world);
  r_opts.solver_path = bundle_get_val<std::string>(cfg, "solver_path", r_opts.solver_path);
  if (r_raw_config) {
    *r_raw_config = *cfg_opt;
  }
  return true;
}

inline BundlePtr make_deferred_xpbd_world(BundlePtr world_in,
                                          const xpbd_world::XpbdDomainStepOptions &opts)
{
  BundlePtr out_ptr = world_in ? world_in->copy() : Bundle::create();
  Bundle &out = out_ptr.ensure_mutable_inplace();
  bundle_set_nested(out, key_xpbd_solver_config, write_xpbd_solver_config_bundle(opts));
  out.ensure_owns_direct_data();
  return out_ptr;
}

inline BundlePtr write_flip_solver_config_bundle(const flip_world::FlipDomainStepOptions &opts)
{
  BundlePtr cfg_ptr = Bundle::create();
  Bundle &cfg = cfg_ptr.ensure_mutable_inplace();
  bundle_set_type(cfg, "FlipSolverConfig");
  bundle_set_val<float>(cfg, "delta_time", SOCK_FLOAT, opts.delta_time);
  bundle_set_val<float>(cfg, "time_scale", SOCK_FLOAT, opts.time_scale);
  bundle_set_val<int>(cfg, "velocity_transfer", SOCK_INT, int(opts.velocity_transfer));
  bundle_set_val<float>(cfg, "flip_ratio", SOCK_FLOAT, opts.flip_ratio);
  bundle_set_val<int>(cfg, "min_substeps", SOCK_INT, opts.min_substeps);
  bundle_set_val<int>(cfg, "max_substeps", SOCK_INT, opts.max_substeps);
  bundle_set_val<float>(cfg, "cfl_number", SOCK_FLOAT, opts.cfl_number);
  bundle_set_val<int>(cfg, "pressure_iterations", SOCK_INT, opts.pressure_iterations);
  bundle_set_val<bool>(cfg, "reset", SOCK_BOOLEAN, opts.reset);
  cfg.ensure_owns_direct_data();
  return cfg_ptr;
}

inline bool read_flip_solver_config(const Bundle *flip_world,
                                    flip_world::FlipDomainStepOptions &r_opts,
                                    BundlePtr *r_raw_config = nullptr)
{
  if (!flip_world) {
    return false;
  }
  std::optional<BundlePtr> cfg_opt = flip_world->lookup_path<BundlePtr>(key_flip_solver_config);
  if (!cfg_opt || !*cfg_opt) {
    if (const std::optional<BundlePtr> carried = flip_world->lookup_path<BundlePtr>(
            "flip_carried_world");
        carried && *carried)
    {
      cfg_opt = (*carried)->lookup_path<BundlePtr>(key_flip_solver_config);
    }
  }
  if (!cfg_opt || !*cfg_opt) {
    return false;
  }
  const Bundle &cfg = **cfg_opt;
  r_opts.delta_time = bundle_get_val<float>(cfg, "delta_time", r_opts.delta_time);
  r_opts.time_scale = bundle_get_val<float>(cfg, "time_scale", r_opts.time_scale);
  r_opts.velocity_transfer = geometry::FlipVelocityTransfer(
      bundle_get_val<int>(cfg, "velocity_transfer", int(r_opts.velocity_transfer)));
  r_opts.flip_ratio = bundle_get_val<float>(cfg, "flip_ratio", r_opts.flip_ratio);
  r_opts.min_substeps = bundle_get_val<int>(cfg, "min_substeps", r_opts.min_substeps);
  r_opts.max_substeps = bundle_get_val<int>(cfg, "max_substeps", r_opts.max_substeps);
  r_opts.cfl_number = bundle_get_val<float>(cfg, "cfl_number", r_opts.cfl_number);
  r_opts.pressure_iterations = bundle_get_val<int>(
      cfg, "pressure_iterations", r_opts.pressure_iterations);
  r_opts.reset = bundle_get_val<bool>(cfg, "reset", r_opts.reset);
  if (r_raw_config) {
    *r_raw_config = *cfg_opt;
  }
  return true;
}

inline BundlePtr make_deferred_flip_world(BundlePtr world_in,
                                          const flip_world::FlipDomainStepOptions &opts)
{
  BundlePtr out_ptr = world_in ? world_in->copy() : Bundle::create();
  Bundle &out = out_ptr.ensure_mutable_inplace();
  bundle_set_nested(out, key_flip_solver_config, write_flip_solver_config_bundle(opts));
  out.ensure_owns_direct_data();
  return out_ptr;
}

inline BundlePtr write_pyro_solver_config_bundle(const pyro_world::PyroDomainStepOptions &opts)
{
  BundlePtr cfg_ptr = Bundle::create();
  Bundle &cfg = cfg_ptr.ensure_mutable_inplace();
  bundle_set_type(cfg, "PyroSolverConfig");
  bundle_set_val<float>(cfg, "delta_time", SOCK_FLOAT, opts.delta_time);
  bundle_set_val<float>(cfg, "time_scale", SOCK_FLOAT, opts.time_scale);
  bundle_set_val<int>(cfg, "advection", SOCK_INT, int(opts.advection_method));
  bundle_set_val<bool>(cfg, "advection_reflection", SOCK_BOOLEAN, opts.advect_reflect);
  bundle_set_val<int>(cfg, "min_substeps", SOCK_INT, opts.min_substeps);
  bundle_set_val<int>(cfg, "max_substeps", SOCK_INT, opts.max_substeps);
  bundle_set_val<float>(cfg, "cfl_number", SOCK_FLOAT, opts.cfl_number);
  bundle_set_val<int>(cfg, "pressure_iterations", SOCK_INT, opts.pressure_iterations);
  bundle_set_val<bool>(cfg, "reset", SOCK_BOOLEAN, opts.reset);
  cfg.ensure_owns_direct_data();
  return cfg_ptr;
}

inline bool read_pyro_solver_config(const Bundle *pyro_world,
                                    pyro_world::PyroDomainStepOptions &r_opts,
                                    BundlePtr *r_raw_config = nullptr)
{
  if (!pyro_world) {
    return false;
  }
  std::optional<BundlePtr> cfg_opt = pyro_world->lookup_path<BundlePtr>(key_pyro_solver_config);
  if (!cfg_opt || !*cfg_opt) {
    if (const std::optional<BundlePtr> carried = pyro_world->lookup_path<BundlePtr>(
            "PyroCarriedWorld");
        carried && *carried)
    {
      cfg_opt = (*carried)->lookup_path<BundlePtr>(key_pyro_solver_config);
    }
  }
  if (!cfg_opt || !*cfg_opt) {
    return false;
  }
  const Bundle &cfg = **cfg_opt;
  r_opts.delta_time = bundle_get_val<float>(cfg, "delta_time", r_opts.delta_time);
  r_opts.time_scale = bundle_get_val<float>(cfg, "time_scale", r_opts.time_scale);
  r_opts.advection_method = geometry::PyroAdvectionMethod(
      bundle_get_val<int>(cfg, "advection", int(r_opts.advection_method)));
  r_opts.advect_reflect = bundle_get_val<bool>(cfg, "advection_reflection", r_opts.advect_reflect);
  r_opts.min_substeps = bundle_get_val<int>(cfg, "min_substeps", r_opts.min_substeps);
  r_opts.max_substeps = bundle_get_val<int>(cfg, "max_substeps", r_opts.max_substeps);
  r_opts.cfl_number = bundle_get_val<float>(cfg, "cfl_number", r_opts.cfl_number);
  r_opts.pressure_iterations = bundle_get_val<int>(
      cfg, "pressure_iterations", r_opts.pressure_iterations);
  r_opts.reset = bundle_get_val<bool>(cfg, "reset", r_opts.reset);
  if (r_raw_config) {
    *r_raw_config = *cfg_opt;
  }
  return true;
}

inline BundlePtr make_deferred_pyro_world(BundlePtr world_in,
                                          const pyro_world::PyroDomainStepOptions &opts)
{
  BundlePtr out_ptr = world_in ? world_in->copy() : Bundle::create();
  Bundle &out = out_ptr.ensure_mutable_inplace();
  bundle_set_nested(out, key_pyro_solver_config, write_pyro_solver_config_bundle(opts));
  out.ensure_owns_direct_data();
  return out_ptr;
}

inline BundlePtr write_mpm_solver_config_bundle(const mpm_world::MpmDomainStepOptions &opts)
{
  BundlePtr cfg_ptr = Bundle::create();
  Bundle &cfg = cfg_ptr.ensure_mutable_inplace();
  bundle_set_type(cfg, "MpmSolverConfig");
  bundle_set_val<float>(cfg, "delta_time", SOCK_FLOAT, opts.delta_time);
  bundle_set_val<float>(cfg, "time_scale", SOCK_FLOAT, opts.time_scale);
  bundle_set_val<int>(cfg, "substeps", SOCK_INT, opts.substeps);
  bundle_set_val<bool>(cfg, "reset", SOCK_BOOLEAN, opts.reset);
  bundle_set_val<bool>(cfg, "has_config", SOCK_BOOLEAN, opts.has_config);
  cfg.ensure_owns_direct_data();
  return cfg_ptr;
}

inline bool read_mpm_solver_config(const Bundle *mpm_world,
                                   mpm_world::MpmDomainStepOptions &r_opts,
                                   BundlePtr *r_raw_config = nullptr)
{
  if (!mpm_world) {
    return false;
  }
  std::optional<BundlePtr> cfg_opt = mpm_world->lookup_path<BundlePtr>(key_mpm_solver_config);
  if (!cfg_opt || !*cfg_opt) {
    if (const std::optional<BundlePtr> carried = mpm_world->lookup_path<BundlePtr>(
            "mpm_carried_world");
        carried && *carried)
    {
      cfg_opt = (*carried)->lookup_path<BundlePtr>(key_mpm_solver_config);
    }
  }
  if (!cfg_opt || !*cfg_opt) {
    return false;
  }
  const Bundle &cfg = **cfg_opt;
  r_opts.delta_time = bundle_get_val<float>(cfg, "delta_time", r_opts.delta_time);
  r_opts.time_scale = bundle_get_val<float>(cfg, "time_scale", r_opts.time_scale);
  r_opts.substeps = bundle_get_val<int>(cfg, "substeps", r_opts.substeps);
  r_opts.reset = bundle_get_val<bool>(cfg, "reset", r_opts.reset);
  r_opts.has_config = bundle_get_val<bool>(cfg, "has_config", true);
  if (r_raw_config) {
    *r_raw_config = *cfg_opt;
  }
  return true;
}

inline BundlePtr make_deferred_mpm_world(BundlePtr world_in,
                                         const mpm_world::MpmDomainStepOptions &opts)
{
  BundlePtr out_ptr = world_in ? world_in->copy() : Bundle::create();
  Bundle &out = out_ptr.ensure_mutable_inplace();
  bundle_set_nested(out, key_mpm_solver_config, write_mpm_solver_config_bundle(opts));
  out.ensure_owns_direct_data();
  return out_ptr;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Unified Physics Effectors Protocol (V3.2)
 * \{ */

inline bool matches_domain(const int target_domain, const uint32_t domain_bit)
{
  switch (PhysicsTargetDomain(target_domain)) {
    case PhysicsTargetDomain::All:
      return true;
    case PhysicsTargetDomain::FLIP:
      return (domain_bit & MULTI_DOMAIN_FLIP) != 0;
    case PhysicsTargetDomain::Pyro:
      return (domain_bit & MULTI_DOMAIN_PYRO) != 0;
    case PhysicsTargetDomain::Vellum:
      return (domain_bit & MULTI_DOMAIN_VELLUM) != 0;
    case PhysicsTargetDomain::RBD:
      return (domain_bit & MULTI_DOMAIN_RBD) != 0;
    case PhysicsTargetDomain::MPM:
      return (domain_bit & MULTI_DOMAIN_MPM) != 0;
  }
  return true;
}

struct PhysicsColliderData {
  std::string collider_key;
  bke::GeometrySet geometry;
  bool enable = true;
  int target_domain = 0;
  std::string filter;
  int motion_mode = 0; /* 0 = Auto, 1 = Static, 2 = Animated */
  float friction = 0.35f;
  float bounce = 0.0f;
  float sticky = 0.0f;
  float thickness = 0.0f;
  bool double_sided = true;
  bool kill_particles = false;
  int mpm_collision_type = 0; /* 0 = Separating, 1 = Sticky, 2 = Slip */
};

struct PhysicsForceData {
  bool enable = true;
  int mode = 0; /* 0=Gravity, 1=Wind, 2=Drag, 3=Turbulence, 4=Vortex, 5=Radial, 6=CustomField */
  float strength = 1.0f;
  float3 vector = float3(0.0f, 0.0f, -9.81f);
  float3 position = float3(0.0f);
  float radius = 0.0f;
  float frequency = 1.0f;
  int seed = 0;
  int target_domain = 0;
  std::string filter;
  int apply_mode = 0; /* 0=Accel, 1=Force, 2=VelOverride, 3=VelBlend */
  float blend_factor = 0.25f;
  bke::SocketValueVariant custom_field;
  bke::SocketValueVariant selection_field;
  ClosurePtr official_closure;
};

struct PhysicsPropertyData {
  bool enable = true;
  int target_domain = 0;
  std::string filter;

  bool set_velocity_damping = false;
  float velocity_damping = 0.0f;
  bool set_friction = false;
  float friction = 0.35f;
  bool set_gravity_scale = false;
  float gravity_scale = 1.0f;
  bool set_freeze = false;
  bool freeze = false;

  bool set_body_type = false;
  int body_type = 2; /* 0=Static, 1=Kinematic, 2=Dynamic */
  bool set_linear_impulse = false;
  float3 linear_impulse = float3(0.0f);
  bool set_angular_impulse = false;
  float3 angular_impulse = float3(0.0f);

  bool set_rest_length_scale = false;
  float rest_length_scale = 1.0f;
  bool set_stretch_stiffness = false;
  float stretch_stiffness = 1.0f;
  bool set_bend_stiffness = false;
  float bend_stiffness = 0.1f;
  bool set_overpressure = false;
  float overpressure = 0.0f;
  bool set_vellum_damping = false;
  float vellum_damping = 0.01f;
  bool set_tear_threshold = false;
  float tear_threshold = 0.0f;

  bool set_viscosity = false;
  float viscosity = 0.0f;
  bool set_surface_tension = false;
  float surface_tension = 0.0f;
  bool set_density = false;
  float density = 1000.0f;

  bool set_buoyancy = false;
  float buoyancy = 1.0f;
  bool set_turbulence = false;
  float turbulence = 0.0f;
  bool set_vorticity = false;
  float vorticity = 0.0f;
  bool set_dissipation = false;
  float dissipation = 0.01f;
  bool set_burn_rate = false;
  float burn_rate = 1.0f;

  bool set_youngs_modulus = false;
  float youngs_modulus = 1.0e5f;
  bool set_cohesion = false;
  float cohesion = 0.0f;
  bool set_friction_angle = false;
  float friction_angle = 30.0f;
  bool set_yield_stress = false;
  float yield_stress = 1.0e4f;
};

struct PhysicsCustomEffectorData {
  bool enable = true;
  int type = 0;  /* 0=Geometry, 1=World */
  int stage = 0; /* 0=PreSolve, 1=PostSolve */
  int target_domain = 0;
  std::string filter;
  ClosurePtr closure;
};

struct UnifiedEffectors {
  Vector<PhysicsColliderData> colliders;
  Vector<PhysicsForceData> forces;
  Vector<PhysicsPropertyData> properties;
  Vector<PhysicsCustomEffectorData> custom_effectors;
  Vector<BundlePtr> domain_passthrough_bundles;
};

inline PhysicsColliderData parse_physics_collider_bundle(const Bundle &b, const bool official)
{
  PhysicsColliderData c;
  if (official) {
    c.collider_key = "blender_collider";
    c.geometry = bundle_get_val<bke::GeometrySet>(b, "geometry", bke::GeometrySet());
    c.enable = true;
    c.target_domain = int(PhysicsTargetDomain::All);
    c.filter = bundle_get_val<std::string>(b, "filter", std::string());
    c.motion_mode = 0;
    c.friction = bundle_get_val<float>(b, "friction", 0.35f);
    c.bounce = bundle_get_val<float>(b, "bounciness", 0.0f);
    c.thickness = bundle_get_val<float>(b, "margin", 0.0f);
    c.double_sided = true;
    return c;
  }
  c.collider_key = bundle_get_val<std::string>(b, "collider_key", std::string());
  c.geometry = bundle_get_val<bke::GeometrySet>(b, "geometry", bke::GeometrySet());
  c.enable = bundle_get_val<bool>(b, "enable", true);
  c.target_domain = bundle_get_val<int>(b, "target_domain", 0);
  c.filter = bundle_get_val<std::string>(b, "filter", std::string());
  c.motion_mode = bundle_get_val<int>(b, "motion_mode", 0);
  c.friction = bundle_get_val<float>(b, "friction", 0.35f);
  c.bounce = bundle_get_val<float>(b, "bounce", 0.0f);
  c.sticky = bundle_get_val<float>(b, "sticky", 0.0f);
  c.thickness = bundle_get_val<float>(b, "thickness", 0.0f);
  c.double_sided = bundle_get_val<bool>(b, "double_sided", true);
  c.kill_particles = bundle_get_val<bool>(b, "kill_particles", false);
  c.mpm_collision_type = bundle_get_val<int>(b, "mpm_collision_type", 0);
  return c;
}

inline PhysicsForceData parse_physics_force_bundle(const Bundle &b, const bool official)
{
  PhysicsForceData f;
  if (official) {
    f.enable = true;
    f.mode = 6; /* CustomField / official closure */
    f.filter = bundle_get_val<std::string>(b, "filter", std::string());
    if (std::optional<bke::SocketValueVariant> cv = bundle_get_variant(b, "closure")) {
      f.official_closure = cv->extract<ClosurePtr>();
    }
    return f;
  }
  f.enable = bundle_get_val<bool>(b, "enable", true);
  f.mode = bundle_get_val<int>(b, "mode", 0);
  f.strength = bundle_get_val<float>(b, "strength", 1.0f);
  f.vector = bundle_get_val<float3>(b, "vector", float3(0.0f, 0.0f, -9.81f));
  f.position = bundle_get_val<float3>(b, "position", float3(0.0f));
  f.radius = bundle_get_val<float>(b, "radius", 0.0f);
  f.frequency = bundle_get_val<float>(b, "frequency", 1.0f);
  f.seed = bundle_get_val<int>(b, "seed", 0);
  f.target_domain = bundle_get_val<int>(b, "target_domain", 0);
  f.filter = bundle_get_val<std::string>(b, "filter", std::string());
  f.apply_mode = bundle_get_val<int>(b, "apply_mode", 0);
  f.blend_factor = bundle_get_val<float>(b, "blend_factor", 0.25f);
  if (const std::optional<bke::SocketValueVariant> cf = bundle_get_variant(b, "custom_field")) {
    f.custom_field = *cf;
  }
  if (const std::optional<bke::SocketValueVariant> sf = bundle_get_variant(b, "selection_field")) {
    f.selection_field = *sf;
  }
  return f;
}

inline PhysicsPropertyData parse_physics_property_bundle(const Bundle &b)
{
  PhysicsPropertyData p;
  p.enable = bundle_get_val<bool>(b, "enable", true);
  p.target_domain = bundle_get_val<int>(b, "target_domain", 0);
  p.filter = bundle_get_val<std::string>(b, "filter", std::string());

  p.set_velocity_damping = bundle_get_val<bool>(b, "set_velocity_damping", false);
  p.velocity_damping = bundle_get_val<float>(b, "velocity_damping", 0.0f);
  p.set_friction = bundle_get_val<bool>(b, "set_friction", false);
  p.friction = bundle_get_val<float>(b, "friction", 0.35f);
  p.set_gravity_scale = bundle_get_val<bool>(b, "set_gravity_scale", false);
  p.gravity_scale = bundle_get_val<float>(b, "gravity_scale", 1.0f);
  p.set_freeze = bundle_get_val<bool>(b, "set_freeze", false);
  p.freeze = bundle_get_val<bool>(b, "freeze", false);

  p.set_body_type = bundle_get_val<bool>(b, "set_body_type", false);
  p.body_type = bundle_get_val<int>(b, "body_type", 2);
  p.set_linear_impulse = bundle_get_val<bool>(b, "set_linear_impulse", false);
  p.linear_impulse = bundle_get_val<float3>(b, "linear_impulse", float3(0.0f));
  p.set_angular_impulse = bundle_get_val<bool>(b, "set_angular_impulse", false);
  p.angular_impulse = bundle_get_val<float3>(b, "angular_impulse", float3(0.0f));

  p.set_rest_length_scale = bundle_get_val<bool>(b, "set_rest_length_scale", false);
  p.rest_length_scale = bundle_get_val<float>(b, "rest_length_scale", 1.0f);
  p.set_stretch_stiffness = bundle_get_val<bool>(b, "set_stretch_stiffness", false);
  p.stretch_stiffness = bundle_get_val<float>(b, "stretch_stiffness", 1.0f);
  p.set_bend_stiffness = bundle_get_val<bool>(b, "set_bend_stiffness", false);
  p.bend_stiffness = bundle_get_val<float>(b, "bend_stiffness", 0.1f);
  p.set_overpressure = bundle_get_val<bool>(b, "set_overpressure", false);
  p.overpressure = bundle_get_val<float>(b, "overpressure", 0.0f);
  p.set_vellum_damping = bundle_get_val<bool>(b, "set_vellum_damping", false);
  p.vellum_damping = bundle_get_val<float>(b, "vellum_damping", 0.01f);
  p.set_tear_threshold = bundle_get_val<bool>(b, "set_tear_threshold", false);
  p.tear_threshold = bundle_get_val<float>(b, "tear_threshold", 0.0f);

  p.set_viscosity = bundle_get_val<bool>(b, "set_viscosity", false);
  p.viscosity = bundle_get_val<float>(b, "viscosity", 0.0f);
  p.set_surface_tension = bundle_get_val<bool>(b, "set_surface_tension", false);
  p.surface_tension = bundle_get_val<float>(b, "surface_tension", 0.0f);
  p.set_density = bundle_get_val<bool>(b, "set_density", false);
  p.density = bundle_get_val<float>(b, "density", 1000.0f);

  p.set_buoyancy = bundle_get_val<bool>(b, "set_buoyancy", false);
  p.buoyancy = bundle_get_val<float>(b, "buoyancy", 1.0f);
  p.set_turbulence = bundle_get_val<bool>(b, "set_turbulence", false);
  p.turbulence = bundle_get_val<float>(b, "turbulence", 0.0f);
  p.set_vorticity = bundle_get_val<bool>(b, "set_vorticity", false);
  p.vorticity = bundle_get_val<float>(b, "vorticity", 0.0f);
  p.set_dissipation = bundle_get_val<bool>(b, "set_dissipation", false);
  p.dissipation = bundle_get_val<float>(b, "dissipation", 0.01f);
  p.set_burn_rate = bundle_get_val<bool>(b, "set_burn_rate", false);
  p.burn_rate = bundle_get_val<float>(b, "burn_rate", 1.0f);

  p.set_youngs_modulus = bundle_get_val<bool>(b, "set_youngs_modulus", false);
  p.youngs_modulus = bundle_get_val<float>(b, "youngs_modulus", 1.0e5f);
  p.set_cohesion = bundle_get_val<bool>(b, "set_cohesion", false);
  p.cohesion = bundle_get_val<float>(b, "cohesion", 0.0f);
  p.set_friction_angle = bundle_get_val<bool>(b, "set_friction_angle", false);
  p.friction_angle = bundle_get_val<float>(b, "friction_angle", 30.0f);
  p.set_yield_stress = bundle_get_val<bool>(b, "set_yield_stress", false);
  p.yield_stress = bundle_get_val<float>(b, "yield_stress", 1.0e4f);
  return p;
}

inline PhysicsCustomEffectorData parse_physics_custom_effector_bundle(const Bundle &b,
                                                                      const int official_mode)
{
  PhysicsCustomEffectorData e;
  if (official_mode >= 0) {
    e.enable = true;
    e.type = official_mode;
    const std::string st = bundle_get_val<std::string>(b, "stage", std::string("PreSolve"));
    e.stage = (st == "PostSolve" || st == "Post-Solve") ? 1 : 0;
    e.target_domain = int(PhysicsTargetDomain::All);
    e.filter = bundle_get_val<std::string>(b, "filter", std::string());
    if (std::optional<bke::SocketValueVariant> cv = bundle_get_variant(b, "closure")) {
      e.closure = cv->extract<ClosurePtr>();
    }
    return e;
  }
  e.enable = bundle_get_val<bool>(b, "enable", true);
  e.type = bundle_get_val<int>(b, "type", 0);
  e.stage = bundle_get_val<int>(b, "stage", 0);
  e.target_domain = bundle_get_val<int>(b, "target_domain", 0);
  e.filter = bundle_get_val<std::string>(b, "filter", std::string());
  if (std::optional<bke::SocketValueVariant> cv = bundle_get_variant(b, "closure")) {
    e.closure = cv->extract<ClosurePtr>();
  }
  return e;
}

inline void collect_unified_effectors_recursive(const BundlePtr &bundle_ptr,
                                                const uint32_t domain_mask,
                                                UnifiedEffectors &r_out,
                                                Set<const Bundle *> &visited)
{
  if (!bundle_ptr || bundle_ptr->is_empty() || !visited.add(bundle_ptr.get())) {
    return;
  }
  const Bundle &b = *bundle_ptr;
  if (const std::optional<StringRef> btype = b.type()) {
    const StringRef t = *btype;
    if (t == collider_bundle_type_name || t == "Blender.Collider.Mesh") {
      PhysicsColliderData c = parse_physics_collider_bundle(b, t == "Blender.Collider.Mesh");
      if (c.enable && matches_domain(c.target_domain, domain_mask)) {
        r_out.colliders.append(std::move(c));
      }
      return;
    }
    if (t == force_bundle_type_name || t == "Blender.Force") {
      PhysicsForceData f = parse_physics_force_bundle(b, t == "Blender.Force");
      if (f.enable && matches_domain(f.target_domain, domain_mask)) {
        r_out.forces.append(std::move(f));
      }
      return;
    }
    if (t == property_bundle_type_name) {
      PhysicsPropertyData p = parse_physics_property_bundle(b);
      if (p.enable && matches_domain(p.target_domain, domain_mask)) {
        r_out.properties.append(std::move(p));
      }
      return;
    }
    if (t == custom_effector_bundle_type_name) {
      PhysicsCustomEffectorData e = parse_physics_custom_effector_bundle(b, -1);
      if (e.enable && e.closure && matches_domain(e.target_domain, domain_mask)) {
        r_out.custom_effectors.append(std::move(e));
      }
      return;
    }
    if (t == "Blender.CustomEffector.Geometry") {
      PhysicsCustomEffectorData e = parse_physics_custom_effector_bundle(b, 0);
      if (e.enable && e.closure) {
        r_out.custom_effectors.append(std::move(e));
      }
      return;
    }
    if (t == "Blender.CustomEffector.World") {
      PhysicsCustomEffectorData e = parse_physics_custom_effector_bundle(b, 1);
      if (e.enable && e.closure) {
        r_out.custom_effectors.append(std::move(e));
      }
      return;
    }
    const uint32_t dom = classify_bundle_type_domain(t);
    if ((dom & domain_mask) != 0) {
      r_out.domain_passthrough_bundles.append(bundle_ptr);
      return;
    }
    if (t == world_bundle_type_name) {
      for (const auto &item : b.items()) {
        if (const BundlePtr *child = item.value.as_pointer<BundlePtr>()) {
          collect_unified_effectors_recursive(*child, domain_mask, r_out, visited);
        }
      }
      return;
    }
    return;
  }

  /* Untyped container (Join Bundle, Combine Bundle, etc.). */
  for (const auto &item : b.items()) {
    if (const BundlePtr *child = item.value.as_pointer<BundlePtr>()) {
      collect_unified_effectors_recursive(*child, domain_mask, r_out, visited);
    }
  }
}

inline void collect_unified_effectors(const Span<BundlePtr> effector_bundles,
                                      const uint32_t domain_mask,
                                      UnifiedEffectors &r_out)
{
  Set<const Bundle *> visited;
  for (const BundlePtr &b : effector_bundles) {
    collect_unified_effectors_recursive(b, domain_mask, r_out, visited);
  }
}

inline void evaluate_physics_custom_effectors(GeoNodeExecParams &params,
                                              const Span<PhysicsCustomEffectorData> effectors,
                                              const int stage,
                                              bke::GeometrySet &io_geo,
                                              bke::GeometrySet *io_constraints,
                                              const float sim_time,
                                              const float dt)
{
  const bke::bNodeSocketType *geo_type = bke::node_socket_type_find_static(SOCK_GEOMETRY);
  const bke::bNodeSocketType *float_type = bke::node_socket_type_find_static(SOCK_FLOAT);
  if (!geo_type || !float_type || !params.user_data()) {
    return;
  }
  const GeoNodesUserData &parent_user_data = *params.user_data();

  for (const PhysicsCustomEffectorData &eff : effectors) {
    if (!eff.enable || eff.type != 0 || eff.stage != stage || !eff.closure) {
      continue;
    }
    const ClosureSignature &sig = eff.closure->signature();

    ClosureEagerEvalParams eval_params;
    auto add_in_if_present = [&](const StringRef key,
                                 const bke::bNodeSocketType *stype,
                                 bke::SocketValueVariant val) {
      if (sig.find_input_index(key).has_value()) {
        eval_params.inputs.append({std::string(key), stype, std::move(val)});
      }
    };
    add_in_if_present("Geometry", geo_type, bke::SocketValueVariant::from(io_geo));
    if (io_constraints != nullptr) {
      add_in_if_present(
          "Constraints", geo_type, bke::SocketValueVariant::from(*io_constraints));
    }
    add_in_if_present("Time", float_type, bke::SocketValueVariant::from(sim_time));
    add_in_if_present("Delta Time", float_type, bke::SocketValueVariant::from(dt));

    const bool has_out_geo = sig.find_output_index("Geometry").has_value();
    const bool has_out_cons = (io_constraints != nullptr) &&
                              sig.find_output_index("Constraints").has_value();
    if (!has_out_geo && !has_out_cons) {
      continue;
    }

    bke::SocketValueVariant out_geo_val;
    bke::SocketValueVariant out_cons_val;
    if (has_out_geo) {
      eval_params.outputs.append({"Geometry", geo_type, &out_geo_val});
    }
    if (has_out_cons) {
      eval_params.outputs.append({"Constraints", geo_type, &out_cons_val});
    }

    GeoNodesUserData user_data = parent_user_data;
    eval_params.user_data = &user_data;
    eval_params.caller_node = &params.node();

    evaluate_closure_eagerly(*eff.closure, eval_params);

    if (has_out_geo && out_geo_val.get().is_type<bke::GeometrySet>()) {
      io_geo = out_geo_val.extract<bke::GeometrySet>();
    }
    if (has_out_cons && out_cons_val.get().is_type<bke::GeometrySet>()) {
      *io_constraints = out_cons_val.extract<bke::GeometrySet>();
    }
  }
}

inline void evaluate_physics_world_custom_effectors(GeoNodeExecParams &params,
                                                    const Span<PhysicsCustomEffectorData> effectors,
                                                    const int stage,
                                                    BundlePtr &io_world,
                                                    const float sim_time,
                                                    const float dt)
{
  const bke::bNodeSocketType *bundle_type = bke::node_socket_type_find_static(SOCK_BUNDLE);
  const bke::bNodeSocketType *float_type = bke::node_socket_type_find_static(SOCK_FLOAT);
  if (!bundle_type || !float_type || !params.user_data()) {
    return;
  }
  const GeoNodesUserData &parent_user_data = *params.user_data();

  for (const PhysicsCustomEffectorData &eff : effectors) {
    if (!eff.enable || eff.type != 1 || eff.stage != stage || !eff.closure) {
      continue;
    }
    const ClosureSignature &sig = eff.closure->signature();
    if (!sig.find_output_index("World").has_value()) {
      continue;
    }
    ClosureEagerEvalParams eval_params;
    if (sig.find_input_index("World").has_value()) {
      eval_params.inputs.append(
          {"World", bundle_type, bke::SocketValueVariant::from(io_world ? io_world : Bundle::create())});
    }
    if (sig.find_input_index("Time").has_value()) {
      eval_params.inputs.append({"Time", float_type, bke::SocketValueVariant::from(sim_time)});
    }
    if (sig.find_input_index("Delta Time").has_value()) {
      eval_params.inputs.append({"Delta Time", float_type, bke::SocketValueVariant::from(dt)});
    }
    bke::SocketValueVariant out_world_val;
    eval_params.outputs.append({"World", bundle_type, &out_world_val});

    GeoNodesUserData user_data = parent_user_data;
    eval_params.user_data = &user_data;
    eval_params.caller_node = &params.node();

    evaluate_closure_eagerly(*eff.closure, eval_params);

    if (out_world_val.get().is_type<BundlePtr>()) {
      if (BundlePtr next_w = out_world_val.extract<BundlePtr>()) {
        io_world = std::move(next_w);
      }
    }
  }
}

/** \} */

}  // namespace blender::nodes::multi_physics_world
