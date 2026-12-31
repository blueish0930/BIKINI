/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fmt/format.h>
#include <limits>
#include <string>

#include "BKE_attribute.hh"
#include "BKE_bake_geometry_nodes_modifier.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_global.hh"
#include "BKE_lib_id.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_pointcloud.hh"

#include "BLI_listbase.hh"
#include "BLI_math_vector.hh"
#include "BLI_set.hh"
#include "BLI_task.hh"

#include "DEG_depsgraph_query.hh"

#include "DNA_modifier_types.h"
#include "DNA_object_types.h"
#include "DNA_pointcloud_types.h"

#include "FN_field_evaluation.hh"

#include "MOD_nodes.hh"
#include "RNA_enum_types.hh"

#include "node_geo_mpm_world.hh"
#include "node_geo_multi_physics_world.hh"
#include "node_geo_solver_stepping.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_mpm_solver_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Bundle>("World"_ustr)
      .bundle_type(mpm_bundles::mpm_world_bundle_type())
      .description(
          "MPM World bundle carrying MPM Container, Sources, Colliders, Forces, Materials, and "
          "persistent simulation state");
  b.add_output<decl::Bundle>("World"_ustr)
      .bundle_type(mpm_bundles::mpm_world_bundle_type())
      .pass_through_input_index(0)
      .align_with_previous()
      .description("Updated MPM World bundle containing advanced sparse MLS-MPM simulation state");

  b.add_input<decl::Bundle>("Effectors"_ustr)
      .multi_input()
      .description(
          "Per-frame effectors, forces, colliders, properties, custom effectors, or continuous "
          "emitters (joined or multi-linked directly)");
  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .subtype(PROP_TIME_ABSOLUTE)
      .description("Simulation time step in seconds, usually connected from Simulation Input");
  b.add_input<decl::Float>("Time Scale"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .description("Simulation speed multiplier (< 1 for slow motion, > 1 for fast motion)");

  {
    auto &solver = b.add_panel("Solver"_ustr)
                       .default_closed(true)
                       .description("Time speed, damping, and substep stability");
    solver.add_input<decl::Float>("APIC Damping"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description(
            "Internal strain damping (0 = lively bounce & spin; 0.05-0.20 = calmer, chunkier snow "
            "and sand with less stray scatter)");
    solver.add_input<decl::Float>("Velocity Damping"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("Global air drag slowing all particles down each frame (0 = no air drag)");
    solver.add_input<decl::Int>("Fixed Substeps"_ustr)
        .default_value(24)
        .min(1)
        .max(256)
        .usage_by_bool("Adaptive Substeps"_ustr, false)
        .description("Fixed substeps per frame when Adaptive Substeps is turned off");

    {
      auto &adaptive = solver.add_panel("Adaptive Substeps"_ustr)
                           .default_closed(true)
                           .description("Automatic substepping to keep fast or stiff materials stable");
      adaptive.add_input<decl::Bool>("Adaptive Substeps"_ustr)
          .default_value(true)
          .panel_toggle()
          .description("Automatically choose substep count from particle speed and stiffness");
      adaptive.add_input<decl::Float>("CFL Number"_ustr)
          .default_value(0.4f)
          .min(0.05f)
          .max(1.0f)
          .usage_by_panel_toggle()
          .description("Stability factor (default 0.4; lower is more stable but slower)");
      adaptive.add_input<decl::Int>("Max Substeps"_ustr)
          .default_value(256)
          .min(1)
          .max(2048)
          .usage_by_panel_toggle()
          .description("Safety cap on substeps per frame for very stiff or high-speed scenes");
    }
  }
}

struct MpmDownstreamNeeds {
  bool need_cpu_pointcloud = false;
  bool need_active_bricks = false;
};

static bool has_active_modifier_bake(const GeoNodeExecParams &params)
{
  const Object *self_obj = params.self_object();
  if (self_obj == nullptr) {
    return false;
  }
  for (const ModifierData &md : self_obj->modifiers) {
    if (md.type != eModifierType_Nodes) {
      continue;
    }
    const auto *nmd = reinterpret_cast<const NodesModifierData *>(&md);
    if (nmd->runtime != nullptr && nmd->runtime->cache != nullptr) {
      std::lock_guard lock{nmd->runtime->cache->mutex};
      if (!nmd->runtime->cache->requested_bakes.is_empty()) {
        return true;
      }
    }
  }
  return false;
}

static std::optional<bool> resolve_static_switch_cond(const bNode &sw_node,
                                                      const Depsgraph *depsgraph)
{
  if (sw_node.type_legacy != GEO_NODE_SWITCH || sw_node.input_sockets().is_empty()) {
    return std::nullopt;
  }
  const bNodeSocket *cur = &sw_node.input_socket(0);
  for (int depth = 0; depth < 16 && cur != nullptr; ++depth) {
    if (!cur->is_directly_linked()) {
      if (cur->type == SOCK_BOOLEAN && cur->default_value != nullptr) {
        return cur->default_value_typed<bNodeSocketValueBoolean>()->value != 0;
      }
      return std::nullopt;
    }
    const Span<const bNodeSocket *> links = cur->directly_linked_sockets();
    if (links.size() != 1 || links[0] == nullptr) {
      return std::nullopt;
    }
    const bNode &src = links[0]->owner_node();
    if (src.is_reroute() && !src.input_sockets().is_empty()) {
      cur = &src.input_socket(0);
      continue;
    }
    if (src.type_legacy == GEO_NODE_IS_VIEWPORT && depsgraph != nullptr) {
      return DEG_get_mode(depsgraph) == DAG_EVAL_VIEWPORT;
    }
    return std::nullopt;
  }
  return std::nullopt;
}

static MpmDownstreamNeeds analyze_downstream_requirements(
    const GeoNodeExecParams &params, const geometry::MpmSolverSettings &settings)
{
  MpmDownstreamNeeds res;
  if (settings.device == geometry::MpmDeviceMode::CPU || has_active_modifier_bake(params) ||
      (G.background && std::getenv("BLENDER_ALLOW_BG_GPU_PROXY") == nullptr) ||
      std::getenv("BLENDER_MPM_FORCE_CPU_OUTPUT") != nullptr)
  {
    res.need_cpu_pointcloud = true;
  }

  const bNode &solver_node = params.node();
  const bNodeTree &ntree = solver_node.owner_tree();
  if (!bke::node_tree_runtime::topology_cache_is_available(ntree)) {
    res.need_cpu_pointcloud = true;
    return res;
  }

  const Depsgraph *depsgraph = params.depsgraph();
  if (depsgraph != nullptr && DEG_get_mode(depsgraph) != DAG_EVAL_VIEWPORT) {
    res.need_cpu_pointcloud = true;
  }
  const Span<const bNode *> sim_inputs = ntree.nodes_by_type("GeometryNodeSimulationInput"_ustr);
  const Span<const bNode *> sim_outputs = ntree.nodes_by_type("GeometryNodeSimulationOutput"_ustr);

  /* Pass 1: Backward reachability from Group Output / active Viewer nodes, pruning inactive
   * branches of static or IsViewport-driven Switch nodes so inactive F12 render branches
   * (e.g. Points to Volume / Export Plastic Strain) do not force CPU readback in 3D Viewport. */
  Set<const bNode *> live_nodes;
  Vector<const bNode *> back_queue;
  auto mark_live = [&](const bNode *node) {
    if (node != nullptr && live_nodes.add(node)) {
      back_queue.append(node);
    }
  };
  for (const bNode *node : ntree.all_nodes()) {
    if (node == nullptr) {
      continue;
    }
    if (node->is_group_output() ||
        (node->is_type("GeometryNodeViewer"_ustr) && (node->flag & NODE_DO_OUTPUT) != 0))
    {
      mark_live(node);
    }
  }
  const bool use_live_filter = !back_queue.is_empty();
  while (!back_queue.is_empty()) {
    const bNode *cur_node = back_queue.pop_last();
    if (!cur_node->is_muted() && cur_node->type_legacy == GEO_NODE_SWITCH) {
      const std::optional<bool> active_cond = resolve_static_switch_cond(*cur_node, depsgraph);
      if (active_cond.has_value()) {
        const int active_idx = *active_cond ? 2 : 1;
        for (const int idx : {0, active_idx}) {
          if (idx < cur_node->input_sockets().size()) {
            for (const bNodeSocket *src_s :
                 cur_node->input_socket(idx).directly_linked_sockets())
            {
              if (src_s != nullptr) {
                mark_live(&src_s->owner_node());
              }
            }
          }
        }
        continue;
      }
    }
    if (cur_node->type_legacy == GEO_NODE_SIMULATION_INPUT && cur_node->storage != nullptr) {
      const int out_id =
          static_cast<const NodeGeometrySimulationInput *>(cur_node->storage)->output_node_id;
      for (const bNode *sim_out : sim_outputs) {
        if (sim_out != nullptr && sim_out->identifier == out_id) {
          mark_live(sim_out);
        }
      }
    }
    for (const bNodeSocket *in_s : cur_node->input_sockets()) {
      if (in_s == nullptr || !in_s->is_available()) {
        continue;
      }
      for (const bNodeSocket *src_s : in_s->directly_linked_sockets()) {
        if (src_s != nullptr) {
          mark_live(&src_s->owner_node());
        }
      }
    }
  }

  struct WalkItem {
    const bNodeSocket *sock;
    bool is_world;
  };
  Vector<WalkItem> queue;
  Set<std::pair<const bNodeSocket *, bool>> visited;

  auto enqueue = [&](const bNodeSocket *out_sock, const bool is_world) {
    if (out_sock == nullptr) {
      return;
    }
    if (visited.add({out_sock, is_world})) {
      queue.append({out_sock, is_world});
    }
  };

  if (params.output_is_required("World"_ustr)) {
    enqueue(solver_node.output_by_identifier("World"_ustr), true);
  }

  while (!queue.is_empty()) {
    const WalkItem cur = queue.pop_last();
    for (const bNodeSocket *in_sock : cur.sock->directly_linked_sockets()) {
      if (in_sock == nullptr || !in_sock->is_available()) {
        continue;
      }
      const bNode &dst = in_sock->owner_node();
      if (&dst == &solver_node) {
        continue;
      }
      if (use_live_filter && !live_nodes.contains(&dst)) {
        continue;
      }
      if (dst.is_muted()) {
        bool forwarded = false;
        for (const bNodeInternalLink &il : dst.internal_links()) {
          if (il.in == in_sock && il.out != nullptr) {
            enqueue(il.out, cur.is_world);
            forwarded = true;
          }
        }
        if (!forwarded) {
          res.need_cpu_pointcloud = true;
        }
        continue;
      }
      if (dst.is_reroute()) {
        if (!dst.output_sockets().is_empty()) {
          enqueue(&dst.output_socket(0), cur.is_world);
        }
        continue;
      }
      if (dst.type_legacy == GEO_NODE_SWITCH) {
        const std::optional<bool> active_cond = resolve_static_switch_cond(dst, depsgraph);
        if (active_cond.has_value() && in_sock->index() != (*active_cond ? 2 : 1)) {
          continue;
        }
        if (in_sock->index() >= 1 && !dst.output_sockets().is_empty()) {
          enqueue(&dst.output_socket(0), cur.is_world);
        }
        continue;
      }
      if (dst.type_legacy == GEO_NODE_MENU_SWITCH) {
        if (in_sock->index() >= 1 && !dst.output_sockets().is_empty()) {
          enqueue(&dst.output_socket(0), cur.is_world);
        }
        continue;
      }
      if (dst.type_legacy == GEO_NODE_SIMULATION_OUTPUT) {
        const int idx = in_sock->index();
        if (idx >= 1) {
          const int out_idx = idx - 1;
          if (out_idx >= 0 && out_idx < dst.output_sockets().size()) {
            enqueue(&dst.output_socket(out_idx), cur.is_world);
          }
          for (const bNode *sim_in : sim_inputs) {
            if (sim_in != nullptr && sim_in->storage != nullptr &&
                static_cast<const NodeGeometrySimulationInput *>(sim_in->storage)->output_node_id ==
                    dst.identifier &&
                idx < sim_in->output_sockets().size())
            {
              enqueue(&sim_in->output_socket(idx), cur.is_world);
            }
          }
        }
        continue;
      }
      if (cur.is_world && dst.is_type("NodeJoinBundle"_ustr)) {
        if (!dst.output_sockets().is_empty()) {
          enqueue(&dst.output_socket(0), true);
        }
        continue;
      }
      if (dst.is_type("GeometryNodeMpmExtract"_ustr)) {
        if (cur.is_world && in_sock->index() == 0) {
          const bNodeSocket *p_out = dst.output_by_identifier("Particles"_ustr);
          if (p_out != nullptr && p_out->is_logically_linked()) {
            enqueue(p_out, false);
          }
        }
        continue;
      }
      if (dst.is_type("GeometryNodeMultiPhysicsExtract"_ustr)) {
        if (cur.is_world && in_sock->index() == 0) {
          const bNodeSocket *g_out = dst.output_by_identifier("Geometry"_ustr);
          if (g_out != nullptr && g_out->is_logically_linked()) {
            enqueue(g_out, false);
          }
        }
        continue;
      }
      if (!cur.is_world && dst.type_legacy == GEO_NODE_SET_MATERIAL && in_sock->index() == 0) {
        if (!dst.output_sockets().is_empty()) {
          enqueue(&dst.output_socket(0), false);
        }
        continue;
      }
      if (!cur.is_world && dst.type_legacy == GEO_NODE_JOIN_GEOMETRY) {
        if (!dst.output_sockets().is_empty()) {
          enqueue(&dst.output_socket(0), false);
        }
        continue;
      }
      if (!cur.is_world && dst.type_legacy == GEO_NODE_TRANSFORM_GEOMETRY && in_sock->index() == 0)
      {
        if (!dst.output_sockets().is_empty()) {
          enqueue(&dst.output_socket(0), false);
        }
        continue;
      }
      if (!cur.is_world && dst.type_legacy == GEO_NODE_SET_POINT_RADIUS && in_sock->index() == 0) {
        const bNodeSocket *sel_s = dst.input_by_identifier("Selection"_ustr);
        const bNodeSocket *rad_s = dst.input_by_identifier("Radius"_ustr);
        if ((sel_s == nullptr || !sel_s->is_logically_linked()) &&
            (rad_s == nullptr || !rad_s->is_logically_linked()))
        {
          if (!dst.output_sockets().is_empty()) {
            enqueue(&dst.output_socket(0), false);
          }
          continue;
        }
      }
      if (dst.is_group_output()) {
        /* Always materialize a standard Geometry Nodes PointCloud at Group Output by default so
         * MPM particles are directly visible in the 3D Viewport, Spreadsheet, and usable by any
         * downstream node without requiring a Viewer node. */
        const bool use_gpu_proxy = (std::getenv("BLENDER_MPM_USE_GPU_PROXY") != nullptr) &&
                                   (std::getenv("BLENDER_MPM_FORCE_CPU_OUTPUT") == nullptr) &&
                                   (std::getenv("BLENDER_MPM_DISABLE_DIRECT_VIEWPORT") == nullptr);
        if (cur.is_world || !use_gpu_proxy) {
          res.need_cpu_pointcloud = true;
        }
        continue;
      }
      res.need_cpu_pointcloud = true;
    }
  }

  return res;
}

static void populate_solver_cache_keys(const GeoNodeExecParams &params,
                                       geometry::MpmSolverSettings &s)
{
  if (const Depsgraph *depsgraph = params.depsgraph()) {
    s.sim_frame = DEG_get_ctime(depsgraph);
    uint64_t key = 0x9e3779b97f4a7c15ULL;
    auto mix_u64 = [&](uint64_t v) {
      v ^= v >> 30;
      v *= 0xbf58476d1ce4e5b9ULL;
      v ^= v >> 27;
      v *= 0x94d049bb133111ebULL;
      v ^= v >> 31;
      key ^= v + 0x9e3779b97f4a7c15ULL + (key << 6) + (key >> 2);
    };
    const Object *self_obj = params.self_object();
    const Object *orig_obj = self_obj ? DEG_get_original(self_obj) : nullptr;
    mix_u64(orig_obj ? uint64_t(orig_obj->id.session_uid) : 0ULL);
    if (const GeoNodesUserData *ud = params.user_data()) {
      mix_u64(ud->compute_context ? ud->compute_context->hash().hash() : 0ULL);
    }
    mix_u64(uint64_t(uint32_t(params.node().identifier)));
    mix_u64(DEG_is_active(depsgraph) ? 1ULL : uint64_t(uintptr_t(depsgraph)));
    s.solver_cache_key = key ? key : 1ULL;

    uint64_t eval_key = uint64_t(uintptr_t(depsgraph));
    eval_key ^= uint64_t(uintptr_t(self_obj)) + 0x9e3779b97f4a7c15ULL + (eval_key << 6) +
                (eval_key >> 2);
    eval_key ^= uint64_t(uint32_t(params.node().identifier)) + 0x9e3779b97f4a7c15ULL +
                (eval_key << 6) + (eval_key >> 2);
    s.eval_instance_key = eval_key ? eval_key : 1ULL;
  }
}

static bool materials_equivalent(const geometry::MpmMaterialDesc &a,
                                 const geometry::MpmMaterialDesc &b)
{
  return a.tag == b.tag && a.preset == b.preset && a.elasticity_model == b.elasticity_model &&
         a.density == b.density && a.youngs_modulus == b.youngs_modulus &&
         a.poissons_ratio == b.poissons_ratio && a.bulk_modulus == b.bulk_modulus &&
         a.dynamic_viscosity == b.dynamic_viscosity && a.tensile_clamp == b.tensile_clamp &&
         a.friction_angle_deg == b.friction_angle_deg && a.cohesion == b.cohesion &&
         a.breakable_cohesion == b.breakable_cohesion &&
         a.cohesion_break_strain == b.cohesion_break_strain &&
         a.volume_correction == b.volume_correction &&
         a.critical_compression == b.critical_compression &&
         a.critical_stretch == b.critical_stretch && a.hardening == b.hardening &&
         a.yield_stress == b.yield_stress && a.enable_sleeping == b.enable_sleeping &&
         a.sleep_velocity == b.sleep_velocity && a.sleep_frames == b.sleep_frames;
}

static void extract_particles_from_pointcloud(const PointCloud *pc,
                                              const float default_radius,
                                              geometry::MpmParticleData &io_particles)
{
  if (pc == nullptr || pc->totpoint == 0) {
    return;
  }
  const int n = pc->totpoint;
  io_particles.positions.extend(pc->positions());
  io_particles.velocities.resize(n, float3(0.0f));
  io_particles.ids.resize(n);
  io_particles.material_ids.resize(n, 0);
  io_particles.radii.resize(n, default_radius);
  io_particles.volume_ratios.resize(n, 1.0f);
  io_particles.plastic_strains.resize(n, 0.0f);

  const bke::AttributeAccessor attrs = pc->attributes();
  if (auto r = attrs.lookup<float3>(geometry::mpm_names::attr_velocity, bke::AttrDomain::Point)) {
    r.varray.materialize(io_particles.velocities.as_mutable_span());
  }
  else if (auto rh = attrs.lookup<float3>(geometry::mpm_names::attr_velocity_houdini,
                                          bke::AttrDomain::Point))
  {
    rh.varray.materialize(io_particles.velocities.as_mutable_span());
  }

  if (auto r = attrs.lookup<int>(geometry::mpm_names::attr_id, bke::AttrDomain::Point)) {
    VArraySpan<int> id_span(r.varray);
    int64_t max_id = io_particles.next_id;
    for (int i = 0; i < n; ++i) {
      io_particles.ids[i] = int64_t(id_span[i]);
      max_id = std::max(max_id, io_particles.ids[i] + 1);
    }
    io_particles.next_id = max_id;
  }
  else {
    for (int i = 0; i < n; ++i) {
      io_particles.ids[i] = io_particles.next_id++;
    }
  }

  if (auto r = attrs.lookup<int>(geometry::mpm_names::attr_material_id, bke::AttrDomain::Point)) {
    r.varray.materialize(io_particles.material_ids.as_mutable_span());
  }
  if (auto r = attrs.lookup<float>(geometry::mpm_names::attr_radius, bke::AttrDomain::Point)) {
    r.varray.materialize(io_particles.radii.as_mutable_span());
  }
  if (auto r = attrs.lookup<float>(geometry::mpm_names::attr_volume_ratio, bke::AttrDomain::Point))
  {
    r.varray.materialize(io_particles.volume_ratios.as_mutable_span());
  }
  if (auto r = attrs.lookup<float>(geometry::mpm_names::attr_plastic_strain,
                                   bke::AttrDomain::Point))
  {
    r.varray.materialize(io_particles.plastic_strains.as_mutable_span());
  }
  if (auto r = attrs.lookup<float>(geometry::mpm_names::attr_mass, bke::AttrDomain::Point)) {
    io_particles.masses.resize(n, 0.0f);
    r.varray.materialize(io_particles.masses.as_mutable_span());
  }
  if (auto r = attrs.lookup<int>(geometry::mpm_names::attr_internal_flags, bke::AttrDomain::Point))
  {
    VArraySpan<int> fl_span(r.varray);
    io_particles.flags.resize(n, 0);
    for (int i = 0; i < n; ++i) {
      io_particles.flags[i] = uint8_t(fl_span[i] & 0xFF);
    }
  }
  if (auto r = attrs.lookup<int>(geometry::mpm_names::attr_sleep, bke::AttrDomain::Point)) {
    VArraySpan<int> sl_span(r.varray);
    io_particles.sleep_counters.resize(n, 0);
    for (int i = 0; i < n; ++i) {
      io_particles.sleep_counters[i] = uint8_t(std::clamp(sl_span[i], 0, 255));
    }
  }
  auto r_f0 = attrs.lookup<float3>(geometry::mpm_names::attr_internal_F0, bke::AttrDomain::Point);
  auto r_f1 = attrs.lookup<float3>(geometry::mpm_names::attr_internal_F1, bke::AttrDomain::Point);
  auto r_f2 = attrs.lookup<float3>(geometry::mpm_names::attr_internal_F2, bke::AttrDomain::Point);
  if (r_f0 && r_f1 && r_f2) {
    io_particles.def_F_r0.resize(n, float3(1.0f, 0.0f, 0.0f));
    io_particles.def_F_r1.resize(n, float3(0.0f, 1.0f, 0.0f));
    io_particles.def_F_r2.resize(n, float3(0.0f, 0.0f, 1.0f));
    r_f0.varray.materialize(io_particles.def_F_r0.as_mutable_span());
    r_f1.varray.materialize(io_particles.def_F_r1.as_mutable_span());
    r_f2.varray.materialize(io_particles.def_F_r2.as_mutable_span());
  }
  auto r_c0 = attrs.lookup<float3>(geometry::mpm_names::attr_internal_C0, bke::AttrDomain::Point);
  auto r_c1 = attrs.lookup<float3>(geometry::mpm_names::attr_internal_C1, bke::AttrDomain::Point);
  auto r_c2 = attrs.lookup<float3>(geometry::mpm_names::attr_internal_C2, bke::AttrDomain::Point);
  if (r_c0 && r_c1 && r_c2) {
    io_particles.apic_c_r0.resize(n, float3(0.0f));
    io_particles.apic_c_r1.resize(n, float3(0.0f));
    io_particles.apic_c_r2.resize(n, float3(0.0f));
    r_c0.varray.materialize(io_particles.apic_c_r0.as_mutable_span());
    r_c1.varray.materialize(io_particles.apic_c_r1.as_mutable_span());
    r_c2.varray.materialize(io_particles.apic_c_r2.as_mutable_span());
  }
}

static mpm_world::MpmDomainStepResult step_mpm_domain_impl(
    GeoNodeExecParams &params,
    BundlePtr world_in,
    Span<BundlePtr> effector_bundles,
    const mpm_world::MpmDomainStepOptions &opts,
    geometry::MpmSolverSettings settings,
    Span<SharedColliderProxy> extra_colliders,
    const geometry::coupling::MultiCudaFieldView *flip_field,
    const geometry::coupling::MultiCudaFieldView *pyro_field)
{
  mpm_world::MpmDomainStepResult step_res;
  float raw_dt = std::max(opts.delta_time, 0.0f);

  mpm_world::MpmWorldExtracted ext = mpm_world::extract_mpm_world(world_in.get());

  if (opts.reset) {
    ext.state.initialized = false;
    ext.state.sim_frame = 0;
    ext.state.seeded_sources.clear();
    ext.resident_handle.reset();
    ext.particles_geo.clear();
    if (settings.use_persistent_cache && settings.solver_cache_key != 0ULL) {
      geometry::mpm_solver_reset_cache_key(settings.solver_cache_key, settings.sim_frame, false);
    }
  }

  /* Collect unified effectors from Effectors multi-input (including domain passthrough
   * spawners) and universal effectors embedded in world_in. */
  multi_physics_world::UnifiedEffectors ueff;
  multi_physics_world::collect_unified_effectors(
      effector_bundles, multi_physics_world::MULTI_DOMAIN_MPM, ueff);
  if (world_in) {
    multi_physics_world::UnifiedEffectors ueff_world;
    multi_physics_world::collect_unified_effectors(
        Span<BundlePtr>(&world_in, 1), multi_physics_world::MULTI_DOMAIN_MPM, ueff_world);
    ueff.colliders.extend(ueff_world.colliders);
    ueff.forces.extend(ueff_world.forces);
    ueff.properties.extend(ueff_world.properties);
    ueff.custom_effectors.extend(ueff_world.custom_effectors);
  }

  auto merge_mpm_bundle = [&](const Bundle *b) {
    if (b == nullptr) {
      return;
    }
    mpm_world::MpmWorldExtracted eff = mpm_world::extract_mpm_world(b);
    if (eff.container.present) {
      ext.container = eff.container;
    }
    for (const geometry::MpmMaterialDesc &mat : eff.materials) {
      ext.materials.append(mat);
    }
    for (mpm_world::MpmSourceEntry &src : eff.sources) {
      ext.sources.append(std::move(src));
    }
    for (mpm_world::MpmColliderEntry &col : eff.colliders) {
      if (col.desc.previous_geometry.is_empty() && ext.previous_colliders &&
          !col.collider_key.empty())
      {
        col.desc.previous_geometry = mpm_world::bundle_get_val<GeometrySet>(
            *ext.previous_colliders, col.collider_key, GeometrySet());
      }
      bool replaced = false;
      for (mpm_world::MpmColliderEntry &dst : ext.colliders) {
        if (!col.collider_key.empty() && dst.collider_key == col.collider_key) {
          dst = col;
          replaced = true;
          break;
        }
      }
      if (!replaced) {
        ext.colliders.append(std::move(col));
      }
    }
    for (const geometry::MpmForceDesc &f : eff.forces) {
      ext.forces.append(f);
    }
  };
  for (const BundlePtr &eb : effector_bundles) {
    merge_mpm_bundle(eb.get());
  }
  for (const BundlePtr &pt : ueff.domain_passthrough_bundles) {
    merge_mpm_bundle(pt.get());
  }
  for (const multi_physics_world::PhysicsColliderData &pc : ueff.colliders) {
    if (!pc.enable || pc.geometry.is_empty()) {
      continue;
    }
    mpm_world::MpmColliderEntry ce;
    ce.collider_key = pc.collider_key;
    ce.desc.geometry = pc.geometry;
    if (ext.previous_colliders && !ce.collider_key.empty()) {
      ce.desc.previous_geometry = mpm_world::bundle_get_val<GeometrySet>(
          *ext.previous_colliders, ce.collider_key, GeometrySet());
    }
    ce.desc.enable = true;
    ce.desc.motion_mode = (pc.motion_mode == 1) ? geometry::MpmColliderMotionMode::Static :
                          (pc.motion_mode == 2) ? geometry::MpmColliderMotionMode::AnimatedRigid :
                                                  geometry::MpmColliderMotionMode::Auto;
    ce.desc.collision_type = geometry::MpmCollisionType(std::clamp(pc.mpm_collision_type, 0, 2));
    ce.desc.friction = pc.friction;
    ce.desc.bounce = pc.bounce;
    ce.desc.adhesion = pc.sticky;
    ce.desc.thickness_margin = pc.thickness;
    ce.desc.kill_particles = pc.kill_particles;
    ext.colliders.append(std::move(ce));
  }
  for (const multi_physics_world::PhysicsForceData &pf : ueff.forces) {
    if (!pf.enable || pf.mode >= 6) {
      continue;
    }
    geometry::MpmForceDesc fd;
    fd.enable = true;
    fd.material_tag = pf.filter;
    if (pf.mode == 0 || pf.mode == 1) {
      fd.type = geometry::MpmForceType::GravityWind;
      fd.vector = pf.vector * pf.strength;
      fd.strength = 1.0f;
    }
    else if (pf.mode == 2) {
      fd.type = geometry::MpmForceType::Drag;
      fd.strength = pf.strength;
    }
    else if (pf.mode == 3) {
      fd.type = geometry::MpmForceType::Turbulence;
      fd.strength = pf.strength;
      fd.frequency = pf.frequency;
    }
    else if (pf.mode == 4) {
      fd.type = geometry::MpmForceType::Vortex;
      fd.center = pf.position;
      fd.axis = math::length_squared(pf.vector) > 1.0e-8f ? math::normalize(pf.vector) :
                                                            float3(0.0f, 0.0f, 1.0f);
      fd.strength = pf.strength;
      fd.enable_falloff = (pf.radius > 0.0f);
      fd.falloff_radius = pf.radius;
    }
    else {
      fd.type = geometry::MpmForceType::Radial;
      fd.center = pf.position;
      fd.strength = pf.strength;
      fd.enable_falloff = (pf.radius > 0.0f);
      fd.falloff_radius = pf.radius;
    }
    ext.forces.append(std::move(fd));
  }

  if (opts.has_config) {
    settings.time_scale = std::max(opts.time_scale, 0.0f);
    if (opts.substeps > 0) {
      settings.adaptive_substeps = false;
      settings.fixed_substeps = opts.substeps;
    }
  }

  const MpmDownstreamNeeds needs = analyze_downstream_requirements(params, settings);
  settings.export_cpu_pointcloud = needs.need_cpu_pointcloud;

  /* Resolve Container defaults if no MPM Container was connected. */
  geometry::MpmContainerDesc container = ext.container;
  if (!container.present) {
    container.present = true;
    container.bounds_mode = geometry::MpmBoundsMode::Box;
    container.domain_min = float3(-1.0f, -1.0f, 0.0f);
    container.domain_max = float3(1.0f, 1.0f, 2.0f);
    container.particle_separation = 0.02f;
    container.grid_scale = 2.0f;
    container.kill_outside = true;
    container.closed_bounds_mask = geometry::MPM_BOUND_ALL_CLOSED;
  }
  else {
    float3 bmin, bmax;
    mpm_world::resolve_container_bounds(container, bmin, bmax);
    if (container.bounds_mode != geometry::MpmBoundsMode::DynamicUnbounded) {
      container.domain_min = bmin;
      container.domain_max = bmax;
    }
  }

  /* Build canonical material table and bind each source's material_id deterministically. */
  Vector<geometry::MpmMaterialDesc> materials;
  auto register_material = [&](geometry::MpmMaterialDesc m) -> int {
    for (int i = 0; i < materials.size(); ++i) {
      if (materials_equivalent(materials[i], m)) {
        return i;
      }
    }
    m.material_id = int(materials.size());
    materials.append(std::move(m));
    return int(materials.size()) - 1;
  };

  for (const geometry::MpmMaterialDesc &m : ext.materials) {
    register_material(m);
  }

  /* Sort sources deterministically so Bundle Map hash order never shuffles material IDs. */
  std::stable_sort(ext.sources.begin(),
                   ext.sources.end(),
                   [](const mpm_world::MpmSourceEntry &a, const mpm_world::MpmSourceEntry &b) {
                     if (a.desc.material.preset != b.desc.material.preset) {
                       return int(a.desc.material.preset) < int(b.desc.material.preset);
                     }
                     if (a.desc.material.tag != b.desc.material.tag) {
                       return a.desc.material.tag < b.desc.material.tag;
                     }
                     return a.source_key < b.source_key;
                   });

  int default_mat_id = materials.is_empty() ? -1 : 0;
  auto ensure_default_material = [&]() -> int {
    if (default_mat_id < 0) {
      geometry::MpmMaterialDesc def_mat;
      default_mat_id = register_material(std::move(def_mat));
    }
    return default_mat_id;
  };

  mpm_world::MpmWorldStateData world_state = ext.state;
  if (world_state.world_token.empty()) {
    const std::string obj_prefix = (params.self_object() != nullptr) ?
                                       std::string(params.self_object()->id.name) + "_" :
                                       std::string();
    world_state.world_token = obj_prefix + mpm_world::make_unique_mpm_key("mpm_world_", params);
  }

  /* Assign material IDs across ALL sources (including already-seeded InitialFill sources) BEFORE
   * skipping already-seeded sources, so continuous emitters keep identical IDs across frames. */
  Vector<geometry::MpmSourceDesc> active_sources;
  Vector<std::string> newly_seeded_keys;
  for (int si = 0; si < ext.sources.size(); ++si) {
    mpm_world::MpmSourceEntry &se = ext.sources[si];
    if (se.desc.has_explicit_material) {
      se.desc.material.material_id = register_material(se.desc.material);
    }
    else {
      const int def_id = ensure_default_material();
      se.desc.material = materials[def_id];
      se.desc.material.material_id = def_id;
    }
    if (se.desc.emit_mode == geometry::MpmEmitMode::InitialFill) {
      const std::string sk = se.source_key.empty() ? ("src_" + std::to_string(si)) : se.source_key;
      if (world_state.seeded_sources.count(sk) != 0 ||
          (world_state.initialized && !world_state.present))
      {
        continue;
      }
      newly_seeded_keys.append(sk);
    }
    active_sources.append(se.desc);
  }
  if (materials.is_empty()) {
    ensure_default_material();
  }

  /* Apply Physics Property overrides (Common + MPM material parameters). */
  for (const multi_physics_world::PhysicsPropertyData &prop : ueff.properties) {
    if (!prop.enable) {
      continue;
    }
    if (prop.set_velocity_damping) {
      settings.velocity_damping = std::clamp(prop.velocity_damping, 0.0f, 1.0f);
    }
    if (prop.set_freeze && prop.freeze) {
      raw_dt = 0.0f;
    }
    if (prop.set_gravity_scale) {
      for (geometry::MpmForceDesc &fd : ext.forces) {
        if (fd.type == geometry::MpmForceType::GravityWind) {
          fd.vector *= prop.gravity_scale;
        }
      }
    }
    for (geometry::MpmMaterialDesc &mat : materials) {
      if (!prop.filter.empty() && mat.tag != prop.filter) {
        continue;
      }
      if (prop.set_youngs_modulus) {
        mat.youngs_modulus = std::max(prop.youngs_modulus, 1.0f);
      }
      if (prop.set_cohesion) {
        mat.cohesion = std::max(prop.cohesion, 0.0f);
      }
      if (prop.set_friction_angle) {
        mat.friction_angle_deg = std::clamp(prop.friction_angle, 0.0f, 89.0f);
      }
      if (prop.set_yield_stress) {
        mat.yield_stress = std::max(prop.yield_stress, 0.0f);
      }
      if (prop.set_friction) {
        const float deg = std::atan(std::max(prop.friction, 0.0f)) * float(180.0 / M_PI);
        mat.friction_angle_deg = std::clamp(deg, 0.0f, 89.0f);
      }
    }
    for (geometry::MpmSourceDesc &src : active_sources) {
      if (!prop.filter.empty() && src.material.tag != prop.filter) {
        continue;
      }
      if (prop.set_youngs_modulus) {
        src.material.youngs_modulus = std::max(prop.youngs_modulus, 1.0f);
      }
      if (prop.set_cohesion) {
        src.material.cohesion = std::max(prop.cohesion, 0.0f);
      }
      if (prop.set_friction_angle) {
        src.material.friction_angle_deg = std::clamp(prop.friction_angle, 0.0f, 89.0f);
      }
      if (prop.set_yield_stress) {
        src.material.yield_stress = std::max(prop.yield_stress, 0.0f);
      }
    }
  }

  /* Record current collider geometries for next frame's Previous Geometry tracking. */
  BundlePtr prev_cols_ptr = Bundle::create();
  Bundle &prev_cols = prev_cols_ptr.ensure_mutable_inplace();
  Vector<geometry::MpmColliderDesc> colliders;
  Vector<int32_t> collider_rbd_ids;
  Vector<geometry::coupling::CouplingVec3> collider_coms;
  for (const mpm_world::MpmColliderEntry &ce : ext.colliders) {
    if (!ce.desc.enable || ce.desc.geometry.is_empty()) {
      continue;
    }
    if (!ce.collider_key.empty()) {
      mpm_world::bundle_set_val<GeometrySet>(
          prev_cols, ce.collider_key, SOCK_GEOMETRY, ce.desc.geometry);
    }
    colliders.append(ce.desc);
    collider_rbd_ids.append(-1);
    collider_coms.append({});
  }
  for (const SharedColliderProxy &proxy : extra_colliders) {
    if (proxy.curr_geo.is_empty()) {
      continue;
    }
    geometry::MpmColliderDesc desc;
    desc.geometry = proxy.curr_geo;
    desc.previous_geometry = proxy.prev_geo;
    desc.enable = true;
    desc.motion_mode = (proxy.rbd_body_id >= 0) ?
                           geometry::MpmColliderMotionMode::AnimatedRigid :
                           geometry::MpmColliderMotionMode::Auto;
    desc.collision_type = geometry::MpmCollisionType::Separating;
    desc.friction = 0.35f;
    desc.bounce = 0.0f;
    desc.thickness_margin = 0.0f;
    desc.collider_id = uint64_t(0x4D504D0000000000ULL | uint64_t(colliders.size() + 1));
    colliders.append(std::move(desc));
    collider_rbd_ids.append(proxy.rbd_body_id);
    collider_coms.append({proxy.com.x, proxy.com.y, proxy.com.z});
  }
  prev_cols.ensure_owns_direct_data();

  /* Prepare particle state for solver step. */
  geometry::MpmParticleData io_particles;
  io_particles.next_id = world_state.next_id;
  io_particles.sim_frame = world_state.sim_frame;
  io_particles.initialized = world_state.initialized;
  io_particles.resident_handle = ext.resident_handle;

  const PointCloud *source_pc = ext.particles_geo.get_pointcloud();
  const bool pc_is_gpu_proxy = (source_pc != nullptr && source_pc->totpoint == 0 &&
                                source_pc->runtime != nullptr &&
                                source_pc->runtime->gpu_display_source != nullptr);
  const float default_radius = container.particle_separation * 0.5f;

  const geometry::MpmResidentInfo res_info =
      (io_particles.resident_handle != nullptr) ?
          geometry::mpm_resident_get_info(*io_particles.resident_handle) :
          geometry::MpmResidentInfo{};
  const bool pc_matches_resident =
      (res_info.solver_cache_key == settings.solver_cache_key) &&
      ((source_pc == nullptr) || pc_is_gpu_proxy ||
       (source_pc->totpoint > 0 && source_pc->totpoint <= res_info.particle_count));

  if (io_particles.resident_handle != nullptr && pc_matches_resident &&
      settings.device != geometry::MpmDeviceMode::CPU && settings.use_persistent_cache)
  {
    io_particles.input_pc_matches_resident = true;
  }
  else {
    io_particles.input_pc_matches_resident = false;
    extract_particles_from_pointcloud(source_pc, default_radius, io_particles);
  }

  bool has_pre_custom = false;
  bool has_post_custom = false;
  for (const multi_physics_world::PhysicsCustomEffectorData &ce : ueff.custom_effectors) {
    if (ce.enable && ce.type == 0 && ce.closure) {
      if (ce.stage == 0) {
        has_pre_custom = true;
      }
      else if (ce.stage == 1) {
        has_post_custom = true;
      }
    }
  }
  bool has_custom_field_force = false;
  for (const multi_physics_world::PhysicsForceData &pf : ueff.forces) {
    if (pf.enable && pf.mode == 6 && (pf.custom_field.is_field() || pf.custom_field.is_single())) {
      has_custom_field_force = true;
      break;
    }
  }

  auto materialize_io_particles_if_resident = [&]() {
    if (io_particles.resident_handle != nullptr && io_particles.positions.is_empty()) {
      geometry::MpmExtractOptions all_opts;
      all_opts.export_velocity = true;
      all_opts.export_material_id = true;
      all_opts.export_volume_ratio = true;
      all_opts.export_plastic_strain = true;
      all_opts.export_internal_state = true;
      std::string mat_err;
      geometry::mpm_resident_materialize_particles(
          *io_particles.resident_handle, all_opts, io_particles, mat_err);
    }
  };

  if (has_pre_custom || has_custom_field_force) {
    materialize_io_particles_if_resident();
    if (!io_particles.positions.is_empty()) {
      geometry::MpmExtractOptions all_opts;
      all_opts.export_velocity = true;
      all_opts.export_material_id = true;
      all_opts.export_volume_ratio = true;
      all_opts.export_plastic_strain = true;
      all_opts.export_internal_state = true;
      PointCloud *pc = mpm_world::build_mpm_pointcloud(io_particles, default_radius, all_opts);
      GeometrySet pc_geo = GeometrySet::from_pointcloud(pc);

      if (has_pre_custom) {
        multi_physics_world::evaluate_physics_custom_effectors(
            params,
            ueff.custom_effectors.as_span(),
            0,
            pc_geo,
            nullptr,
            world_state.sim_time,
            raw_dt * settings.time_scale);
        io_particles.positions.clear();
        io_particles.velocities.clear();
        io_particles.ids.clear();
        io_particles.material_ids.clear();
        io_particles.radii.clear();
        io_particles.volume_ratios.clear();
        io_particles.plastic_strains.clear();
        io_particles.masses.clear();
        io_particles.flags.clear();
        io_particles.sleep_counters.clear();
        io_particles.def_F_r0.clear();
        io_particles.def_F_r1.clear();
        io_particles.def_F_r2.clear();
        io_particles.apic_c_r0.clear();
        io_particles.apic_c_r1.clear();
        io_particles.apic_c_r2.clear();
        extract_particles_from_pointcloud(pc_geo.get_pointcloud(), default_radius, io_particles);
      }

      if (has_custom_field_force && !io_particles.positions.is_empty()) {
        if (const PointCloud *eval_pc = pc_geo.get_pointcloud()) {
          const int n = eval_pc->totpoint;
          const bke::PointCloudFieldContext ctx{*eval_pc};
          const float eff_dt = raw_dt * settings.time_scale;
          for (const multi_physics_world::PhysicsForceData &pf : ueff.forces) {
            if (!pf.enable || pf.mode != 6 ||
                (!pf.custom_field.is_field() && !pf.custom_field.is_single()))
            {
              continue;
            }
            bke::SocketValueVariant fc = pf.custom_field;
            const fn::Field<float3> vec_field = fc.ensure_type<fn::Field<float3>>();
            Array<float3> vecs(n, float3(0.0f));
            Array<bool> sel(n, true);
            fn::FieldEvaluator eval{ctx, n};
            eval.add_with_destination(vec_field, vecs.as_mutable_span());
            if (pf.selection_field.is_field() || pf.selection_field.is_single()) {
              bke::SocketValueVariant sc = pf.selection_field;
              const fn::Field<bool> sel_field = sc.ensure_type<fn::Field<bool>>();
              eval.add_with_destination(sel_field, sel.as_mutable_span());
            }
            eval.evaluate();
            for (int i = 0; i < n && i < io_particles.velocities.size(); ++i) {
              if (!sel[i]) {
                continue;
              }
              const float3 fval = vecs[i] * pf.strength;
              if (pf.apply_mode == 0) {
                io_particles.velocities[i] += fval * eff_dt;
              }
              else if (pf.apply_mode == 1) {
                const float m = (i < io_particles.masses.size() && io_particles.masses[i] > 1e-6f) ?
                                    io_particles.masses[i] :
                                    1.0f;
                io_particles.velocities[i] += (fval / m) * eff_dt;
              }
              else if (pf.apply_mode == 2) {
                io_particles.velocities[i] = fval;
              }
              else {
                io_particles.velocities[i] = math::interpolate(
                    io_particles.velocities[i], fval, std::clamp(pf.blend_factor, 0.0f, 1.0f));
              }
            }
          }
        }
      }

      io_particles.resident_handle.reset();
      io_particles.input_pc_matches_resident = false;
    }
  }

  Vector<geometry::MpmActiveBrickBox> active_bricks;
  geometry::MpmSolverStats stats;
  std::string error;

  const bool use_coupling = (!extra_colliders.is_empty() || flip_field != nullptr ||
                             pyro_field != nullptr);
  geometry::MpmCouplingInputs coup_in;
  geometry::MpmCouplingOutputs coup_out;
  if (use_coupling) {
    coup_in.collider_rbd_ids = collider_rbd_ids.data();
    coup_in.collider_coms = collider_coms.data();
    coup_in.num_colliders = int32_t(colliders.size());
    coup_in.flip_field = flip_field;
    coup_in.pyro_field = pyro_field;
  }

  const bool ok = geometry::mpm_solver_step(settings,
                                            container,
                                            materials.as_span(),
                                            active_sources.as_span(),
                                            colliders.as_span(),
                                            ext.forces.as_span(),
                                            io_particles,
                                            raw_dt,
                                            needs.need_active_bricks ? &active_bricks : nullptr,
                                            &stats,
                                            error,
                                            use_coupling ? &coup_in : nullptr,
                                            use_coupling ? &coup_out : nullptr);

  if (!ok) {
    params.error_message_add(NodeWarningType::Warning,
                             error.empty() ? TIP_("MPM Solver step failed") : error.c_str());
  }
  else {
    for (const std::string &sk : newly_seeded_keys) {
      world_state.seeded_sources.insert(sk);
    }
    if (!error.empty()) {
      params.error_message_add(NodeWarningType::Warning, error.c_str());
    }
  }

  if (stats.brick_pool_overflow) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("MPM sparse brick pool overflowed; increase Particle Separation or Grid Scale"));
  }
  if (stats.cfl_clamped) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("Maximum MPM substeps reached before satisfying the CFL condition"));
  }

  /* Update persistent World bundle outputs. */
  GeometrySet out_particles_geo;
  if (ok) {
    if (stats.used_gpu && io_particles.resident_handle != nullptr &&
        !settings.export_cpu_pointcloud)
    {
      bool any_liquid = false;
      bool any_continuum = false;
      for (const geometry::MpmMaterialDesc &m : materials) {
        if (m.preset == geometry::MpmMaterialPreset::Liquid) {
          any_liquid = true;
        }
        else if (m.preset == geometry::MpmMaterialPreset::Snow ||
                 m.preset == geometry::MpmMaterialPreset::Hyperelastic ||
                 m.preset == geometry::MpmMaterialPreset::Elastoplastic ||
                 (m.preset == geometry::MpmMaterialPreset::GranularSand && m.cohesion > 0.0f))
        {
          any_continuum = true;
        }
      }
      const int surface_mode = any_liquid ? 1 : (any_continuum ? 2 : 0);
      PointCloud *proxy_pc = BKE_pointcloud_new_nomain(PointCloudType::Points, 0);
      if (proxy_pc != nullptr && proxy_pc->runtime != nullptr) {
        proxy_pc->runtime->gpu_display_source = geometry::mpm_resident_create_display_source(
            io_particles.resident_handle, default_radius, surface_mode);
      }
      out_particles_geo = GeometrySet::from_pointcloud(proxy_pc);
    }
    else if (!io_particles.positions.is_empty()) {
      geometry::MpmExtractOptions all_opts;
      all_opts.export_velocity = true;
      all_opts.export_material_id = true;
      all_opts.export_volume_ratio = true;
      all_opts.export_plastic_strain = true;
      all_opts.export_internal_state = true;
      PointCloud *pc = mpm_world::build_mpm_pointcloud(io_particles, default_radius, all_opts);
      out_particles_geo = GeometrySet::from_pointcloud(pc);
    }
  }
  else {
    out_particles_geo = std::move(ext.particles_geo);
  }

  if (has_post_custom && ok) {
    const PointCloud *cur_pc = out_particles_geo.get_pointcloud();
    if ((cur_pc == nullptr || cur_pc->totpoint == 0) && io_particles.resident_handle != nullptr) {
      geometry::MpmExtractOptions all_opts;
      all_opts.export_velocity = true;
      all_opts.export_material_id = true;
      all_opts.export_volume_ratio = true;
      all_opts.export_plastic_strain = true;
      all_opts.export_internal_state = true;
      geometry::MpmParticleData host_pd;
      std::string mat_err;
      if (geometry::mpm_resident_materialize_particles(
              *io_particles.resident_handle, all_opts, host_pd, mat_err) &&
          !host_pd.positions.is_empty())
      {
        PointCloud *pc = mpm_world::build_mpm_pointcloud(host_pd, default_radius, all_opts);
        out_particles_geo = GeometrySet::from_pointcloud(pc);
      }
    }
    multi_physics_world::evaluate_physics_custom_effectors(
        params,
        ueff.custom_effectors.as_span(),
        1,
        out_particles_geo,
        nullptr,
        world_state.sim_time + raw_dt * settings.time_scale,
        raw_dt * settings.time_scale);
    io_particles.resident_handle.reset();
  }

  GeometrySet out_bricks_geo;
  if (!active_bricks.is_empty()) {
    if (Mesh *bricks_mesh = mpm_world::build_active_bricks_mesh(active_bricks.as_span())) {
      out_bricks_geo = GeometrySet::from_mesh(bricks_mesh);
    }
  }

  world_state.present = true;
  world_state.step_index += 1;
  world_state.sim_time += raw_dt * settings.time_scale;
  world_state.particle_count = stats.particle_count;
  world_state.solid_count = stats.solid_particle_count;
  world_state.active_bricks = stats.active_bricks;
  world_state.internal_substeps = stats.internal_substeps;
  world_state.step_ms = float(stats.total_ms);
  world_state.used_gpu = stats.used_gpu;
  world_state.next_id = io_particles.next_id;
  world_state.sim_frame = io_particles.sim_frame;
  world_state.initialized = io_particles.initialized;

  /* Carry forward initial World configuration cleanly inside mpm_carried_world so per-frame
   * Simulation Zone nodes override without Duplicate keys warnings. */
  BundlePtr carried_ptr = Bundle::create();
  Bundle &carried = carried_ptr.ensure_mutable_inplace();
  if (world_in) {
    if (const std::optional<BundleKey> kcw = BundleKey::from_str(mpm_world::key_carried_world)) {
      if (const std::optional<BundlePtr> prev_carried = world_in->lookup<BundlePtr>(*kcw)) {
        if (*prev_carried) {
          for (const auto &item : (*prev_carried)->items()) {
            carried.add_override(item.key, item.value);
          }
        }
      }
    }
    for (const auto &item : world_in->items()) {
      const StringRef k = item.key.ustr().ref();
      if (k == mpm_world::key_particles || k == mpm_world::key_active_bricks ||
          k == mpm_world::key_state || k == mpm_world::key_previous_colliders ||
          k == mpm_world::key_carried_world || k == mpm_world::key_resident_handle)
      {
        continue;
      }
      carried.add_override(item.key, item.value);
    }
  }
  carried.ensure_owns_direct_data();

  BundlePtr world_out_ptr = Bundle::create();
  Bundle &w = world_out_ptr.ensure_mutable_inplace();
  mpm_world::bundle_set_val<GeometrySet>(
      w, mpm_world::key_particles, SOCK_GEOMETRY, out_particles_geo);
  mpm_world::bundle_set_val<GeometrySet>(
      w, mpm_world::key_active_bricks, SOCK_GEOMETRY, out_bricks_geo);
  mpm_world::write_resident_mpm_bundle(w, io_particles.resident_handle);
  mpm_world::write_mpm_state_to_bundle(w, world_state);
  mpm_world::bundle_set_nested(w, mpm_world::key_previous_colliders, std::move(prev_cols_ptr));
  mpm_world::bundle_set_nested(w, mpm_world::key_carried_world, std::move(carried_ptr));
  w.ensure_owns_direct_data();

  step_res.world_out = std::move(world_out_ptr);
  step_res.particles_geo = std::move(out_particles_geo);
  if (use_coupling) {
    step_res.rbd_wrenches = std::move(coup_out.rbd_wrenches);
    step_res.fluid_deposits = std::move(coup_out.fluid_deposits);
    step_res.pyro_deposits = std::move(coup_out.pyro_deposits);
  }
  step_res.step_ms = stats.total_ms;
  return step_res;
}

static void node_geo_exec(GeoNodeExecParams params)
{
  BundlePtr world_in = params.extract_input<BundlePtr>("World"_ustr);
  List<BundlePtr> eff_list = params.extract_input<List<BundlePtr>>("Effectors"_ustr);
  Vector<BundlePtr> effector_bundles;
  if (!eff_list.is_empty()) {
    for (const BundlePtr &eb : eff_list.ensure_span_for_write()) {
      if (eb) {
        effector_bundles.append(eb);
      }
    }
  }
  const float raw_dt = std::max(params.extract_input<float>("Delta Time"_ustr), 0.0f);

  geometry::MpmSolverSettings settings;
  settings.device = geometry::MpmDeviceMode::Auto;
  settings.apic_damping = std::clamp(params.extract_input<float>("APIC Damping"_ustr), 0.0f, 1.0f);
  settings.time_scale = std::max(params.extract_input<float>("Time Scale"_ustr), 0.0f);
  settings.adaptive_substeps = params.extract_input<bool>("Adaptive Substeps"_ustr);
  settings.cfl_number = std::clamp(params.extract_input<float>("CFL Number"_ustr), 0.05f, 1.0f);
  settings.min_substeps = 1;
  settings.max_substeps = std::max(params.extract_input<int>("Max Substeps"_ustr), 1);
  settings.fixed_substeps = std::max(params.extract_input<int>("Fixed Substeps"_ustr), 1);
  settings.max_velocity = 100.0f;
  settings.gravity = float3(0.0f, 0.0f, 0.0f);
  settings.velocity_damping = std::clamp(
      params.extract_input<float>("Velocity Damping"_ustr), 0.0f, 1.0f);
  settings.enable_block_sleeping = false;
  settings.deterministic_mode = false;
  settings.max_particles_cap = 20000000;
  settings.random_seed = 0u;
  settings.use_persistent_cache = true;
  populate_solver_cache_keys(params, settings);

  mpm_world::MpmDomainStepOptions opts;
  opts.delta_time = raw_dt;
  opts.time_scale = settings.time_scale;
  opts.substeps = settings.adaptive_substeps ? 0 : settings.fixed_substeps;
  opts.reset = false;
  opts.has_config = true;

  if (multi_physics_world::is_world_output_deferred_to_multi_solver(params.node())) {
    if (params.output_is_required("World"_ustr)) {
      BundlePtr deferred = multi_physics_world::make_deferred_mpm_world(std::move(world_in), opts);
      if (!effector_bundles.is_empty()) {
        BundlePtr editable = deferred ? deferred->copy() : Bundle::create();
        for (const int ei : effector_bundles.index_range()) {
          if (effector_bundles[ei]) {
            multi_physics_world::bundle_set_nested(
                editable.ensure_mutable_inplace(),
                fmt::format("__deferred_effector_{}", ei),
                effector_bundles[ei]);
          }
        }
        deferred = std::move(editable);
      }
      params.set_output("World"_ustr, std::move(deferred));
    }
    return;
  }

  mpm_world::MpmDomainStepResult step_res = step_mpm_domain_impl(
      params,
      std::move(world_in),
      effector_bundles.as_span(),
      opts,
      settings,
      {},
      nullptr,
      nullptr);
  if (params.output_is_required("World"_ustr)) {
    params.set_output("World"_ustr, std::move(step_res.world_out));
  }
}

}  // namespace blender::nodes::node_geo_mpm_solver_cc

namespace blender::nodes::mpm_world {

MpmDomainStepResult step_mpm_domain(GeoNodeExecParams &params,
                                    BundlePtr world_in,
                                    const MpmDomainStepOptions &opts,
                                    const Span<SharedColliderProxy> extra_colliders,
                                    const geometry::coupling::MultiCudaFieldView *flip_field,
                                    const geometry::coupling::MultiCudaFieldView *pyro_field)
{
  MpmDomainStepOptions eff_opts = opts;
  multi_physics_world::read_mpm_solver_config(world_in.get(), eff_opts);
  eff_opts.delta_time = opts.delta_time;
  eff_opts.time_scale = opts.time_scale;
  eff_opts.reset = opts.reset;

  geometry::MpmSolverSettings settings;
  settings.device = geometry::MpmDeviceMode::Auto;
  settings.apic_damping = 0.0f;
  settings.time_scale = std::max(eff_opts.time_scale, 0.0f);
  settings.adaptive_substeps = (eff_opts.substeps <= 0);
  settings.cfl_number = 0.4f;
  settings.min_substeps = 1;
  settings.max_substeps = 16;
  settings.fixed_substeps = (eff_opts.substeps > 0) ? std::min(eff_opts.substeps, 16) : 4;
  settings.max_velocity = 30.0f;
  settings.gravity = float3(0.0f, 0.0f, 0.0f);
  settings.velocity_damping = 0.0f;
  settings.enable_block_sleeping = false;
  settings.deterministic_mode = false;
  settings.max_particles_cap = 20000000;
  settings.random_seed = 0u;
  settings.use_persistent_cache = true;
  node_geo_mpm_solver_cc::populate_solver_cache_keys(params, settings);

  return node_geo_mpm_solver_cc::step_mpm_domain_impl(
      params, std::move(world_in), Span<BundlePtr>{}, eff_opts, settings, extra_colliders, flip_field, pyro_field);
}

}  // namespace blender::nodes::mpm_world

namespace blender::nodes::node_geo_mpm_solver_cc {

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeMpmSolver"_ustr);
  ntype.ui_name = "MPM Solver";
  ntype.ui_description =
      "Advance a multi-material sparse 4x4x4 MLS-MPM simulation on CUDA GPU or TBB CPU inside a Simulation Zone";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_mpm_solver_cc
