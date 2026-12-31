/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

#include "BKE_attribute.hh"
#include "BKE_attribute_filters.hh"
#include "BKE_bake_geometry_nodes_modifier.hh"
#include "BKE_global.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_pointcloud.hh"
#include "BKE_volume.hh"

#include "BLI_listbase.hh"
#include "BLI_math_vector.hh"
#include "BLI_set.hh"
#include "BLI_timeit.hh"

#include "DEG_depsgraph_query.hh"

#include "DNA_mesh_types.h"
#include "DNA_modifier_types.h"
#include "DNA_object_types.h"
#include "DNA_pointcloud_types.h"
#include "DNA_volume_types.h"

#include "GEO_flip_solver.hh"
#include "GEO_flip_surface.hh"
#include "GEO_join_geometries.hh"
#include "GEO_mesh_copy_selection.hh"

#include "BKE_geometry_fields.hh"
#include "FN_field_evaluation.hh"
#include "MOD_nodes.hh"
#include "NOD_geometry_nodes_bundle.hh"
#include "NOD_geometry_nodes_flip_bundles.hh"

#include "node_geo_flip_common.hh"
#include "node_geo_flip_world.hh"
#include "node_geo_multi_physics_world.hh"
#include "node_geo_solver_stepping.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_flip_solver_cc {

static const EnumPropertyItem velocity_transfer_items[] = {
    {int(geometry::FlipVelocityTransfer::FLIP),
     "FLIP",
     0,
     N_("FLIP"),
     N_("Classic FLIP/PIC velocity transfer")},
    {int(geometry::FlipVelocityTransfer::APIC),
     "APIC",
     0,
     N_("APIC"),
     N_("Affine Particle-In-Cell velocity transfer preserving angular momentum")},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Bundle>("World"_ustr)
      .bundle_type(flip_bundles::flip_world_bundle_type())
      .description("Combined FLIP Domain, Sources, Colliders, Forces, and physics settings");
  b.add_output<decl::Bundle>("World"_ustr)
      .bundle_type(flip_bundles::flip_world_bundle_type())
      .pass_through_input_index(0)
      .align_with_previous()
      .description("Updated FLIP World bundle containing advanced fluid state and collider history");

  b.add_input<decl::Bundle>("Effectors"_ustr)
      .multi_input()
      .description(
          "Universal Physics Force, Physics Collider, Physics Property, Physics Custom Effector, "
          "or dynamic FLIP Source bundles");

  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .subtype(PROP_TIME_ABSOLUTE)
      .description("Simulation time step duration for this evaluation, typically from Simulation Input");
  b.add_input<decl::Float>("Time Scale"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .description("Multiplier applied to Delta Time to speed up or slow down the simulation");

  {
    auto &solver = b.add_panel("Solver"_ustr)
                       .default_closed(true)
                       .description("Velocity transfer scheme, adaptive CFL substepping, and pressure projection quality");
    solver.add_input<decl::Menu>("Velocity Transfer"_ustr)
        .static_items(velocity_transfer_items)
        .default_value(MenuValue(geometry::FlipVelocityTransfer::APIC))
        .optional_label()
        .description("Method used to transfer velocity between particles and the simulation grid");
    solver.add_input<decl::Float>("FLIP Ratio"_ustr)
        .default_value(0.95f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_menu("Velocity Transfer"_ustr, int(geometry::FlipVelocityTransfer::FLIP))
        .description("Blend between PIC (0) and FLIP (1) velocity updates when using FLIP transfer");
    solver.add_input<decl::Int>("Min Substeps"_ustr)
        .default_value(1)
        .min(1)
        .max(64)
        .description("Minimum number of solver substeps per frame");
    solver.add_input<decl::Int>("Max Substeps"_ustr)
        .default_value(4)
        .min(1)
        .max(64)
        .description("Maximum number of adaptive CFL substeps per frame");
    solver.add_input<decl::Float>("CFL Number"_ustr)
        .default_value(2.5f)
        .min(0.05f)
        .max(10.0f)
        .description("Maximum grid cells a particle may travel per substep before subdividing");
    solver.add_input<decl::Int>("Pressure Iterations"_ustr)
        .default_value(150)
        .min(1)
        .max(2000)
        .description("Maximum number of pressure projection iterations per substep");
  }
}

static bool settings_are_valid(const geometry::FlipSolverSettings &settings,
                               const float delta_time)
{
  const float effective_cell_size = settings.effective_cell_size();
  return flip_node_common::finite_float3(settings.domain_min) &&
         flip_node_common::finite_float3(settings.domain_max) &&
         flip_node_common::finite_float3(settings.gravity) && std::isfinite(delta_time) &&
         delta_time >= 0.0f && std::isfinite(effective_cell_size) &&
         effective_cell_size > 0.0f && std::isfinite(settings.density) &&
         settings.density > 0.0f && std::isfinite(settings.cfl_number) &&
         settings.cfl_number > 0.0f && std::isfinite(settings.pressure_tolerance) &&
         settings.pressure_tolerance > 0.0f && std::isfinite(settings.viscosity) &&
         settings.viscosity >= 0.0f && std::isfinite(settings.viscosity_tolerance) &&
         settings.viscosity_tolerance > 0.0f && std::isfinite(settings.boundary_padding) &&
         settings.domain_max.x > settings.domain_min.x &&
         settings.domain_max.y > settings.domain_min.y &&
         settings.domain_max.z > settings.domain_min.z;
}

/**
 * Apply universal `MultiPhysicsForce` bundles (broadcast by the Multi-Physics Solver as nested
 * `multi_physics_force_N` bundles; keys `mode`, `strength`, `vector`, ...) onto uniform FLIP
 * settings. Gravity replaces/adds to the base acceleration, Wind adds a directional acceleration,
 * Drag adds linear damping and Turbulence adds vorticity confinement (organic swirl). Spatial
 * Vortex/Radial fields are applied by domains that sample per-element positions (Vellum, Pyro).
 */
static void apply_multi_physics_forces(const Bundle *world,
                                       const bool has_flip_force_nodes,
                                       geometry::FlipSolverSettings &s)
{
  if (world == nullptr) {
    return;
  }
  float3 gravity_sum(0.0f);
  bool has_gravity_force = false;
  float3 wind_accel(0.0f);
  float extra_drag = 0.0f;
  float extra_vort = 0.0f;

  auto read_force = [&](const Bundle &b) {
    const std::optional<StringRef> bt = b.type();
    if (!bt.has_value() || *bt != "MultiPhysicsForce") {
      return;
    }
    const int mode = flip_world::bundle_get_val<int>(b, "mode", 0);
    const float strength = flip_world::bundle_get_val<float>(b, "strength", 1.0f);
    const float3 vec = flip_world::bundle_get_val<float3>(
        b, "vector", float3(0.0f, 0.0f, -9.81f));
    if (!std::isfinite(strength) || !flip_node_common::finite_float3(vec)) {
      return;
    }
    switch (mode) {
      case 0: /* Gravity */
        gravity_sum += vec * strength;
        has_gravity_force = true;
        break;
      case 1: /* Wind */
        wind_accel += vec * strength * 0.5f;
        break;
      case 2: /* Drag */
        extra_drag += std::max(0.0f, strength);
        break;
      case 3: /* Turbulence */
        extra_vort += 0.1f * std::max(0.0f, strength);
        break;
      default:
        break;
    }
  };

  if (world->type().has_value()) {
    read_force(*world);
  }
  foreach_nested_bundle_item(
      *world, [&](const Span<BundleKey> /*path*/, const BundleItemValue &value) {
        if (const BundlePtr *child_ptr = value.as_pointer<BundlePtr>()) {
          if (*child_ptr) {
            read_force(**child_ptr);
          }
        }
      });

  if (has_gravity_force) {
    s.gravity = has_flip_force_nodes ? (s.gravity + gravity_sum) : gravity_sum;
  }
  s.gravity += wind_accel;
  s.drag += extra_drag;
  s.vorticity_confinement += extra_vort;
  s.enable_vorticity = (s.export_internal_attributes || s.vorticity_confinement > 0.0f);
}

static geometry::FlipSolverSettings extract_settings(
    GeoNodeExecParams &params,
    const flip_world::FlipWorldExtracted &world_ext,
    const flip_world::FlipDomainStepOptions &opts,
    float &r_delta_time)
{
  geometry::FlipSolverSettings s;

  /* Unplugged modular defaults: zero cost when optional feature nodes are omitted. */
  s.reseeding = false;
  s.enable_particle_separation = false;
  s.detect_droplets = false;
  s.enable_narrow_band = false;
  s.viscosity = 0.0f;
  s.surface_tension = 0.0f;
  s.wall_separation = true;
  s.warm_start_pressure = true;
  s.auto_extrapolate_cfl = true;
  s.extrapolation_layers = 3;
  s.enable_id = true;

  /* Domain & Resolution from World Domain bundle (or sensible defaults). */
  if (world_ext.domain.present) {
    flip_world::resolve_domain_bounds(world_ext.domain, s.domain_min, s.domain_max);
    s.closed_bounds_mask = world_ext.domain.closed_walls;
    s.implicit_box_domain = true;
    s.resolution_mode = geometry::FlipResolutionMode::ParticleRelative;
    s.particle_spacing = world_ext.domain.particle_separation;
    s.grid_scale = world_ext.domain.grid_scale;
    s.kill_outside_domain = world_ext.domain.kill_outside;
  }
  else {
    s.domain_min = float3(-1.0f, -1.0f, 0.0f);
    s.domain_max = float3(1.0f, 1.0f, 2.0f);
    s.closed_bounds_mask = geometry::FLIP_BOUND_ALL_CLOSED;
    s.implicit_box_domain = true;
    s.resolution_mode = geometry::FlipResolutionMode::ParticleRelative;
    s.particle_spacing = 0.03f;
    s.grid_scale = 2.0f;
    s.kill_outside_domain = true;
  }
  s.dynamic_resize = true;
  {
    const float eff_dp = std::max(s.effective_particle_spacing(), 1.0e-5f);
    const float eff_dx = std::max(s.effective_cell_size(), 1.0e-5f);
    const float3 dom_ext = math::max(s.domain_max - s.domain_min, float3(1.0e-5f));
    const float min_ext = std::min({dom_ext.x, dom_ext.y, dom_ext.z});
    /* Keep wall padding strictly smaller than a fraction of one voxel and the thinnest domain
     * slab so small Particle Separation or thin 2D domains never leave an empty p=0 air layer
     * behind closed walls. */
    s.boundary_padding = std::min({0.25f * eff_dp, 0.15f * eff_dx, 0.15f * min_ext});
  }

  /* Core solver parameters from FlipDomainStepOptions. */
  r_delta_time = std::max(0.0f, opts.delta_time);
  s.time_scale = std::max(0.0f, opts.time_scale);
  s.velocity_transfer = opts.velocity_transfer;
  s.transfer_kernel = geometry::FlipTransferKernel::QuadraticBSpline;
  s.flip_ratio = std::clamp(opts.flip_ratio, 0.0f, 1.0f);
  s.min_substeps = std::clamp(opts.min_substeps, 1, 64);
  s.max_substeps = std::clamp(opts.max_substeps, s.min_substeps, 64);
  s.adaptive_substeps = (s.max_substeps > s.min_substeps);
  s.cfl_number = std::clamp(opts.cfl_number, 0.05f, 10.0f);
  s.particle_cfl = std::max(0.5f, s.cfl_number * 0.75f);

  s.pressure_max_iterations = std::clamp(opts.pressure_iterations, 1, 2000);
  s.pressure_tolerance = 1.0e-4f;
  s.use_multigrid_preconditioner = true;

  s.use_gpu = true;
  s.use_persistent_cache = true;
  s.export_internal_attributes = false;
  s.output_pressure_vdb = false;

  /* Forces: no built-in gravity; accumulate only explicitly connected force nodes. */
  s.gravity = float3(0.0f);
  s.drag = 0.0f;
  s.vorticity_confinement = 0.0f;
  for (const flip_world::FlipForceData &f : world_ext.forces) {
    if (!f.enable) {
      continue;
    }
    if (f.mode == 0) {
      s.gravity += f.gravity;
      s.drag += std::max(0.0f, f.drag);
      s.vorticity_confinement += std::max(0.0f, f.vorticity_confinement);
    }
  }
  s.enable_vorticity = (s.export_internal_attributes || s.vorticity_confinement > 0.0f);

  /* Optional Viscosity bundle. */
  if (world_ext.viscosity.present && world_ext.viscosity.enable) {
    if (world_ext.viscosity.has_viscosity && world_ext.viscosity.viscosity.is_single()) {
      bke::SocketValueVariant visc_copy = world_ext.viscosity.viscosity;
      s.viscosity = std::max(0.0f, visc_copy.ensure_type<float>());
      s.varying_viscosity = false;
    }
    else if (world_ext.viscosity.has_viscosity && world_ext.viscosity.viscosity.is_field()) {
      s.viscosity = 1.0f;
      s.varying_viscosity = true;
    }
    s.enable_slip = (world_ext.viscosity.wall_slip > 1.0e-5f);
    s.slip_scale = std::clamp(world_ext.viscosity.wall_slip, 0.0f, 1.0f);
    s.viscosity_max_iterations = std::max(1, world_ext.viscosity.max_iterations);
    s.viscosity_tolerance = std::max(1.0e-9f, world_ext.viscosity.tolerance);
    s.pre_project_viscosity = world_ext.viscosity.pre_project;
  }

  /* Optional Surface Tension bundle. */
  if (world_ext.surface_tension.present && world_ext.surface_tension.enable) {
    s.surface_tension = std::max(0.0f, world_ext.surface_tension.surface_tension);
    s.curvature_blur = (world_ext.surface_tension.curvature_blur > 0.0f);
    s.curvature_blur_radius = std::max(0.5f, world_ext.surface_tension.blur_radius);
  }

  /* Optional Particle Control bundle. */
  if (world_ext.particle_control.present) {
    s.reseeding = world_ext.particle_control.enable_reseeding;
    s.min_particles_per_cell = std::max(1, world_ext.particle_control.min_particles_per_cell);
    s.target_particles_per_cell = std::max(
        s.min_particles_per_cell, world_ext.particle_control.target_particles_per_cell);
    s.max_particles_per_cell = std::max(
        s.target_particles_per_cell, world_ext.particle_control.max_particles_per_cell);
    s.enable_particle_separation = world_ext.particle_control.enable_separation;
    s.separation_amount = std::clamp(
        world_ext.particle_control.separation_strength, 0.0f, 2.0f);
    s.detect_droplets = world_ext.particle_control.detect_droplets;
    s.enable_narrow_band = world_ext.particle_control.enable_narrow_band;
    s.narrow_band_width = std::clamp(
        world_ext.particle_control.narrow_band_width, 0.5f, 16.0f);
    s.output_surface_vdb = s.enable_narrow_band;
    s.output_velocity_vdb = s.enable_narrow_band;
  }

  for (const flip_world::FlipSourceData &src : world_ext.sources) {
    if (src.override_density) {
      s.varying_density = true;
    }
    if ((src.override_viscosity || src.viscosity > 1.0e-7f) && src.viscosity > 1.0e-7f) {
      s.varying_viscosity = true;
      s.viscosity = std::max(s.viscosity, src.viscosity);
    }
  }

  /* Persistent solver instance cache key & current depsgraph frame for VRAM persistence. */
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

  return s;
}

struct DownstreamCpuNeeds {
  bool need_cpu_pointcloud = true;
  bool need_cpu_volume = false;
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

static bool flip_surface_node_is_gpu_compatible(const bNode &surf_node)
{
  if (surf_node.is_muted()) {
    return false;
  }
  const bNodeSocket *s_filt = surf_node.input_by_identifier("Filtering"_ustr);
  const bNodeSocket *s_mode = surf_node.input_by_identifier("Output Mode"_ustr);
  const bNodeSocket *s_adapt = surf_node.input_by_identifier("Adaptivity"_ustr);

  /* `FLIP Surface` always executes its CUDA GPU Surface Nets path when Filtering is disabled,
   * Output Mode is SurfaceMesh, and Adaptivity is 0 (`node_geo_flip_surface.cc` simplified UI
   * always disables filtering and outputs SurfaceMesh, so missing legacy sockets are GPU-ready). */
  if (const bNodeSocket *s_gpu = surf_node.input_by_identifier("Use GPU"_ustr)) {
    if (s_gpu->is_directly_linked() ||
        s_gpu->default_value_typed<bNodeSocketValueBoolean>()->value == 0)
    {
      return false;
    }
  }
  if (s_filt != nullptr &&
      (s_filt->is_directly_linked() ||
       s_filt->default_value_typed<bNodeSocketValueBoolean>()->value != 0))
  {
    return false;
  }
  if (s_mode != nullptr &&
      (s_mode->is_directly_linked() ||
       s_mode->default_value_typed<bNodeSocketValueMenu>()->value !=
           int(geometry::FlipSurfaceOutputMode::SurfaceMesh)))
  {
    return false;
  }
  if (s_adapt != nullptr &&
      (s_adapt->is_directly_linked() ||
       s_adapt->default_value_typed<bNodeSocketValueFloat>()->value > 1.0e-5f))
  {
    return false;
  }
  return true;
}

static DownstreamCpuNeeds analyze_downstream_requirements(const GeoNodeExecParams &params,
                                                          const geometry::FlipSolverSettings &s)
{
  DownstreamCpuNeeds res;
  res.need_cpu_pointcloud = false;
  res.need_cpu_volume = s.output_pressure_vdb;

  if (!s.use_gpu) {
    res.need_cpu_pointcloud = true;
    res.need_cpu_volume =
        s.output_pressure_vdb || s.enable_narrow_band || s.output_surface_vdb ||
        s.output_velocity_vdb;
    return res;
  }

  if (has_active_modifier_bake(params) ||
      (G.background && std::getenv("BLENDER_ALLOW_BG_GPU_PROXY") == nullptr))
  {
    res.need_cpu_pointcloud = true;
    res.need_cpu_volume =
        s.output_pressure_vdb || s.enable_narrow_band || s.output_surface_vdb ||
        s.output_velocity_vdb;
    return res;
  }

  const bNode &solver_node = params.node();
  if (solver_node.type_legacy != GEO_NODE_FLIP_SOLVER) {
    /* Always output a standard Geometry Nodes PointCloud by default so particles are directly
     * visible in the 3D Viewport, Spreadsheet, and usable by any downstream node without needing
     * a Viewer node (GPU-resident handle is still preserved for zero-upload next-frame stepping). */
    const bool use_gpu_proxy = (std::getenv("BLENDER_FLIP_USE_GPU_PROXY") != nullptr) &&
                               (std::getenv("BLENDER_FLIP_FORCE_CPU_OUTPUT") == nullptr) &&
                               (std::getenv("BLENDER_FLIP_DISABLE_DIRECT_VIEWPORT") == nullptr);
    res.need_cpu_pointcloud = !use_gpu_proxy;
    res.need_cpu_volume = s.output_pressure_vdb;
    return res;
  }
  const bNodeTree &ntree = solver_node.owner_tree();
  if (!bke::node_tree_runtime::topology_cache_is_available(ntree)) {
    res.need_cpu_pointcloud = true;
    res.need_cpu_volume = true;
    return res;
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

  const Span<const bNode *> sim_inputs = ntree.nodes_by_type("GeometryNodeSimulationInput"_ustr);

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
          res.need_cpu_volume = true;
        }
        continue;
      }
      if (dst.is_reroute()) {
        if (!dst.output_sockets().is_empty()) {
          enqueue(&dst.output_socket(0), cur.is_world);
        }
        continue;
      }
      if (ELEM(dst.type_legacy, GEO_NODE_SWITCH, GEO_NODE_MENU_SWITCH)) {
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
      if (dst.type_legacy == GEO_NODE_FLIP_EXTRACT_FLUID) {
        if (cur.is_world && in_sock->index() == 0) {
          enqueue(dst.output_by_identifier("Fluid"_ustr), false);
        }
        continue;
      }
      if (dst.is_type("GeometryNodeMultiPhysicsExtract"_ustr)) {
        if (cur.is_world && in_sock->index() == 0) {
          enqueue(dst.output_by_identifier("Geometry"_ustr), false);
        }
        continue;
      }
      if (!cur.is_world && dst.is_type("GeometryNodeGetGeometryComponent"_ustr) &&
          in_sock->index() == 0)
      {
        enqueue(dst.output_by_identifier("Geometry"_ustr), false);
        enqueue(dst.output_by_identifier("Component"_ustr), false);
        continue;
      }
      if (!cur.is_world && dst.type_legacy == GEO_NODE_SEPARATE_COMPONENTS &&
          in_sock->index() == 0)
      {
        enqueue(dst.output_by_identifier("Point Cloud"_ustr), false);
        enqueue(dst.output_by_identifier("Volume"_ustr), false);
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
      if (!cur.is_world && dst.type_legacy == GEO_NODE_SET_POSITION && in_sock->index() == 0) {
        const bNodeSocket *sel_s = dst.input_by_identifier("Selection"_ustr);
        const bNodeSocket *pos_s = dst.input_by_identifier("Position"_ustr);
        const bNodeSocket *off_s = dst.input_by_identifier("Offset"_ustr);
        if ((sel_s == nullptr || !sel_s->is_logically_linked()) &&
            (pos_s == nullptr || !pos_s->is_logically_linked()) &&
            (off_s == nullptr || !off_s->is_logically_linked()))
        {
          if (!dst.output_sockets().is_empty()) {
            enqueue(&dst.output_socket(0), false);
          }
          continue;
        }
      }
      if (dst.type_legacy == GEO_NODE_FLIP_SURFACE) {
        if (flip_surface_node_is_gpu_compatible(dst)) {
          continue;
        }
        res.need_cpu_pointcloud = true;
        res.need_cpu_volume = true;
        continue;
      }
      if (dst.is_group_output()) {
        /* Always materialize a standard Geometry Nodes PointCloud at Group Output by default so
         * particles are directly visible in the 3D Viewport, Spreadsheet, and usable anywhere
         * without requiring a Viewer node. Set BLENDER_FLIP_USE_GPU_PROXY=1 to opt into the
         * 0-point GPU-only proxy path. */
        const bool use_gpu_proxy = (std::getenv("BLENDER_FLIP_USE_GPU_PROXY") != nullptr) &&
                                   (std::getenv("BLENDER_FLIP_FORCE_CPU_OUTPUT") == nullptr) &&
                                   (std::getenv("BLENDER_FLIP_DISABLE_DIRECT_VIEWPORT") == nullptr);
        if (cur.is_world || !use_gpu_proxy) {
          res.need_cpu_pointcloud = true;
        }
        if (cur.is_world && s.enable_narrow_band) {
          res.need_cpu_volume = true;
        }
        continue;
      }
      if (dst.type_legacy == GEO_NODE_VIEWER) {
        res.need_cpu_pointcloud = true;
        if (cur.is_world && s.enable_narrow_band) {
          res.need_cpu_volume = true;
        }
        continue;
      }
      res.need_cpu_pointcloud = true;
      res.need_cpu_volume = true;
    }
  }

  return res;
}

static geometry::FlipParticleData extract_particles(
    const PointCloud *pointcloud,
    const geometry::FlipSolverSettings &settings,
    const flip_node_common::FlipStateMetadata &state)
{
  geometry::FlipParticleData p;
  p.next_id = state.next_id;
  p.sim_frame = state.sim_frame;
  p.rest_ratio = state.rest_ratio;
  p.rest2_ratio = state.rest2_ratio;
  p.initialized = state.initialized;

  if (pointcloud == nullptr || pointcloud->totpoint == 0) {
    return p;
  }

  const int n = pointcloud->totpoint;
  p.positions.extend(pointcloud->positions());
  p.velocities.resize(n, float3(0.0f));
  p.ids.resize(n);
  p.source_indices.resize(n);

  const bke::AttributeAccessor attrs = pointcloud->attributes();

  if (auto r = flip_node_common::lookup_point_attr_dual<float3>(
          attrs, geometry::flip_names::attr_velocity, geometry::flip_names::attr_velocity_houdini))
  {
    r.varray.materialize(p.velocities.as_mutable_span());
  }

  const auto id_r = attrs.lookup<int>(geometry::flip_names::attr_id, bke::AttrDomain::Point);
  int64_t max_seen_id = p.next_id;
  if (id_r) {
    VArraySpan<int> id_span(id_r.varray);
    max_seen_id = threading::parallel_reduce(
        IndexRange(n),
        16384,
        p.next_id,
        [&](const IndexRange r, int64_t local_max) {
          for (const int i : r) {
            const int64_t pid = int64_t(id_span[i]);
            p.ids[i] = pid;
            p.source_indices[i] = i;
            if (pid + 1 > local_max) {
              local_max = pid + 1;
            }
          }
          return local_max;
        },
        [](const int64_t a, const int64_t b) { return std::max(a, b); });
  }
  else {
    threading::parallel_for(IndexRange(n), 32768, [&](const IndexRange r) {
      for (const int i : r) {
        p.ids[i] = int64_t(i);
        p.source_indices[i] = i;
      }
    });
    max_seen_id = std::max(max_seen_id, int64_t(n));
  }
  p.next_id = max_seen_id;

  const bool have_apic_attrs = attrs.contains(geometry::flip_names::attr_apic_cx) ||
                               attrs.contains(geometry::flip_names::attr_apic_lx_houdini);
  if (have_apic_attrs ||
      ((!state.initialized || !settings.use_gpu) &&
       settings.velocity_transfer == geometry::FlipVelocityTransfer::APIC))
  {
    p.apic_cx.resize(n, float3(0.0f));
    p.apic_cy.resize(n, float3(0.0f));
    p.apic_cz.resize(n, float3(0.0f));
    if (auto r = flip_node_common::lookup_point_attr_dual<float3>(
            attrs,
            geometry::flip_names::attr_apic_cx,
            geometry::flip_names::attr_apic_lx_houdini))
    {
      r.varray.materialize(p.apic_cx.as_mutable_span());
    }
    if (auto r = flip_node_common::lookup_point_attr_dual<float3>(
            attrs,
            geometry::flip_names::attr_apic_cy,
            geometry::flip_names::attr_apic_ly_houdini))
    {
      r.varray.materialize(p.apic_cy.as_mutable_span());
    }
    if (auto r = flip_node_common::lookup_point_attr_dual<float3>(
            attrs,
            geometry::flip_names::attr_apic_cz,
            geometry::flip_names::attr_apic_lz_houdini))
    {
      r.varray.materialize(p.apic_cz.as_mutable_span());
    }
  }

  const float default_rp = 0.5f * settings.effective_particle_spacing() *
                           settings.particle_radius_scale;
  if (auto r = flip_node_common::lookup_point_attr_dual<float>(
          attrs, geometry::flip_names::attr_radius, geometry::flip_names::attr_pscale_houdini))
  {
    p.radii.resize(n, default_rp);
    r.varray.materialize(p.radii.as_mutable_span());
  }

  if (settings.enable_age || settings.reap_expired_particles ||
      attrs.contains(geometry::flip_names::attr_age))
  {
    p.ages.resize(n, 0.0f);
    if (auto r = attrs.lookup<float>(geometry::flip_names::attr_age, bke::AttrDomain::Point)) {
      r.varray.materialize(p.ages.as_mutable_span());
    }
  }
  if (settings.reap_expired_particles || attrs.contains(geometry::flip_names::attr_life)) {
    p.lives.resize(n, 100.0f);
    if (auto r = attrs.lookup<float>(geometry::flip_names::attr_life, bke::AttrDomain::Point)) {
      r.varray.materialize(p.lives.as_mutable_span());
    }
  }
  if (settings.enable_vorticity || attrs.contains(geometry::flip_names::attr_vorticity)) {
    p.vorticities.resize(n, 0.0f);
    if (auto r = attrs.lookup<float>(geometry::flip_names::attr_vorticity, bke::AttrDomain::Point))
    {
      r.varray.materialize(p.vorticities.as_mutable_span());
    }
  }
  if (settings.varying_viscosity || attrs.contains(geometry::flip_names::attr_viscosity)) {
    p.viscosities.resize(n, settings.viscosity);
    if (auto r = attrs.lookup<float>(geometry::flip_names::attr_viscosity, bke::AttrDomain::Point))
    {
      r.varray.materialize(p.viscosities.as_mutable_span());
    }
  }
  if (settings.varying_density || attrs.contains(geometry::flip_names::attr_density) ||
      attrs.contains(geometry::flip_names::attr_massdensity_houdini))
  {
    p.densities.resize(n, settings.density);
    if (auto r = flip_node_common::lookup_point_attr_dual<float>(
            attrs,
            geometry::flip_names::attr_density,
            geometry::flip_names::attr_massdensity_houdini))
    {
      r.varray.materialize(p.densities.as_mutable_span());
    }
  }
  if (auto r = attrs.lookup<float>(geometry::flip_names::attr_divergence, bke::AttrDomain::Point))
  {
    p.divergences.resize(n, 0.0f);
    r.varray.materialize(p.divergences.as_mutable_span());
  }
  if (settings.detect_droplets || attrs.contains(geometry::flip_names::attr_droplet)) {
    p.droplets.resize(n, 0.0f);
    if (auto r = attrs.lookup<float>(geometry::flip_names::attr_droplet, bke::AttrDomain::Point)) {
      r.varray.materialize(p.droplets.as_mutable_span());
    }
  }
  if (auto r = attrs.lookup<float>(geometry::flip_names::attr_ballistic, bke::AttrDomain::Point)) {
    p.ballistics.resize(n, 0.0f);
    r.varray.materialize(p.ballistics.as_mutable_span());
  }
  if (settings.enable_rest || attrs.contains(geometry::flip_names::attr_rest)) {
    p.rest.resize(n);
    if (auto r = attrs.lookup<float3>(geometry::flip_names::attr_rest, bke::AttrDomain::Point)) {
      r.varray.materialize(p.rest.as_mutable_span());
    }
    else {
      p.rest.as_mutable_span().copy_from(p.positions.as_span());
    }
    if (settings.dual_rest || attrs.contains(geometry::flip_names::attr_rest2)) {
      p.rest2.resize(n);
      if (auto r = attrs.lookup<float3>(geometry::flip_names::attr_rest2, bke::AttrDomain::Point))
      {
        r.varray.materialize(p.rest2.as_mutable_span());
      }
      else {
        p.rest2.as_mutable_span().copy_from(p.positions.as_span());
      }
    }
  }

  return p;
}

template<typename T>
static void write_optional_channel(bke::MutableAttributeAccessor &attrs,
                                   const StringRef name,
                                   const Span<T> values)
{
  if (values.is_empty()) {
    return;
  }
  if (values.size() >= 32768) {
    if (auto w = attrs.lookup_or_add_for_write_span<T>(name, bke::AttrDomain::Point)) {
      if (w.span.size() == values.size()) {
        T *dst_ptr = w.span.data();
        const T *src_ptr = values.data();
        threading::parallel_for(values.index_range(), 32768, [&](const IndexRange r) {
          std::memcpy(dst_ptr + r.start(), src_ptr + r.start(), size_t(r.size()) * sizeof(T));
        });
      }
      w.finish();
    }
    return;
  }
  if (auto w = attrs.lookup_or_add_for_write_span<T>(name, bke::AttrDomain::Point)) {
    if (w.span.size() == values.size()) {
      w.span.copy_from(values);
    }
    w.finish();
  }
}

static PointCloud *build_output_pointcloud(const PointCloud *source,
                                           const geometry::FlipParticleData &particles,
                                           const geometry::FlipSolverSettings &settings)
{
  const int out_count = int(particles.positions.size());
  const PointCloudType pc_type = (source != nullptr) ? source->type : PointCloudType::Points;
  PointCloud *output = BKE_pointcloud_new_nomain(pc_type, out_count);
  if (out_count == 0) {
    return output;
  }

  if (source != nullptr && source->totpoint > 0 && particles.source_indices.size() == out_count) {
    const bke::AttributeFilter skip_filter = bke::attribute_filter_from_skip_ref(
        {geometry::flip_names::attr_position,
         geometry::flip_names::attr_velocity,
         geometry::flip_names::attr_id,
         geometry::flip_names::attr_apic_cx,
         geometry::flip_names::attr_apic_cy,
         geometry::flip_names::attr_apic_cz,
         geometry::flip_names::attr_radius,
         geometry::flip_names::attr_age,
         geometry::flip_names::attr_life,
         geometry::flip_names::attr_vorticity,
         geometry::flip_names::attr_viscosity,
         geometry::flip_names::attr_density,
         geometry::flip_names::attr_droplet,
         geometry::flip_names::attr_underresolved,
         geometry::flip_names::attr_rest,
         geometry::flip_names::attr_rest2});
    bool has_extra_src_attrs = false;
    source->attributes().foreach_attribute([&](const bke::AttributeIter &iter) {
      if (iter.domain == bke::AttrDomain::Point && !skip_filter.allow_skip(iter.name)) {
        has_extra_src_attrs = true;
        iter.stop();
      }
    });
    if (has_extra_src_attrs) {
      Array<int> safe_indices(out_count);
      const int max_src = source->totpoint;
      threading::parallel_for(IndexRange(out_count), 8192, [&](const IndexRange r) {
        for (const int i : r) {
          const int si = particles.source_indices[i];
          safe_indices[i] = (si >= 0 && si < max_src) ? si : 0;
        }
      });
      bke::gather_attributes(source->attributes(),
                             bke::AttrDomain::Point,
                             bke::AttrDomain::Point,
                             skip_filter,
                             safe_indices.as_span(),
                             output->attributes_for_write());
    }
  }

  if (out_count >= 32768) {
    float3 *pos_dst = output->positions_for_write().data();
    const float3 *pos_src = particles.positions.data();
    threading::parallel_for(IndexRange(out_count), 32768, [&](const IndexRange r) {
      std::memcpy(pos_dst + r.start(), pos_src + r.start(), size_t(r.size()) * sizeof(float3));
    });
  }
  else {
    output->positions_for_write().copy_from(particles.positions.as_span());
  }
  output->tag_positions_changed();

  bke::MutableAttributeAccessor dst = output->attributes_for_write();

  write_optional_channel<float3>(
      dst, geometry::flip_names::attr_velocity, particles.velocities.as_span());

  if (settings.enable_id || !particles.ids.is_empty()) {
    if (auto id_w = dst.lookup_or_add_for_write_span<int>(geometry::flip_names::attr_id,
                                                          bke::AttrDomain::Point))
    {
      const int64_t n_ids = particles.ids.size();
      threading::parallel_for(IndexRange(out_count), 8192, [&](const IndexRange r) {
        for (const int i : r) {
          const int64_t val = (i < n_ids) ? particles.ids[i] : int64_t(i);
          id_w.span[i] = int(std::clamp<int64_t>(
              val, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
        }
      });
      id_w.finish();
    }
  }

  if (particles.radii.size() == out_count) {
    write_optional_channel<float>(
        dst, geometry::flip_names::attr_radius, particles.radii.as_span());
  }
  else {
    const float default_rad =
        0.5f * settings.effective_particle_spacing() * settings.particle_radius_scale;
    dst.add_override(geometry::flip_names::attr_radius,
                     bke::AttrDomain::Point,
                     bke::AttrType::Float,
                     bke::AttributeInitValue(default_rad));
  }

  if (particles.apic_cx.size() == out_count && particles.apic_cy.size() == out_count &&
      particles.apic_cz.size() == out_count)
  {
    write_optional_channel<float3>(
        dst, geometry::flip_names::attr_apic_cx, particles.apic_cx.as_span());
    write_optional_channel<float3>(
        dst, geometry::flip_names::attr_apic_cy, particles.apic_cy.as_span());
    write_optional_channel<float3>(
        dst, geometry::flip_names::attr_apic_cz, particles.apic_cz.as_span());
  }

  if (particles.ages.size() == out_count) {
    write_optional_channel<float>(dst, geometry::flip_names::attr_age, particles.ages.as_span());
  }
  if (particles.lives.size() == out_count) {
    write_optional_channel<float>(dst, geometry::flip_names::attr_life, particles.lives.as_span());
  }
  if (particles.vorticities.size() == out_count) {
    write_optional_channel<float>(
        dst, geometry::flip_names::attr_vorticity, particles.vorticities.as_span());
  }
  if (particles.viscosities.size() == out_count) {
    write_optional_channel<float>(
        dst, geometry::flip_names::attr_viscosity, particles.viscosities.as_span());
  }
  if (particles.densities.size() == out_count) {
    write_optional_channel<float>(
        dst, geometry::flip_names::attr_density, particles.densities.as_span());
  }
  if (particles.droplets.size() == out_count) {
    write_optional_channel<float>(
        dst, geometry::flip_names::attr_droplet, particles.droplets.as_span());
  }
  if (particles.underresolved.size() == out_count) {
    write_optional_channel<float>(
        dst, geometry::flip_names::attr_underresolved, particles.underresolved.as_span());
  }
  if (particles.rest.size() == out_count) {
    write_optional_channel<float3>(dst, geometry::flip_names::attr_rest, particles.rest.as_span());
  }
  if (particles.rest2.size() == out_count) {
    write_optional_channel<float3>(
        dst, geometry::flip_names::attr_rest2, particles.rest2.as_span());
  }

  return output;
}

static Volume *build_boundary_volume_from_emitters(const bke::GeometrySet &emitters_geo,
                                                   const geometry::FlipSolverSettings &settings,
                                                   std::string &r_error,
                                                   Volume *existing_vol = nullptr)
{
  if (!emitters_geo.has_mesh()) {
    return existing_vol;
  }
  const Mesh *mesh = emitters_geo.get_mesh();
  if (mesh == nullptr || mesh->faces_num == 0) {
    return existing_vol;
  }

  const float voxel_size = std::max(1.0e-4f, settings.effective_cell_size());
  const bke::AttributeAccessor attrs = mesh->attributes();
  const auto group_r = attrs.lookup<int>(".flip_bnd_group", bke::AttrDomain::Face);

  auto read_params_at_face = [&](const int face_idx) {
    geometry::FlipBoundaryParams bp;
    bp.enable = true;
    bp.voxel_size = voxel_size;
    bp.density = settings.density;
    bp.gravity = settings.gravity;
    bp.role = geometry::FlipBoundaryRole::Source;
    bp.boundary_type = geometry::FlipBoundaryConditionType::Velocity;

    if (auto r = attrs.lookup<int>(".flip_bnd_role", bke::AttrDomain::Face)) {
      bp.role = geometry::FlipBoundaryRole(r.varray[face_idx]);
    }
    if (auto r = attrs.lookup<int>(".flip_bnd_type", bke::AttrDomain::Face)) {
      bp.boundary_type = geometry::FlipBoundaryConditionType(r.varray[face_idx]);
    }
    if (auto r = attrs.lookup<float3>(".flip_bnd_vel", bke::AttrDomain::Face)) {
      bp.velocity = r.varray[face_idx];
    }
    if (auto r = attrs.lookup<bool>(".flip_bnd_inherit_vel", bke::AttrDomain::Face)) {
      bp.inherit_geometry_velocity = r.varray[face_idx];
    }
    if (auto r = attrs.lookup<float>(".flip_bnd_vel_scale", bke::AttrDomain::Face)) {
      bp.geometry_velocity_scale = r.varray[face_idx];
    }
    if (auto r = attrs.lookup<float>(".flip_bnd_normal_vel", bke::AttrDomain::Face)) {
      bp.normal_velocity = r.varray[face_idx];
    }
    if (auto r = attrs.lookup<int>(".flip_bnd_p_mode", bke::AttrDomain::Face)) {
      bp.pressure_mode = geometry::FlipPressureBoundaryMode(r.varray[face_idx]);
    }
    if (auto r = attrs.lookup<float>(".flip_bnd_pressure", bke::AttrDomain::Face)) {
      bp.pressure = r.varray[face_idx];
    }
    if (auto r = attrs.lookup<float3>(".flip_bnd_wl_origin", bke::AttrDomain::Face)) {
      bp.waterline_origin = r.varray[face_idx];
    }
    if (auto r = attrs.lookup<float>(".flip_bnd_wl_offset", bke::AttrDomain::Face)) {
      bp.waterline_offset = r.varray[face_idx];
    }
    if (auto r = attrs.lookup<float>(".flip_bnd_density", bke::AttrDomain::Face)) {
      bp.density = std::max(1.0e-3f, r.varray[face_idx]);
    }
    if (auto r = attrs.lookup<float3>(".flip_bnd_gravity", bke::AttrDomain::Face)) {
      bp.gravity = r.varray[face_idx];
    }
    if (auto r = attrs.lookup<float>(".flip_bnd_p_band", bke::AttrDomain::Face)) {
      bp.pressure_band = std::clamp(r.varray[face_idx], 0.5f, 8.0f);
    }
    return bp;
  };

  Volume *vol = (existing_vol != nullptr) ? existing_vol :
                                            BKE_id_new_nomain<Volume>("FLIP Emitters Volume");

  if (!group_r) {
    const geometry::FlipBoundaryParams bp = read_params_at_face(0);
    if (!geometry::flip_merge_boundary_volumes(bp, emitters_geo, *vol, r_error)) {
      if (existing_vol == nullptr) {
        BKE_id_free(nullptr, vol);
      }
      return existing_vol;
    }
    return vol;
  }

  Vector<int> unique_groups;
  Vector<int> rep_face;
  Set<int> seen_groups;
  for (int f = 0; f < mesh->faces_num; ++f) {
    const int g = group_r.varray[f];
    if (seen_groups.add(g)) {
      unique_groups.append(g);
      rep_face.append(f);
    }
  }

  if (unique_groups.size() <= 1) {
    const geometry::FlipBoundaryParams bp = read_params_at_face(0);
    if (!geometry::flip_merge_boundary_volumes(bp, emitters_geo, *vol, r_error)) {
      if (existing_vol == nullptr) {
        BKE_id_free(nullptr, vol);
      }
      return existing_vol;
    }
    return vol;
  }

  Array<bool> face_sel(mesh->faces_num);
  for (int gi = 0; gi < unique_groups.size(); ++gi) {
    const int target_g = unique_groups[gi];
    for (int f = 0; f < mesh->faces_num; ++f) {
      face_sel[f] = (group_r.varray[f] == target_g);
    }
    std::optional<Mesh *> sub_mesh_opt = geometry::mesh_copy_selection(
        *mesh, VArray<bool>::from_span(face_sel.as_span()), bke::AttrDomain::Face);
    if (!sub_mesh_opt || *sub_mesh_opt == nullptr) {
      continue;
    }
    bke::GeometrySet sub_geo = bke::GeometrySet::from_mesh(*sub_mesh_opt);
    const geometry::FlipBoundaryParams bp = read_params_at_face(rep_face[gi]);
    std::string group_err;
    if (!geometry::flip_merge_boundary_volumes(bp, sub_geo, *vol, group_err) && r_error.empty()) {
      r_error = group_err;
    }
  }

  if (BKE_volume_num_grids(vol) == 0) {
    if (existing_vol == nullptr) {
      BKE_id_free(nullptr, vol);
    }
    return existing_vol;
  }
  return vol;
}

static void report_warnings(GeoNodeExecParams &params,
                            const geometry::FlipSolverStats &stats,
                            const int step_index)
{
  if (stats.particle_undersampled) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("FLIP grid is undersampled. Increase particle density or increase the cell size"));
  }
  if (stats.cfl_clamped) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("Maximum FLIP substeps reached before satisfying the CFL condition"));
  }
  if (stats.collider_cfl_clamped) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("Maximum FLIP substeps reached before satisfying the collider CFL condition"));
  }
  if (stats.collider_previous_missing && step_index > 1) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("Previous collider geometry is missing; using a static collider for this step"));
  }
  if (stats.collider_topology_mismatch) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("Collider topology does not match the previous geometry; using a static collider"));
  }
  if (stats.collider_velocity_missing) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("Collider velocity attribute is missing; using a static collider"));
  }
  if (stats.collider_velocity_invalid_type) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_(
            "Collider velocity must be a point-domain vector attribute; using a static collider"));
  }
  if (stats.collider_thickness_large) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("Collider thickness is large compared with the FLIP grid cell size"));
  }
  if (!stats.pressure_converged) {
    params.error_message_add(NodeWarningType::Warning,
                             TIP_("Pressure solve did not converge. Increase the maximum "
                                  "iterations or reduce the time step"));
  }
  if (!stats.viscosity_converged) {
    params.error_message_add(NodeWarningType::Warning, TIP_("Viscosity solve did not converge"));
  }
}

static void report_profile_if_requested(const geometry::FlipSolverStats &stats)
{
  if (std::getenv("BLENDER_FLIP_PROFILE") == nullptr) {
    return;
  }
  const geometry::FlipPerformanceStats &time = stats.performance;
  std::fprintf(stderr,
               "FLIP_PROFILE particles=%d tiles=%d grid=%dx%dx%d fluid_cells=%d nb_cells=%d "
               "substeps=%d pressure_iterations=%d pressure_residual=%.6g "
               "viscosity_iterations=%d viscosity_residual=%.6g "
               "seeded=%d culled=%d killed_sink=%d killed_domain=%d "
               "total_ms=%.3f bin_ms=%.3f sep_ms=%.3f nb_ms=%.3f reseed_ms=%.3f collider_ms=%.3f "
               "p2g_ms=%.3f extrap_ms=%.3f gravity_ms=%.3f surf_t_ms=%.3f viscosity_ms=%.3f "
               "pressure_build_ms=%.3f pressure_solve_ms=%.3f pressure_project_ms=%.3f "
               "g2p_ms=%.3f advection_ms=%.3f grid_adv_ms=%.3f vdb_io_ms=%.3f output_ms=%.3f "
               "gpu=%d gpu_fallback=%d gpu_ms=%.3f\n",
               stats.particle_count,
               stats.active_tiles,
               stats.grid_x,
               stats.grid_y,
               stats.grid_z,
               stats.fluid_cells,
               stats.narrow_band_cells,
               stats.internal_substeps,
               stats.pressure_iterations,
               stats.pressure_relative_residual,
               stats.viscosity_iterations,
               stats.viscosity_relative_residual,
               stats.particles_seeded,
               stats.particles_culled,
               stats.particles_killed_sink,
               stats.particles_killed_domain,
               time.total_ms,
               time.particle_binning_ms,
               time.separation_ms,
               time.narrow_band_ms,
               time.reseeding_ms,
               time.collider_ms,
               time.p2g_ms,
               time.extrapolation_ms,
               time.gravity_ms,
               time.surface_tension_ms,
               time.viscosity_ms,
               time.pressure_build_ms,
               time.pressure_solve_ms,
               time.pressure_project_ms,
               time.g2p_ms,
               time.advection_ms,
               time.grid_advection_ms,
               time.vdb_io_ms,
               time.output_geometry_ms,
               int(stats.gpu_used),
               int(stats.gpu_fallback),
               time.gpu_ms);
}

static bool mesh_has_open_boundary_edges(const Mesh &mesh)
{
  if (mesh.edges_num <= 0 || mesh.faces_num <= 0) {
    return true;
  }
  const Span<int> corner_edges = mesh.corner_edges();
  Array<uint8_t> edge_face_counts(mesh.edges_num, 0);
  for (const int ei : corner_edges) {
    if (ei >= 0 && ei < mesh.edges_num && edge_face_counts[ei] < 2) {
      edge_face_counts[ei]++;
    }
  }
  for (const uint8_t cnt : edge_face_counts) {
    if (cnt == 1) {
      return true;
    }
  }
  return false;
}

static bool mesh_positions_identical(const Mesh *a, const Mesh *b)
{
  if (a == b) {
    return true;
  }
  if (!a || !b || a->verts_num != b->verts_num) {
    return false;
  }
  if (a->verts_num == 0) {
    return true;
  }
  const Span<float3> pa = a->vert_positions();
  const Span<float3> pb = b->vert_positions();
  return std::memcmp(pa.data(), pb.data(), size_t(a->verts_num) * sizeof(float3)) == 0;
}

static flip_world::FlipDomainStepResult step_flip_domain_impl(
    GeoNodeExecParams &params,
    BundlePtr world_in,
    const flip_world::FlipDomainStepOptions &opts,
    const Span<SharedColliderProxy> extra_colliders,
    const geometry::FlipCouplingInputs *coupling_in,
    geometry::FlipCouplingOutputs *coupling_out,
    const Span<BundlePtr> effector_bundles = {})
{
  const timeit::TimePoint domain_t0 = timeit::Clock::now();
  flip_world::FlipDomainStepResult step_result;
  bke::GeometrySet direct_fluid;

  /* Collect unified effectors from `Effectors` multi-input, deferred `__deferred_effector_*`
   * keys, and any universal effectors embedded in `world_in`. */
  multi_physics_world::UnifiedEffectors eff;
  if (world_in) {
    if (const std::optional<StringRef> bt = world_in->type()) {
      const StringRef t = *bt;
      if (t == multi_physics_world::force_bundle_type_name ||
          t == multi_physics_world::collider_bundle_type_name ||
          t == multi_physics_world::property_bundle_type_name ||
          t == multi_physics_world::custom_effector_bundle_type_name || t == "Blender.Force" ||
          t == "Blender.Collider.Mesh")
      {
        multi_physics_world::collect_unified_effectors(
            Span<BundlePtr>(&world_in, 1), multi_physics_world::MULTI_DOMAIN_FLIP, eff);
        BundlePtr untyped = Bundle::create();
        Bundle &ub = untyped.ensure_mutable_inplace();
        for (const auto &item : world_in->items()) {
          if (StringRef(item.key.ustr().c_str()) == "Type") {
            continue;
          }
          ub.add_override(item.key, item.value);
        }
        ub.ensure_owns_direct_data();
        world_in = std::move(untyped);
      }
    }
  }
  {
    Vector<BundlePtr> explicit_effs;
    for (const BundlePtr &b : effector_bundles) {
      if (b) {
        explicit_effs.append(b);
      }
    }
    if (world_in) {
      for (const auto &item : world_in->items()) {
        if (StringRef(item.key.ustr().c_str()).startswith("__deferred_effector_")) {
          if (const BundlePtr *bp = item.value.as_pointer<BundlePtr>()) {
            if (*bp) {
              explicit_effs.append(*bp);
            }
          }
        }
      }
    }
    if (!explicit_effs.is_empty()) {
      multi_physics_world::collect_unified_effectors(
          explicit_effs, multi_physics_world::MULTI_DOMAIN_FLIP, eff);
    }
    if (world_in) {
      multi_physics_world::UnifiedEffectors world_eff;
      multi_physics_world::collect_unified_effectors(
          Span<BundlePtr>(&world_in, 1), multi_physics_world::MULTI_DOMAIN_FLIP, world_eff);
      eff.colliders.extend(world_eff.colliders);
      eff.forces.extend(world_eff.forces);
      eff.properties.extend(world_eff.properties);
      eff.custom_effectors.extend(world_eff.custom_effectors);
    }
  }

  /* Pre-Solve World Custom Effectors (type == 1, stage == 0). */
  if (world_in) {
    const float pre_time = 0.0f;
    multi_physics_world::evaluate_physics_world_custom_effectors(
        params, eff.custom_effectors, 0, world_in, pre_time, std::max(0.0f, opts.delta_time));
  }

  flip_world::FlipWorldExtracted world_ext = flip_world::extract_flip_world(world_in.get());

  /* Merge dynamic FLIP bundles passed via `Effectors` (e.g. dynamic FLIP Sources). */
  for (const BundlePtr &pt_bundle : eff.domain_passthrough_bundles) {
    flip_world::FlipWorldExtracted pt_ext = flip_world::extract_flip_world(pt_bundle.get());
    world_ext.sources.extend(pt_ext.sources);
    world_ext.boundaries.extend(pt_ext.boundaries);
    world_ext.colliders.extend(pt_ext.colliders);
    world_ext.forces.extend(pt_ext.forces);
  }

  /* Convert universal `PhysicsCollider` bundles into `FlipColliderData` with key-based
   * previous-frame tracking inside `world_ext.previous_colliders`. */
  for (int ci = 0; ci < eff.colliders.size(); ++ci) {
    const multi_physics_world::PhysicsColliderData &pc = eff.colliders[ci];
    if (!pc.enable || pc.geometry.is_empty()) {
      continue;
    }
    flip_world::FlipColliderData fc;
    fc.collider_key = pc.collider_key.empty() ? fmt::format("physics_col_{}", ci) :
                                                pc.collider_key;
    fc.geometry = pc.geometry;
    fc.enable = true;
    fc.motion_mode = pc.motion_mode;
    fc.friction = pc.friction;
    fc.bounce = pc.bounce;
    fc.stick = pc.sticky;
    fc.solid_offset = pc.thickness;
    fc.kill_particles = pc.kill_particles;
    fc.volume_collide = pc.geometry.has_volume();
    fc.voxel_size = 0.05f;
    world_ext.colliders.append(std::move(fc));
  }

  float delta_time = 0.0f;
  geometry::FlipSolverSettings settings = extract_settings(params, world_ext, opts, delta_time);
  apply_multi_physics_forces(world_in.get(), !world_ext.forces.is_empty(), settings);

  /* Apply universal `PhysicsForce` (analytic modes 0..3) and `PhysicsProperty` overrides. */
  bool freeze_sim = false;
  bool need_unified_particle_forces = false;
  {
    float3 grav_override(0.0f);
    bool has_grav_override = false;
    for (const multi_physics_world::PhysicsForceData &f : eff.forces) {
      if (!f.enable) {
        continue;
      }
      switch (f.mode) {
        case 0: /* Gravity */
          grav_override += f.vector * f.strength;
          has_grav_override = true;
          break;
        case 1: /* Wind */
          settings.gravity += f.vector * f.strength * 0.5f;
          break;
        case 2: /* Drag */
          settings.drag += std::max(0.0f, f.strength);
          break;
        case 3: /* Turbulence */
          settings.vorticity_confinement += 0.1f * std::max(0.0f, f.strength);
          settings.enable_vorticity = true;
          break;
        case 4: /* Vortex */
        case 5: /* Radial */
        case 6: /* CustomField */
          need_unified_particle_forces = true;
          break;
        default:
          break;
      }
    }
    if (has_grav_override) {
      settings.gravity = world_ext.forces.is_empty() ? grav_override :
                                                       (settings.gravity + grav_override);
    }
    for (const multi_physics_world::PhysicsPropertyData &p : eff.properties) {
      if (!p.enable) {
        continue;
      }
      if (p.set_velocity_damping) {
        settings.drag += std::max(0.0f, p.velocity_damping);
      }
      if (p.set_gravity_scale) {
        settings.gravity *= p.gravity_scale;
      }
      if (p.set_freeze && p.freeze) {
        freeze_sim = true;
      }
      if (p.set_viscosity) {
        settings.viscosity = std::max(0.0f, p.viscosity);
        settings.varying_viscosity = false;
      }
      if (p.set_surface_tension) {
        settings.surface_tension = std::max(0.0f, p.surface_tension);
      }
      if (p.set_density) {
        settings.density = std::max(1.0f, p.density);
      }
    }
  }

  const float effective_dt = freeze_sim ? 0.0f : (delta_time * settings.time_scale);
  const DownstreamCpuNeeds cpu_needs = analyze_downstream_requirements(params, settings);
  settings.export_cpu_pointcloud = cpu_needs.need_cpu_pointcloud;
  if (!cpu_needs.need_cpu_volume) {
    settings.output_surface_vdb = false;
    settings.output_velocity_vdb = false;
    settings.output_pressure_vdb = false;
  }

  /* Resolve fluid stream: direct Fluid input overrides World["fluid"] when it contains simulation
   * data (prevents duplicating Fluid when both Fluid and World flow through a Simulation Zone). */
  const auto direct_resident = flip_node_common::read_resident_fluid_bundle(direct_fluid);
  const auto world_resident = flip_node_common::read_resident_fluid_bundle(world_ext.fluid);
  bke::GeometrySet fluid_geo;
  if (direct_fluid.has_pointcloud() || direct_fluid.has_volume() || direct_resident != nullptr) {
    fluid_geo = std::move(direct_fluid);
  }
  else if (!world_ext.fluid.is_empty() || world_resident != nullptr) {
    fluid_geo = std::move(world_ext.fluid);
  }
  else {
    fluid_geo = std::move(direct_fluid);
  }
  std::shared_ptr<const geometry::FlipResidentFluidHandle> active_resident =
      flip_node_common::read_resident_fluid_bundle(fluid_geo);

  flip_node_common::FlipStateMetadata state_meta;
  flip_node_common::read_state_bundle(fluid_geo, state_meta);

  flip_world::FlipWorldStateData world_state = world_ext.state;
  if (opts.reset) {
    fluid_geo.clear();
    active_resident.reset();
    state_meta = flip_node_common::FlipStateMetadata{};
    world_state.step_index = 0;
    world_state.last_time = 0.0f;
    world_state.total_substeps = 0;
    world_state.seeded_sources.clear();
  }
  else if (!state_meta.initialized && effective_dt <= 0.0f) {
    world_state.step_index = 0;
    world_state.seeded_sources.clear();
  }

  /* Assemble colliders from World FlipCollider items, tracking previous frame meshes in World. */
  bke::GeometrySet colliders_geo;
  BundlePtr out_prev_cols_ptr = Bundle::create();
  Bundle &out_prev_cols = out_prev_cols_ptr.ensure_mutable_inplace();
  bool any_collider_animated = false;
  bool any_collider_volume = false;
  bool any_collider_mesh = false;
  bool any_prev_geo = false;
  Vector<bke::GeometrySet> prev_col_geos;
  float col_friction_fallback = 0.0f;
  float col_thickness_fallback = 0.0f;

  for (const flip_world::FlipColliderData &c : world_ext.colliders) {
    if (!c.enable || c.geometry.is_empty()) {
      continue;
    }
    if (!c.collider_key.empty()) {
      flip_world::bundle_set_val<bke::GeometrySet>(
          out_prev_cols, c.collider_key, SOCK_GEOMETRY, c.geometry);
    }

    const bke::GeometrySet *prev_ptr = nullptr;
    bke::GeometrySet stored_prev;
    if (!c.previous_geometry.is_empty()) {
      prev_ptr = &c.previous_geometry;
    }
    else if (world_ext.previous_colliders && !c.collider_key.empty()) {
      stored_prev = flip_world::bundle_get_val<bke::GeometrySet>(
          *world_ext.previous_colliders, c.collider_key, bke::GeometrySet());
      if (!stored_prev.is_empty()) {
        prev_ptr = &stored_prev;
      }
    }

    geometry::FlipCollisionMode resolved_mode = geometry::FlipCollisionMode::Static;
    if (c.motion_mode == 1) {
      resolved_mode = geometry::FlipCollisionMode::Static;
      prev_ptr = nullptr;
    }
    else if (c.motion_mode == 2) {
      resolved_mode = geometry::FlipCollisionMode::Animated;
      any_collider_animated = true;
    }
    else {
      /* Auto: treat as static unless mesh vertex positions actually changed or velocity attr exists. */
      const Mesh *cur_m = c.geometry.get_mesh();
      const Mesh *prv_m = prev_ptr ? prev_ptr->get_mesh() : nullptr;
      const bool has_vel = cur_m && cur_m->attributes().contains("velocity");
      if ((prv_m != nullptr && !mesh_positions_identical(cur_m, prv_m)) || has_vel) {
        resolved_mode = geometry::FlipCollisionMode::Animated;
        any_collider_animated = true;
      }
      else {
        resolved_mode = geometry::FlipCollisionMode::Static;
        prev_ptr = nullptr;
      }
    }

    if (c.geometry.has_volume()) {
      any_collider_volume = true;
    }
    if (c.geometry.has_mesh()) {
      any_collider_mesh = true;
    }
    col_friction_fallback = std::max(col_friction_fallback, c.friction);
    col_thickness_fallback = std::max(col_thickness_fallback, c.solid_offset);

    geometry::FlipCollideParams cp;
    cp.enable = true;
    cp.motion_mode = resolved_mode;
    cp.motion_source = (prev_ptr != nullptr) ?
                           geometry::FlipColliderMotionSource::PreviousGeometry :
                           geometry::FlipColliderMotionSource::VelocityAttribute;
    cp.delta_time = std::max(1.0e-5f, effective_dt > 0.0f ? effective_dt : 1.0f / 24.0f);
    cp.volume_collide = c.volume_collide;
    cp.voxel_size = c.voxel_size;
    cp.surface_collide = true;
    cp.thickness = c.solid_offset;
    cp.friction = c.friction;
    cp.bounce = c.bounce;
    cp.stick = c.stick;
    cp.kill_particles = c.kill_particles;

    std::string col_err;
    if (!geometry::flip_append_collider(cp, c.geometry, prev_ptr, colliders_geo, col_err)) {
      if (!col_err.empty()) {
        params.error_message_add(NodeWarningType::Warning, col_err.c_str());
      }
    }
    if (c.geometry.has_mesh()) {
      const bool use_prev = (prev_ptr != nullptr && prev_ptr->has_mesh());
      bke::GeometrySet pg = use_prev ? *prev_ptr : c.geometry;
      pg.keep_only({bke::GeometryComponent::Type::Mesh});
      if (use_prev) {
        any_prev_geo = true;
      }
      prev_col_geos.append(std::move(pg));
    }
  }

  /* Ingest cross-solver coupled collider proxies (RBD rigid bodies, Vellum/XPBD deformables),
   * encoding `rbd_body_id >= 0` as `100000 + rbd_body_id` in face attribute `collider_id`
   * so GPU & CPU wrench reduction maps every solid contact back to its exact RBD body index. */
  constexpr int FLIP_RBD_COLLIDER_ID_OFFSET = 100000;
  Vector<bke::GeometrySet> synth_vel_geos;
  for (const SharedColliderProxy &proxy : extra_colliders) {
    if (proxy.curr_geo.is_empty() || !proxy.curr_geo.has_mesh()) {
      continue;
    }
    const Mesh *cur_m = proxy.curr_geo.get_mesh();
    if (cur_m == nullptr || cur_m->verts_num <= 0 || cur_m->faces_num <= 0) {
      continue;
    }
    const bke::GeometrySet *prev_ptr =
        (!proxy.prev_geo.is_empty() && proxy.prev_geo.has_mesh()) ? &proxy.prev_geo : nullptr;
    const Mesh *prv_m = prev_ptr ? prev_ptr->get_mesh() : nullptr;
    const bool has_vel_attr = cur_m->attributes().contains("velocity");
    const bool has_proxy_vel = math::length_squared(proxy.lin_vel) > 1.0e-6f ||
                               math::length_squared(proxy.ang_vel) > 1.0e-6f;
    const bool is_anim = (prv_m != nullptr && !mesh_positions_identical(cur_m, prv_m)) ||
                         has_vel_attr || has_proxy_vel;
    if (is_anim) {
      any_collider_animated = true;
    }
    any_collider_mesh = true;

    const bke::GeometrySet *curr_geo_ptr = &proxy.curr_geo;
    if (prev_ptr == nullptr && !has_vel_attr && has_proxy_vel) {
      Mesh *vel_mesh = BKE_mesh_copy_for_eval(*cur_m);
      if (vel_mesh != nullptr) {
        bke::MutableAttributeAccessor mattrs = vel_mesh->attributes_for_write();
        if (auto vw = mattrs.lookup_or_add_for_write_span<float3>(
                geometry::flip_names::attr_velocity, bke::AttrDomain::Point))
        {
          const Span<float3> pos = vel_mesh->vert_positions();
          for (int vi = 0; vi < vel_mesh->verts_num; ++vi) {
            vw.span[vi] = proxy.lin_vel + math::cross(proxy.ang_vel, pos[vi] - proxy.com);
          }
          vw.finish();
        }
        synth_vel_geos.append(bke::GeometrySet::from_mesh(vel_mesh));
        curr_geo_ptr = &synth_vel_geos.last();
      }
    }

    const bool is_thin_deformable = (proxy.rbd_body_id < 0);
    const bool is_open_rbd = (!is_thin_deformable && mesh_has_open_boundary_edges(*cur_m));
    /* Apply per-triangle shell thickness for thin deformables and open/non-watertight RBD
     * meshes (e.g. PigHead neck hole, Suzanne eye sockets) without inflating
     * col_thickness_fallback for closed RBD bodies (preserves high-res GPU FPS). */
    const float col_thick =
        is_thin_deformable ? (0.75f * settings.effective_cell_size()) :
                             (is_open_rbd ? (0.55f * settings.effective_cell_size()) : 0.0f);

    geometry::FlipCollideParams cp;
    cp.enable = true;
    cp.collider_id = (proxy.rbd_body_id >= 0) ? (FLIP_RBD_COLLIDER_ID_OFFSET + proxy.rbd_body_id) :
                                                0;
    cp.motion_mode = is_anim ? geometry::FlipCollisionMode::Animated :
                               geometry::FlipCollisionMode::Static;
    cp.motion_source = (prev_ptr != nullptr) ?
                           geometry::FlipColliderMotionSource::PreviousGeometry :
                           geometry::FlipColliderMotionSource::VelocityAttribute;
    cp.delta_time = std::max(1.0e-5f, effective_dt > 0.0f ? effective_dt : 1.0f / 24.0f);
    cp.volume_collide = false;
    cp.surface_collide = true;
    cp.thickness = col_thick;
    cp.friction = is_thin_deformable ? 0.1f : 0.05f;
    cp.bounce = 0.0f;
    cp.stick = 0.0f;
    cp.kill_particles = false;

    std::string col_err;
    if (!geometry::flip_append_collider(cp, *curr_geo_ptr, prev_ptr, colliders_geo, col_err)) {
      if (!col_err.empty()) {
        params.error_message_add(NodeWarningType::Warning, col_err.c_str());
      }
    }
    const bool use_prev = (prev_ptr != nullptr && prev_ptr->has_mesh());
    bke::GeometrySet pg = use_prev ? *prev_ptr : *curr_geo_ptr;
    pg.keep_only({bke::GeometryComponent::Type::Mesh});
    if (use_prev) {
      any_prev_geo = true;
    }
    prev_col_geos.append(std::move(pg));
  }

  bke::GeometrySet combined_prev_geo;
  if (any_prev_geo && !prev_col_geos.is_empty()) {
    combined_prev_geo = (prev_col_geos.size() == 1) ?
                            std::move(prev_col_geos[0]) :
                            geometry::join_geometries(prev_col_geos, {});
  }
  out_prev_cols.ensure_owns_direct_data();

  /* Assemble Sources (Initial Fill / Water Tank / Continuous Emitter / Drain) & legacy Boundaries. */
  Vector<bke::GeometrySet> emitter_geos = world_ext.boundaries;
  int64_t next_id_cursor = std::max<int64_t>(state_meta.next_id, 1);
  if (const PointCloud *existing_pc = fluid_geo.get_pointcloud();
      existing_pc != nullptr && existing_pc->totpoint > 0)
  {
    next_id_cursor = std::max<int64_t>(next_id_cursor, existing_pc->totpoint + 1);
  }
  else if (active_resident != nullptr) {
    next_id_cursor = std::max<int64_t>(
        next_id_cursor, geometry::flip_resident_fluid_get_info(*active_resident).next_id);
  }

  auto fluid_pc_is_missing_or_proxy = [&]() -> bool {
    const PointCloud *pc = fluid_geo.get_pointcloud();
    return (pc == nullptr) || (pc->totpoint == 0);
  };

  auto ensure_fluid_pc_for_source = [&]() {
    if (active_resident != nullptr && fluid_pc_is_missing_or_proxy()) {
      geometry::FlipParticleData mat_pd;
      std::string mat_err;
      if (geometry::flip_resident_fluid_materialize_particles(
              *active_resident, true, mat_pd, mat_err))
      {
        PointCloud *mpc = build_output_pointcloud(nullptr, mat_pd, settings);
        fluid_geo.replace_pointcloud(mpc);
      }
      active_resident.reset();
      flip_node_common::write_resident_fluid_bundle(fluid_geo, nullptr);
    }
  };

  /* Delta-emitted particles accumulated when appending continuously onto GPU-resident fluid
   * without downloading existing millions of particles to host. */
  bke::GeometrySet delta_emitted_geo;

  Volume *tmp_emitter_vol = BKE_id_new_nomain<Volume>("FLIP Emitters Volume");
  auto merge_source_into_bnd_vol = [&](const geometry::FlipBoundaryParams &bp,
                                       const bke::GeometrySet &src_geo) {
    std::string berr;
    if (!geometry::flip_merge_boundary_volumes(bp, src_geo, *tmp_emitter_vol, berr) && !berr.empty()) {
      params.error_message_add(NodeWarningType::Warning, berr.c_str());
    }
  };

  auto stamp_emitted_source_density = [&](bke::GeometrySet &geo,
                                          const int prev_count,
                                          const float source_density) {
    PointCloud *pc = geo.get_pointcloud_for_write();
    if (pc == nullptr || pc->totpoint <= prev_count) {
      return;
    }
    bke::MutableAttributeAccessor attrs = pc->attributes_for_write();
    const bool had_density = attrs.contains(geometry::flip_names::attr_density);
    if (auto dw = attrs.lookup_or_add_for_write_span<float>(geometry::flip_names::attr_density,
                                                            bke::AttrDomain::Point))
    {
      if (!had_density && prev_count > 0) {
        dw.span.slice(0, prev_count).fill(settings.density);
      }
      dw.span.slice(prev_count, pc->totpoint - prev_count).fill(source_density);
      dw.finish();
    }
    settings.varying_density = true;
  };

  /* Pre-Solve Geometry Custom Effectors (`type == 0, stage == 0`): materialize GPU proxy
   * if needed so user node graphs can edit positions, velocities, attributes, or delete/add
   * particles before the solver step. */
  bool has_pre_geo_effector = false;
  bool has_post_geo_effector = false;
  for (const multi_physics_world::PhysicsCustomEffectorData &ce : eff.custom_effectors) {
    if (ce.enable && ce.type == 0 && ce.closure) {
      if (ce.stage == 0) {
        has_pre_geo_effector = true;
      }
      else if (ce.stage == 1) {
        has_post_geo_effector = true;
      }
    }
  }
  if (has_pre_geo_effector) {
    ensure_fluid_pc_for_source();
    multi_physics_world::evaluate_physics_custom_effectors(
        params, eff.custom_effectors, 0, fluid_geo, nullptr, world_state.last_time, effective_dt);
    active_resident.reset();
    flip_node_common::write_resident_fluid_bundle(fluid_geo, nullptr);
  }

  for (int si = 0; si < world_ext.sources.size(); ++si) {
    const flip_world::FlipSourceData &src = world_ext.sources[si];
    const bool is_one_shot = (src.emit_mode == 0 || src.emit_mode == 3);
    const bool is_continuous = (src.emit_mode == 1);
    const bool is_drain = (src.emit_mode == 2);

    if (is_one_shot) {
      const std::string src_tag = src.source_key.empty() ? fmt::format("src_{}", si) :
                                                           src.source_key;
      const bool already_seeded = (world_state.seeded_sources.count(src_tag) != 0) ||
                                  (state_meta.initialized && !world_ext.state.present);
      if (!already_seeded && (src.emit_mode == 3 || !src.geometry.is_empty())) {
        ensure_fluid_pc_for_source();
        geometry::FlipSourceParams sp;
        sp.mode = (src.emit_mode == 3) ? geometry::FlipSourceMode::WaterTank :
                                         geometry::FlipSourceMode::Geometry;
        sp.packing = geometry::FlipPackingMode(src.packing);
        sp.particle_separation = (src.particle_separation > 1.0e-5f) ? src.particle_separation :
                                                                       settings.particle_spacing;
        sp.grid_scale = settings.grid_scale;
        sp.radius_scale = settings.particle_radius_scale;
        sp.domain_min = settings.domain_min;
        sp.domain_max = settings.domain_max;
        sp.closed_bounds_mask = settings.closed_bounds_mask;
        sp.water_level = src.water_level;
        sp.subtract_collisions = true;
        sp.jitter = src.jitter;
        sp.narrow_band_shell = src.enable_narrow_band || (src.fill_method == 1);
        sp.narrow_band_width = (src.fill_method == 1 && !src.enable_narrow_band) ?
                                   1.5f :
                                   src.narrow_band_width;
        sp.seed = uint32_t(src.seed);
        sp.initial_velocity = src.velocity;
        sp.override_viscosity = src.override_viscosity || (src.viscosity > 1.0e-7f);
        sp.viscosity = src.viscosity;
        sp.enable_id = settings.enable_id;

        bke::GeometrySet seeded_out;
        std::string src_err;
        const PointCloud *prev_pc = fluid_geo.get_pointcloud();
        const int prev_count = (prev_pc != nullptr) ? prev_pc->totpoint : 0;
        if (geometry::flip_build_source_geometry(
                sp,
                (fluid_geo.is_empty() && active_resident == nullptr) ? nullptr : &fluid_geo,
                &src.geometry,
                nullptr,
                colliders_geo.get_volume(),
                next_id_cursor,
                seeded_out,
                src_err))
        {
          fluid_geo = std::move(seeded_out);
          if (src.override_density) {
            stamp_emitted_source_density(fluid_geo, prev_count, src.density);
          }
          active_resident = flip_node_common::read_resident_fluid_bundle(fluid_geo);
          world_state.seeded_sources.insert(src_tag);
        }
        else if (!src_err.empty()) {
          params.error_message_add(NodeWarningType::Warning, src_err.c_str());
        }
      }
      if (src.emit_mode == 3 && src.boundary_type == 3) {
        settings.enable_waterline = true;
        settings.waterline_height = src.water_level;
      }
    }
    else if (is_continuous && !src.geometry.is_empty()) {
      /* Continuous particle seeding on active simulation steps (dt > 0). */
      if (effective_dt > 0.0f) {
        const bool gpu_resident_delta_append = (active_resident != nullptr && settings.use_gpu &&
                                                fluid_pc_is_missing_or_proxy());
        if (!gpu_resident_delta_append) {
          ensure_fluid_pc_for_source();
        }
        geometry::FlipSourceParams sp;
        sp.mode = geometry::FlipSourceMode::Geometry;
        sp.packing = geometry::FlipPackingMode(src.packing);
        sp.particle_separation = (src.particle_separation > 1.0e-5f) ? src.particle_separation :
                                                                       settings.particle_spacing;
        sp.grid_scale = settings.grid_scale;
        sp.radius_scale = settings.particle_radius_scale;
        sp.domain_min = settings.domain_min;
        sp.domain_max = settings.domain_max;
        sp.subtract_collisions = true;
        sp.jitter = src.jitter;
        sp.narrow_band_shell = src.enable_narrow_band || (src.fill_method == 1);
        sp.narrow_band_width = (src.fill_method == 1 && !src.enable_narrow_band) ?
                                   1.5f :
                                   src.narrow_band_width;
        sp.seed = uint32_t(src.seed + (world_state.step_index + 1) * 7919);
        sp.initial_velocity = src.velocity;
        sp.override_viscosity = src.override_viscosity || (src.viscosity > 1.0e-7f);
        sp.viscosity = src.viscosity;
        sp.enable_id = settings.enable_id;

        bke::GeometrySet seeded_out;
        std::string src_err;
        if (gpu_resident_delta_append) {
          const PointCloud *prev_delta_pc = delta_emitted_geo.get_pointcloud();
          const int prev_delta_count = (prev_delta_pc != nullptr) ? prev_delta_pc->totpoint : 0;
          if (geometry::flip_build_source_geometry(
                  sp,
                  delta_emitted_geo.is_empty() ? nullptr : &delta_emitted_geo,
                  &src.geometry,
                  nullptr,
                  colliders_geo.get_volume(),
                  next_id_cursor,
                  seeded_out,
                  src_err))
          {
            delta_emitted_geo = std::move(seeded_out);
            if (src.override_density) {
              stamp_emitted_source_density(delta_emitted_geo, prev_delta_count, src.density);
            }
          }
          else if (!src_err.empty()) {
            params.error_message_add(NodeWarningType::Warning, src_err.c_str());
          }
        }
        else {
          const PointCloud *prev_pc = fluid_geo.get_pointcloud();
          const int prev_count = (prev_pc != nullptr) ? prev_pc->totpoint : 0;
          if (geometry::flip_build_source_geometry(
                  sp,
                  (fluid_geo.is_empty() && active_resident == nullptr) ? nullptr : &fluid_geo,
                  &src.geometry,
                  nullptr,
                  colliders_geo.get_volume(),
                  next_id_cursor,
                  seeded_out,
                  src_err))
          {
            fluid_geo = std::move(seeded_out);
            if (src.override_density) {
              stamp_emitted_source_density(fluid_geo, prev_count, src.density);
            }
            active_resident = flip_node_common::read_resident_fluid_bundle(fluid_geo);
          }
          else if (!src_err.empty()) {
            params.error_message_add(NodeWarningType::Warning, src_err.c_str());
          }
        }
      }
      if (src.boundary_type != 0) {
        geometry::FlipBoundaryParams bp;
        bp.enable = true;
        bp.role = geometry::FlipBoundaryRole::Source;
        if (src.boundary_type == 1) {
          bp.boundary_type = geometry::FlipBoundaryConditionType::Velocity;
        }
        else if (src.boundary_type == 2) {
          bp.boundary_type = geometry::FlipBoundaryConditionType::Pressure;
          bp.pressure_mode = geometry::FlipPressureBoundaryMode::Uniform;
        }
        else {
          bp.boundary_type = geometry::FlipBoundaryConditionType::Pressure;
          bp.pressure_mode = geometry::FlipPressureBoundaryMode::Hydrostatic;
          bp.waterline_origin = float3(0.0f, 0.0f, src.water_level);
        }
        bp.velocity = src.velocity;
        bp.voxel_size = settings.effective_cell_size();
        merge_source_into_bnd_vol(bp, src.geometry);
      }
    }
    else if (is_drain && !src.geometry.is_empty()) {
      geometry::FlipBoundaryParams bp;
      bp.enable = true;
      bp.role = geometry::FlipBoundaryRole::Sink;
      bp.voxel_size = settings.effective_cell_size();
      merge_source_into_bnd_vol(bp, src.geometry);
    }
  }

  state_meta.next_id = next_id_cursor;

  bke::GeometrySet emitters_geo;
  if (emitter_geos.size() == 1) {
    emitters_geo = std::move(emitter_geos[0]);
  }
  else if (emitter_geos.size() > 1) {
    emitters_geo = geometry::join_geometries(emitter_geos, {});
  }

  const PointCloud *source_pc = fluid_geo.get_pointcloud();
  const Volume *state_vol = fluid_geo.get_volume();
  const std::optional<geometry::FlipResidentFluidInfo> res_info =
      active_resident ?
          std::optional<geometry::FlipResidentFluidInfo>(
              geometry::flip_resident_fluid_get_info(*active_resident)) :
          std::nullopt;
  const PointCloud *delta_emitted_pc = delta_emitted_geo.get_pointcloud();
  const bool has_delta_emitted_pt = (delta_emitted_pc != nullptr && delta_emitted_pc->totpoint > 0);
  const bool has_resident_pt = (res_info.has_value() && res_info->particle_count > 0);
  const bool has_resident_nb = (res_info.has_value() && res_info->has_nb_surface);
  const bool has_points = (source_pc != nullptr && source_pc->totpoint > 0) || has_resident_pt ||
                          has_delta_emitted_pt;
  const bool has_state_vol =
      (state_vol != nullptr && BKE_volume_num_grids(state_vol) > 0) || has_resident_nb;

  const Volume *boundary_vol = (BKE_volume_num_grids(tmp_emitter_vol) > 0) ? tmp_emitter_vol : nullptr;
  if (emitters_geo.has_mesh()) {
    std::string bnd_err;
    build_boundary_volume_from_emitters(emitters_geo, settings, bnd_err, tmp_emitter_vol);
    if (!bnd_err.empty()) {
      params.error_message_add(NodeWarningType::Warning, bnd_err.c_str());
    }
    boundary_vol = (BKE_volume_num_grids(tmp_emitter_vol) > 0) ? tmp_emitter_vol : nullptr;
  }
  else if (boundary_vol == nullptr && emitters_geo.get_volume() != nullptr) {
    boundary_vol = emitters_geo.get_volume();
  }
  const bool has_boundary_vol = (boundary_vol != nullptr &&
                                 BKE_volume_num_grids(boundary_vol) > 0);

  /* Locate and combine/scale optional Volume Force(s) from World forces. */
  const Volume *world_force_vol = nullptr;
  Volume *tmp_force_vol = nullptr;
  {
    Vector<const Volume *> vf_vols;
    Vector<float> vf_strengths;
    for (const flip_world::FlipForceData &f : world_ext.forces) {
      if (f.enable && f.mode == 2 && f.strength != 0.0f && !f.volume_force.is_empty()) {
        const Volume *v = f.volume_force.get_volume();
        if (v != nullptr && BKE_volume_num_grids(v) > 0) {
          vf_vols.append(v);
          vf_strengths.append(f.strength);
        }
      }
    }
    if (vf_vols.size() == 1 && std::abs(vf_strengths[0] - 1.0f) < 1.0e-6f) {
      world_force_vol = vf_vols[0];
    }
    else if (!vf_vols.is_empty()) {
      tmp_force_vol = BKE_id_new_nomain<Volume>("FLIP Combined Force Volume");
      if (geometry::flip_combine_force_volumes(vf_vols, vf_strengths, *tmp_force_vol)) {
        world_force_vol = tmp_force_vol;
      }
      else {
        BKE_id_free(nullptr, tmp_force_vol);
        tmp_force_vol = nullptr;
      }
    }
  }

  auto finish_outputs = [&]() -> flip_world::FlipDomainStepResult {
    if (tmp_emitter_vol != nullptr) {
      BKE_id_free(nullptr, tmp_emitter_vol);
    }
    if (tmp_force_vol != nullptr) {
      BKE_id_free(nullptr, tmp_force_vol);
    }
    /* Store only persistent simulation state at top level of World output so live per-frame
     * nodes (Domain, Sources, Colliders, Forces, Viscosity, Particle Control) joined inside a
     * Simulation Zone never emit Duplicate keys warnings or get shadowed by stale Frame-1 keys.
     * Carry forward prior config under flip_carried_world as fallback for downstream extractors
     * and graphs wired before Simulation Input. */
    BundlePtr carried_ptr = Bundle::create();
    Bundle &carried = carried_ptr.ensure_mutable_inplace();
    if (world_in) {
      if (const std::optional<BundleKey> kcw = BundleKey::from_str(
              flip_world::key_carried_world))
      {
        if (const std::optional<BundlePtr> prev_carried = world_in->lookup<BundlePtr>(*kcw)) {
          if (*prev_carried) {
            for (const auto item : (*prev_carried)->items()) {
              carried.add_override(item.key, item.value);
            }
          }
        }
      }
      for (const auto item : world_in->items()) {
        const StringRef k(item.key.ustr().c_str());
        if (k == flip_world::key_fluid || k == flip_world::key_state ||
            k == flip_world::key_previous_colliders || k == flip_world::key_carried_world)
        {
          continue;
        }
        carried.add_override(item.key, item.value);
      }
    }
    carried.ensure_owns_direct_data();

    BundlePtr world_out_ptr = Bundle::create();
    Bundle &w = world_out_ptr.ensure_mutable_inplace();
    flip_world::bundle_set_val<bke::GeometrySet>(
        w, flip_world::key_fluid, SOCK_GEOMETRY, fluid_geo);
    flip_world::write_flip_state_to_bundle(w, world_state);
    flip_world::bundle_set_nested(
        w, flip_world::key_previous_colliders, std::move(out_prev_cols_ptr));
    flip_world::bundle_set_nested(
        w, flip_world::key_carried_world, std::move(carried_ptr));
    w.ensure_owns_direct_data();

    step_result.world_out = std::move(world_out_ptr);
    multi_physics_world::evaluate_physics_world_custom_effectors(
        params, eff.custom_effectors, 1, step_result.world_out, world_state.last_time, effective_dt);
    step_result.fluid_geo = std::move(fluid_geo);
    step_result.step_ms = float(
        std::chrono::duration<double, std::milli>(timeit::Clock::now() - domain_t0).count());
    return step_result;
  };

  if (!has_points && !has_state_vol && !has_boundary_vol && !settings.enable_waterline) {
    if (!fluid_geo.is_empty() && !fluid_geo.has_pointcloud() && !fluid_geo.has_volume() &&
        active_resident == nullptr)
    {
      params.error_message_add(NodeWarningType::Warning,
                               TIP_("FLIP Solver requires particles or a FLIP Source in World"));
    }
    return finish_outputs();
  }

  if (!settings_are_valid(settings, delta_time)) {
    params.error_message_add(NodeWarningType::Warning,
                             TIP_("FLIP Solver has an invalid numeric parameter or domain"));
    return finish_outputs();
  }

  geometry::FlipColliderInput collider_input;
  bool use_collider = false;
  const Mesh *col_mesh = colliders_geo.get_mesh();
  const Volume *col_vol = colliders_geo.get_volume();
  const Mesh *prev_col_mesh = combined_prev_geo.get_mesh();
  const bool has_col_mesh = (col_mesh != nullptr && col_mesh->verts_num > 0 &&
                             col_mesh->faces_num > 0);
  const bool has_col_vol = (col_vol != nullptr && BKE_volume_num_grids(col_vol) > 0);

  if (has_col_mesh || has_col_vol) {
    collider_input.current_mesh = col_mesh;
    collider_input.previous_mesh = prev_col_mesh;
    collider_input.collision_volume = col_vol;
    collider_input.velocity_attribute = std::string(geometry::flip_names::attr_velocity);
    collider_input.settings.thickness = col_thickness_fallback;
    collider_input.settings.friction = col_friction_fallback;
    collider_input.settings.use_volume_collide = has_col_vol || any_collider_volume;
    collider_input.settings.use_surface_collide = has_col_mesh || any_collider_mesh;
    if (any_collider_animated) {
      collider_input.settings.mode = geometry::FlipCollisionMode::Animated;
      collider_input.settings.motion_source =
          (col_mesh != nullptr && col_mesh->attributes().contains("velocity")) ?
              geometry::FlipColliderMotionSource::VelocityAttribute :
              geometry::FlipColliderMotionSource::PreviousGeometry;
    }
    else {
      collider_input.settings.mode = geometry::FlipCollisionMode::Static;
      collider_input.settings.motion_source =
          geometry::FlipColliderMotionSource::PreviousGeometry;
    }
    use_collider = true;
  }

  /* Lazily materialize a PointCloud ONLY when per-particle Force/Viscosity Field evaluation needs it. */
  bool need_field_eval_on_pc = false;
  if (effective_dt > 0.0f) {
    for (const flip_world::FlipForceData &f : world_ext.forces) {
      if (f.enable && f.mode == 1 && f.has_custom_force && f.strength != 0.0f) {
        need_field_eval_on_pc = true;
        break;
      }
    }
    if (need_unified_particle_forces) {
      need_field_eval_on_pc = true;
    }
  }
  if (settings.varying_viscosity && world_ext.viscosity.present && world_ext.viscosity.enable &&
      world_ext.viscosity.has_viscosity && world_ext.viscosity.viscosity.is_field())
  {
    need_field_eval_on_pc = true;
  }
  const bool source_is_gpu_proxy = (source_pc != nullptr && source_pc->totpoint == 0 &&
                                    source_pc->runtime != nullptr &&
                                    source_pc->runtime->gpu_display_source != nullptr);
  if (need_field_eval_on_pc && (source_pc == nullptr || source_is_gpu_proxy) && has_resident_pt &&
      active_resident != nullptr)
  {
    geometry::FlipParticleData mat_pd;
    std::string mat_err;
    if (geometry::flip_resident_fluid_materialize_particles(
            *active_resident, false, mat_pd, mat_err))
    {
      PointCloud *mpc = build_output_pointcloud(nullptr, mat_pd, settings);
      fluid_geo.replace_pointcloud(mpc);
      if (has_delta_emitted_pt) {
        Vector<bke::GeometrySet> to_join;
        to_join.append(std::move(fluid_geo));
        to_join.append(std::move(delta_emitted_geo));
        fluid_geo = geometry::join_geometries(to_join, {});
        delta_emitted_pc = nullptr;
      }
      source_pc = fluid_geo.get_pointcloud();
    }
  }

  bool has_custom_extra_attrs = false;
  if (source_pc != nullptr) {
    source_pc->attributes().foreach_attribute([&](const bke::AttributeIter &iter) {
      if (iter.domain == bke::AttrDomain::Point && !std::string_view(iter.name).starts_with(".") &&
          iter.name != "position" && iter.name != "velocity" && iter.name != "radius" &&
          iter.name != "id" && iter.name != "apic_cx" && iter.name != "apic_cy" &&
          iter.name != "apic_cz" && iter.name != "age" && iter.name != "life" &&
          iter.name != "vorticity" && iter.name != "viscosity" && iter.name != "density" &&
          iter.name != "divergence" && iter.name != "ballistic" && iter.name != "droplet" &&
          iter.name != "underresolved" && iter.name != "rest" && iter.name != "rest2")
      {
        has_custom_extra_attrs = true;
        iter.stop();
      }
    });
  }
  if (has_custom_extra_attrs) {
    settings.export_cpu_pointcloud = true;
    settings.export_source_indices = true;
  }

  bool pc_matches_resident = false;
  if (active_resident != nullptr && res_info.has_value()) {
    if (source_pc == nullptr || source_is_gpu_proxy) {
      pc_matches_resident = true;
    }
    else if (res_info->particle_count == source_pc->totpoint) {
      const bke::AttributeAccessor attrs = source_pc->attributes();
      const auto pos_r = attrs.lookup<float3>(
          geometry::flip_names::attr_position, bke::AttrDomain::Point);
      const auto vel_r = flip_node_common::lookup_point_attr_dual<float3>(
          attrs,
          geometry::flip_names::attr_velocity,
          geometry::flip_names::attr_velocity_houdini);
      const auto rad_r = flip_node_common::lookup_point_attr_dual<float>(
          attrs,
          geometry::flip_names::attr_radius,
          geometry::flip_names::attr_pscale_houdini);
      const auto id_r = attrs.lookup<int>(
          geometry::flip_names::attr_id, bke::AttrDomain::Point);
      auto match_tok = [](const auto &r, const void *exp_sh, const uint64_t exp_ver) {
        if (!r) {
          return exp_sh == nullptr && exp_ver == 0ULL;
        }
        if (r.sharing_info == nullptr) {
          return false;
        }
        return r.sharing_info == exp_sh && r.sharing_info->version() == exp_ver;
      };
      const bool rad_ok =
          rad_r ? (res_info->rad_sharing != nullptr ?
                       (rad_r.sharing_info == res_info->rad_sharing &&
                        rad_r.sharing_info->version() == res_info->rad_version) :
                       (!res_info->has_custom_radius && rad_r.varray.is_single())) :
                  (res_info->rad_sharing == nullptr);
      pc_matches_resident =
          !has_custom_extra_attrs &&
          match_tok(pos_r, res_info->pos_sharing, res_info->pos_version) &&
          match_tok(vel_r, res_info->vel_sharing, res_info->vel_version) &&
          rad_ok &&
          match_tok(id_r, res_info->id_sharing, res_info->id_version);
    }
  }

  geometry::FlipParticleData particles;
  if (pc_matches_resident && settings.use_gpu && active_resident != nullptr &&
      effective_dt > 1.0e-9f)
  {
    if (delta_emitted_pc != nullptr && delta_emitted_pc->totpoint > 0) {
      particles = extract_particles(delta_emitted_pc, settings, state_meta);
      particles.next_id = std::max(particles.next_id, res_info->next_id);
    }
    else {
      particles.next_id = res_info->next_id;
      particles.sim_frame = state_meta.sim_frame;
      particles.rest_ratio = state_meta.rest_ratio;
      particles.rest2_ratio = state_meta.rest2_ratio;
      particles.initialized = state_meta.initialized;
    }
    particles.resident_handle = active_resident;
    particles.input_pc_matches_resident = true;
  }
  else {
    particles = extract_particles(source_pc, settings, state_meta);
    particles.resident_handle = active_resident;
    particles.input_pc_matches_resident = false;
  }

  /* Evaluate per-particle Field inputs from FLIP Force (Custom Field) and FLIP Viscosity (Field). */
  if (source_pc && source_pc->totpoint > 0) {
    if (effective_dt > 0.0f) {
      for (const flip_world::FlipForceData &f : world_ext.forces) {
        if (!f.enable || f.mode != 1 || !f.has_custom_force || f.strength == 0.0f) {
          continue;
        }
        if (f.custom_force.is_single()) {
          bke::SocketValueVariant cf_copy = f.custom_force;
          const float3 v = cf_copy.ensure_type<float3>() * f.strength;
          if (math::length_squared(v) > 0.0f) {
            if (particles.custom_forces.is_empty()) {
              particles.custom_forces.resize(source_pc->totpoint, float3(0.0f));
            }
            for (float3 &pf : particles.custom_forces) {
              pf += v;
            }
          }
        }
        else if (f.custom_force.is_field()) {
          bke::SocketValueVariant cf_copy = f.custom_force;
          const Field<float3> force_field = cf_copy.ensure_type<Field<float3>>();
          bke::GeometryFieldContext field_ctx{*source_pc};
          FieldEvaluator evaluator(field_ctx, source_pc->totpoint);
          Array<float3> evaluated(source_pc->totpoint);
          evaluator.add_with_destination(force_field, evaluated.as_mutable_span());
          evaluator.evaluate();
          if (particles.custom_forces.is_empty()) {
            particles.custom_forces.resize(source_pc->totpoint, float3(0.0f));
          }
          const float scale = f.strength;
          for (int i = 0; i < particles.custom_forces.size(); ++i) {
            particles.custom_forces[i] += evaluated[i] * scale;
          }
        }
      }
    }

    if (settings.varying_viscosity && world_ext.viscosity.present && world_ext.viscosity.enable &&
        world_ext.viscosity.has_viscosity && world_ext.viscosity.viscosity.is_field())
    {
      bke::SocketValueVariant visc_copy = world_ext.viscosity.viscosity;
      const Field<float> visc_field = visc_copy.ensure_type<Field<float>>();
      bke::GeometryFieldContext field_ctx{*source_pc};
      FieldEvaluator evaluator(field_ctx, source_pc->totpoint);
      particles.viscosities.resize(source_pc->totpoint);
      evaluator.add_with_destination(visc_field, particles.viscosities.as_mutable_span());
      evaluator.evaluate();
      for (float &v : particles.viscosities) {
        v = std::max(0.0f, v);
      }
    }

    if (effective_dt > 0.0f && need_unified_particle_forces) {
      const int n_pts = source_pc->totpoint;
      for (const multi_physics_world::PhysicsForceData &f : eff.forces) {
        if (!f.enable) {
          continue;
        }
        if (f.mode == 4 || f.mode == 5) {
          /* Vortex (4) or Radial (5). */
          if (particles.custom_forces.is_empty()) {
            particles.custom_forces.resize(n_pts, float3(0.0f));
          }
          const float3 axis = (math::length_squared(f.vector) > 1.0e-8f) ?
                                  math::normalize(f.vector) :
                                  float3(0.0f, 0.0f, 1.0f);
          for (int i = 0; i < n_pts; ++i) {
            const float3 rel = particles.positions[i] - f.position;
            const float d = math::length(rel);
            float w = 1.0f;
            if (f.radius > 1.0e-6f) {
              w = std::max(0.0f, 1.0f - d / f.radius);
              if (w <= 0.0f) {
                continue;
              }
            }
            if (f.mode == 5 && d > 1.0e-5f) {
              particles.custom_forces[i] += (rel / d) * (f.strength * w);
            }
            else if (f.mode == 4) {
              const float3 tang = math::cross(axis, rel);
              const float tl = math::length(tang);
              if (tl > 1.0e-5f) {
                particles.custom_forces[i] += (tang / tl) * (f.strength * w);
              }
            }
          }
        }
        else if (f.mode == 6) {
          /* Custom Field: evaluate Field<float3> & optional Field<bool> selection. */
          Array<bool> sel_vals(n_pts, true);
          if (f.selection_field.is_single()) {
            bke::SocketValueVariant sc = f.selection_field;
            sel_vals.fill(sc.ensure_type<bool>());
          }
          else if (f.selection_field.is_field()) {
            bke::SocketValueVariant sc = f.selection_field;
            const Field<bool> sel_f = sc.ensure_type<Field<bool>>();
            bke::GeometryFieldContext fctx{*source_pc};
            FieldEvaluator eval(fctx, n_pts);
            eval.add_with_destination(sel_f, sel_vals.as_mutable_span());
            eval.evaluate();
          }

          Array<float3> field_vals(n_pts, float3(0.0f));
          if (f.custom_field.is_single()) {
            bke::SocketValueVariant fc = f.custom_field;
            field_vals.fill(fc.ensure_type<float3>());
          }
          else if (f.custom_field.is_field()) {
            bke::SocketValueVariant fc = f.custom_field;
            const Field<float3> vec_f = fc.ensure_type<Field<float3>>();
            bke::GeometryFieldContext fctx{*source_pc};
            FieldEvaluator eval(fctx, n_pts);
            eval.add_with_destination(vec_f, field_vals.as_mutable_span());
            eval.evaluate();
          }

          if (f.apply_mode == 0 || f.apply_mode == 1) {
            if (particles.custom_forces.is_empty()) {
              particles.custom_forces.resize(n_pts, float3(0.0f));
            }
            for (int i = 0; i < n_pts; ++i) {
              if (!sel_vals[i]) {
                continue;
              }
              const float inv_rho =
                  (f.apply_mode == 1) ?
                      (1.0f / std::max((!particles.densities.is_empty()) ? particles.densities[i] :
                                                                           settings.density,
                                       1.0f)) :
                      1.0f;
              particles.custom_forces[i] += field_vals[i] * (f.strength * inv_rho);
            }
          }
          else {
            /* VelOverride (2) or VelBlend (3). */
            const float bf = std::clamp(f.blend_factor, 0.0f, 1.0f);
            bool modified_vel = false;
            for (int i = 0; i < n_pts && i < particles.velocities.size(); ++i) {
              if (!sel_vals[i]) {
                continue;
              }
              const float3 target_v = field_vals[i] * f.strength;
              particles.velocities[i] = (f.apply_mode == 2) ?
                                            target_v :
                                            math::interpolate(particles.velocities[i], target_v, bf);
              modified_vel = true;
            }
            if (modified_vel) {
              particles.input_pc_matches_resident = false;
              particles.resident_handle.reset();
            }
          }
        }
      }
    }
  }

  const auto state_vol_has_boundary_grids = [](const Volume *vol) -> bool {
    if (vol == nullptr || BKE_volume_num_grids(vol) == 0) {
      return false;
    }
    return BKE_volume_grid_find(vol, geometry::flip_names::grid_source) != nullptr ||
           BKE_volume_grid_find(vol, geometry::flip_names::grid_sink) != nullptr ||
           BKE_volume_grid_find(vol, geometry::flip_names::grid_vel_surface) != nullptr ||
           BKE_volume_grid_find(vol, geometry::flip_names::grid_guiding_surface) != nullptr ||
           BKE_volume_grid_find(vol, geometry::flip_names::grid_pressure_surface) != nullptr ||
           BKE_volume_grid_find(vol, geometry::flip_names::grid_boundary_vel) != nullptr ||
           BKE_volume_grid_find(vol, geometry::flip_names::grid_boundary_pressure) != nullptr;
  };

  geometry::FlipVolumeInputs volumes_in;
  volumes_in.domain_volume = world_ext.domain.present ? world_ext.domain.geometry.get_volume() :
                                                        nullptr;
  volumes_in.state_volume = state_vol;
  volumes_in.boundary_volume =
      has_boundary_vol ? boundary_vol : (state_vol_has_boundary_grids(state_vol) ? state_vol : nullptr);
  volumes_in.force_volume = world_force_vol;

  const bool want_output_volume =
      cpu_needs.need_cpu_volume &&
      (settings.output_surface_vdb || settings.output_velocity_vdb || settings.output_pressure_vdb ||
       (settings.enable_narrow_band && (!settings.use_gpu || !settings.use_persistent_cache)));
  Volume *out_vol = want_output_volume ? BKE_id_new_nomain<Volume>("FLIP Solver Volume") : nullptr;
  geometry::FlipVolumeOutputs volumes_out;
  volumes_out.output_volume = out_vol;

  geometry::FlipSolverStats stats;
  std::string error;
  const bool ok = geometry::flip_solver_step(settings,
                                             particles,
                                             effective_dt,
                                             use_collider ? &collider_input : nullptr,
                                             &volumes_in,
                                             want_output_volume ? &volumes_out : nullptr,
                                             coupling_in,
                                             coupling_out,
                                             &stats,
                                             error);
  if (!ok) {
    if (out_vol != nullptr) {
      BKE_id_free(nullptr, out_vol);
    }
    if (std::getenv("BLENDER_FLIP_PROFILE") != nullptr) {
      std::fprintf(
          stderr, "FLIP_PROFILE_FAILED gpu=%d reason=%s\n", int(settings.use_gpu), error.c_str());
    }
    params.error_message_add(NodeWarningType::Warning,
                             error.empty() ? TIP_("FLIP solve failed") : error.c_str());
    return finish_outputs();
  }

  if (!(effective_dt <= 1.0e-9f && pc_matches_resident)) {
    if (settings.export_cpu_pointcloud || !stats.gpu_used) {
      const timeit::TimePoint output_start = timeit::Clock::now();
      PointCloud *output_pc = build_output_pointcloud(source_pc, particles, settings);
      stats.performance.output_geometry_ms =
          std::chrono::duration<double, std::milli>(timeit::Clock::now() - output_start).count();
      stats.performance.total_ms += stats.performance.output_geometry_ms;
      fluid_geo.replace_pointcloud(output_pc);

      if (particles.resident_handle != nullptr && output_pc != nullptr) {
        const bke::AttributeAccessor oa = output_pc->attributes();
        const auto pr = oa.lookup<float3>(
            geometry::flip_names::attr_position, bke::AttrDomain::Point);
        const auto vr = oa.lookup<float3>(
            geometry::flip_names::attr_velocity, bke::AttrDomain::Point);
        const auto rr = oa.lookup<float>(
            geometry::flip_names::attr_radius, bke::AttrDomain::Point);
        const auto ir = oa.lookup<int>(
            geometry::flip_names::attr_id, bke::AttrDomain::Point);
        geometry::flip_resident_fluid_record_pc_tokens(
            *particles.resident_handle,
            output_pc,
            pr ? pr.sharing_info : nullptr,
            (pr && pr.sharing_info) ? pr.sharing_info->version() : 0ULL,
            vr ? vr.sharing_info : nullptr,
            (vr && vr.sharing_info) ? vr.sharing_info->version() : 0ULL,
            rr ? rr.sharing_info : nullptr,
            (rr && rr.sharing_info) ? rr.sharing_info->version() : 0ULL,
            ir ? ir.sharing_info : nullptr,
            (ir && ir.sharing_info) ? ir.sharing_info->version() : 0ULL,
            0,
            0);
      }
    }
    else if (particles.resident_handle != nullptr) {
      /* Attach a 0-point GPU-resident proxy PointCloud so Workbench/EEVEE render directly
       * from CUDA VRAM with zero D2H download and Cycles lazily materializes on demand. */
      PointCloud *proxy_pc = BKE_pointcloud_new_nomain(PointCloudType::Points, 0);
      if (proxy_pc != nullptr && proxy_pc->runtime != nullptr) {
        proxy_pc->runtime->gpu_display_source =
            geometry::flip_resident_fluid_create_display_source(particles.resident_handle,
                                                                settings.viscosity);
      }
      fluid_geo.replace_pointcloud(proxy_pc);
    }
    else {
      fluid_geo.remove(bke::GeometryComponent::Type::PointCloud);
    }

    if (out_vol != nullptr && BKE_volume_num_grids(out_vol) > 0) {
      fluid_geo.replace_volume(out_vol);
    }
    else {
      if (out_vol != nullptr) {
        BKE_id_free(nullptr, out_vol);
      }
      if (!want_output_volume) {
        fluid_geo.remove(bke::GeometryComponent::Type::Volume);
      }
    }
    flip_node_common::write_resident_fluid_bundle(fluid_geo, particles.resident_handle);
  }
  else {
    if (out_vol != nullptr) {
      BKE_id_free(nullptr, out_vol);
    }
  }

  state_meta.next_id = particles.next_id;
  state_meta.initialized = true;
  state_meta.sim_frame = particles.sim_frame;
  state_meta.rest_ratio = particles.rest_ratio;
  state_meta.rest2_ratio = particles.rest2_ratio;
  flip_node_common::write_state_bundle(fluid_geo, state_meta);

  world_state.step_index += 1;
  world_state.last_time += effective_dt;
  world_state.total_substeps += stats.internal_substeps;
  world_state.last_p_iter = stats.pressure_iterations;

  report_profile_if_requested(stats);
  report_warnings(params, stats, world_state.step_index);
  if (stats.gpu_fallback && !error.empty()) {
    params.error_message_add(NodeWarningType::Warning, error.c_str());
  }

  if (has_post_geo_effector) {
    if (const PointCloud *post_pc = fluid_geo.get_pointcloud();
        post_pc != nullptr && post_pc->totpoint == 0 && post_pc->runtime != nullptr &&
        post_pc->runtime->gpu_display_source != nullptr)
    {
      const std::shared_ptr<const bke::PointCloudGpuDisplaySource> disp =
          post_pc->runtime->gpu_display_source;
      if (PointCloud *pc_mut = fluid_geo.get_pointcloud_for_write()) {
        if (disp->materialize_into_pointcloud(*pc_mut) && pc_mut->runtime != nullptr) {
          pc_mut->runtime->gpu_display_source.reset();
        }
      }
    }
    multi_physics_world::evaluate_physics_custom_effectors(
        params, eff.custom_effectors, 1, fluid_geo, nullptr, world_state.last_time, effective_dt);
    flip_node_common::write_resident_fluid_bundle(fluid_geo, nullptr);
  }

  return finish_outputs();
}

static flip_world::FlipDomainStepOptions extract_flip_step_options(
    GeoNodeExecParams &params)
{
  flip_world::FlipDomainStepOptions opts;
  opts.delta_time = std::max(0.0f, params.extract_input<float>("Delta Time"_ustr));
  opts.time_scale = std::max(0.0f, params.extract_input<float>("Time Scale"_ustr));
  opts.velocity_transfer = params.extract_input<geometry::FlipVelocityTransfer>(
      "Velocity Transfer"_ustr);
  opts.flip_ratio = std::clamp(params.extract_input<float>("FLIP Ratio"_ustr), 0.0f, 1.0f);
  opts.min_substeps = std::clamp(params.extract_input<int>("Min Substeps"_ustr), 1, 64);
  opts.max_substeps = std::clamp(
      params.extract_input<int>("Max Substeps"_ustr), opts.min_substeps, 64);
  opts.cfl_number = std::clamp(params.extract_input<float>("CFL Number"_ustr), 0.05f, 10.0f);
  opts.pressure_iterations = std::clamp(
      params.extract_input<int>("Pressure Iterations"_ustr), 1, 2000);
  return opts;
}

static void node_geo_exec(GeoNodeExecParams params)
{
  BundlePtr world_in = params.extract_input<BundlePtr>("World"_ustr);
  List<BundlePtr> eff_list = params.extract_input<List<BundlePtr>>("Effectors"_ustr);
  Vector<BundlePtr> eff_bundles;
  if (!eff_list.is_empty()) {
    for (const BundlePtr &eb : eff_list.ensure_span_for_write()) {
      if (eb) {
        eff_bundles.append(eb);
      }
    }
  }
  const flip_world::FlipDomainStepOptions opts = extract_flip_step_options(params);

  if (multi_physics_world::is_world_output_deferred_to_multi_solver(params.node())) {
    if (world_in) {
      if (const std::optional<StringRef> bt = world_in->type();
          bt && *bt == multi_physics_world::world_bundle_type_name)
      {
        world_in = world_in->lookup_path<BundlePtr>(multi_physics_world::key_flip).value_or(nullptr);
      }
      else if (const std::optional<BundlePtr> sub = world_in->lookup_path<BundlePtr>(
                   multi_physics_world::key_flip);
               sub && *sub)
      {
        world_in = *sub;
      }
    }
    if (params.output_is_required("World"_ustr)) {
      BundlePtr deferred = multi_physics_world::make_deferred_flip_world(std::move(world_in), opts);
      if (!eff_bundles.is_empty() && deferred) {
        Bundle &db = deferred.ensure_mutable_inplace();
        for (const int i : eff_bundles.index_range()) {
          BundlePtr copy = eff_bundles[i]->copy();
          copy.ensure_mutable_inplace().ensure_owns_direct_data();
          multi_physics_world::bundle_set_nested(
              db, fmt::format("__deferred_effector_{}", i), std::move(copy));
        }
      }
      params.set_output("World"_ustr, std::move(deferred));
    }
    return;
  }

  flip_world::FlipDomainStepResult result = step_flip_domain_impl(
      params, std::move(world_in), opts, {}, nullptr, nullptr, eff_bundles);
  if (params.output_is_required("World"_ustr)) {
    params.set_output("World"_ustr, std::move(result.world_out));
  }
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeFlipSolver"_ustr, GEO_NODE_FLIP_SOLVER);
  ntype.ui_name = "FLIP Solver";
  ntype.ui_description =
      "Advance FLIP/APIC liquid particles on CUDA GPU or CPU inside a Simulation Zone";
  ntype.enum_name_legacy = "FLIP_SOLVER";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_solver_cc

namespace blender::nodes::flip_world {

FlipDomainStepResult step_flip_domain(GeoNodeExecParams &params,
                                      BundlePtr world_in,
                                      const FlipDomainStepOptions &opts,
                                      const Span<SharedColliderProxy> extra_colliders,
                                      const geometry::FlipCouplingInputs *coupling_in,
                                      geometry::FlipCouplingOutputs *coupling_out)
{
  return node_geo_flip_solver_cc::step_flip_domain_impl(
      params, std::move(world_in), opts, extra_colliders, coupling_in, coupling_out);
}

}  // namespace blender::nodes::flip_world
