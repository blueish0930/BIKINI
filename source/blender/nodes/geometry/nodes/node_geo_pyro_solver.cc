/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "BKE_attribute.hh"
#include "BKE_compute_contexts.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_object.hh"
#include "BKE_pointcloud.hh"
#include "BKE_volume.hh"

#include "BLI_hash.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_timeit.hh"

#include "DEG_depsgraph_query.hh"

#include "FN_field_evaluation.hh"

#include "DNA_mesh_types.h"
#include "DNA_object_types.h"
#include "DNA_pointcloud_types.h"
#include "DNA_volume_types.h"

#include "GEO_join_geometries.hh"
#include "GEO_pyro_solver.hh"

#include "NOD_geometry_nodes_bundle.hh"
#include "NOD_geometry_nodes_pyro_bundles.hh"

#include "node_geo_multi_physics_world.hh"
#include "node_geo_pyro_world.hh"
#include "node_geo_solver_stepping.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_pyro_solver_cc {

static const EnumPropertyItem advection_method_items[] = {
    {int(geometry::PyroAdvectionMethod::MacCormack),
     "MACCORMACK",
     0,
     N_("MacCormack"),
     N_("Clamped 2nd-order MacCormack advection for crisp wispy plumes")},
    {int(geometry::PyroAdvectionMethod::SemiLagrangian),
     "SEMI_LAGRANGIAN",
     0,
     N_("Semi-Lagrangian"),
     N_("Unconditionally stable RK2 Semi-Lagrangian advection")},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Bundle>("World"_ustr)
      .bundle_type(pyro_bundles::pyro_world_bundle_type())
      .description(
          "Combined Pyro Domain, Sources, Combustion, Shaping, and Colliders (accepts FLIP "
          "Colliders too)");
  b.add_output<decl::Bundle>("World"_ustr)
      .bundle_type(pyro_bundles::pyro_world_bundle_type())
      .pass_through_input_index(0)
      .align_with_previous()
      .description("Updated Pyro World carrying the simulated Volume and persistent solver state");

  b.add_input<decl::Bundle>("Effectors"_ustr)
      .multi_input()
      .description(
          "Universal Physics Force, Physics Collider, Physics Property, Physics Custom Effector, "
          "or dynamic Pyro Source bundles");

  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .subtype(PROP_TIME_ABSOLUTE)
      .description("Simulation step duration in seconds before Time Scale");
  b.add_input<decl::Float>("Time Scale"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .description("Multiplier applied to Delta Time to speed up or slow down the simulation");

  {
    auto &solver = b.add_panel("Solver"_ustr)
                       .default_closed(true)
                       .description("Advection scheme, adaptive CFL substepping, and pressure projection quality");
    solver.add_input<decl::Menu>("Advection"_ustr)
        .static_items(advection_method_items)
        .default_value(MenuValue(int(geometry::PyroAdvectionMethod::MacCormack)))
        .optional_label()
        .description("Numerical advection scheme used to transport velocity and scalar fields");
    solver.add_input<decl::Bool>("Advection-Reflection"_ustr)
        .default_value(true)
        .description(
            "Use Advection-Reflection (half-step MacCormack reflect) to preserve "
            "vortices with minimal numerical viscosity");
    solver.add_input<decl::Int>("Min Substeps"_ustr)
        .default_value(1)
        .min(1)
        .max(32)
        .description("Minimum number of internal simulation substeps per evaluation");
    solver.add_input<decl::Int>("Max Substeps"_ustr)
        .default_value(4)
        .min(1)
        .max(32)
        .description("Maximum number of internal CFL-adaptive substeps per evaluation");
    solver.add_input<decl::Float>("CFL Number"_ustr)
        .default_value(1.5f)
        .min(0.1f)
        .max(10.0f)
        .description("Maximum Courant number (voxels traveled per substep) controlling adaptive substep count");
    solver.add_input<decl::Int>("Pressure Iterations"_ustr)
        .default_value(150)
        .min(1)
        .max(2000)
        .description("Maximum number of pressure projection iterations per substep");
  }
}

static uint64_t compute_solver_cache_key(const GeoNodeExecParams &params)
{
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](const uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
  if (const Object *ob = params.self_object()) {
    mix(uint64_t(ob->id.session_uid));
  }
  if (const ComputeContext *ctx = params.user_data() ? params.user_data()->compute_context :
                                                       nullptr)
  {
    mix(ctx->hash().hash());
  }
  mix(uint64_t(params.node().identifier));
  if (h == 0ULL) {
    h = 0x9E3779B97F4A7C15ULL;
  }
  return h;
}

static void report_profile_if_requested(const geometry::PyroSolverStats &st)
{
  if (std::getenv("BLENDER_PYRO_PROFILE") == nullptr) {
    return;
  }
  std::fprintf(stderr,
               "PYRO_PROFILE tiles=%d voxels=%d grid=%dx%dx%d substeps=%d pres_iters=%d "
               "pres_res=%.6g max_div=%.6g mid_div=%.6g max_spd=%.4f max_d=%.4f max_t=%.4f "
               "vram_mb=%.2f total_ms=%.3f proj_ms=%.3f pre=%.3f mid=%.3f fin=%.3f asm=%.3f "
               "coarse=%.3f pcg=%.3f adv_ms=%.3f topo_ms=%.3f sync_ms=%.3f vdb_ms=%.3f "
               "h2d_mb=%.2f d2h_mb=%.2f gpu=%d gpu_fallback=%d\n",
               st.active_tiles,
               st.active_voxels,
               st.grid_x,
               st.grid_y,
               st.grid_z,
               st.internal_substeps,
               st.pressure_iterations,
               st.pressure_relative_residual,
               st.max_divergence_after_project,
               st.mid_divergence_after_project,
               st.max_speed,
               st.max_density,
               st.max_temperature,
               st.vram_bytes_allocated / (1024.0 * 1024.0),
               st.total_ms,
               st.pressure_solve_ms,
               st.proj_pre_ms,
               st.proj_mid_ms,
               st.proj_fin_ms,
               st.proj_asm_ms,
               st.proj_coarse_ms,
               st.proj_pcg_ms,
               st.advect_ms,
               st.topo_ms,
               st.sync_ms,
               st.vdb_io_ms,
               st.h2d_bytes / (1024.0 * 1024.0),
               st.d2h_bytes / (1024.0 * 1024.0),
               int(st.gpu_used),
               int(st.gpu_fallback));
}

static GeometrySet refresh_live_object_collider_geometry(const GeoNodeExecParams &params,
                                                         const std::string &obj_name)
{
  const Depsgraph *depsgraph = params.depsgraph();
  const Object *self_ob = params.self_object();
  if (!depsgraph || !self_ob || obj_name.empty()) {
    return {};
  }
  Main *bmain = DEG_get_bmain(depsgraph);
  if (!bmain) {
    return {};
  }
  Object *orig_ob = reinterpret_cast<Object *>(
      BKE_libblock_find_name(bmain, ID_OB, obj_name.c_str()));
  if (!orig_ob) {
    return {};
  }
  Object *eval_ob = DEG_get_evaluated(depsgraph, orig_ob);
  if (!eval_ob) {
    return {};
  }
  const Mesh *eval_mesh = BKE_object_get_evaluated_mesh(eval_ob);
  if (!eval_mesh || eval_mesh->verts_num <= 0 || eval_mesh->faces_num <= 0) {
    return {};
  }
  Mesh *copy = BKE_mesh_copy_for_eval(*eval_mesh);
  if (!copy) {
    return {};
  }
  const float4x4 xform = self_ob->world_to_object() * eval_ob->object_to_world();
  MutableSpan<float3> pos = copy->vert_positions_for_write();
  for (float3 &p : pos) {
    p = math::transform_point(xform, p);
  }
  copy->tag_positions_changed();
  return GeometrySet::from_mesh(copy);
}

/**
 * Apply universal `MultiPhysicsForce` bundles (broadcast by the Multi-Physics Solver as nested
 * `multi_physics_force_N` bundles; keys `mode`, `strength`, `vector`, `position`, `radius`,
 * `frequency`, `seed`) to the Pyro gas domain:
 * - Turbulence -> multi-octave curl-noise shaping pass.
 * - Wind / Vortex / Radial -> velocity-only deposits on a bounded domain lattice (<= 4096
 *   points) that the Pyro solver ingests like any other coupling momentum deposit.
 * Gravity and Drag are not meaningful for the buoyancy-driven gas (buoyancy owns the up axis).
 */
static void collect_multi_physics_forces(const Bundle *world,
                                         const geometry::PyroSolverSettings &settings,
                                         Vector<geometry::PyroShapingSettings> &r_shapings,
                                         Vector<geometry::coupling::CouplingMomentumDeposit> &r_deposits)
{
  struct LatticeForce {
    int mode = 1;
    float strength = 1.0f;
    float3 vec = float3(0.0f);
    float3 pos = float3(0.0f);
    float radius = 0.0f;
  };
  Vector<LatticeForce> lattice_forces;

  auto read_force = [&](const Bundle &b) {
    const std::optional<StringRef> bt = b.type();
    if (!bt.has_value() || *bt != "MultiPhysicsForce") {
      return;
    }
    const int mode = pyro_world::bundle_read_val<int>(b, "mode", 0);
    const float strength = pyro_world::bundle_read_val<float>(b, "strength", 1.0f);
    const float3 vec = pyro_world::bundle_read_val<float3>(b, "vector", float3(0.0f, 0.0f, 1.0f));
    const float3 pos = pyro_world::bundle_read_val<float3>(b, "position", float3(0.0f));
    const float radius = std::max(pyro_world::bundle_read_val<float>(b, "radius", 0.0f), 0.0f);
    const float freq = std::max(pyro_world::bundle_read_val<float>(b, "frequency", 1.0f), 0.01f);
    if (!std::isfinite(strength) || !std::isfinite(vec.x) || !std::isfinite(vec.y) ||
        !std::isfinite(vec.z))
    {
      return;
    }
    if (mode == 3) { /* Turbulence */
      geometry::PyroShapingSettings sh;
      sh.enable_buoyancy = false;
      sh.enable_vorticity = false;
      sh.enable_dissipation = false;
      sh.enable_turbulence = true;
      sh.turbulence_strength = std::max(0.0f, strength) * 0.5f;
      sh.turbulence_scale = std::max(1.2f / freq, 0.01f);
      sh.turbulence_speed = 1.0f;
      sh.turbulence_influence_density = 0.5f;
      r_shapings.append(sh);
    }
    else if (mode == 1 || mode == 4 || mode == 5) { /* Wind, Vortex, Radial */
      LatticeForce lf;
      lf.mode = mode;
      lf.strength = strength;
      lf.vec = vec;
      lf.pos = pos;
      lf.radius = radius;
      lattice_forces.append(lf);
    }
  };

  if (world == nullptr) {
    return;
  }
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

  if (lattice_forces.is_empty()) {
    return;
  }

  const float3 dmin = math::min(settings.domain_min, settings.domain_max);
  const float3 dmax = math::max(settings.domain_min, settings.domain_max);
  const float3 size = math::max(dmax - dmin, float3(1.0e-3f));
  const float vox = std::max(settings.voxel_size, 1.0e-4f);
  const float volume = size.x * size.y * size.z;
  const float spacing = std::max(4.0f * vox, std::cbrt(volume / 4096.0f));
  const int3 n(std::clamp(int(std::ceil(size.x / spacing)), 1, 64),
               std::clamp(int(std::ceil(size.y / spacing)), 1, 64),
               std::clamp(int(std::ceil(size.z / spacing)), 1, 64));
  const float cell_mass = std::max(1.225f * vox * vox * vox, 1.0e-5f);
  constexpr float kInjectGain = 0.25f;

  for (int iz = 0; iz < n.z; ++iz) {
    for (int iy = 0; iy < n.y; ++iy) {
      for (int ix = 0; ix < n.x; ++ix) {
        const float3 p = dmin + float3((float(ix) + 0.5f) / float(n.x) * size.x,
                                       (float(iy) + 0.5f) / float(n.y) * size.y,
                                       (float(iz) + 0.5f) / float(n.z) * size.z);
        float3 v(0.0f);
        for (const LatticeForce &lf : lattice_forces) {
          const float3 rel = p - lf.pos;
          const float d = math::length(rel);
          float w = 1.0f;
          if (lf.radius > 1.0e-6f) {
            w = std::max(0.0f, 1.0f - d / lf.radius);
            if (w <= 0.0f) {
              continue;
            }
          }
          if (lf.mode == 1) { /* Wind */
            v += lf.vec * (lf.strength * w);
          }
          else if (lf.mode == 5) { /* Radial */
            if (d > 1.0e-5f) {
              v += (rel / d) * (lf.strength * w);
            }
          }
          else { /* Vortex */
            const float3 axis = (math::length_squared(lf.vec) > 1.0e-8f) ? math::normalize(lf.vec) :
                                                                              float3(0.0f, 0.0f, 1.0f);
            const float3 tangent = math::cross(axis, rel);
            const float tl = math::length(tangent);
            if (tl > 1.0e-5f) {
              v += (tangent / tl) * (lf.strength * w * std::min(1.0f, tl / std::max(spacing, 1.0e-3f)));
            }
          }
        }
        const float vl = math::length(v);
        if (vl < 1.0e-4f || !std::isfinite(vl)) {
          continue;
        }
        if (vl > 20.0f) {
          v *= (20.0f / vl);
        }
        geometry::coupling::CouplingMomentumDeposit dep{};
        dep.pos = {p.x, p.y, p.z};
        dep.impulse = {v.x * cell_mass * kInjectGain,
                       v.y * cell_mass * kInjectGain,
                       v.z * cell_mass * kInjectGain};
        dep.radius = 1.5f * spacing;
        r_deposits.append(dep);
      }
    }
  }
}

static pyro_world::PyroDomainStepResult step_pyro_domain_impl(
    GeoNodeExecParams &params,
    BundlePtr world_in,
    const pyro_world::PyroDomainStepOptions &opts,
    const Span<SharedColliderProxy> extra_colliders,
    const geometry::PyroCouplingInputs *coupling_in,
    geometry::PyroCouplingOutputs *coupling_out,
    const Span<BundlePtr> effector_bundles = {})
{
  const timeit::TimePoint domain_t0 = timeit::Clock::now();
  pyro_world::PyroDomainStepResult step_result;
  GeometrySet vol_in;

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
            Span<BundlePtr>(&world_in, 1), multi_physics_world::MULTI_DOMAIN_PYRO, eff);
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
          explicit_effs, multi_physics_world::MULTI_DOMAIN_PYRO, eff);
    }
    if (world_in) {
      multi_physics_world::UnifiedEffectors world_eff;
      multi_physics_world::collect_unified_effectors(
          Span<BundlePtr>(&world_in, 1), multi_physics_world::MULTI_DOMAIN_PYRO, world_eff);
      eff.colliders.extend(world_eff.colliders);
      eff.forces.extend(world_eff.forces);
      eff.properties.extend(world_eff.properties);
      eff.custom_effectors.extend(world_eff.custom_effectors);
    }
  }

  /* Pre-Solve World Custom Effectors (type == 1, stage == 0). */
  if (world_in) {
    multi_physics_world::evaluate_physics_world_custom_effectors(
        params,
        eff.custom_effectors,
        0,
        world_in,
        0.0f,
        std::max(0.0f, opts.delta_time) * std::max(0.0f, opts.time_scale));
  }

  pyro_world::PyroWorldExtracted world_ext = pyro_world::extract_pyro_world(world_in.get());

  /* Merge dynamic Pyro bundles passed via `Effectors` (e.g. dynamic Pyro Sources / Shaping). */
  for (const BundlePtr &pt_bundle : eff.domain_passthrough_bundles) {
    pyro_world::PyroWorldExtracted pt_ext = pyro_world::extract_pyro_world(pt_bundle.get());
    world_ext.sources.extend(pt_ext.sources);
    world_ext.combustions.extend(pt_ext.combustions);
    world_ext.shapings.extend(pt_ext.shapings);
    world_ext.colliders.extend(pt_ext.colliders);
  }

  /* Convert universal `PhysicsCollider` bundles into `PyroColliderData`. */
  for (int ci = 0; ci < eff.colliders.size(); ++ci) {
    const multi_physics_world::PhysicsColliderData &pc = eff.colliders[ci];
    if (!pc.enable || pc.geometry.is_empty()) {
      continue;
    }
    pyro_world::PyroColliderData pcol;
    pcol.collider_key = pc.collider_key.empty() ? fmt::format("physics_col_{}", ci) :
                                                  pc.collider_key;
    pcol.geometry = pc.geometry;
    pcol.enable = true;
    pcol.motion_mode = pc.motion_mode;
    pcol.friction = pc.friction;
    pcol.solid_offset = pc.thickness;
    pcol.volume_collide = pc.geometry.has_volume();
    pcol.voxel_size = 0.05f;
    world_ext.colliders.append(std::move(pcol));
  }

  /* Prefer direct Volume input if populated; otherwise take Volume carried inside World. */
  GeometrySet state_geo = (!vol_in.is_empty() && vol_in.has_volume()) ? std::move(vol_in) :
                                                                         world_ext.volume;

  const float delta_time = std::max(0.0f, opts.delta_time);
  const float time_scale = std::max(0.0f, opts.time_scale);

  geometry::PyroSolverSettings settings{};
  if (world_ext.domain.present) {
    pyro_world::resolve_domain_bounds(
        world_ext.domain, settings.domain_min, settings.domain_max);
    settings.voxel_size = world_ext.domain.voxel_size;
    settings.closed_bounds_mask = world_ext.domain.closed_walls;
    settings.ground_collision = world_ext.domain.ground_collision;
    settings.ground_axis = 2; /* +Z up for GN */
    settings.ground_height = world_ext.domain.ground_height;
    settings.clip_to_domain = world_ext.domain.clip_to_domain;
    settings.tile_padding = world_ext.domain.tile_padding;
  }
  else {
    settings.domain_min = float3(-2.0f, -2.0f, 0.0f);
    settings.domain_max = float3(2.0f, 2.0f, 4.0f);
    settings.voxel_size = 0.05f;
    settings.closed_bounds_mask = geometry::PYRO_BOUND_NONE;
    settings.ground_collision = true;
    settings.ground_axis = 2;
    settings.ground_height = 0.0f;
    settings.clip_to_domain = true;
    settings.tile_padding = 1;
  }

  settings.time_scale = time_scale;
  settings.advection_method = opts.advection_method;
  settings.advect_reflect = opts.advect_reflect;
  settings.min_substeps = std::clamp(opts.min_substeps, 1, 32);
  settings.max_substeps = std::clamp(opts.max_substeps, settings.min_substeps, 32);
  settings.cfl_number = std::clamp(opts.cfl_number, 0.1f, 10.0f);
  settings.do_advect = true;
  settings.do_project = true;

  settings.pressure_max_iterations = std::clamp(opts.pressure_iterations, 1, 2000);
  settings.pressure_tolerance = 1.0e-4f;
  settings.use_multigrid = true;
  settings.warm_start_pressure = true;

  settings.use_gpu = true;
  settings.use_persistent_cache = true;
  /* All simulation grids (density, temperature, flame, vel) are exposed as zero-cost lazy
   * GPU-backed VolumeGridData wrappers; only accessed channels ever materialize on CPU. */
  settings.export_vel_grid = true;
  settings.export_fuel_flame_grids = true;
  settings.export_divergence_pressure_grids = false;
  settings.interactive_mode = false;
  if (std::getenv("BLENDER_PYRO_INTERACTIVE") != nullptr &&
      std::getenv("BLENDER_PYRO_INTERACTIVE")[0] == '1')
  {
    settings.interactive_mode = true;
  }

  pyro_world::PyroStateData world_state = world_ext.state;
  if (opts.reset) {
    state_geo.clear();
    world_state = pyro_world::PyroStateData{};
  }
  const bool has_sim_tag = geometry::pyro_volume_has_sim_tag(state_geo.get_volume());
  const bool is_first_step = opts.reset ||
                             (world_state.present ? (world_state.step_index == 0) : !has_sim_tag);
  settings.cache_key = compute_solver_cache_key(params);
  settings.reset_cache = is_first_step;
  settings.simulation_time = world_state.present ? world_state.last_time : 0.0f;

  /* Convert sources */
  bool has_fuel_or_flame_src = false;
  Vector<geometry::PyroSourceInput> solver_sources;
  for (const pyro_world::PyroSourceData &s : world_ext.sources) {
    if (!s.enable) {
      continue;
    }
    if (s.fuel > 1.0e-5f || s.flame > 1.0e-5f || s.burst_flame_life > 1.0e-5f) {
      has_fuel_or_flame_src = true;
    }
    geometry::PyroSourceInput si;
    si.enabled = true;
    si.continuous = s.continuous;
    si.is_first_step = is_first_step;
    si.mode = geometry::PyroSourceMode(std::clamp(s.mode, 0, 2));
    si.center = s.center;
    si.radius = s.radius;
    si.density = s.density;
    si.temperature = s.temperature;
    si.fuel = s.fuel;
    si.flame = s.flame;
    si.divergence = s.divergence;
    si.velocity = s.velocity;
    si.radial_speed = s.radial_speed;
    si.noise_amount = s.noise_amount;
    si.noise_scale = s.noise_scale;
    si.noise_speed = s.noise_speed;
    si.seed = s.seed;
    si.falloff = s.falloff;
    si.shell_thickness = s.shell_thickness;
    si.burst_preset = s.burst_preset;
    si.burst_origin = s.burst_origin;
    si.burst_start_frame = s.burst_start_frame;
    si.burst_duration = s.burst_duration;
    si.burst_seed = s.burst_seed;
    si.burst_fragments = s.burst_fragments;
    si.burst_scale = s.burst_scale;
    si.burst_tilt = s.burst_tilt;
    si.burst_spread = s.burst_spread;
    si.burst_impulse = s.burst_impulse;
    si.burst_smoke = s.burst_smoke;
    si.burst_fire = s.burst_fire;
    si.burst_breakup = s.burst_breakup;
    si.burst_afterburn = s.burst_afterburn;
    si.burst_centers = s.burst_centers;
    si.burst_stagger = s.burst_stagger;
    si.burst_center_spread = s.burst_center_spread;
    si.burst_trail_count = s.burst_trail_count;
    si.burst_trail_life = s.burst_trail_life;
    si.burst_trail_smoke = s.burst_trail_smoke;
    si.burst_flame_life = s.burst_flame_life;
    si.burst_burn_expansion = s.burst_burn_expansion;
    si.burst_shredding = s.burst_shredding;
    si.burst_micro_detail = s.burst_micro_detail;

    const Mesh *src_mesh = s.geometry.get_mesh();
    const PointCloud *src_pts = s.geometry.get_pointcloud();
    const Volume *src_vol = s.geometry.get_volume();
    const bool has_mesh = (src_mesh != nullptr && src_mesh->verts_num > 0);
    const bool has_pts = (src_pts != nullptr && src_pts->totpoint > 0);
    const bool has_vol = (src_vol != nullptr && BKE_volume_num_grids(src_vol) > 0);
    if (s.shape == 3) {
      si.shape = geometry::PyroShapeType::Burst;
    }
    else if (s.shape == 0) {
      if (has_vol) {
        si.shape = geometry::PyroShapeType::Volume;
        si.volume = src_vol;
      }
      else if (has_mesh) {
        si.shape = geometry::PyroShapeType::Mesh;
        si.mesh = src_mesh;
      }
      else if (has_pts) {
        si.shape = geometry::PyroShapeType::PointCloud;
        si.pointcloud = src_pts;
      }
      else {
        /* Geometry shape with empty input emits nothing (do NOT fall back to Sphere). */
        continue;
      }
    }
    else if (s.shape == 2) {
      si.shape = geometry::PyroShapeType::Box;
    }
    else {
      si.shape = geometry::PyroShapeType::Sphere;
    }
    solver_sources.append(si);
  }

  /* Combustion settings (combined if present; disabled if omitted unless user adds node). */
  geometry::PyroCombustionSettings comb;
  bool has_comb = false;
  for (const pyro_world::PyroCombustionData &c : world_ext.combustions) {
    if (c.enable) {
      comb.enabled = true;
      comb.ignition_temp = c.ignition_temp;
      comb.burn_rate = c.burn_rate;
      comb.burn_efficiency = c.burn_efficiency;
      comb.fuel_inefficiency = c.fuel_inefficiency;
      comb.heat_emit = c.heat_emit;
      comb.smoke_emit = c.smoke_emit;
      comb.expansion_rate = c.expansion_rate;
      comb.div_scale = 0.25f;
      comb.flame_emit = c.flame_emit;
      comb.flame_decay = c.flame_decay;
      comb.cooling_rate = c.cooling_rate;
      comb.ambient_temp = c.ambient_temp;
      has_comb = true;
    }
  }
  if (!has_comb) {
    comb.enabled = false;
  }
  settings.export_fuel_flame_grids =
      has_comb || has_fuel_or_flame_src ||
      (coupling_in != nullptr && coupling_in->num_thermal_deposits > 0);

  /* Prepare colliders + track previous frame geometry cleanly in World. */
  BundlePtr out_prev_cols_ptr = Bundle::create();
  Bundle &out_prev_cols = out_prev_cols_ptr.ensure_mutable_inplace();
  Vector<GeometrySet> owned_live_col_geos;
  Vector<geometry::PyroColliderInput> solver_cols;
  bool has_volume_only_collider = false;
  for (const pyro_world::PyroColliderData &c : world_ext.colliders) {
    if (!c.enable) {
      continue;
    }
    const GeometrySet *active_geo = &c.geometry;
    /* If Pyro Collider was wired before Simulation Input (carried from Frame 1) in Auto/Animated
     * mode, OR Object Info was left in Blender's default Original space, refresh the live
     * current-frame evaluated collider mesh directly from the Depsgraph in domain-relative space
     * so object transforms and animation always push and block smoke reliably. */
    const bool need_live_refresh =
        !c.source_object_name.empty() &&
        ((c.from_carried_world && c.motion_mode != 1) || !c.source_transform_relative);
    if (need_live_refresh) {
      GeometrySet refreshed = refresh_live_object_collider_geometry(params, c.source_object_name);
      if (!refreshed.is_empty()) {
        owned_live_col_geos.append(std::move(refreshed));
        active_geo = &owned_live_col_geos.last();
      }
    }
    if (active_geo->is_empty()) {
      continue;
    }
    geometry::PyroColliderInput ci;
    ci.enabled = true;
    const Mesh *cmesh = active_geo->get_mesh();
    const Volume *cvol = active_geo->get_volume();
    ci.mesh = (cmesh != nullptr && cmesh->verts_num > 0 && cmesh->faces_num > 0) ? cmesh : nullptr;
    ci.volume = (cvol != nullptr && BKE_volume_num_grids(cvol) > 0) ? cvol : nullptr;
    ci.motion_mode = geometry::PyroCollisionMotionMode(std::clamp(c.motion_mode, 0, 2));
    ci.solid_offset = c.solid_offset;
    ci.friction = c.friction;
    ci.voxel_size = c.voxel_size;
    if (!c.previous_geometry.is_empty() && c.previous_geometry.get_mesh() != nullptr) {
      ci.previous_mesh = c.previous_geometry.get_mesh();
    }
    else if (!c.collider_key.empty()) {
      if (const GeometrySet *prev_stored = world_ext.previous_collider_geos.lookup_ptr(
              c.collider_key))
      {
        ci.previous_mesh = prev_stored->get_mesh();
      }
      pyro_world::bundle_set_val<GeometrySet>(
          out_prev_cols, c.collider_key, SOCK_GEOMETRY, *active_geo);
    }
    if (ci.mesh != nullptr || ci.volume != nullptr) {
      if (ci.mesh == nullptr && ci.volume != nullptr) {
        has_volume_only_collider = true;
      }
      solver_cols.append(ci);
    }
  }

  /* Ingest cross-solver coupled collider proxies (RBD rigid bodies, Vellum/XPBD deformables). */
  Vector<GeometrySet> synth_vel_col_geos;
  for (const SharedColliderProxy &proxy : extra_colliders) {
    if (proxy.curr_geo.is_empty()) {
      continue;
    }
    const Mesh *cmesh = proxy.curr_geo.get_mesh();
    const Volume *cvol = proxy.curr_geo.get_volume();
    const Mesh *pmesh = (!proxy.prev_geo.is_empty()) ? proxy.prev_geo.get_mesh() : nullptr;
    const bool has_proxy_vel = math::length_squared(proxy.lin_vel) > 1.0e-6f ||
                               math::length_squared(proxy.ang_vel) > 1.0e-6f;
    if (cmesh != nullptr && pmesh == nullptr && !cmesh->attributes().contains("velocity") &&
        has_proxy_vel)
    {
      if (Mesh *vel_mesh = BKE_mesh_copy_for_eval(*cmesh)) {
        bke::MutableAttributeAccessor mattrs = vel_mesh->attributes_for_write();
        if (auto vw = mattrs.lookup_or_add_for_write_span<float3>("velocity",
                                                                 bke::AttrDomain::Point))
        {
          const Span<float3> pos = vel_mesh->vert_positions();
          for (int vi = 0; vi < vel_mesh->verts_num; ++vi) {
            vw.span[vi] = proxy.lin_vel + math::cross(proxy.ang_vel, pos[vi] - proxy.com);
          }
          vw.finish();
        }
        synth_vel_col_geos.append(GeometrySet::from_mesh(vel_mesh));
        cmesh = synth_vel_col_geos.last().get_mesh();
      }
    }
    geometry::PyroColliderInput ci;
    ci.enabled = true;
    ci.mesh = (cmesh != nullptr && cmesh->verts_num > 0 && cmesh->faces_num > 0) ? cmesh : nullptr;
    ci.volume = (cvol != nullptr && BKE_volume_num_grids(cvol) > 0) ? cvol : nullptr;
    ci.previous_mesh = pmesh;
    ci.motion_mode = (ci.previous_mesh != nullptr || has_proxy_vel) ?
                         geometry::PyroCollisionMotionMode::Animated :
                         geometry::PyroCollisionMotionMode::Auto;
    ci.solid_offset = 0.0f;
    ci.friction = 0.05f;
    ci.voxel_size = settings.voxel_size;
    if (ci.mesh != nullptr || ci.volume != nullptr) {
      if (ci.mesh == nullptr && ci.volume != nullptr) {
        has_volume_only_collider = true;
      }
      solver_cols.append(ci);
    }
  }
  (void)has_volume_only_collider;
  out_prev_cols.ensure_owns_direct_data();

  const Volume *in_vdb = state_geo.get_volume();
  Volume *out_vdb = BKE_id_new_nomain<Volume>("Pyro Volume");

  /* Universal `MultiPhysicsForce` / `PhysicsForce` bundles + `PhysicsProperty` + Custom Effectors. */
  Vector<geometry::PyroShapingSettings> force_shapings = world_ext.shapings;
  Vector<geometry::coupling::CouplingMomentumDeposit> force_deposits;
  collect_multi_physics_forces(world_in.get(), settings, force_shapings, force_deposits);

  bool freeze_sim = false;
  for (const multi_physics_world::PhysicsPropertyData &p : eff.properties) {
    if (!p.enable) {
      continue;
    }
    if (p.set_freeze && p.freeze) {
      freeze_sim = true;
    }
    if (p.set_burn_rate) {
      comb.burn_rate = std::max(0.0f, p.burn_rate);
    }
    if (p.set_buoyancy || p.set_gravity_scale) {
      for (geometry::PyroShapingSettings &sh : force_shapings) {
        if (p.set_buoyancy) {
          sh.buoyancy_lift = p.buoyancy;
        }
        if (p.set_gravity_scale) {
          sh.buoyancy_lift *= p.gravity_scale;
        }
      }
    }
    if (p.set_turbulence || p.set_vorticity || p.set_dissipation || p.set_velocity_damping) {
      geometry::PyroShapingSettings psh;
      psh.enable_buoyancy = false;
      psh.enable_vorticity = p.set_vorticity && (p.vorticity > 0.0f);
      psh.vorticity = std::max(0.0f, p.vorticity);
      psh.enable_turbulence = p.set_turbulence && (p.turbulence > 0.0f);
      psh.turbulence_strength = std::max(0.0f, p.turbulence);
      psh.enable_dissipation = (p.set_dissipation || p.set_velocity_damping);
      psh.density_dissipation = p.set_dissipation ? std::max(0.0f, p.dissipation) : 0.0f;
      psh.temperature_dissipation = psh.density_dissipation;
      psh.velocity_dissipation = p.set_velocity_damping ? std::max(0.0f, p.velocity_damping) : 0.0f;
      force_shapings.append(psh);
    }
  }

  /* Evaluate `PhysicsForce` Custom Field (`mode == 6`) + Vortex/Radial from `eff.forces` on a
   * bounded domain lattice (`<= 4096` points). */
  {
    Vector<const multi_physics_world::PhysicsForceData *> eff_lattice;
    for (const multi_physics_world::PhysicsForceData &f : eff.forces) {
      if (!f.enable) {
        continue;
      }
      if (f.mode == 3) {
        geometry::PyroShapingSettings sh;
        sh.enable_buoyancy = false;
        sh.enable_vorticity = false;
        sh.enable_dissipation = false;
        sh.enable_turbulence = true;
        sh.turbulence_strength = std::max(0.0f, f.strength) * 0.5f;
        sh.turbulence_scale = std::max(1.2f / std::max(f.frequency, 0.01f), 0.01f);
        sh.turbulence_speed = 1.0f;
        sh.turbulence_influence_density = 0.5f;
        force_shapings.append(sh);
      }
      else if (f.mode == 1 || f.mode == 4 || f.mode == 5 || f.mode == 6) {
        eff_lattice.append(&f);
      }
    }
    if (!eff_lattice.is_empty()) {
      const float3 dmin = math::min(settings.domain_min, settings.domain_max);
      const float3 dmax = math::max(settings.domain_min, settings.domain_max);
      const float3 dsz = math::max(dmax - dmin, float3(1.0e-3f));
      const float vox = std::max(settings.voxel_size, 1.0e-4f);
      const float spacing = std::max(4.0f * vox, std::cbrt((dsz.x * dsz.y * dsz.z) / 4096.0f));
      const int3 nc(std::clamp(int(std::ceil(dsz.x / spacing)), 1, 64),
                    std::clamp(int(std::ceil(dsz.y / spacing)), 1, 64),
                    std::clamp(int(std::ceil(dsz.z / spacing)), 1, 64));
      const int n_lat = nc.x * nc.y * nc.z;
      const float cell_mass = std::max(1.225f * vox * vox * vox, 1.0e-5f);
      constexpr float kInjectGain = 0.25f;

      PointCloud *lat_pc = BKE_pointcloud_new_nomain(PointCloudType::Points, n_lat);
      if (lat_pc != nullptr) {
        MutableSpan<float3> lpos = lat_pc->positions_for_write();
        int li = 0;
        for (int iz = 0; iz < nc.z; ++iz) {
          for (int iy = 0; iy < nc.y; ++iy) {
            for (int ix = 0; ix < nc.x; ++ix) {
              lpos[li++] = dmin + float3((float(ix) + 0.5f) / float(nc.x) * dsz.x,
                                         (float(iy) + 0.5f) / float(nc.y) * dsz.y,
                                         (float(iz) + 0.5f) / float(nc.z) * dsz.z);
            }
          }
        }
        Array<float3> accum_v(n_lat, float3(0.0f));
        for (const multi_physics_world::PhysicsForceData *fp : eff_lattice) {
          if (fp->mode == 6) {
            Array<bool> sel_vals(n_lat, true);
            if (fp->selection_field.is_single()) {
              bke::SocketValueVariant sc = fp->selection_field;
              sel_vals.fill(sc.ensure_type<bool>());
            }
            else if (fp->selection_field.is_field()) {
              bke::SocketValueVariant sc = fp->selection_field;
              const Field<bool> sf = sc.ensure_type<Field<bool>>();
              bke::GeometryFieldContext fctx{*lat_pc};
              FieldEvaluator eval(fctx, n_lat);
              eval.add_with_destination(sf, sel_vals.as_mutable_span());
              eval.evaluate();
            }
            Array<float3> fvals(n_lat, float3(0.0f));
            if (fp->custom_field.is_single()) {
              bke::SocketValueVariant fc = fp->custom_field;
              fvals.fill(fc.ensure_type<float3>());
            }
            else if (fp->custom_field.is_field()) {
              bke::SocketValueVariant fc = fp->custom_field;
              const Field<float3> vf = fc.ensure_type<Field<float3>>();
              bke::GeometryFieldContext fctx{*lat_pc};
              FieldEvaluator eval(fctx, n_lat);
              eval.add_with_destination(vf, fvals.as_mutable_span());
              eval.evaluate();
            }
            for (int i = 0; i < n_lat; ++i) {
              if (sel_vals[i]) {
                accum_v[i] += fvals[i] * fp->strength;
              }
            }
          }
          else {
            const float3 axis = (math::length_squared(fp->vector) > 1.0e-8f) ?
                                    math::normalize(fp->vector) :
                                    float3(0.0f, 0.0f, 1.0f);
            for (int i = 0; i < n_lat; ++i) {
              const float3 rel = lpos[i] - fp->position;
              const float d = math::length(rel);
              float w = 1.0f;
              if (fp->radius > 1.0e-6f) {
                w = std::max(0.0f, 1.0f - d / fp->radius);
                if (w <= 0.0f) {
                  continue;
                }
              }
              if (fp->mode == 1) {
                accum_v[i] += fp->vector * (fp->strength * w);
              }
              else if (fp->mode == 5 && d > 1.0e-5f) {
                accum_v[i] += (rel / d) * (fp->strength * w);
              }
              else if (fp->mode == 4) {
                const float3 tang = math::cross(axis, rel);
                const float tl = math::length(tang);
                if (tl > 1.0e-5f) {
                  accum_v[i] += (tang / tl) *
                                (fp->strength * w * std::min(1.0f, tl / std::max(spacing, 1.0e-3f)));
                }
              }
            }
          }
        }
        for (int i = 0; i < n_lat; ++i) {
          float3 v = accum_v[i];
          const float vl = math::length(v);
          if (vl < 1.0e-4f || !std::isfinite(vl)) {
            continue;
          }
          if (vl > 20.0f) {
            v *= (20.0f / vl);
          }
          geometry::coupling::CouplingMomentumDeposit dep{};
          dep.pos = {lpos[i].x, lpos[i].y, lpos[i].z};
          dep.impulse = {v.x * cell_mass * kInjectGain,
                         v.y * cell_mass * kInjectGain,
                         v.z * cell_mass * kInjectGain};
          dep.radius = 1.5f * spacing;
          force_deposits.append(dep);
        }
        BKE_id_free(nullptr, lat_pc);
      }
    }
  }

  /* Pre-Solve Geometry Custom Effectors (`type == 0, stage == 0`). */
  bool has_post_geo_effector = false;
  for (const multi_physics_world::PhysicsCustomEffectorData &ce : eff.custom_effectors) {
    if (ce.enable && ce.type == 0 && ce.closure) {
      if (ce.stage == 0) {
        if (state_geo.has_volume()) {
          multi_physics_world::evaluate_physics_custom_effectors(
              params,
              eff.custom_effectors,
              0,
              state_geo,
              nullptr,
              world_state.last_time,
              freeze_sim ? 0.0f : (delta_time * time_scale));
          settings.force_upload_from_volume = true;
        }
        break;
      }
      if (ce.stage == 1) {
        has_post_geo_effector = true;
      }
    }
  }

  geometry::PyroCouplingInputs force_coupling_in{};
  const geometry::PyroCouplingInputs *effective_coupling_in = coupling_in;
  if (!force_deposits.is_empty()) {
    if (coupling_in != nullptr) {
      force_coupling_in = *coupling_in;
      for (size_t i = 0; i < coupling_in->num_thermal_deposits; ++i) {
        force_deposits.append(coupling_in->thermal_deposits[i]);
      }
    }
    force_coupling_in.thermal_deposits = force_deposits.data();
    force_coupling_in.num_thermal_deposits = size_t(force_deposits.size());
    effective_coupling_in = &force_coupling_in;
  }

  const float effective_step_dt = freeze_sim ? 0.0f : delta_time;
  geometry::PyroSolverStats stats;
  const bool ok = geometry::pyro_step_coupled(settings,
                                              effective_step_dt,
                                              world_state.step_index + 1,
                                              state_geo.get_volume(),
                                              solver_sources,
                                              &comb,
                                              force_shapings,
                                              solver_cols,
                                              out_vdb,
                                              effective_coupling_in,
                                              coupling_out,
                                              stats);
  report_profile_if_requested(stats);

  GeometrySet out_vol_geo;
  if (ok && out_vdb != nullptr) {
    out_vol_geo = GeometrySet::from_volume(out_vdb);
  }
  else {
    if (out_vdb != nullptr) {
      BKE_id_free(nullptr, out_vdb);
    }
    out_vol_geo = state_geo;
  }
  if (has_post_geo_effector) {
    multi_physics_world::evaluate_physics_custom_effectors(
        params,
        eff.custom_effectors,
        1,
        out_vol_geo,
        nullptr,
        world_state.last_time,
        effective_step_dt * time_scale);
  }

  if (!stats.pressure_converged) {
    params.error_message_add(NodeWarningType::Warning,
                             TIP_("Pyro pressure solve did not converge within max iterations"));
  }
  if (!stats.error_message.empty()) {
    params.error_message_add(NodeWarningType::Warning, stats.error_message.c_str());
  }

  world_state.present = true;
  world_state.step_index += 1;
  world_state.last_time += delta_time * time_scale;
  world_state.total_substeps += stats.internal_substeps;
  world_state.last_pressure_iterations = stats.pressure_iterations;

  /* Store only persistent simulation state at top level of World output so live per-frame
   * nodes (animated Colliders, Sources, Shaping) joined inside a Simulation Zone are never
   * shadowed by stale Frame-1 keys in NodeJoinBundle. Carry forward prior config under
   * PyroCarriedWorld as a fallback for graphs wired before Simulation Input. */
  BundlePtr carried_ptr = Bundle::create();
  Bundle &carried = carried_ptr.ensure_mutable_inplace();
  if (world_in) {
    if (const std::optional<BundleKey> kcw = BundleKey::from_str(pyro_world::key_carried_world)) {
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
      if (k == pyro_world::key_volume || k == pyro_world::key_state ||
          k == pyro_world::key_previous_colliders || k == pyro_world::key_carried_world)
      {
        continue;
      }
      carried.add_override(item.key, item.value);
    }
  }
  carried.ensure_owns_direct_data();

  BundlePtr world_out_ptr = Bundle::create();
  Bundle &w = world_out_ptr.ensure_mutable_inplace();
  pyro_world::bundle_set_val<GeometrySet>(w, pyro_world::key_volume, SOCK_GEOMETRY, out_vol_geo);
  pyro_world::write_pyro_state_to_bundle(w, world_state);
  pyro_world::bundle_set_nested(w, pyro_world::key_previous_colliders, std::move(out_prev_cols_ptr));
  pyro_world::bundle_set_nested(w, pyro_world::key_carried_world, std::move(carried_ptr));
  w.ensure_owns_direct_data();

  step_result.world_out = std::move(world_out_ptr);
  multi_physics_world::evaluate_physics_world_custom_effectors(
      params,
      eff.custom_effectors,
      1,
      step_result.world_out,
      world_state.last_time,
      effective_step_dt * time_scale);
  step_result.volume_geo = std::move(out_vol_geo);
  step_result.step_ms = float(
      std::chrono::duration<double, std::milli>(timeit::Clock::now() - domain_t0).count());
  return step_result;
}

static pyro_world::PyroDomainStepOptions extract_pyro_step_options(
    GeoNodeExecParams &params)
{
  pyro_world::PyroDomainStepOptions opts;
  opts.delta_time = std::max(0.0f, params.extract_input<float>("Delta Time"_ustr));
  opts.time_scale = std::max(0.0f, params.extract_input<float>("Time Scale"_ustr));
  opts.advection_method = params.extract_input<geometry::PyroAdvectionMethod>("Advection"_ustr);
  opts.advect_reflect = params.extract_input<bool>("Advection-Reflection"_ustr);
  opts.min_substeps = std::clamp(params.extract_input<int>("Min Substeps"_ustr), 1, 32);
  opts.max_substeps = std::clamp(
      params.extract_input<int>("Max Substeps"_ustr), opts.min_substeps, 32);
  opts.cfl_number = std::clamp(params.extract_input<float>("CFL Number"_ustr), 0.1f, 10.0f);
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
  const pyro_world::PyroDomainStepOptions opts = extract_pyro_step_options(params);

  if (multi_physics_world::is_world_output_deferred_to_multi_solver(params.node())) {
    if (world_in) {
      if (const std::optional<StringRef> bt = world_in->type();
          bt && *bt == multi_physics_world::world_bundle_type_name)
      {
        world_in = world_in->lookup_path<BundlePtr>(multi_physics_world::key_pyro).value_or(nullptr);
      }
      else if (const std::optional<BundlePtr> sub = world_in->lookup_path<BundlePtr>(
                   multi_physics_world::key_pyro);
               sub && *sub)
      {
        world_in = *sub;
      }
    }
    if (params.output_is_required("World"_ustr)) {
      BundlePtr deferred = multi_physics_world::make_deferred_pyro_world(std::move(world_in), opts);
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

  pyro_world::PyroDomainStepResult res = step_pyro_domain_impl(
      params, std::move(world_in), opts, {}, nullptr, nullptr, eff_bundles);
  if (params.output_is_required("World"_ustr)) {
    params.set_output("World"_ustr, std::move(res.world_out));
  }
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodePyroSolver"_ustr, GEO_NODE_PYRO_SOLVER);
  ntype.ui_name = "Pyro Solver";
  ntype.ui_description =
      "Simulate 3D sparse smoke, fire, combustion, and vorticity using the shared 8x8x8 "
      "CUDA/CPU MG-PCG engine";
  ntype.enum_name_legacy = "PYRO_SOLVER";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_pyro_solver_cc

namespace blender::nodes::pyro_world {

PyroDomainStepResult step_pyro_domain(GeoNodeExecParams &params,
                                      BundlePtr world_in,
                                      const PyroDomainStepOptions &opts,
                                      const Span<SharedColliderProxy> extra_colliders,
                                      const geometry::PyroCouplingInputs *coupling_in,
                                      geometry::PyroCouplingOutputs *coupling_out)
{
  return node_geo_pyro_solver_cc::step_pyro_domain_impl(
      params, std::move(world_in), opts, extra_colliders, coupling_in, coupling_out);
}

}  // namespace blender::nodes::pyro_world
