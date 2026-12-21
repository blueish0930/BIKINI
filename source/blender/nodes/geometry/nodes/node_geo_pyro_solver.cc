/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "BKE_compute_contexts.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_object.hh"
#include "BKE_pointcloud.hh"
#include "BKE_volume.hh"

#include "BLI_hash.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"

#include "DEG_depsgraph_query.hh"

#include "DNA_mesh_types.h"
#include "DNA_object_types.h"
#include "DNA_pointcloud_types.h"
#include "DNA_volume_types.h"

#include "GEO_join_geometries.hh"
#include "GEO_pyro_solver.hh"

#include "NOD_geometry_nodes_pyro_bundles.hh"

#include "node_geo_pyro_world.hh"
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
    {0, nullptr, 0, nullptr, nullptr},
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

  {
    auto &exp = b.add_panel("Export"_ustr)
                    .default_closed(true)
                    .description("Optional simulation grids exported to the output Volume");
    exp.add_input<decl::Bool>("Export Velocity"_ustr)
        .default_value(true)
        .description("Export the simulated velocity vector grid to the output Volume");
    exp.add_input<decl::Bool>("Export Fuel & Flame"_ustr)
        .default_value(true)
        .description("Export the fuel and flame scalar grids to the output Volume");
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

static void node_geo_exec(GeoNodeExecParams params)
{
  BundlePtr world_in = params.extract_input<BundlePtr>("World"_ustr);
  GeometrySet vol_in;

  pyro_world::PyroWorldExtracted world_ext = pyro_world::extract_pyro_world(world_in.get());

  /* Prefer direct Volume input if populated; otherwise take Volume carried inside World. */
  GeometrySet state_geo = (!vol_in.is_empty() && vol_in.has_volume()) ? std::move(vol_in) :
                                                                         world_ext.volume;

  const float delta_time = std::max(0.0f, params.extract_input<float>("Delta Time"_ustr));
  const float time_scale = std::max(0.0f, params.extract_input<float>("Time Scale"_ustr));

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
  settings.advection_method = params.extract_input<geometry::PyroAdvectionMethod>(
      "Advection"_ustr);
  settings.advect_reflect = params.extract_input<bool>("Advection-Reflection"_ustr);
  settings.min_substeps = std::clamp(params.extract_input<int>("Min Substeps"_ustr), 1, 32);
  settings.max_substeps = std::clamp(
      params.extract_input<int>("Max Substeps"_ustr), settings.min_substeps, 32);
  settings.cfl_number = std::clamp(params.extract_input<float>("CFL Number"_ustr), 0.1f, 10.0f);
  settings.do_advect = true;
  settings.do_project = true;

  settings.pressure_max_iterations = std::clamp(
      params.extract_input<int>("Pressure Iterations"_ustr), 1, 2000);
  settings.pressure_tolerance = 1.0e-4f;
  settings.use_multigrid = true;
  settings.warm_start_pressure = true;

  settings.use_gpu = true;
  settings.use_persistent_cache = true;
  settings.export_vel_grid = params.extract_input<bool>("Export Velocity"_ustr);
  settings.export_fuel_flame_grids = params.extract_input<bool>("Export Fuel & Flame"_ustr);
  settings.export_divergence_pressure_grids = false;
  settings.interactive_mode = false;
  if (std::getenv("BLENDER_PYRO_INTERACTIVE") != nullptr &&
      std::getenv("BLENDER_PYRO_INTERACTIVE")[0] == '1')
  {
    settings.interactive_mode = true;
  }

  pyro_world::PyroStateData world_state = world_ext.state;
  const bool has_sim_tag = geometry::pyro_volume_has_sim_tag(state_geo.get_volume());
  const bool is_first_step = world_state.present ? (world_state.step_index == 0) : !has_sim_tag;
  settings.cache_key = compute_solver_cache_key(params);
  settings.reset_cache = is_first_step;
  settings.simulation_time = world_state.present ? world_state.last_time : 0.0f;

  /* Convert sources */
  Vector<geometry::PyroSourceInput> solver_sources;
  for (const pyro_world::PyroSourceData &s : world_ext.sources) {
    if (!s.enable) {
      continue;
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
    else if (s.shape == 0 && (has_mesh || has_pts || has_vol)) {
      if (has_vol) {
        si.shape = geometry::PyroShapeType::Volume;
        si.volume = src_vol;
      }
      else if (has_mesh) {
        si.shape = geometry::PyroShapeType::Mesh;
        si.mesh = src_mesh;
      }
      else {
        si.shape = geometry::PyroShapeType::PointCloud;
        si.pointcloud = src_pts;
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
  out_prev_cols.ensure_owns_direct_data();

  const Volume *in_vdb = state_geo.get_volume();
  Volume *out_vdb = BKE_id_new_nomain<Volume>("Pyro Volume");

  geometry::PyroSolverStats stats;
  bool ok = false;
  const bool use_brick_pool = !has_volume_only_collider &&
                              (std::getenv("GN_PYRO_DISABLE_BRICK_SOLVER") == nullptr);
  if (use_brick_pool) {
    ok = geometry::pyro_brick_pool_step(settings,
                                        delta_time,
                                        world_state.step_index + 1,
                                        in_vdb,
                                        solver_sources,
                                        &comb,
                                        world_ext.shapings,
                                        solver_cols,
                                        out_vdb,
                                        stats);
  }
  if (!ok) {
    ok = geometry::pyro_solver_step(settings,
                                    delta_time,
                                    in_vdb,
                                    solver_sources,
                                    &comb,
                                    world_ext.shapings,
                                    solver_cols,
                                    out_vdb,
                                    stats);
  }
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

  if (params.output_is_required("World"_ustr)) {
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
    params.set_output("World"_ustr, std::move(world_out_ptr));
  }

  (void)out_vol_geo;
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
