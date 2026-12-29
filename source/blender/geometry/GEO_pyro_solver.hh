/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Shared 8x8x8 Block-Sparse CUDA/CPU 3D Pyro Solver used by both Geometry Nodes
 * (`Pyro Solver` / `Pyro Dynamics`) and GTE (`Image Process` 3D Pyro).
 */

#pragma once

#include <cstdint>
#include <string>

#include "BLI_array.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_vector.hh"

#include "GEO_multi_physics_coupling.hh"

namespace blender {
struct Mesh;
struct PointCloud;
struct Volume;
}  // namespace blender

namespace blender::geometry {

enum PyroClosedBoundsMask {
  PYRO_BOUND_NONE = 0,
  PYRO_BOUND_NEG_X = 1 << 0,
  PYRO_BOUND_POS_X = 1 << 1,
  PYRO_BOUND_NEG_Y = 1 << 2,
  PYRO_BOUND_POS_Y = 1 << 3,
  PYRO_BOUND_NEG_Z = 1 << 4,
  PYRO_BOUND_POS_Z = 1 << 5,
  PYRO_BOUND_ALL_CLOSED = 0x3F,
};

enum class PyroAdvectionMethod : int {
  SemiLagrangian = 0,
  MacCormack = 1,
};

enum class PyroSourceMode : int {
  Add = 0,
  Maximum = 1,
  Set = 2,
};

enum class PyroShapeType : int {
  Sphere = 0,
  Box = 1,
  Mesh = 2,
  PointCloud = 3,
  Volume = 4,
  Burst = 5,
};

enum class PyroCollisionMotionMode : int {
  Auto = 0,
  Static = 1,
  Animated = 2,
};

struct PyroSourceInput {
  bool enabled = true;
  PyroShapeType shape = PyroShapeType::Sphere;
  PyroSourceMode mode = PyroSourceMode::Add;
  bool continuous = true;
  bool is_first_step = false;

  float3 center = float3(0.0f);
  float3 radius = float3(0.35f);

  float density = 1.0f;
  float temperature = 1.5f;
  float fuel = 1.0f;
  float flame = 0.0f;
  float divergence = 0.0f;
  float3 velocity = float3(0.0f);
  float radial_speed = 0.0f;

  float noise_amount = 0.25f;
  float noise_scale = 4.0f;
  float noise_speed = 1.0f;
  float seed = 0.0f;
  float falloff = 0.35f;
  float shell_thickness = 0.0f;

  const Mesh *mesh = nullptr;
  const PointCloud *pointcloud = nullptr;
  const Volume *volume = nullptr;

  /* Burst emitter fields (used when shape == PyroShapeType::Burst). */
  int burst_preset = 0;
  float3 burst_origin = float3(0.0f, 0.0f, 0.3f);
  int burst_start_frame = 1;
  int burst_duration = 6;
  int burst_seed = 23;
  int burst_fragments = 12;
  float burst_scale = 0.78f;
  float burst_tilt = 14.0f;
  float burst_spread = 0.81f;
  float burst_impulse = 0.88f;
  float burst_smoke = 1.07f;
  float burst_fire = 0.70f;
  float burst_breakup = 1.32f;
  float burst_afterburn = 1.0f;
  int burst_centers = 3;
  int burst_stagger = 2;
  float burst_center_spread = 0.04f;
  int burst_trail_count = 11;
  int burst_trail_life = 9;
  float burst_trail_smoke = 0.42f;
  float burst_flame_life = 1.78f;
  float burst_burn_expansion = 0.70f;
  float burst_shredding = 5.0f;
  float burst_micro_detail = 1.14f;
};

struct PyroCombustionSettings {
  bool enabled = true;
  float ignition_temp = 0.8f;
  float burn_rate = 3.0f;
  float burn_efficiency = 0.9f;
  float fuel_inefficiency = 0.05f;
  float heat_emit = 4.0f;
  float smoke_emit = 1.5f;
  float soot_threshold = 0.1f;
  float expansion_rate = 1.8f;
  float div_scale = 0.25f;
  float flame_emit = 1.5f;
  float flame_decay = 4.0f;
  float cooling_rate = 0.5f;
  float ambient_temp = 0.0f;
};

struct PyroShapingSettings {
  /* Buoyancy */
  bool enable_buoyancy = true;
  float buoyancy_lift = 3.5f;
  float thermal_roll = 0.0f;
  float thermal_radius = 0.0f;
  float density_weight = 0.4f;
  float3 up_axis = float3(0.0f, 0.0f, 1.0f);

  /* Vorticity confinement */
  bool enable_vorticity = true;
  float vorticity = 0.35f;

  /* Multi-octave curl turbulence */
  bool enable_turbulence = false;
  float turbulence_strength = 0.0f;
  float turbulence_scale = 1.2f;
  int turbulence_octaves = 3;
  float turbulence_roughness = 0.5f;
  float turbulence_speed = 1.0f;
  float turbulence_influence_temp = 0.0f;
  float turbulence_influence_density = 0.5f;

  /* Houdini toHat wispy disturbance */
  bool enable_disturbance = false;
  float disturbance_strength = 0.0f;
  float disturbance_scale = 2.0f;
  float disturbance_threshold = 0.02f;
  int disturbance_octaves = 2;
  bool disturbance_rotate_only = true;
  bool disturbance_density_edge = true;
  float shredding = 0.0f;
  float micro_detail = 1.0f;

  /* Dissipation */
  bool enable_dissipation = true;
  float density_dissipation = 0.15f;
  float temperature_dissipation = 0.35f;
  float fuel_dissipation = 0.0f;
  float flame_dissipation = 1.5f;
  float velocity_dissipation = 0.02f;
};

struct PyroColliderInput {
  bool enabled = true;
  const Mesh *mesh = nullptr;
  const Mesh *previous_mesh = nullptr;
  const Volume *volume = nullptr;
  PyroCollisionMotionMode motion_mode = PyroCollisionMotionMode::Auto;
  float solid_offset = 0.0f;
  float friction = 0.0f;
  float voxel_size = 0.0f;
};

struct PyroSolverSettings {
  float3 domain_min = float3(-2.0f, -2.0f, 0.0f);
  float3 domain_max = float3(2.0f, 2.0f, 4.0f);
  float voxel_size = 0.05f;
  int closed_bounds_mask = PYRO_BOUND_NONE;
  bool clip_to_domain = true;

  bool ground_collision = false;
  int ground_axis = 2; /* 1 = +Y up (GTE), 2 = +Z up (GN) */
  float ground_height = 0.0f;

  float time_scale = 1.0f;
  int min_substeps = 1;
  int max_substeps = 4;
  float cfl_number = 1.5f;
  PyroAdvectionMethod advection_method = PyroAdvectionMethod::MacCormack;
  bool advect_reflect = true;

  bool do_advect = true;
  bool do_project = true;
  int pressure_max_iterations = 150;
  float pressure_tolerance = 1.0e-4f;
  bool use_multigrid = true;
  bool warm_start_pressure = true;

  int tile_padding = 1;
  float prune_density_eps = 1.0e-5f;
  float prune_temp_eps = 1.0e-4f;
  float prune_fuel_eps = 1.0e-5f;
  float prune_flame_eps = 1.0e-5f;
  float prune_vel_eps = 1.0e-4f;

  bool use_gpu = true;
  bool use_persistent_cache = true;
  uint64_t cache_key = 0;
  bool reset_cache = false;
  bool force_upload_from_volume = false;
  float simulation_time = 0.0f;

  bool export_vel_grid = true;
  bool export_fuel_flame_grids = true;
  bool export_divergence_pressure_grids = false;
  bool interactive_mode = false;
};

struct PyroSolverStats {
  int active_tiles = 0;
  int active_voxels = 0;
  int grid_x = 0;
  int grid_y = 0;
  int grid_z = 0;
  int internal_substeps = 0;
  int pressure_iterations = 0;
  double pressure_relative_residual = 0.0;
  double mid_divergence_after_project = 0.0;
  double max_divergence_after_project = 0.0;
  double max_speed = 0.0;
  double max_density = 0.0;
  double max_temperature = 0.0;
  double vram_bytes_allocated = 0.0;
  double total_ms = 0.0;
  double pressure_solve_ms = 0.0;
  double proj_pre_ms = 0.0;
  double proj_mid_ms = 0.0;
  double proj_fin_ms = 0.0;
  double proj_asm_ms = 0.0;
  double proj_coarse_ms = 0.0;
  double proj_pcg_ms = 0.0;
  double advect_ms = 0.0;
  double topo_ms = 0.0;
  double sync_ms = 0.0;
  double vdb_io_ms = 0.0;
  double h2d_bytes = 0.0;
  double d2h_bytes = 0.0;
  bool pressure_converged = true;
  bool gpu_used = false;
  bool gpu_fallback = false;
  std::string error_message;
};

/* -------------------------------------------------------------------- */
/* GTE Compact AABB Bridge & Direct Micro-Solver API                    */
/* -------------------------------------------------------------------- */

struct PyroCompactVolumeDesc {
  int virtual_res = 96;
  int3 grid_origin = int3(0, 0, 0);
  int3 active_res = int3(0, 0, 0);
  bool ground_collision = true;
  float ground_height = 0.05f;
  int boundary_mode = 0;
};

struct PyroCompactFieldsHost {
  int virtual_res = 96;
  int3 grid_origin = int3(0, 0, 0);
  int3 active_res = int3(0, 0, 0);
  Vector<float> density;
  Vector<float> temperature;
  Vector<float> flame;
  Vector<float> fuel;
  Vector<float> velocity; /* 3 * N interleaved floats if exported */
};

enum class PyroGteOpType : int {
  EnsureInit = 0,
  Emit = 1,
  Combustion = 2,
  Buoyancy = 3,
  Turbulence = 4,
  Disturbance = 5,
  Dissipate = 6,
  Advect = 7,
  StepSolver = 8,
};

struct PyroGteOpParams {
  float dt = 1.0f / 24.0f;
  float sim_time = 0.0f;

  /* Emit */
  int emit_shape = 0; /* 0 = sphere, 1 = box */
  int emit_mode = 0;  /* 0 = add, 1 = max, 2 = set */
  float3 emit_center = float3(0.5f, 0.25f, 0.5f);
  float3 emit_radius = float3(0.12f, 0.12f, 0.12f);
  float emit_density = 1.0f;
  float emit_temp = 1.5f;
  float emit_fuel = 1.0f;
  float3 emit_vel = float3(0.0f);
  float emit_radial_vel = 0.0f;
  float emit_noise_amp = 0.25f;
  float emit_noise_freq = 6.0f;
  float emit_noise_seed = 0.0f;
  float emit_falloff = 0.35f;

  /* Combustion */
  float comb_ignition_temp = 0.8f;
  float comb_burn_rate = 3.0f;
  float comb_smoke_emit = 1.5f;
  float comb_heat_emit = 4.0f;
  float comb_expansion = 1.5f;
  float comb_flame_decay = 4.0f;

  /* Buoyancy */
  float buoy_lift = 3.5f;
  float buoy_smoke_weight = 0.4f;
  float buoy_ambient_temp = 0.0f;
  float3 buoy_dir = float3(0.0f, 1.0f, 0.0f);

  /* Turbulence */
  float turb_strength = 0.25f;
  float turb_scale = 3.5f;
  float turb_roughness = 0.5f;
  int turb_octaves = 3;
  float turb_speed = 1.0f;
  float turb_influence_temp = 0.0f;
  float turb_influence_density = 0.5f;

  /* Disturbance */
  float dist_strength = 0.45f;
  float dist_scale = 5.0f;
  float dist_threshold = 0.02f;
  int dist_octaves = 2;
  bool dist_rotate_only = true;

  /* Dissipate / Step */
  float vel_dissipation = 0.0f;
  float field_dissipation = 0.05f;
  float temp_cooling = 0.45f;
  float fuel_dissipation = 0.0f;
  float flame_dissipation = 0.0f;

  /* StepSolver */
  bool do_advect = true;
  bool do_project = true;
  bool use_maccormack = true;
  bool advect_reflect = true;
  int substeps = 1;
  float vorticity = 0.35f;
  int proj_iters = 2;
};

/** Returns true if CUDA 12.8 device is initialized and ready for Pyro. */
bool pyro_cuda_is_available();

/** Returns true if `volume` carries BIKINI Pyro simulation metadata. */
bool pyro_volume_has_sim_tag(const Volume *volume);

/** Discard persistent GPU session buffers associated with `cache_key`. */
void pyro_solver_reset_cache_key(uint64_t cache_key);

/** Free all persistent CUDA/CPU pyro session caches (safe on exit/undo/file-open). */
void pyro_solver_free_session_caches();

/** Step modular GN Pyro simulation via GTE's 16B FP16 sparse brick pool CUDA backend. */
bool pyro_brick_pool_step(const PyroSolverSettings &settings,
                          float delta_time,
                          int frame_index,
                          const Volume *in_state_vol,
                          Span<PyroSourceInput> sources,
                          const PyroCombustionSettings *combustion,
                          Span<PyroShapingSettings> shapings,
                          Span<PyroColliderInput> colliders,
                          Volume *out_state_vol,
                          PyroSolverStats &r_stats);

/**
 * Extract host-resident 8x8x8 sparse `MultiCudaFieldView` and/or RBD blast/drag wrenches
 * from the active `PyroBrickPoolDisplaySource` on `out_state_vol` (readback occurs only when
 * `want_field_view` or `num_rbd_bodies > 0`).
 */
bool pyro_brick_pool_extract_coupling_outputs(const Volume &out_state_vol,
                                              const PyroSolverSettings &settings,
                                              const PyroCouplingInputs *coupling_in,
                                              PyroCouplingOutputs *coupling_out);

/** Discard persistent brick-pool session associated with `cache_key`. */
void pyro_brick_pool_reset_cache_key(uint64_t cache_key);

/** Drain background snapshot worker and free all brick-pool sessions/caches. */
void pyro_brick_pool_free_all();

/** Step modular GN Pyro simulation (outputs OpenVDB grids onto `out_state_vol`). */
bool pyro_solver_step(const PyroSolverSettings &settings,
                      float delta_time,
                      const Volume *in_state_vol,
                      Span<PyroSourceInput> sources,
                      const PyroCombustionSettings *combustion,
                      Span<PyroShapingSettings> shapings,
                      Span<PyroColliderInput> colliders,
                      Volume *out_state_vol,
                      PyroSolverStats &r_stats);

/**
 * Step modular GN Pyro simulation with optional 2-way multi-physics coupling
 * (GPU-to-GPU FLIP liquid boundary, Vellum/FLIP thermal deposits, Pyro -> RBD blast/drag
 * wrenches, and zero-copy GPU `MultiCudaFieldView` export). Routes to the shared CUDA
 * `pyro_solver_step` path whenever coupling is active so `gte_pyro_pool.dll` stays untouched.
 */
bool pyro_step_coupled(const PyroSolverSettings &settings,
                       float delta_time,
                       int frame_index,
                       const Volume *in_state_vol,
                       Span<PyroSourceInput> sources,
                       const PyroCombustionSettings *combustion,
                       Span<PyroShapingSettings> shapings,
                       Span<PyroColliderInput> colliders,
                       Volume *out_state_vol,
                       const PyroCouplingInputs *coupling_in,
                       PyroCouplingOutputs *coupling_out,
                       PyroSolverStats &r_stats);

/** Execute a GTE 3D Pyro micro-op or full step on the shared sparse CUDA/CPU backend. */
bool pyro_gte_execute_op(uint64_t session_key,
                         PyroGteOpType op,
                         const PyroGteOpParams &params,
                         const PyroCompactVolumeDesc &desc,
                         const PyroCompactFieldsHost *optional_seed_fields,
                         PyroCompactFieldsHost *out_display_fields,
                         bool export_display,
                         bool export_fuel_vel,
                         bool use_gpu,
                         PyroSolverStats *r_stats = nullptr);

/** Export tight-AABB display fields from an existing GTE CUDA/CPU session. */
bool pyro_gte_export_display(uint64_t session_key,
                             const PyroCompactVolumeDesc &desc,
                             PyroCompactFieldsHost &out_display_fields,
                             bool export_fuel_vel,
                             bool use_gpu);

}  // namespace blender::geometry
