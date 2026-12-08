/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Pure standard-C++17 host-to-CUDA bridge for the Houdini-aligned GPU FLIP/APIC solver.
 *
 * IMPORTANT: This header is compiled by both MSVC (`flip_solver.cc`) and standalone `nvcc.exe`
 * (`flip_solver_cuda.cu`, which does not receive Blender's `BLI_*` / `BKE_*` include paths).
 * Keep this header 100% free of Blender headers and CUDA runtime macros.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace blender::geometry::cuda {

/** Layout-compatible with both `blender::float3` and CUDA `::float3` (12 bytes). */
struct FlipCudaVec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};
static_assert(sizeof(FlipCudaVec3) == 12, "FlipCudaVec3 must be 12 bytes");

/** Layout-compatible with both `blender::int3` and CUDA `::int3` (12 bytes). */
struct FlipCudaInt3 {
  int32_t x = 0;
  int32_t y = 0;
  int32_t z = 0;
};
static_assert(sizeof(FlipCudaInt3) == 12, "FlipCudaInt3 must be 12 bytes");

struct FlipCudaSolverConfig {
  /* Domain & uniform voxel transform. */
  FlipCudaVec3 domain_min = {-1.0f, -1.0f, -1.0f};
  FlipCudaVec3 domain_max = {1.0f, 1.0f, 1.0f};
  FlipCudaVec3 origin = {-1.0f, -1.0f, -1.0f};
  FlipCudaInt3 domain_min_cell = {-10, -10, -10};
  FlipCudaInt3 domain_max_cell = {10, 10, 10};
  uint8_t closed_bounds_mask = 0x3Fu;
  bool implicit_box_domain = true;
  bool dynamic_resize = true;
  float boundary_padding = 0.01f;

  float dx = 0.1f;
  float particle_spacing = 0.05f;
  float grid_scale = 2.0f;
  float particle_radius_scale = 1.2f;
  float classification_radius_scale = 0.75f;

  /* Time stepping. */
  float time_scale = 1.0f;
  bool adaptive_substeps = true;
  float cfl_number = 1.0f;
  float particle_cfl = 0.75f;
  int32_t min_substeps = 1;
  int32_t max_substeps = 16;

  /* Velocity transfer & Narrow Band (`0 = FLIP, 1 = APIC`; `0 = QuadraticBSpline, 1 = Trilinear`). */
  int8_t velocity_transfer = 0;
  int8_t transfer_kernel = 0;
  float flip_ratio = 0.95f;
  float velocity_smoothing = 0.1f;
  bool use_houdini_smoothing = false;
  bool enable_narrow_band = false;
  float narrow_band_width = 3.0f;

  /* Forces & surface tension. */
  FlipCudaVec3 gravity = {0.0f, 0.0f, -9.81f};
  float drag = 0.0f;
  float vorticity_confinement = 0.0f;
  float surface_tension = 0.0f;
  bool curvature_blur = true;
  float curvature_blur_radius = 1.0f;

  /* Pressure & waterline (`0 = Velocity, 1 = HydrostaticPressure`). */
  float density = 1000.0f;
  bool varying_density = false;
  int32_t pressure_max_iterations = 500;
  float pressure_tolerance = 1.0e-5f;
  bool use_multigrid_preconditioner = true;
  bool warm_start_pressure = true;
  bool wall_separation = true;
  float surface_extrapolation = 0.5f;
  bool enable_waterline = false;
  float waterline_height = 0.0f;
  FlipCudaVec3 waterline_origin = {0.0f, 0.0f, 0.0f};
  int8_t waterline_mode = 1;
  float waterline_band = 2.0f;

  /* Viscosity & slip. */
  float viscosity = 0.0f;
  bool varying_viscosity = false;
  bool pre_project_viscosity = true;
  int32_t viscosity_max_iterations = 200;
  float viscosity_tolerance = 1.0e-5f;
  bool enable_slip = false;
  float slip_scale = 0.1f;

  /* Reseeding, separation & droplets (`0 = Blend, 1 = KillOnDetection, 2 = KillAtFluid`). */
  bool reseeding = true;
  int32_t target_particles_per_cell = 8;
  int32_t min_particles_per_cell = 4;
  int32_t max_particles_per_cell = 12;
  float surface_oversampling = 1.5f;
  float oversampling_band = 1.0f;
  bool enable_particle_separation = false;
  int32_t separation_iterations = 1;
  float separation_amount = 1.0f;
  float separation_scale = 1.0985f;
  bool detect_droplets = false;
  float droplet_min_density = 0.5f;
  float droplet_max_density = 1.0f;
  int8_t droplet_behavior = 0;
  bool kill_outside_domain = true;
  bool reap_expired_particles = false;

  /* Collision (`0 = MoveOutsideSDF, 1 = SweptMeshAndSDF`) & stick. */
  int8_t particle_collision_mode = 1;
  bool enable_stick = false;
  float stick_scale = 0.1f;
  float stick_cells = 1.0f;
  float stick_bias = 0.5f;

  /* Attributes, extrapolation & VDB output flags. */
  bool enable_id = true;
  bool enable_age = false;
  bool enable_vorticity = false;
  bool enable_rest = false;
  bool dual_rest = true;
  float rest_frame_delay = 50.0f;
  int32_t extrapolation_layers = 3;
  bool auto_extrapolate_cfl = true;
  bool export_surface_tiles = false;
  bool export_velocity_tiles = false;
  bool export_pressure_tiles = false;
  int32_t max_particles_cap = 25000000;
  uint32_t random_seed = 0;
};

struct FlipCudaCustomFloatChannel {
  std::string name;
  std::vector<float> values;
};

struct FlipCudaCustomVec3Channel {
  std::string name;
  std::vector<FlipCudaVec3> values;
};

/** Host-side particle SoA payload uploaded once at frame start and downloaded once at frame end. */
struct FlipCudaParticlesIO {
  std::vector<FlipCudaVec3> positions;
  std::vector<FlipCudaVec3> velocities;
  std::vector<int64_t> ids;
  std::vector<int32_t> source_indices;

  std::vector<FlipCudaVec3> apic_cx;
  std::vector<FlipCudaVec3> apic_cy;
  std::vector<FlipCudaVec3> apic_cz;

  std::vector<float> radii;
  std::vector<float> ages;
  std::vector<float> lives;
  std::vector<float> vorticities;
  std::vector<float> viscosities;
  std::vector<float> densities;
  std::vector<float> divergences;
  std::vector<float> droplets;
  std::vector<float> underresolved;
  std::vector<float> ballistics;
  std::vector<FlipCudaVec3> rest;
  std::vector<FlipCudaVec3> rest2;

  std::vector<FlipCudaCustomFloatChannel> paired_floats;
  std::vector<FlipCudaCustomVec3Channel> paired_vec3s;

  int64_t next_id = 0;
  int32_t sim_frame = 0;
  float rest_ratio = 0.0f;
  float rest2_ratio = 0.5f;
  bool initialized = false;
};

/** Animated or static triangulated surface collider uploaded to VRAM for per-substep GPU evaluation. */
struct FlipCudaMeshColliderIO {
  bool enabled = false;
  bool animated = false;
  uint64_t static_cache_key = 0;
  float default_thickness = 0.0f;
  float default_friction = 0.0f;
  float default_bounce = 0.0f;
  float default_stick = 0.0f;
  bool default_kill = false;
  float max_speed = 0.0f;
  FlipCudaVec3 bounds_min = {0.0f, 0.0f, 0.0f};
  FlipCudaVec3 bounds_max = {0.0f, 0.0f, 0.0f};

  std::vector<FlipCudaVec3> previous_positions;
  std::vector<FlipCudaVec3> current_positions;
  std::vector<FlipCudaVec3> vertex_velocities;
  std::vector<FlipCudaInt3> triangles;

  /* Optional per-triangle overrides (empty when uniform defaults apply). */
  std::vector<float> tri_friction;
  std::vector<float> tri_bounce;
  std::vector<float> tri_stick;
  std::vector<float> tri_thickness;
  std::vector<uint8_t> tri_kill;
};

/**
 * Serialized 8x8x8 sparse tile fields (`512` values per tile in `lx + 8*ly + 64*lz` order)
 * for transferring Narrow-Band state, boundary/domain/collider VDBs, and frame-end VDB outputs.
 */
struct FlipCudaSparseTilesIO {
  std::vector<FlipCudaInt3> tile_coords;

  /* State & output fields (`512 * tile_coords.size()` elements when non-empty). */
  std::vector<float> phi_surface;
  std::vector<float> vel_u;
  std::vector<float> vel_v;
  std::vector<float> vel_w;
  std::vector<float> pressure;

  /* Domain, collider VDB & boundary flow fields (`512 * tile_coords.size()` when non-empty). */
  std::vector<float> phi_domain;
  std::vector<float> phi_solid_vdb;
  std::vector<FlipCudaVec3> solid_vel_vdb;
  std::vector<float> phi_source;
  std::vector<float> phi_sink;
  std::vector<float> phi_velsurface;
  std::vector<float> phi_guidingsurface;
  std::vector<float> phi_pressuresurface;
  std::vector<FlipCudaVec3> boundary_vel;
  std::vector<float> boundary_pressure;
  std::vector<FlipCudaVec3> force_vec;

  /* Paired Narrow-Band attribute tile buffers. */
  std::vector<FlipCudaCustomFloatChannel> paired_scalar_tiles;
  std::vector<FlipCudaCustomVec3Channel> paired_vec3_tiles;
};

struct FlipCudaStepStats {
  double gpu_total_ms = 0.0;
  double particle_binning_ms = 0.0;
  double separation_ms = 0.0;
  double narrow_band_ms = 0.0;
  double reseeding_ms = 0.0;
  double collider_ms = 0.0;
  double p2g_ms = 0.0;
  double extrapolation_ms = 0.0;
  double gravity_ms = 0.0;
  double surface_tension_ms = 0.0;
  double viscosity_ms = 0.0;
  double pressure_build_ms = 0.0;
  double pressure_solve_ms = 0.0;
  double pressure_project_ms = 0.0;
  double g2p_ms = 0.0;
  double advection_ms = 0.0;
  double grid_advection_ms = 0.0;

  int32_t active_tiles = 0;
  int32_t fluid_cells = 0;
  int32_t narrow_band_cells = 0;
  int32_t internal_substeps = 0;
  int32_t particles_seeded = 0;
  int32_t particles_culled = 0;
  int32_t particles_killed_sink = 0;
  int32_t particles_killed_domain = 0;
  int32_t particles_killed_droplet = 0;
  int32_t droplet_count = 0;
  int32_t collider_particles_projected = 0;

  int32_t pressure_iterations = 0;
  double pressure_relative_residual = 0.0;
  double mean_div_before = 0.0;
  double mean_div_after = 0.0;
  double max_div_before = 0.0;
  double max_div_after = 0.0;

  int32_t viscosity_iterations = 0;
  double viscosity_relative_residual = 0.0;

  bool pressure_converged = true;
  bool viscosity_converged = true;
  bool pressure_breakdown = false;
  bool viscosity_breakdown = false;
  bool cfl_clamped = false;
  bool collider_cfl_clamped = false;
  bool particle_undersampled = false;
};

/** Return true if a supported CUDA device (>= sm_70) is present and initialized. */
bool flip_solver_cuda_is_available();

/**
 * Execute one full frame (`frame_dt`, dynamically substepped on GPU) of the Houdini-aligned
 * block-sparse FLIP/APIC solver in VRAM.
 */
bool flip_solver_cuda_step(const FlipCudaSolverConfig &config,
                           float frame_dt,
                           FlipCudaParticlesIO &io_particles,
                           const FlipCudaSparseTilesIO *input_tiles,
                           const FlipCudaMeshColliderIO *mesh_collider,
                           FlipCudaSparseTilesIO *r_output_tiles,
                           FlipCudaStepStats *r_stats,
                           std::string &r_error);

}  // namespace blender::geometry::cuda
