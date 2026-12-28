/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Public Houdini-aligned SOP/DOP FLIP liquid solver interface.
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "BLI_math_vector_types.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "GEO_multi_physics_coupling.hh"

namespace blender {
struct Mesh;
struct PointCloud;
struct Volume;
namespace bke {
class PointCloudGpuDisplaySource;
}
}  // namespace blender

namespace blender::geometry::cuda {
struct FlipCudaResidentFluidHandle;
}  // namespace blender::geometry::cuda

namespace blender::geometry {

/** Canonical OpenVDB grid names and PointCloud/Mesh attribute names shared across FLIP modules. */
namespace flip_names {

/* Simulation & Container OpenVDB grids. */
inline constexpr StringRefNull grid_surface = "surface";
inline constexpr StringRefNull grid_vel = "vel";
inline constexpr StringRefNull grid_pressure = "pressure";
inline constexpr StringRefNull grid_domain = "domain";
inline constexpr StringRefNull grid_collision = "collision";
inline constexpr StringRefNull grid_collision_vel = "collisionvel";
inline constexpr StringRefNull grid_force = "force";

/* Boundary OpenVDB grids authored by FLIP Boundary onto Stream 0. */
inline constexpr StringRefNull grid_source = "source";
inline constexpr StringRefNull grid_sink = "sink";
inline constexpr StringRefNull grid_vel_surface = "velsurface";
inline constexpr StringRefNull grid_guiding_surface = "guidingsurface";
inline constexpr StringRefNull grid_pressure_surface = "pressuresurface";
inline constexpr StringRefNull grid_boundary_vel = "boundary_vel";
inline constexpr StringRefNull grid_boundary_pressure = "boundary_pressure";

/* Canonical Blender PointCloud attributes (with Houdini auto-read fallback aliases). */
inline constexpr StringRefNull attr_position = "position";
inline constexpr StringRefNull attr_velocity = "velocity";
inline constexpr StringRefNull attr_velocity_houdini = "v";
inline constexpr StringRefNull attr_radius = "radius";
inline constexpr StringRefNull attr_pscale_houdini = "pscale";
inline constexpr StringRefNull attr_id = "id";
inline constexpr StringRefNull attr_apic_cx = "apic_cx";
inline constexpr StringRefNull attr_apic_cy = "apic_cy";
inline constexpr StringRefNull attr_apic_cz = "apic_cz";
inline constexpr StringRefNull attr_apic_lx_houdini = "Lx";
inline constexpr StringRefNull attr_apic_ly_houdini = "Ly";
inline constexpr StringRefNull attr_apic_lz_houdini = "Lz";
inline constexpr StringRefNull attr_age = "age";
inline constexpr StringRefNull attr_life = "life";
inline constexpr StringRefNull attr_vorticity = "vorticity";
inline constexpr StringRefNull attr_viscosity = "viscosity";
inline constexpr StringRefNull attr_density = "density";
inline constexpr StringRefNull attr_massdensity_houdini = "massdensity";
inline constexpr StringRefNull attr_divergence = "divergence";
inline constexpr StringRefNull attr_droplet = "droplet";
inline constexpr StringRefNull attr_underresolved = "underresolved";
inline constexpr StringRefNull attr_ballistic = "ballistic";
inline constexpr StringRefNull attr_sourced = "sourced";
inline constexpr StringRefNull attr_rest = "rest";
inline constexpr StringRefNull attr_rest2 = "rest2";

/* Surface collider face/point attributes authored by FLIP Collide. */
inline constexpr StringRefNull attr_collider_id = "collider_id";
inline constexpr StringRefNull attr_collider_friction = "collider_friction";
inline constexpr StringRefNull attr_collider_bounce = "collider_bounce";
inline constexpr StringRefNull attr_collider_stick = "collider_stick";
inline constexpr StringRefNull attr_collider_thickness = "collider_thickness";
inline constexpr StringRefNull attr_collider_kill = "collider_kill";

}  // namespace flip_names

enum class FlipResolutionMode : int8_t {
  Manual = 0,
  ParticleRelative = 1,
};

enum class FlipVelocityTransfer : int8_t {
  FLIP = 0,
  APIC = 1,
};

enum class FlipTransferKernel : int8_t {
  QuadraticBSpline = 0,
  Trilinear = 1,
};

enum class FlipCollisionMode : int8_t {
  Disabled = 0,
  Static = 1,
  Animated = 2,
};

enum class FlipColliderMotionSource : int8_t {
  PreviousGeometry = 0,
  VelocityAttribute = 1,
};

enum class FlipParticleCollisionMode : int8_t {
  MoveOutsideSDF = 0,
  SweptMeshAndSDF = 1,
};

enum class FlipDropletBehavior : int8_t {
  BlendWithFluid = 0,
  KillOnDetection = 1,
  KillAtFluid = 2,
};

enum class FlipWaterlineMode : int8_t {
  Velocity = 0,
  HydrostaticPressure = 1,
};

enum class FlipBoundaryRole : int8_t {
  Source = 0,
  Sink = 1,
};

enum class FlipBoundaryConditionType : int8_t {
  None = 0,
  Velocity = 1,
  Pressure = 2,
};

enum FlipClosedBoundsMask : uint8_t {
  FLIP_BOUND_X_NEG = (1u << 0),
  FLIP_BOUND_X_POS = (1u << 1),
  FLIP_BOUND_Y_NEG = (1u << 2),
  FLIP_BOUND_Y_POS = (1u << 3),
  FLIP_BOUND_Z_NEG = (1u << 4),
  FLIP_BOUND_Z_POS = (1u << 5),
  /** Closed floor and 4 side walls, open +Z top (Houdini tank default in Z-up space). */
  FLIP_BOUND_TANK_OPEN_TOP = 0x1Fu,
  /** All 6 domain box faces closed. */
  FLIP_BOUND_ALL_CLOSED = 0x3Fu,
};

struct FlipCollisionSettings {
  FlipCollisionMode mode = FlipCollisionMode::Disabled;
  FlipColliderMotionSource motion_source = FlipColliderMotionSource::PreviousGeometry;
  float thickness = 0.0f;
  float friction = 0.0f;
  float bounce = 0.0f;
  float stick = 0.0f;
  float velocity_scale = 1.0f;
  bool kill_particles = false;
  bool use_volume_collide = true;
  bool use_surface_collide = true;
};

struct FlipColliderInput {
  /** Realized triangle mesh collider(s) (may carry per-face `collider_*` attributes). */
  const Mesh *current_mesh = nullptr;
  /** Matching previous-frame mesh when `motion_source == PreviousGeometry`. */
  const Mesh *previous_mesh = nullptr;
  /** Optional Volume containing `collision` SDF (< 0 inside solid) and `collisionvel` VDBs. */
  const Volume *collision_volume = nullptr;
  std::string velocity_attribute = "velocity";
  FlipCollisionSettings settings;
};

struct FlipVolumeInputs {
  /** Persisted simulation state Volume (`surface`, `vel`, `pressure`, and paired NB VDBs). */
  const Volume *state_volume = nullptr;
  /** Optional custom non-box container `domain` SDF (< 0 inside container). */
  const Volume *domain_volume = nullptr;
  /** Live boundary flow Volume (`source`, `sink`, `velsurface`, `pressuresurface`, etc.). */
  const Volume *boundary_volume = nullptr;
  /** Optional external force/acceleration Volume (`force` or `vel` vector VDB). */
  const Volume *force_volume = nullptr;
};

struct FlipVolumeOutputs {
  /** Pre-allocated Volume populated with `surface`, `vel`, `pressure`, and paired NB VDBs. */
  Volume *output_volume = nullptr;
};

struct FlipSolverSettings {
  /* Domain & Resolution. */
  float3 domain_min = float3(-1.0f);
  float3 domain_max = float3(1.0f);
  uint8_t closed_bounds_mask = FLIP_BOUND_ALL_CLOSED;
  bool implicit_box_domain = true;
  bool dynamic_resize = true;
  float boundary_padding = 0.01f;

  FlipResolutionMode resolution_mode = FlipResolutionMode::Manual;
  float target_cell_size = 0.1f;
  float particle_spacing = 0.05f;
  float grid_scale = 2.0f;
  float particle_radius_scale = 1.2f;
  float classification_radius_scale = 0.75f;

  /* Time Stepping. */
  float time_scale = 1.0f;
  bool adaptive_substeps = true;
  float cfl_number = 1.0f;
  float particle_cfl = 0.75f;
  int min_substeps = 1;
  int max_substeps = 16;

  /* Velocity Transfer & Narrow Band. */
  FlipVelocityTransfer velocity_transfer = FlipVelocityTransfer::FLIP;
  FlipTransferKernel transfer_kernel = FlipTransferKernel::QuadraticBSpline;
  float flip_ratio = 0.95f;
  float velocity_smoothing = 0.1f;
  bool use_houdini_smoothing = false;
  bool enable_narrow_band = false;
  float narrow_band_width = 3.0f;

  /* External Forces & Surface Tension. */
  float3 gravity = float3(0.0f, 0.0f, -9.81f);
  float drag = 0.0f;
  float vorticity_confinement = 0.0f;
  float surface_tension = 0.0f;
  bool curvature_blur = true;
  float curvature_blur_radius = 1.0f;

  /* Pressure Projection & Waterline. */
  /* Fluid reference mass density in SI units (kg/m^3; water = 1000.0f). */
  float density = 1000.0f;
  bool varying_density = false;
  int pressure_max_iterations = 500;
  float pressure_tolerance = 1.0e-5f;
  bool use_multigrid_preconditioner = true;
  bool warm_start_pressure = true;
  bool wall_separation = true;
  float surface_extrapolation = 0.5f;
  bool enable_waterline = false;
  float waterline_height = 0.0f;
  float3 waterline_origin = float3(0.0f);
  FlipWaterlineMode waterline_mode = FlipWaterlineMode::HydrostaticPressure;
  float waterline_band = 2.0f;

  /* Variational Viscosity & Wall Slip. */
  float viscosity = 0.0f;
  bool varying_viscosity = false;
  bool pre_project_viscosity = false;
  int viscosity_max_iterations = 200;
  float viscosity_tolerance = 1.0e-5f;
  bool enable_slip = false;
  float slip_scale = 0.1f;

  /* Reseeding, Particle Separation & Droplets. */
  bool reseeding = true;
  int target_particles_per_cell = 8;
  int min_particles_per_cell = 4;
  int max_particles_per_cell = 12;
  float surface_oversampling = 1.5f;
  float oversampling_band = 1.0f;
  bool enable_particle_separation = false;
  int separation_iterations = 1;
  float separation_amount = 1.0f;
  float separation_scale = 1.0985f;
  bool detect_droplets = false;
  float droplet_min_density = 0.5f;
  float droplet_max_density = 1.0f;
  FlipDropletBehavior droplet_behavior = FlipDropletBehavior::BlendWithFluid;
  bool kill_outside_domain = true;
  bool reap_expired_particles = false;

  /* Collision & Stick. */
  FlipParticleCollisionMode particle_collision_mode = FlipParticleCollisionMode::SweptMeshAndSDF;
  bool enable_stick = false;
  float stick_scale = 0.1f;
  float stick_cells = 1.0f;
  float stick_bias = 0.5f;

  /* Attributes, Extrapolation, VDB Output & Compute Backend. */
  bool enable_id = true;
  bool enable_age = false;
  bool enable_vorticity = false;
  bool enable_rest = false;
  bool dual_rest = true;
  float rest_frame_delay = 50.0f;
  int extrapolation_layers = 3;
  bool auto_extrapolate_cfl = true;
  bool output_surface_vdb = false;
  bool output_velocity_vdb = false;
  bool output_pressure_vdb = false;
  bool use_gpu = true;
  int max_particles_cap = 25000000;
  uint32_t random_seed = 0;

  /* Persistent cross-frame cache metadata (runtime only, excluded from physics cache key). */
  uint64_t solver_cache_key = 0;
  uint64_t eval_instance_key = 0;
  float sim_frame = 0.0f;
  bool use_persistent_cache = true;
  /**
   * When false (default in persistent VRAM mode), keep internal solver channels
   * (`apic_cx/cy/cz`, `rest`, `underresolved`, `ballistic`, `divergence`) resident in CUDA VRAM
   * without downloading them to the host every frame.
   */
  bool export_internal_attributes = false;
  /**
   * When false (e.g. Solver feeds only GPU `FLIP Surface` with no CPU geometry/bake consumer),
   * skip downloading particles to host / building a CPU `PointCloud` altogether.
   */
  bool export_cpu_pointcloud = true;
  bool export_source_indices = false;

  float effective_cell_size() const
  {
    return (this->resolution_mode == FlipResolutionMode::ParticleRelative) ?
               (this->particle_spacing * this->grid_scale) :
               this->target_cell_size;
  }

  float effective_particle_spacing() const
  {
    return (this->resolution_mode == FlipResolutionMode::ParticleRelative) ?
               this->particle_spacing :
               (this->target_cell_size / (this->grid_scale > 0.0f ? this->grid_scale : 2.0f));
  }
};

struct FlipCustomFloatChannel {
  std::string name;
  Vector<float> values;
};

struct FlipCustomVec3Channel {
  std::string name;
  Vector<float3> values;
};

struct FlipParticleData {
  Vector<float3> positions;
  Vector<float3> velocities;
  Vector<int64_t> ids;

  /**
   * Input point inherited by this output particle for point-domain attribute gathering.
   * Set to `-1` for newly boundary-emitted particles when the initial input point cloud was empty.
   */
  Vector<int> source_indices;

  /** MAC APIC affine velocity derivative rows c_{p,0}, c_{p,1}, c_{p,2} (populated in APIC mode). */
  Vector<float3> apic_cx;
  Vector<float3> apic_cy;
  Vector<float3> apic_cz;

  /** Optional per-particle physical & diagnostic channels (resized to match `positions` when active). */
  Vector<float> radii;
  Vector<float> ages;
  Vector<float> lives;
  Vector<float> vorticities;
  Vector<float> viscosities;
  Vector<float> densities;
  Vector<float> divergences;
  Vector<float> droplets;
  Vector<float> underresolved;
  Vector<float> ballistics;
  Vector<float3> rest;
  Vector<float3> rest2;
  /** Input-only external per-particle acceleration (`m/s^2`, not exported/cached). */
  Vector<float3> custom_forces;

  /** Optional user-declared Narrow-Band attribute-field paired channels. */
  Vector<FlipCustomFloatChannel> paired_float_channels;
  Vector<FlipCustomVec3Channel> paired_vec3_channels;

  /** Persistent Simulation Zone state metadata (`Blender.FlipState` bundle). */
  int64_t next_id = 0;
  int sim_frame = 0;
  float rest_ratio = 0.0f;
  float rest2_ratio = 0.5f;
  bool initialized = false;

  /**
   * Immutable CoW CUDA VRAM snapshot + fence carried across Simulation Zone and into
   * GPU consumers without rebuilding host PointClouds/OpenVDB grids.
   */
  std::shared_ptr<const cuda::FlipCudaResidentFluidHandle> resident_handle;
  bool input_pc_matches_resident = false;
};

struct FlipPerformanceStats {
  double total_ms = 0.0;

  double particle_binning_ms = 0.0;
  double separation_ms = 0.0;
  double narrow_band_ms = 0.0;
  double reseeding_ms = 0.0;
  double reseed_cull_ms = 0.0;
  double reseed_seed_ms = 0.0;
  double reseed_balance_ms = 0.0;
  double collider_ms = 0.0;

  double p2g_ms = 0.0;
  double extrapolation_ms = 0.0;
  double gravity_ms = 0.0;
  double surface_tension_ms = 0.0;
  double viscosity_ms = 0.0;

  double pressure_build_ms = 0.0;
  double pressure_solve_ms = 0.0;
  double pressure_project_ms = 0.0;
  double gpu_ms = 0.0;

  double g2p_ms = 0.0;
  double advection_ms = 0.0;
  double grid_advection_ms = 0.0;
  double vdb_io_ms = 0.0;
  double output_geometry_ms = 0.0;
};

struct FlipSolverStats {
  FlipPerformanceStats performance;

  int particle_count = 0;
  int active_tiles = 0;
  int fluid_cells = 0;
  int narrow_band_cells = 0;
  float average_particles_per_fluid_cell = 0.0f;
  int empty_fluid_cells = 0;
  int sparse_fluid_cells = 0;
  int max_particles_in_cell = 0;
  int particles_seeded = 0;
  int particles_culled = 0;
  int particles_killed_sink = 0;
  int particles_killed_domain = 0;
  int particles_killed_droplet = 0;
  int droplet_count = 0;

  int internal_substeps = 0;

  int pressure_iterations = 0;
  double pressure_relative_residual = 0.0;
  double mean_div_before = 0.0;
  double mean_div_after = 0.0;
  double max_div_before = 0.0;
  double max_div_after = 0.0;

  int viscosity_iterations = 0;
  double viscosity_relative_residual = 0.0;

  bool pressure_converged = true;
  bool viscosity_converged = true;
  bool cfl_clamped = false;
  bool particle_undersampled = false;
  bool pressure_breakdown = false;
  bool gpu_used = false;
  bool gpu_fallback = false;
  bool viscosity_breakdown = false;
  std::shared_ptr<const cuda::FlipCudaResidentFluidHandle> resident_handle;

  int grid_x = 0;
  int grid_y = 0;
  int grid_z = 0;

  float collider_max_speed = 0.0f;
  int collider_triangles = 0;
  int collider_particles_projected = 0;
  bool collider_cfl_clamped = false;
  bool collider_missing = false;
  bool collider_previous_missing = false;
  bool collider_topology_mismatch = false;
  bool collider_velocity_missing = false;
  bool collider_velocity_invalid_type = false;
  bool collider_non_finite = false;
  bool collider_thickness_large = false;
};

/**
 * Full Houdini-aligned FLIP/APIC solver step with optional 2-way multi-physics coupling
 * (RBD collider wrench reduction, Vellum/XPBD porous momentum deposits, Pyro blast/wind,
 * and zero-copy GPU `MultiCudaFieldView` export).
 */
bool flip_solver_step(const FlipSolverSettings &settings,
                      FlipParticleData &particles,
                      float frame_dt,
                      const FlipColliderInput *collider,
                      const FlipVolumeInputs *volumes_in,
                      FlipVolumeOutputs *volumes_out,
                      const FlipCouplingInputs *coupling_in,
                      FlipCouplingOutputs *coupling_out,
                      FlipSolverStats *stats,
                      std::string &r_error);

/**
 * Full Houdini-aligned FLIP/APIC solver step supporting Narrow-Band OpenVDB state,
 * custom domain SDFs, continuous boundary sources/sinks/pressures, and multi-colliders.
 */
bool flip_solver_step(const FlipSolverSettings &settings,
                      FlipParticleData &particles,
                      float frame_dt,
                      const FlipColliderInput *collider,
                      const FlipVolumeInputs *volumes_in,
                      FlipVolumeOutputs *volumes_out,
                      FlipSolverStats *stats,
                      std::string &r_error);

/**
 * Backward-compatible point-cloud overload without external OpenVDB volume inputs/outputs.
 */
bool flip_solver_step(const FlipSolverSettings &settings,
                      FlipParticleData &particles,
                      float frame_dt,
                      const FlipColliderInput *collider,
                      FlipSolverStats *stats,
                      std::string &r_error);

/** Free all cross-frame persistent GPU/CPU FLIP solver caches before GPU/process shutdown. */
void flip_solver_free_session_caches(bool shutting_down = false);

using FlipResidentFluidHandle = cuda::FlipCudaResidentFluidHandle;

struct FlipResidentFluidInfo {
  int32_t device_id = 0;
  uint64_t solver_cache_key = 0;
  uint64_t eval_instance_key = 0;
  int32_t sim_frame = 0;
  uint64_t version = 0;
  int32_t particle_count = 0;
  int64_t next_id = 0;
  float max_particle_radius = 0.0f;
  float rest_ratio = 0.0f;
  float rest2_ratio = 0.5f;
  bool has_custom_radius = false;
  bool has_velocity = true;
  bool has_apic = false;
  bool has_vorticity = false;
  bool has_viscosity = false;
  bool has_density = false;
  bool has_divergence = false;
  bool has_droplet = false;
  bool has_underresolved = false;
  bool has_ballistic = false;
  bool has_age_life = false;
  bool has_rest = false;
  bool has_rest2 = false;
  bool has_nb_surface = false;
  bool has_nb_velocity = false;
  float dx = 0.05f;
  float3 origin = float3(0.0f);
  float3 domain_min = float3(0.0f);
  float3 domain_max = float3(0.0f);
  float nb_bg = 0.15f;
  int32_t nb_num_tiles = 0;

  const void *pc_ptr = nullptr;
  const void *pos_sharing = nullptr;
  uint64_t pos_version = 0;
  const void *vel_sharing = nullptr;
  uint64_t vel_version = 0;
  const void *rad_sharing = nullptr;
  uint64_t rad_version = 0;
  const void *id_sharing = nullptr;
  uint64_t id_version = 0;
  size_t custom_float_count = 0;
  size_t custom_vec3_count = 0;
};

FlipResidentFluidInfo flip_resident_fluid_get_info(const FlipResidentFluidHandle &handle);

void flip_resident_fluid_record_pc_tokens(const FlipResidentFluidHandle &handle,
                                          const void *pc_ptr,
                                          const void *pos_sharing,
                                          uint64_t pos_version,
                                          const void *vel_sharing,
                                          uint64_t vel_version,
                                          const void *rad_sharing,
                                          uint64_t rad_version,
                                          const void *id_sharing,
                                          uint64_t id_version,
                                          size_t custom_float_count,
                                          size_t custom_vec3_count);

bool flip_resident_fluid_materialize_particles(const FlipResidentFluidHandle &handle,
                                               bool include_internal_attrs,
                                               FlipParticleData &r_particles,
                                               std::string &r_error);

bool flip_resident_fluid_materialize_point_attr_float(const FlipResidentFluidHandle &handle,
                                                      const char *attr_name,
                                                      Vector<float> &r_out,
                                                      std::string &r_error);

bool flip_resident_fluid_materialize_point_attr_vec3(const FlipResidentFluidHandle &handle,
                                                     const char *attr_name,
                                                     Vector<float3> &r_out,
                                                     std::string &r_error);

bool flip_resident_fluid_materialize_volume(const FlipResidentFluidHandle &handle,
                                            Volume *output_volume,
                                            bool want_surface,
                                            bool want_vel,
                                            bool want_pressure,
                                            std::string &r_error);

/** Acquire a zero-copy GPU `MultiCudaFieldView` pointing directly into resident VRAM tile buffers. */
bool flip_resident_fluid_acquire_field_view(const FlipResidentFluidHandle &handle,
                                            coupling::MultiCudaFieldView &r_view);

/** Wrap an immutable CUDA FLIP resident fluid snapshot as a zero-copy PointCloud display source
 * for direct Vulkan/OpenGL Screen-Space Fluid viewport rendering & lazy Cycles materialization. */
std::shared_ptr<const bke::PointCloudGpuDisplaySource> flip_resident_fluid_create_display_source(
    std::shared_ptr<const FlipResidentFluidHandle> handle, float viscosity);

}  // namespace blender::geometry
