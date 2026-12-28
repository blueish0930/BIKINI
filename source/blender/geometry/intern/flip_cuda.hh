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
#include <memory>
#include <string>
#include <vector>

#include "../GEO_multi_physics_coupling.hh"

namespace blender::geometry::cuda {

struct FlipCudaResidentFluidHandle;

struct FlipCudaResidentFluidHandleMeta {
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
  struct Vec3Init {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
  };
  Vec3Init origin = {};
  Vec3Init domain_min = {};
  Vec3Init domain_max = {};
  float nb_bg = 0.15f;
  int32_t nb_num_tiles = 0;

  /* O(1) Blender PointCloud attribute sharing tokens recorded when a CPU PointCloud is emitted. */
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

/** Layout-compatible with both `blender::int2` and CUDA `::int2` (8 bytes). */
struct FlipCudaInt2 {
  int32_t x = 0;
  int32_t y = 0;
};
static_assert(sizeof(FlipCudaInt2) == 8, "FlipCudaInt2 must be 8 bytes");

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
  bool pre_project_viscosity = false;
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

  /* Persistent cross-frame VRAM session caching (Simulation Zone). */
  uint64_t solver_cache_key = 0;
  uint64_t eval_instance_key = 0;
  float sim_frame = 0.0f;
  bool use_persistent_cache = true;
  bool export_internal_attributes = false;
  bool export_cpu_pointcloud = true;
  bool export_source_indices = false;
  bool store_coupling_grid = false;
  const FlipCudaResidentFluidHandle *input_resident_handle = nullptr;
  bool input_pc_matches_resident = false;
};

template<typename T> struct FlipCudaSpan {
  const T *data = nullptr;
  size_t count = 0;
  bool empty() const
  {
    return data == nullptr || count == 0;
  }
  size_t size() const
  {
    return count;
  }
};

enum FlipCudaOutputChannel : int {
  FLIP_CUDA_CH_POSITION = 0,
  FLIP_CUDA_CH_VELOCITY = 1,
  FLIP_CUDA_CH_ID = 2,
  FLIP_CUDA_CH_SOURCE_INDEX = 3,
  FLIP_CUDA_CH_APIC_CX = 4,
  FLIP_CUDA_CH_APIC_CY = 5,
  FLIP_CUDA_CH_APIC_CZ = 6,
  FLIP_CUDA_CH_RADIUS = 7,
  FLIP_CUDA_CH_AGE = 8,
  FLIP_CUDA_CH_LIFE = 9,
  FLIP_CUDA_CH_VORTICITY = 10,
  FLIP_CUDA_CH_VISCOSITY = 11,
  FLIP_CUDA_CH_DENSITY = 12,
  FLIP_CUDA_CH_DIVERGENCE = 13,
  FLIP_CUDA_CH_DROPLET = 14,
  FLIP_CUDA_CH_UNDERRESOLVED = 15,
  FLIP_CUDA_CH_BALLISTIC = 16,
  FLIP_CUDA_CH_REST = 17,
  FLIP_CUDA_CH_REST2 = 18,
};

struct FlipCudaParticlesHostView {
  FlipCudaSpan<FlipCudaVec3> in_positions;
  FlipCudaSpan<FlipCudaVec3> in_velocities;
  FlipCudaSpan<int64_t> in_ids;
  FlipCudaSpan<int32_t> in_source_indices;
  FlipCudaSpan<FlipCudaVec3> in_apic_cx;
  FlipCudaSpan<FlipCudaVec3> in_apic_cy;
  FlipCudaSpan<FlipCudaVec3> in_apic_cz;
  FlipCudaSpan<float> in_radii;
  FlipCudaSpan<float> in_ages;
  FlipCudaSpan<float> in_lives;
  FlipCudaSpan<float> in_vorticities;
  FlipCudaSpan<float> in_viscosities;
  FlipCudaSpan<float> in_densities;
  FlipCudaSpan<float> in_divergences;
  FlipCudaSpan<float> in_droplets;
  FlipCudaSpan<float> in_underresolved;
  FlipCudaSpan<float> in_ballistics;
  FlipCudaSpan<FlipCudaVec3> in_rest;
  FlipCudaSpan<FlipCudaVec3> in_rest2;
  FlipCudaSpan<FlipCudaVec3> in_custom_forces;

  /* Optional direct-write allocator so CUDA downloads straight into FlipParticleData arrays. */
  void *output_user_data = nullptr;
  FlipCudaVec3 *(*alloc_out_vec3)(void *ctx, int channel, size_t count) = nullptr;
  float *(*alloc_out_float)(void *ctx, int channel, size_t count) = nullptr;
  int64_t *(*alloc_out_int64)(void *ctx, int channel, size_t count) = nullptr;
  int32_t *(*alloc_out_int32)(void *ctx, int channel, size_t count) = nullptr;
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

  /* Optional zero-copy input spans + direct output allocation hooks. */
  FlipCudaParticlesHostView host_view;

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
  /** Optional per-triangle RBD body index (`[0..num_bodies-1]`, or `-1` for non-RBD colliders). */
  std::vector<int32_t> tri_collider_id;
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
  bool cache_hit_particles = false;
  bool cache_hit_collider = false;
  bool cache_hit_grid = false;
  std::shared_ptr<const FlipCudaResidentFluidHandle> resident_handle;
};

/** Return true if the current CUDA device can load the FLIP kernel image. */
bool flip_solver_cuda_is_available(std::string *r_error = nullptr);

/** Free all cross-frame persistent GPU caches and CUDA streams before driver teardown. */
void flip_solver_cuda_free_session_caches(bool shutting_down);

struct FlipSurfaceCudaParams {
  FlipCudaVec3 bbox_min = {0.0f, 0.0f, 0.0f};
  FlipCudaVec3 bbox_max = {0.0f, 0.0f, 0.0f};
  FlipCudaVec3 origin = {0.0f, 0.0f, 0.0f};
  float dx = 0.05f;
  float particle_radius = 0.05f;
  float min_particle_radius = 0.0f;
  float radius_scale = 1.0f;
  float influence_radius_world = 0.1f;
  float zb_r_scale = 1.0f;
  float iso_offset = 0.0f;
  float half_band_voxels = 3.0f;
  float half_band_world = 0.15f;
  int32_t method = 1; /* 0 = Spherical, 1 = AveragePosition */
  float avg_pos_max_neighbors = 12.0f;
  bool invert_sign = false;
  bool use_pscale = false;
  bool transfer_velocity = false;
  uint64_t cache_key = 0;
};

struct FlipSurfaceCudaOutput {
  std::vector<FlipCudaInt3> tile_coords;
  std::vector<FlipCudaInt3> interior_tile_coords;
  /** OpenVDB leaf-order (`(lx << 6) | (ly << 3) | lz`) 512 floats per active tile. */
  std::vector<float> phi_tiles;
  /** Bitmask (`uint64_t[8]` per tile = 512 bits) of active voxels with `|phi| < half_band_world`. */
  std::vector<uint64_t> active_masks;
  double gpu_ms = 0.0;
};

struct FlipSurfaceCudaNbBox {
  FlipCudaInt3 bmin;
  FlipCudaInt3 bmax;
};

struct FlipSurfaceCudaNbInput {
  bool enabled = false;
  float dx_sim = 0.05f;
  FlipCudaVec3 origin = {0.0f, 0.0f, 0.0f};
  float nb_bg = 0.15f;
  float erosion_offset = 0.0f;
  bool clip_domain = false;
  FlipCudaVec3 domain_min = {0.0f, 0.0f, 0.0f};
  FlipCudaVec3 domain_max = {0.0f, 0.0f, 0.0f};
  const FlipCudaInt3 *leaf_coords = nullptr;
  const float *leaf_phi = nullptr;
  size_t num_leaves = 0;
  const FlipSurfaceCudaNbBox *neg_boxes = nullptr;
  size_t num_neg_boxes = 0;
};

struct FlipSurfaceCudaExtraFloatAttr {
  /** Resident attribute name ("vorticity", "viscosity", "age", "life", "density", "droplet",
   * "radius", "divergence", "underresolved", "ballistic") when reading directly from VRAM. */
  const char *resident_attr_name = nullptr;
  /** Optional host source pointer (`particle_count` floats) when input is host PointCloud. */
  const float *host_src = nullptr;
};

struct FlipSurfaceCudaDirectBuffers {
  void *user_data = nullptr;
  bool (*allocate)(void *user_data,
                   int32_t num_verts,
                   int32_t num_edges,
                   int32_t num_quads,
                   bool has_vel,
                   FlipCudaVec3 **r_verts,
                   FlipCudaInt2 **r_edges,
                   int32_t **r_corner_verts,
                   int32_t **r_corner_edges,
                   FlipCudaVec3 **r_vel) = nullptr;
  int32_t extra_float_count = 0;
  const FlipSurfaceCudaExtraFloatAttr *extra_floats = nullptr;
  float *(*allocate_extra_float)(void *user_data, int32_t attr_idx, int32_t num_verts) = nullptr;
};

struct FlipSurfaceCudaMeshOutput {
  std::vector<FlipCudaVec3> vertices;
  /** Watertight Surface Nets quads (`int4` vertex indices into `vertices`). */
  std::vector<int32_t> quad_indices;
  /** Optional interpolated vertex velocities (parallel to `vertices`) when `in_velocities` given. */
  std::vector<FlipCudaVec3> velocities;
  double gpu_ms = 0.0;
};

/** Build sparse narrow-band particle SDF tiles on CUDA GPU for `FLIP Surface`. */
bool flip_surface_cuda_build_sdf(const FlipSurfaceCudaParams &params,
                                 const FlipCudaVec3 *positions,
                                 const float *radii,
                                 size_t particle_count,
                                 FlipSurfaceCudaOutput &r_output,
                                 std::string &r_error);

/**
 * Build sparse SDF tiles and directly extract a watertight quad Surface Nets mesh on CUDA GPU,
 * bypassing CPU OpenVDB `levelSetRebuild` and `volumeToMesh` completely.
 */
bool flip_surface_cuda_build_mesh(const FlipSurfaceCudaParams &params,
                                  const FlipCudaVec3 *positions,
                                  const float *radii,
                                  const FlipCudaVec3 *in_velocities,
                                  size_t particle_count,
                                  const FlipCudaMeshColliderIO *subtract_colliders,
                                  float collider_offset,
                                  bool clip_bounds,
                                  FlipCudaVec3 clip_min,
                                  FlipCudaVec3 clip_max,
                                  int smooth_iterations,
                                  FlipSurfaceCudaMeshOutput &r_output,
                                  std::string &r_error,
                                  const FlipSurfaceCudaDirectBuffers *direct_buffers = nullptr,
                                  const FlipSurfaceCudaNbInput *nb_union = nullptr,
                                  const FlipCudaResidentFluidHandle *resident_fluid = nullptr);

FlipCudaResidentFluidHandleMeta flip_cuda_resident_get_meta(
    const FlipCudaResidentFluidHandle &handle);

void flip_cuda_resident_record_pc_tokens(const FlipCudaResidentFluidHandle &handle,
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

bool flip_cuda_resident_materialize_particles(const FlipCudaResidentFluidHandle &handle,
                                              bool include_internal_attrs,
                                              FlipCudaParticlesIO &r_particles,
                                              std::string &r_error);

bool flip_cuda_resident_materialize_point_attr_float(const FlipCudaResidentFluidHandle &handle,
                                                     const char *attr_name,
                                                     std::vector<float> &r_out,
                                                     std::string &r_error);

bool flip_cuda_resident_materialize_point_attr_vec3(const FlipCudaResidentFluidHandle &handle,
                                                    const char *attr_name,
                                                    std::vector<FlipCudaVec3> &r_out,
                                                    std::string &r_error);

bool flip_cuda_resident_materialize_tiles(const FlipCudaResidentFluidHandle &handle,
                                          FlipCudaSparseTilesIO &r_tiles,
                                          bool want_surface,
                                          bool want_vel,
                                          bool want_pressure,
                                          std::string &r_error);

bool flip_cuda_resident_acquire_field_view(const FlipCudaResidentFluidHandle &handle,
                                           coupling::MultiCudaFieldView &r_view);

/**
 * Reset or evict a single solver persistent GPU state (e.g. on Frame 1 `dt == 0` reset or when
 * Persistent GPU Cache is disabled).
 */
void flip_solver_cuda_reset_cache_key(uint64_t solver_cache_key,
                                      float sim_frame,
                                      bool evict_entry);

/**
 * Lightweight pre-flight check (no CUDA launches) returning true if the persistent GPU solver
 * cache already holds matching resident sparse grid state (`phi_surface`, `vel`, `pressure`) for
 * `config` and `io_particles`, so host `state_volume` OpenVDB import/upload can be bypassed cleanly.
 */
bool flip_solver_cuda_can_reuse_resident_grid(const FlipCudaSolverConfig &config,
                                              const FlipCudaParticlesIO &io_particles);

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
                           std::string &r_error,
                           const FlipCouplingInputs *coupling_in = nullptr,
                           FlipCouplingOutputs *coupling_out = nullptr);

struct FlipCudaViewportCamera {
  int32_t w = 0;
  int32_t h = 0;
  float view_mat[16] = {};
  float proj_mat[16] = {};
  float inv_proj_mat[16] = {};
  float sun_dir_view[3] = {0.5f, 0.7f, 0.5f};
  float sun_color[3] = {1.0f, 0.98f, 0.94f};
  float ambient_color[3] = {0.25f, 0.32f, 0.42f};
  float base_color[3] = {0.14f, 0.52f, 0.88f};
  float roughness = 0.08f;
  float transmission = 0.85f;
  float ior = 1.333f;
  float particle_radius = 0.015f;
  float viscosity = 0.0f;
  int32_t has_material_override = 0;
  int32_t alpha_is_transmittance = 0;
  int32_t reversed_z = 0;
  int32_t smooth_surface = 1;
};

void *flip_cuda_viewport_vk_map_color(uint64_t handle,
                                      uint64_t bytes,
                                      const unsigned char *uuid,
                                      int w,
                                      int h,
                                      int bits,
                                      uint64_t timeline_handle);
void flip_cuda_viewport_vk_unmap_color(void *mapped);
void *flip_cuda_viewport_vk_map_depth(uint64_t handle,
                                      uint64_t bytes,
                                      const unsigned char *uuid,
                                      int w,
                                      int h);
void flip_cuda_viewport_vk_unmap_depth(void *mapped);
void *flip_cuda_viewport_gl_map_image(uint32_t gl_tex_id, int bits, int is_depth);
void flip_cuda_viewport_gl_unmap_image(void *mapped);

bool flip_cuda_viewport_draw_vk(const FlipCudaResidentFluidHandle &handle,
                                const FlipCudaViewportCamera &cam,
                                void *cuda_color,
                                uint64_t wait_value,
                                void *cuda_depth);
bool flip_cuda_viewport_draw_gl(const FlipCudaResidentFluidHandle &handle,
                                const FlipCudaViewportCamera &cam,
                                void *gl_color,
                                void *gl_depth);
bool flip_cuda_viewport_draw_cpu(const FlipCudaResidentFluidHandle &handle,
                                 const FlipCudaViewportCamera &cam,
                                 float *out_rgba);

}  // namespace blender::geometry::cuda
