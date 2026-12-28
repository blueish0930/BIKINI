/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Pure C++17 host/CUDA interface for the shared 8x8x8 block-sparse Pyro3D solver.
 * Intentionally contains ZERO Blender/BLI/DNA/BKE headers for direct `nvcc` compilation.
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "../GEO_multi_physics_coupling.hh"

namespace blender::geometry {

struct PyroCudaVec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

struct PyroCudaInt3 {
  int x = 0;
  int y = 0;
  int z = 0;
};

struct PyroCudaGridConfig {
  float dx = 0.05f;
  float inv_dx = 20.0f;
  PyroCudaVec3 origin = {0.0f, 0.0f, 0.0f};
  PyroCudaVec3 domain_min = {-1.0f, -1.0f, 0.0f};
  PyroCudaVec3 domain_max = {1.0f, 1.0f, 2.0f};
  PyroCudaInt3 domain_min_cell = {0, 0, 0};
  PyroCudaInt3 domain_max_cell = {40, 40, 40};
  uint8_t closed_bounds_mask = 0;
  bool clip_to_domain = true;

  bool ground_collision = false;
  int ground_axis = 2; /* 1 = Y (GTE), 2 = Z (GN) */
  float ground_height = 0.0f;

  int tile_padding = 1;
  float prune_density_eps = 1.0e-5f;
  float prune_temp_eps = 1.0e-4f;
  float prune_fuel_eps = 1.0e-5f;
  float prune_flame_eps = 1.0e-5f;
  float prune_vel_eps = 1.0e-4f;
};

struct PyroCudaParamSource {
  int shape = 0; /* 0 = Sphere, 1 = Box */
  int mode = 0;  /* 0 = Add, 1 = Max, 2 = Set */
  PyroCudaVec3 center = {0.0f, 0.0f, 0.0f};
  PyroCudaVec3 radius = {0.35f, 0.35f, 0.35f};
  float density = 0.0f;
  float temperature = 0.0f;
  float fuel = 0.0f;
  float flame = 0.0f;
  float divergence = 0.0f;
  PyroCudaVec3 velocity = {0.0f, 0.0f, 0.0f};
  float radial_speed = 0.0f;
  float noise_amount = 0.0f;
  float noise_scale = 4.0f;
  float noise_speed = 1.0f;
  float seed = 0.0f;
  float falloff = 0.35f;
  float sim_time = 0.0f;
  bool continuous = true;
};

struct PyroCudaDenseVoxelSource {
  /* Active voxel sparse batch evaluated from Mesh/PointCloud/Volume sources on host. */
  int count = 0;
  const int32_t *gx = nullptr;
  const int32_t *gy = nullptr;
  const int32_t *gz = nullptr;
  const float *density = nullptr;
  const float *temperature = nullptr;
  const float *fuel = nullptr;
  const float *flame = nullptr;
  const float *divergence = nullptr;
  const float *vx = nullptr;
  const float *vy = nullptr;
  const float *vz = nullptr;
  int mode = 0; /* 0 = Add, 1 = Max, 2 = Set */
  bool continuous = true;
};

struct PyroCudaCombustion {
  bool enabled = false;
  float ignition_temp = 0.8f;
  float burn_rate = 3.0f;
  float burn_efficiency = 0.9f;
  float fuel_inefficiency = 0.05f;
  float heat_emit = 4.0f;
  float smoke_emit = 1.5f;
  float expansion_rate = 1.8f;
  float div_scale = 0.25f;
  float flame_emit = 1.5f;
  float flame_decay = 4.0f;
  float cooling_rate = 0.5f;
  float ambient_temp = 0.0f;
  bool gte_flame_rule = false;
};

struct PyroCudaShaping {
  bool enable_buoyancy = false;
  float buoyancy_lift = 3.5f;
  float density_weight = 0.4f;
  PyroCudaVec3 up_axis = {0.0f, 0.0f, 1.0f};
  float ambient_temp = 0.0f;

  bool enable_vorticity = false;
  float vorticity = 0.35f;

  bool enable_turbulence = false;
  float turbulence_strength = 0.0f;
  float turbulence_scale = 1.2f;
  int turbulence_octaves = 3;
  float turbulence_roughness = 0.5f;
  float turbulence_speed = 1.0f;
  float turbulence_influence_temp = 0.0f;
  float turbulence_influence_density = 0.5f;

  bool enable_disturbance = false;
  float disturbance_strength = 0.0f;
  float disturbance_scale = 2.0f;
  float disturbance_threshold = 0.02f;
  int disturbance_octaves = 2;
  bool disturbance_rotate_only = true;

  bool enable_dissipation = false;
  float density_dissipation = 0.0f;
  float temperature_dissipation = 0.0f;
  float fuel_dissipation = 0.0f;
  float flame_dissipation = 0.0f;
  float velocity_dissipation = 0.0f;
};

struct PyroCudaMeshCollider {
  bool enabled = false;
  bool animated = false;
  bool is_volume = false;
  int num_verts = 0;
  int num_tris = 0;
  const float *vert_pos = nullptr;      /* 3 * num_verts */
  const float *vert_vel = nullptr;      /* 3 * num_verts (optional) */
  const int32_t *tri_indices = nullptr; /* 3 * num_tris */
  float solid_offset = 0.0f;
  float friction = 0.0f;
  uint64_t geometry_hash = 0;

  /* Volume SDF collider crop (when is_volume == true). */
  int vol_nx = 0;
  int vol_ny = 0;
  int vol_nz = 0;
  float vol_w2i[12] = {};
  float vol_bg_phi = 1.0f;
  float vol_voxel_size = 0.05f;
  bool vol_has_vel = false;
  const float *vol_sdf = nullptr; /* vol_nx * vol_ny * vol_nz */
  const float *vol_vel = nullptr; /* 3 * vol_nx * vol_ny * vol_nz (optional) */
};

struct PyroCudaStepParams {
  float frame_dt = 1.0f / 24.0f;
  float sim_time = 0.0f;
  int min_substeps = 1;
  int max_substeps = 4;
  float cfl_number = 1.5f;
  int advection_method = 1; /* 0 = SL, 1 = MacCormack */
  bool advect_reflect = true;
  bool do_advect = true;
  bool do_project = true;
  int pressure_max_iterations = 150;
  float pressure_tolerance = 1.0e-4f;
  bool use_multigrid = true;
  bool warm_start_pressure = true;
  bool interactive_mode = false;
};

struct PyroCudaHostSparseExport {
  int num_tiles = 0;
  const int32_t *tile_coords = nullptr; /* 3 * num_tiles */
  const float *density = nullptr;
  const float *temperature = nullptr;
  const float *fuel = nullptr;
  const float *flame = nullptr;
  const float *divergence = nullptr;
  const float *pressure = nullptr;
  const float *vel_x = nullptr;
  const float *vel_y = nullptr;
  const float *vel_z = nullptr;
};

struct PyroCudaRunStats {
  int active_tiles = 0;
  int active_voxels = 0;
  int internal_substeps = 0;
  int pressure_iterations = 0;
  double pressure_relative_residual = 0.0;
  double mid_divergence_after_project = 0.0;
  double max_divergence_after_project = 0.0;
  double max_speed = 0.0;
  double max_density = 0.0;
  double max_temperature = 0.0;
  double vram_bytes_allocated = 0.0;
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
  double h2d_bytes = 0.0;
  double d2h_bytes = 0.0;
  bool pressure_converged = true;
};

/* Callback to allocate host buffers on demand for OpenVDB export / GTE tight AABB. */
struct PyroCudaHostOutBuffers {
  void *userdata = nullptr;
  void (*resize_sparse)(void *userdata,
                        int num_tiles,
                        int32_t **out_coords,
                        float **out_density,
                        float **out_temperature,
                        float **out_fuel,
                        float **out_flame,
                        float **out_vel_x,
                        float **out_vel_y,
                        float **out_vel_z,
                        float **out_div,
                        float **out_pressure) = nullptr;
  void (*resize_compact)(void *userdata,
                         int virtual_res,
                         int ox,
                         int oy,
                         int oz,
                         int rx,
                         int ry,
                         int rz,
                         float **out_density,
                         float **out_temperature,
                         float **out_flame,
                         float **out_fuel,
                         float **out_vel_interleaved) = nullptr;
};

bool pyro_cuda_check_available(std::string *r_error = nullptr);

/**
 * Compact a bounded subsample of FLIP liquid free-surface band samples (6 floats each:
 * position xyz, velocity xyz) from a device `MultiCudaFieldView` and download only that tiny
 * buffer (<= 64Ki samples). Lets the brick-pool Pyro path be driven by the moving liquid
 * surface without a full-field D2H copy.
 */
bool pyro_cuda_extract_flip_surface_samples(const coupling::MultiCudaFieldView &ff,
                                            int max_samples,
                                            std::vector<float> &r_samples);
void pyro_cuda_reset_session(uint64_t cache_key);
void pyro_cuda_free_all_sessions();

bool pyro_cuda_session_has_state(uint64_t cache_key);

bool pyro_cuda_step_gn(uint64_t cache_key,
                       bool reset_cache,
                       bool allow_warm_session,
                       const PyroCudaGridConfig &cfg,
                       const PyroCudaStepParams &step,
                       const PyroCudaHostSparseExport *optional_initial_host,
                       int num_param_sources,
                       const PyroCudaParamSource *param_sources,
                       int num_dense_sources,
                       const PyroCudaDenseVoxelSource *dense_sources,
                       const PyroCudaCombustion &combustion,
                       const PyroCudaShaping &shaping,
                       int num_colliders,
                       const PyroCudaMeshCollider *colliders,
                       const int32_t *extra_seed_tiles,
                       int num_extra_seed_tiles,
                       bool export_vel,
                       bool export_fuel_flame,
                       bool export_div_pressure,
                       const PyroCudaHostOutBuffers *host_out,
                       PyroCudaRunStats &r_stats,
                       uint64_t *r_snapshot_id = nullptr,
                       const PyroCouplingInputs *coupling_in = nullptr,
                       PyroCouplingOutputs *coupling_out = nullptr);

/* GPU-Resident CoW Frame Snapshot Handle + Direct GL PBO / Lazy OpenVDB Export. */
struct PyroCudaDisplaySnapshotDesc {
  uint64_t snapshot_id = 0;
  int active_tiles = 0;
  float dx = 0.05f;
  float origin[3] = {0.0f, 0.0f, 0.0f};
  int aabb_origin[3] = {0, 0, 0};
  int resolution[3] = {0, 0, 0};
  int downsample_factor = 1;
  float texture_to_object[4][4] = {};
  float bounds_min[3] = {0.0f, 0.0f, 0.0f};
  float bounds_max[3] = {0.0f, 0.0f, 0.0f};
  bool is_empty = true;
  bool has_fuel_flame = false;
  bool has_vel = false;
  bool has_div_pressure = false;
};

enum class PyroCudaSnapshotField : int {
  Density = 0,
  Temperature = 1,
  Flame = 2,
  Fuel = 3,
  Velocity = 4,
};

bool pyro_cuda_snapshot_retain(uint64_t snapshot_id);
void pyro_cuda_snapshot_release(uint64_t snapshot_id);
bool pyro_cuda_snapshot_get_desc(uint64_t snapshot_id, PyroCudaDisplaySnapshotDesc &r_desc);
bool pyro_cuda_snapshot_copy_to_gl_pbo(uint64_t snapshot_id,
                                       PyroCudaSnapshotField field,
                                       int64_t gl_pbo_handle,
                                       size_t byte_size);
bool pyro_cuda_snapshot_copy_to_mapped_pbo(uint64_t snapshot_id,
                                           PyroCudaSnapshotField field,
                                           void *mapped_ptr,
                                           size_t byte_size);
bool pyro_cuda_snapshot_export_sparse(uint64_t snapshot_id,
                                      bool export_vel,
                                      bool export_fuel_flame,
                                      bool export_div_pressure,
                                      const PyroCudaHostOutBuffers &host_out);

bool pyro_cuda_snapshot_copy_to_vk_buffer(uint64_t snapshot_id,
                                          PyroCudaSnapshotField field,
                                          int64_t win32_handle,
                                          size_t alloc_size,
                                          size_t byte_size);

/* GTE micro-ops & session stepping (zero roundtrip across micro-ops in SimZone). */
enum class PyroCudaGteOp : int {
  EnsureInit = 0,
  Emit = 1,
  Combustion = 2,
  Buoyancy = 3,
  Turbulence = 4,
  Disturbance = 5,
  Dissipate = 6,
  Advect = 7,
  StepSolver = 8,
  ExportOnly = 9,
};

struct PyroCudaCompactExport {
  int virtual_res = 96;
  int origin_x = 0;
  int origin_y = 0;
  int origin_z = 0;
  int res_x = 0;
  int res_y = 0;
  int res_z = 0;
  const float *density = nullptr;
  const float *temperature = nullptr;
  const float *flame = nullptr;
  const float *fuel = nullptr;
  const float *vel_interleaved = nullptr;
};

struct PyroCudaGteRequest {
  PyroCudaGteOp op = PyroCudaGteOp::StepSolver;
  float dt = 1.0f / 24.0f;
  float sim_time = 0.0f;

  PyroCudaParamSource emit = {};
  PyroCudaCombustion comb = {};
  PyroCudaShaping shape = {};
  PyroCudaStepParams step = {};
};

bool pyro_cuda_gte_execute(uint64_t session_key,
                           const PyroCudaGridConfig &cfg,
                           const PyroCudaGteRequest &req,
                           const PyroCudaCompactExport *optional_seed_compact,
                           bool export_display,
                           bool export_fuel_vel,
                           const PyroCudaHostOutBuffers *host_out,
                           PyroCudaRunStats &r_stats);

}  // namespace blender::geometry
