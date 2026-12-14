/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Public OpenVDB & PointCloud utilities for the Houdini-aligned SOP FLIP Geometry Nodes suite:
 * - FLIP Container (`flip_build_container_geometry`)
 * - FLIP Source (`flip_build_source_geometry`)
 * - FLIP Boundary (`flip_merge_boundary_volumes`)
 * - FLIP Collide (`flip_append_collider`)
 * - Particle Fluid Surface (`flip_reconstruct_particle_surface`)
 */

#pragma once

#include <cstdint>
#include <string>

#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "BKE_geometry_set.hh"

#include "GEO_flip_solver.hh"

namespace blender::geometry {

enum class FlipDomainShape : int8_t {
  ImplicitBox = 0,
  CustomGeometry = 1,
};

enum class FlipSourceMode : int8_t {
  Geometry = 0,
  WaterTank = 1,
};

enum class FlipPackingMode : int8_t {
  JitteredGrid = 0,
  Tetrahedral = 1,
};

enum class FlipPressureBoundaryMode : int8_t {
  Uniform = 0,
  Hydrostatic = 1,
};

enum class FlipSurfaceMethod : int8_t {
  AveragePosition = 0,
  Spherical = 1,
};

enum class FlipSurfaceOutputMode : int8_t {
  SurfaceMesh = 0,
  SurfaceVDB = 1,
  MeshAndVDB = 2,
};

/** Container-wide configuration carried on Stream 1 (`Container` GeometrySet bundle). */
struct FlipContainerDescriptor {
  float particle_separation = 0.05f;
  float grid_scale = 2.0f;
  float radius_scale = 1.2f;

  FlipDomainShape domain_shape = FlipDomainShape::ImplicitBox;
  float3 domain_min = float3(-2.0f, -2.0f, 0.0f);
  float3 domain_max = float3(2.0f, 2.0f, 4.0f);
  uint8_t closed_bounds_mask = FLIP_BOUND_TANK_OPEN_TOP;

  float density = 1000.0f;
  bool varying_density = false;
  float3 gravity = float3(0.0f, 0.0f, -9.80665f);
  float viscosity = 0.0f;
  bool varying_viscosity = false;
  bool enable_slip = false;
  float slip_scale = 0.1f;
  float surface_tension = 0.0f;
  bool curvature_blur = true;
  float curvature_blur_radius = 1.0f;

  bool enable_id = true;
  bool enable_age = false;
  bool enable_vorticity = true;
  bool enable_rest = false;
  bool dual_rest = true;
  float rest_frame_delay = 50.0f;
  std::string paired_attributes;

  float voxel_size() const
  {
    return this->particle_separation * this->grid_scale;
  }

  float particle_radius() const
  {
    return 0.5f * this->particle_separation * this->radius_scale;
  }
};

struct FlipSourceParams {
  FlipSourceMode mode = FlipSourceMode::Geometry;
  FlipPackingMode packing = FlipPackingMode::JitteredGrid;

  float particle_separation = 0.05f;
  float grid_scale = 2.0f;
  float radius_scale = 1.2f;

  float3 domain_min = float3(-2.0f, -2.0f, 0.0f);
  float3 domain_max = float3(2.0f, 2.0f, 4.0f);
  uint8_t closed_bounds_mask = FLIP_BOUND_TANK_OPEN_TOP;
  float water_level = 1.0f;
  float tank_padding = 0.0f;
  bool subtract_collisions = true;

  float jitter = 0.5f;
  float oversampling = 1.0f;
  float surface_oversampling = 1.5f;
  float oversampling_band = 1.0f;
  bool narrow_band_shell = false;
  float narrow_band_width = 3.0f;
  uint32_t seed = 0;

  float3 initial_velocity = float3(0.0f);
  bool override_viscosity = false;
  float viscosity = 0.0f;
  bool override_density = false;
  float density = 1000.0f;

  bool enable_id = true;
  bool enable_age = false;
  bool enable_rest = false;
  bool dual_rest = true;
};

struct FlipBoundaryParams {
  bool enable = true;
  FlipBoundaryRole role = FlipBoundaryRole::Source;
  FlipBoundaryConditionType boundary_type = FlipBoundaryConditionType::Velocity;
  float voxel_size = 0.1f;

  /* Velocity settings (used when role == Source). */
  float3 velocity = float3(0.0f);
  bool inherit_geometry_velocity = true;
  float geometry_velocity_scale = 1.0f;
  float normal_velocity = 0.0f;

  /* Pressure settings (used when role == Source && boundary_type == Pressure). */
  FlipPressureBoundaryMode pressure_mode = FlipPressureBoundaryMode::Uniform;
  float pressure = 1000.0f;
  float3 waterline_origin = float3(0.0f);
  float waterline_offset = 0.0f;
  float density = 1000.0f;
  float3 gravity = float3(0.0f, 0.0f, -9.80665f);
  float pressure_band = 2.0f;
};

struct FlipCollideParams {
  bool enable = true;
  FlipCollisionMode motion_mode = FlipCollisionMode::Animated;
  FlipColliderMotionSource motion_source = FlipColliderMotionSource::PreviousGeometry;
  std::string velocity_attribute = "velocity";
  float delta_time = 1.0f / 24.0f;
  float velocity_scale = 1.0f;

  bool volume_collide = true;
  float voxel_size = 0.1f;
  float voxel_scale = 1.0f;
  float exterior_band = 4.0f;

  bool surface_collide = true;
  float thickness = 0.0f;
  float friction = 0.0f;
  float bounce = 0.0f;
  float stick = 0.0f;
  bool kill_particles = false;
  int collider_id = 0;
};

struct FlipSurfaceMeshParams {
  FlipSurfaceMethod method = FlipSurfaceMethod::AveragePosition;
  float particle_separation = 0.05f;
  float grid_scale = 2.0f;
  float radius_scale = 1.2f;
  float voxel_scale = 0.75f;

  /* Average Position (`vdbfromparticlefluid`) & Spherical (`vdbfromparticles`) controls. */
  float influence_radius = 3.0f;
  float surface_distance = 1.0f;
  float droplet_scale = 0.85f;
  float min_voxel_radius = 1.5f;

  /* Compressed Narrow-Band `surface` VDB union (`dosurfunion`). */
  bool union_narrow_band_surface = true;
  float surface_erosion = 0.8f;
  bool preserve_bubbles = false;

  /* Level-set smoothing & morphological filtering. */
  bool enable_filtering = false;
  float dilate = 2.0f;
  int mean_curvature_iterations = 2;
  float erode = 2.0f;
  int final_smooth_iterations = 2;

  /* Collision CSG subtraction & region clipping. */
  bool subtract_collisions = true;
  float collision_offset = 0.001f;
  bool clip_to_domain = false;
  bool implicit_box_domain = true;
  float3 domain_min = float3(-2.0f, -2.0f, 0.0f);
  float3 domain_max = float3(2.0f, 2.0f, 4.0f);
  bool clip_to_bbox = false;
  float3 bbox_min = float3(-10.0f);
  float3 bbox_max = float3(10.0f);

  /* Conversion & `elendt` kernel attribute transfer. */
  FlipSurfaceOutputMode output_mode = FlipSurfaceOutputMode::SurfaceMesh;
  float iso_value = 0.0f;
  float adaptivity = 0.005f;
  bool transfer_attributes = true;
  std::string attribute_names = "velocity vorticity age viscosity rest rest2";
  float transfer_radius_scale = 2.0f;
  int max_samples = 10;
  bool use_gpu = true;
  bool smooth_shading = true;
  int gpu_surface_smooth = 1;
  /** Optional GPU-resident fluid snapshot + fence allowing zero-D2H/H2D meshing. */
  std::shared_ptr<const FlipResidentFluidHandle> resident_handle;
};

/**
 * Construct Stream 1 (`Container`) hull mesh and optional custom `domain` SDF Volume
 * (metadata bundle is attached by `node_geo_flip_common.hh`).
 */
bool flip_build_container_geometry(const FlipContainerDescriptor &desc,
                                   const bke::GeometrySet *custom_domain_geo,
                                   bke::GeometrySet &r_container_geo,
                                   std::string &r_error);

/**
 * Seed initial FLIP particles (`PointCloud`) and Narrow-Band/Full-Volume `surface` SDF (`Volume`)
 * for `FLIP Source`, merging onto any upstream Stream 0 `existing_particles_stream`.
 */
bool flip_build_source_geometry(const FlipSourceParams &params,
                                const bke::GeometrySet *existing_particles_stream,
                                const bke::GeometrySet *source_geo,
                                const Volume *domain_volume,
                                const Volume *collision_volume,
                                int64_t &io_next_id,
                                bke::GeometrySet &r_output_stream,
                                std::string &r_error);

/**
 * Rasterize and CSG-merge a `FLIP Boundary` region (`source`, `sink`, `velsurface`,
 * `guidingsurface`, `pressuresurface`, `boundary_vel`, `boundary_pressure`) into `io_stream_volume`.
 */
bool flip_merge_boundary_volumes(const FlipBoundaryParams &params,
                                 const bke::GeometrySet &boundary_geo,
                                 Volume &io_stream_volume,
                                 std::string &r_error);

/**
 * Combine and strength-scale one or more external Force Volumes (`force` / `vel` VDB grids)
 * into `dst_volume` as a single scaled `force` Vec3SGrid.
 */
bool flip_combine_force_volumes(Span<const Volume *> src_volumes,
                                Span<float> strengths,
                                Volume &dst_volume);

/**
 * Rasterize/merge a `FLIP Collide` object (`collision` SDF + `collisionvel` VDB and/or
 * attribute-tagged `Surface Collide` triangle mesh) onto Stream 2 `io_collisions_stream`.
 */
bool flip_append_collider(const FlipCollideParams &params,
                          const bke::GeometrySet &current_collider,
                          const bke::GeometrySet *previous_collider,
                          bke::GeometrySet &io_collisions_stream,
                          std::string &r_error);

/**
 * Reconstruct a renderable liquid surface (`Mesh` and/or `surface` SDF `Volume`) from FLIP
 * particles and optional Narrow-Band `surface`/`vel` VDBs, transferring point attributes via
 * Houdini's `elendt` kernel (`Particle Fluid Surface` / `Sop/particlefluidsurface::3.0`).
 */
bool flip_reconstruct_particle_surface(const FlipSurfaceMeshParams &params,
                                       const bke::GeometrySet &fluid_input,
                                       const Volume *domain_volume,
                                       const Volume *collision_volume,
                                       bke::GeometrySet &r_surface_output,
                                       std::string &r_error,
                                       const bke::GeometrySet *collider_meshes = nullptr);

}  // namespace blender::geometry
