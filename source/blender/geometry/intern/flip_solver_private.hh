/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Internal interface between Module 1 (`flip_solver.cc`) and Module 2 (`flip_pressure.cc`,
 * `flip_viscosity.cc`, `flip_solver_collision.cc`).
 */

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>

#include "BLI_array.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_vector.hh"

#include "GEO_flip_solver.hh"
#include "flip_sparse_grid.hh"

namespace blender {
struct BVHTree;
}  // namespace blender

namespace blender::geometry {

/* -------------------------------------------------------------------- */
/** \name Legacy Single-Mesh Collider Helpers (Preserved for Compatibility)
 * \{ */

struct PreparedFlipCollider {
  Array<float3> previous_positions;
  Array<float3> current_positions;
  Array<float3> vertex_velocities;
  Array<int3> triangles;

  /* Optional per-triangle surface interaction attributes authored by `FLIP Collide`. */
  Array<float> tri_friction;
  Array<float> tri_bounce;
  Array<float> tri_stick;
  Array<float> tri_thickness;
  Array<uint8_t> tri_kill;
  Array<int32_t> tri_collider_id;

  float3 bounds_min = float3(0.0f);
  float3 bounds_max = float3(0.0f);
  float max_speed = 0.0f;
  float thickness = 0.0f;
  float friction = 0.0f;
  float bounce = 0.0f;
  float stick = 0.0f;
  bool kill_particles = false;
  bool enabled = false;
  bool animated = false;
};

struct FlipColliderSample {
  float phi = 1.0e30f;
  float3 normal = float3(0.0f, 0.0f, 1.0f);
  float3 velocity = float3(0.0f);
  float3 closest_position = float3(0.0f);
  float thickness = 0.0f;
  float friction = 0.0f;
  float bounce = 0.0f;
  float stick = 0.0f;
  bool kill = false;
  bool valid = false;
  int32_t collider_id = -1;
};

class FlipColliderQuery {
 private:
  BVHTree *tree_ = nullptr;
  const PreparedFlipCollider *prepared_ = nullptr;
  Array<float3> positions_;
  float3 bounds_min_ = float3(0.0f);
  float3 bounds_max_ = float3(0.0f);

 public:
  FlipColliderQuery() = default;
  FlipColliderQuery(const FlipColliderQuery &) = delete;
  FlipColliderQuery &operator=(const FlipColliderQuery &) = delete;
  ~FlipColliderQuery();

  bool build(const PreparedFlipCollider &prepared, float alpha, std::string &r_error);
  FlipColliderSample sample(const float3 &position) const;

  bool is_built() const;
  const float3 &bounds_min() const;
  const float3 &bounds_max() const;
  uint64_t cache_key() const;
  Span<float3> interpolated_positions() const
  {
    return this->positions_.as_span();
  }
};

bool prepare_flip_collider(const FlipColliderInput &input,
                           float frame_dt,
                           PreparedFlipCollider &r_prepared,
                           FlipSolverStats *stats,
                           std::string &r_error);

bool resolve_flip_particle_collision(const FlipColliderQuery &query,
                                     const float3 &old_position,
                                     float3 &position,
                                     float3 &velocity,
                                     float margin,
                                     float friction);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Houdini-Aligned Volume + Surface Multi-Collider System (`flip_solver_collision.cc`)
 * \{ */

struct FlipContactResult {
  bool collided = false;
  bool killed = false;
  float3 position = float3(0.0f);
  float3 velocity = float3(0.0f);
  float3 velocity_impulse = float3(0.0f);
  float3 normal = float3(0.0f, 0.0f, 1.0f);
};

class FlipMultiColliderSystem {
 private:
  PreparedFlipCollider mesh_collider_;
  FlipColliderQuery mesh_query_;
  const Volume *collision_volume_ = nullptr;
  FlipCollisionSettings default_settings_;
  float voxel_size_ = 0.1f;
  float current_alpha_ = 1.0f;
  uint64_t static_cache_key_ = 0;
  bool has_mesh_ = false;
  bool has_volume_ = false;

 public:
  FlipMultiColliderSystem() = default;
  ~FlipMultiColliderSystem() = default;

  bool prepare(const FlipColliderInput *collider,
               float frame_dt,
               float voxel_size,
               FlipSolverStats *stats,
               std::string &r_error,
               bool build_cpu_bvh = true);

  bool update_substep(float alpha_end, std::string &r_error);

  /** Populate `grid.phi_solid`, `grid.solid_vel_cell`, and `grid.solid_vel[0..2]` on active tiles. */
  void rasterize_to_sparse_grid(FlipSparseMacGrid &grid) const;

  /** Sample combined VDB + Mesh collider SDF (< 0 inside solid) and velocity at `world_pos`. */
  FlipColliderSample sample(const float3 &world_pos) const;

  /**
   * Enforce swept thin-shell BVH contact (if surface mesh enabled) and/or SDF `movetoiso` push-out
   * with per-collider `bounce`, `friction`, `stick`, and `kill`.
   */
  FlipContactResult resolve_particle_contact(const FlipSparseMacGrid &grid,
                                             const float3 &old_pos,
                                             const float3 &candidate_pos,
                                             const float3 &dynamic_vel,
                                             FlipParticleCollisionMode mode,
                                             float margin) const;

  bool is_enabled() const
  {
    return this->has_mesh_ || this->has_volume_;
  }
  bool has_surface_mesh() const
  {
    return this->has_mesh_ && this->default_settings_.use_surface_collide;
  }
  bool has_collision_volume() const
  {
    return this->has_volume_ && this->default_settings_.use_volume_collide;
  }
  bool is_animated() const
  {
    return this->mesh_collider_.animated;
  }
  float max_speed() const
  {
    return this->mesh_collider_.max_speed;
  }
  uint64_t static_cache_key() const
  {
    return this->static_cache_key_;
  }
  const PreparedFlipCollider &prepared_mesh() const
  {
    return this->mesh_collider_;
  }
  const Volume *collision_volume() const
  {
    return this->collision_volume_;
  }
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Cut-Cell Fractions, Curvature Surface Tension & Variational MG-PCG Pressure (`flip_pressure.cc`)
 * \{ */

struct FlipPressureSolveResult {
  int iterations = 0;
  double relative_residual = 0.0;
  double mean_div_before = 0.0;
  double mean_div_after = 0.0;
  double max_div_before = 0.0;
  double max_div_after = 0.0;
  int fluid_cells = 0;
  bool converged = true;
  bool breakdown = false;
};

/**
 * Compute 3x3 face-supersampled `open_weight` (1 - collisionweights, floored below 0.025 to 0.0)
 * and `surface_weight` (floored at 0.01, extending `phi_surface` by `surface_extrapolation * dx`
 * into solids to prevent sloped-wall air leaks).
 */
void flip_compute_cutcell_and_surface_weights(FlipSparseMacGrid &grid,
                                              float surface_extrapolation);

/**
 * Compute mean interface curvature `kappa = div(grad(phi)/|grad(phi)|)`, optionally apply 3-axis
 * separable sliding-window box blur (`blur_radius` voxels), and write `surface_pressure = sigma * kappa`.
 */
void flip_compute_surface_tension_pressure(FlipSparseMacGrid &grid,
                                           float surface_tension,
                                           bool blur_curvature,
                                           float blur_radius);

/**
 * Enforce container closed/open walls, waterline velocity boundaries, `guidingsurface` /
 * `velsurface` target velocities, and variational solid face fluxes on `grid.vel`.
 */
void flip_enforce_domain_and_guiding_boundaries(FlipSparseMacGrid &grid,
                                                const FlipSolverSettings &settings,
                                                bool enforce_guiding,
                                                bool enforce_variational_solid);

/**
 * Assemble and solve Houdini's Variational Cut-Cell + Ghost Fluid Method (GFM) free-surface
 * pressure system (`gasprojectnondivergentvariational`) using 4-level Tile-Aligned Galerkin
 * Multigrid-Preconditioned PCG (or Jacobi-PCG) with optional wall-tension detachment, and project
 * `grid.vel` to be divergence-free.
 *
 * When `write_to_visc_pressure` is true (pre-viscosity projection), writes solved pressure to
 * `grid.visc_pressure`; otherwise writes `grid.pressure` and adds any `grid.visc_pressure`.
 */
bool flip_solve_variational_pressure(FlipSparseMacGrid &grid,
                                     const FlipSolverSettings &settings,
                                     float substep_dt,
                                     bool write_to_visc_pressure,
                                     bool allow_warm_start,
                                     FlipPressureSolveResult &r_result,
                                     std::string &r_error);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Stick/Slip & Variational Coupled Implicit Viscosity (`flip_viscosity.cc`)
 * \{ */

struct FlipViscositySolveResult {
  int iterations = 0;
  double relative_residual = 0.0;
  bool converged = true;
  bool breakdown = false;
  bool active = false;
};

/**
 * Apply Houdini's `gasStickOnCollision` (`ocl/sim/gasStickOnCollision.cl`) normal/tangent
 * bias-falloff velocity impulse within `stick_cells * dx` outside `phi_solid < 0`.
 */
void flip_apply_stick_on_collision(FlipSparseMacGrid &grid,
                                   float stick_scale,
                                   float stick_cells,
                                   float stick_bias);

/**
 * Compute tangential slip solid boundary velocity (`gasSlipOnCollision`, swapping `vel` and
 * `solid_vel` with `normal_scale = 0, tangent_scale = slip_scale, bias = 0.9`) for viscous walls.
 */
void flip_compute_viscous_slip_velocity(const FlipSparseMacGrid &grid,
                                        float slip_scale,
                                        float stick_cells,
                                        std::array<Array<float>, 3> &r_slip_solid_vel);

/**
 * Solve Batty & Bridson (2008) / Houdini `gasviscosity` coupled full-tensor strain-rate implicit
 * viscosity `(rho*I - dt*div(2*mu*V*D(u))) u = rho*u*` with natural zero-traction free surfaces
 * (`V = 0` in air), variable per-cell `viscosity` and `density`, optional `enable_slip` walls,
 * and optional pre-viscosity divergence projection (`r_pre_proj_result`).
 */
bool flip_solve_variational_viscosity(FlipSparseMacGrid &grid,
                                      const FlipSolverSettings &settings,
                                      float substep_dt,
                                      FlipViscositySolveResult &r_result,
                                      FlipPressureSolveResult *r_pre_proj_result,
                                      std::string &r_error);

/** \} */

}  // namespace blender::geometry
