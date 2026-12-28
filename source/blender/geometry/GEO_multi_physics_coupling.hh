/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Shared cross-solver multi-physics coupling contract (pure C++17).
 *
 * IMPORTANT: Keep this header strictly free of BLI/BKE/CUDA-macro includes so both MSVC
 * and standalone `nvcc.exe -std=c++17` (FLIP, Pyro, Deformable CUDA objects) compile it cleanly.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace blender::geometry::coupling {

struct CouplingVec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};
static_assert(sizeof(CouplingVec3) == 12, "CouplingVec3 must be 12 bytes");

struct CouplingBodyWrench {
  int32_t collider_id = -1; /* RBD body index [0..num_bodies-1] */
  int32_t contact_count = 0;
  CouplingVec3 com = {};
  CouplingVec3 force = {};  /* Net force (N) over macro_dt */
  CouplingVec3 torque = {}; /* Net torque (N*m) about com over macro_dt */
};
static_assert(sizeof(CouplingBodyWrench) == 44, "CouplingBodyWrench must be 44 bytes");

struct CouplingMomentumDeposit {
  CouplingVec3 pos = {};
  CouplingVec3 impulse = {}; /* -F_fluid_to_solid * dt (kg*m/s) */
  float radius = 0.0f;
  float heat_emit = 0.0f;
  float smoke_emit = 0.0f;
  float fuel_emit = 0.0f;
};

/**
 * Borrowed 8x8x8 sparse brick field view (GPU device pointers when `on_device == true`,
 * else host pointers). Local voxel linear index inside each 512-voxel tile is
 * `lx | (ly << 3) | (lz << 6)` matching `FlipSparseMacGrid` and `PyroSparseMacGrid`.
 */
struct MultiCudaFieldView {
  bool valid = false;
  bool on_device = false;
  int32_t device_id = 0;
  int32_t num_tiles = 0; /* 8x8x8 = 512 voxels per tile */
  float dx = 0.05f;
  CouplingVec3 origin = {};
  int32_t bounds[6] = {0, 0, 0, 0, 0, 0};
  float fluid_density = 1000.0f; /* ~1000 for FLIP, ~1.225 for Pyro */
  bool vel_is_mac_staggered = false;

  const int32_t *tile_coords = nullptr; /* 3 * num_tiles (bx, by, bz) */
  const float *vel_x = nullptr;         /* 512 * num_tiles */
  const float *vel_y = nullptr;
  const float *vel_z = nullptr;
  const float *pressure = nullptr;    /* 512 * num_tiles (optional) */
  const float *phi_surface = nullptr; /* 512 * num_tiles (<0 inside liquid, FLIP) */
  const float *density = nullptr;     /* 512 * num_tiles (Pyro) */
  const float *temperature = nullptr; /* 512 * num_tiles (Pyro) */
  const float *flame = nullptr;       /* 512 * num_tiles (Pyro) */
  void *cuda_stream = nullptr;
};

/**
 * Stabilize coupled 6-DOF body wrenches using mass-ratio under-relaxation,
 * maximum delta-v per macro step clamping, and angular torque clamping.
 */
void stabilize_body_wrenches(const float *body_masses,
                             const CouplingVec3 *body_velocities,
                             int32_t num_bodies,
                             float macro_dt,
                             float relaxation,
                             float max_delta_v_per_step,
                             std::vector<CouplingBodyWrench> &io_wrenches);

/**
 * Hash-accelerated CPU trilinear sampling of a host-resident 8x8x8 sparse tile field view.
 * Any output pointer (`r_vel`, `r_grad_p`, `r_liquid_fraction`, `r_temperature`) may be null.
 */
void sample_field_view_on_cpu(const MultiCudaFieldView &view,
                              const CouplingVec3 *positions,
                              size_t count,
                              CouplingVec3 *r_vel,
                              CouplingVec3 *r_grad_p,
                              float *r_liquid_fraction,
                              float *r_temperature);

/**
 * Compute aerodynamic drag and pressure-gradient blast wrenches on rigid bodies
 * from a host-resident Pyro `MultiCudaFieldView`.
 */
void compute_rbd_blast_wrenches_on_cpu(const MultiCudaFieldView &pyro_view,
                                       const CouplingVec3 *body_coms,
                                       const CouplingVec3 *body_extents,
                                       const CouplingVec3 *body_vels,
                                       int32_t num_bodies,
                                       float blast_scale,
                                       float drag_coeff,
                                       std::vector<CouplingBodyWrench> &r_wrenches);

/**
 * Accumulate `src` wrenches into `dst` (matching by `collider_id`, scaled by `weight`).
 */
void accumulate_body_wrenches(const std::vector<CouplingBodyWrench> &src,
                              std::vector<CouplingBodyWrench> &dst,
                              float weight = 1.0f);

}  // namespace blender::geometry::coupling

namespace blender::geometry {

/* -------------------------------------------------------------------- */
/** \name Per-Solver Coupling Input/Output Contracts
 * Shared across `bf_geometry` solvers, CUDA translation units, and Geometry Nodes steppers.
 * \{ */

struct FlipCouplingInputs {
  const coupling::CouplingVec3 *collider_coms = nullptr;
  int32_t num_collider_bodies = 0;

  const coupling::CouplingMomentumDeposit *porous_deposits = nullptr;
  size_t num_porous_deposits = 0;

  const coupling::MultiCudaFieldView *pyro_field = nullptr;
  float pyro_blast_scale = 1.0f;
  float pyro_evap_rate = 0.0f;

  bool want_collider_wrenches = false;
  bool want_field_view = false;
};

struct FlipCouplingOutputs {
  std::vector<coupling::CouplingBodyWrench> collider_wrenches;
  std::vector<coupling::CouplingMomentumDeposit> pyro_spray_emissions;
  coupling::MultiCudaFieldView field_view;
};

struct PyroCouplingInputs {
  const coupling::MultiCudaFieldView *flip_field = nullptr;

  const coupling::CouplingMomentumDeposit *thermal_deposits = nullptr;
  size_t num_thermal_deposits = 0;

  const coupling::CouplingVec3 *rbd_body_coms = nullptr;
  const coupling::CouplingVec3 *rbd_body_extents = nullptr;
  const coupling::CouplingVec3 *rbd_body_vels = nullptr;
  int32_t num_rbd_bodies = 0;
  float blast_scale = 1.0f;
  float drag_coeff = 0.8f;

  bool want_field_view = false;
};

struct PyroCouplingOutputs {
  coupling::MultiCudaFieldView field_view;
  std::vector<coupling::CouplingBodyWrench> rbd_blast_wrenches;
};

struct DeformableCouplingInputs {
  const int32_t *collider_rbd_ids = nullptr;
  const coupling::CouplingVec3 *collider_coms = nullptr;
  int32_t num_colliders = 0;

  const int32_t *constraint_rbd_ids = nullptr;
  int32_t num_constraints = 0;

  const coupling::MultiCudaFieldView *flip_field = nullptr;
  float porous_drag = 2.0f;
  float buoyancy_scale = 1.0f;
  float wetness_rate = 0.5f;

  const coupling::MultiCudaFieldView *pyro_field = nullptr;
  float aero_drag = 0.5f;
  float aero_lift = 0.15f;
  float burn_rate = 0.0f;
  float ignition_temp = 0.8f;
};

struct DeformableCouplingOutputs {
  std::vector<coupling::CouplingBodyWrench> rbd_wrenches;
  std::vector<coupling::CouplingMomentumDeposit> flip_porous_deposits;
  std::vector<coupling::CouplingMomentumDeposit> pyro_thermal_deposits;
};

/** \} */

}  // namespace blender::geometry
