/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * Frozen node-level domain stepping contract shared between the 5 standalone Geometry Nodes
 * physics solvers (RBD, Vellum, XPBD, FLIP, Pyro) and the unified `Multi-Physics Solver`.
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "BLI_math_matrix_types.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_vector.hh"

#include "BKE_geometry_set.hh"

#include "FN_field.hh"

#include "GEO_deformable_solver.hh"
#include "GEO_flip_solver.hh"
#include "GEO_multi_physics_coupling.hh"
#include "GEO_pyro_solver.hh"

#include "NOD_geometry_exec.hh"
#include "NOD_geometry_nodes_bundle.hh"

namespace blender::nodes {

/**
 * Shared dynamic/kinematic collider proxy exchanged between domains during a coupled macro step.
 * `rbd_body_id` indexes into the RBD body table (or `-1` if originating from a non-RBD domain).
 */
struct SharedColliderProxy {
  std::string key;
  int32_t rbd_body_id = -1;
  float mass = 0.0f;
  float3 com = float3(0.0f);
  float3 lin_vel = float3(0.0f);
  float3 ang_vel = float3(0.0f);
  float3 half_extents = float3(0.25f);
  bke::GeometrySet prev_geo;
  bke::GeometrySet curr_geo;
};

namespace rbd_world {

struct RbdDomainStepOptions {
  int engine = 0; /* 0 = Jolt (3D), 1 = Box3D (3D), 2 = Box2D (2D XY) */
  float3 gravity = float3(0.0f, 0.0f, -9.81f);
  fn::Field<float3> force_field = fn::Field<float3>(float3(0.0f));
  fn::Field<float3> torque_field = fn::Field<float3>(float3(0.0f));
  float dt = 1.0f / 24.0f;
  int substeps = 2;
  int velocity_steps = 12;
  int position_steps = 4;
  float contact_hertz = 60.0f;
  float contact_damping = 1.0f;
  bool ccd = false;
  bool allow_sleeping = true;
  float sleep_threshold = 0.03f;
  float penetration_slop = 0.002f;
  bool reset = false;
  bool extract_collider_proxies = false;
};

struct RbdDomainStepResult {
  BundlePtr world_out;
  bke::GeometrySet bodies_geo;
  Vector<SharedColliderProxy> body_proxies;
  Vector<float> body_masses;
  Vector<geometry::coupling::CouplingVec3> body_vels;
  float step_ms = 0.0f;
};

RbdDomainStepResult step_rbd_domain(
    GeoNodeExecParams &params,
    BundlePtr world_in,
    const RbdDomainStepOptions &opts,
    Span<geometry::coupling::CouplingBodyWrench> external_wrenches = {},
    Span<SharedColliderProxy> extra_colliders = {});

}  // namespace rbd_world

namespace vellum_world {

struct VellumDomainStepOptions {
  float dt = 1.0f / 24.0f;
  geometry::DeformableSolverSettings settings;
  bool reset = false;
};

struct VellumDomainStepResult {
  BundlePtr world_out;
  bke::GeometrySet combined_geo;
  float step_ms = 0.0f;
};

VellumDomainStepResult step_vellum_domain(
    GeoNodeExecParams &params,
    BundlePtr world_in,
    BundlePtr effectors_in,
    const VellumDomainStepOptions &opts,
    Span<SharedColliderProxy> extra_colliders = {},
    const geometry::DeformableCouplingInputs *coupling_in = nullptr,
    geometry::DeformableCouplingOutputs *coupling_out = nullptr);

}  // namespace vellum_world

namespace xpbd_world {

struct XpbdDomainStepOptions {
  float dt = 1.0f / 25.0f;
  int substeps = 10;
  int constraint_iterations = 1;
  float interpolation_begin = 0.0f;
  float interpolation_end = 1.0f;
  std::string geometry_tag_filter;
  float4x4 simulation_to_world = float4x4::identity();
  std::string solver_path;
  float flip_drag = 2.0f;
  float flip_buoyancy = 1.0f;
  float pyro_drag = 0.5f;
};

struct XpbdDomainStepResult {
  BundlePtr world_out;
  bke::GeometrySet combined_geo;
  std::vector<geometry::coupling::CouplingBodyWrench> rbd_wrenches;
  std::vector<geometry::coupling::CouplingMomentumDeposit> fluid_deposits;
  float step_ms = 0.0f;
};

XpbdDomainStepResult step_xpbd_domain(
    GeoNodeExecParams &params,
    BundlePtr world_in,
    const XpbdDomainStepOptions &opts,
    Span<SharedColliderProxy> extra_colliders = {},
    const geometry::coupling::MultiCudaFieldView *flip_field = nullptr,
    const geometry::coupling::MultiCudaFieldView *pyro_field = nullptr);

}  // namespace xpbd_world

namespace flip_world {

struct FlipDomainStepOptions {
  float delta_time = 1.0f / 24.0f;
  float time_scale = 1.0f;
  geometry::FlipVelocityTransfer velocity_transfer = geometry::FlipVelocityTransfer::APIC;
  float flip_ratio = 0.95f;
  int min_substeps = 1;
  int max_substeps = 4;
  float cfl_number = 2.5f;
  int pressure_iterations = 150;
  bool reset = false;
};

struct FlipDomainStepResult {
  BundlePtr world_out;
  bke::GeometrySet fluid_geo;
  float step_ms = 0.0f;
};

FlipDomainStepResult step_flip_domain(GeoNodeExecParams &params,
                                      BundlePtr world_in,
                                      const FlipDomainStepOptions &opts,
                                      Span<SharedColliderProxy> extra_colliders = {},
                                      const geometry::FlipCouplingInputs *coupling_in = nullptr,
                                      geometry::FlipCouplingOutputs *coupling_out = nullptr);

}  // namespace flip_world

namespace pyro_world {

struct PyroDomainStepOptions {
  float delta_time = 1.0f / 24.0f;
  float time_scale = 1.0f;
  geometry::PyroAdvectionMethod advection_method = geometry::PyroAdvectionMethod::MacCormack;
  bool advect_reflect = true;
  int min_substeps = 1;
  int max_substeps = 4;
  float cfl_number = 1.5f;
  int pressure_iterations = 150;
  bool reset = false;
};

struct PyroDomainStepResult {
  BundlePtr world_out;
  bke::GeometrySet volume_geo;
  float step_ms = 0.0f;
};

PyroDomainStepResult step_pyro_domain(GeoNodeExecParams &params,
                                      BundlePtr world_in,
                                      const PyroDomainStepOptions &opts,
                                      Span<SharedColliderProxy> extra_colliders = {},
                                      const geometry::PyroCouplingInputs *coupling_in = nullptr,
                                      geometry::PyroCouplingOutputs *coupling_out = nullptr);

}  // namespace pyro_world

namespace mpm_world {

struct MpmDomainStepOptions {
  float delta_time = 1.0f / 24.0f;
  float time_scale = 1.0f;
  int substeps = 0;
  bool reset = false;
  bool has_config = false;
};

struct MpmDomainStepResult {
  nodes::BundlePtr world_out;
  bke::GeometrySet particles_geo;
  std::vector<geometry::coupling::CouplingBodyWrench> rbd_wrenches;
  std::vector<geometry::coupling::CouplingMomentumDeposit> fluid_deposits;
  std::vector<geometry::coupling::CouplingMomentumDeposit> pyro_deposits;
  geometry::coupling::MultiCudaFieldView field_view;
  double step_ms = 0.0;
};

MpmDomainStepResult step_mpm_domain(
    GeoNodeExecParams &params,
    nodes::BundlePtr world_in,
    const MpmDomainStepOptions &opts,
    Span<SharedColliderProxy> extra_colliders = {},
    const geometry::coupling::MultiCudaFieldView *flip_field = nullptr,
    const geometry::coupling::MultiCudaFieldView *pyro_field = nullptr);

}  // namespace mpm_world

}  // namespace blender::nodes
