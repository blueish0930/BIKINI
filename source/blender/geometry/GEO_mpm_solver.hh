/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Public Houdini-inspired Sparse GPU MLS-MPM (Moving Least Squares Material Point Method)
 * multi-material physics solver API (CUDA GPU primary + multi-threaded TBB CPU fallback).
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "BKE_geometry_set.hh"

#include "GEO_multi_physics_coupling.hh"

namespace blender {
struct PointCloud;
namespace bke {
class PointCloudGpuDisplaySource;
}
}  // namespace blender

namespace blender::geometry::cuda {
struct MpmCudaResidentHandle;
}  // namespace blender::geometry::cuda

namespace blender::geometry {

/* -------------------------------------------------------------------- */
/** \name Canonical PointCloud / Geometry Attribute Names
 * \{ */

namespace mpm_names {

inline constexpr StringRefNull attr_position = "position";
inline constexpr StringRefNull attr_velocity = "velocity";
inline constexpr StringRefNull attr_velocity_houdini = "v";
inline constexpr StringRefNull attr_radius = "radius";
inline constexpr StringRefNull attr_id = "id";
inline constexpr StringRefNull attr_material_id = "mpm_material_id";
inline constexpr StringRefNull attr_volume_ratio = "mpm_volume_ratio";
inline constexpr StringRefNull attr_plastic_strain = "mpm_plastic_strain";
inline constexpr StringRefNull attr_mass = "mpm_mass";
inline constexpr StringRefNull attr_sleep = "mpm_sleep";
inline constexpr StringRefNull attr_internal_F0 = "__mpm_F0";
inline constexpr StringRefNull attr_internal_F1 = "__mpm_F1";
inline constexpr StringRefNull attr_internal_F2 = "__mpm_F2";
inline constexpr StringRefNull attr_internal_C0 = "__mpm_C0";
inline constexpr StringRefNull attr_internal_C1 = "__mpm_C1";
inline constexpr StringRefNull attr_internal_C2 = "__mpm_C2";
inline constexpr StringRefNull attr_internal_flags = "__mpm_flags";

}  // namespace mpm_names

/** \} */

/* -------------------------------------------------------------------- */
/** \name Solver, Container, Material, Source, Collider & Force Enums
 * \{ */

enum class MpmDeviceMode : int {
  Auto = 0, /* Use CUDA GPU if available, else multi-threaded TBB CPU. */
  CUDA = 1, /* Prefer NVIDIA CUDA GPU (falls back to CPU with warning if unavailable). */
  CPU = 2,  /* Force deterministic multi-threaded TBB CPU execution. */
};

enum class MpmBoundsMode : int {
  Box = 0,
  FromGeometry = 1,
  DynamicUnbounded = 2,
};

enum MpmClosedBoundsMask : uint8_t {
  MPM_BOUND_X_NEG = (1u << 0),
  MPM_BOUND_X_POS = (1u << 1),
  MPM_BOUND_Y_NEG = (1u << 2),
  MPM_BOUND_Y_POS = (1u << 3),
  MPM_BOUND_Z_NEG = (1u << 4),
  MPM_BOUND_Z_POS = (1u << 5),
  MPM_BOUND_TANK_OPEN_TOP = 0x1Fu,
  MPM_BOUND_ALL_CLOSED = 0x3Fu,
};

enum class MpmMaterialPreset : int {
  Liquid = 0,        /* Weakly compressible Tait EOS + Newtonian viscosity (0 SVD). */
  GranularSand = 1,  /* Drucker-Prager granular sand / soil with optional cohesion & breakable toggle. */
  Snow = 2,          /* Stomakhin (2013) clamped corotated snow with exponential hardening. */
  Hyperelastic = 3,  /* Rubber / jelly / soft tissue (Neo-Hookean or Fixed Corotated). */
  Elastoplastic = 4, /* Metal / clay / mud (Hencky J2 Von Mises yield). */
};

enum class MpmElasticityModel : int {
  NeoHookean = 0, /* Hybrid invertible Neo-Hookean (SVD-free when det(F) > 0.1). */
  Corotated = 1,  /* Fixed Corotated elasticity (Signed 3x3 SVD). */
};

enum class MpmEmitMode : int {
  InitialFill = 0,
  Continuous = 1,
  Drain = 2,
};

enum class MpmFillMethod : int {
  Volume = 0,
  Surface = 1,
  Points = 2,
};

enum class MpmPackingMode : int {
  JitteredGrid = 0,
  BCCLattice = 1,
};

enum class MpmColliderMotionMode : int {
  Auto = 0,
  Static = 1,
  AnimatedRigid = 2,
  AnimatedDeforming = 3,
};

enum class MpmCollisionType : int {
  Separating = 0,
  Slip = 1,
  Sticky = 2,
};

enum class MpmForceType : int {
  GravityWind = 0,
  Turbulence = 1,
  Vortex = 2,
  Radial = 3,
  Drag = 4,
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Node-Facing Descriptor Structs (7-Node MPM Graph)
 * \{ */

struct MpmContainerDesc {
  bool present = false;
  MpmBoundsMode bounds_mode = MpmBoundsMode::Box;
  float3 domain_min = float3(-1.0f, -1.0f, 0.0f);
  float3 domain_max = float3(1.0f, 1.0f, 2.0f);
  bke::GeometrySet bounds_geometry;

  float particle_separation = 0.02f;
  float grid_scale = 2.0f;
  bool kill_outside = true;
  uint8_t closed_bounds_mask = MPM_BOUND_ALL_CLOSED;
  float boundary_friction = 0.0f;
  float boundary_padding = 0.0f;

  float effective_dx() const
  {
    const float sep = (particle_separation > 1e-4f) ? particle_separation : 0.02f;
    const float scale = (grid_scale > 0.25f) ? grid_scale : 2.0f;
    return sep * scale;
  }
};

struct MpmMaterialDesc {
  int material_id = 0;
  std::string tag;
  MpmMaterialPreset preset = MpmMaterialPreset::GranularSand;
  MpmElasticityModel elasticity_model = MpmElasticityModel::NeoHookean;

  /* Common physical properties. */
  float density = 1600.0f;
  float youngs_modulus = 2.0e5f;
  float poissons_ratio = 0.2f;

  /* Fluid & viscosity (`Liquid`). */
  float bulk_modulus = 2.5e5f;
  float dynamic_viscosity = 0.0f;
  float tensile_clamp = 0.0f;

  /* Granular Sand / Soil (`GranularSand` — Klar 2016 + Tampubolon 2017). */
  float friction_angle_deg = 30.0f;
  float cohesion = 0.0f;
  /** When true, tensile volumetric strain beyond `cohesion_break_strain` permanently breaks
   * cohesion for that particle (clumping/crumbling wet sand or soil). */
  bool breakable_cohesion = false;
  float cohesion_break_strain = 0.05f;
  float volume_correction = 0.5f;

  /* Snow (`Snow` — Stomakhin 2013). */
  float critical_compression = 2.5e-2f;
  float critical_stretch = 7.5e-3f;
  float hardening = 10.0f;

  /* Elastoplastic Metal / Clay (`Elastoplastic` — Hencky J2 Von Mises). */
  float yield_stress = 5.0e4f;

  /* Per-material block sleeping override. */
  bool enable_sleeping = true;
  float sleep_velocity = 0.02f;
  int sleep_frames = 12;
};

struct MpmSourceDesc {
  bke::GeometrySet geometry;
  MpmMaterialDesc material;
  bool has_explicit_material = false;

  MpmEmitMode emit_mode = MpmEmitMode::InitialFill;
  MpmFillMethod fill_method = MpmFillMethod::Volume;
  MpmPackingMode packing = MpmPackingMode::JitteredGrid;
  float3 initial_velocity = float3(0.0f);
  float particle_separation_override = 0.0f; /* 0 = inherit from Container */

  float jitter = 0.25f;
  float surface_thickness = 0.05f;
  int seed = 0;
  int max_particles = 5000000;
};

struct MpmColliderDesc {
  bke::GeometrySet geometry;
  bke::GeometrySet previous_geometry;
  bool enable = true;
  MpmColliderMotionMode motion_mode = MpmColliderMotionMode::Auto;
  MpmCollisionType collision_type = MpmCollisionType::Separating;

  float friction = 0.4f;
  float bounce = 0.0f;
  float adhesion = 0.0f;
  bool kill_particles = false;

  float thickness_margin = 0.0f;
  float voxel_size = 0.0f; /* 0 = auto match solver dx */
  uint64_t collider_id = 0;
};

struct MpmForceDesc {
  MpmForceType type = MpmForceType::GravityWind;
  bool enable = true;
  std::string material_tag; /* Empty = untagged global force evaluated on active grid nodes. */

  float3 vector = float3(0.0f, 0.0f, -9.81f);
  float3 center = float3(0.0f);
  float3 axis = float3(0.0f, 0.0f, 1.0f);

  float strength = 1.0f;
  float frequency = 1.0f;
  float speed = 1.0f;

  bool enable_falloff = false;
  float falloff_radius = 1.0f;
  float falloff_power = 2.0f;
};

struct MpmSolverSettings {
  MpmDeviceMode device = MpmDeviceMode::Auto;
  float time_scale = 1.0f;
  float apic_damping = 0.0f;
  float velocity_damping = 0.0f;
  float3 gravity = float3(0.0f, 0.0f, -9.81f);

  /* Adaptive CFL vs fixed substepping. */
  bool adaptive_substeps = true;
  float cfl_number = 0.4f;
  int min_substeps = 1;
  int max_substeps = 256;
  int fixed_substeps = 4;
  float max_velocity = 100.0f;

  /* Sleeping & determinism. */
  bool enable_block_sleeping = false;
  bool deterministic_mode = false;

  int max_particles_cap = 20000000;
  uint32_t random_seed = 0;

  /* Persistent cross-frame VRAM session caching (Simulation Zone). */
  uint64_t solver_cache_key = 0;
  uint64_t eval_instance_key = 0;
  float sim_frame = 0.0f;
  bool use_persistent_cache = true;
  bool export_cpu_pointcloud = false;
};

struct MpmExtractOptions {
  int material_id_filter = -1; /* -1 = all materials */
  bool export_velocity = true;
  bool export_material_id = false;
  bool export_volume_ratio = false;
  bool export_plastic_strain = false;
  bool export_active_bricks = false;
  bool export_internal_state = false;
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Particle State, Stats, Resident Handle & Entry Points
 * \{ */

using MpmResidentHandle = cuda::MpmCudaResidentHandle;

struct MpmParticleData {
  Vector<float3> positions;
  Vector<float3> velocities;
  Vector<int64_t> ids;
  Vector<int> material_ids;
  Vector<float> radii;
  Vector<float> masses;
  Vector<float> volume_ratios;
  Vector<float> plastic_strains;
  Vector<uint8_t> flags;
  Vector<uint8_t> sleep_counters;

  /** Internal per-particle state persisted on World's internal PointCloud for lossless bake /
   * GPU<->CPU handoff (rows 0..2 of deformation gradient F_E and APIC affine matrix C_p). */
  Vector<float3> def_F_r0;
  Vector<float3> def_F_r1;
  Vector<float3> def_F_r2;
  Vector<float3> apic_c_r0;
  Vector<float3> apic_c_r1;
  Vector<float3> apic_c_r2;

  /** Persistent Simulation Zone state metadata (`Blender.MpmState` bundle). */
  int64_t next_id = 0;
  int sim_frame = 0;
  bool initialized = false;

  /**
   * Immutable CoW CUDA VRAM snapshot carried across Simulation Zone and into
   * zero-readback viewport display / lazy CPU materialization.
   */
  std::shared_ptr<const MpmResidentHandle> resident_handle;
  bool input_pc_matches_resident = false;
};

struct MpmActiveBrickBox {
  float3 bmin = float3(0.0f);
  float3 bmax = float3(0.0f);
  int state = 2; /* 0 = ASLEEP, 1 = CUSHION, 2 = AWAKE */
};

struct MpmSolverStats {
  double total_ms = 0.0;
  double topology_ms = 0.0;
  double p2g_ms = 0.0;
  double grid_update_ms = 0.0;
  double g2p_ms = 0.0;
  double constitutive_ms = 0.0;
  double collider_ms = 0.0;

  int particle_count = 0;
  int solid_particle_count = 0;
  int active_bricks = 0;
  int awake_bricks = 0;
  int cushion_bricks = 0;
  int asleep_bricks = 0;
  int internal_substeps = 0;
  int particles_emitted = 0;
  int particles_killed = 0;
  float max_speed = 0.0f;

  bool used_gpu = false;
  bool cache_hit = false;
  bool brick_pool_overflow = false;
  bool cfl_clamped = false;
};

struct MpmResidentInfo {
  int32_t device_id = 0;
  uint64_t solver_cache_key = 0;
  uint64_t eval_instance_key = 0;
  int32_t sim_frame = 0;
  uint64_t version = 0;
  int32_t particle_count = 0;
  int32_t solid_particle_count = 0;
  int64_t next_id = 0;
  float dx = 0.04f;
  float particle_radius = 0.01f;
  float3 bounds_min = float3(0.0f);
  float3 bounds_max = float3(0.0f);
};

/** Return true if NVIDIA CUDA MPM execution is compiled in and available on this machine. */
bool mpm_solver_cuda_is_available(std::string *r_error = nullptr);

/** Free all persistent cross-frame GPU/CPU MPM caches before GPU/process shutdown. */
void mpm_solver_free_session_caches(bool shutting_down = false);

/** Reset or evict a single solver persistent cache entry (e.g. Frame 1 reset). */
void mpm_solver_reset_cache_key(uint64_t solver_cache_key,
                                float sim_frame,
                                bool evict_entry = false);

/** Precompute derived Lamé constants `(mu, lambda)`, Drucker-Prager `alpha_dp`, and acoustic speed. */
void mpm_material_resolve_derived(const MpmMaterialDesc &desc,
                                  float &r_mu,
                                  float &r_lambda,
                                  float &r_alpha_dp,
                                  float &r_sound_speed);

/** Seed preview or emission particles from an `MPM Source` geometry descriptor (TBB parallel). */
bool mpm_sample_source_particles(const MpmSourceDesc &source,
                                 float default_separation,
                                 uint32_t frame_seed,
                                 Vector<float3> &r_positions,
                                 Vector<float3> &r_velocities,
                                 Vector<float> &r_radii);

/** Multi-physics 2-way coupling inputs for `mpm_solver_step`. */
struct MpmCouplingInputs {
  const int32_t *collider_rbd_ids = nullptr;
  const coupling::CouplingVec3 *collider_coms = nullptr;
  int32_t num_colliders = 0;

  const coupling::MultiCudaFieldView *flip_field = nullptr;
  const coupling::MultiCudaFieldView *pyro_field = nullptr;

  float fluid_drag = 6.0f;
  float buoyancy_scale = 1.0f;
  float aero_drag = 1.2f;
};

/** Multi-physics 2-way coupling outputs from `mpm_solver_step`. */
struct MpmCouplingOutputs {
  std::vector<coupling::CouplingBodyWrench> rbd_wrenches;
  std::vector<coupling::CouplingMomentumDeposit> fluid_deposits;
  std::vector<coupling::CouplingMomentumDeposit> pyro_deposits;
};

/** Advance the Sparse MLS-MPM simulation by `frame_dt` seconds (CUDA GPU primary or TBB CPU). */
bool mpm_solver_step(const MpmSolverSettings &settings,
                     const MpmContainerDesc &container,
                     Span<MpmMaterialDesc> materials,
                     Span<MpmSourceDesc> sources,
                     Span<MpmColliderDesc> colliders,
                     Span<MpmForceDesc> forces,
                     MpmParticleData &io_particles,
                     float frame_dt,
                     Vector<MpmActiveBrickBox> *r_active_bricks,
                     MpmSolverStats *r_stats,
                     std::string &r_error);

/** Advance the Sparse MLS-MPM simulation with 2-way multi-physics coupling. */
bool mpm_solver_step(const MpmSolverSettings &settings,
                     const MpmContainerDesc &container,
                     Span<MpmMaterialDesc> materials,
                     Span<MpmSourceDesc> sources,
                     Span<MpmColliderDesc> colliders,
                     Span<MpmForceDesc> forces,
                     MpmParticleData &io_particles,
                     float frame_dt,
                     Vector<MpmActiveBrickBox> *r_active_bricks,
                     MpmSolverStats *r_stats,
                     std::string &r_error,
                     const MpmCouplingInputs *coupling_in,
                     MpmCouplingOutputs *coupling_out);

/** Query metadata from an immutable CUDA-resident MPM snapshot without reading back particles. */
MpmResidentInfo mpm_resident_get_info(const MpmResidentHandle &handle);

/** Lazily download requested particle channels from CUDA VRAM to host `MpmParticleData`. */
bool mpm_resident_materialize_particles(const MpmResidentHandle &handle,
                                        const MpmExtractOptions &options,
                                        MpmParticleData &r_particles,
                                        std::string &r_error);

/** Lazily download active 4x4x4 sparse brick AABBs for `MPM Extract` debug visualization. */
bool mpm_resident_materialize_active_bricks(const MpmResidentHandle &handle,
                                            Vector<MpmActiveBrickBox> &r_bricks,
                                            std::string &r_error);

/**
 * Wrap an immutable CUDA MPM snapshot as a zero-readback `bke::PointCloudGpuDisplaySource`
 * compatible with `draw/intern/draw_flip_fluid_viewport.cc` (Vulkan/OpenGL interop + lazy Cycles
 * materialization) with zero edits to `draw/`.
 * `surface_mode`: 0 = discrete fine grains (dry Sand), 1 = smooth fluid (Liquid),
 * 2 = cohesive continuum chunks (Snow / cohesive Mud / Hyperelastic / Elastoplastic).
 */
std::shared_ptr<const bke::PointCloudGpuDisplaySource> mpm_resident_create_display_source(
    std::shared_ptr<const MpmResidentHandle> handle,
    float particle_radius,
    int surface_mode = 0);

/** \} */

}  // namespace blender::geometry
