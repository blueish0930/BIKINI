/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Pure standard-C++17 host-to-CUDA contract for the Sparse GPU MLS-MPM Solver.
 *
 * IMPORTANT: Compiled by both MSVC (`mpm_solver.cc`, `mpm_collider_sdf.cc`) and standalone
 * `nvcc.exe` (`mpm_solver_cuda.cu`, which does not receive Blender's `BLI_*` / `BKE_*` / `DNA_*`
 * include paths). Keep this header 100% free of Blender headers and CUDA runtime macros.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../GEO_multi_physics_coupling.hh"

namespace blender::geometry::cuda {

struct MpmCudaResidentHandle;

/* -------------------------------------------------------------------- */
/** \name Layout-Compatible POD Vector / Matrix Primitives
 * \{ */

/** Layout-compatible with both `blender::float3` and CUDA `::float3` (12 bytes). */
struct MpmCudaVec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};
static_assert(sizeof(MpmCudaVec3) == 12, "MpmCudaVec3 must be 12 bytes");

/** Layout-compatible with both `blender::float4` and CUDA `::float4` (16 bytes). */
struct MpmCudaVec4 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  float w = 0.0f;
};
static_assert(sizeof(MpmCudaVec4) == 16, "MpmCudaVec4 must be 16 bytes");

/** Layout-compatible with both `blender::int3` and CUDA `::int3` (12 bytes). */
struct MpmCudaInt3 {
  int32_t x = 0;
  int32_t y = 0;
  int32_t z = 0;
};
static_assert(sizeof(MpmCudaInt3) == 12, "MpmCudaInt3 must be 12 bytes");

/** Row-major 3x3 matrix (`m[row * 3 + col]`, 36 bytes). */
struct MpmCudaMat3 {
  float m[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
};
static_assert(sizeof(MpmCudaMat3) == 36, "MpmCudaMat3 must be 36 bytes");

/** Symmetric 3x3 Kirchhoff stress tensor `(xx, yy, zz, xy, xz, yz)` (24 bytes). */
struct MpmCudaSymMat3 {
  float xx = 0.0f;
  float yy = 0.0f;
  float zz = 0.0f;
  float xy = 0.0f;
  float xz = 0.0f;
  float yz = 0.0f;
};
static_assert(sizeof(MpmCudaSymMat3) == 24, "MpmCudaSymMat3 must be 24 bytes");

/** \} */

/* -------------------------------------------------------------------- */
/** \name Sparse Brick Constants & Enumerations
 * \{ */

inline constexpr int32_t MPM_CUDA_BRICK_SHIFT = 2;
inline constexpr int32_t MPM_CUDA_BRICK_DIM = 4;
inline constexpr int32_t MPM_CUDA_BRICK_MASK = 3;
inline constexpr int32_t MPM_CUDA_BRICK_NODES = 64; /* 4 * 4 * 4 */
inline constexpr int32_t MPM_CUDA_HALO_DIM = 6;     /* [0..5]^3 positive-octant B-spline halo */
inline constexpr int32_t MPM_CUDA_HALO_NODES = 216; /* 6 * 6 * 6 */
inline constexpr int32_t MPM_CUDA_OCTANT_COUNT = 8; /* {0, +1}^3 */
inline constexpr uint32_t MPM_CUDA_EMPTY_KEY = 0xFFFFFFFFu;
inline constexpr int32_t MPM_CUDA_MAX_MATERIALS = 64;

enum MpmCudaMaterialModel : int32_t {
  /** Weakly compressible Tait EOS + Newtonian viscosity (scalar J only; 0 SVD, 0 F storage). */
  MPM_CUDA_MAT_LIQUID = 0,
  /** Hybrid invertible Neo-Hookean (SVD-free for det(F) > 0.1; Signed-SVD fallback <= 0.1). */
  MPM_CUDA_MAT_NEO_HOOKEAN = 1,
  /** Fixed corotated elastic solid (Signed 3x3 SVD). */
  MPM_CUDA_MAT_COROTATED = 2,
  /** Stomakhin (2013) clamped corotated snow with exponential plastic hardening. */
  MPM_CUDA_MAT_SNOW = 3,
  /** Klar (2016) + Tampubolon (2017) cohesive & volume-corrected Drucker-Prager granular sand. */
  MPM_CUDA_MAT_SAND_DP = 4,
  /** Hencky J2 Von Mises elastoplastic metal / clay / mud. */
  MPM_CUDA_MAT_VON_MISES = 5,
};

enum MpmCudaParticleFlags : uint8_t {
  MPM_CUDA_PFLAG_NONE = 0,
  MPM_CUDA_PFLAG_DEAD = (1u << 0),
  /** Permanently disables cohesion on a MAT_SAND_DP particle when breakable_cohesion triggers. */
  MPM_CUDA_PFLAG_COHESION_BROKEN = (1u << 1),
  MPM_CUDA_PFLAG_SLEEPING = (1u << 2),
  MPM_CUDA_PFLAG_EMITTED = (1u << 3),
};

enum MpmCudaBoundsMode : int32_t {
  MPM_CUDA_BOUNDS_BOX = 0,
  MPM_CUDA_BOUNDS_FROM_GEOMETRY = 1,
  MPM_CUDA_BOUNDS_DYNAMIC_UNBOUNDED = 2,
};

enum MpmCudaClosedBoundsMask : uint8_t {
  MPM_CUDA_BOUND_X_NEG = (1u << 0),
  MPM_CUDA_BOUND_X_POS = (1u << 1),
  MPM_CUDA_BOUND_Y_NEG = (1u << 2),
  MPM_CUDA_BOUND_Y_POS = (1u << 3),
  MPM_CUDA_BOUND_Z_NEG = (1u << 4),
  MPM_CUDA_BOUND_Z_POS = (1u << 5),
  MPM_CUDA_BOUND_TANK_OPEN_TOP = 0x1Fu,
  MPM_CUDA_BOUND_ALL_CLOSED = 0x3Fu,
};

enum MpmCudaCollisionType : int32_t {
  MPM_CUDA_COLLIDE_SEPARATING = 0,
  MPM_CUDA_COLLIDE_SLIP = 1,
  MPM_CUDA_COLLIDE_STICKY = 2,
};

enum MpmCudaColliderMotion : int32_t {
  MPM_CUDA_MOTION_AUTO = 0,
  MPM_CUDA_MOTION_STATIC = 1,
  MPM_CUDA_MOTION_ANIMATED_RIGID = 2,
  MPM_CUDA_MOTION_ANIMATED_DEFORMING = 3,
};

enum MpmCudaForceKind : int32_t {
  MPM_CUDA_FORCE_GRAVITY_WIND = 0,
  MPM_CUDA_FORCE_TURBULENCE = 1,
  MPM_CUDA_FORCE_VORTEX = 2,
  MPM_CUDA_FORCE_RADIAL = 3,
  MPM_CUDA_FORCE_DRAG = 4,
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Material, Force, Collider, Drain & Solver Configuration Structs
 * \{ */

/** Per-material GPU constitutive parameters (copied to CUDA constant/device memory). */
struct MpmCudaMaterialParams {
  int32_t model = MPM_CUDA_MAT_LIQUID;
  int32_t material_id = 0;
  int32_t enable_sleeping = 0;
  /** When non-zero on MAT_SAND_DP, tensile strain beyond cohesion_break_strain permanently
   * sets MPM_CUDA_PFLAG_COHESION_BROKEN and drops cohesion to 0 for that particle. */
  int32_t breakable_cohesion = 0;

  /* Common mass & Lamé elasticity. */
  float density = 1000.0f;
  float youngs_modulus = 1.4e5f;
  float poissons_ratio = 0.2f;
  float mu = 5.833333e4f;
  float lambda = 3.888889e4f;
  /** Analytical maximum acoustic wave speed sqrt((K + 4/3 G) / rho) or sqrt(kappa * gamma / rho). */
  float sound_speed = 15.0f;

  /* Weakly compressible liquid (Tait EOS, gamma = 7). */
  float bulk_modulus = 2.0e5f;
  float dynamic_viscosity = 0.0f;
  float tensile_clamp = 0.0f;

  /* Granular Sand / Soil (Drucker-Prager + Tampubolon 2017 Volume Correction). */
  float friction_angle_rad = 0.5235988f; /* 30 degrees */
  float alpha_dp = 0.3265986f;           /* sqrt(2/3) * 2*sin(phi) / (3 - sin(phi)) */
  float cohesion = 0.0f;
  float cohesion_break_strain = 0.05f;
  float volume_correction = 0.0f;

  /* Snow (Stomakhin 2013). */
  float critical_compression = 2.5e-2f;
  float critical_stretch = 7.5e-3f;
  float hardening = 10.0f;

  /* Elastoplastic Metal / Clay (Hencky J2 Von Mises). */
  float yield_stress = 5.0e4f;

  /* Block sleeping thresholds. */
  float sleep_velocity = 0.02f;
  int32_t sleep_frames = 12;
  float _pad0 = 0.0f;
};

/** External force descriptor (untagged runs on grid nodes; tagged runs per particle in P2G). */
struct MpmCudaForce {
  int32_t kind = MPM_CUDA_FORCE_GRAVITY_WIND;
  int32_t enable = 1;
  /** `-1` = apply globally to all materials on active grid nodes; `>= 0` = apply only to matching
   * `material_id` during P2G. */
  int32_t material_id_filter = -1;
  int32_t use_falloff = 0;

  MpmCudaVec3 vector = {0.0f, 0.0f, -9.81f};
  MpmCudaVec3 center = {0.0f, 0.0f, 0.0f};
  MpmCudaVec3 axis = {0.0f, 0.0f, 1.0f};

  float strength = 1.0f;
  float frequency = 1.0f;
  float speed = 1.0f;
  float falloff_radius = 1.0f;
  float falloff_power = 2.0f;
  float _pad0 = 0.0f;
};

/**
 * 160-byte GPU collider descriptor supporting brick-AABB culling and sparse 4x4x4 narrow-band SDF
 * queries (cached local-space for Static / AnimatedRigid; world-space SDF + velocity bricks for
 * AnimatedDeforming).
 */
struct alignas(16) MpmCudaColliderMeta {
  /* World-to-local 3x4 affine transform (rows 0..2). Identity for world-space deforming SDFs. */
  MpmCudaVec4 w2l_row0 = {1.0f, 0.0f, 0.0f, 0.0f};
  MpmCudaVec4 w2l_row1 = {0.0f, 1.0f, 0.0f, 0.0f};
  MpmCudaVec4 w2l_row2 = {0.0f, 0.0f, 1.0f, 0.0f};

  /* Rigid motion & surface response. */
  MpmCudaVec4 lin_vel_friction = {0.0f, 0.0f, 0.0f, 0.4f};      /* xyz = lin_vel, w = friction */
  MpmCudaVec4 ang_vel_restitution = {0.0f, 0.0f, 0.0f, 0.0f};   /* xyz = ang_vel, w = bounce */
  MpmCudaVec4 pivot_adhesion = {0.0f, 0.0f, 0.0f, 0.0f};        /* xyz = pivot,   w = adhesion */

  /* World-space expanded AABB for brick-level culling + SDF voxel grid metadata. */
  MpmCudaVec4 aabb_min_margin = {1e30f, 1e30f, 1e30f, 0.0f};    /* xyz = aabb_min, w = margin */
  MpmCudaVec4 aabb_max_inv_dx = {-1e30f, -1e30f, -1e30f, 20.0f}; /* xyz = aabb_max, w = sdf_inv_dx */
  MpmCudaVec4 sdf_origin_band = {0.0f, 0.0f, 0.0f, 0.15f};      /* xyz = sdf_origin, w = background */

  uint32_t sdf_hash_offset = 0;
  uint32_t sdf_hash_mask = 0;
  uint32_t sdf_brick_offset = 0;
  /** Packed bits: [1:0]=collision_type, [3:2]=motion_mode, [4]=has_vel_bricks,
   * [5]=kill_particles, [6]=is_moving, [7]=enable. */
  uint32_t flags = 0;
};
static_assert(sizeof(MpmCudaColliderMeta) == 160, "MpmCudaColliderMeta must be 160 bytes");

enum MpmCudaColliderFlagBits : uint32_t {
  MPM_CUDA_COL_HAS_VEL_BRICKS = (1u << 4),
  MPM_CUDA_COL_KILL_PARTICLES = (1u << 5),
  MPM_CUDA_COL_IS_MOVING = (1u << 6),
  MPM_CUDA_COL_ENABLED = (1u << 7),
};

/**
 * Packed sparse 4x4x4 narrow-band SDF pool across all enabled colliders.
 * Each collider indexes `[sdf_hash_offset .. sdf_hash_offset + sdf_hash_mask]` and
 * `[sdf_brick_offset * 64 ..]` in `phi_bricks` (and `vel_bricks` when `HAS_VEL_BRICKS` is set).
 */
struct MpmCudaCollidersIO {
  std::vector<MpmCudaColliderMeta> colliders;
  /** Per-collider geometry/SDF version hash so static/rigid SDF bricks upload once and persist. */
  std::vector<uint64_t> collider_cache_keys;
  /** Open-addressing 32-bit brick hash keys (`MPM_CUDA_EMPTY_KEY` for empty slots). */
  std::vector<uint32_t> sdf_hash_keys;
  /** Corresponding local brick index (relative to `sdf_brick_offset`). */
  std::vector<uint32_t> sdf_hash_brick_ids;
  /** Flattened 4x4x4 signed distance values (`64` floats per brick, `lx + 4*ly + 16*lz`). */
  std::vector<float> sdf_phi_bricks;
  /** Optional flattened 4x4x4 surface velocity bricks for AnimatedDeforming colliders. */
  std::vector<MpmCudaVec3> sdf_vel_bricks;
  /** True when the CUDA session already holds matching SDF bricks in VRAM and the host skipped
   * deep-copying `sdf_hash_keys / sdf_hash_brick_ids / sdf_phi_bricks / sdf_vel_bricks`. */
  bool sdf_bricks_omitted = false;
  /** Optional 1-to-1 RBD body ID and COM matching `colliders` for 2-way wrench export. */
  std::vector<int32_t> collider_rbd_ids;
  std::vector<coupling::CouplingVec3> collider_coms;
};

/** Optional drain/sink volume (from MPM Source `Emit Mode == Drain`) culling entering particles. */
struct MpmCudaDrainVolume {
  MpmCudaVec3 aabb_min = {1e30f, 1e30f, 1e30f};
  MpmCudaVec3 aabb_max = {-1e30f, -1e30f, -1e30f};
  /** Optional world-space sparse 4x4x4 SDF (if empty, uses the AABB box directly). */
  MpmCudaVec3 sdf_origin = {0.0f, 0.0f, 0.0f};
  float sdf_inv_dx = 20.0f;
  std::vector<uint32_t> sdf_hash_keys;
  std::vector<uint32_t> sdf_hash_brick_ids;
  std::vector<float> sdf_phi_bricks;
};

struct MpmCudaSolverConfig {
  /* Container / domain & uniform voxel grid. */
  MpmCudaVec3 domain_min = {-1.0f, -1.0f, 0.0f};
  MpmCudaVec3 domain_max = {1.0f, 1.0f, 2.0f};
  MpmCudaVec3 grid_origin = {0.0f, 0.0f, 0.0f};
  int32_t bounds_mode = MPM_CUDA_BOUNDS_BOX;
  uint8_t closed_bounds_mask = MPM_CUDA_BOUND_ALL_CLOSED;
  bool kill_outside = true;
  float boundary_friction = 0.0f;
  float boundary_padding = 0.0f;

  float particle_separation = 0.02f;
  float grid_scale = 2.0f;
  float dx = 0.04f;

  /* Time stepping & GPU adaptive CFL. */
  float time_scale = 1.0f;
  bool adaptive_substeps = true;
  float cfl_number = 0.4f;
  int32_t min_substeps = 1;
  int32_t max_substeps = 256;
  int32_t fixed_substeps = 4;
  float max_velocity = 100.0f;
  float max_init_speed = 0.0f;

  /* Transfer, damping & gravity. */
  MpmCudaVec3 gravity = {0.0f, 0.0f, -9.81f};
  float apic_damping = 0.0f;
  float velocity_damping = 0.0f;

  /* Block-level sleeping & determinism. */
  bool enable_block_sleeping = false;
  float global_sleep_velocity = 0.02f;
  int32_t global_sleep_frames = 12;
  bool deterministic_mode = false;

  int32_t max_particles_cap = 20000000;
  uint32_t random_seed = 0;

  /* Persistent cross-frame CUDA VRAM session cache & selective export flags. */
  uint64_t solver_cache_key = 0;
  uint64_t eval_instance_key = 0;
  float sim_frame = 0.0f;
  bool use_persistent_cache = true;
  bool export_cpu_pointcloud = true;
  bool export_velocity = true;
  bool export_material_id = false;
  bool export_volume_ratio = false;
  bool export_plastic_strain = false;
  bool export_active_bricks = false;
  bool export_internal_state = false;
  const MpmCudaResidentHandle *input_resident_handle = nullptr;
  bool input_pc_matches_resident = false;
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Particle I/O, Incremental Emission, Stats & Resident Handle API
 * \{ */

/** Newly seeded particles for the current frame, appended directly on-GPU. */
struct MpmCudaEmitBatch {
  std::vector<MpmCudaVec3> positions;
  std::vector<MpmCudaVec3> velocities;
  std::vector<int32_t> material_ids;
  std::vector<float> radii;
  std::vector<float> masses;
  std::vector<int64_t> ids;

  bool empty() const
  {
    return positions.empty();
  }
  size_t size() const
  {
    return positions.size();
  }
};

/** Host-side SoA particle payload for initial upload, CPU fallback, and lazy materialization. */
struct MpmCudaParticlesIO {
  std::vector<MpmCudaVec3> positions;
  std::vector<MpmCudaVec3> velocities;
  std::vector<int64_t> ids;
  std::vector<int32_t> material_ids;
  std::vector<float> radii;
  std::vector<float> masses;
  /** Scalar J (Liquid), J_P (Snow), or volume correction q_p (Sand DP). */
  std::vector<float> volume_ratios;
  /** Accumulated scalar plastic strain diagnostic (optional export). */
  std::vector<float> plastic_strains;
  std::vector<uint8_t> flags;
  std::vector<uint8_t> sleep_counters;

  /** APIC affine velocity matrix C_p (3x3 row-major). */
  std::vector<MpmCudaMat3> apic_c;
  /** Solid elastic deformation gradient F_E (allocated only for solid particles or full host sync). */
  std::vector<MpmCudaMat3> def_F;
  /** Cached symmetric Kirchhoff stress tau_p (solid particles). */
  std::vector<MpmCudaSymMat3> stress_sym6;
  /** Maps particle index `p` -> solid index `[0..N_solid-1]`, or `-1` for `MAT_LIQUID`. */
  std::vector<int32_t> solid_slots;

  int64_t next_id = 0;
  int32_t sim_frame = 0;
  bool initialized = false;
};

struct MpmCudaActiveBrickBounds {
  MpmCudaVec3 bmin = {0.0f, 0.0f, 0.0f};
  MpmCudaVec3 bmax = {0.0f, 0.0f, 0.0f};
  /** 0 = ASLEEP, 1 = CUSHION, 2 = AWAKE. */
  int32_t state = 2;
};

struct MpmCudaStepStats {
  double gpu_total_ms = 0.0;
  double topology_ms = 0.0;
  double p2g_ms = 0.0;
  double grid_update_ms = 0.0;
  double g2p_ms = 0.0;
  double constitutive_ms = 0.0;
  double collider_ms = 0.0;

  int32_t particle_count = 0;
  int32_t solid_particle_count = 0;
  int32_t active_bricks = 0;
  int32_t awake_bricks = 0;
  int32_t cushion_bricks = 0;
  int32_t asleep_bricks = 0;
  int32_t internal_substeps = 0;
  int32_t particles_emitted = 0;
  int32_t particles_killed = 0;
  float max_speed = 0.0f;

  bool cache_hit = false;
  bool brick_pool_overflow = false;
  bool cfl_clamped = false;

  std::shared_ptr<const MpmCudaResidentHandle> resident_handle;
};

struct MpmCudaResidentHandleMeta {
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
  MpmCudaVec3 bounds_min = {0.0f, 0.0f, 0.0f};
  MpmCudaVec3 bounds_max = {0.0f, 0.0f, 0.0f};
  bool has_velocity = true;
  bool has_material_id = true;
  bool has_volume_ratio = true;
  bool has_plastic_strain = true;
};

/** Return true if a CUDA GPU is available and can execute the MPM solver kernels. */
bool mpm_solver_cuda_is_available(std::string *r_error = nullptr);

/** Free all cross-frame persistent GPU MPM caches and CUDA streams before driver teardown. */
void mpm_solver_cuda_free_session_caches(bool shutting_down);

/** Reset or evict a single solver's persistent VRAM cache entry (e.g. on Frame 1 reset). */
void mpm_solver_cuda_reset_cache_key(uint64_t solver_cache_key,
                                     float sim_frame,
                                     bool evict_entry);

/** Return true if the CUDA session for `solver_cache_key` already holds GPU SDF bricks matching
 * `collider_cache_keys` and sizes, allowing the host to skip deep-copying multi-MB SDF arrays. */
bool mpm_solver_cuda_colliders_cached(uint64_t solver_cache_key,
                                      const std::vector<uint64_t> &collider_cache_keys,
                                      size_t expected_phi_size,
                                      size_t expected_vel_size);

struct MpmCudaCouplingInputs {
  const coupling::MultiCudaFieldView *flip_field = nullptr;
  const coupling::MultiCudaFieldView *pyro_field = nullptr;
  float fluid_drag = 6.0f;
  float buoyancy_scale = 1.0f;
  float aero_drag = 1.2f;
  bool want_rbd_wrenches = false;
  bool want_fluid_deposits = false;
  bool want_pyro_deposits = false;
};

struct MpmCudaCouplingOutputs {
  std::vector<coupling::CouplingBodyWrench> rbd_wrenches;
  std::vector<coupling::CouplingMomentumDeposit> fluid_deposits;
  std::vector<coupling::CouplingMomentumDeposit> pyro_deposits;
};

/** Advance the Sparse GPU MLS-MPM simulation by `frame_dt` seconds on CUDA. */
bool mpm_solver_cuda_step(const MpmCudaSolverConfig &config,
                          const std::vector<MpmCudaMaterialParams> &materials,
                          const std::vector<MpmCudaForce> &forces,
                          const MpmCudaCollidersIO &colliders,
                          const std::vector<MpmCudaDrainVolume> &drains,
                          const MpmCudaEmitBatch &emit_batch,
                          float frame_dt,
                          MpmCudaParticlesIO &io_particles,
                          std::vector<MpmCudaActiveBrickBounds> *r_active_bricks,
                          MpmCudaStepStats *r_stats,
                          std::string &r_error,
                          const MpmCudaCouplingInputs *coupling_in = nullptr,
                          MpmCudaCouplingOutputs *coupling_out = nullptr);

/* Lazy host materialization from an immutable resident VRAM snapshot. */
MpmCudaResidentHandleMeta mpm_cuda_resident_get_meta(const MpmCudaResidentHandle &handle);

bool mpm_cuda_resident_materialize_particles(const MpmCudaResidentHandle &handle,
                                             bool want_velocity,
                                             bool want_material_id,
                                             bool want_volume_ratio,
                                             bool want_plastic_strain,
                                             int32_t material_id_filter,
                                             MpmCudaParticlesIO &r_particles,
                                             std::string &r_error,
                                             bool want_internal_state = false);

bool mpm_cuda_resident_materialize_active_bricks(const MpmCudaResidentHandle &handle,
                                                 std::vector<MpmCudaActiveBrickBounds> &r_bricks,
                                                 std::string &r_error);

/* Zero-readback CUDA -> Vulkan / OpenGL viewport splatting (compatible with PointCloudGpuDisplaySource). */
struct MpmCudaViewportCamera {
  int32_t w = 0;
  int32_t h = 0;
  float view_mat[16] = {};
  float proj_mat[16] = {};
  float inv_proj_mat[16] = {};
  float sun_dir_view[3] = {0.5f, 0.7f, 0.5f};
  float sun_color[3] = {1.0f, 0.98f, 0.94f};
  float ambient_color[3] = {0.25f, 0.32f, 0.42f};
  float base_color[3] = {0.76f, 0.64f, 0.45f};
  float roughness = 0.35f;
  float transmission = 0.0f;
  float ior = 1.333f;
  float particle_radius = 0.01f;
  int32_t has_material_override = 0;
  int32_t alpha_is_transmittance = 0;
  int32_t reversed_z = 0;
  int32_t smooth_surface = 0;
};

void *mpm_cuda_viewport_vk_map_color(uint64_t handle,
                                     uint64_t bytes,
                                     const unsigned char *uuid,
                                     int w,
                                     int h,
                                     int bits,
                                     uint64_t timeline_handle);
void mpm_cuda_viewport_vk_unmap_color(void *mapped);
void *mpm_cuda_viewport_vk_map_depth(
    uint64_t handle, uint64_t bytes, const unsigned char *uuid, int w, int h);
void mpm_cuda_viewport_vk_unmap_depth(void *mapped);
void *mpm_cuda_viewport_gl_map_image(uint32_t gl_tex_id, int bits, int is_depth);
void mpm_cuda_viewport_gl_unmap_image(void *mapped);

bool mpm_cuda_viewport_draw_vk(const MpmCudaResidentHandle &handle,
                               const MpmCudaViewportCamera &cam,
                               void *cuda_color,
                               uint64_t wait_value,
                               void *cuda_depth);
bool mpm_cuda_viewport_draw_gl(const MpmCudaResidentHandle &handle,
                               const MpmCudaViewportCamera &cam,
                               void *gl_color,
                               void *gl_depth);
bool mpm_cuda_viewport_draw_cpu(const MpmCudaResidentHandle &handle,
                                const MpmCudaViewportCamera &cam,
                                float *out_rgba);

/** \} */

}  // namespace blender::geometry::cuda
