/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * \ingroup geo
 *
 * Unified Declarative Deformable Simulation Solver API
 * (Cloth, Softbody Tet FEM, Balloon, Hair/Strands, Grains)
 * supporting Real-Time GPU CUDA VBD/XPBD and Offline Exact IPC.
 */

#include <cstdint>
#include <memory>
#include <string>

#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_vector.hh"

#include "BKE_geometry_set.hh"

#include "GEO_multi_physics_coupling.hh"

namespace blender::geometry {

enum class DeformableEngineMode : int {
  XPBD_VELLUM = 0, /* Houdini 22-faithful GPU/CPU XPBD Gauss-Seidel + Jacobi Smoothing + BDF2. */
  VBD_XPBD = 1,    /* Real-time Vertex Block Descent + XPBD FEM hybrid (GPU CUDA or CPU). */
  IPC_EXACT = 2,   /* Offline exact Incremental Potential Contact with Tight-Inclusion CCD. */
  NEDO = 3,        /* Neural Deformable Optimizer (pretrained GNN + analytical energy + DAT). */
};

enum class DeformableDeviceMode : int {
  Auto = 0, /* Use CUDA GPU if available, else multi-threaded CPU. */
  CUDA = 1, /* Force CUDA GPU (falls back to CPU with warning if unavailable). */
  CPU = 2,  /* Force multi-threaded CPU. */
};

enum class DeformableBodyKind : int {
  Cloth = 0,
  Softbody = 1,
  Balloon = 2,
  Hair = 3,
  Grains = 4,
};

enum class DeformableSoftbodyMode : int {
  AutoTet = 0,    /* Auto-tetrahedralize closed surface mesh with BCC cage. */
  TetMesh = 1,    /* Use input mesh/cage tetrahedra directly if present, else AutoTet. */
  Struts = 2,     /* Fast surface + 3-cone internal distance struts. */
  ShapeMatch = 3, /* Co-rotational rigid/semi-rigid shape matching (Houdini shapematch). */
  TetVolume = 4,  /* Pure volume-preserving tetrahedral softbody. */
  TetFiber = 5,   /* Directional anisotropic fiber contraction tetrahedral softbody. */
};

enum class DeformableConstraintKind : int {
  Pin = 0,      /* Pin selected vertices to animated target positions or initial rest pose. */
  Attach = 1,   /* Attach selected vertices to nearest surface of target geometry (glue/slide). */
  Stitch = 2,   /* Stitch/weld nearby vertices or seam edges between bodies or within a body. */
  Distance = 3, /* Explicit distance/strut springs between paired vertices or edges. */
  Tether = 4,   /* One-sided max-distance leash (slack below rest length, taut above). */
  Glue = 5,     /* Multi-neighbor breakable cluster welds across bodies or islands. */
  Weld = 6,     /* Zero-length ultra-stiff breakable vertex welds (Houdini weld). */
};

enum class DeformableForceKind : int {
  GravityWind = 0,
  Turbulence = 1,
  Vortex = 2,
  Radial = 3,
  Drag = 4,
  CustomField = 5,
};

struct DeformableBodyDesc {
  std::string body_key;
  std::string tag;
  DeformableBodyKind kind = DeformableBodyKind::Cloth;
  bke::GeometrySet geometry;

  /* Common physical properties (SI volumetric kg/m^3 density: solid volume for softbody/grains,
   * area * thickness shell volume for cloth/balloon, pi * r^2 * length for hair). */
  float density = 500.0f;          /* Volumetric mass density in kg/m^3. */
  float thickness = 0.0f;          /* Contact thickness radius (0 = Houdini auto 0.25 * 0.5 * avg_edge_len). */
  float damping = 0.0f;            /* Per-body velocity damping factor. */
  float friction_static = 0.5f;    /* Static Coulomb friction threshold. */
  float friction_dynamic = 0.1f;   /* Dynamic sliding friction scale. */
  int collision_group = 0;
  bool self_collision = true;
  float3 initial_velocity = float3(0.0f);

  /* Cloth / Membrane properties (Houdini 22 DISTANCE + BEND XPBD). */
  float stretch_stiffness = 1e10f;
  float compress_stiffness = 1000.0f; /* Compression band stiffness (< 0 uses stretch_stiffness). */
  float stretch_damping = 0.001f;     /* XPBD Rayleigh stretch damping ratio. */
  float shear_stiffness = 500.0f;     /* Used by VBD FEM engine mode. */
  float bend_stiffness = 1e-4f;
  float bend_damping = 0.01f;
  float poisson_ratio = 0.35f;
  float rest_length_scale = 1.0f;

  /* Softbody FEM / TetARAP properties (Houdini 22 TETARAPNORMVOL). */
  DeformableSoftbodyMode softbody_mode = DeformableSoftbodyMode::AutoTet;
  float softbody_stiffness = 1000.0f; /* Scale-invariant TETARAPNORMVOL stiffness. */
  bool preserve_volume = true;        /* Coupled volume conservation (volstiff = 1e35). */
  float youngs_modulus = 50000.0f;    /* Used by VBD FEM / IPC modes. */
  float tet_voxel_size = 0.1f;
  float volume_preservation = 1.0f;
  float fiber_contraction = 1.0f;     /* Directional fiber contraction multiplier (< 1 contracts). */
  float shape_match_stiffness = 0.8f; /* Shape-matching rigid recovery blend (0..1). */

  /* Balloon pressure properties (Houdini 22 PRESSURE XPBD). */
  float overpressure = 1.2f;          /* Target volume multiplier V_target / V_rest. */
  float pressure_stiffness = 600.0f;

  /* Hair / Rod properties. */
  float hair_bend_stiffness = 1e-3f;
  float hair_twist_stiffness = 1e-3f;
  bool hair_pin_roots = true;

  /* Grains properties (Houdini 22 pbd_sand.cl). */
  bool grains_fill_volume = false;
  float grain_radius = 0.025f;
  float grain_jitter = 0.15f;
  float grain_cohesion = 0.0f;             /* Attraction weight wa (0..1). */
  float grain_attraction_stiffness = 10.0f;/* ka in pbd_sand.cl. */
  float grain_repulsion_stiffness = 10000.0f; /* kr in pbd_sand.cl. */
  float grain_repulsion_weight = 1.0f;     /* wr in pbd_sand.cl. */
  bool grain_mass_shock = true;            /* MASSSHOCKTYPE == 2 vertical stacking stability. */
  float grain_mass_shock_power = 1.0f;     /* shockscale. */
  float grain_clump_stiffness = 0.0f;
  int grain_seed = 0;

  /* Plasticity & Tearing (Houdini 22 plasticDeformation & stretchratio). */
  bool enable_plasticity = false;
  float plastic_yield = 15.0f;     /* Yield threshold (degrees for bend, ratio for stretch). */
  float plastic_rate = 1.0f;       /* Adaptation rate per second (1 - exp(-rate * h)). */
  float plastic_hardening = 1.0f;  /* Hardening multiplier (>1 hardens, <1 softens). */

  bool enable_tearing = false;
  float tear_threshold = 1.5f;     /* Stretch ratio threshold for tearing. */
};

struct DeformableConstraintDesc {
  std::string constraint_key;
  std::string constraint_name;     /* Optional user name for wildcard Remove Constraints. */
  DeformableConstraintKind kind = DeformableConstraintKind::Pin;
  bool enable = true;
  std::string body_tag;            /* Optional tag filter (supports commas & * ?); empty = all. */
  std::string target_body_tag;     /* Optional second-body tag filter for Stitch/Weld/Glue/Distance. */
  bke::GeometrySet target_geometry;
  bke::GeometrySet previous_target_geometry;
  std::string selection_attribute; /* Optional boolean/float mask attribute on source mesh. */
  float stiffness = 10000.0f;
  float damping = 0.05f;
  float search_radius = 0.05f;     /* For Stitch / Attach proximity matching. */
  float rest_length_scale = 1.0f;
  int max_neighbors = 4;           /* Max connections per vertex for Glue / Distance constraints. */
  bool slide_on_surface = false;   /* For Attach constraints. */
  bool affect_target = true;       /* False = one-way: only Body Tag (v0) moves, Target (v1) unaffected. */
  bool breakable = false;
  float break_threshold = 5.0f;
};

struct DeformableColliderDesc {
  std::string collider_key;
  bool enable = true;
  bke::GeometrySet geometry;
  bke::GeometrySet previous_geometry;
  int motion_mode = 0;             /* 0 = Auto, 1 = Static, 2 = Animated. */
  float thickness = 0.005f;
  float friction_static = 0.5f;
  float friction_dynamic = 0.35f;
  float bounce = 0.0f;
  float sticky = 0.0f;
  bool double_sided = true;
};

struct DeformableForceDesc {
  bool enable = true;
  DeformableForceKind kind = DeformableForceKind::GravityWind;
  std::string body_tag; /* Optional body tag filter; empty applies to all bodies. */
  float3 gravity = float3(0.0f, 0.0f, -9.80665f);
  float3 wind_velocity = float3(0.0f);
  float air_drag = 0.05f;
  float air_lift = 0.02f;
  float turbulence_strength = 0.0f;
  float turbulence_scale = 2.0f;
  float turbulence_speed = 1.0f;
  float3 center = float3(0.0f);
  float3 axis = float3(0.0f, 0.0f, 1.0f);
  float strength = 5.0f;
  float pull_strength = 0.0f;
  float falloff_radius = 0.0f; /* 0 = infinite range, > 0 = smooth spherical falloff. */
  float3 custom_force = float3(0.0f);
};

struct DeformablePropertyOverrideDesc {
  bool enable = true;
  std::string body_tag; /* Optional body tag filter; empty applies to all bodies. */
  bke::GeometrySet attr_geometry; /* Optional unpacked geo writing Point attrs back by vellum_vert_id. */
  bool has_constraints_override = false;
  bke::GeometrySet constraints_geometry; /* Optional modified Constraints edge mesh from Vellum Pack. */
  bool set_rest_length_scale = false;
  float rest_length_scale = 1.0f;
  bool set_overpressure = false;
  float overpressure = 1.2f;
  bool set_stretch_stiffness = false;
  float stretch_stiffness = 1e10f;
  bool set_compress_stiffness = false;
  float compress_stiffness = 1000.0f;
  bool set_bend_stiffness = false;
  float bend_stiffness = 1e-4f;
  bool set_damping = false;
  float damping = 0.0f;
  bool set_friction = false;
  float friction_static = 0.5f;
  float friction_dynamic = 0.1f;
  bool set_grain_cohesion = false;
  float grain_cohesion = 0.0f;
  bool set_tear_threshold = false;
  float tear_threshold = 1.5f;
  /* Houdini Vellum Rest Blend live target rest-shape morphing. */
  bool set_rest_blend = false;
  bke::GeometrySet rest_blend_geometry;
  float rest_blend_weight = 0.5f;
  int rest_blend_sample_mode = 0; /* 0 = Vertex Index, 1 = Closest Surface (BVH). */
  bool rest_blend_edges = true;
  bool rest_blend_bends = true;
  bool rest_blend_positions = false;
};

struct DeformableSolverSettings {
  DeformableEngineMode engine = DeformableEngineMode::XPBD_VELLUM;
  DeformableDeviceMode device = DeformableDeviceMode::Auto;

  int substeps = 1;
  int iterations = 100;           /* Constraint iterations (Houdini default 100). */
  int smoothing_iterations = 10;  /* Jacobi smoothing iterations (Houdini default 10). */
  int collision_passes = 10;      /* Interleaved collision passes (Houdini default 10). */
  int post_collision_passes = 3;  /* Post-smoothing collision polish passes (Houdini default 3). */
  bool second_order_integration = true; /* BDF2 with 1st-order fallback on collision/high-accel. */
  float max_acceleration = 30.0f; /* Acceleration threshold for BDF2 -> BDF1 fallback. */
  float air_resistance = 0.1f;    /* Houdini popwind1 quadratic air resistance. */

  float warm_start_factor = 0.9f; /* VBD FEM warm-start factor. */
  float global_damping = 0.0f;    /* Velocity damping (Houdini veldamping default 0.0). */
  float max_velocity = 100.0f;

  /* Collision settings. */
  bool enable_self_collision = true;
  float layer_shock = 4.0f;       /* Houdini vellumsolver.layershock vertical mass shock (default 4.0). */
  float static_threshold = 0.5f;  /* Houdini friction staticthreshold default 0.5. */
  float dynamic_scale = 0.1f;     /* Houdini friction dynamicscale default 0.1. */
  float contact_stiffness = 50000.0f;
  float collision_margin = 0.001f;
  bool ground_plane = true;
  float ground_height = 0.0f;
  float ground_friction = 0.5f;

  /* Offline IPC Exact settings. */
  float ipc_dhat = 0.004f;
  float ipc_kappa = 1e5f;
  float ipc_newton_tolerance = 1e-3f;
  int ipc_max_newton_iters = 30;
  int ipc_max_pcg_iters = 100;
  float ipc_friction_epsv = 1e-3f;

  /* Neural Deformable Optimizer (NeDO) settings. */
  std::string nedo_weights_path;
  int nedo_iterations = 10;
  bool nedo_enable_dat = true;
  float nedo_query_radius = 0.02f;
};

struct DeformableStepStats {
  int total_particles = 0;
  int total_triangles = 0;
  int total_tets = 0;
  int total_rods = 0;
  int total_grains = 0;
  int color_batches = 0;
  int active_contacts = 0;
  int torn_elements = 0;
  int solver_iterations_done = 0;
  float step_ms = 0.0f;
  bool used_cuda = false;
  bool used_ipc = false;
};

struct DeformableSimResult {
  bke::GeometrySet combined_geometry;
  bke::GeometrySet cloth_geometry;
  bke::GeometrySet softbody_geometry;
  bke::GeometrySet hair_geometry;
  bke::GeometrySet grains_geometry;
  bke::GeometrySet constraints_geometry;
  DeformableStepStats stats;
  std::string status_message;
};

/**
 * Step the unified deformable simulation world forward by `delta_time` seconds.
 * `world_token` identifies the persistent GPU/CPU simulation cache across frames.
 */
DeformableSimResult step_deformable_world(
    const std::string &world_token,
    int step_index,
    float sim_time,
    float delta_time,
    bool reset_simulation,
    const DeformableSolverSettings &settings,
    Span<DeformableBodyDesc> bodies,
    Span<DeformableConstraintDesc> constraints,
    Span<DeformableColliderDesc> colliders,
    Span<DeformableForceDesc> forces,
    Span<DeformablePropertyOverrideDesc> property_overrides = {},
    Span<DeformableBodyDesc> spawn_bodies = {});

/**
 * Coupled multi-physics overload supporting FLIP porous drag/buoyancy/wetness,
 * Pyro aero/thermal burn/shrink/tear, and 2-way RBD wrench + fluid deposit exports.
 */
DeformableSimResult step_deformable_world(
    const std::string &world_token,
    int step_index,
    float sim_time,
    float delta_time,
    bool reset_simulation,
    const DeformableSolverSettings &settings,
    Span<DeformableBodyDesc> bodies,
    Span<DeformableConstraintDesc> constraints,
    Span<DeformableColliderDesc> colliders,
    Span<DeformableForceDesc> forces,
    Span<DeformablePropertyOverrideDesc> property_overrides,
    Span<DeformableBodyDesc> spawn_bodies,
    const DeformableCouplingInputs *coupling_in,
    DeformableCouplingOutputs *coupling_out);

/** Clear cached GPU/CPU simulation state for a given world token (or all if empty). */
void clear_deformable_cache(const std::string &world_token = "");

/**
 * Build the initial unified Houdini-style Constraints edge mesh (Stretch, Bend, Bilateral)
 * directly from unpacked Vellum bodies and constraints before the solver has stepped once.
 */
bke::GeometrySet build_initial_deformable_constraints_geometry(
    Span<DeformableBodyDesc> bodies,
    Span<DeformableConstraintDesc> constraints);

/**
 * Lazily build or update the live Constraints edge mesh directly from the cached simulation state
 * of `world_token` only when downstream nodes actually require the Constraints output.
 */
bke::GeometrySet build_deformable_constraints_geometry_for_world(const std::string &world_token,
                                                                 int expected_step = -1);

/** Check whether CUDA deformable acceleration is compiled and has a working NVIDIA GPU. */
bool deformable_cuda_is_available();

/* -------------------------------------------------------------------- */
/** Tetrahedralization & Post-Process Utilities */

struct TetrahedralizeOptions {
  float voxel_size = 0.1f;
  bool surface_conforming = true;
  bool add_internal_struts = false;
  bool store_barycentric_binding = true;
};

struct TetrahedralizeResult {
  bke::GeometrySet tet_mesh;
  int tet_count = 0;
  int vertex_count = 0;
};

/** Generate a tetrahedral simulation cage mesh from a closed surface mesh. */
TetrahedralizeResult tetrahedralize_surface_mesh(const bke::GeometrySet &surface_geo,
                                                 const TetrahedralizeOptions &options);

struct DeformablePostProcessOptions {
  bool apply_cage_deform = false;
  int smooth_iterations = 0;
  float smooth_lambda = 0.5f;
  float smooth_mu = -0.53f;
  float thickness_extrude = 0.0f;
  bool solidify_shell = false;
  int detangle_iterations = 0;
  int subdivision_levels = 0;
  bool recompute_normals = true;
};

/** Post-process simulated deformable geometry (cage deform, Taubin smooth, thickness). */
bke::GeometrySet deformable_post_process(const bke::GeometrySet &sim_geo,
                                         const bke::GeometrySet &render_mesh_geo,
                                         const DeformablePostProcessOptions &options);

}  // namespace blender::geometry
