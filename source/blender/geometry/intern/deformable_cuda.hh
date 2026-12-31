/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Pure standard-C++17 host-to-CUDA bridge for the Real-Time GPU AVBD/XPBD Deformable Solver.
 *
 * IMPORTANT: Compiled by both MSVC (`deformable_solver.cc`) and standalone `nvcc.exe`
 * (`deformable_solver_cuda.cu`, without Blender's BLI/BKE headers). Keep 100% pure C++17.
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../GEO_multi_physics_coupling.hh"

namespace blender::geometry::cuda {

struct DeformableCudaVec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};
static_assert(sizeof(DeformableCudaVec3) == 12, "DeformableCudaVec3 must be 12 bytes");

struct DeformableCudaClothTri {
  int32_t v0, v1, v2;
  int32_t body_id;
  float dm_inv00, dm_inv01, dm_inv10, dm_inv11;
  float rest_area;
  float mu;
  float lambda;
  float tear_threshold;
  float thickness;
  float friction_static;
  float friction_dynamic;
  int32_t flags; /* bit 0 = torn */
};

struct DeformableCudaHinge {
  int32_t v0, v1, v2, v3;
  float rest_angle;
  float rest_edge_len;
  float rest_area;
  float stiffness;
  float damping;
  int32_t active;
};

struct DeformableCudaTet {
  int32_t v0, v1, v2, v3;
  float dm_inv[9];
  float rest_volume;
  float mu;
  float lambda;
  float tear_threshold;
  int32_t flags; /* bit 0 = torn */
};

struct DeformableCudaBalloon {
  int32_t vert_offset;
  int32_t vert_count;
  int32_t tri_offset;
  int32_t tri_count;
  float rest_volume;
  float overpressure;
  float stiffness;
  float damping_ratio;
};

struct DeformableCudaShapeMatch {
  int32_t vert_offset;
  int32_t vert_count;
  float stiffness;
  float rest_cm_x;
  float rest_cm_y;
  float rest_cm_z;
  float total_mass;
};

struct DeformableCudaXpbdEdge {
  int32_t v0, v1;
  float rest_length;
  float stiffness;
  float compress_stiffness;
  float damping_ratio;
  float break_threshold;
  int32_t flags; /* bit 0=broken, bit 1=tether */
};

struct DeformableCudaXpbdBend {
  int32_t v0, v1, v2, v3;
  float rest_angle_rad;
  float stiffness;
  float damping_ratio;
  int32_t active;
};

struct DeformableCudaXpbdTet {
  int32_t v0, v1, v2, v3;
  float dm_inv[9];
  float rest_volume;
  float stiffness;
  float vol_stiffness;
  float damping_ratio;
  int32_t flags; /* bit 0=torn, bit 1=preserve_vol */
};

struct DeformableCudaRod {
  int32_t v0, v1, next_seg;
  float rest_length;
  float stretch_stiffness;
  float bend_stiffness;
  float twist_stiffness;
  DeformableCudaVec3 rest_dir;
};

struct DeformableCudaConstraint {
  int32_t kind; /* 0=Pin, 1=Attach, 2=Stitch, 3=Distance, 4=Tether, 5=Glue */
  int32_t v0, v1;
  DeformableCudaVec3 target_prev;
  DeformableCudaVec3 target_curr;
  DeformableCudaVec3 target_normal;
  float rest_length;
  float stiffness;
  float damping;
  float break_threshold;
  /* AVBD (Augmented Vertex Block Descent) dual multiplier & adaptive penalty. */
  DeformableCudaVec3 lambda;
  float penalty;
  int32_t flags; /* bit 0 = broken, bit 1 = breakable, bit 2 = slide_on_surface */
  /* Multi-physics 2-way RBD coupling target (optional, -1 when uncoupled). */
  int32_t rbd_body_id = -1;
  DeformableCudaVec3 rbd_com = {0.0f, 0.0f, 0.0f};
};

/** 32-byte flat BVH node for GPU collider broadphase. */
struct DeformableCudaBvhNode {
  float bmin_x, bmin_y, bmin_z;
  int32_t left_or_tri; /* >= 0: start tri index in collider tri list; < 0: ~left_child */
  float bmax_x, bmax_y, bmax_z;
  int32_t right_or_count; /* if leaf (left_or_tri >= 0): tri count; else: right_child index */
};
static_assert(sizeof(DeformableCudaBvhNode) == 32, "DeformableCudaBvhNode must be 32 bytes");

/** Collider triangle with angle-weighted pseudo-normals (Baerentzen & Aanaes 2005). */
struct DeformableCudaColliderTri {
  DeformableCudaVec3 p0_prev, p1_prev, p2_prev;
  DeformableCudaVec3 p0_curr, p1_curr, p2_curr;
  DeformableCudaVec3 n_face;
  DeformableCudaVec3 n_face_prev;
  DeformableCudaVec3 n_e01;
  DeformableCudaVec3 n_e12;
  DeformableCudaVec3 n_e20;
  DeformableCudaVec3 n_v0;
  DeformableCudaVec3 n_v1;
  DeformableCudaVec3 n_v2;
  DeformableCudaVec3 n_e01_prev;
  DeformableCudaVec3 n_e12_prev;
  DeformableCudaVec3 n_e20_prev;
  DeformableCudaVec3 n_v0_prev;
  DeformableCudaVec3 n_v1_prev;
  DeformableCudaVec3 n_v2_prev;
  int32_t collider_index;
};

/** Welded collider point / sharp edge sample with outward pseudo-normal for sharp-horn vs cloth-tri collision. */
struct DeformableCudaColliderPt {
  DeformableCudaVec3 p_prev;
  DeformableCudaVec3 p_curr;
  DeformableCudaVec3 n_prev;
  DeformableCudaVec3 n_curr;
  float thickness;
  float friction_static;
  float friction_dynamic;
  int32_t collider_index;
  int32_t is_closed;
  int32_t is_static;
  int32_t double_sided;
  int32_t _pad;
};

struct DeformableCudaColliderMeta {
  int32_t bvh_root = -1;
  int32_t tri_offset = 0;
  int32_t tri_count = 0;
  int32_t is_closed = 0;
  int32_t is_static = 0;
  int32_t double_sided = 1;
  float thickness = 0.005f;
  float friction_static = 0.5f;
  float friction_dynamic = 0.35f;
  float bounce = 0.0f;
  float sticky = 0.0f;
  uint64_t geom_hash = 0;
  DeformableCudaVec3 aabb_min = {1e30f, 1e30f, 1e30f};
  DeformableCudaVec3 aabb_max = {-1e30f, -1e30f, -1e30f};
  /* Optional GPU-built coarse signed-distance field for O(1) interior/exterior broadphase. */
  int32_t sdf_offset = -1;
  int32_t sdf_nx = 0;
  int32_t sdf_ny = 0;
  int32_t sdf_nz = 0;
  DeformableCudaVec3 sdf_origin = {0.0f, 0.0f, 0.0f};
  DeformableCudaVec3 sdf_inv_step = {1.0f, 1.0f, 1.0f};
  float sdf_diag = 0.0f;
  /* Rigid-motion local-SDF reuse: p_local = sdf_inv_r * p_world + sdf_inv_t. */
  int32_t sdf_has_rigid_xform = 0;
  float sdf_motion_pad = 0.0f;
  float sdf_inv_r[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
  float sdf_inv_t[3] = {0.0f, 0.0f, 0.0f};
  /* Multi-physics 2-way RBD coupling mapping (-1 when not backed by an RBD body). */
  int32_t source_collider_index = -1;
  int32_t rbd_body_id = -1;
  DeformableCudaVec3 rbd_com = {0.0f, 0.0f, 0.0f};
};

/** 32-byte GPU atomic wrench accumulator per RBD body. */
struct DeformableCudaRbdWrenchAccum {
  float fx = 0.0f;
  float fy = 0.0f;
  float fz = 0.0f;
  float tx = 0.0f;
  float ty = 0.0f;
  float tz = 0.0f;
  int32_t contacts = 0;
  int32_t _pad = 0;
};
static_assert(sizeof(DeformableCudaRbdWrenchAccum) == 32,
              "DeformableCudaRbdWrenchAccum must be 32 bytes");

/** Optional GPU/CPU multi-physics coupling payload passed into deformable_cuda_step. */
struct DeformableCudaCouplingView {
  const coupling::MultiCudaFieldView *flip_field = nullptr;
  float porous_drag = 2.0f;
  float buoyancy_scale = 1.0f;
  float wetness_rate = 0.5f;

  const coupling::MultiCudaFieldView *pyro_field = nullptr;
  float aero_drag = 0.5f;
  float aero_lift = 0.15f;
  float burn_rate = 0.0f;
  float ignition_temp = 0.8f;

  /* Optional CPU-sampled external coupling force per vertex (used when a field view is host-only
   * while Vellum runs on CUDA). */
  const DeformableCudaVec3 *host_coupling_force = nullptr;

  /* Per-vertex persistent wetness / temperature / char buffers on host (synced on reset/upload). */
  float *wetness = nullptr;
  float *temperature = nullptr;
  float *char_amount = nullptr;

  /* 2-way RBD wrench reduction. */
  int32_t num_rbd_bodies = 0;
  const coupling::CouplingVec3 *rbd_body_coms = nullptr;
  bool want_rbd_wrenches = false;
  bool want_flip_deposits = false;
  bool want_pyro_deposits = false;

  /* Output vectors populated on host by deformable_cuda_step when non-null. */
  std::vector<coupling::CouplingBodyWrench> *out_rbd_wrenches = nullptr;
  std::vector<coupling::CouplingMomentumDeposit> *out_flip_deposits = nullptr;
  std::vector<coupling::CouplingMomentumDeposit> *out_pyro_deposits = nullptr;
};

struct DeformableCudaForce {
  int32_t kind = 0; /* 0=GravityWind, 1=Turbulence, 2=Vortex, 3=Radial, 4=Drag, 5=Custom */
  int32_t body_id_filter = -1; /* -1 = all bodies, >= 0 = specific body_id */
  DeformableCudaVec3 center = {0.0f, 0.0f, 0.0f};
  DeformableCudaVec3 axis = {0.0f, 0.0f, 1.0f};
  DeformableCudaVec3 vec = {0.0f, 0.0f, 0.0f}; /* gravity / custom_force */
  float strength = 0.0f;
  float pull_strength = 0.0f;
  float falloff_radius = 0.0f;
  float scale = 2.0f;
  float speed = 1.0f;
};

struct DeformableCudaParams {
  int32_t engine_mode = 0; /* 0 = XPBD_VELLUM (Houdini 22), 1 = VBD_XPBD (FEM), 3 = NEDO. */
  float delta_time = 1.0f / 24.0f;
  float sim_time = 0.0f;
  int32_t substeps = 1;
  int32_t iterations = 100;
  int32_t smoothing_iterations = 10;
  int32_t collision_passes = 10;
  int32_t post_collision_passes = 3;
  int32_t second_order_integration = 1;
  int32_t substep_counter_start = 0;
  float max_acceleration = 30.0f;
  float air_resistance = 0.1f;
  float static_threshold = 0.5f;
  float dynamic_scale = 0.1f;
  float warm_start_factor = 0.9f;
  float global_damping = 0.0f;
  float max_velocity = 100.0f;
  /* AVBD dual warm-start decay & adaptive penalty growth rate. */
  float avbd_dual_decay = 0.98f;
  float avbd_beta_growth = 500.0f;
  float avbd_beta_max = 1e7f;

  int32_t enable_self_collision = 1;
  float layer_shock = 4.0f;
  float contact_stiffness = 50000.0f;
  float collision_margin = 0.001f;
  int32_t ground_plane = 1;
  float ground_height = 0.0f;
  float ground_friction = 0.5f;

  /* Aggregated forces. */
  DeformableCudaVec3 gravity = {0.0f, 0.0f, -9.80665f};
  DeformableCudaVec3 wind_velocity = {0.0f, 0.0f, 0.0f};
  float air_drag = 0.0f;
  float air_lift = 0.0f;
  float turbulence_strength = 0.0f;
  float turbulence_scale = 2.0f;
  float turbulence_speed = 1.0f;
  DeformableCudaVec3 custom_force = {0.0f, 0.0f, 0.0f};
  float cloth_density = 500.0f; /* SI kg/m^3 volumetric density for Archimedes buoyancy on cloth. */

  /* Neural Deformable Optimizer (NeDO) settings. */
  int32_t nedo_iterations = 10;
  int32_t nedo_enable_dat = 1;
  int32_t nedo_enforce_min_rate = 0;
  float nedo_query_radius = 0.02f;
  float nedo_dat_gamma = 0.85f;
};

struct DeformableCudaHostView {
  int32_t num_verts = 0;
  DeformableCudaVec3 *pos = nullptr;
  DeformableCudaVec3 *prev_pos = nullptr;
  const DeformableCudaVec3 *rest_pos = nullptr;
  DeformableCudaVec3 *vel = nullptr;
  DeformableCudaVec3 *prev_vel = nullptr;
  const float *inv_mass = nullptr;
  const float *radius = nullptr;
  const float *rest_edge_len = nullptr;
  const float *damping = nullptr;
  bool damping_dirty = false;
  bool state_dirty = false;
  const float *friction_static = nullptr;
  const float *friction_dynamic = nullptr;
  const float *cohesion = nullptr;
  const float *grain_kr = nullptr;
  const float *grain_wr = nullptr;
  const float *grain_ka = nullptr;
  const float *grain_shock_scale = nullptr;
  const int32_t *body_id = nullptr;
  const int32_t *island_id = nullptr;
  int32_t num_islands = 1;
  const int32_t *collision_group = nullptr;
  const uint8_t *self_collide_flag = nullptr;
  const uint8_t *is_grain_flag = nullptr;
  uint32_t *collider_inside_mask = nullptr;
  float *stress = nullptr;
  float *strain = nullptr;
  bool need_strain_stress = false;

  /* Split particle index lists for coalesced grain-only and surface-only dispatches. */
  int32_t num_grains = 0;
  const int32_t *grain_indices = nullptr;
  int32_t num_surface_verts = 0;
  const int32_t *surface_indices = nullptr;

  int32_t num_tris = 0;
  const DeformableCudaClothTri *tris = nullptr;
  bool tris_dirty = false;

  int32_t num_hinges = 0;
  const DeformableCudaHinge *hinges = nullptr;
  bool hinges_dirty = false;

  int32_t num_tets = 0;
  const DeformableCudaTet *tets = nullptr;

  int32_t num_balloons = 0;
  const DeformableCudaBalloon *balloons = nullptr;
  bool balloons_dirty = false;

  int32_t num_shape_matches = 0;
  const DeformableCudaShapeMatch *shape_matches = nullptr;

  int32_t num_extra_forces = 0;
  const DeformableCudaForce *extra_forces = nullptr;

  int32_t num_rods = 0;
  const DeformableCudaRod *rods = nullptr;

  int32_t num_constraints = 0;
  const DeformableCudaConstraint *constraints = nullptr;
  bool constraints_dirty = false;
  bool constraint_targets_dirty = false;
  const DeformableCudaVec3 *constraint_targets_prev = nullptr;
  const DeformableCudaVec3 *constraint_targets_curr = nullptr;
  const DeformableCudaVec3 *constraint_targets_normal = nullptr;

  /* BVH-accelerated colliders. */
  bool colliders_dirty = true;
  bool init_collider_sides = false;
  int32_t num_collider_metas = 0;
  const DeformableCudaColliderMeta *collider_metas = nullptr;
  int32_t num_collider_tris = 0;
  const DeformableCudaColliderTri *collider_tris = nullptr;
  int32_t num_collider_pts = 0;
  const DeformableCudaColliderPt *collider_pts = nullptr;
  int32_t num_bvh_nodes = 0;
  const DeformableCudaBvhNode *bvh_nodes = nullptr;

  /* Representative cell sizes computed on host. */
  float grain_cell_size = 0.05f;
  float tri_cell_size = 0.04f;
  float max_grain_radius = 0.025f;
  float max_surface_radius = 0.005f;

  /* CSR vertex adjacency. */
  const int32_t *vert_tri_offsets = nullptr;
  const int32_t *vert_tri_indices = nullptr;
  int32_t vert_tri_indices_count = 0;

  const int32_t *vert_hinge_offsets = nullptr;
  const int32_t *vert_hinge_indices = nullptr;
  int32_t vert_hinge_indices_count = 0;

  const int32_t *vert_tet_offsets = nullptr;
  const int32_t *vert_tet_indices = nullptr;
  int32_t vert_tet_indices_count = 0;

  const int32_t *vert_rod_offsets = nullptr;
  const int32_t *vert_rod_indices = nullptr;
  int32_t vert_rod_indices_count = 0;

  const int32_t *vert_cons_offsets = nullptr;
  const int32_t *vert_cons_indices = nullptr;
  int32_t vert_cons_indices_count = 0;

  /* Graph coloring batches (surface/elastic vertices only; grains run in dedicated grid pass). */
  int32_t num_colors = 0;
  const int32_t *color_offsets = nullptr;
  const int32_t *color_verts = nullptr;
  int32_t color_verts_count = 0;

  /* Houdini 22 XPBD graph-colored constraint batches (contiguous per color). */
  int32_t num_xpbd_edges = 0;
  const DeformableCudaXpbdEdge *xpbd_edges = nullptr;
  int32_t num_xpbd_edge_colors = 0;
  const int32_t *xpbd_edge_color_offsets = nullptr;
  bool xpbd_edges_dirty = false;

  int32_t num_xpbd_bends = 0;
  const DeformableCudaXpbdBend *xpbd_bends = nullptr;
  int32_t num_xpbd_bend_colors = 0;
  const int32_t *xpbd_bend_color_offsets = nullptr;
  bool xpbd_bends_dirty = false;
  float max_xpbd_bend_stiffness = 0.0f;

  /* Vertex-to-XPBD-edge CSR adjacency (for unified AVBD local 3x3 Newton solve). */
  const int32_t *vert_xpbd_edge_offsets = nullptr;
  const int32_t *vert_xpbd_edge_indices = nullptr;
  int32_t vert_xpbd_edge_indices_count = 0;

  int32_t num_xpbd_tets = 0;
  const DeformableCudaXpbdTet *xpbd_tets = nullptr;
  int32_t num_xpbd_tet_colors = 0;
  const int32_t *xpbd_tet_color_offsets = nullptr;

  int32_t num_xpbd_cons_colors = 0;
  const int32_t *xpbd_cons_color_offsets = nullptr;
  const int32_t *xpbd_cons_color_indices = nullptr;
  int32_t xpbd_cons_color_indices_count = 0;

  /* Optional multi-physics coupling descriptors (null when running standalone Vellum). */
  DeformableCudaCouplingView *coupling = nullptr;
};

struct DeformableCudaStepResult {
  bool success = false;
  int32_t active_contacts = 0;
  float gpu_ms = 0.0f;
  float kernel_ms = 0.0f;
  float d2h_ms = 0.0f;
  std::string error;
};

/** Returns true if a CUDA-capable NVIDIA GPU is available at runtime. */
bool deformable_cuda_runtime_available();

/** Create an opaque GPU-resident handle stored in UnifiedDeformableState::cuda_handle. */
std::shared_ptr<void> deformable_cuda_create_handle();

/** Run one full frame (all substeps & iterations) on the CUDA GPU. */
DeformableCudaStepResult deformable_cuda_step(std::shared_ptr<void> &handle,
                                              bool topology_dirty,
                                              const DeformableCudaParams &params,
                                              DeformableCudaHostView &view);

/** Pure C++17 read-only view of preloaded NeDO GNN binary weights (`nedo_weights.bin`). */
struct DeformableNedoWeightsView {
  uint32_t width = 96;
  uint32_t depth = 1;
  uint32_t in_dim = 9;
  uint32_t out_dim = 3;
  uint32_t mlp_mult = 4;
  float initial_scale = 1e-4f;
  float layer_norm_eps = 1e-5f;
  uint64_t version_id = 0;
  const float *raw_floats = nullptr;
  size_t total_floats = 0;
};

/** Pure C++17 read-only view of symmetric CSR mesh graph (with self-loops) for NeDO GNN. */
struct DeformableNedoGraphView {
  int32_t num_verts = 0;
  const int32_t *row_ptr = nullptr;   /* length = num_verts + 1 */
  const int32_t *neighbors = nullptr; /* length = row_ptr[num_verts] */
  const float *inv_degree = nullptr;  /* length = num_verts */
  int32_t num_edges = 0;
  const int32_t *edge_v0 = nullptr;   /* unique undirected mesh edges for EE self-collision/DAT */
  const int32_t *edge_v1 = nullptr;
};

/** Create an opaque GPU-resident handle for the standalone NeDO CUDA solver. */
std::shared_ptr<void> deformable_nedo_cuda_create_handle();

/** Run one full NeDO frame (substeps, GNN iterations, optional DAT) on the CUDA GPU. */
DeformableCudaStepResult deformable_nedo_cuda_step(std::shared_ptr<void> &handle,
                                                   bool topology_dirty,
                                                   const DeformableCudaParams &params,
                                                   const DeformableNedoWeightsView &weights,
                                                   const DeformableNedoGraphView &graph,
                                                   DeformableCudaHostView &view);

/**
 * Isolated CUDA GNN forward-pass entry point for numerical verification against PyTorch reference
 * vectors (operates directly in raw NeDO Y-up space when `swizzle_z_up == false`).
 */
bool deformable_nedo_cuda_gnn_forward_raw(const DeformableNedoWeightsView &weights,
                                          const DeformableNedoGraphView &graph,
                                          const DeformableCudaVec3 *grad,
                                          const DeformableCudaVec3 *last_grad,
                                          const DeformableCudaVec3 *last_update,
                                          const uint8_t *pinned,
                                          const float log_scale_in[3],
                                          float max_log_scale,
                                          bool clamp_max_log_scale,
                                          DeformableCudaVec3 *r_update,
                                          float r_next_log_scale[3],
                                          float *r_grad_rms,
                                          std::string &r_error);

}  // namespace blender::geometry::cuda
