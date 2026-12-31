/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * \ingroup geo
 *
 * Internal SoA structures, hypergraph coloring declarations, and 3x3 linear algebra /
 * constitutive energy helpers shared between CPU VBD/XPBD, IPC, and CUDA bridge.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_set.hh"
#include "BLI_vector.hh"

#include "GEO_deformable_solver.hh"

namespace blender::geometry::deformable {

struct SymMat3 {
  /* Symmetric 3x3 matrix stored as upper triangle:
   * [ m00 m01 m02 ]
   * [ m01 m11 m12 ]
   * [ m02 m12 m22 ] */
  float m00 = 0.0f, m01 = 0.0f, m02 = 0.0f;
  float m11 = 0.0f, m12 = 0.0f, m22 = 0.0f;

  void add_diag(const float d)
  {
    m00 += d;
    m11 += d;
    m22 += d;
  }

  void add_outer(const float3 &v, const float scale)
  {
    m00 += scale * v.x * v.x;
    m01 += scale * v.x * v.y;
    m02 += scale * v.x * v.z;
    m11 += scale * v.y * v.y;
    m12 += scale * v.y * v.z;
    m22 += scale * v.z * v.z;
  }

  void add_scaled(const SymMat3 &o, const float s)
  {
    m00 += s * o.m00;
    m01 += s * o.m01;
    m02 += s * o.m02;
    m11 += s * o.m11;
    m12 += s * o.m12;
    m22 += s * o.m22;
  }

  float3 mul(const float3 &v) const
  {
    return float3(m00 * v.x + m01 * v.y + m02 * v.z,
                  m01 * v.x + m11 * v.y + m12 * v.z,
                  m02 * v.x + m12 * v.y + m22 * v.z);
  }
};

/** Solve H * dx = -g for 3x3 SPD matrix H with automatic diagonal regularization safeguard. */
inline float3 solve_spd_3x3(const SymMat3 &H, const float3 &neg_g)
{
  /* Cholesky decomposition L * L^T = H with diagonal safeguard. */
  const float eps = 1e-8f;
  float d0 = H.m00;
  float d1 = H.m11;
  float d2 = H.m22;

  /* Try direct Cholesky first; if not SPD, add Gershgorin/Tikhonov shift. */
  for (int attempt = 0; attempt < 3; ++attempt) {
    if (d0 > eps) {
      const float l00 = std::sqrt(d0);
      const float l10 = H.m01 / l00;
      const float l20 = H.m02 / l00;
      const float r11 = d1 - l10 * l10;
      if (r11 > eps) {
        const float l11 = std::sqrt(r11);
        const float l21 = (H.m12 - l20 * l10) / l11;
        const float r22 = d2 - l20 * l20 - l21 * l21;
        if (r22 > eps) {
          const float l22 = std::sqrt(r22);
          /* Forward substitution L * y = neg_g. */
          const float y0 = neg_g.x / l00;
          const float y1 = (neg_g.y - l10 * y0) / l11;
          const float y2 = (neg_g.z - l20 * y0 - l21 * y1) / l22;
          /* Back substitution L^T * x = y. */
          const float x2 = y2 / l22;
          const float x1 = (y1 - l21 * x2) / l11;
          const float x0 = (y0 - l10 * x1 - l20 * x2) / l00;
          return float3(x0, x1, x2);
        }
      }
    }
    const float trace = std::max(std::abs(H.m00) + std::abs(H.m11) + std::abs(H.m22), 1.0f);
    const float shift = (attempt == 0) ? (0.05f * trace) : (0.5f * trace);
    d0 = std::max(H.m00, 0.0f) + shift;
    d1 = std::max(H.m11, 0.0f) + shift;
    d2 = std::max(H.m22, 0.0f) + shift;
  }
  const float inv_d0 = (std::abs(d0) > eps) ? (1.0f / d0) : 0.0f;
  const float inv_d1 = (std::abs(d1) > eps) ? (1.0f / d1) : 0.0f;
  const float inv_d2 = (std::abs(d2) > eps) ? (1.0f / d2) : 0.0f;
  return float3(neg_g.x * inv_d0, neg_g.y * inv_d1, neg_g.z * inv_d2);
}

/** Closest point on triangle (a, b, c) to query point p; returns closest point and barycentric (u,v,w). */
inline float3 closest_point_on_triangle(
    const float3 &p, const float3 &a, const float3 &b, const float3 &c, float3 &r_bary)
{
  const float3 ab = b - a;
  const float3 ac = c - a;
  const float3 ap = p - a;
  const float d1 = math::dot(ab, ap);
  const float d2 = math::dot(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) {
    r_bary = float3(1.0f, 0.0f, 0.0f);
    return a;
  }
  const float3 bp = p - b;
  const float d3 = math::dot(ab, bp);
  const float d4 = math::dot(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) {
    r_bary = float3(0.0f, 1.0f, 0.0f);
    return b;
  }
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / std::max(d1 - d3, 1e-12f);
    r_bary = float3(1.0f - v, v, 0.0f);
    return a + ab * v;
  }
  const float3 cp = p - c;
  const float d5 = math::dot(ab, cp);
  const float d6 = math::dot(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) {
    r_bary = float3(0.0f, 0.0f, 1.0f);
    return c;
  }
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / std::max(d2 - d6, 1e-12f);
    r_bary = float3(1.0f - w, 0.0f, w);
    return a + ac * w;
  }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / std::max((d4 - d3) + (d5 - d6), 1e-12f);
    r_bary = float3(0.0f, 1.0f - w, w);
    return b + (c - b) * w;
  }
  const float denom = 1.0f / std::max(va + vb + vc, 1e-12f);
  const float v = vb * denom;
  const float w = vc * denom;
  r_bary = float3(1.0f - v - w, v, w);
  return a + ab * v + ac * w;
}

struct ClothTriangle {
  int v[3] = {0, 0, 0};
  int body_index = 0;
  /* Inverse 2x2 rest shape matrix Dm^{-1} in local tangent frame. */
  float dm_inv00 = 0.0f, dm_inv01 = 0.0f;
  float dm_inv10 = 0.0f, dm_inv11 = 0.0f;
  float rest_area = 0.0f;
  float mu = 500.0f;     /* Shear Lamé parameter. */
  float lambda = 500.0f; /* Bulk/stretch Lamé parameter. */
  float thickness = 0.004f;
  float friction_static = 0.4f;
  float friction_dynamic = 0.3f;
  float tear_threshold = 0.0f;
  bool torn = false;
  bool collision_only = false;
  /* First or second triangle of a quad in the original 0-2 split. */
  uint8_t quad_part = 0;
};

struct DihedralHinge {
  /* Shared edge (v0, v1), opposite wing vertices (v2, v3). */
  int v[4] = {0, 0, 0, 0};
  int tri0 = -1;
  int tri1 = -1;
  int body_index = 0;
  float rest_angle = 0.0f;
  float rest_edge_len = 0.0f;
  float rest_area = 0.0f;
  float stiffness = 1.0f;
  float damping = 0.01f;
  bool active = true;
  /* 0 = standard tri hinge (1.0x), 1 = quad primary '/' diag (0.5x),
   * 2 = quad cross '\' diag (0.5x), 3 = quad shared axis-edge symmetric pair (0.5x). */
  uint8_t quad_split_kind = 0;
};

struct SoftbodyTet {
  int v[4] = {0, 0, 0, 0};
  int body_index = 0;
  /* Inverse 3x3 rest shape matrix Dm^{-1} (column-major). */
  float dm_inv[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  float rest_volume = 0.0f;
  float mu = 2000.0f;
  float lambda = 4000.0f;
  float tear_threshold = 0.0f;
  bool torn = false;
};

struct BalloonCavity {
  int body_index = 0;
  int vert_offset = 0;
  int vert_count = 0;
  int tri_offset = 0;
  int tri_count = 0;
  float rest_volume = 0.0f;
  float overpressure = 1.2f;
  float stiffness = 600.0f;
  float damping_ratio = 0.001f;
};

struct ShapeMatchBody {
  int body_index = 0;
  int vert_offset = 0;
  int vert_count = 0;
  float stiffness = 0.8f;
  float3 rest_cm = float3(0.0f);
  float total_mass = 1.0f;
  float4 rot_quat = float4(0.0f, 0.0f, 0.0f, 1.0f);
};

struct XpbdEdgeConstraint {
  int v0 = 0;
  int v1 = 0;
  int body_index = 0;
  float base_rest_length = 0.01f;
  float rest_length = 0.01f;
  float stiffness = 1e10f;
  float compress_stiffness = 1000.0f;
  float damping_ratio = 0.001f;
  float break_threshold = 0.0f;
  int flags = 0; /* bit 0=broken, bit 1=tether(one-sided), bit 2=hair_bend */
};

struct XpbdBendConstraint {
  /* Houdini pbd_constraints.cl dihedralUpdateXPBD order:
   * v0, v1 = opposite wing vertices; v2, v3 = shared edge (e = p3 - p2). */
  int v0 = 0;
  int v1 = 0;
  int v2 = 0;
  int v3 = 0;
  int tri0 = -1;
  int tri1 = -1;
  int body_index = 0;
  float rest_angle_rad = 0.0f;
  float stiffness = 1e-4f;
  float damping_ratio = 0.01f;
  int active = 1;
  uint8_t quad_split_kind = 0;
};

struct XpbdTetArapConstraint {
  /* Oriented so dot(cross(p2 - p0, p1 - p0), p3 - p0) > 0 matching Houdini TETARAPNORMVOL. */
  int v0 = 0;
  int v1 = 0;
  int v2 = 0;
  int v3 = 0;
  int body_index = 0;
  /* Row-major 3x3 inverse of Ds_rest = [p0 - p3, p1 - p3, p2 - p3]. */
  float dm_inv[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  float rest_volume = 0.0f;
  float stiffness = 1000.0f;
  float vol_stiffness = 1e35f;
  float damping_ratio = 0.01f;
  float4 rot_quat = float4(0.0f, 0.0f, 0.0f, 1.0f);
  int flags = 0; /* bit 0=torn, bit 1=preserve_vol */
};

struct HairSegment {
  int v0 = 0;
  int v1 = 0;
  int next_seg = -1;
  int body_index = 0;
  float rest_length = 0.01f;
  float stretch_stiffness = 5000.0f;
  float bend_stiffness = 50.0f;
  float twist_stiffness = 20.0f;
  float3 rest_dir = float3(0.0f, 0.0f, -1.0f);
};

struct BilateralConstraint {
  DeformableConstraintKind kind = DeformableConstraintKind::Pin;
  std::string constraint_key;
  std::string constraint_name;
  int v0 = -1;
  int v1 = -1; /* -1 for Pin/Attach/Tether-to-target. */
  int desc_index = -1;
  int target_vert = -1;
  int target_tri = -1;
  int collider_index = -1;
  int collider_tri = -1;
  float3 target_pos = float3(0.0f);
  float3 prev_target_pos = float3(0.0f);
  float3 target_normal = float3(0.0f, 0.0f, 1.0f);
  float3 bary = float3(1.0f, 0.0f, 0.0f);
  float rest_length = 0.0f;
  float stiffness = 10000.0f;
  float damping = 0.05f;
  bool slide_on_surface = false;
  bool affect_target = true;
  bool breakable = false;
  float break_threshold = 5.0f;
  float3 lambda = float3(0.0f);
  float penalty = 10000.0f;
  bool broken = false;
  bool user_disabled = false;
};

struct ColliderTriangle {
  float3 p0_prev, p1_prev, p2_prev;
  float3 p0_curr, p1_curr, p2_curr;
  float thickness = 0.005f;
  float friction_static = 0.5f;
  float friction_dynamic = 0.35f;
  float bounce = 0.0f;
  float sticky = 0.0f;
  bool double_sided = true;
};

struct BodySlice {
  std::string body_key;
  std::string tag;
  DeformableBodyKind kind = DeformableBodyKind::Cloth;
  int vert_offset = 0;
  int vert_count = 0;
  int tri_offset = 0;
  int tri_count = 0;
  int tet_offset = 0;
  int tet_count = 0;
  int rod_offset = 0;
  int rod_count = 0;
  /* Original source geometry template for fast output reconstruction. */
  bke::GeometrySet template_geo;
  /* For AutoTet softbodies: mapping from original surface verts to tet barycentrics. */
  Vector<int> surface_tet_idx;
  Vector<float4> surface_tet_bary;
  /* Plasticity / tearing & XPBD rebuild parameters. */
  float density = 500.0f;
  float eff_cloth_thick = 0.0005f;
  float stretch_stiffness = 1e10f;
  float compress_stiffness = 1000.0f;
  float stretch_damping = 0.001f;
  float bend_stiffness = 1e-4f;
  float bend_damping = 0.01f;
  float rest_length_scale = 1.0f;
  DeformableSoftbodyMode softbody_mode = DeformableSoftbodyMode::AutoTet;
  float fiber_contraction = 1.0f;
  float softbody_stiffness = 1000.0f;
  bool preserve_volume = true;
  bool enable_plasticity = false;
  float plastic_yield = 15.0f;
  float plastic_rate = 1.0f;
  float plastic_hardening = 1.0f;
  bool enable_tearing = false;
  float tear_threshold = 1.5f;
  /* Topological vertex-split tearing state (appended vertices preserve other bodies' slices). */
  bool has_splits = false;
  Vector<int> split_vert_globals;
};

struct VertexColoring {
  int num_colors = 0;
  Vector<int> vertex_color;
  Vector<int> color_offsets; /* Size = num_colors + 1 */
  Vector<int> color_verts;   /* Size = num_verts, grouped by color */
};

/** Compute race-free extended vertex coloring over all active element stencils. */
VertexColoring compute_extended_vertex_coloring(int num_verts,
                                                Span<ClothTriangle> tris,
                                                Span<DihedralHinge> hinges,
                                                Span<SoftbodyTet> tets,
                                                Span<HairSegment> rods,
                                                Span<BilateralConstraint> constraints);

/** Unified simulation state cached across frames. */
struct UnifiedDeformableState {
  uint64_t topology_hash = 0;
  int step_index = 0;
  float sim_time = 0.0f;

  Vector<BodySlice> bodies;

  /* Particle SoA. */
  Vector<float3> pos;
  Vector<float3> prev_pos;
  Vector<float3> plast_pos;
  Vector<float3> rest_pos;
  Vector<float3> vel;
  Vector<float3> prev_vel;
  Vector<float3> vlast_vel;
  Vector<uint8_t> fallback_flag;
  Vector<float> inv_mass;
  Vector<float> rest_inv_mass;
  Vector<float> radius;
  Vector<float> rest_edge_len;
  Vector<float> damping;
  Vector<float> friction_static;
  Vector<float> friction_dynamic;
  Vector<float> cohesion;
  Vector<float> grain_kr;
  Vector<float> grain_wr;
  Vector<float> grain_ka;
  Vector<float> grain_shock_scale;
  Vector<int> body_id;
  Vector<int32_t> island_id;
  Vector<int> collision_group;
  Vector<uint8_t> self_collide_flag;
  Vector<uint8_t> is_grain_flag;
  Vector<uint8_t> split_count;
  Vector<uint32_t> collider_inside_mask;
  Vector<float> stress;
  Vector<float> strain;
  Vector<uint8_t> torn_flag;
  /* Persistent multi-physics coupling state (wetness, thermal temperature, burn char). */
  Vector<float> wetness;
  Vector<float> temperature;
  Vector<float> char_amount;
  int xpbd_substep_counter = 0;

  /* Houdini 22 XPBD graph-colored constraints (sorted contiguously by color). */
  Vector<XpbdEdgeConstraint> xpbd_edges;
  Vector<int> xpbd_edge_color_offsets;
  Vector<XpbdBendConstraint> xpbd_bends;
  Vector<int> xpbd_bend_color_offsets;
  Vector<XpbdTetArapConstraint> xpbd_tets;
  Vector<int> xpbd_tet_color_offsets;
  Vector<int> xpbd_cons_color_offsets;
  Vector<int> xpbd_cons_color_indices;

  /* Split particle index lists & representative grid dimensions. */
  Vector<int32_t> grain_indices;
  Vector<int32_t> surface_indices;
  float max_grain_radius = 0.025f;
  float max_surface_radius = 0.005f;
  float avg_tri_edge_len = 0.03f;
  bool has_grain_cohesion = false;

  /* Elements. */
  Vector<ClothTriangle> cloth_tris;
  Vector<DihedralHinge> hinges;
  Vector<SoftbodyTet> tets;
  Vector<BalloonCavity> balloons;
  Vector<ShapeMatchBody> shape_matches;
  Vector<HairSegment> hair_segs;
  Vector<BilateralConstraint> constraints;
  Set<std::string> active_constraint_keys;

  /* Per-vertex CSR adjacency into elements (for fast VBD vertex-centric gather). */
  Vector<int> vert_tri_offsets;
  Vector<int> vert_tri_indices;
  Vector<int> vert_hinge_offsets;
  Vector<int> vert_hinge_indices;
  Vector<int> vert_tet_offsets;
  Vector<int> vert_tet_indices;
  Vector<int> vert_rod_offsets;
  Vector<int> vert_rod_indices;
  Vector<int> vert_cons_offsets;
  Vector<int> vert_cons_indices;
  Vector<int> vert_xpbd_edge_offsets;
  Vector<int> vert_xpbd_edge_indices;

  VertexColoring coloring;

  /* Opaque GPU resident handle & cached packed topology/collider state. */
  std::shared_ptr<void> cuda_handle;
  std::shared_ptr<void> cuda_pack_cache;
  bool gpu_dirty_topology = true;
  bool gpu_dirty_state = false;
  bool gpu_dirty_tris = false;
  bool gpu_dirty_hinges = false;
  bool gpu_dirty_constraints = true;
  bool gpu_init_collider_sides = true;
  uint64_t collider_hash = 0;
  uint64_t constraint_targets_hash = 0;

  /* Pre-joined output category mesh caches (avoids per-frame join_geometries & topology rebuilds). */
  bool output_cache_dirty = true;
  bke::GeometrySet cached_cloth_geo;
  Vector<int> cached_cloth_vmap;
  bool cached_cloth_has_strain = false;
  bke::GeometrySet cached_soft_geo;
  Vector<int> cached_soft_vmap;
  Vector<int> cached_soft_tet_idx;
  Vector<float4> cached_soft_tet_bary;
  bke::GeometrySet cached_hair_geo;
  Vector<int> cached_hair_vmap;
  bool constraints_cache_dirty = true;
  bke::GeometrySet cached_constraints_geo;
  Vector<int> cached_constraints_anchor_cids;
};

/** Offline exact IPC step entry point (implemented in deformable_ipc_solver.cc). */
void step_deformable_ipc(UnifiedDeformableState &state,
                         float delta_time,
                         const DeformableSolverSettings &settings,
                         Span<ColliderTriangle> colliders,
                         Span<DeformableForceDesc> forces,
                         DeformableStepStats &r_stats);

}  // namespace blender::geometry::deformable
