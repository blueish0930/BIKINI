/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Unified Vellum / Deformable Solver Host Orchestrator:
 *   - Scene assembly (Cloth, Softbody Tet FEM / Struts, Balloon, Hair, HCP Grains)
 *   - Exact closed-mesh detection, angle-weighted pseudo-normals & median-split BVH builder
 *   - Real topological vertex/edge seam-splitting tearing (zero jagged triangle deletion!)
 *   - Persistent cached GPU buffers (real-time CUDA AVBD/XPBD + Counting-Sort Grids + BVH/SDF)
 *   - Upgraded multi-threaded CPU fallback matching GPU physics (Corotated 2D, Grain & Cloth grids)
 *   - Offline Exact IPC dispatch
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <unordered_map>
#ifdef _MSC_VER
#  include <intrin.h>
#endif

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "DNA_meshdata_types.h"
#include "BLI_hash.hh"
#include "BLI_index_range.hh"
#include "BLI_map.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_rand.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "BKE_attribute.hh"
#include "BKE_bvhutils.hh"
#include "BKE_curves.hh"
#include "BKE_geometry_set.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_edges.hh"
#include "BKE_mesh_types.hh"
#include "BKE_pointcloud.hh"

#include "DNA_curves_types.h"
#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "GEO_deformable_solver.hh"
#include "GEO_join_geometries.hh"

#include "deformable_cuda.hh"
#include "deformable_nedo_weights.hh"
#include "deformable_types.hh"

namespace blender::geometry {

namespace deformable {
VertexColoring compute_extended_vertex_coloring_with_edges(
    int num_verts,
    Span<ClothTriangle> tris,
    Span<XpbdEdgeConstraint> xpbd_edges,
    Span<DihedralHinge> hinges,
    bool include_hinges,
    Span<SoftbodyTet> tets,
    Span<HairSegment> rods,
    Span<BilateralConstraint> constraints);
}  // namespace deformable

using namespace deformable;

namespace {

static std::mutex g_cache_mutex;
static std::unordered_map<std::string, std::shared_ptr<UnifiedDeformableState>> g_world_cache;

struct RigidColliderRef {
  int verts_num = 0;
  int faces_num = 0;
  int corners_num = 0;
  uint64_t rest_geom_hash = 0;
  int ref_v[3] = {-1, -1, -1};
  float3 ref_o = float3(0.0f);
  float3 ref_e0 = float3(1.0f, 0.0f, 0.0f);
  float3 ref_e1 = float3(0.0f, 1.0f, 0.0f);
  float3 ref_e2 = float3(0.0f, 0.0f, 1.0f);
  float ref_l01 = 0.0f;
  float ref_l02 = 0.0f;
  std::vector<int> sample_indices;
  std::vector<float3> sample_rest_pos;
  /* Cached Frame-1 rest geometry, 0-based BVH, and sharp points for O(N) rigid fast-path.
   * Uses std::vector so persistent world caches never report MEM_guardedalloc blocks at exit. */
  bool has_rest_cache = false;
  bool is_closed = false;
  float rest_thickness = 0.0f;
  std::vector<cuda::DeformableCudaColliderTri> rest_tris;
  std::vector<cuda::DeformableCudaBvhNode> rest_bvh_nodes;
  std::vector<cuda::DeformableCudaColliderPt> rest_pts;
};

struct HostColliderCache {
  Vector<cuda::DeformableCudaColliderMeta> metas;
  Vector<cuda::DeformableCudaColliderTri> tris;
  Vector<cuda::DeformableCudaColliderPt> pts;
  Vector<cuda::DeformableCudaBvhNode> bvh_nodes;
  std::unordered_map<std::string, RigidColliderRef> rigid_refs;
};

struct CachedStructuralConstraints {
  bool valid = false;
  int n_stretch = 0;
  int n_bend = 0;
  std::vector<int2> edges;
  std::vector<int> cids;
  std::vector<int> pt0;
  std::vector<int> pt1;
  std::vector<float> stiff;
  std::vector<float> damp;
  std::vector<float> restl;
  std::vector<float> brk;
  std::vector<MStringProperty> cname;
  std::vector<MStringProperty> ctype;
  std::vector<MStringProperty> ctag;
};

struct HostCudaPackCache {
  Vector<cuda::DeformableCudaClothTri> tris;
  Vector<cuda::DeformableCudaHinge> hinges;
  Vector<cuda::DeformableCudaTet> tets;
  Vector<cuda::DeformableCudaBalloon> balloons;
  Vector<cuda::DeformableCudaShapeMatch> shape_matches;
  Vector<cuda::DeformableCudaRod> rods;
  Vector<cuda::DeformableCudaConstraint> cons;
  Vector<cuda::DeformableCudaVec3> cons_targets_prev;
  Vector<cuda::DeformableCudaVec3> cons_targets_curr;
  Vector<cuda::DeformableCudaVec3> cons_targets_normal;
  Vector<int32_t> color_offsets;
  Vector<int32_t> color_verts;
  Vector<cuda::DeformableCudaXpbdEdge> xpbd_edges;
  Vector<int32_t> xpbd_edge_color_offsets;
  Vector<cuda::DeformableCudaXpbdBend> xpbd_bends;
  Vector<int32_t> xpbd_bend_color_offsets;
  Vector<cuda::DeformableCudaXpbdTet> xpbd_tets;
  Vector<int32_t> xpbd_tet_color_offsets;
  Vector<int32_t> xpbd_cons_color_offsets;
  Vector<int32_t> xpbd_cons_color_indices;
  HostColliderCache colliders;
  std::shared_ptr<void> nedo_handle;
  int32_t num_islands = 1;
  bool avbd_colored_for_gpu = false;
  bool avbd_colored_with_hinges = false;
  float max_xpbd_bend_stiffness = 0.0f;
  float max_hinge_stiffness = 0.0f;
  bool max_bend_stiffness_dirty = true;
  CachedStructuralConstraints structural_cons_cache;
};

struct SymMat3d {
  double m00 = 0.0, m01 = 0.0, m02 = 0.0;
  double m11 = 0.0, m12 = 0.0, m22 = 0.0;

  void add_diag(const double d)
  {
    m00 += d;
    m11 += d;
    m22 += d;
  }

  void add_outer(const float3 &v, const double scale)
  {
    const double vx = double(v.x), vy = double(v.y), vz = double(v.z);
    m00 += scale * vx * vx;
    m01 += scale * vx * vy;
    m02 += scale * vx * vz;
    m11 += scale * vy * vy;
    m12 += scale * vy * vz;
    m22 += scale * vz * vz;
  }
};

static inline float3 solve_spd_3x3_f64(const SymMat3d &H,
                                       const double bx,
                                       const double by,
                                       const double bz)
{
  const double trace = std::max(std::abs(H.m00) + std::abs(H.m11) + std::abs(H.m22), 1e-12);
  const double eps = 1e-15 * trace;
  double d0 = H.m00;
  double d1 = H.m11;
  double d2 = H.m22;

  for (int attempt = 0; attempt < 3; ++attempt) {
    if (d0 > eps) {
      const double l00 = std::sqrt(d0);
      const double l10 = H.m01 / l00;
      const double l20 = H.m02 / l00;
      const double r11 = d1 - l10 * l10;
      if (r11 > eps) {
        const double l11 = std::sqrt(r11);
        const double l21 = (H.m12 - l20 * l10) / l11;
        const double r22 = d2 - l20 * l20 - l21 * l21;
        if (r22 > eps) {
          const double l22 = std::sqrt(r22);
          const double y0 = bx / l00;
          const double y1 = (by - l10 * y0) / l11;
          const double y2 = (bz - l20 * y0 - l21 * y1) / l22;
          const double x2 = y2 / l22;
          const double x1 = (y1 - l21 * x2) / l11;
          const double x0 = (y0 - l10 * x1 - l20 * x2) / l00;
          return float3(float(x0), float(x1), float(x2));
        }
      }
    }
    const double shift = (attempt == 0) ? (1e-5 * trace) : (1e-3 * trace);
    d0 = std::max(H.m00, 0.0) + shift;
    d1 = std::max(H.m11, 0.0) + shift;
    d2 = std::max(H.m22, 0.0) + shift;
  }
  const double inv_d0 = (std::abs(d0) > eps) ? (1.0 / d0) : 0.0;
  const double inv_d1 = (std::abs(d1) > eps) ? (1.0 / d1) : 0.0;
  const double inv_d2 = (std::abs(d2) > eps) ? (1.0 / d2) : 0.0;
  return float3(float(bx * inv_d0), float(by * inv_d1), float(bz * inv_d2));
}

static inline float3 safe_normalize(const float3 &v, const float3 &fallback)
{
  const float l2 = math::dot(v, v);
  if (l2 > 1e-14f) {
    return v / std::sqrt(l2);
  }
  return fallback;
}

static inline float wrap_angle(float a)
{
  constexpr float PI = float(M_PI);
  constexpr float TWO_PI = float(2.0 * M_PI);
  while (a > PI) {
    a -= TWO_PI;
  }
  while (a < -PI) {
    a += TWO_PI;
  }
  return a;
}

static inline cuda::DeformableCudaVec3 to_cvec3(const float3 &v)
{
  return cuda::DeformableCudaVec3{v.x, v.y, v.z};
}

static inline float3 to_f3(const cuda::DeformableCudaVec3 &v)
{
  return float3(v.x, v.y, v.z);
}

static void host_svd_3x2(const float3 &f0,
                         const float3 &f1,
                         float &r_s0,
                         float &r_s1,
                         float &r_cv,
                         float &r_sv,
                         float3 &r_u0,
                         float3 &r_u1)
{
  const float a = math::dot(f0, f0);
  const float b = math::dot(f0, f1);
  const float c = math::dot(f1, f1);
  const float tr = a + c;
  const float diff = a - c;
  const float disc = std::sqrt(std::max(diff * diff + 4.0f * b * b, 0.0f));
  const float lam0 = std::max(0.5f * (tr + disc), 0.0f);
  const float lam1 = std::max(0.5f * (tr - disc), 0.0f);
  r_s0 = std::sqrt(lam0);
  r_s1 = std::sqrt(lam1);

  float theta = 0.0f;
  if (std::abs(b) > 1e-12f || diff < 0.0f) {
    theta = 0.5f * std::atan2(2.0f * b, diff);
  }
  r_cv = std::cos(theta);
  r_sv = std::sin(theta);

  const float3 fv0 = f0 * r_cv + f1 * r_sv;
  const float3 fv1 = f1 * r_cv - f0 * r_sv;
  r_u0 = (r_s0 > 1e-5f) ? (fv0 / r_s0) : float3(0.0f);
  r_u1 = (r_s1 > 1e-5f) ? (fv1 / r_s1) : float3(0.0f);
}

static uint64_t hash_bodies_topology(const Span<DeformableBodyDesc> bodies,
                                     const Span<DeformableConstraintDesc> /*constraints*/)
{
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](const uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  mix(uint64_t(bodies.size()));
  for (const DeformableBodyDesc &b : bodies) {
    mix(uint64_t(b.kind));
    mix(get_default_hash(b.body_key));
    if (const Mesh *m = b.geometry.get_mesh()) {
      mix(uint64_t(m->verts_num));
      mix(uint64_t(m->faces_num));
    }
    if (const Curves *c = b.geometry.get_curves()) {
      mix(uint64_t(c->geometry.point_num));
      mix(uint64_t(c->geometry.curve_num));
    }
    if (const PointCloud *pc = b.geometry.get_pointcloud()) {
      mix(uint64_t(pc->totpoint));
    }
  }
  /* Note: Bilateral constraints are intentionally excluded from topology hash so adding,
   * toggling, or removing constraints mid-simulation never resets the live simulation state. */
  return h;
}

static uint64_t hash_colliders(const Span<DeformableColliderDesc> colliders)
{
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](const uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  auto mix_f3 = [&](const float3 &p) {
    uint32_t ux, uy, uz;
    std::memcpy(&ux, &p.x, 4);
    std::memcpy(&uy, &p.y, 4);
    std::memcpy(&uz, &p.z, 4);
    mix(uint64_t(ux) | (uint64_t(uy) << 32));
    mix(uint64_t(uz));
  };
  mix(uint64_t(colliders.size()));
  for (const DeformableColliderDesc &col : colliders) {
    mix(uint64_t(col.enable ? 1 : 0));
    mix(uint64_t(col.motion_mode));
    mix(uint64_t(col.double_sided ? 1 : 0));
    mix(get_default_hash(col.collider_key));
    uint32_t ft, fs, fd;
    std::memcpy(&ft, &col.thickness, 4);
    std::memcpy(&fs, &col.friction_static, 4);
    std::memcpy(&fd, &col.friction_dynamic, 4);
    mix(uint64_t(ft) | (uint64_t(fs) << 32));
    mix(uint64_t(fd));
    if (const Mesh *m = col.geometry.get_mesh()) {
      mix(uint64_t(m->verts_num));
      mix(uint64_t(m->faces_num));
      const Span<float3> pos = m->vert_positions();
      const int stride = (pos.size() <= 4096) ? 1 : std::max(1, int(pos.size()) / 512);
      for (int i = 0; i < int(pos.size()); i += stride) {
        mix_f3(pos[i]);
      }
      if (!pos.is_empty()) {
        mix_f3(pos.last());
      }
    }
    if (const Mesh *pm = col.previous_geometry.get_mesh()) {
      mix(uint64_t(pm->verts_num));
      const Span<float3> ppos = pm->vert_positions();
      const int stride = (ppos.size() <= 4096) ? 1 : std::max(1, int(ppos.size()) / 512);
      for (int i = 0; i < int(ppos.size()); i += stride) {
        mix_f3(ppos[i]);
      }
    }
  }
  return h;
}

static bool compute_tri_rest_metric(const float3 &p0,
                                    const float3 &p1,
                                    const float3 &p2,
                                    ClothTriangle &r_tri)
{
  const float3 e1 = p1 - p0;
  const float3 e2 = p2 - p0;
  const float l1 = math::length(e1);
  if (l1 < 1e-7f) {
    return false;
  }
  const float3 u = e1 / l1;
  const float3 n_raw = math::cross(e1, e2);
  const float area2 = math::length(n_raw);
  if (area2 < 1e-9f) {
    return false;
  }
  const float3 n = n_raw / area2;
  const float3 v = math::cross(n, u);

  const float dm00 = l1;
  const float dm10 = 0.0f;
  const float dm01 = math::dot(e2, u);
  const float dm11 = math::dot(e2, v);
  const float det = dm00 * dm11 - dm01 * dm10;
  if (std::abs(det) < 1e-9f) {
    return false;
  }
  const float inv_det = 1.0f / det;
  r_tri.dm_inv00 = dm11 * inv_det;
  r_tri.dm_inv01 = -dm01 * inv_det;
  r_tri.dm_inv10 = -dm10 * inv_det;
  r_tri.dm_inv11 = dm00 * inv_det;
  r_tri.rest_area = 0.5f * area2;
  return true;
}

static bool compute_tet_rest_metric(const float3 &p0,
                                    const float3 &p1,
                                    const float3 &p2,
                                    const float3 &p3,
                                    SoftbodyTet &r_tet)
{
  const float3 c0 = p1 - p0;
  const float3 c1 = p2 - p0;
  const float3 c2 = p3 - p0;
  const float det = math::dot(c0, math::cross(c1, c2));
  if (std::abs(det) < 1e-10f) {
    return false;
  }
  float3 a1 = c1, a2 = c2;
  float signed_det = det;
  if (det < 0.0f) {
    std::swap(r_tet.v[2], r_tet.v[3]);
    std::swap(a1, a2);
    signed_det = -det;
  }
  const float inv_det = 1.0f / signed_det;
  const float3 r0 = math::cross(a1, a2) * inv_det;
  const float3 r1 = math::cross(a2, c0) * inv_det;
  const float3 r2 = math::cross(c0, a1) * inv_det;
  r_tet.dm_inv[0] = r0.x;
  r_tet.dm_inv[1] = r1.x;
  r_tet.dm_inv[2] = r2.x;
  r_tet.dm_inv[3] = r0.y;
  r_tet.dm_inv[4] = r1.y;
  r_tet.dm_inv[5] = r2.y;
  r_tet.dm_inv[6] = r0.z;
  r_tet.dm_inv[7] = r1.z;
  r_tet.dm_inv[8] = r2.z;
  r_tet.rest_volume = signed_det / 6.0f;
  return true;
}

static void rebuild_tri_hinge_csr(UnifiedDeformableState &st)
{
  const int n = int(st.pos.size());

  auto build = [&](const int elem_count,
                   auto &&for_each_vert,
                   Vector<int> &offsets,
                   Vector<int> &indices) {
    offsets.reinitialize(n + 1);
    offsets.fill(0);
    for (int e = 0; e < elem_count; ++e) {
      for_each_vert(e, [&](const int v) {
        if (v >= 0 && v < n) {
          offsets[v + 1]++;
        }
      });
    }
    for (int v = 0; v < n; ++v) {
      offsets[v + 1] += offsets[v];
    }
    indices.reinitialize(offsets.last());
    Vector<int> cursor = offsets;
    for (int e = 0; e < elem_count; ++e) {
      for_each_vert(e, [&](const int v) {
        if (v >= 0 && v < n) {
          indices[cursor[v]++] = e;
        }
      });
    }
  };

  const bool run_par = (st.cloth_tris.size() + st.hinges.size() >= 4096);
  threading::parallel_invoke(
      run_par,
      [&]() {
        build(
            int(st.cloth_tris.size()),
            [&](const int e, auto &&fn) {
              if (!st.cloth_tris[e].torn && !st.cloth_tris[e].collision_only) {
                fn(st.cloth_tris[e].v[0]);
                fn(st.cloth_tris[e].v[1]);
                fn(st.cloth_tris[e].v[2]);
              }
            },
            st.vert_tri_offsets,
            st.vert_tri_indices);
      },
      [&]() {
        build(
            int(st.hinges.size()),
            [&](const int e, auto &&fn) {
              if (st.hinges[e].active) {
                fn(st.hinges[e].v[0]);
                fn(st.hinges[e].v[1]);
                fn(st.hinges[e].v[2]);
                fn(st.hinges[e].v[3]);
              }
            },
            st.vert_hinge_offsets,
            st.vert_hinge_indices);
      });
}

static void rebuild_cons_csr(UnifiedDeformableState &st)
{
  const int n = int(st.pos.size());
  st.vert_cons_offsets.reinitialize(n + 1);
  st.vert_cons_offsets.fill(0);
  const int elem_count = int(st.constraints.size());
  for (int e = 0; e < elem_count; ++e) {
    if (!st.constraints[e].broken) {
      const int v0 = st.constraints[e].v0;
      const int v1 = st.constraints[e].v1;
      if (v0 >= 0 && v0 < n) {
        st.vert_cons_offsets[v0 + 1]++;
      }
      if (v1 >= 0 && v1 < n) {
        st.vert_cons_offsets[v1 + 1]++;
      }
    }
  }
  for (int v = 0; v < n; ++v) {
    st.vert_cons_offsets[v + 1] += st.vert_cons_offsets[v];
  }
  st.vert_cons_indices.reinitialize(st.vert_cons_offsets.last());
  Vector<int> cursor = st.vert_cons_offsets;
  for (int e = 0; e < elem_count; ++e) {
    if (!st.constraints[e].broken) {
      const int v0 = st.constraints[e].v0;
      const int v1 = st.constraints[e].v1;
      if (v0 >= 0 && v0 < n) {
        st.vert_cons_indices[cursor[v0]++] = e;
      }
      if (v1 >= 0 && v1 < n) {
        st.vert_cons_indices[cursor[v1]++] = e;
      }
    }
  }
}

static void rebuild_other_csr(UnifiedDeformableState &st)
{
  const int n = int(st.pos.size());

  auto build = [&](const int elem_count,
                   auto &&for_each_vert,
                   Vector<int> &offsets,
                   Vector<int> &indices) {
    offsets.reinitialize(n + 1);
    offsets.fill(0);
    for (int e = 0; e < elem_count; ++e) {
      for_each_vert(e, [&](const int v) {
        if (v >= 0 && v < n) {
          offsets[v + 1]++;
        }
      });
    }
    for (int v = 0; v < n; ++v) {
      offsets[v + 1] += offsets[v];
    }
    indices.reinitialize(offsets.last());
    Vector<int> cursor = offsets;
    for (int e = 0; e < elem_count; ++e) {
      for_each_vert(e, [&](const int v) {
        if (v >= 0 && v < n) {
          indices[cursor[v]++] = e;
        }
      });
    }
  };

  build(
      int(st.tets.size()),
      [&](const int e, auto &&fn) {
        if (!st.tets[e].torn) {
          fn(st.tets[e].v[0]);
          fn(st.tets[e].v[1]);
          fn(st.tets[e].v[2]);
          fn(st.tets[e].v[3]);
        }
      },
      st.vert_tet_offsets,
      st.vert_tet_indices);

  build(
      int(st.hair_segs.size()),
      [&](const int e, auto &&fn) {
        fn(st.hair_segs[e].v0);
        fn(st.hair_segs[e].v1);
        if (st.hair_segs[e].next_seg >= 0) {
          fn(st.hair_segs[st.hair_segs[e].next_seg].v1);
        }
      },
      st.vert_rod_offsets,
      st.vert_rod_indices);

  rebuild_cons_csr(st);
}

static void build_csr_adjacency(UnifiedDeformableState &st)
{
  rebuild_tri_hinge_csr(st);
  rebuild_other_csr(st);
}

static void rebuild_particle_lists(UnifiedDeformableState &st,
                                   const bool preserve_rest_edge_len = false)
{
  st.grain_indices.clear();
  st.surface_indices.clear();
  st.max_grain_radius = 0.0f;
  st.max_surface_radius = 0.0f;
  st.has_grain_cohesion = false;

  const int n = int(st.pos.size());
  st.grain_indices.reserve(n);
  st.surface_indices.reserve(n);
  for (int i = 0; i < n; ++i) {
    if (st.is_grain_flag[i]) {
      st.grain_indices.append(i);
      st.max_grain_radius = std::max(st.max_grain_radius, st.radius[i]);
      if (st.cohesion[i] > 0.0f) {
        st.has_grain_cohesion = true;
      }
    }
    else {
      st.surface_indices.append(i);
      st.max_surface_radius = std::max(st.max_surface_radius, st.radius[i]);
    }
  }
  if (st.max_grain_radius <= 0.0f) {
    st.max_grain_radius = 0.025f;
  }
  if (st.max_surface_radius <= 0.0f) {
    st.max_surface_radius = 0.005f;
  }

  /* Compute representative rest edge length per vertex & global average triangle edge length. */
  if (!preserve_rest_edge_len || int(st.rest_edge_len.size()) != n || st.avg_tri_edge_len <= 0.0f)
  {
    st.rest_edge_len.reinitialize(n);
    st.rest_edge_len.fill(0.0f);
    Vector<int> edge_cnt(n, 0);
    double edge_sum = 0.0;
    int64_t edge_total = 0;
    for (const ClothTriangle &t : st.cloth_tris) {
      if (t.torn) {
        continue;
      }
      const int pairs[3][2] = {{t.v[0], t.v[1]}, {t.v[1], t.v[2]}, {t.v[2], t.v[0]}};
      for (int k = 0; k < 3; ++k) {
        const int a = pairs[k][0];
        const int b = pairs[k][1];
        const float el = math::distance(st.rest_pos[a], st.rest_pos[b]);
        st.rest_edge_len[a] += el;
        st.rest_edge_len[b] += el;
        edge_cnt[a]++;
        edge_cnt[b]++;
        edge_sum += double(el);
        edge_total++;
      }
    }
    for (int i = 0; i < n; ++i) {
      if (edge_cnt[i] > 0) {
        st.rest_edge_len[i] /= float(edge_cnt[i]);
      }
    }
    st.avg_tri_edge_len = (edge_total > 0) ? float(edge_sum / double(edge_total)) : 0.03f;
  }

  /* Compute exact connected-component island IDs via Union-Find so multiple stacked sheets or
   * separate pieces inside a single mesh NEVER disable self-collision against each other! */
  st.island_id.reinitialize(n);
  for (int i = 0; i < n; ++i) {
    st.island_id[i] = i;
  }
  auto uf_find = [&](int x) {
    while (st.island_id[x] != x) {
      st.island_id[x] = st.island_id[st.island_id[x]];
      x = st.island_id[x];
    }
    return x;
  };
  auto uf_unite = [&](int a, int b) {
    if (a < 0 || b < 0 || a >= n || b >= n) {
      return;
    }
    a = uf_find(a);
    b = uf_find(b);
    if (a != b) {
      if (a < b) {
        st.island_id[b] = a;
      }
      else {
        st.island_id[a] = b;
      }
    }
  };
  for (const ClothTriangle &t : st.cloth_tris) {
    if (!t.torn) {
      uf_unite(t.v[0], t.v[1]);
      uf_unite(t.v[1], t.v[2]);
    }
  }
  for (const SoftbodyTet &t : st.tets) {
    if (!t.torn) {
      uf_unite(t.v[0], t.v[1]);
      uf_unite(t.v[1], t.v[2]);
      uf_unite(t.v[2], t.v[3]);
    }
  }
  for (const HairSegment &s : st.hair_segs) {
    uf_unite(s.v0, s.v1);
  }
  for (int i = 0; i < n; ++i) {
    st.island_id[i] = uf_find(i);
  }
}

static void build_dihedral_hinges_for_range(UnifiedDeformableState &st,
                                            const int tri_begin,
                                            const int tri_end,
                                            const int body_idx,
                                            const float bend_stiffness,
                                            const float bend_damping)
{
  if (bend_stiffness <= 0.0f) {
    return;
  }
  struct EdgeTri {
    int tri_idx;
    int opp_vert;
  };
  Map<int64_t, EdgeTri> edge_map;
  auto edge_key = [](const int a, const int b) -> int64_t {
    const int lo = std::min(a, b);
    const int hi = std::max(a, b);
    return (int64_t(lo) << 32) | uint32_t(hi);
  };

  for (int ti = tri_begin; ti < tri_end; ++ti) {
    const ClothTriangle &t = st.cloth_tris[ti];
    const int pairs[3][3] = {
        {t.v[0], t.v[1], t.v[2]},
        {t.v[1], t.v[2], t.v[0]},
        {t.v[2], t.v[0], t.v[1]},
    };
    for (int k = 0; k < 3; ++k) {
      const int v0 = pairs[k][0];
      const int v1 = pairs[k][1];
      const int v2 = pairs[k][2];
      const int64_t key = edge_key(v0, v1);
      if (const EdgeTri *other = edge_map.lookup_ptr(key)) {
        DihedralHinge hg;
        hg.v[0] = v0;
        hg.v[1] = v1;
        hg.v[2] = v2;
        hg.v[3] = other->opp_vert;
        hg.tri0 = ti;
        hg.tri1 = other->tri_idx;
        hg.body_index = body_idx;
        const float3 p0 = st.pos[hg.v[0]];
        const float3 p1 = st.pos[hg.v[1]];
        const float3 p2 = st.pos[hg.v[2]];
        const float3 p3 = st.pos[hg.v[3]];
        const float3 e = p1 - p0;
        hg.rest_edge_len = math::length(e);
        const float3 n1_raw = math::cross(e, p2 - p0);
        const float3 n2_raw = math::cross(p3 - p0, e);
        const float a1 = math::length(n1_raw);
        const float a2 = math::length(n2_raw);
        if (hg.rest_edge_len > 1e-6f && a1 > 1e-7f && a2 > 1e-7f) {
          const float3 n1 = n1_raw / a1;
          const float3 n2 = n2_raw / a2;
          const float cos_t = std::clamp(math::dot(n1, n2), -1.0f, 1.0f);
          const float sin_t = math::dot(math::cross(n1, n2), e / hg.rest_edge_len);
          hg.rest_angle = std::atan2(sin_t, cos_t);
          hg.rest_area = 0.5f * (a1 + a2);
          hg.stiffness = bend_stiffness;
          hg.damping = bend_damping;
          st.hinges.append(hg);
        }
      }
      else {
        edge_map.add(key, EdgeTri{ti, v2});
      }
    }
  }
}

/* Exact D4-symmetric quad dihedral hinge builder:
 * - Every intact quad gets BOTH '/' and '\' diagonal hinges at 0.5x bend_stiffness.
 * - Every shared edge touching a quad gets BOTH mirror-symmetric straight wing pairs at 0.5x
 *   bend_stiffness.
 * - Pure triangle meshes (or triangle-triangle edges) keep exact 1.0x single triangle hinges. */
static void build_dihedral_hinges_for_mesh(UnifiedDeformableState &st,
                                           const Mesh *mesh,
                                           const int vert_offset,
                                           const Span<int> face_tri0,
                                           const Span<int> face_tri1,
                                           const int tri_begin,
                                           const int tri_end,
                                           const int body_idx,
                                           const float bend_stiffness,
                                           const float bend_damping)
{
  if (bend_stiffness <= 0.0f) {
    return;
  }
  if (!mesh || mesh->faces_num <= 0) {
    build_dihedral_hinges_for_range(st, tri_begin, tri_end, body_idx, bend_stiffness, bend_damping);
    return;
  }

  const OffsetIndices<int> faces = mesh->faces();
  const Span<int> cverts = mesh->corner_verts();
  bool has_quads = false;
  bool has_ngons = false;
  for (const int fi : faces.index_range()) {
    const int sz = int(faces[fi].size());
    if (sz == 4) {
      has_quads = true;
    }
    else if (sz > 4) {
      has_ngons = true;
    }
  }
  if (!has_quads || has_ngons) {
    build_dihedral_hinges_for_range(st, tri_begin, tri_end, body_idx, bend_stiffness, bend_damping);
    return;
  }

  auto edge_key = [](const int a, const int b) -> int64_t {
    const int lo = std::min(a, b);
    const int hi = std::max(a, b);
    return (int64_t(lo) << 32) | uint32_t(hi);
  };

  auto append_hinge = [&](const int v0,
                          const int v1,
                          const int v2,
                          const int v3,
                          const int t0,
                          const int t1,
                          const float stiff,
                          const uint8_t kind) {
    if (v0 == v1 || v0 == v2 || v0 == v3 || v1 == v2 || v1 == v3 || v2 == v3) {
      return;
    }
    DihedralHinge hg;
    hg.v[0] = v0;
    hg.v[1] = v1;
    hg.v[2] = v2;
    hg.v[3] = v3;
    hg.tri0 = t0;
    hg.tri1 = t1;
    hg.body_index = body_idx;
    hg.quad_split_kind = kind;
    const float3 p0 = st.pos[v0];
    const float3 p1 = st.pos[v1];
    const float3 p2 = st.pos[v2];
    const float3 p3 = st.pos[v3];
    const float3 e = p1 - p0;
    hg.rest_edge_len = math::length(e);
    const float3 n1_raw = math::cross(e, p2 - p0);
    const float3 n2_raw = math::cross(p3 - p0, e);
    const float a1 = math::length(n1_raw);
    const float a2 = math::length(n2_raw);
    if (hg.rest_edge_len > 1e-6f && a1 > 1e-7f && a2 > 1e-7f) {
      const float3 n1 = n1_raw / a1;
      const float3 n2 = n2_raw / a2;
      const float cos_t = std::clamp(math::dot(n1, n2), -1.0f, 1.0f);
      const float sin_t = math::dot(math::cross(n1, n2), e / hg.rest_edge_len);
      hg.rest_angle = std::atan2(sin_t, cos_t);
      hg.rest_area = 0.5f * (a1 + a2);
      hg.stiffness = stiff;
      hg.damping = bend_damping;
      st.hinges.append(hg);
    }
  };

  auto tri_has_edge = [&](const int ti, const int a, const int b) -> bool {
    if (ti < tri_begin || ti >= tri_end) {
      return false;
    }
    const ClothTriangle &t = st.cloth_tris[ti];
    const bool ha = (t.v[0] == a || t.v[1] == a || t.v[2] == a);
    const bool hb = (t.v[0] == b || t.v[1] == b || t.v[2] == b);
    return ha && hb;
  };

  struct PolyEdgeInfo {
    int u;
    int v;
    int opp_u;
    int opp_v;
    int tri_idx;
    bool is_quad;
  };
  Map<int64_t, PolyEdgeInfo> poly_edge_map;
  const float half_k = 0.5f * bend_stiffness;

  for (const int fi : faces.index_range()) {
    const IndexRange f = faces[fi];
    const int sz = int(f.size());
    if (sz != 3 && sz != 4) {
      continue;
    }
    const int ft0 = face_tri0[fi];
    const int ft1 = face_tri1[fi];
    if (ft0 < tri_begin) {
      continue;
    }

    if (sz == 4 && ft1 >= tri_begin) {
      const int q[4] = {
          vert_offset + cverts[f[0]],
          vert_offset + cverts[f[1]],
          vert_offset + cverts[f[2]],
          vert_offset + cverts[f[3]],
      };
      /* Determine which diagonal (q0-q2 vs q1-q3) is the actual triangulation diagonal of ft0/ft1.
       * Alternate emit order on (fi & 1) so greedy bend coloring never biases '/' before '\'. */
      const bool split_02 = tri_has_edge(ft0, q[0], q[2]) && tri_has_edge(ft1, q[0], q[2]);
      const bool flip_order = ((fi & 1) != 0);
      if (split_02) {
        if (!flip_order) {
          append_hinge(q[0], q[2], q[1], q[3], ft0, ft1, half_k, 1);
          append_hinge(q[1], q[3], q[2], q[0], ft0, ft1, half_k, 2);
        }
        else {
          append_hinge(q[1], q[3], q[2], q[0], ft0, ft1, half_k, 2);
          append_hinge(q[0], q[2], q[1], q[3], ft0, ft1, half_k, 1);
        }
      }
      else {
        if (!flip_order) {
          append_hinge(q[1], q[3], q[2], q[0], ft0, ft1, half_k, 1);
          append_hinge(q[0], q[2], q[1], q[3], ft0, ft1, half_k, 2);
        }
        else {
          append_hinge(q[0], q[2], q[1], q[3], ft0, ft1, half_k, 2);
          append_hinge(q[1], q[3], q[2], q[0], ft0, ft1, half_k, 1);
        }
      }
    }

    const bool is_q = (sz == 4);
    for (int k = 0; k < sz; ++k) {
      const int u = vert_offset + cverts[f[k]];
      const int v = vert_offset + cverts[f[(k + 1) % sz]];
      const int opp_u = is_q ? (vert_offset + cverts[f[(k + 3) & 3]]) :
                               (vert_offset + cverts[f[(k + 2) % 3]]);
      const int opp_v = is_q ? (vert_offset + cverts[f[(k + 2) & 3]]) : opp_u;
      int tri_touch = ft0;
      if (is_q && ft1 >= tri_begin && !tri_has_edge(ft0, u, v) && tri_has_edge(ft1, u, v)) {
        tri_touch = ft1;
      }
      const int64_t key = edge_key(u, v);
      if (const PolyEdgeInfo *other = poly_edge_map.lookup_ptr(key)) {
        if (!is_q && !other->is_quad) {
          append_hinge(u, v, opp_u, other->opp_u, tri_touch, other->tri_idx, bend_stiffness, 0);
        }
        else {
          const int other_at_u = (other->u == u) ? other->opp_u : other->opp_v;
          const int other_at_v = (other->u == u) ? other->opp_v : other->opp_u;
          if (((u + v) & 1) == 0) {
            append_hinge(u, v, opp_u, other_at_u, tri_touch, other->tri_idx, half_k, 3);
            append_hinge(u, v, opp_v, other_at_v, tri_touch, other->tri_idx, half_k, 3);
          }
          else {
            append_hinge(u, v, opp_v, other_at_v, tri_touch, other->tri_idx, half_k, 3);
            append_hinge(u, v, opp_u, other_at_u, tri_touch, other->tri_idx, half_k, 3);
          }
        }
      }
      else {
        poly_edge_map.add(key, PolyEdgeInfo{u, v, opp_u, opp_v, tri_touch, is_q});
      }
    }
  }
}

/* -------------------------------------------------------------------- */
/** Fast Indexed Median-Split BVH & Multi-Threaded Pseudo-Normals for Colliders */

struct BvhBuildItem {
  float3 cen;
  float3 bmin;
  float3 bmax;
  int32_t tri_idx;
};

static int32_t build_bvh_indexed_recursive(Vector<cuda::DeformableCudaBvhNode> &nodes,
                                           MutableSpan<BvhBuildItem> items,
                                           const int32_t tri_base_offset,
                                           const int32_t start,
                                           const int32_t end)
{
  const int32_t node_idx = int32_t(nodes.size());
  nodes.append(cuda::DeformableCudaBvhNode{});

  float3 bmin(1e30f), bmax(-1e30f);
  float3 cmin(1e30f), cmax(-1e30f);
  for (int32_t i = start; i < end; ++i) {
    const BvhBuildItem &it = items[i];
    bmin = math::min(bmin, it.bmin);
    bmax = math::max(bmax, it.bmax);
    cmin = math::min(cmin, it.cen);
    cmax = math::max(cmax, it.cen);
  }

  const int32_t count = end - start;
  if (count <= 4) {
    auto &n = nodes[node_idx];
    n.bmin_x = bmin.x;
    n.bmin_y = bmin.y;
    n.bmin_z = bmin.z;
    n.bmax_x = bmax.x;
    n.bmax_y = bmax.y;
    n.bmax_z = bmax.z;
    n.left_or_tri = tri_base_offset + start;
    n.right_or_count = count;
    return node_idx;
  }

  const float3 ext = cmax - cmin;
  int axis = 0;
  if (ext.y > ext.x && ext.y >= ext.z) {
    axis = 1;
  }
  else if (ext.z > ext.x && ext.z > ext.y) {
    axis = 2;
  }
  const int32_t mid = start + count / 2;
  std::nth_element(items.begin() + start,
                   items.begin() + mid,
                   items.begin() + end,
                   [axis](const BvhBuildItem &a, const BvhBuildItem &b) {
                     return a.cen[axis] < b.cen[axis];
                   });

  const int32_t left = build_bvh_indexed_recursive(nodes, items, tri_base_offset, start, mid);
  const int32_t right = build_bvh_indexed_recursive(nodes, items, tri_base_offset, mid, end);
  auto &n = nodes[node_idx];
  n.bmin_x = bmin.x;
  n.bmin_y = bmin.y;
  n.bmin_z = bmin.z;
  n.bmax_x = bmax.x;
  n.bmax_y = bmax.y;
  n.bmax_z = bmax.z;
  n.left_or_tri = ~left;
  n.right_or_count = right;
  return node_idx;
}

static bool compute_rigid_frame_from_3pts(const float3 &p0,
                                          const float3 &p1,
                                          const float3 &p2,
                                          float3 &r_e0,
                                          float3 &r_e1,
                                          float3 &r_e2,
                                          float &r_l01,
                                          float &r_l02)
{
  const float3 d01 = p1 - p0;
  const float3 d02 = p2 - p0;
  r_l01 = math::length(d01);
  r_l02 = math::length(d02);
  if (r_l01 < 1e-5f || r_l02 < 1e-5f) {
    return false;
  }
  r_e0 = d01 / r_l01;
  const float3 cr = math::cross(r_e0, d02);
  const float cr_len = math::length(cr);
  if (cr_len < 1e-5f * r_l02) {
    return false;
  }
  r_e2 = cr / cr_len;
  r_e1 = math::cross(r_e2, r_e0);
  return true;
}

static void build_collider_cache(const Span<DeformableColliderDesc> colliders,
                                 HostColliderCache &r_cache)
{
  r_cache.metas.clear();
  r_cache.tris.clear();
  r_cache.pts.clear();
  r_cache.bvh_nodes.clear();

  struct EdgeInfo {
    float3 normal_sum = float3(0.0f);
    int count = 0;
    int dir_balance = 0;
  };
  struct PosKey {
    int64_t x, y, z;
    bool operator==(const PosKey &o) const = default;
    uint64_t hash() const
    {
      uint64_t h = uint64_t(x) * 73856093ULL;
      h ^= uint64_t(y) * 19349663ULL;
      h ^= uint64_t(z) * 83492791ULL;
      return h;
    }
  };

  for (const int ci : IndexRange(colliders.size())) {
    const DeformableColliderDesc &col = colliders[ci];
    if (!col.enable) {
      continue;
    }
    const Mesh *curr_mesh = col.geometry.get_mesh();
    if (!curr_mesh || curr_mesh->faces_num == 0) {
      continue;
    }
    const Mesh *prev_mesh = (col.motion_mode != 1) ? col.previous_geometry.get_mesh() : nullptr;
    const bool has_prev = prev_mesh && prev_mesh->verts_num == curr_mesh->verts_num;
    const Span<float3> curr_pos = curr_mesh->vert_positions();
    const Span<float3> prev_pos = has_prev ? prev_mesh->vert_positions() : curr_pos;
    const std::string ref_key = col.collider_key.empty() ?
                                    ("col_" + std::to_string(ci)) :
                                    col.collider_key;

    /* Fast-Path Rigid Animated Collider Transform (~2 us check):
     * On exact rigid match (same mesh topology + exact orthonormal rigid frame on curr & prev),
     * skip vertex welding, acos corner angles, both edge hash maps, sharp-pt filtering, and BVH
     * construction completely; transform cached rest tris/pts in parallel and refit BVH bottom-up! */
    if (curr_mesh->verts_num >= 3) {
      auto existing_it = r_cache.rigid_refs.find(ref_key);
      if (existing_it != r_cache.rigid_refs.end()) {
        RigidColliderRef *existing = &existing_it->second;
        if (existing->has_rest_cache && existing->verts_num == curr_mesh->verts_num &&
            existing->faces_num == curr_mesh->faces_num &&
            existing->corners_num == curr_mesh->corners_num &&
            std::fabs(existing->rest_thickness - col.thickness) <= 1e-7f &&
            existing->ref_v[0] >= 0 && !existing->rest_tris.empty() &&
            !existing->rest_bvh_nodes.empty())
        {
          auto apply_m3 = [](const float m[9], const float3 &v) -> float3 {
            return float3(m[0] * v.x + m[1] * v.y + m[2] * v.z,
                          m[3] * v.x + m[4] * v.y + m[5] * v.z,
                          m[6] * v.x + m[7] * v.y + m[8] * v.z);
          };
          auto apply_m3_cvec = [](const float m[9],
                                  const cuda::DeformableCudaVec3 &v) -> cuda::DeformableCudaVec3 {
            return {m[0] * v.x + m[1] * v.y + m[2] * v.z,
                    m[3] * v.x + m[4] * v.y + m[5] * v.z,
                    m[6] * v.x + m[7] * v.y + m[8] * v.z};
          };
          auto apply_rt_cvec = [](const float m[9],
                                  const float3 &t,
                                  const cuda::DeformableCudaVec3 &v) -> cuda::DeformableCudaVec3 {
            return {m[0] * v.x + m[1] * v.y + m[2] * v.z + t.x,
                    m[3] * v.x + m[4] * v.y + m[5] * v.z + t.y,
                    m[6] * v.x + m[7] * v.y + m[8] * v.z + t.z};
          };
          auto match_rigid_pose = [&](const Span<float3> pts_pos,
                                      float r_fwd[9],
                                      float3 &t_fwd,
                                      float r_inv[9],
                                      float3 &t_inv) -> bool {
            const float3 &c0 = pts_pos[existing->ref_v[0]];
            const float3 &c1 = pts_pos[existing->ref_v[1]];
            const float3 &c2 = pts_pos[existing->ref_v[2]];
            float3 ce0, ce1, ce2;
            float cl01 = 0.0f, cl02 = 0.0f;
            if (!compute_rigid_frame_from_3pts(c0, c1, c2, ce0, ce1, ce2, cl01, cl02)) {
              return false;
            }
            const float tol01 = 1e-4f * std::max(1.0f, existing->ref_l01);
            const float tol02 = 1e-4f * std::max(1.0f, existing->ref_l02);
            if (std::fabs(cl01 - existing->ref_l01) > tol01 ||
                std::fabs(cl02 - existing->ref_l02) > tol02)
            {
              return false;
            }
            const float3 re[3] = {existing->ref_e0, existing->ref_e1, existing->ref_e2};
            const float3 ce[3] = {ce0, ce1, ce2};
            for (int r = 0; r < 3; ++r) {
              for (int c = 0; c < 3; ++c) {
                const float val = re[0][r] * ce[0][c] + re[1][r] * ce[1][c] +
                                  re[2][r] * ce[2][c];
                r_inv[r * 3 + c] = val;
                r_fwd[c * 3 + r] = val; /* R_fwd = R_inv^T (orthonormal rigid rotation). */
              }
            }
            t_inv = existing->ref_o - apply_m3(r_inv, c0);
            t_fwd = c0 - apply_m3(r_fwd, existing->ref_o);
            for (const int k : IndexRange(existing->sample_indices.size())) {
              const float3 mapped = apply_m3(r_inv, pts_pos[existing->sample_indices[k]]) + t_inv;
              if (math::distance_squared(mapped, existing->sample_rest_pos[k]) > 1e-6f) {
                return false;
              }
            }
            return true;
          };

          float rc_fwd[9], rc_inv[9], rp_fwd[9], rp_inv[9];
          float3 tc_fwd(0.0f), tc_inv(0.0f), tp_fwd(0.0f), tp_inv(0.0f);
          if (match_rigid_pose(curr_pos, rc_fwd, tc_fwd, rc_inv, tc_inv) &&
              (!has_prev || match_rigid_pose(prev_pos, rp_fwd, tp_fwd, rp_inv, tp_inv)))
          {
            if (!has_prev) {
              std::memcpy(rp_fwd, rc_fwd, sizeof(rc_fwd));
              tp_fwd = tc_fwd;
            }
            float max_disp2 = 0.0f;
            if (has_prev) {
              for (const int vi : IndexRange(curr_pos.size())) {
                max_disp2 = std::max(max_disp2, math::distance_squared(curr_pos[vi], prev_pos[vi]));
              }
            }
            const bool col_is_static = (col.motion_mode == 1 || max_disp2 < 1e-12f);
            const int32_t cur_col_idx = int32_t(r_cache.metas.size());
            const int32_t tri_offset = int32_t(r_cache.tris.size());
            const int n_valid = int(existing->rest_tris.size());
            r_cache.tris.resize(tri_offset + n_valid);
            const Span<cuda::DeformableCudaColliderTri> rtris = existing->rest_tris;
            threading::parallel_for(IndexRange(n_valid), 512, [&](const IndexRange range) {
              for (const int i : range) {
                const cuda::DeformableCudaColliderTri &src = rtris[i];
                cuda::DeformableCudaColliderTri &dst = r_cache.tris[tri_offset + i];
                dst.p0_curr = apply_rt_cvec(rc_fwd, tc_fwd, src.p0_curr);
                dst.p1_curr = apply_rt_cvec(rc_fwd, tc_fwd, src.p1_curr);
                dst.p2_curr = apply_rt_cvec(rc_fwd, tc_fwd, src.p2_curr);
                dst.n_face = apply_m3_cvec(rc_fwd, src.n_face);
                dst.n_e01 = apply_m3_cvec(rc_fwd, src.n_e01);
                dst.n_e12 = apply_m3_cvec(rc_fwd, src.n_e12);
                dst.n_e20 = apply_m3_cvec(rc_fwd, src.n_e20);
                dst.n_v0 = apply_m3_cvec(rc_fwd, src.n_v0);
                dst.n_v1 = apply_m3_cvec(rc_fwd, src.n_v1);
                dst.n_v2 = apply_m3_cvec(rc_fwd, src.n_v2);
                if (has_prev && !col_is_static) {
                  dst.p0_prev = apply_rt_cvec(rp_fwd, tp_fwd, src.p0_curr);
                  dst.p1_prev = apply_rt_cvec(rp_fwd, tp_fwd, src.p1_curr);
                  dst.p2_prev = apply_rt_cvec(rp_fwd, tp_fwd, src.p2_curr);
                  dst.n_face_prev = apply_m3_cvec(rp_fwd, src.n_face);
                  dst.n_e01_prev = apply_m3_cvec(rp_fwd, src.n_e01);
                  dst.n_e12_prev = apply_m3_cvec(rp_fwd, src.n_e12);
                  dst.n_e20_prev = apply_m3_cvec(rp_fwd, src.n_e20);
                  dst.n_v0_prev = apply_m3_cvec(rp_fwd, src.n_v0);
                  dst.n_v1_prev = apply_m3_cvec(rp_fwd, src.n_v1);
                  dst.n_v2_prev = apply_m3_cvec(rp_fwd, src.n_v2);
                }
                else {
                  dst.p0_prev = dst.p0_curr;
                  dst.p1_prev = dst.p1_curr;
                  dst.p2_prev = dst.p2_curr;
                  dst.n_face_prev = dst.n_face;
                  dst.n_e01_prev = dst.n_e01;
                  dst.n_e12_prev = dst.n_e12;
                  dst.n_e20_prev = dst.n_e20;
                  dst.n_v0_prev = dst.n_v0;
                  dst.n_v1_prev = dst.n_v1;
                  dst.n_v2_prev = dst.n_v2;
                }
                dst.collider_index = cur_col_idx;
              }
            });

            /* Exact bottom-up O(nodes) BVH refit using tight swept triangle AABBs! */
            const int32_t bvh_offset = int32_t(r_cache.bvh_nodes.size());
            const int n_nodes = int(existing->rest_bvh_nodes.size());
            r_cache.bvh_nodes.resize(bvh_offset + n_nodes);
            const Span<cuda::DeformableCudaBvhNode> rnodes = existing->rest_bvh_nodes;
            for (int ni = n_nodes - 1; ni >= 0; --ni) {
              const cuda::DeformableCudaBvhNode &rn = rnodes[ni];
              cuda::DeformableCudaBvhNode &dst = r_cache.bvh_nodes[bvh_offset + ni];
              if (rn.left_or_tri >= 0) {
                const int32_t t0 = tri_offset + rn.left_or_tri;
                const int32_t cnt = rn.right_or_count;
                dst.left_or_tri = t0;
                dst.right_or_count = cnt;
                float3 nmin(1e30f), nmax(-1e30f);
                for (int k = 0; k < cnt; ++k) {
                  const auto &ct = r_cache.tris[t0 + k];
                  const float3 p0c(ct.p0_curr.x, ct.p0_curr.y, ct.p0_curr.z);
                  const float3 p1c(ct.p1_curr.x, ct.p1_curr.y, ct.p1_curr.z);
                  const float3 p2c(ct.p2_curr.x, ct.p2_curr.y, ct.p2_curr.z);
                  const float3 p0p(ct.p0_prev.x, ct.p0_prev.y, ct.p0_prev.z);
                  const float3 p1p(ct.p1_prev.x, ct.p1_prev.y, ct.p1_prev.z);
                  const float3 p2p(ct.p2_prev.x, ct.p2_prev.y, ct.p2_prev.z);
                  nmin = math::min(nmin,
                                   math::min(math::min(p0p, p1p),
                                             math::min(p2p, math::min(p0c, math::min(p1c, p2c)))));
                  nmax = math::max(nmax,
                                   math::max(math::max(p0p, p1p),
                                             math::max(p2p, math::max(p0c, math::max(p1c, p2c)))));
                }
                dst.bmin_x = nmin.x;
                dst.bmin_y = nmin.y;
                dst.bmin_z = nmin.z;
                dst.bmax_x = nmax.x;
                dst.bmax_y = nmax.y;
                dst.bmax_z = nmax.z;
              }
              else {
                const int32_t lc = bvh_offset + (~rn.left_or_tri);
                const int32_t rc = bvh_offset + rn.right_or_count;
                dst.left_or_tri = ~lc;
                dst.right_or_count = rc;
                const auto &ln = r_cache.bvh_nodes[lc];
                const auto &rnn = r_cache.bvh_nodes[rc];
                dst.bmin_x = std::min(ln.bmin_x, rnn.bmin_x);
                dst.bmin_y = std::min(ln.bmin_y, rnn.bmin_y);
                dst.bmin_z = std::min(ln.bmin_z, rnn.bmin_z);
                dst.bmax_x = std::max(ln.bmax_x, rnn.bmax_x);
                dst.bmax_y = std::max(ln.bmax_y, rnn.bmax_y);
                dst.bmax_z = std::max(ln.bmax_z, rnn.bmax_z);
              }
            }

            /* Transform cached sharp/sparse collider points. */
            const int pt_offset = int(r_cache.pts.size());
            const int n_pts = int(existing->rest_pts.size());
            r_cache.pts.resize(pt_offset + n_pts);
            const Span<cuda::DeformableCudaColliderPt> rpts = existing->rest_pts;
            const int is_closed_i = existing->is_closed ? 1 : 0;
            const int is_static_i = col_is_static ? 1 : 0;
            const int double_sided_i = col.double_sided ? 1 : 0;
            for (int pi = 0; pi < n_pts; ++pi) {
              const auto &src = rpts[pi];
              auto &dst = r_cache.pts[pt_offset + pi];
              dst.p_curr = apply_rt_cvec(rc_fwd, tc_fwd, src.p_curr);
              dst.n_curr = apply_m3_cvec(rc_fwd, src.n_curr);
              if (has_prev && !col_is_static) {
                dst.p_prev = apply_rt_cvec(rp_fwd, tp_fwd, src.p_curr);
                dst.n_prev = apply_m3_cvec(rp_fwd, src.n_curr);
              }
              else {
                dst.p_prev = dst.p_curr;
                dst.n_prev = dst.n_curr;
              }
              dst.thickness = col.thickness;
              dst.friction_static = col.friction_static;
              dst.friction_dynamic = col.friction_dynamic;
              dst.collider_index = cur_col_idx;
              dst.is_closed = is_closed_i;
              dst.is_static = is_static_i;
              dst.double_sided = double_sided_i;
            }

            const auto &root_n = r_cache.bvh_nodes[bvh_offset];
            cuda::DeformableCudaColliderMeta meta = {};
            meta.bvh_root = bvh_offset;
            meta.tri_offset = tri_offset;
            meta.tri_count = n_valid;
            meta.is_closed = is_closed_i;
            meta.is_static = is_static_i;
            meta.double_sided = double_sided_i;
            meta.thickness = col.thickness;
            meta.friction_static = col.friction_static;
            meta.friction_dynamic = col.friction_dynamic;
            meta.bounce = col.bounce;
            meta.sticky = col.sticky;
            meta.geom_hash = existing->rest_geom_hash;
            meta.aabb_min = {root_n.bmin_x, root_n.bmin_y, root_n.bmin_z};
            meta.aabb_max = {root_n.bmax_x, root_n.bmax_y, root_n.bmax_z};
            meta.sdf_has_rigid_xform = existing->is_closed ? 1 : 0;
            meta.sdf_motion_pad = col_is_static ? 0.0f : std::sqrt(max_disp2);
            for (int k = 0; k < 9; ++k) {
              meta.sdf_inv_r[k] = rc_inv[k];
            }
            meta.sdf_inv_t[0] = tc_inv.x;
            meta.sdf_inv_t[1] = tc_inv.y;
            meta.sdf_inv_t[2] = tc_inv.z;
            meta.source_collider_index = ci;
            meta.rbd_body_id = -1;
            meta.rbd_com = {0.0f, 0.0f, 0.0f};
            r_cache.metas.append(meta);
            continue;
          }
        }
      }
    }

    const Span<int> cverts = curr_mesh->corner_verts();
    const Span<int3> ctris = curr_mesh->corner_tris();

    /* Weld coincident vertex positions for exact pseudo-normal & closed-manifold check even on
     * split-normal imported meshes. */
    Map<PosKey, int> weld_map;
    weld_map.reserve(curr_mesh->verts_num);
    Vector<int> vert_to_weld(curr_mesh->verts_num);
    int num_welded = 0;
    for (const int vi : IndexRange(curr_mesh->verts_num)) {
      const float3 &p = curr_pos[vi];
      const PosKey pk{int64_t(std::llround(double(p.x) * 10000.0)),
                      int64_t(std::llround(double(p.y) * 10000.0)),
                      int64_t(std::llround(double(p.z) * 10000.0))};
      vert_to_weld[vi] = weld_map.lookup_or_add_cb(pk, [&]() { return num_welded++; });
    }

    struct RawTri {
      int wa, wb, wc;
      int i0, i1, i2;
      float3 nf;
      float3 pnf;
      float a0, a1, a2;
      float pa0, pa1, pa2;
      float3 tbmin;
      float3 tbmax;
      float disp2;
      bool valid = false;
    };

    /* Pass 1 (Multi-Threaded): compute triangle normals, corner angles, and swept AABBs! */
    const int n_ctris = int(ctris.size());
    Array<RawTri> raw_all(n_ctris);
    threading::parallel_for(IndexRange(n_ctris), 512, [&](const IndexRange range) {
      for (const int ti : range) {
        const int3 &ct = ctris[ti];
        const int i0 = cverts[ct[0]];
        const int i1 = cverts[ct[1]];
        const int i2 = cverts[ct[2]];
        const float3 &p0 = curr_pos[i0];
        const float3 &p1 = curr_pos[i1];
        const float3 &p2 = curr_pos[i2];
        const float3 cr = math::cross(p1 - p0, p2 - p0);
        const float area2 = math::length(cr);
        if (area2 < 1e-10f) {
          continue;
        }
        const int wa = vert_to_weld[i0];
        const int wb = vert_to_weld[i1];
        const int wc = vert_to_weld[i2];
        if (wa == wb || wb == wc || wc == wa) {
          continue;
        }
        RawTri rt;
        rt.valid = true;
        rt.wa = wa;
        rt.wb = wb;
        rt.wc = wc;
        rt.i0 = i0;
        rt.i1 = i1;
        rt.i2 = i2;
        rt.nf = cr / area2;
        rt.pnf = has_prev ?
                     safe_normalize(
                         math::cross(prev_pos[i1] - prev_pos[i0], prev_pos[i2] - prev_pos[i0]),
                         rt.nf) :
                     rt.nf;
        const float3 u01 = safe_normalize(p1 - p0, float3(1, 0, 0));
        const float3 u02 = safe_normalize(p2 - p0, float3(0, 1, 0));
        const float3 u12 = safe_normalize(p2 - p1, float3(0, 0, 1));
        rt.a0 = std::acos(std::clamp(math::dot(u01, u02), -1.0f, 1.0f));
        rt.a1 = std::acos(std::clamp(math::dot(-u01, u12), -1.0f, 1.0f));
        rt.a2 = std::acos(std::clamp(math::dot(-u02, -u12), -1.0f, 1.0f));
        if (has_prev) {
          const float3 pu01 = safe_normalize(prev_pos[i1] - prev_pos[i0], u01);
          const float3 pu02 = safe_normalize(prev_pos[i2] - prev_pos[i0], u02);
          const float3 pu12 = safe_normalize(prev_pos[i2] - prev_pos[i1], u12);
          rt.pa0 = std::acos(std::clamp(math::dot(pu01, pu02), -1.0f, 1.0f));
          rt.pa1 = std::acos(std::clamp(math::dot(-pu01, pu12), -1.0f, 1.0f));
          rt.pa2 = std::acos(std::clamp(math::dot(-pu02, -pu12), -1.0f, 1.0f));
        }
        else {
          rt.pa0 = rt.a0;
          rt.pa1 = rt.a1;
          rt.pa2 = rt.a2;
        }
        rt.tbmin = math::min(math::min(prev_pos[i0], prev_pos[i1]),
                             math::min(prev_pos[i2], math::min(p0, math::min(p1, p2))));
        rt.tbmax = math::max(math::max(prev_pos[i0], prev_pos[i1]),
                             math::max(prev_pos[i2], math::max(p0, math::max(p1, p2))));
        rt.disp2 = has_prev ? std::max({math::distance_squared(p0, prev_pos[i0]),
                                        math::distance_squared(p1, prev_pos[i1]),
                                        math::distance_squared(p2, prev_pos[i2])}) :
                              0.0f;
        raw_all[ti] = rt;
      }
    });

    Vector<float3> vert_norm_accum(num_welded, float3(0.0f));
    Vector<float> vert_angle_sum(num_welded, 0.0f);
    Vector<float3> prev_vert_norm_accum(num_welded, float3(0.0f));
    Map<int64_t, EdgeInfo> edge_map;
    edge_map.reserve(n_ctris * 2);
    Map<int64_t, float3> prev_edge_norm_map;
    if (has_prev) {
      prev_edge_norm_map.reserve(n_ctris * 2);
    }
    auto edge_key = [](const int a, const int b) -> int64_t {
      const int lo = std::min(a, b);
      const int hi = std::max(a, b);
      return (int64_t(lo) << 32) | uint32_t(hi);
    };

    const int32_t tri_offset = int32_t(r_cache.tris.size());
    float3 bmin(1e30f), bmax(-1e30f);
    float max_disp2 = 0.0f;
    Vector<int> valid_raw_indices;
    valid_raw_indices.reserve(n_ctris);

    for (const int ti : IndexRange(n_ctris)) {
      const RawTri &rt = raw_all[ti];
      if (!rt.valid) {
        continue;
      }
      valid_raw_indices.append(ti);
      vert_norm_accum[rt.wa] += rt.nf * rt.a0;
      vert_norm_accum[rt.wb] += rt.nf * rt.a1;
      vert_norm_accum[rt.wc] += rt.nf * rt.a2;
      vert_angle_sum[rt.wa] += rt.a0;
      vert_angle_sum[rt.wb] += rt.a1;
      vert_angle_sum[rt.wc] += rt.a2;
      if (has_prev) {
        prev_vert_norm_accum[rt.wa] += rt.pnf * rt.pa0;
        prev_vert_norm_accum[rt.wb] += rt.pnf * rt.pa1;
        prev_vert_norm_accum[rt.wc] += rt.pnf * rt.pa2;
      }
      const int pairs[3][2] = {{rt.wa, rt.wb}, {rt.wb, rt.wc}, {rt.wc, rt.wa}};
      for (int k = 0; k < 3; ++k) {
        const int ea = pairs[k][0];
        const int eb = pairs[k][1];
        const int64_t ek = edge_key(ea, eb);
        EdgeInfo &ei = edge_map.lookup_or_add_default(ek);
        ei.normal_sum += rt.nf;
        ei.count++;
        ei.dir_balance += (ea < eb) ? 1 : -1;
        if (has_prev) {
          prev_edge_norm_map.lookup_or_add_default(ek) += rt.pnf;
        }
      }
      bmin = math::min(bmin, rt.tbmin);
      bmax = math::max(bmax, rt.tbmax);
      max_disp2 = std::max(max_disp2, rt.disp2);
    }

    const int n_valid = int(valid_raw_indices.size());
    if (n_valid == 0) {
      continue;
    }

    /* Closed orientable 2-manifold check: every undirected edge has exactly 2 opposite faces. */
    bool is_closed = (n_valid >= 4);
    if (is_closed) {
      for (const EdgeInfo &ei : edge_map.values()) {
        if (ei.count != 2 || ei.dir_balance != 0) {
          is_closed = false;
          break;
        }
      }
    }

    /* Pass 2 (Multi-Threaded): build compact 40B BvhBuildItems & 244B DeformableCudaColliderTris. */
    const int32_t cur_col_idx = int32_t(r_cache.metas.size());
    Array<cuda::DeformableCudaColliderTri> unsorted_tris(n_valid);
    Array<BvhBuildItem> bvh_items(n_valid);
    threading::parallel_for(IndexRange(n_valid), 512, [&](const IndexRange range) {
      for (const int vi_t : range) {
        const RawTri &rt = raw_all[valid_raw_indices[vi_t]];
        cuda::DeformableCudaColliderTri ct = {};
        ct.p0_prev = to_cvec3(prev_pos[rt.i0]);
        ct.p1_prev = to_cvec3(prev_pos[rt.i1]);
        ct.p2_prev = to_cvec3(prev_pos[rt.i2]);
        ct.p0_curr = to_cvec3(curr_pos[rt.i0]);
        ct.p1_curr = to_cvec3(curr_pos[rt.i1]);
        ct.p2_curr = to_cvec3(curr_pos[rt.i2]);
        ct.n_face = to_cvec3(rt.nf);
        ct.n_face_prev = to_cvec3(rt.pnf);
        const float3 ne01 = safe_normalize(edge_map.lookup(edge_key(rt.wa, rt.wb)).normal_sum,
                                           rt.nf);
        const float3 ne12 = safe_normalize(edge_map.lookup(edge_key(rt.wb, rt.wc)).normal_sum,
                                           rt.nf);
        const float3 ne20 = safe_normalize(edge_map.lookup(edge_key(rt.wc, rt.wa)).normal_sum,
                                           rt.nf);
        const float3 nv0 = safe_normalize(vert_norm_accum[rt.wa], rt.nf);
        const float3 nv1 = safe_normalize(vert_norm_accum[rt.wb], rt.nf);
        const float3 nv2 = safe_normalize(vert_norm_accum[rt.wc], rt.nf);
        ct.n_e01 = to_cvec3(ne01);
        ct.n_e12 = to_cvec3(ne12);
        ct.n_e20 = to_cvec3(ne20);
        ct.n_v0 = to_cvec3(nv0);
        ct.n_v1 = to_cvec3(nv1);
        ct.n_v2 = to_cvec3(nv2);
        if (has_prev) {
          ct.n_e01_prev = to_cvec3(safe_normalize(
              prev_edge_norm_map.lookup_default(edge_key(rt.wa, rt.wb), rt.pnf), ne01));
          ct.n_e12_prev = to_cvec3(safe_normalize(
              prev_edge_norm_map.lookup_default(edge_key(rt.wb, rt.wc), rt.pnf), ne12));
          ct.n_e20_prev = to_cvec3(safe_normalize(
              prev_edge_norm_map.lookup_default(edge_key(rt.wc, rt.wa), rt.pnf), ne20));
          ct.n_v0_prev = to_cvec3(safe_normalize(prev_vert_norm_accum[rt.wa], nv0));
          ct.n_v1_prev = to_cvec3(safe_normalize(prev_vert_norm_accum[rt.wb], nv1));
          ct.n_v2_prev = to_cvec3(safe_normalize(prev_vert_norm_accum[rt.wc], nv2));
        }
        else {
          ct.n_e01_prev = ct.n_e01;
          ct.n_e12_prev = ct.n_e12;
          ct.n_e20_prev = ct.n_e20;
          ct.n_v0_prev = ct.n_v0;
          ct.n_v1_prev = ct.n_v1;
          ct.n_v2_prev = ct.n_v2;
        }
        ct.collider_index = cur_col_idx;
        unsorted_tris[vi_t] = ct;

        BvhBuildItem bi;
        bi.cen = (curr_pos[rt.i0] + curr_pos[rt.i1] + curr_pos[rt.i2]) * (1.0f / 3.0f);
        bi.bmin = rt.tbmin;
        bi.bmax = rt.tbmax;
        bi.tri_idx = vi_t;
        bvh_items[vi_t] = bi;
      }
    });

    /* Partition compact 40B items instead of 244B tris, then permute tris in parallel! */
    const int32_t bvh_offset = int32_t(r_cache.bvh_nodes.size());
    const int32_t bvh_root = build_bvh_indexed_recursive(
        r_cache.bvh_nodes, bvh_items, tri_offset, 0, n_valid);
    const int32_t bvh_count = int32_t(r_cache.bvh_nodes.size()) - bvh_offset;
    r_cache.tris.resize(tri_offset + n_valid);
    threading::parallel_for(IndexRange(n_valid), 1024, [&](const IndexRange range) {
      for (const int i : range) {
        r_cache.tris[tri_offset + i] = unsorted_tris[bvh_items[i].tri_idx];
      }
    });

    const int32_t tri_end = tri_offset + n_valid;
    const bool col_is_static = (col.motion_mode == 1 || max_disp2 < 1e-12f);

    /* Per-collider geometry hash for zero-cost static & rigid-animated 3D SDF caching! */
    uint64_t ghash = 14695981039346656037ULL;
    auto gmix = [&](const uint64_t v) {
      ghash ^= v;
      ghash *= 1099511628211ULL;
    };
    gmix(uint64_t(curr_mesh->verts_num));
    gmix(uint64_t(n_valid));
    gmix(uint64_t(is_closed ? 1 : 0));
    {
      uint32_t ut;
      std::memcpy(&ut, &col.thickness, 4);
      gmix(uint64_t(ut));
    }
    const int hstride = (curr_pos.size() <= 4096) ? 1 : std::max(1, int(curr_pos.size()) / 512);
    for (int i = 0; i < int(curr_pos.size()); i += hstride) {
      uint32_t ux, uy, uz;
      std::memcpy(&ux, &curr_pos[i].x, 4);
      std::memcpy(&uy, &curr_pos[i].y, 4);
      std::memcpy(&uz, &curr_pos[i].z, 4);
      gmix(uint64_t(ux) | (uint64_t(uy) << 32));
      gmix(uint64_t(uz));
    }

    /* Rigid-motion detection for animated colliders:
     * Maps current world points back to Frame-1 rest space so the GPU 96^3 3D SDF is built ONCE
     * and reused at 0.00ms across all subsequent frames with 100% exact distance bounds! */
    int32_t sdf_has_rigid = 0;
    float sdf_motion_pad = col_is_static ? 0.0f : std::sqrt(max_disp2);
    float sdf_inv_r[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    float sdf_inv_t[3] = {0.0f, 0.0f, 0.0f};
    uint64_t effective_sdf_hash = ghash;

    /* Prepare new RigidColliderRef anchor on first appearance (or thickness change) so
     * subsequent frames hit the O(N) rigid fast-path at the top of build_collider_cache! */
    bool record_new_rigid_ref = false;
    if (curr_mesh->verts_num >= 3) {
      auto existing_it = r_cache.rigid_refs.find(ref_key);
      if (existing_it == r_cache.rigid_refs.end() ||
          std::fabs(existing_it->second.rest_thickness - col.thickness) > 1e-7f)
      {
        record_new_rigid_ref = true;
        if (!col_is_static && is_closed) {
          /* Identity rigid xform on Frame 1 ensures GPU caches the 96^3 rest SDF immediately! */
          sdf_has_rigid = 1;
          sdf_motion_pad = std::sqrt(max_disp2);
        }
      }
    }

    /* Emit sharp/boundary welded collider vertices + sharp ridge midpoints with exact outward
     * pseudo-normals so sharp dragon horns, blades, and corners NEVER poke through cloth triangle
     * interiors, while smooth UV spheres skip redundant interior points (cutting 8k pts -> ~48)! */
    Vector<int> weld_rep_vert(num_welded, -1);
    for (const int vi : IndexRange(curr_mesh->verts_num)) {
      const int w = vert_to_weld[vi];
      if (weld_rep_vert[w] < 0) {
        weld_rep_vert[w] = vi;
      }
    }
    Array<uint8_t> has_sharp_edge_weld(num_welded, 0);
    for (const auto &eitem : edge_map.items()) {
      const int wa = int(eitem.key >> 32);
      const int wb = int(eitem.key & 0xffffffffULL);
      /* Open/non-manifold edge OR dihedral crease > ~25 deg (|n1 + n2|^2 = 4*cos^2(theta/2) < 3.81). */
      const bool edge_is_sharp = (eitem.value.count != 2 || eitem.value.dir_balance != 0 ||
                                  math::length_squared(eitem.value.normal_sum) < 3.81f);
      if (edge_is_sharp) {
        if (wa >= 0 && wa < num_welded) {
          has_sharp_edge_weld[wa] = 1;
        }
        if (wb >= 0 && wb < num_welded) {
          has_sharp_edge_weld[wb] = 1;
        }
      }
    }
    const bool filter_sharp = (num_welded > 64);
    const int pts_before_col = int(r_cache.pts.size());
    r_cache.pts.reserve(r_cache.pts.size() + (filter_sharp ? std::max(num_welded / 8, 64) : num_welded));
    auto append_welded_pt = [&](const int w) {
      const int vi = weld_rep_vert[w];
      if (vi < 0) {
        return;
      }
      const float3 nv = safe_normalize(vert_norm_accum[w], float3(0.0f, 0.0f, 1.0f));
      const float3 pnv = has_prev ? safe_normalize(prev_vert_norm_accum[w], nv) : nv;
      cuda::DeformableCudaColliderPt cpt = {};
      cpt.p_prev = to_cvec3(prev_pos[vi]);
      cpt.p_curr = to_cvec3(curr_pos[vi]);
      cpt.n_prev = to_cvec3(pnv);
      cpt.n_curr = to_cvec3(nv);
      cpt.thickness = col.thickness;
      cpt.friction_static = col.friction_static;
      cpt.friction_dynamic = col.friction_dynamic;
      cpt.collider_index = cur_col_idx;
      cpt.is_closed = is_closed ? 1 : 0;
      cpt.is_static = col_is_static ? 1 : 0;
      cpt.double_sided = col.double_sided ? 1 : 0;
      r_cache.pts.append(cpt);
    };
    for (int w = 0; w < num_welded; ++w) {
      if (weld_rep_vert[w] < 0) {
        continue;
      }
      if (filter_sharp && has_sharp_edge_weld[w] == 0 && vert_angle_sum[w] > 1e-5f) {
        const float flatness = math::length(vert_norm_accum[w]) / vert_angle_sum[w];
        if (flatness > 0.985f) {
          continue;
        }
      }
      append_welded_pt(w);
    }

    /* Emit edge midpoints on sharp ridges, open borders, or very coarse bars (>0.25m) so coarse
     * collider boxes/bars never pierce cloth triangles without bloating smooth sphere point clouds. */
    for (const auto &eitem : edge_map.items()) {
      const int wa = int(eitem.key >> 32);
      const int wb = int(eitem.key & 0xffffffffULL);
      const int va = (wa >= 0 && wa < num_welded) ? weld_rep_vert[wa] : -1;
      const int vb = (wb >= 0 && wb < num_welded) ? weld_rep_vert[wb] : -1;
      if (va < 0 || vb < 0) {
        continue;
      }
      const float elen = math::distance(curr_pos[va], curr_pos[vb]);
      const bool edge_is_sharp = (eitem.value.count != 2 || eitem.value.dir_balance != 0 ||
                                  math::length_squared(eitem.value.normal_sum) < 3.81f);
      if ((edge_is_sharp && elen > 0.025f) || elen > 0.25f) {
        const float3 en = safe_normalize(eitem.value.normal_sum, float3(0.0f, 0.0f, 1.0f));
        const float3 pen = has_prev ?
                               safe_normalize(prev_edge_norm_map.lookup_default(eitem.key, en), en) :
                               en;
        const int subdivs = std::clamp(int(elen / (edge_is_sharp ? 0.025f : 0.10f)), 1, 6);
        for (int s = 1; s < subdivs; ++s) {
          const float t = float(s) / float(subdivs);
          cuda::DeformableCudaColliderPt cpt = {};
          cpt.p_prev = to_cvec3(math::interpolate(prev_pos[va], prev_pos[vb], t));
          cpt.p_curr = to_cvec3(math::interpolate(curr_pos[va], curr_pos[vb], t));
          cpt.n_prev = to_cvec3(pen);
          cpt.n_curr = to_cvec3(en);
          cpt.thickness = col.thickness;
          cpt.friction_static = col.friction_static;
          cpt.friction_dynamic = col.friction_dynamic;
          cpt.collider_index = cur_col_idx;
          cpt.is_closed = is_closed ? 1 : 0;
          cpt.is_static = col_is_static ? 1 : 0;
          cpt.double_sided = col.double_sided ? 1 : 0;
          r_cache.pts.append(cpt);
        }
      }
    }
    /* Sparse 48-point safety sample on purely smooth colliders (e.g. small smooth ball hitting a
     * giant single-triangle cloth trampoline) — fits in 1 GPU warp with negligible cost. */
    if (filter_sharp && (int(r_cache.pts.size()) - pts_before_col) < 32 && num_welded > 0) {
      const int sstride = std::max(1, num_welded / 48);
      for (int w = 0; w < num_welded; w += sstride) {
        append_welded_pt(w);
      }
    }

    if (record_new_rigid_ref) {
      const float3 cen = 0.5f * (bmin + bmax);
      int i0 = 0, i1 = 0, i2 = 0;
      float best_d2 = -1.0f;
      const int step = std::max(1, curr_mesh->verts_num / 256);
      for (int vi = 0; vi < curr_mesh->verts_num; vi += step) {
        const float d2 = math::distance_squared(curr_pos[vi], cen);
        if (d2 > best_d2) {
          best_d2 = d2;
          i0 = vi;
        }
      }
      best_d2 = -1.0f;
      for (int vi = 0; vi < curr_mesh->verts_num; vi += step) {
        const float d2 = math::distance_squared(curr_pos[vi], curr_pos[i0]);
        if (d2 > best_d2) {
          best_d2 = d2;
          i1 = vi;
        }
      }
      const float3 e0_try = safe_normalize(curr_pos[i1] - curr_pos[i0], float3(1, 0, 0));
      best_d2 = -1.0f;
      for (int vi = 0; vi < curr_mesh->verts_num; vi += step) {
        const float3 d = curr_pos[vi] - curr_pos[i0];
        const float3 perp = d - e0_try * math::dot(d, e0_try);
        const float d2 = math::dot(perp, perp);
        if (d2 > best_d2) {
          best_d2 = d2;
          i2 = vi;
        }
      }
      RigidColliderRef nref;
      nref.verts_num = curr_mesh->verts_num;
      nref.faces_num = curr_mesh->faces_num;
      nref.corners_num = curr_mesh->corners_num;
      nref.rest_geom_hash = ghash;
      nref.is_closed = is_closed;
      nref.rest_thickness = col.thickness;
      nref.ref_v[0] = i0;
      nref.ref_v[1] = i1;
      nref.ref_v[2] = i2;
      nref.ref_o = curr_pos[i0];
      if (compute_rigid_frame_from_3pts(curr_pos[i0],
                                        curr_pos[i1],
                                        curr_pos[i2],
                                        nref.ref_e0,
                                        nref.ref_e1,
                                        nref.ref_e2,
                                        nref.ref_l01,
                                        nref.ref_l02))
      {
        const int sstride = std::max(1, curr_mesh->verts_num / 64);
        for (int vi = 0; vi < curr_mesh->verts_num; vi += sstride) {
          nref.sample_indices.push_back(vi);
          nref.sample_rest_pos.push_back(curr_pos[vi]);
        }
        nref.rest_tris.assign(r_cache.tris.begin() + tri_offset,
                              r_cache.tris.begin() + tri_offset + n_valid);
        nref.rest_bvh_nodes.resize(size_t(bvh_count));
        for (int ni = 0; ni < bvh_count; ++ni) {
          cuda::DeformableCudaBvhNode bn = r_cache.bvh_nodes[bvh_offset + ni];
          if (bn.left_or_tri >= 0) {
            bn.left_or_tri -= tri_offset;
          }
          else {
            bn.left_or_tri = ~((~bn.left_or_tri) - bvh_offset);
            bn.right_or_count -= bvh_offset;
          }
          nref.rest_bvh_nodes[size_t(ni)] = bn;
        }
        const int pts_col_count = int(r_cache.pts.size()) - pts_before_col;
        nref.rest_pts.assign(r_cache.pts.begin() + pts_before_col,
                             r_cache.pts.begin() + pts_before_col + pts_col_count);
        nref.has_rest_cache = true;
        r_cache.rigid_refs[ref_key] = std::move(nref);
      }
    }

    cuda::DeformableCudaColliderMeta meta = {};
    meta.bvh_root = bvh_root;
    meta.tri_offset = tri_offset;
    meta.tri_count = tri_end - tri_offset;
    meta.is_closed = is_closed ? 1 : 0;
    meta.is_static = col_is_static ? 1 : 0;
    meta.double_sided = col.double_sided ? 1 : 0;
    meta.thickness = col.thickness;
    meta.friction_static = col.friction_static;
    meta.friction_dynamic = col.friction_dynamic;
    meta.bounce = col.bounce;
    meta.sticky = col.sticky;
    meta.geom_hash = effective_sdf_hash;
    meta.aabb_min = to_cvec3(bmin);
    meta.aabb_max = to_cvec3(bmax);
    meta.sdf_has_rigid_xform = sdf_has_rigid;
    meta.sdf_motion_pad = sdf_motion_pad;
    for (int k = 0; k < 9; ++k) {
      meta.sdf_inv_r[k] = sdf_inv_r[k];
    }
    meta.sdf_inv_t[0] = sdf_inv_t[0];
    meta.sdf_inv_t[1] = sdf_inv_t[1];
    meta.sdf_inv_t[2] = sdf_inv_t[2];
    meta.source_collider_index = ci;
    meta.rbd_body_id = -1;
    meta.rbd_com = {0.0f, 0.0f, 0.0f};
    r_cache.metas.append(meta);
  }
}

static void extract_collider_triangles_for_ipc(const Span<DeformableColliderDesc> colliders,
                                               Vector<ColliderTriangle> &r_tris)
{
  r_tris.clear();
  for (const DeformableColliderDesc &col : colliders) {
    if (!col.enable) {
      continue;
    }
    const Mesh *curr_mesh = col.geometry.get_mesh();
    if (!curr_mesh || curr_mesh->faces_num == 0) {
      continue;
    }
    const Mesh *prev_mesh = (col.motion_mode != 1) ? col.previous_geometry.get_mesh() : nullptr;
    const bool has_prev = prev_mesh && prev_mesh->verts_num == curr_mesh->verts_num;
    const Span<float3> curr_pos = curr_mesh->vert_positions();
    const Span<float3> prev_pos = has_prev ? prev_mesh->vert_positions() : curr_pos;
    const Span<int> cverts = curr_mesh->corner_verts();
    const Span<int3> ctris = curr_mesh->corner_tris();
    for (const int3 &ct : ctris) {
      ColliderTriangle tri;
      const int i0 = cverts[ct[0]];
      const int i1 = cverts[ct[1]];
      const int i2 = cverts[ct[2]];
      tri.p0_curr = curr_pos[i0];
      tri.p1_curr = curr_pos[i1];
      tri.p2_curr = curr_pos[i2];
      tri.p0_prev = prev_pos[i0];
      tri.p1_prev = prev_pos[i1];
      tri.p2_prev = prev_pos[i2];
      tri.thickness = col.thickness;
      tri.friction_static = col.friction_static;
      tri.friction_dynamic = col.friction_dynamic;
      tri.bounce = col.bounce;
      tri.sticky = col.sticky;
      tri.double_sided = col.double_sided;
      r_tris.append(tri);
    }
  }
}

/* -------------------------------------------------------------------- */
/** Host BVH Helper (for CPU Fallback & Initial Closed-Shell Sides) */

static float3 host_closest_point_tri_feat(const float3 &p,
                                          const float3 &a,
                                          const float3 &b,
                                          const float3 &c,
                                          float3 &r_bary,
                                          int &r_feat)
{
  const float3 ab = b - a;
  const float3 ac = c - a;
  const float3 ap = p - a;
  const float d1 = math::dot(ab, ap);
  const float d2 = math::dot(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) {
    r_bary = float3(1.0f, 0.0f, 0.0f);
    r_feat = 0;
    return a;
  }
  const float3 bp = p - b;
  const float d3 = math::dot(ab, bp);
  const float d4 = math::dot(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) {
    r_bary = float3(0.0f, 1.0f, 0.0f);
    r_feat = 1;
    return b;
  }
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / std::max(d1 - d3, 1e-12f);
    r_bary = float3(1.0f - v, v, 0.0f);
    r_feat = 3;
    return a + ab * v;
  }
  const float3 cp = p - c;
  const float d5 = math::dot(ab, cp);
  const float d6 = math::dot(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) {
    r_bary = float3(0.0f, 0.0f, 1.0f);
    r_feat = 2;
    return c;
  }
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / std::max(d2 - d6, 1e-12f);
    r_bary = float3(1.0f - w, 0.0f, w);
    r_feat = 5;
    return a + ac * w;
  }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / std::max((d4 - d3) + (d5 - d6), 1e-12f);
    r_bary = float3(0.0f, 1.0f - w, w);
    r_feat = 4;
    return b + (c - b) * w;
  }
  const float denom = 1.0f / std::max(va + vb + vc, 1e-12f);
  const float v = vb * denom;
  const float w = vc * denom;
  r_bary = float3(1.0f - v - w, v, w);
  r_feat = 6;
  return a + ab * v + ac * w;
}

static int host_bvh_closest_tri(const float3 &p,
                                const float substep_t,
                                const float max_dist2,
                                const cuda::DeformableCudaColliderMeta &meta,
                                const Span<cuda::DeformableCudaBvhNode> nodes,
                                const Span<cuda::DeformableCudaColliderTri> tris,
                                float3 &r_cp,
                                float3 &r_pn,
                                float &r_dist2)
{
  if (meta.bvh_root < 0) {
    return -1;
  }
  int stack[32];
  int sp = 0;
  stack[sp++] = meta.bvh_root;
  float best_d2 = max_dist2;
  int best_tri = -1;
  float3 best_cp = p;
  float3 best_pn(0.0f, 0.0f, 1.0f);

  auto box_d2 = [](const float3 &q, const cuda::DeformableCudaBvhNode &n) {
    const float dx = std::max({n.bmin_x - q.x, 0.0f, q.x - n.bmax_x});
    const float dy = std::max({n.bmin_y - q.y, 0.0f, q.y - n.bmax_y});
    const float dz = std::max({n.bmin_z - q.z, 0.0f, q.z - n.bmax_z});
    return dx * dx + dy * dy + dz * dz;
  };

  while (sp > 0) {
    const auto &node = nodes[stack[--sp]];
    if (box_d2(p, node) > best_d2) {
      continue;
    }
    if (node.left_or_tri >= 0) {
      for (int ti = node.left_or_tri; ti < node.left_or_tri + node.right_or_count; ++ti) {
        const auto &ct = tris[ti];
        const float3 a = meta.is_static ? to_f3(ct.p0_curr) :
                                          math::interpolate(to_f3(ct.p0_prev), to_f3(ct.p0_curr), substep_t);
        const float3 b = meta.is_static ? to_f3(ct.p1_curr) :
                                          math::interpolate(to_f3(ct.p1_prev), to_f3(ct.p1_curr), substep_t);
        const float3 c = meta.is_static ? to_f3(ct.p2_curr) :
                                          math::interpolate(to_f3(ct.p2_prev), to_f3(ct.p2_curr), substep_t);
        float3 bary;
        int feat = 6;
        const float3 cp = host_closest_point_tri_feat(p, a, b, c, bary, feat);
        const float d2 = math::distance_squared(p, cp);
        if (d2 < best_d2) {
          best_d2 = d2;
          best_tri = ti;
          best_cp = cp;
          switch (feat) {
            case 0: best_pn = to_f3(ct.n_v0); break;
            case 1: best_pn = to_f3(ct.n_v1); break;
            case 2: best_pn = to_f3(ct.n_v2); break;
            case 3: best_pn = to_f3(ct.n_e01); break;
            case 4: best_pn = to_f3(ct.n_e12); break;
            case 5: best_pn = to_f3(ct.n_e20); break;
            default:
              best_pn = meta.is_static ? to_f3(ct.n_face) :
                                         safe_normalize(math::cross(b - a, c - a), to_f3(ct.n_face));
              break;
          }
        }
      }
    }
    else {
      const int left = ~node.left_or_tri;
      const int right = node.right_or_count;
      const float dl = box_d2(p, nodes[left]);
      const float dr = box_d2(p, nodes[right]);
      if (dl <= dr) {
        if (dr <= best_d2 && sp < 32) {
          stack[sp++] = right;
        }
        if (dl <= best_d2 && sp < 32) {
          stack[sp++] = left;
        }
      }
      else {
        if (dl <= best_d2 && sp < 32) {
          stack[sp++] = left;
        }
        if (dr <= best_d2 && sp < 32) {
          stack[sp++] = right;
        }
      }
    }
  }
  r_cp = best_cp;
  r_pn = best_pn;
  r_dist2 = best_d2;
  return best_tri;
}

static void init_host_collider_sides(UnifiedDeformableState &st, const HostColliderCache &cols)
{
  const int n = int(st.pos.size());
  st.collider_inside_mask.reinitialize(n);
  st.collider_inside_mask.fill(0u);
  const int limit = std::min(int(cols.metas.size()), 32);
  if (limit == 0) {
    return;
  }
  threading::parallel_for(IndexRange(n), 256, [&](const IndexRange r) {
    for (const int vi : r) {
      const float3 p = st.pos[vi];
      uint32_t mask = 0u;
      for (int k = 0; k < limit; ++k) {
        const auto &m = cols.metas[k];
        if (!m.is_closed) {
          continue;
        }
        if (p.x < m.aabb_min.x || p.x > m.aabb_max.x || p.y < m.aabb_min.y ||
            p.y > m.aabb_max.y || p.z < m.aabb_min.z || p.z > m.aabb_max.z)
        {
          continue;
        }
        float3 cp, pn;
        float d2 = 1e30f;
        if (host_bvh_closest_tri(p, 1.0f, 1e30f, m, cols.bvh_nodes, cols.tris, cp, pn, d2) >= 0) {
          const float dist = std::sqrt(std::max(d2, 0.0f));
          const float sd = (math::dot(p - cp, pn) >= 0.0f) ? dist : -dist;
          if (sd < -(m.thickness + 0.003f)) {
            mask |= (1u << uint32_t(k));
          }
        }
      }
      st.collider_inside_mask[vi] = mask;
    }
  });
}

/* -------------------------------------------------------------------- */
/** Unified Scene Assembly (with HCP Non-Overlapping Grain Packing) */

static void build_xpbd_constraints_and_coloring(UnifiedDeformableState &st);

static void clear_unified_state(UnifiedDeformableState &st)
{
  /* Particle SoA reset. */
  st.bodies.clear();
  st.pos.clear();
  st.prev_pos.clear();
  st.plast_pos.clear();
  st.rest_pos.clear();
  st.vel.clear();
  st.prev_vel.clear();
  st.vlast_vel.clear();
  st.fallback_flag.clear();
  st.inv_mass.clear();
  st.rest_inv_mass.clear();
  st.radius.clear();
  st.rest_edge_len.clear();
  st.damping.clear();
  st.friction_static.clear();
  st.friction_dynamic.clear();
  st.cohesion.clear();
  st.grain_kr.clear();
  st.grain_wr.clear();
  st.grain_ka.clear();
  st.grain_shock_scale.clear();
  st.body_id.clear();
  st.island_id.clear();
  st.collision_group.clear();
  st.self_collide_flag.clear();
  st.is_grain_flag.clear();
  st.split_count.clear();
  st.collider_inside_mask.clear();
  st.stress.clear();
  st.strain.clear();
  st.torn_flag.clear();
  st.xpbd_substep_counter = 0;

  st.cloth_tris.clear();
  st.hinges.clear();
  st.tets.clear();
  st.balloons.clear();
  st.shape_matches.clear();
  st.hair_segs.clear();
  st.constraints.clear();
  st.active_constraint_keys.clear();
  st.xpbd_edges.clear();
  st.xpbd_edge_color_offsets.clear();
  st.xpbd_bends.clear();
  st.xpbd_bend_color_offsets.clear();
  st.xpbd_tets.clear();
  st.xpbd_tet_color_offsets.clear();
  st.xpbd_cons_color_offsets.clear();
  st.xpbd_cons_color_indices.clear();
}

static void append_body_to_state(UnifiedDeformableState &st, const DeformableBodyDesc &b)
{
  const int bi = int(st.bodies.size());
  auto push_particle = [&](const float3 &p,
                           const float3 &v,
                           const float inv_m,
                           const float rad,
                           const DeformableBodyDesc &bd,
                           const int b_idx,
                           const bool is_grain) -> int {
    const int idx = int(st.pos.size());
    st.pos.append(p);
    st.prev_pos.append(p);
    st.plast_pos.append(p);
    st.rest_pos.append(p);
    st.vel.append(v);
    st.prev_vel.append(v);
    st.vlast_vel.append(v);
    st.fallback_flag.append(1);
    st.inv_mass.append(inv_m);
    st.rest_inv_mass.append(inv_m);
    st.radius.append(rad);
    st.rest_edge_len.append(0.0f);
    st.damping.append(bd.damping);
    st.friction_static.append(bd.friction_static);
    st.friction_dynamic.append(bd.friction_dynamic);
    st.cohesion.append(is_grain ? bd.grain_cohesion : 0.0f);
    st.grain_kr.append(is_grain ? bd.grain_repulsion_stiffness : 10000.0f);
    st.grain_wr.append(is_grain ? bd.grain_repulsion_weight : 1.0f);
    st.grain_ka.append(is_grain ? bd.grain_attraction_stiffness : 10.0f);
    st.grain_shock_scale.append(
        (is_grain && bd.grain_mass_shock) ? bd.grain_mass_shock_power : 0.0f);
    st.body_id.append(b_idx);
    st.island_id.append(idx);
    st.collision_group.append(bd.collision_group);
    st.self_collide_flag.append(bd.self_collision ? 1 : 0);
    st.is_grain_flag.append(is_grain ? 1 : 0);
    st.split_count.append(0);
    st.collider_inside_mask.append(0u);
    st.stress.append(0.0f);
    st.strain.append(0.0f);
    st.torn_flag.append(0);
    return idx;
  };

  {
    BodySlice slice;
    slice.body_key = b.body_key;
    slice.tag = b.tag;
    slice.kind = b.kind;
    slice.vert_offset = int(st.pos.size());
    slice.tri_offset = int(st.cloth_tris.size());
    slice.tet_offset = int(st.tets.size());
    slice.rod_offset = int(st.hair_segs.size());
    slice.template_geo = b.geometry;
    slice.density = std::max(b.density, 1e-4f);
    slice.stretch_stiffness = b.stretch_stiffness;
    slice.compress_stiffness = b.compress_stiffness;
    slice.stretch_damping = b.stretch_damping;
    slice.bend_stiffness = b.bend_stiffness;
    slice.bend_damping = b.bend_damping;
    slice.rest_length_scale = b.rest_length_scale;
    slice.softbody_mode = b.softbody_mode;
    slice.fiber_contraction = b.fiber_contraction;
    slice.softbody_stiffness = b.softbody_stiffness;
    slice.preserve_volume = b.preserve_volume;
    slice.enable_plasticity = b.enable_plasticity;
    slice.plastic_yield = b.plastic_yield;
    slice.plastic_rate = b.plastic_rate;
    slice.plastic_hardening = b.plastic_hardening;
    slice.enable_tearing = b.enable_tearing;
    slice.tear_threshold = b.tear_threshold;

    if (b.kind == DeformableBodyKind::Cloth || b.kind == DeformableBodyKind::Balloon) {
      const Mesh *mesh = b.geometry.get_mesh();
      if (mesh && mesh->verts_num > 0) {
        const Span<float3> mpos = mesh->vert_positions();
        const Span<int> corner_verts = mesh->corner_verts();
        const Span<int3> corner_tris = mesh->corner_tris();
        const auto pin_attr = mesh->attributes().lookup<bool>("pin", bke::AttrDomain::Point);
        const VArraySpan<bool> pin_span = pin_attr ? VArraySpan<bool>(pin_attr.varray) :
                                                     VArraySpan<bool>();
        const auto dens_attr = mesh->attributes().lookup<float>("vellum_density",
                                                                bke::AttrDomain::Point);
        const VArraySpan<float> dens_span = dens_attr ? VArraySpan<float>(dens_attr.varray) :
                                                        VArraySpan<float>();
        const auto thick_attr = mesh->attributes().lookup<float>("vellum_thickness",
                                                                 bke::AttrDomain::Point);
        const VArraySpan<float> thick_span = thick_attr ? VArraySpan<float>(thick_attr.varray) :
                                                          VArraySpan<float>();
        const auto damp_attr = mesh->attributes().lookup<float>("vellum_damping",
                                                                bke::AttrDomain::Point);
        const VArraySpan<float> damp_span = damp_attr ? VArraySpan<float>(damp_attr.varray) :
                                                        VArraySpan<float>();
        const auto fstat_attr = mesh->attributes().lookup<float>("vellum_friction_static",
                                                                 bke::AttrDomain::Point);
        const VArraySpan<float> fstat_span = fstat_attr ? VArraySpan<float>(fstat_attr.varray) :
                                                          VArraySpan<float>();
        const auto fdyn_attr = mesh->attributes().lookup<float>("vellum_friction_dynamic",
                                                                bke::AttrDomain::Point);
        const VArraySpan<float> fdyn_span = fdyn_attr ? VArraySpan<float>(fdyn_attr.varray) :
                                                        VArraySpan<float>();
        const auto tear_attr = mesh->attributes().lookup<float>("vellum_tear_threshold",
                                                                bke::AttrDomain::Point);
        const VArraySpan<float> tear_span = tear_attr ? VArraySpan<float>(tear_attr.varray) :
                                                        VArraySpan<float>();
        const auto rls_attr = mesh->attributes().lookup<float>("vellum_rest_scale",
                                                               bke::AttrDomain::Point);
        const VArraySpan<float> rls_span = rls_attr ? VArraySpan<float>(rls_attr.varray) :
                                                      VArraySpan<float>();
        const auto vel_attr = mesh->attributes().lookup<float3>("velocity",
                                                                bke::AttrDomain::Point);
        const VArraySpan<float3> vel_span = vel_attr ? VArraySpan<float3>(vel_attr.varray) :
                                                       VArraySpan<float3>();

        /* Compute Houdini auto-thickness (0.25 * 0.5 * avg_edge_len) when Thickness == 0. */
        float body_thick = b.thickness;
        if (body_thick <= 0.0f) {
          double el_sum = 0.0;
          int64_t el_cnt = 0;
          for (const int3 &ct : corner_tris) {
            const float3 &p0 = mpos[corner_verts[ct[0]]];
            const float3 &p1 = mpos[corner_verts[ct[1]]];
            const float3 &p2 = mpos[corner_verts[ct[2]]];
            el_sum += double(math::distance(p0, p1)) + double(math::distance(p1, p2)) +
                      double(math::distance(p2, p0));
            el_cnt += 3;
          }
          const float avg_el = (el_cnt > 0) ? float(el_sum / double(el_cnt)) : 0.04f;
          body_thick = std::clamp(0.125f * avg_el, 0.0012f, 0.0032f);
        }

        Vector<float> vert_mass(mesh->verts_num, 0.0f);
        for (const int i : IndexRange(mesh->verts_num)) {
          const float v_thick = (!thick_span.is_empty() && thick_span[i] > 0.0f) ? thick_span[i] :
                                                                                    body_thick;
          const float3 v_vel = (!vel_span.is_empty()) ? vel_span[i] : b.initial_velocity;
          push_particle(mpos[i], v_vel, 1.0f, v_thick, b, bi, false);
          const int gidx = slice.vert_offset + i;
          if (!damp_span.is_empty()) {
            st.damping[gidx] = std::clamp(damp_span[i], 0.0f, 1.0f);
          }
          if (!fstat_span.is_empty()) {
            st.friction_static[gidx] = std::max(fstat_span[i], 0.0f);
          }
          if (!fdyn_span.is_empty()) {
            st.friction_dynamic[gidx] = std::max(fdyn_span[i], 0.0f);
          }
        }

        /* Keep AVBD Corotated FEM modulus crisp and explosion-proof for local 3x3 Newton. */
        const float E_mod = std::clamp(b.stretch_stiffness, 1.0f, 6000.0f);
        const float nu = std::clamp(b.poisson_ratio, 0.0f, 0.49f);
        const float mu = std::min(std::max(b.shear_stiffness, E_mod / (2.0f * (1.0f + nu))), 4000.0f);
        const float lam = E_mod * nu / std::max((1.0f + nu) * (1.0f - 2.0f * nu), 0.05f);

        /* Unify Cloth/Balloon volumetric kg/m³ density into areal mass via fabric thickness. */
        const float eff_cloth_thick = (b.thickness > 0.0f) ? std::min(b.thickness, 0.01f) :
                                                             0.0005f;
        slice.eff_cloth_thick = eff_cloth_thick;
        const Span<int> tri_faces = mesh->corner_tri_faces();
        const OffsetIndices<int> source_faces = mesh->faces();
        Array<int> face_tri0(mesh->faces_num, -1);
        Array<int> face_tri1(mesh->faces_num, -1);
        double closed_vol = 0.0;
        const float3 vol_ref = st.pos[slice.vert_offset];
        for (const int ti : corner_tris.index_range()) {
          const int3 &ct = corner_tris[ti];
          const int lv0 = corner_verts[ct[0]];
          const int lv1 = corner_verts[ct[1]];
          const int lv2 = corner_verts[ct[2]];
          const float tri_rls = (!rls_span.is_empty()) ?
                                    std::clamp((rls_span[lv0] + rls_span[lv1] + rls_span[lv2]) / 3.0f,
                                               0.1f,
                                               3.0f) :
                                    std::clamp(b.rest_length_scale, 0.1f, 3.0f);
          const float tri_dens = (!dens_span.is_empty()) ?
                                     std::max((dens_span[lv0] + dens_span[lv1] + dens_span[lv2]) / 3.0f,
                                              1e-4f) :
                                     slice.density;
          const float tri_tear = (!tear_span.is_empty()) ?
                                     std::max((tear_span[lv0] + tear_span[lv1] + tear_span[lv2]) / 3.0f,
                                              1.01f) :
                                     b.tear_threshold;
          ClothTriangle tri;
          tri.v[0] = slice.vert_offset + lv0;
          tri.v[1] = slice.vert_offset + lv1;
          tri.v[2] = slice.vert_offset + lv2;
          tri.body_index = bi;
          tri.mu = mu;
          tri.lambda = lam;
          tri.thickness = body_thick;
          tri.friction_static = b.friction_static;
          tri.friction_dynamic = b.friction_dynamic;
          tri.tear_threshold = b.enable_tearing ? tri_tear : 0.0f;
          if (compute_tri_rest_metric(st.pos[tri.v[0]], st.pos[tri.v[1]], st.pos[tri.v[2]], tri)) {
            if (tri_rls != 1.0f) {
              const float inv_rls = 1.0f / tri_rls;
              tri.dm_inv00 *= inv_rls;
              tri.dm_inv01 *= inv_rls;
              tri.dm_inv10 *= inv_rls;
              tri.dm_inv11 *= inv_rls;
              tri.rest_area *= tri_rls * tri_rls;
            }
            const int face_idx = tri_faces[ti];
            const IndexRange face = source_faces[face_idx];
            if (face.size() == 4 && tri.tear_threshold <= 0) {
              if (ct[0] == face.start() && ct[2] == face.start() + 2) {
                tri.quad_part = 1;
              }
              else if (ct[0] == face.start() && ct[1] == face.start() + 2) {
                tri.quad_part = 2;
              }
            }
            const int new_tri_idx = int(st.cloth_tris.size());
            st.cloth_tris.append(tri);
            if (face_tri0[face_idx] < 0) {
              face_tri0[face_idx] = new_tri_idx;
            }
            else if (face_tri1[face_idx] < 0) {
              face_tri1[face_idx] = new_tri_idx;
            }
            if (face.size() == 4) {
              /* D4-symmetric quad lumped mass: 1/4 of quad area to each of the 4 corners
               * (eliminates the 2x corner-mass asymmetry of diagonal triangulation!). */
              const int ql[4] = {
                  corner_verts[face[0]],
                  corner_verts[face[1]],
                  corner_verts[face[2]],
                  corner_verts[face[3]],
              };
              const float q_dens =
                  (!dens_span.is_empty()) ?
                      std::max(0.25f * (dens_span[ql[0]] + dens_span[ql[1]] + dens_span[ql[2]] +
                                        dens_span[ql[3]]),
                               1e-4f) :
                      slice.density;
              const float m_share = (tri.rest_area * eff_cloth_thick * q_dens) * 0.25f;
              vert_mass[ql[0]] += m_share;
              vert_mass[ql[1]] += m_share;
              vert_mass[ql[2]] += m_share;
              vert_mass[ql[3]] += m_share;
            }
            else {
              const float m_share = (tri.rest_area * eff_cloth_thick * tri_dens) / 3.0f;
              vert_mass[lv0] += m_share;
              vert_mass[lv1] += m_share;
              vert_mass[lv2] += m_share;
            }
            const float3 q0 = st.pos[tri.v[0]] - vol_ref;
            const float3 q1 = st.pos[tri.v[1]] - vol_ref;
            const float3 q2 = st.pos[tri.v[2]] - vol_ref;
            closed_vol += double(math::dot(q0, math::cross(q1, q2))) / 6.0;
          }
        }

        for (const int i : IndexRange(mesh->verts_num)) {
          const int gidx = slice.vert_offset + i;
          const float unpinned_im = 1.0f / std::max(vert_mass[i], 1e-8f);
          st.rest_inv_mass[gidx] = unpinned_im;
          const bool pinned = (!pin_span.is_empty() && pin_span[i]);
          st.inv_mass[gidx] = pinned ? 0.0f : unpinned_im;
        }

        build_dihedral_hinges_for_mesh(st,
                                       mesh,
                                       slice.vert_offset,
                                       face_tri0,
                                       face_tri1,
                                       slice.tri_offset,
                                       int(st.cloth_tris.size()),
                                       bi,
                                       b.bend_stiffness,
                                       b.bend_damping);

        if (b.kind == DeformableBodyKind::Balloon) {
          BalloonCavity bal;
          bal.body_index = bi;
          bal.vert_offset = slice.vert_offset;
          bal.vert_count = mesh->verts_num;
          bal.tri_offset = slice.tri_offset;
          bal.tri_count = int(st.cloth_tris.size()) - slice.tri_offset;
          bal.rest_volume = float(std::abs(closed_vol));
          bal.overpressure = std::max(b.overpressure, 0.1f);
          bal.stiffness = std::max(b.pressure_stiffness, 0.1f);
          bal.damping_ratio = std::clamp(b.stretch_damping, 0.0f, 1.0f);
          st.balloons.append(bal);
        }
      }
    }
    else if (b.kind == DeformableBodyKind::Softbody) {
      const Mesh *src_mesh = b.geometry.get_mesh();
      if (src_mesh && src_mesh->verts_num >= 4) {
        const auto tet_id_attr = src_mesh->attributes().lookup<int>("deformable_tet_id",
                                                                    bke::AttrDomain::Face);
        bke::GeometrySet sim_geo = b.geometry;
        bool used_auto_tet = false;
        if (!tet_id_attr && b.softbody_mode != DeformableSoftbodyMode::Struts &&
            b.softbody_mode != DeformableSoftbodyMode::ShapeMatch)
        {
          TetrahedralizeOptions topt;
          topt.voxel_size = std::max(b.tet_voxel_size, 0.01f);
          topt.surface_conforming = true;
          TetrahedralizeResult tres = tetrahedralize_surface_mesh(b.geometry, topt);
          if (tres.tet_count > 0) {
            sim_geo = tres.tet_mesh;
            used_auto_tet = true;
          }
        }
        const Mesh *sim_mesh = sim_geo.get_mesh();
        if (sim_mesh && sim_mesh->verts_num >= 4) {
          slice.template_geo = used_auto_tet ? b.geometry : sim_geo;
          const Span<float3> mpos = sim_mesh->vert_positions();
          const float sb_thick = (b.thickness > 0.0f) ?
                                     b.thickness :
                                     std::clamp(0.025f * std::max(b.tet_voxel_size, 0.01f),
                                                0.0015f,
                                                0.003f);
          Vector<float> vert_mass(sim_mesh->verts_num, 0.0f);
          for (const int i : IndexRange(sim_mesh->verts_num)) {
            push_particle(mpos[i], b.initial_velocity, 1.0f, sb_thick, b, bi, false);
          }

          const float E = std::max(b.youngs_modulus, 10.0f);
          const float nu = std::clamp(b.poisson_ratio, 0.0f, 0.48f);
          const float mu = E / (2.0f * (1.0f + nu));
          const float lam = (E * nu / ((1.0f + nu) * (1.0f - 2.0f * nu))) *
                            std::max(b.volume_preservation, 0.01f);

          const auto sim_tet_attr = sim_mesh->attributes().lookup<int>("deformable_tet_id",
                                                                       bke::AttrDomain::Face);
          if (sim_tet_attr && sim_mesh->faces_num >= 4) {
            const OffsetIndices<int> faces = sim_mesh->faces();
            const Span<int> cverts = sim_mesh->corner_verts();
            const int num_tets = sim_mesh->faces_num / 4;
            struct TetFaceEntry {
              int count = 0;
              int3 verts = int3(0);
            };
            Map<int3, TetFaceEntry> bface_map;
            auto sorted_tri = [](int a, int b, int c) -> int3 {
              if (a > b) {
                std::swap(a, b);
              }
              if (b > c) {
                std::swap(b, c);
              }
              if (a > b) {
                std::swap(a, b);
              }
              return int3(a, b, c);
            };
            for (int ti = 0; ti < num_tets; ++ti) {
              int tv[4] = {-1, -1, -1, -1};
              int found = 0;
              for (int f = 0; f < 4 && found < 4; ++f) {
                for (const int corner : faces[ti * 4 + f]) {
                  const int v = cverts[corner];
                  bool dup = false;
                  for (int k = 0; k < found; ++k) {
                    if (tv[k] == v) {
                      dup = true;
                      break;
                    }
                  }
                  if (!dup && found < 4) {
                    tv[found++] = v;
                  }
                }
              }
              if (found == 4) {
                SoftbodyTet tet;
                tet.v[0] = slice.vert_offset + tv[0];
                tet.v[1] = slice.vert_offset + tv[1];
                tet.v[2] = slice.vert_offset + tv[2];
                tet.v[3] = slice.vert_offset + tv[3];
                tet.body_index = bi;
                tet.mu = mu;
                tet.lambda = lam;
                tet.tear_threshold = b.enable_tearing ? b.tear_threshold : 0.0f;
                if (compute_tet_rest_metric(
                        st.pos[tet.v[0]], st.pos[tet.v[1]], st.pos[tet.v[2]], st.pos[tet.v[3]], tet))
                {
                  if (b.softbody_mode == DeformableSoftbodyMode::TetFiber &&
                      std::fabs(b.fiber_contraction - 1.0f) > 1e-4f)
                  {
                    /* Anisotropic fiber contraction along vertical/local Z axis (Houdini tetfiber). */
                    const float inv_fc = 1.0f / std::clamp(b.fiber_contraction, 0.25f, 3.0f);
                    const float inv_lat = std::sqrt(std::clamp(b.fiber_contraction, 0.25f, 3.0f));
                    const float3 c_tet = (st.pos[tet.v[0]] + st.pos[tet.v[1]] + st.pos[tet.v[2]] +
                                          st.pos[tet.v[3]]) *
                                         0.25f;
                    auto scale_pt = [&](const float3 &p) -> float3 {
                      const float3 d = p - c_tet;
                      return c_tet + float3(d.x * inv_lat, d.y * inv_lat, d.z * inv_fc);
                    };
                    compute_tet_rest_metric(scale_pt(st.pos[tet.v[0]]),
                                            scale_pt(st.pos[tet.v[1]]),
                                            scale_pt(st.pos[tet.v[2]]),
                                            scale_pt(st.pos[tet.v[3]]),
                                            tet);
                  }
                  st.tets.append(tet);
                  const float m_share = (tet.rest_volume * std::max(b.density, 1e-3f)) * 0.25f;
                  for (int k = 0; k < 4; ++k) {
                    vert_mass[tet.v[k] - slice.vert_offset] += m_share;
                  }
                  const int3 tf[4] = {
                      int3(tet.v[1], tet.v[2], tet.v[3]),
                      int3(tet.v[0], tet.v[3], tet.v[2]),
                      int3(tet.v[0], tet.v[1], tet.v[3]),
                      int3(tet.v[0], tet.v[2], tet.v[1]),
                  };
                  for (int fk = 0; fk < 4; ++fk) {
                    const int3 key = sorted_tri(tf[fk].x, tf[fk].y, tf[fk].z);
                    TetFaceEntry &ent = bface_map.lookup_or_add_default(key);
                    ent.count++;
                    ent.verts = tf[fk];
                  }
                }
              }
            }
            /* Register exterior tet boundary faces as collision-only surface triangles so
             * AutoTet softbodies collide cleanly with other softbodies, cloth, balloons, and grains. */
            if (b.self_collision) {
              for (const auto &item : bface_map.items()) {
                if (item.value.count == 1) {
                  ClothTriangle btri;
                  btri.v[0] = item.value.verts.x;
                  btri.v[1] = item.value.verts.y;
                  btri.v[2] = item.value.verts.z;
                  btri.body_index = bi;
                  btri.mu = 0.0f;
                  btri.lambda = 0.0f;
                  btri.thickness = sb_thick;
                  btri.friction_static = b.friction_static;
                  btri.friction_dynamic = b.friction_dynamic;
                  btri.collision_only = true;
                if (compute_tri_rest_metric(
                        st.pos[btri.v[0]], st.pos[btri.v[1]], st.pos[btri.v[2]], btri))
                {
                  st.cloth_tris.append(btri);
                }
              }
            }
          }
          /* Bind original smooth surface vertices to enclosing AutoTet tetrahedra via exact
           * barycentric coordinates so Softbody output is always butter-smooth without stairsteps. */
          const int tet_end = int(st.tets.size());
          if (used_auto_tet && tet_end > slice.tet_offset) {
            const Span<float3> s_pos = src_mesh->vert_positions();
            const int nv_surf = int(s_pos.size());
            slice.surface_tet_idx.resize(nv_surf, slice.tet_offset);
            slice.surface_tet_bary.resize(nv_surf, float4(0.25f));
            struct TetBound {
              float3 bmin, bmax, center;
            };
            Vector<TetBound> tbounds(tet_end - slice.tet_offset);
            for (int ti = slice.tet_offset; ti < tet_end; ++ti) {
              const SoftbodyTet &t = st.tets[ti];
              const float3 &p0 = st.rest_pos[t.v[0]];
              const float3 &p1 = st.rest_pos[t.v[1]];
              const float3 &p2 = st.rest_pos[t.v[2]];
              const float3 &p3 = st.rest_pos[t.v[3]];
              float3 lo = math::min(math::min(p0, p1), math::min(p2, p3));
              float3 hi = math::max(math::max(p0, p1), math::max(p2, p3));
              const float pad = math::length(hi - lo) * 0.2f;
              tbounds[ti - slice.tet_offset] = {lo - float3(pad), hi + float3(pad), (p0 + p1 + p2 + p3) * 0.25f};
            }
            auto calc_tet_bary = [](const float3 &p, const float3 &a, const float3 &b, const float3 &c, const float3 &d) -> float4 {
              const float3 vap = p - a, vbp = p - b;
              const float3 vab = b - a, vac = c - a, vad = d - a, vbc = c - b, vbd = d - b;
              const float v6 = math::dot(vab, math::cross(vac, vad));
              if (std::abs(v6) <= 1e-12f) {
                return float4(0.25f);
              }
              const float inv = 1.0f / v6;
              return float4(math::dot(vbp, math::cross(vbd, vbc)) * inv,
                            math::dot(vap, math::cross(vac, vad)) * inv,
                            math::dot(vap, math::cross(vad, vab)) * inv,
                            math::dot(vap, math::cross(vab, vac)) * inv);
            };
            threading::parallel_for(IndexRange(nv_surf), 256, [&](const IndexRange r) {
              for (const int vi : r) {
                const float3 &p = s_pos[vi];
                int best_ti = -1;
                float best_min_b = -0.35f;
                float4 best_b(0.25f);
                for (int ti = slice.tet_offset; ti < tet_end; ++ti) {
                  const TetBound &tb = tbounds[ti - slice.tet_offset];
                  if (p.x < tb.bmin.x || p.x > tb.bmax.x || p.y < tb.bmin.y || p.y > tb.bmax.y ||
                      p.z < tb.bmin.z || p.z > tb.bmax.z)
                  {
                    continue;
                  }
                  const SoftbodyTet &t = st.tets[ti];
                  const float4 b4 = calc_tet_bary(
                      p, st.rest_pos[t.v[0]], st.rest_pos[t.v[1]], st.rest_pos[t.v[2]], st.rest_pos[t.v[3]]);
                  const float min_b = math::min(math::min(b4.x, b4.y), math::min(b4.z, b4.w));
                  if (min_b > best_min_b) {
                    best_min_b = min_b;
                    best_b = b4;
                    best_ti = ti;
                    if (min_b >= -1e-4f) {
                      break;
                    }
                  }
                }
                if (best_ti < 0) {
                  float best_d2 = 1e30f;
                  for (int ti = slice.tet_offset; ti < tet_end; ++ti) {
                    const float d2 = math::distance_squared(p, tbounds[ti - slice.tet_offset].center);
                    if (d2 < best_d2) {
                      best_d2 = d2;
                      best_ti = ti;
                    }
                  }
                  const SoftbodyTet &t = st.tets[best_ti];
                  best_b = calc_tet_bary(
                      p, st.rest_pos[t.v[0]], st.rest_pos[t.v[1]], st.rest_pos[t.v[2]], st.rest_pos[t.v[3]]);
                  /* Clamp slight exterior extrapolation for rock-solid skinning under extreme crush. */
                  best_b.x = std::clamp(best_b.x, -0.5f, 1.5f);
                  best_b.y = std::clamp(best_b.y, -0.5f, 1.5f);
                  best_b.z = std::clamp(best_b.z, -0.5f, 1.5f);
                  best_b.w = 1.0f - (best_b.x + best_b.y + best_b.z);
                }
                slice.surface_tet_idx[vi] = best_ti;
                slice.surface_tet_bary[vi] = best_b;
              }
            });
          }
          }
          else {
            const Span<int> corner_verts = sim_mesh->corner_verts();
            const Span<int3> corner_tris = sim_mesh->corner_tris();
            const Span<int> tri_faces = sim_mesh->corner_tri_faces();
            const OffsetIndices<int> source_faces = sim_mesh->faces();
            Array<int> face_tri0(sim_mesh->faces_num, -1);
            Array<int> face_tri1(sim_mesh->faces_num, -1);
            const float3 vol_ref = st.pos[slice.vert_offset];
            double closed_vol = 0.0;
            double total_area = 0.0;
            for (const int ti : corner_tris.index_range()) {
              const int3 &ct = corner_tris[ti];
              ClothTriangle tri;
              tri.v[0] = slice.vert_offset + corner_verts[ct[0]];
              tri.v[1] = slice.vert_offset + corner_verts[ct[1]];
              tri.v[2] = slice.vert_offset + corner_verts[ct[2]];
              tri.body_index = bi;
              tri.mu = mu;
              tri.lambda = lam;
              tri.thickness = sb_thick;
              tri.friction_static = b.friction_static;
              tri.friction_dynamic = b.friction_dynamic;
              if (compute_tri_rest_metric(
                      st.pos[tri.v[0]], st.pos[tri.v[1]], st.pos[tri.v[2]], tri))
              {
                const int face_idx = tri_faces[ti];
                const IndexRange face = source_faces[face_idx];
                const int new_tri_idx = int(st.cloth_tris.size());
                st.cloth_tris.append(tri);
                if (face_tri0[face_idx] < 0) {
                  face_tri0[face_idx] = new_tri_idx;
                }
                else if (face_tri1[face_idx] < 0) {
                  face_tri1[face_idx] = new_tri_idx;
                }
                if (face.size() == 4) {
                  const float a_share = tri.rest_area * 0.25f;
                  vert_mass[corner_verts[face[0]]] += a_share;
                  vert_mass[corner_verts[face[1]]] += a_share;
                  vert_mass[corner_verts[face[2]]] += a_share;
                  vert_mass[corner_verts[face[3]]] += a_share;
                }
                else {
                  const float a_share = tri.rest_area / 3.0f;
                  vert_mass[corner_verts[ct[0]]] += a_share;
                  vert_mass[corner_verts[ct[1]]] += a_share;
                  vert_mass[corner_verts[ct[2]]] += a_share;
                }
                total_area += double(tri.rest_area);
                const float3 q0 = st.pos[tri.v[0]] - vol_ref;
                const float3 q1 = st.pos[tri.v[1]] - vol_ref;
                const float3 q2 = st.pos[tri.v[2]] - vol_ref;
                closed_vol += double(math::dot(q0, math::cross(q1, q2))) / 6.0;
              }
            }
            const float soft_dens = std::max(b.density, 1e-3f);
            const float eff_thick = (std::abs(closed_vol) > 1e-6 && total_area > 1e-6) ?
                                        float(std::abs(closed_vol) / total_area) :
                                        ((b.thickness > 0.0f) ? b.thickness : 0.05f);
            const float area_to_mass = eff_thick * soft_dens;
            for (float &vm : vert_mass) {
              vm *= area_to_mass;
            }
            /* Surface dihedral bend for both Struts and Shape Match softbody shells. */
            build_dihedral_hinges_for_mesh(st,
                                           sim_mesh,
                                           slice.vert_offset,
                                           face_tri0,
                                           face_tri1,
                                           slice.tri_offset,
                                           int(st.cloth_tris.size()),
                                           bi,
                                           std::max(b.bend_stiffness, 1e-3f),
                                           std::max(b.bend_damping, 0.01f));
            const int n_v = sim_mesh->verts_num;
            if (b.softbody_mode == DeformableSoftbodyMode::ShapeMatch) {
              /* True Polar-Decomposition Shape Match: NO sparse internal struts (zero dimples at
               * ANY mesh resolution!). Compute exact mass-weighted rest center of mass. */
              ShapeMatchBody sm;
              sm.body_index = bi;
              sm.vert_offset = slice.vert_offset;
              sm.vert_count = n_v;
              sm.stiffness = std::clamp(b.shape_match_stiffness, 0.01f, 1.0f);
              double cmx = 0.0, cmy = 0.0, cmz = 0.0, msum = 0.0;
              for (int i = 0; i < n_v; ++i) {
                const double m = std::max(double(vert_mass[i]), 1e-8);
                cmx += double(mpos[i].x) * m;
                cmy += double(mpos[i].y) * m;
                cmz += double(mpos[i].z) * m;
                msum += m;
              }
              if (msum > 1e-12) {
                sm.rest_cm = float3(float(cmx / msum), float(cmy / msum), float(cmz / msum));
                sm.total_mass = float(msum);
                st.shape_matches.append(sm);
              }
            }
            else {
              /* Houdini-faithful Softbody Struts: EVERY surface vertex gets uniform interior
               * raycast struts (zero stride sampling -> zero high-res golf-ball dimples!). */
              bke::BVHTreeFromMesh strut_bvh = sim_mesh->bvh_corner_tris();
              const Span<float3> vnorms = sim_mesh->vert_normals();
              const int num_rays = (n_v > 1200) ? 2 : 3;
              RandomNumberGenerator srng(uint32_t(bi * 7919 + 42));
              for (int i = 0; i < n_v; ++i) {
                const float3 p0 = mpos[i];
                const float3 n_in = -safe_normalize(vnorms[i], float3(0.0f, 0.0f, 1.0f));
                const float3 up = (std::abs(n_in.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) :
                                                              float3(1.0f, 0.0f, 0.0f);
                const float3 t1 = safe_normalize(math::cross(up, n_in), float3(1.0f, 0.0f, 0.0f));
                const float3 t2 = math::cross(n_in, t1);
                for (int r_k = 0; r_k < num_rays; ++r_k) {
                  const float ang = float(r_k) * (6.2831853f / float(num_rays)) +
                                    srng.get_float() * 0.6f;
                  const float spread = (r_k == 0) ? 0.08f : 0.35f;
                  const float3 ray_dir = safe_normalize(
                      n_in + (t1 * std::cos(ang) + t2 * std::sin(ang)) * spread, n_in);
                  BVHTreeRayHit hit = {};
                  hit.index = -1;
                  hit.dist = 1e30f;
                  if (BLI_bvhtree_ray_cast(strut_bvh.tree,
                                           p0 + ray_dir * 1e-3f,
                                           ray_dir,
                                           0.0f,
                                           &hit,
                                           strut_bvh.raycast_callback,
                                           &strut_bvh) != -1 &&
                      hit.index >= 0 && hit.index < int(corner_tris.size()))
                  {
                    const int3 &hct = corner_tris[hit.index];
                    const int cand[3] = {
                        corner_verts[hct[0]], corner_verts[hct[1]], corner_verts[hct[2]]};
                    int opp = cand[0];
                    float best_d2 = math::distance_squared(float3(hit.co), mpos[cand[0]]);
                    for (int ck = 1; ck < 3; ++ck) {
                      const float d2 = math::distance_squared(float3(hit.co), mpos[cand[ck]]);
                      if (d2 < best_d2) {
                        best_d2 = d2;
                        opp = cand[ck];
                      }
                    }
                    if (opp != i) {
                      const float rest_l = math::distance(p0, mpos[opp]);
                      if (rest_l > 1e-4f) {
                        BilateralConstraint strut;
                        strut.kind = DeformableConstraintKind::Distance;
                        strut.v0 = slice.vert_offset + i;
                        strut.v1 = slice.vert_offset + opp;
                        strut.rest_length = rest_l;
                        strut.stiffness = std::max(b.softbody_stiffness, 10.0f);
                        strut.penalty = strut.stiffness;
                        strut.damping = std::max(b.stretch_damping, 0.01f);
                        st.constraints.append(strut);
                      }
                    }
                  }
                }
              }
            }
          }

          for (const int i : IndexRange(sim_mesh->verts_num)) {
            const int gidx = slice.vert_offset + i;
            const float im = 1.0f / std::max(vert_mass[i], 1e-8f);
            st.inv_mass[gidx] = im;
            st.rest_inv_mass[gidx] = im;
          }
        }
      }
    }
    else if (b.kind == DeformableBodyKind::Hair) {
      const Curves *curves = b.geometry.get_curves();
      if (curves && curves->geometry.point_num > 0) {
        const bke::CurvesGeometry &cg = curves->geometry.wrap();
        const Span<float3> cpos = cg.positions();
        const OffsetIndices<int> pts_by_curve = cg.points_by_curve();
        Vector<float> hair_mass(cpos.size(), 0.0f);
        for (const int i : IndexRange(cpos.size())) {
          push_particle(cpos[i], b.initial_velocity, 1.0f, b.thickness, b, bi, false);
        }
        const float strand_r = std::max(b.thickness, 0.002f);
        const float cross_area = float(M_PI) * strand_r * strand_r;
        const float strand_dens = std::max(b.density, 1e-3f);
        const auto rls_attr = cg.attributes().lookup<float>("vellum_rest_scale",
                                                            bke::AttrDomain::Point);
        const VArraySpan<float> rls_span = rls_attr ? VArraySpan<float>(rls_attr.varray) :
                                                      VArraySpan<float>();
        const float body_rls = std::clamp(b.rest_length_scale, 0.1f, 3.0f);
        for (const int ci : IndexRange(cg.curves_num())) {
          const IndexRange pts = pts_by_curve[ci];
          if (pts.size() < 2) {
            continue;
          }
          const int first_seg = int(st.hair_segs.size());
          for (int k = 0; k < int(pts.size()) - 1; ++k) {
            HairSegment seg;
            seg.v0 = slice.vert_offset + int(pts[k]);
            seg.v1 = slice.vert_offset + int(pts[k + 1]);
            seg.next_seg = (k + 2 < int(pts.size())) ? (first_seg + k + 1) : -1;
            seg.body_index = bi;
            const float seg_rls = (!rls_span.is_empty()) ?
                                      std::clamp(
                                          0.5f * (rls_span[int(pts[k])] +
                                                  rls_span[int(pts[k + 1])]),
                                          0.1f,
                                          3.0f) :
                                      body_rls;
            const float base_l = std::max(math::distance(st.pos[seg.v0], st.pos[seg.v1]), 1e-5f);
            seg.rest_length = std::max(base_l * seg_rls, 1e-5f);
            seg.stretch_stiffness = std::max(b.stretch_stiffness, 100.0f);
            seg.bend_stiffness = b.hair_bend_stiffness;
            seg.twist_stiffness = b.hair_twist_stiffness;
            seg.rest_dir = math::normalize(st.pos[seg.v1] - st.pos[seg.v0]);
            st.hair_segs.append(seg);
            const float m_half = 0.5f * cross_area * seg.rest_length * strand_dens;
            hair_mass[int(pts[k])] += m_half;
            hair_mass[int(pts[k + 1])] += m_half;
          }
        }
        for (const int i : IndexRange(cpos.size())) {
          const float im = 1.0f / std::max(hair_mass[i], 1e-6f);
          st.inv_mass[slice.vert_offset + i] = im;
          st.rest_inv_mass[slice.vert_offset + i] = im;
        }
        if (b.hair_pin_roots) {
          for (const int ci : IndexRange(cg.curves_num())) {
            const IndexRange pts = pts_by_curve[ci];
            if (pts.size() >= 2) {
              st.inv_mass[slice.vert_offset + pts.first()] = 0.0f;
            }
          }
        }
      }
    }
    else if (b.kind == DeformableBodyKind::Grains) {
      const float r = std::max(b.grain_radius, 0.002f);
      const float vol = (4.0f / 3.0f) * float(M_PI) * r * r * r;
      const float inv_m = 1.0f / std::max(vol * std::max(b.density, 1e-3f), 1e-6f);

      if (const PointCloud *pc = b.geometry.get_pointcloud()) {
        const Span<float3> ppos = pc->positions();
        const auto rad_attr = pc->attributes().lookup<float>("radius", bke::AttrDomain::Point);
        const VArraySpan<float> rad_span = rad_attr ? VArraySpan<float>(rad_attr.varray) :
                                                      VArraySpan<float>();
        for (const int i : IndexRange(ppos.size())) {
          const float pr = (!rad_span.is_empty() && rad_span[i] > 0.001f) ? rad_span[i] : r;
          push_particle(ppos[i], b.initial_velocity, inv_m, pr, b, bi, true);
        }
      }
      else if (const Mesh *mesh = b.geometry.get_mesh()) {
        if (b.grains_fill_volume && mesh->faces_num > 0) {
          const std::optional<Bounds<float3>> bnds = bounds::min_max(mesh->vert_positions());
          if (bnds.has_value()) {
            bke::BVHTreeFromMesh bvh = mesh->bvh_corner_tris();
            /* HCP (Hexagonal Close Packing) guarantees zero initial overlap & 70% fill density. */
            const float s = r * 2.04f;
            const float dx = s;
            const float dy = s * 0.8660254f;
            const float dz = s * 0.8164966f;
            const float max_j = std::min(b.grain_jitter * 0.45f * (s - 2.0f * r),
                                         0.45f * (s - 2.0f * r));
            const float min_wall_d2 = (r + 0.002f) * (r + 0.002f);
            RandomNumberGenerator rng(uint32_t(b.grain_seed + 1337));
            int iz = 0;
            for (float z = bnds->min.z + r; z <= bnds->max.z - r; z += dz, ++iz) {
              const float lz_x = (iz & 1) ? (0.5f * dx) : 0.0f;
              const float lz_y = (iz & 1) ? (dy / 3.0f) : 0.0f;
              int iy = 0;
              for (float y = bnds->min.y + r; y <= bnds->max.y - r; y += dy, ++iy) {
                const float row_x = (iy & 1) ? (0.5f * dx) : 0.0f;
                for (float x = bnds->min.x + r; x <= bnds->max.x - r; x += dx) {
                  float3 p(x + row_x + lz_x, y + lz_y, z);
                  if (max_j > 0.0f) {
                    p.x += (rng.get_float() * 2.0f - 1.0f) * max_j;
                    p.y += (rng.get_float() * 2.0f - 1.0f) * max_j;
                    p.z += (rng.get_float() * 2.0f - 1.0f) * max_j;
                  }
                  if (p.x < bnds->min.x + r || p.x > bnds->max.x - r ||
                      p.y < bnds->min.y + r || p.y > bnds->max.y - r ||
                      p.z < bnds->min.z + r || p.z > bnds->max.z - r)
                  {
                    continue;
                  }
                  const float3 dir = math::normalize(float3(0.314f, 0.728f, 0.609f));
                  float3 orig = p;
                  int hits = 0;
                  for (int g = 0; g < 32; ++g) {
                    BVHTreeRayHit hit;
                    hit.index = -1;
                    hit.dist = 1e30f;
                    if (BLI_bvhtree_ray_cast(
                            bvh.tree, orig, dir, 0.0f, &hit, bvh.raycast_callback, &bvh) == -1)
                    {
                      break;
                    }
                    ++hits;
                    orig += dir * (hit.dist + 1e-4f);
                  }
                  if ((hits & 1) != 0) {
                    BVHTreeNearest nearest = {};
                    nearest.index = -1;
                    nearest.dist_sq = min_wall_d2;
                    if (BLI_bvhtree_find_nearest(
                            bvh.tree, p, &nearest, bvh.nearest_callback, &bvh) == -1)
                    {
                      push_particle(p, b.initial_velocity, inv_m, r, b, bi, true);
                    }
                  }
                }
              }
            }
          }
        }
        else {
          for (const float3 &p : mesh->vert_positions()) {
            push_particle(p, b.initial_velocity, inv_m, r, b, bi, true);
          }
        }
      }
    }

    slice.vert_count = int(st.pos.size()) - slice.vert_offset;
    slice.tri_count = int(st.cloth_tris.size()) - slice.tri_offset;
    slice.tet_count = int(st.tets.size()) - slice.tet_offset;
    slice.rod_count = int(st.hair_segs.size()) - slice.rod_offset;
    st.bodies.append(std::move(slice));
  }
}

static bool match_wildcard_ci(const StringRef pat, const StringRef text)
{
  int pi = 0, ti = 0, star_pi = -1, star_ti = 0;
  const int plen = int(pat.size()), tlen = int(text.size());
  auto to_lo = [](const char c) -> char {
    return (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c;
  };
  while (ti < tlen) {
    if (pi < plen && (pat[pi] == '?' || to_lo(pat[pi]) == to_lo(text[ti]))) {
      ++pi;
      ++ti;
    }
    else if (pi < plen && pat[pi] == '*') {
      star_pi = pi++;
      star_ti = ti;
    }
    else if (star_pi != -1) {
      pi = star_pi + 1;
      ti = ++star_ti;
    }
    else {
      return false;
    }
  }
  while (pi < plen && pat[pi] == '*') {
    ++pi;
  }
  return pi == plen;
}

static bool match_tag_pattern(const StringRef pattern, const StringRef tag)
{
  if (pattern.is_empty()) {
    return true;
  }
  int64_t start = 0;
  while (start <= pattern.size()) {
    int64_t comma = pattern.find(',', start);
    if (comma == StringRef::not_found) {
      comma = pattern.size();
    }
    StringRef tok = pattern.substr(start, comma - start).trim();
    if (!tok.is_empty() && match_wildcard_ci(tok, tag)) {
      return true;
    }
    if (comma == pattern.size()) {
      break;
    }
    start = comma + 1;
  }
  return false;
}

static bool eval_live_selection_mask(const UnifiedDeformableState &st,
                                     const DeformableConstraintDesc &cd,
                                     Array<uint8_t> &r_mask,
                                     Array<uint8_t> &r_covered)
{
  if (cd.selection_attribute.empty() || cd.target_geometry.is_empty()) {
    return false;
  }
  const int total_v = int(st.pos.size());
  if (total_v == 0) {
    return false;
  }

  auto read_attr_bits = [&](const bke::AttributeAccessor attrs,
                            const int count,
                            Array<uint8_t> &out_bits) -> bool {
    if (count <= 0) {
      return false;
    }
    if (const auto a = attrs.lookup<bool>(cd.selection_attribute, bke::AttrDomain::Point)) {
      const VArraySpan<bool> s(a.varray);
      out_bits.reinitialize(count);
      for (int i = 0; i < count; ++i) {
        out_bits[i] = s[i] ? 1 : 0;
      }
      return true;
    }
    if (const auto a = attrs.lookup<float>(cd.selection_attribute, bke::AttrDomain::Point)) {
      const VArraySpan<float> s(a.varray);
      out_bits.reinitialize(count);
      for (int i = 0; i < count; ++i) {
        out_bits[i] = (s[i] > 0.5f) ? 1 : 0;
      }
      return true;
    }
    if (const auto a = attrs.lookup<int>(cd.selection_attribute, bke::AttrDomain::Point)) {
      const VArraySpan<int> s(a.varray);
      out_bits.reinitialize(count);
      for (int i = 0; i < count; ++i) {
        out_bits[i] = (s[i] != 0) ? 1 : 0;
      }
      return true;
    }
    return false;
  };

  Array<uint8_t> src_bits;
  Span<float3> src_pos;
  if (const Mesh *tm = cd.target_geometry.get_mesh()) {
    if (!read_attr_bits(tm->attributes(), tm->verts_num, src_bits)) {
      return false;
    }
    src_pos = tm->vert_positions();
  }
  else if (const Curves *tc = cd.target_geometry.get_curves()) {
    const bke::CurvesGeometry &cg = tc->geometry.wrap();
    if (!read_attr_bits(cg.attributes(), cg.points_num(), src_bits)) {
      return false;
    }
    src_pos = cg.positions();
  }
  else if (const PointCloud *tpc = cd.target_geometry.get_pointcloud()) {
    if (!read_attr_bits(tpc->attributes(), tpc->totpoint, src_bits)) {
      return false;
    }
    src_pos = tpc->positions();
  }
  else {
    return false;
  }

  r_mask.reinitialize(total_v);
  r_mask.fill(0);
  r_covered.reinitialize(total_v);
  r_covered.fill(0);

  const int src_n = int(src_bits.size());
  if (src_n == total_v) {
    /* Exact 1-to-1 match with full simulated geometry (e.g. Vellum Unpack -> Store Named Attr). */
    for (int i = 0; i < total_v; ++i) {
      r_mask[i] = src_bits[i];
      r_covered[i] = 1;
    }
    return true;
  }

  /* Check if src_n matches the vertex count of one or more bodies matching Body Tag / Target Tag. */
  bool matched_body = false;
  for (const BodySlice &bs : st.bodies) {
    if (bs.vert_count == src_n &&
        (match_tag_pattern(cd.body_tag, bs.tag) || match_tag_pattern(cd.target_body_tag, bs.tag)))
    {
      for (int li = 0; li < bs.vert_count; ++li) {
        r_mask[bs.vert_offset + li] = src_bits[li];
        r_covered[bs.vert_offset + li] = 1;
      }
      matched_body = true;
    }
  }
  if (matched_body) {
    return true;
  }

  /* General fallback: sample nearest point on Target Geometry within Search Radius. */
  const float r2 = std::max(cd.search_radius, 0.05f) * std::max(cd.search_radius, 0.05f);
  for (int i = 0; i < total_v; ++i) {
    float best_d2 = r2;
    int best_j = -1;
    const float3 &pi = st.pos[i];
    for (int j = 0; j < src_n; ++j) {
      const float d2 = math::distance_squared(pi, src_pos[j]);
      if (d2 < best_d2) {
        best_d2 = d2;
        best_j = j;
      }
    }
    if (best_j >= 0) {
      r_mask[i] = src_bits[best_j];
      r_covered[i] = 1;
    }
  }
  return true;
}

static void append_constraints_for_desc(UnifiedDeformableState &st,
                                        const int cd_idx,
                                        const DeformableConstraintDesc &cd,
                                        const bool use_live_pos,
                                        const Span<uint8_t> live_mask = {},
                                        const Span<uint8_t> live_covered = {},
                                        const Set<uint64_t> *existing_pairs = nullptr,
                                        const int min_new_vert = 0)
{
  if (!cd.enable) {
    return;
  }
  const int total_v_all = int(st.pos.size());
  if (min_new_vert >= total_v_all) {
    return;
  }
  const Span<float3> ref_pos = use_live_pos ? st.pos.as_span() : st.rest_pos.as_span();
  if (!cd.constraint_key.empty()) {
    st.active_constraint_keys.add(cd.constraint_key);
  }
  const bool has_live_mask = (!live_mask.is_empty() && int(live_mask.size()) == total_v_all);
  auto pair_key = [](const int a, const int b) -> uint64_t {
    const uint32_t lo = uint32_t(std::min(a, b));
    const uint32_t hi = uint32_t(std::max(a, b));
    return (uint64_t(lo) << 32) | uint64_t(hi);
  };
  auto lookup_body_mask = [](const BodySlice &bs, const std::string &attr_name) -> Array<uint8_t> {
    if (attr_name.empty()) {
      return {};
    }
    auto read_mask = [&](const bke::AttributeAccessor attrs, const int n) -> Array<uint8_t> {
      if (n <= 0) {
        return {};
      }
      if (const auto attr = attrs.lookup<bool>(attr_name, bke::AttrDomain::Point)) {
        const VArraySpan<bool> s(attr.varray);
        Array<uint8_t> out(n);
        for (int i = 0; i < n; ++i) {
          out[i] = s[i] ? 1 : 0;
        }
        return out;
      }
      if (const auto attr = attrs.lookup<int>(attr_name, bke::AttrDomain::Point)) {
        const VArraySpan<int> s(attr.varray);
        Array<uint8_t> out(n);
        for (int i = 0; i < n; ++i) {
          out[i] = (s[i] != 0) ? 1 : 0;
        }
        return out;
      }
      if (const auto attr = attrs.lookup<float>(attr_name, bke::AttrDomain::Point)) {
        const VArraySpan<float> s(attr.varray);
        Array<uint8_t> out(n);
        for (int i = 0; i < n; ++i) {
          out[i] = (s[i] > 0.5f) ? 1 : 0;
        }
        return out;
      }
      return {};
    };
    if (const Mesh *m = bs.template_geo.get_mesh()) {
      return read_mask(m->attributes(), m->verts_num);
    }
    if (const Curves *c = bs.template_geo.get_curves()) {
      const bke::CurvesGeometry &cg = c->geometry.wrap();
      return read_mask(cg.attributes(), cg.points_num());
    }
    if (const PointCloud *pc = bs.template_geo.get_pointcloud()) {
      return read_mask(pc->attributes(), pc->totpoint);
    }
    return {};
  };

  if (cd.kind == DeformableConstraintKind::Pin) {
    const Mesh *target_mesh = cd.target_geometry.get_mesh();
    const Span<float3> tgt_pos = target_mesh ? target_mesh->vert_positions() : Span<float3>();
    for (const BodySlice &bs : st.bodies) {
      if (bs.vert_offset + bs.vert_count <= min_new_vert ||
          !match_tag_pattern(cd.body_tag, bs.tag))
      {
        continue;
      }
      const Array<uint8_t> mask_span = lookup_body_mask(bs, cd.selection_attribute);
      const int start_local = std::max(0, min_new_vert - bs.vert_offset);
      for (int local_i = start_local; local_i < bs.vert_count; ++local_i) {
        if (!mask_span.is_empty() && !mask_span[local_i]) {
          continue;
        }
        const int vi = bs.vert_offset + local_i;
        float3 target_p = ref_pos[vi];
        int matched_tv = -1;
        if (!tgt_pos.is_empty()) {
          if (local_i < int(tgt_pos.size()) && !mask_span.is_empty()) {
            target_p = tgt_pos[local_i];
            matched_tv = local_i;
          }
          else {
            float best_d2 = cd.search_radius * cd.search_radius;
            int best_t = -1;
            for (const int ti : IndexRange(tgt_pos.size())) {
              const float d2 = math::distance_squared(ref_pos[vi], tgt_pos[ti]);
              if (d2 < best_d2) {
                best_d2 = d2;
                best_t = ti;
              }
            }
            if (best_t < 0) {
              continue;
            }
            target_p = tgt_pos[best_t];
            matched_tv = best_t;
          }
        }
        else if (mask_span.is_empty()) {
          continue;
        }
        BilateralConstraint c;
        c.kind = DeformableConstraintKind::Pin;
        c.constraint_key = cd.constraint_key;
        c.constraint_name = cd.constraint_name;
        c.v0 = vi;
        c.desc_index = cd_idx;
        c.target_vert = matched_tv;
        c.target_pos = target_p;
        c.prev_target_pos = target_p;
        c.stiffness = cd.stiffness;
        c.penalty = cd.stiffness;
        c.damping = cd.damping;
        c.breakable = cd.breakable;
        c.break_threshold = cd.break_threshold;
        st.constraints.append(c);
      }
    }
  }
  else if (cd.kind == DeformableConstraintKind::Attach) {
    const Mesh *target_mesh = cd.target_geometry.get_mesh();
    if (!target_mesh || target_mesh->faces_num == 0) {
      return;
    }
    bke::BVHTreeFromMesh bvh = target_mesh->bvh_corner_tris();
    const Span<float3> tpos = target_mesh->vert_positions();
    const Span<int> t_cverts = target_mesh->corner_verts();
    const Span<int3> t_ctris = target_mesh->corner_tris();
    const float r2 = cd.search_radius * cd.search_radius;
    for (const BodySlice &bs : st.bodies) {
      if (bs.vert_offset + bs.vert_count <= min_new_vert ||
          !match_tag_pattern(cd.body_tag, bs.tag))
      {
        continue;
      }
      const Array<uint8_t> mask_span = lookup_body_mask(bs, cd.selection_attribute);
      const int start_local = std::max(0, min_new_vert - bs.vert_offset);
      for (int local_i = start_local; local_i < bs.vert_count; ++local_i) {
        if (!mask_span.is_empty() && !mask_span[local_i]) {
          continue;
        }
        const int vi = bs.vert_offset + local_i;
        BVHTreeNearest nearest = {};
        nearest.index = -1;
        nearest.dist_sq = r2;
        if (BLI_bvhtree_find_nearest(
                bvh.tree, ref_pos[vi], &nearest, bvh.nearest_callback, &bvh) != -1 &&
            nearest.index >= 0 && nearest.index < int(t_ctris.size()))
        {
          const int3 &ct = t_ctris[nearest.index];
          const float3 a = tpos[t_cverts[ct[0]]];
          const float3 b = tpos[t_cverts[ct[1]]];
          const float3 cc = tpos[t_cverts[ct[2]]];
          float3 bary(1.0f, 0.0f, 0.0f);
          const float3 cp = closest_point_on_triangle(ref_pos[vi], a, b, cc, bary);
          const float3 tn = safe_normalize(math::cross(b - a, cc - a), float3(0.0f, 0.0f, 1.0f));
          BilateralConstraint c;
          c.kind = DeformableConstraintKind::Attach;
          c.constraint_key = cd.constraint_key;
          c.constraint_name = cd.constraint_name;
          c.v0 = vi;
          c.desc_index = cd_idx;
          c.target_tri = nearest.index;
          c.bary = bary;
          c.target_pos = cp;
          c.prev_target_pos = cp;
          c.target_normal = tn;
          c.stiffness = cd.stiffness;
          c.penalty = cd.stiffness;
          c.damping = cd.damping;
          c.slide_on_surface = cd.slide_on_surface;
          c.breakable = cd.breakable;
          c.break_threshold = cd.break_threshold;
          st.constraints.append(c);
        }
      }
    }
  }
  else if (cd.kind == DeformableConstraintKind::Tether) {
    /* One-sided max-distance leash from selected vertices to target mesh or pinned vertices. */
    const Mesh *target_mesh = cd.target_geometry.get_mesh();
    const Span<float3> tgt_pos = target_mesh ? target_mesh->vert_positions() : Span<float3>();
    Vector<int> pinned_anchors;
    if (tgt_pos.is_empty()) {
      for (const int pi : IndexRange(st.inv_mass.size())) {
        if (st.inv_mass[pi] <= 0.0f) {
          pinned_anchors.append(pi);
        }
      }
      for (const BilateralConstraint &bc : st.constraints) {
        if (bc.kind == DeformableConstraintKind::Pin && bc.v0 >= 0) {
          pinned_anchors.append(bc.v0);
        }
      }
    }
    const float max_r2 = (cd.search_radius > 0.0f) ? (cd.search_radius * cd.search_radius) : 1e30f;
    for (const BodySlice &bs : st.bodies) {
      if (bs.vert_offset + bs.vert_count <= min_new_vert ||
          !match_tag_pattern(cd.body_tag, bs.tag))
      {
        continue;
      }
      const Array<uint8_t> mask_span = lookup_body_mask(bs, cd.selection_attribute);
      const int start_local = std::max(0, min_new_vert - bs.vert_offset);
      for (int local_i = start_local; local_i < bs.vert_count; ++local_i) {
        if (!mask_span.is_empty() && !mask_span[local_i]) {
          continue;
        }
        const int vi = bs.vert_offset + local_i;
        if (st.inv_mass[vi] <= 0.0f) {
          continue;
        }
        if (!tgt_pos.is_empty()) {
          float best_d2 = max_r2;
          int best_t = -1;
          for (const int ti : IndexRange(tgt_pos.size())) {
            const float d2 = math::distance_squared(ref_pos[vi], tgt_pos[ti]);
            if (d2 < best_d2) {
              best_d2 = d2;
              best_t = ti;
            }
          }
          if (best_t >= 0) {
            BilateralConstraint c;
            c.kind = DeformableConstraintKind::Tether;
            c.constraint_key = cd.constraint_key;
            c.constraint_name = cd.constraint_name;
            c.v0 = vi;
            c.v1 = -1;
            c.desc_index = cd_idx;
            c.target_vert = best_t;
            c.target_pos = tgt_pos[best_t];
            c.prev_target_pos = tgt_pos[best_t];
            c.rest_length = std::sqrt(best_d2) * std::max(cd.rest_length_scale, 0.01f);
            c.stiffness = cd.stiffness;
            c.penalty = cd.stiffness;
            c.damping = cd.damping;
            c.breakable = cd.breakable;
            c.break_threshold = cd.break_threshold;
            st.constraints.append(c);
          }
        }
        else if (!pinned_anchors.is_empty()) {
          float best_d2 = max_r2;
          int best_a = -1;
          for (const int ai : pinned_anchors) {
            if (ai == vi) {
              continue;
            }
            const float d2 = math::distance_squared(ref_pos[vi], ref_pos[ai]);
            if (d2 < best_d2) {
              best_d2 = d2;
              best_a = ai;
            }
          }
          if (best_a >= 0) {
            BilateralConstraint c;
            c.kind = DeformableConstraintKind::Tether;
            c.constraint_key = cd.constraint_key;
            c.constraint_name = cd.constraint_name;
            c.v0 = vi;
            c.v1 = best_a;
            c.desc_index = cd_idx;
            c.rest_length = std::sqrt(best_d2) * std::max(cd.rest_length_scale, 0.01f);
            c.stiffness = cd.stiffness;
            c.penalty = cd.stiffness;
            c.damping = cd.damping;
            c.breakable = cd.breakable;
            c.break_threshold = cd.break_threshold;
            st.constraints.append(c);
          }
        }
      }
    }
  }
  else if (cd.kind == DeformableConstraintKind::Stitch ||
           cd.kind == DeformableConstraintKind::Distance ||
           cd.kind == DeformableConstraintKind::Glue ||
           cd.kind == DeformableConstraintKind::Weld)
  {
    /* O(N) spatial-hash neighbor query for Stitch / Distance / Glue / Weld. */
    const float sr = std::max(cd.search_radius, 1e-4f);
    const float r2 = sr * sr;
    const float inv_c = 1.0f / sr;
    const int total_v = int(st.pos.size());
    const int max_k = (cd.kind == DeformableConstraintKind::Stitch ||
                       cd.kind == DeformableConstraintKind::Weld) ?
                          1 :
                          std::clamp(cd.max_neighbors, 1, 16);

    Array<uint8_t> eligible_a(total_v, 0);
    Array<uint8_t> eligible_b(total_v, 0);
    bool any_new_eligible = (min_new_vert <= 0);
    for (const BodySlice &bs : st.bodies) {
      const bool match_a = match_tag_pattern(cd.body_tag, bs.tag);
      const bool match_b = match_tag_pattern(cd.target_body_tag, bs.tag);
      if (!match_a && !match_b) {
        continue;
      }
      const Array<uint8_t> mask_span = has_live_mask ? Array<uint8_t>() :
                                                       lookup_body_mask(bs, cd.selection_attribute);
      for (int local_i = 0; local_i < bs.vert_count; ++local_i) {
        const int vi = bs.vert_offset + local_i;
        const bool ok_mask = has_live_mask ?
                                 (live_covered[vi] ? (live_mask[vi] != 0) : true) :
                                 (mask_span.is_empty() || mask_span[local_i] != 0);
        if (min_new_vert > 0) {
          /* Incremental Scheme B binding for newly spawned vertices [min_new_vert, total_v)
           * onto pre-existing particles [0, min_new_vert):
           * - Newly spawned vertices must satisfy `selection_attribute` (e.g. "tip" on new
           *   bridges) and only act as source endpoints.
           * - Pre-existing target vertices (`vi < min_new_vert`) matching `target_body_tag`
           *   (or any existing body when empty) remain valid targets even if an earlier spawned
           *   body with the same tag also carries `selection_attribute` (enabling
           *   multi-generation web-on-web welding onto earlier bridge interior points). */
          if (vi >= min_new_vert) {
            if (ok_mask) {
              if (match_a) {
                eligible_a[vi] = 1;
                any_new_eligible = true;
              }
              else if (match_b) {
                eligible_b[vi] = 1;
                any_new_eligible = true;
              }
            }
          }
          else {
            if (match_b && (!has_live_mask || ok_mask)) {
              eligible_b[vi] = 1;
            }
            if (match_a && !match_b && ok_mask) {
              eligible_a[vi] = 1;
            }
          }
        }
        else if (ok_mask) {
          if (match_a) {
            eligible_a[vi] = 1;
          }
          if (match_b) {
            eligible_b[vi] = 1;
          }
        }
      }
    }
    if (!any_new_eligible) {
      return;
    }

    const uint32_t tsize = 65536u;
    const uint32_t tmask = tsize - 1u;
    auto shash = [](const int cx, const int cy, const int cz, const uint32_t m) -> uint32_t {
      uint32_t hh = (uint32_t(cx) * 73856093u) ^ (uint32_t(cy) * 19349663u) ^
                    (uint32_t(cz) * 83492791u);
      return (hh ^ (hh >> 13)) & m;
    };
    Array<int> head(tsize, -1);
    Array<int> next_v(total_v, -1);
    for (int i = 0; i < total_v; ++i) {
      if (!eligible_a[i] && !eligible_b[i]) {
        continue;
      }
      const float3 &p = ref_pos[i];
      const uint32_t slot = shash(int(std::floor(p.x * inv_c)),
                                  int(std::floor(p.y * inv_c)),
                                  int(std::floor(p.z * inv_c)),
                                  tmask);
      next_v[i] = head[slot];
      head[slot] = i;
    }
    const bool cross_body_only = (cd.kind == DeformableConstraintKind::Stitch ||
                                  cd.kind == DeformableConstraintKind::Glue ||
                                  !cd.target_body_tag.empty());
    const bool cross_island_only = (cd.kind == DeformableConstraintKind::Weld);
    /* For Weld and Stitch, enforce strict 1-to-1 exclusive matching sorted by shortest distance
     * so large Search Radius NEVER collapses multiple vertices onto one target singularity! */
    const bool one_to_one = (cd.kind == DeformableConstraintKind::Weld ||
                             cd.kind == DeformableConstraintKind::Stitch);
    const int i_start = std::max(0, min_new_vert);
    if (one_to_one) {
      struct PairCand {
        int i;
        int j;
        float d2;
      };
      Vector<PairCand> all_pairs;
      for (int i = i_start; i < total_v; ++i) {
        if (!eligible_a[i] && !eligible_b[i]) {
          continue;
        }
        const float3 &pi = ref_pos[i];
        const int cx = int(std::floor(pi.x * inv_c));
        const int cy = int(std::floor(pi.y * inv_c));
        const int cz = int(std::floor(pi.z * inv_c));
        int best_j = -1;
        float best_d2 = r2;
        for (int dz = -1; dz <= 1; ++dz) {
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
              int j = head[shash(cx + dx, cy + dy, cz + dz, tmask)];
              while (j >= 0) {
                const bool order_ok = (min_new_vert > 0) ? (j < min_new_vert) : (j > i);
                const bool pair_matches_tags =
                    (eligible_a[i] && eligible_b[j]) || (eligible_b[i] && eligible_a[j]);
                const bool ok_pair =
                    order_ok && pair_matches_tags &&
                    (!cross_body_only || st.body_id[i] != st.body_id[j]) &&
                    (!cross_island_only ||
                     (i < int(st.island_id.size()) && j < int(st.island_id.size()) ?
                          st.island_id[i] != st.island_id[j] :
                          true));
                if (ok_pair) {
                  const float d2 = math::distance_squared(pi, ref_pos[j]);
                  if (d2 < best_d2) {
                    best_d2 = d2;
                    best_j = j;
                  }
                }
                j = next_v[j];
              }
            }
          }
        }
        if (best_j >= 0) {
          all_pairs.append({i, best_j, best_d2});
        }
      }
      std::sort(all_pairs.begin(),
                all_pairs.end(),
                [](const PairCand &a, const PairCand &b) { return a.d2 < b.d2; });
      Array<uint8_t> used(total_v, 0);
      for (const PairCand &pc_item : all_pairs) {
        if (used[pc_item.i] || used[pc_item.j]) {
          continue;
        }
        if (existing_pairs && existing_pairs->contains(pair_key(pc_item.i, pc_item.j))) {
          used[pc_item.i] = 1;
          used[pc_item.j] = 1;
          continue;
        }
        used[pc_item.i] = 1;
        used[pc_item.j] = 1;
        int va = pc_item.i;
        int vb = pc_item.j;
        if (!cd.affect_target && !eligible_a[va] && eligible_a[vb]) {
          std::swap(va, vb);
        }
        BilateralConstraint c;
        c.kind = cd.kind;
        c.constraint_key = cd.constraint_key;
        c.constraint_name = cd.constraint_name;
        c.v0 = va;
        c.v1 = vb;
        c.desc_index = cd_idx;
        c.rest_length = 0.0f;
        c.stiffness = (cd.kind == DeformableConstraintKind::Weld) ?
                          std::max(cd.stiffness, 1e9f) :
                          cd.stiffness;
        c.penalty = cd.stiffness;
        c.damping = cd.damping;
        c.affect_target = cd.affect_target;
        c.breakable = cd.breakable;
        c.break_threshold = cd.break_threshold;
        st.constraints.append(c);
      }
      return;
    }
    struct NeighborCand {
      int j;
      float d2;
    };
    Vector<NeighborCand> cands;
    for (int i = i_start; i < total_v; ++i) {
      if (!eligible_a[i] && !eligible_b[i]) {
        continue;
      }
      const float3 &pi = ref_pos[i];
      const int cx = int(std::floor(pi.x * inv_c));
      const int cy = int(std::floor(pi.y * inv_c));
      const int cz = int(std::floor(pi.z * inv_c));
      cands.clear();
      for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            int j = head[shash(cx + dx, cy + dy, cz + dz, tmask)];
            while (j >= 0) {
              const bool order_ok = (min_new_vert > 0) ? (j < min_new_vert) : (j > i);
              const bool pair_matches_tags =
                  (eligible_a[i] && eligible_b[j]) || (eligible_b[i] && eligible_a[j]);
              const bool ok_pair =
                  order_ok && pair_matches_tags &&
                  (!cross_body_only || st.body_id[i] != st.body_id[j]) &&
                  (!cross_island_only ||
                   (i < int(st.island_id.size()) && j < int(st.island_id.size()) ?
                        st.island_id[i] != st.island_id[j] :
                        true));
              if (ok_pair) {
                const float d2 = math::distance_squared(pi, ref_pos[j]);
                if (d2 < r2) {
                  cands.append({j, d2});
                }
              }
              j = next_v[j];
            }
          }
        }
      }
      if (cands.is_empty()) {
        continue;
      }
      if (int(cands.size()) > max_k) {
        std::nth_element(
            cands.begin(), cands.begin() + max_k, cands.end(), [](const NeighborCand &a, const NeighborCand &b) {
              return a.d2 < b.d2;
            });
        cands.resize(max_k);
      }
      for (const NeighborCand &nc : cands) {
        if (existing_pairs && existing_pairs->contains(pair_key(i, nc.j))) {
          continue;
        }
        int va = i;
        int vb = nc.j;
        /* For one-way constraints (Affect Target = False), ensure v0 belongs to Body Tag (source)
         * and v1 belongs to Target Body Tag so ONLY Body Tag moves while Target simulates freely. */
        if (!cd.affect_target && !eligible_a[va] && eligible_a[vb]) {
          std::swap(va, vb);
        }
        BilateralConstraint c;
        c.kind = cd.kind;
        c.constraint_key = cd.constraint_key;
        c.constraint_name = cd.constraint_name;
        c.v0 = va;
        c.v1 = vb;
        c.desc_index = cd_idx;
        c.rest_length = (cd.kind == DeformableConstraintKind::Stitch ||
                         cd.kind == DeformableConstraintKind::Weld) ?
                            0.0f :
                            (std::sqrt(nc.d2) * cd.rest_length_scale);
        c.stiffness = (cd.kind == DeformableConstraintKind::Weld) ?
                          std::max(cd.stiffness, 1e9f) :
                          cd.stiffness;
        c.penalty = cd.stiffness;
        c.damping = cd.damping;
        c.affect_target = cd.affect_target;
        c.breakable = cd.breakable;
        c.break_threshold = cd.break_threshold;
        st.constraints.append(c);
      }
    }
  }
}

static void assemble_unified_state(
    UnifiedDeformableState &st,
    const Span<DeformableBodyDesc> bodies,
    const Span<DeformableConstraintDesc> constraints)
{
  clear_unified_state(st);
  for (const DeformableBodyDesc &b : bodies) {
    append_body_to_state(st, b);
  }
  for (const int cd_idx : IndexRange(constraints.size())) {
    append_constraints_for_desc(st, cd_idx, constraints[cd_idx], false);
  }

  build_csr_adjacency(st);
  rebuild_particle_lists(st);
  build_xpbd_constraints_and_coloring(st);
  /* Lazy vertex coloring: only computed if AVBD mode actually runs (saves 100-300ms on XPBD!). */
  st.coloring = VertexColoring{};
  st.gpu_dirty_topology = true;
  st.gpu_dirty_constraints = true;
  st.gpu_init_collider_sides = true;
  st.output_cache_dirty = true;
  st.constraints_cache_dirty = true;
}

/* -------------------------------------------------------------------- */
/** Houdini 22 XPBD Constraint Assembly & Linear-Time Graph Coloring */

static inline int ctz64_nonzero(const uint64_t x)
{
#ifdef _MSC_VER
  unsigned long idx = 0;
  _BitScanForward64(&idx, x);
  return int(idx);
#else
  return __builtin_ctzll(x);
#endif
}

template<typename T, typename GetVertsFn>
static void color_and_sort_xpbd_constraints(const int num_verts,
                                            const Span<float> inv_mass,
                                            Vector<T> &items,
                                            Vector<int> &r_color_offsets,
                                            GetVertsFn &&get_verts)
{
  r_color_offsets.clear();
  const int m = int(items.size());
  if (m == 0) {
    r_color_offsets.append(0);
    return;
  }

  Array<uint64_t> vert_mask_lo(num_verts, 0ULL);
  Array<uint64_t> vert_mask_hi(num_verts, 0ULL);
  Array<int> item_color(m, 0);
  int num_colors = 0;

  for (int i = 0; i < m; ++i) {
    int vs[4] = {-1, -1, -1, -1};
    const int nv = get_verts(items[i], vs);
    uint64_t used_lo = 0ULL;
    uint64_t used_hi = 0ULL;
    for (int k = 0; k < nv; ++k) {
      const int v = vs[k];
      if (v >= 0 && v < num_verts && inv_mass[v] > 0.0f) {
        used_lo |= vert_mask_lo[v];
        used_hi |= vert_mask_hi[v];
      }
    }
    int c = 0;
    if (~used_lo != 0ULL) {
      c = ctz64_nonzero(~used_lo);
    }
    else if (~used_hi != 0ULL) {
      c = 64 + ctz64_nonzero(~used_hi);
    }
    else {
      /* Fallback for ultra-high-valence vertices (>128 incident constraints). */
      c = 127;
    }
    item_color[i] = c;
    num_colors = std::max(num_colors, c + 1);
    for (int k = 0; k < nv; ++k) {
      const int v = vs[k];
      if (v >= 0 && v < num_verts && inv_mass[v] > 0.0f) {
        if (c < 64) {
          vert_mask_lo[v] |= (1ULL << uint64_t(c));
        }
        else if (c < 128) {
          vert_mask_hi[v] |= (1ULL << uint64_t(c - 64));
        }
      }
    }
  }

  r_color_offsets.reinitialize(num_colors + 1);
  r_color_offsets.fill(0);
  for (int i = 0; i < m; ++i) {
    r_color_offsets[item_color[i] + 1]++;
  }
  for (int c = 0; c < num_colors; ++c) {
    r_color_offsets[c + 1] += r_color_offsets[c];
  }

  Vector<int> cursor = r_color_offsets;
  Vector<T> sorted(m);
  for (int i = 0; i < m; ++i) {
    sorted[cursor[item_color[i]]++] = items[i];
  }
  /* Sort constraints within each independent color batch by minimum vertex index so GPU warps
   * access nearby vertex memory addresses (skip O(B log B) sort when already monotonic!). */
  threading::parallel_for(IndexRange(num_colors), 1, [&](const IndexRange crange) {
    auto min_vert = [&](const T &x) -> int {
      int vx[4] = {-1, -1, -1, -1};
      const int nx = get_verts(x, vx);
      int mx = (nx > 0) ? vx[0] : -1;
      for (int k = 1; k < nx; ++k) {
        mx = std::min(mx, vx[k]);
      }
      return mx;
    };
    for (const int c : crange) {
      const int bs = r_color_offsets[c];
      const int be = r_color_offsets[c + 1];
      if (be - bs > 1) {
        bool already_sorted = true;
        int prev_m = min_vert(sorted[bs]);
        for (int idx = bs + 1; idx < be; ++idx) {
          const int cur_m = min_vert(sorted[idx]);
          if (cur_m < prev_m) {
            already_sorted = false;
            break;
          }
          prev_m = cur_m;
        }
        if (!already_sorted) {
          std::sort(sorted.begin() + bs, sorted.begin() + be, [&](const T &a, const T &b) {
            return min_vert(a) < min_vert(b);
          });
        }
      }
    }
  });
  items = std::move(sorted);
}

static void build_xpbd_constraints_and_coloring(UnifiedDeformableState &st)
{
  const int n = int(st.pos.size());
  st.xpbd_edges.clear();
  st.xpbd_bends.clear();
  st.xpbd_tets.clear();
  st.xpbd_edges.reserve(st.cloth_tris.size() * 2 + st.hair_segs.size() * 2);
  st.xpbd_bends.reserve(st.hinges.size());
  st.xpbd_tets.reserve(st.tets.size());

  /* Lookup optional per-vertex Field / Named Attributes per body for edges & bends. */
  struct BodyFieldAttrs {
    VArraySpan<float> stretch;
    VArraySpan<float> compress;
    VArraySpan<float> bend;
    VArraySpan<float> rls;
    VArraySpan<float> tear;
  };
  Array<BodyFieldAttrs> body_attrs(st.bodies.size());
  for (const int bi : IndexRange(st.bodies.size())) {
    if (const Mesh *m = st.bodies[bi].template_geo.get_mesh()) {
      const bke::AttributeAccessor attrs = m->attributes();
      if (const auto a = attrs.lookup<float>("vellum_stretch_stiffness", bke::AttrDomain::Point)) {
        body_attrs[bi].stretch = VArraySpan<float>(a.varray);
      }
      if (const auto a = attrs.lookup<float>("vellum_compress_stiffness", bke::AttrDomain::Point)) {
        body_attrs[bi].compress = VArraySpan<float>(a.varray);
      }
      if (const auto a = attrs.lookup<float>("vellum_bend_stiffness", bke::AttrDomain::Point)) {
        body_attrs[bi].bend = VArraySpan<float>(a.varray);
      }
      if (const auto a = attrs.lookup<float>("vellum_rest_scale", bke::AttrDomain::Point)) {
        body_attrs[bi].rls = VArraySpan<float>(a.varray);
      }
      if (const auto a = attrs.lookup<float>("vellum_tear_threshold", bke::AttrDomain::Point)) {
        body_attrs[bi].tear = VArraySpan<float>(a.varray);
      }
    }
  }

  /* 1. Parallel hash-free extraction of unique DISTANCE edges from Cloth & Balloon triangles
   *    using CSR `vert_tri_offsets` (each undirected edge a < b is emitted once by vertex a,
   *    already sorted by v0 so per-color sorting is skipped!). */
  const bool have_tri_csr = (!st.cloth_tris.is_empty() && int(st.vert_tri_offsets.size()) > n);
  Array<int> edge_offsets;
  if (have_tri_csr) {
    edge_offsets.reinitialize(n + 1);
    edge_offsets.fill(0);
    threading::parallel_for(IndexRange(n), 512, [&](const IndexRange range) {
      Vector<int, 16> nbrs;
      for (const int a : range) {
        const int tb = st.vert_tri_offsets[a];
        const int te = st.vert_tri_offsets[a + 1];
        if (tb == te) {
          continue;
        }
        nbrs.clear();
        for (int e = tb; e < te; ++e) {
          const ClothTriangle &t = st.cloth_tris[st.vert_tri_indices[e]];
          if (t.torn || t.collision_only) {
            continue;
          }
          for (int k = 0; k < 3; ++k) {
            const int b = t.v[k];
            if (b > a && !nbrs.contains(b)) {
              const BodySlice &bs = st.bodies[t.body_index];
              const BodyFieldAttrs &ba = body_attrs[t.body_index];
              const int la = a - bs.vert_offset;
              const int lb = b - bs.vert_offset;
              const bool valid_l = (la >= 0 && la < bs.vert_count && lb >= 0 &&
                                    lb < bs.vert_count);
              const float rls = (valid_l && !ba.rls.is_empty()) ?
                                    std::clamp(0.5f * (ba.rls[la] + ba.rls[lb]), 0.1f, 3.0f) :
                                    std::clamp(bs.rest_length_scale, 0.1f, 3.0f);
              const float rest_l = math::distance(st.rest_pos[a], st.rest_pos[b]) * rls;
              if (rest_l >= 1e-6f) {
                nbrs.append(b);
              }
            }
          }
        }
        edge_offsets[a + 1] = int(nbrs.size());
      }
    });
    for (int i = 0; i < n; ++i) {
      edge_offsets[i + 1] += edge_offsets[i];
    }
    const int total_tri_edges = edge_offsets[n];
    st.xpbd_edges.resize(total_tri_edges);
    threading::parallel_for(IndexRange(n), 512, [&](const IndexRange range) {
      struct NbrInfo {
        int b;
        int body_index;
      };
      Vector<NbrInfo, 16> nbrs;
      for (const int a : range) {
        const int out_base = edge_offsets[a];
        const int out_end = edge_offsets[a + 1];
        if (out_base == out_end) {
          continue;
        }
        const int tb = st.vert_tri_offsets[a];
        const int te = st.vert_tri_offsets[a + 1];
        nbrs.clear();
        for (int e = tb; e < te; ++e) {
          const ClothTriangle &t = st.cloth_tris[st.vert_tri_indices[e]];
          if (t.torn || t.collision_only) {
            continue;
          }
          for (int k = 0; k < 3; ++k) {
            const int b = t.v[k];
            if (b > a) {
              bool dup = false;
              for (const NbrInfo &ni : nbrs) {
                if (ni.b == b) {
                  dup = true;
                  break;
                }
              }
              if (!dup) {
                const BodySlice &bs = st.bodies[t.body_index];
                const BodyFieldAttrs &ba = body_attrs[t.body_index];
                const int la = a - bs.vert_offset;
                const int lb = b - bs.vert_offset;
                const bool valid_l = (la >= 0 && la < bs.vert_count && lb >= 0 &&
                                      lb < bs.vert_count);
                const float rls = (valid_l && !ba.rls.is_empty()) ?
                                      std::clamp(0.5f * (ba.rls[la] + ba.rls[lb]), 0.1f, 3.0f) :
                                      std::clamp(bs.rest_length_scale, 0.1f, 3.0f);
                const float base_l = math::distance(st.rest_pos[a], st.rest_pos[b]);
                const float rest_l = base_l * rls;
                if (rest_l >= 1e-6f) {
                  nbrs.append(NbrInfo{b, t.body_index});
                }
              }
            }
          }
        }
        std::sort(nbrs.begin(), nbrs.end(), [](const NbrInfo &x, const NbrInfo &y) {
          return x.b < y.b;
        });
        const int write_cnt = std::min(int(nbrs.size()), out_end - out_base);
        for (int k = 0; k < write_cnt; ++k) {
          const int b = nbrs[k].b;
          const int body_idx = nbrs[k].body_index;
          const BodySlice &bs = st.bodies[body_idx];
          const BodyFieldAttrs &ba = body_attrs[body_idx];
          const int la = a - bs.vert_offset;
          const int lb = b - bs.vert_offset;
          const bool valid_l = (la >= 0 && la < bs.vert_count && lb >= 0 && lb < bs.vert_count);
          const float rls = (valid_l && !ba.rls.is_empty()) ?
                                std::clamp(0.5f * (ba.rls[la] + ba.rls[lb]), 0.1f, 3.0f) :
                                std::clamp(bs.rest_length_scale, 0.1f, 3.0f);
          const float base_l = math::distance(st.rest_pos[a], st.rest_pos[b]);
          XpbdEdgeConstraint ec;
          ec.v0 = a;
          ec.v1 = b;
          ec.body_index = body_idx;
          ec.base_rest_length = base_l;
          ec.rest_length = base_l * rls;
          ec.stiffness = (valid_l && !ba.stretch.is_empty()) ?
                             std::max(0.5f * (ba.stretch[la] + ba.stretch[lb]), 0.0f) :
                             bs.stretch_stiffness;
          ec.compress_stiffness = (valid_l && !ba.compress.is_empty()) ?
                                      std::max(0.5f * (ba.compress[la] + ba.compress[lb]), 0.0f) :
                                      bs.compress_stiffness;
          ec.damping_ratio = bs.stretch_damping;
          ec.break_threshold = bs.enable_tearing ?
                                   ((valid_l && !ba.tear.is_empty()) ?
                                        std::max(0.5f * (ba.tear[la] + ba.tear[lb]), 1.01f) :
                                        bs.tear_threshold) :
                                   0.0f;
          ec.flags = 0;
          st.xpbd_edges[out_base + k] = ec;
        }
      }
    });
  }

  /* O(valence) read-only check whether (a, b) already exists as a live triangle edge. */
  auto has_tri_edge = [&](const int a, const int b) -> bool {
    if (!have_tri_csr || a < 0 || a >= n || b < 0 || b >= n) {
      return false;
    }
    const int tb = st.vert_tri_offsets[a];
    const int te = st.vert_tri_offsets[a + 1];
    for (int e = tb; e < te; ++e) {
      const ClothTriangle &t = st.cloth_tris[st.vert_tri_indices[e]];
      if (!t.torn && !t.collision_only && (t.v[0] == b || t.v[1] == b || t.v[2] == b)) {
        return true;
      }
    }
    return false;
  };

  /* O(valence) lookup of an existing triangle edge (a, b) in st.xpbd_edges[0..total_tri_edges). */
  auto find_tri_edge = [&](const int a, const int b) -> XpbdEdgeConstraint * {
    if (!have_tri_csr || a < 0 || a >= n || b < 0 || b >= n || a == b) {
      return nullptr;
    }
    const int lo = std::min(a, b);
    const int hi = std::max(a, b);
    const int eb = edge_offsets[lo];
    const int ee = edge_offsets[lo + 1];
    for (int idx = eb; idx < ee; ++idx) {
      if (st.xpbd_edges[idx].v1 == hi) {
        return &st.xpbd_edges[idx];
      }
    }
    return nullptr;
  };

  /* Add missing cross-diagonals for quad faces on Cloth/Balloon meshes so quad grids are 100%
   * isotropic and left-right symmetric (mesh->corner_tris() splits every quad along a single
   * fixed diagonal, causing strong directional bias when pinning opposite corners!).
   * For Cloth bodies ONLY (never Balloon or Softbody), make BOTH diagonals of every quad
   * tension-only (compress_stiffness = 0.0f) while keeping symmetric stretch stiffness and full
   * warp/weft perimeter compression: folding along diagonal 1 shortens diagonal 2 without
   * stretching either diagonal, so zero diagonal compression eliminates fake diagonal bending
   * lock and unlocks isotropic bias/radial wrinkles!
   * CRITICAL FOR TEARING: once vertices split (bs.has_splits), NEVER synthesize diagonals from
   * original pre-split template_geo vertex IDs across a tear! Instead, inspect the live triangle
   * pair (t0, t1) of quad fi: add the live post-split opposite diagonal (u0, u1) ONLY when t0 and
   * t1 are both intact and still share 2 live vertices (not split down their diagonal!). */
  /* Collect quad diagonal pairs ('/' flags=32 and '\' flags=16) separately so structural H/V
   * edges are colored cleanly first (Colors 0..3) and each quad's vertex-disjoint ('/', '\')
   * diagonals are paired side-by-side and automatically packed into the EXACT SAME diagonal
   * colors (eliminating all '/' vs '\' Gauss-Seidel color-order asymmetry!). */
  Vector<XpbdEdgeConstraint> paired_quad_diags;
  bool any_moved_tri_diag = false;

  for (const int bi : IndexRange(st.bodies.size())) {
    const BodySlice &bs = st.bodies[bi];
    if (!ELEM(bs.kind, DeformableBodyKind::Cloth, DeformableBodyKind::Balloon) ||
        bs.vert_count <= 0)
    {
      continue;
    }
    const bool is_cloth = (bs.kind == DeformableBodyKind::Cloth);
    const Mesh *m = bs.template_geo.get_mesh();
    if (!m || m->faces_num <= 0) {
      continue;
    }
    const BodyFieldAttrs &ba = body_attrs[bi];
    const OffsetIndices<int> faces = m->faces();
    const Span<int> cverts = m->corner_verts();
    const bool exact_tri_map = (bs.tri_count == int(m->corner_tris().size()));
    int face_tri_cursor = 0;

    auto resolve_local_attr_idx = [&](const int gv, const IndexRange f) -> int {
      const int direct_l = gv - bs.vert_offset;
      if (direct_l >= 0 && direct_l < bs.vert_count) {
        return direct_l;
      }
      const float3 &rp = st.rest_pos[gv];
      int best_l = std::clamp(cverts[f[0]], 0, bs.vert_count - 1);
      float best_d2 = 1e30f;
      for (int k = 0; k < int(f.size()); ++k) {
        const int cl = cverts[f[k]];
        if (cl >= 0 && cl < bs.vert_count) {
          const float d2 = math::distance_squared(rp, st.rest_pos[bs.vert_offset + cl]);
          if (d2 < best_d2) {
            best_d2 = d2;
            best_l = cl;
          }
        }
      }
      return best_l;
    };

    auto mark_cloth_tri_diag = [&](const int a, const int b) {
      if (XpbdEdgeConstraint *tri_e = find_tri_edge(a, b)) {
        if (tri_e->body_index == bi && tri_e->v0 >= 0) {
          if (is_cloth) {
            /* bit 5 (32) = Cloth quad triangulation diagonal: tension-only (compress_stiffness=0)
             * matching the synthetic cross-diagonal (flags=16) for 100% left-right symmetry. */
            tri_e->compress_stiffness = 0.0f;
            tri_e->flags |= 32;
          }
          paired_quad_diags.append(*tri_e);
          tri_e->v0 = -1;
          any_moved_tri_diag = true;
        }
      }
    };

    auto append_quad_diag = [&](const int a, const int b, const int la, const int lb) {
      if (a < 0 || b < 0 || a == b) {
        return;
      }
      if (XpbdEdgeConstraint *tri_e = find_tri_edge(a, b)) {
        if (tri_e->body_index == bi && tri_e->v0 >= 0) {
          if (is_cloth) {
            tri_e->compress_stiffness = 0.0f;
            tri_e->flags |= 32;
          }
          paired_quad_diags.append(*tri_e);
          tri_e->v0 = -1;
          any_moved_tri_diag = true;
        }
        return;
      }
      if (has_tri_edge(a, b)) {
        return;
      }
      const float rls = !ba.rls.is_empty() ?
                            std::clamp(0.5f * (ba.rls[la] + ba.rls[lb]), 0.1f, 3.0f) :
                            std::clamp(bs.rest_length_scale, 0.1f, 3.0f);
      const float base_l = math::distance(st.rest_pos[a], st.rest_pos[b]);
      const float rest_l = base_l * rls;
      if (rest_l < 1e-6f) {
        return;
      }
      XpbdEdgeConstraint e;
      e.v0 = std::min(a, b);
      e.v1 = std::max(a, b);
      e.body_index = bi;
      e.base_rest_length = base_l;
      e.rest_length = rest_l;
      e.stiffness = !ba.stretch.is_empty() ?
                        std::max(0.5f * (ba.stretch[la] + ba.stretch[lb]), 0.0f) :
                        bs.stretch_stiffness;
      e.compress_stiffness = is_cloth ?
                                 0.0f :
                                 (!ba.compress.is_empty() ?
                                      std::max(0.5f * (ba.compress[la] + ba.compress[lb]), 0.0f) :
                                      bs.compress_stiffness);
      e.damping_ratio = bs.stretch_damping;
      e.break_threshold = bs.enable_tearing ?
                              (!ba.tear.is_empty() ?
                                   std::max(0.5f * (ba.tear[la] + ba.tear[lb]), 1.01f) :
                                   bs.tear_threshold) :
                              0.0f;
      /* bit 4 (16) = synthetic quad cross-diagonal: solved in elastic XPBD, skipped in EE hash! */
      e.flags = 16;
      paired_quad_diags.append(e);
    };

    for (const int fi : faces.index_range()) {
      const IndexRange f = faces[fi];
      const int f_tris = std::max(0, int(f.size()) - 2);
      const int cur_tri_off = face_tri_cursor;
      face_tri_cursor += f_tris;
      if (f.size() != 4) {
        continue;
      }

      if (!bs.has_splits) {
        const int lc[4] = {cverts[f[0]], cverts[f[1]], cverts[f[2]], cverts[f[3]]};
        if (lc[0] == lc[1] || lc[1] == lc[2] || lc[2] == lc[3] || lc[3] == lc[0] ||
            lc[0] == lc[2] || lc[1] == lc[3])
        {
          continue;
        }
        const int diags[2][2] = {
            {lc[0], lc[2]},
            {lc[1], lc[3]},
        };
        for (int d = 0; d < 2; ++d) {
          const int la = diags[d][0];
          const int lb = diags[d][1];
          if (la < 0 || la >= bs.vert_count || lb < 0 || lb >= bs.vert_count || la == lb) {
            continue;
          }
          append_quad_diag(bs.vert_offset + la, bs.vert_offset + lb, la, lb);
        }
      }
      else if (exact_tri_map && cur_tri_off + 1 < bs.tri_count) {
        const ClothTriangle &t0 = st.cloth_tris[bs.tri_offset + cur_tri_off + 0];
        const ClothTriangle &t1 = st.cloth_tris[bs.tri_offset + cur_tri_off + 1];
        if (t0.torn || t1.torn) {
          continue;
        }
        int shared_cnt = 0;
        int shared_v[2] = {-1, -1};
        int u0 = -1;
        int u1 = -1;
        for (int k0 = 0; k0 < 3; ++k0) {
          const int v0 = t0.v[k0];
          if (v0 == t1.v[0] || v0 == t1.v[1] || v0 == t1.v[2]) {
            if (shared_cnt < 2) {
              shared_v[shared_cnt] = v0;
            }
            ++shared_cnt;
          }
          else {
            u0 = v0;
          }
        }
        for (int k1 = 0; k1 < 3; ++k1) {
          const int v1 = t1.v[k1];
          if (v1 != t0.v[0] && v1 != t0.v[1] && v1 != t0.v[2]) {
            u1 = v1;
          }
        }
        if (shared_cnt == 2 && u0 >= 0 && u1 >= 0 && u0 != u1) {
          if (shared_v[0] >= 0 && shared_v[1] >= 0 && shared_v[0] != shared_v[1]) {
            mark_cloth_tri_diag(shared_v[0], shared_v[1]);
          }
          const int la = resolve_local_attr_idx(u0, f);
          const int lb = resolve_local_attr_idx(u1, f);
          append_quad_diag(u0, u1, la, lb);
        }
      }
      else {
        const int lc[4] = {cverts[f[0]], cverts[f[1]], cverts[f[2]], cverts[f[3]]};
        bool quad_intact = true;
        int gc[4] = {-1, -1, -1, -1};
        for (int k = 0; k < 4; ++k) {
          if (lc[k] < 0 || lc[k] >= bs.vert_count) {
            quad_intact = false;
            break;
          }
          gc[k] = bs.vert_offset + lc[k];
          if (st.torn_flag[gc[k]] != 0) {
            quad_intact = false;
            break;
          }
        }
        if (quad_intact) {
          for (int k = 0; k < 4; ++k) {
            if (!has_tri_edge(gc[k], gc[(k + 1) & 3])) {
              quad_intact = false;
              break;
            }
          }
        }
        if (quad_intact) {
          append_quad_diag(gc[0], gc[2], lc[0], lc[2]);
          append_quad_diag(gc[1], gc[3], lc[1], lc[3]);
        }
      }
    }
  }

  if (any_moved_tri_diag) {
    int write_i = 0;
    for (int read_i = 0; read_i < int(st.xpbd_edges.size()); ++read_i) {
      if (st.xpbd_edges[read_i].v0 >= 0) {
        if (write_i != read_i) {
          st.xpbd_edges[write_i] = st.xpbd_edges[read_i];
        }
        ++write_i;
      }
    }
    st.xpbd_edges.resize(write_i);
  }
  if (!paired_quad_diags.is_empty()) {
    st.xpbd_edges.reserve(st.xpbd_edges.size() + paired_quad_diags.size());
    for (const XpbdEdgeConstraint &qd : paired_quad_diags) {
      st.xpbd_edges.append(qd);
    }
  }

  /* Add Hair stretch + 2-hop bending distance constraints (bit 3 = hair edge for endpoint EE!). */
  for (const HairSegment &seg : st.hair_segs) {
    XpbdEdgeConstraint e;
    e.v0 = seg.v0;
    e.v1 = seg.v1;
    e.body_index = seg.body_index;
    e.base_rest_length = std::max(math::distance(st.rest_pos[seg.v0], st.rest_pos[seg.v1]), 1e-5f);
    e.rest_length = seg.rest_length;
    e.stiffness = seg.stretch_stiffness;
    e.compress_stiffness = seg.stretch_stiffness;
    e.damping_ratio = 0.01f;
    e.flags = 8; /* bit 3 = hair/strand edge (allows endpoint-to-segment EE self-collision) */
    st.xpbd_edges.append(e);
    if (seg.next_seg >= 0 && seg.bend_stiffness > 0.0f) {
      const HairSegment &nxt = st.hair_segs[seg.next_seg];
      const float rl2 = math::distance(st.rest_pos[seg.v0], st.rest_pos[nxt.v1]);
      if (rl2 > 1e-6f) {
        const float rls_b = (seg.body_index >= 0 && seg.body_index < int(st.bodies.size())) ?
                                std::clamp(st.bodies[seg.body_index].rest_length_scale,
                                           0.1f,
                                           3.0f) :
                                1.0f;
        XpbdEdgeConstraint eb;
        eb.v0 = seg.v0;
        eb.v1 = nxt.v1;
        eb.body_index = seg.body_index;
        eb.base_rest_length = rl2;
        eb.rest_length = rl2 * rls_b;
        /* Scale 2-hop XPBD hair bending stiffness into natural flexible filament range! */
        const float hair_bend_k = seg.bend_stiffness * 0.005f;
        eb.stiffness = hair_bend_k;
        eb.compress_stiffness = hair_bend_k;
        eb.damping_ratio = 0.05f;
        eb.flags = 4;
        st.xpbd_edges.append(eb);
      }
    }
  }

  /* 2. Parallel conversion of DihedralHinges into exact Houdini BEND constraints (v0,v1=wings; v2,v3=edge).
   *    Validate live triangle connectivity after tearing so zero cross-crack hinges ever survive! */
  const int total_tris = int(st.cloth_tris.size());
  const int num_hinges = int(st.hinges.size());
  if (num_hinges > 0) {
    Array<XpbdBendConstraint> tmp_bends(num_hinges);
    Array<uint8_t> bend_valid(num_hinges, 0);
    threading::parallel_for(IndexRange(num_hinges), 512, [&](const IndexRange range) {
      auto in_tri = [](const ClothTriangle &t, const int v) {
        return t.v[0] == v || t.v[1] == v || t.v[2] == v;
      };
      for (const int hi : range) {
        DihedralHinge &hg = st.hinges[hi];
        if (!hg.active || hg.stiffness <= 0.0f) {
          continue;
        }
        if (hg.tri0 >= 0 && hg.tri0 < total_tris && hg.tri1 >= 0 && hg.tri1 < total_tris) {
          const ClothTriangle &t0 = st.cloth_tris[hg.tri0];
          const ClothTriangle &t1 = st.cloth_tris[hg.tri1];
          bool valid_topo = (!t0.torn && !t1.torn);
          if (valid_topo) {
            if (hg.quad_split_kind == 2) {
              /* Cross-diagonal '\' hinge: wings (v2, v3) form the shared diagonal of t0, t1. */
              valid_topo = in_tri(t0, hg.v[2]) && in_tri(t0, hg.v[3]) && in_tri(t1, hg.v[2]) &&
                           in_tri(t1, hg.v[3]) &&
                           ((in_tri(t0, hg.v[0]) && in_tri(t1, hg.v[1])) ||
                            (in_tri(t0, hg.v[1]) && in_tri(t1, hg.v[0])));
            }
            else if (hg.quad_split_kind == 3) {
              /* Quad shared axis-edge hinge: (v0, v1) is shared edge of t0 and t1. */
              valid_topo = in_tri(t0, hg.v[0]) && in_tri(t0, hg.v[1]) && in_tri(t1, hg.v[0]) &&
                           in_tri(t1, hg.v[1]);
            }
            else {
              valid_topo = in_tri(t0, hg.v[0]) && in_tri(t0, hg.v[1]) && in_tri(t1, hg.v[0]) &&
                           in_tri(t1, hg.v[1]) && in_tri(t0, hg.v[2]) && in_tri(t1, hg.v[3]);
            }
          }
          if (!valid_topo) {
            hg.active = false;
            continue;
          }
        }
        const int p0_i = hg.v[2];
        const int p1_i = hg.v[3];
        const int p2_i = hg.v[0];
        const int p3_i = hg.v[1];
        const float3 p0 = st.rest_pos[p0_i];
        const float3 p1 = st.rest_pos[p1_i];
        const float3 p2 = st.rest_pos[p2_i];
        const float3 p3 = st.rest_pos[p3_i];
        const float3 e = p3 - p2;
        const float elen = math::length(e);
        const float3 n1_r = math::cross(p3 - p0, p2 - p0);
        const float3 n2_r = math::cross(p2 - p1, p3 - p1);
        const float n1l2 = math::dot(n1_r, n1_r);
        const float n2l2 = math::dot(n2_r, n2_r);
        if (elen < 1e-7f || n1l2 < 1e-12f || n2l2 < 1e-12f) {
          continue;
        }
        const float3 n1 = n1_r / std::sqrt(n1l2);
        const float3 n2 = n2_r / std::sqrt(n2l2);
        const float phi = std::atan2(math::dot(math::cross(n1, n2), e / elen),
                                     std::clamp(math::dot(n1, n2), -1.0f, 1.0f));

        XpbdBendConstraint bc;
        bc.v0 = p0_i;
        bc.v1 = p1_i;
        bc.v2 = p2_i;
        bc.v3 = p3_i;
        bc.tri0 = hg.tri0;
        bc.tri1 = hg.tri1;
        bc.body_index = hg.body_index;
        bc.quad_split_kind = hg.quad_split_kind;
        bc.rest_angle_rad = phi;
        const BodySlice &hbs = st.bodies[hg.body_index];
        const BodyFieldAttrs &hba = body_attrs[hg.body_index];
        const int le0 = p2_i - hbs.vert_offset;
        const int le1 = p3_i - hbs.vert_offset;
        const float split_scale = (hg.quad_split_kind != 0) ? 0.5f : 1.0f;
        bc.stiffness = (!hba.bend.is_empty() && le0 >= 0 && le0 < hbs.vert_count && le1 >= 0 &&
                        le1 < hbs.vert_count) ?
                           (std::max(0.5f * (hba.bend[le0] + hba.bend[le1]), 0.0f) * split_scale) :
                           hg.stiffness;
        bc.damping_ratio = hg.damping;
        bc.active = 1;
        tmp_bends[hi] = bc;
        bend_valid[hi] = 1;
      }
    });
    for (int hi = 0; hi < num_hinges; ++hi) {
      if (bend_valid[hi] != 0) {
        st.xpbd_bends.append(tmp_bends[hi]);
      }
    }
  }

  /* 3. Convert SoftbodyTets into exact Houdini TETARAPNORMVOL constraints. */
  for (const SoftbodyTet &tet : st.tets) {
    if (tet.torn) {
      continue;
    }
    const BodySlice &bs = st.bodies[tet.body_index];
    int v0 = tet.v[0], v1 = tet.v[1], v2 = tet.v[2], v3 = tet.v[3];
    float3 p0 = st.rest_pos[v0];
    float3 p1 = st.rest_pos[v1];
    float3 p2 = st.rest_pos[v2];
    float3 p3 = st.rest_pos[v3];
    if (bs.softbody_mode == DeformableSoftbodyMode::TetFiber &&
        std::fabs(bs.fiber_contraction - 1.0f) > 1e-4f)
    {
      const float fc = std::clamp(bs.fiber_contraction, 0.25f, 3.0f);
      const float inv_lat = 1.0f / std::sqrt(fc);
      const float3 c_tet = (p0 + p1 + p2 + p3) * 0.25f;
      auto scale_f = [&](const float3 &p) -> float3 {
        const float3 d = p - c_tet;
        return c_tet + float3(d.x * inv_lat, d.y * inv_lat, d.z * fc);
      };
      p0 = scale_f(p0);
      p1 = scale_f(p1);
      p2 = scale_f(p2);
      p3 = scale_f(p3);
    }
    /* Ensure Houdini volume sign convention: dot(cross(p2 - p0, p1 - p0), p3 - p0) > 0. */
    float vol6 = math::dot(math::cross(p2 - p0, p1 - p0), p3 - p0);
    if (vol6 < 0.0f) {
      std::swap(v1, v2);
      std::swap(p1, p2);
      vol6 = -vol6;
    }
    if (vol6 < 1e-10f) {
      continue;
    }
    /* Compute exact row-major 3x3 inverse of Ds = [p0 - p3, p1 - p3, p2 - p3]. */
    const float3 c0 = p0 - p3;
    const float3 c1 = p1 - p3;
    const float3 c2 = p2 - p3;
    const float det = math::dot(c0, math::cross(c1, c2));
    if (std::abs(det) < 1e-10f) {
      continue;
    }
    const float inv_det = 1.0f / det;
    const float3 r0 = math::cross(c1, c2) * inv_det;
    const float3 r1 = math::cross(c2, c0) * inv_det;
    const float3 r2 = math::cross(c0, c1) * inv_det;

    XpbdTetArapConstraint xt;
    xt.v0 = v0;
    xt.v1 = v1;
    xt.v2 = v2;
    xt.v3 = v3;
    xt.body_index = tet.body_index;
    xt.dm_inv[0] = r0.x;
    xt.dm_inv[1] = r0.y;
    xt.dm_inv[2] = r0.z;
    xt.dm_inv[3] = r1.x;
    xt.dm_inv[4] = r1.y;
    xt.dm_inv[5] = r1.z;
    xt.dm_inv[6] = r2.x;
    xt.dm_inv[7] = r2.y;
    xt.dm_inv[8] = r2.z;
    xt.rest_volume = vol6 / 6.0f;
    xt.stiffness = bs.softbody_stiffness;
    xt.vol_stiffness = bs.preserve_volume ? 1e35f : 0.0f;
    xt.damping_ratio = bs.stretch_damping;
    xt.rot_quat = float4(0.0f, 0.0f, 0.0f, 1.0f);
    xt.flags = bs.preserve_volume ? 2 : 0;
    st.xpbd_tets.append(xt);
  }

  /* 4. Linear-time greedy graph coloring in parallel across constraint families! */
  st.xpbd_cons_color_indices.reinitialize(st.constraints.size());
  for (int i = 0; i < int(st.constraints.size()); ++i) {
    st.xpbd_cons_color_indices[i] = i;
  }
  const bool parallel_color = (st.xpbd_edges.size() + st.xpbd_bends.size() + st.xpbd_tets.size() >
                               2048);
  threading::parallel_invoke(
      parallel_color,
      [&]() {
        color_and_sort_xpbd_constraints(
            n, st.inv_mass, st.xpbd_edges, st.xpbd_edge_color_offsets,
            [](const XpbdEdgeConstraint &e, int vs[4]) {
              vs[0] = e.v0;
              vs[1] = e.v1;
              return 2;
            });
      },
      [&]() {
        color_and_sort_xpbd_constraints(
            n, st.inv_mass, st.xpbd_bends, st.xpbd_bend_color_offsets,
            [](const XpbdBendConstraint &b, int vs[4]) {
              vs[0] = b.v0;
              vs[1] = b.v1;
              vs[2] = b.v2;
              vs[3] = b.v3;
              return 4;
            });
      },
      [&]() {
        color_and_sort_xpbd_constraints(
            n, st.inv_mass, st.xpbd_tets, st.xpbd_tet_color_offsets,
            [](const XpbdTetArapConstraint &t, int vs[4]) {
              vs[0] = t.v0;
              vs[1] = t.v1;
              vs[2] = t.v2;
              vs[3] = t.v3;
              return 4;
            });
      },
      [&]() {
        color_and_sort_xpbd_constraints(
            n, st.inv_mass, st.xpbd_cons_color_indices, st.xpbd_cons_color_offsets,
            [&](const int ci, int vs[4]) {
              vs[0] = st.constraints[ci].v0;
              if (st.constraints[ci].v1 >= 0) {
                vs[1] = st.constraints[ci].v1;
                return 2;
              }
              return 1;
            });
      });

  /* Build CSR vertex -> xpbd_edge adjacency (after color-sorting!) for Unified AVBD 3x3 Newton. */
  st.vert_xpbd_edge_offsets.reinitialize(n + 1);
  st.vert_xpbd_edge_offsets.fill(0);
  for (const int ei : IndexRange(st.xpbd_edges.size())) {
    const XpbdEdgeConstraint &e = st.xpbd_edges[ei];
    if ((e.flags & 1) == 0) {
      if (e.v0 >= 0 && e.v0 < n) {
        st.vert_xpbd_edge_offsets[e.v0 + 1]++;
      }
      if (e.v1 >= 0 && e.v1 < n) {
        st.vert_xpbd_edge_offsets[e.v1 + 1]++;
      }
    }
  }
  for (int v = 0; v < n; ++v) {
    st.vert_xpbd_edge_offsets[v + 1] += st.vert_xpbd_edge_offsets[v];
  }
  st.vert_xpbd_edge_indices.reinitialize(st.vert_xpbd_edge_offsets.last());
  Vector<int> ecur = st.vert_xpbd_edge_offsets;
  for (const int ei : IndexRange(st.xpbd_edges.size())) {
    const XpbdEdgeConstraint &e = st.xpbd_edges[ei];
    if ((e.flags & 1) == 0) {
      if (e.v0 >= 0 && e.v0 < n) {
        st.vert_xpbd_edge_indices[ecur[e.v0]++] = ei;
      }
      if (e.v1 >= 0 && e.v1 < n) {
        st.vert_xpbd_edge_indices[ecur[e.v1]++] = ei;
      }
    }
  }
}

/* -------------------------------------------------------------------- */
/** Upgraded Multi-Threaded CPU Fallback Solver */

struct CpuRbdWrenchCollector {
  std::mutex mu;
  std::vector<coupling::CouplingBodyWrench> impulses;

  void init(const int32_t num_bodies, const Span<coupling::CouplingVec3> coms)
  {
    impulses.assign(size_t(std::max(num_bodies, 0)), coupling::CouplingBodyWrench{});
    for (int32_t b = 0; b < num_bodies; ++b) {
      impulses[size_t(b)].collider_id = b;
      if (b < coms.size()) {
        impulses[size_t(b)].com = coms[b];
      }
    }
  }

  void add(const int32_t bid,
           const float3 &contact_pos,
           const float3 &body_com,
           const float3 &dx_particle,
           const float mass_i,
           const float inv_h)
  {
    if (bid < 0 || size_t(bid) >= impulses.size() || mass_i <= 0.0f || inv_h <= 0.0f) {
      return;
    }
    const float dx2 = math::length_squared(dx_particle);
    if (dx2 <= 1e-14f || !std::isfinite(dx2)) {
      return;
    }
    const float3 J = dx_particle * (-mass_i * inv_h);
    const float3 r = contact_pos - body_com;
    const float3 tau = math::cross(r, J);
    std::lock_guard<std::mutex> lock(mu);
    coupling::CouplingBodyWrench &w = impulses[size_t(bid)];
    w.contact_count++;
    w.force.x += J.x;
    w.force.y += J.y;
    w.force.z += J.z;
    w.torque.x += tau.x;
    w.torque.y += tau.y;
    w.torque.z += tau.z;
  }

  void finalize(const float macro_dt, std::vector<coupling::CouplingBodyWrench> &r_out) const
  {
    if (macro_dt <= 1e-8f) {
      return;
    }
    const float inv_dt = 1.0f / std::max(macro_dt, 1.0e-5f);
    for (const coupling::CouplingBodyWrench &acc : impulses) {
      if (acc.contact_count > 0 && std::isfinite(acc.force.x) && std::isfinite(acc.force.y) &&
          std::isfinite(acc.force.z) && std::isfinite(acc.torque.x) &&
          std::isfinite(acc.torque.y) && std::isfinite(acc.torque.z))
      {
        coupling::CouplingBodyWrench w = acc;
        w.force.x *= inv_dt;
        w.force.y *= inv_dt;
        w.force.z *= inv_dt;
        w.torque.x *= inv_dt;
        w.torque.y *= inv_dt;
        w.torque.z *= inv_dt;
        r_out.push_back(w);
      }
    }
  }
};

static void ensure_coupling_arrays(UnifiedDeformableState &st)
{
  const int n = int(st.pos.size());
  if (int(st.wetness.size()) != n) {
    st.wetness.resize(n, 0.0f);
  }
  if (int(st.temperature.size()) != n) {
    st.temperature.resize(n, 0.0f);
  }
  if (int(st.char_amount.size()) != n) {
    st.char_amount.resize(n, 0.0f);
  }
}

static bool compute_host_fluid_pyro_coupling(UnifiedDeformableState &st,
                                             const float delta_time,
                                             const DeformableCouplingInputs *coupling_in,
                                             DeformableCouplingOutputs *coupling_out,
                                             const bool sample_flip_on_cpu,
                                             const bool sample_pyro_on_cpu,
                                             Vector<cuda::DeformableCudaVec3> &r_host_forces,
                                             bool &r_edges_modified)
{
  r_host_forces.clear();
  r_edges_modified = false;
  if (coupling_in == nullptr || st.pos.is_empty()) {
    return false;
  }
  const bool do_flip = sample_flip_on_cpu && coupling_in->flip_field != nullptr &&
                       coupling_in->flip_field->valid && !coupling_in->flip_field->on_device &&
                       coupling_in->flip_field->num_tiles > 0 &&
                       coupling_in->flip_field->tile_coords != nullptr;
  const bool do_pyro = sample_pyro_on_cpu && coupling_in->pyro_field != nullptr &&
                       coupling_in->pyro_field->valid && !coupling_in->pyro_field->on_device &&
                       coupling_in->pyro_field->num_tiles > 0 &&
                       coupling_in->pyro_field->tile_coords != nullptr;
  if (!do_flip && !do_pyro) {
    return false;
  }

  ensure_coupling_arrays(st);
  const int n = int(st.pos.size());
  const float macro_dt = std::max(delta_time, 1e-6f);
  r_host_forces.resize(n, cuda::DeformableCudaVec3{0.0f, 0.0f, 0.0f});

  std::vector<coupling::CouplingVec3> q_pos(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    q_pos[size_t(i)] = coupling::CouplingVec3{st.pos[i].x, st.pos[i].y, st.pos[i].z};
  }

  if (do_flip) {
    const auto &fv = *coupling_in->flip_field;
    std::vector<coupling::CouplingVec3> f_vel(static_cast<size_t>(n));
    std::vector<coupling::CouplingVec3> f_grad_p(static_cast<size_t>(n));
    std::vector<float> f_liq(static_cast<size_t>(n), 0.0f);
    coupling::sample_field_view_on_cpu(
        fv, q_pos.data(), size_t(n), f_vel.data(), f_grad_p.data(), f_liq.data(), nullptr);

    std::vector<coupling::CouplingVec3> q_above(static_cast<size_t>(n));
    std::vector<coupling::CouplingVec3> q_below(static_cast<size_t>(n));
    std::vector<coupling::CouplingVec3> q_top(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      q_above[size_t(i)] = coupling::CouplingVec3{
          q_pos[size_t(i)].x, q_pos[size_t(i)].y, q_pos[size_t(i)].z + 0.6f * fv.dx};
      q_below[size_t(i)] = coupling::CouplingVec3{
          q_pos[size_t(i)].x, q_pos[size_t(i)].y, q_pos[size_t(i)].z - 0.6f * fv.dx};
      q_top[size_t(i)] = coupling::CouplingVec3{
          q_pos[size_t(i)].x, q_pos[size_t(i)].y, q_pos[size_t(i)].z + 1.5f * fv.dx};
    }
    std::vector<float> liq_above(static_cast<size_t>(n), 0.0f);
    std::vector<float> liq_below(static_cast<size_t>(n), 0.0f);
    std::vector<float> liq_top(static_cast<size_t>(n), 0.0f);
    if (fv.phi_surface != nullptr) {
      coupling::sample_field_view_on_cpu(
          fv, q_above.data(), size_t(n), nullptr, nullptr, liq_above.data(), nullptr);
      coupling::sample_field_view_on_cpu(
          fv, q_below.data(), size_t(n), nullptr, nullptr, liq_below.data(), nullptr);
      coupling::sample_field_view_on_cpu(
          fv, q_top.data(), size_t(n), nullptr, nullptr, liq_top.data(), nullptr);
    }

    const float rho = (fv.fluid_density > 0.0f) ? fv.fluid_density : 1000.0f;
    const bool has_thin_cloth_scene = !st.cloth_tris.is_empty() && st.tets.is_empty() &&
                                      st.balloons.is_empty();
    float rep_cloth_density = 500.0f;
    if (!st.bodies.is_empty()) {
      for (const BodySlice &bd : st.bodies) {
        if (bd.kind == DeformableBodyKind::Cloth || bd.kind == DeformableBodyKind::Balloon) {
          rep_cloth_density = std::max(bd.density, 1e-3f);
          break;
        }
      }
    }
    for (int i = 0; i < n; ++i) {
      const float im = st.inv_mass[i];
      if (im <= 0.0f) {
        continue;
      }
      const bool thin_cloth = has_thin_cloth_scene &&
                              (st.is_grain_flag.is_empty() || st.is_grain_flag[i] == 0);
      const float body_dens = (i < int(st.body_id.size()) && st.body_id[i] >= 0 &&
                               st.body_id[i] < int(st.bodies.size())) ?
                                  std::max(st.bodies[st.body_id[i]].density, 1e-3f) :
                                  rep_cloth_density;
      const float liq = f_liq[size_t(i)];
      if (liq <= 1e-4f) {
        st.wetness[i] = std::max(0.0f, st.wetness[i] - 0.05f * coupling_in->wetness_rate * macro_dt);
        continue;
      }
      st.wetness[i] = std::min(1.0f, st.wetness[i] + coupling_in->wetness_rate * liq * macro_dt);
      const float m_eff = (1.0f / im) * (1.0f + 0.35f * st.wetness[i]);
      const float r = std::max(st.radius[i], 0.01f);
      const float edge_l = (i < int(st.rest_edge_len.size())) ?
                               std::max(st.rest_edge_len[i], 0.01f) :
                               (2.0f * r);
      const float area = std::max(edge_l * edge_l, 3.14159265f * r * r);
      const float vol = std::max((4.0f / 3.0f) * 3.14159265f * r * r * r, m_eff / 1200.0f);
      const float3 v_f(f_vel[size_t(i)].x, f_vel[size_t(i)].y, f_vel[size_t(i)].z);
      const float3 v_rel = v_f - st.vel[i];
      const float speed = math::length(v_rel);

      /* Unconditionally stable implicit exponential drag converted to effective average force. */
      float3 f_drag(0.0f);
      if (coupling_in->porous_drag > 0.0f && speed > 1e-5f) {
        const float drag_scale = thin_cloth ? 0.12f : 1.0f;
        const float k_drag = liq * coupling_in->porous_drag * drag_scale *
                             (0.5f * rho * area * speed + 0.02f * r);
        float alpha_drag = 1.0f - std::exp(-std::min((k_drag / std::max(m_eff, 1e-6f)) * macro_dt,
                                                     50.0f));
        if (thin_cloth) {
          alpha_drag = std::min(alpha_drag, 0.35f);
        }
        f_drag = v_rel * (m_eff * alpha_drag / macro_dt);
      }

      /* Unified hydrostatic physics:
       * - Case 1 (phi_above < 0 && phi_below >= 0): water above, air below -> downward weight only.
       * - Case 2 (phi_below < 0): resting on or submerged in water -> real Archimedes buoyancy. */
      float3 f_buoy(0.0f);
      const bool water_above = (fv.phi_surface != nullptr && liq_above[size_t(i)] > 0.5f);
      const bool water_below = (fv.phi_surface == nullptr || liq_below[size_t(i)] > 0.5f);
      if (water_above && !water_below) {
        const float dh_water = (liq + 1.5f * liq_top[size_t(i)]) * fv.dx;
        const float m_water = rho * dh_water * area;
        const float f_w_z = -m_water * 9.80665f * (m_eff / std::max(m_eff + m_water, 1e-6f));
        f_buoy = float3(0.0f, 0.0f, f_w_z);
      }
      else if (water_below && coupling_in->buoyancy_scale > 0.0f) {
        if (thin_cloth) {
          const float f_b_z = (rho / body_dens) * m_eff * 9.80665f * liq *
                              coupling_in->buoyancy_scale;
          f_buoy = float3(0.0f, 0.0f, f_b_z);
        }
        else {
          const float3 grad_p(f_grad_p[size_t(i)].x, f_grad_p[size_t(i)].y, f_grad_p[size_t(i)].z);
          f_buoy = (float3(0.0f, 0.0f, rho * 9.80665f) - grad_p) *
                   (liq * coupling_in->buoyancy_scale * vol);
          const float max_buoy = 20.0f * m_eff;
          const float blen = math::length(f_buoy);
          if (blen > max_buoy && blen > 1e-8f) {
            f_buoy *= (max_buoy / blen);
          }
        }
      }
      const float3 f_tot = f_drag + f_buoy;
      if (std::isfinite(f_tot.x) && std::isfinite(f_tot.y) && std::isfinite(f_tot.z)) {
        r_host_forces[i].x += f_tot.x;
        r_host_forces[i].y += f_tot.y;
        r_host_forces[i].z += f_tot.z;
        const float3 f_dep = thin_cloth ? (f_drag * 0.25f) : f_tot;
        if (coupling_out != nullptr && math::length_squared(f_dep) > 1e-10f) {
          coupling::CouplingMomentumDeposit dep{};
          dep.pos = q_pos[size_t(i)];
          dep.impulse = coupling::CouplingVec3{
              -f_dep.x * macro_dt, -f_dep.y * macro_dt, -f_dep.z * macro_dt};
          dep.radius = std::max(r, fv.dx);
          coupling_out->flip_porous_deposits.push_back(dep);
        }
      }
    }
  }

  if (do_pyro) {
    const auto &pv = *coupling_in->pyro_field;
    std::vector<coupling::CouplingVec3> p_vel(static_cast<size_t>(n));
    std::vector<coupling::CouplingVec3> p_grad_p(static_cast<size_t>(n));
    std::vector<float> p_temp(static_cast<size_t>(n), 0.0f);
    coupling::sample_field_view_on_cpu(
        pv, q_pos.data(), size_t(n), p_vel.data(), p_grad_p.data(), nullptr, p_temp.data());

    const float rho = (pv.fluid_density > 0.0f) ? pv.fluid_density : 1.225f;
    for (int i = 0; i < n; ++i) {
      const float im = st.inv_mass[i];
      if (im <= 0.0f) {
        continue;
      }
      const float mass = 1.0f / im;
      const float r = std::max(st.radius[i], 0.01f);
      const float area = 3.14159265f * r * r;
      const float vol = (4.0f / 3.0f) * 3.14159265f * r * r * r;
      const float3 v_g(p_vel[size_t(i)].x, p_vel[size_t(i)].y, p_vel[size_t(i)].z);
      const float3 v_rel = v_g - st.vel[i];
      const float speed = math::length(v_rel);
      const float3 grad_p(p_grad_p[size_t(i)].x, p_grad_p[size_t(i)].y, p_grad_p[size_t(i)].z);

      const float k_aero = 0.5f * rho * coupling_in->aero_drag * area * speed;
      const float alpha_aero = 1.0f - std::exp(-std::min(k_aero * im * macro_dt, 50.0f));
      float3 f_blast = -grad_p * vol;
      const float max_blast = 20.0f * mass;
      const float blen = math::length(f_blast);
      if (blen > max_blast && blen > 1e-8f) {
        f_blast *= (max_blast / blen);
      }
      const float3 f_aero = v_rel * (mass * alpha_aero / macro_dt) + f_blast;
      if (std::isfinite(f_aero.x) && std::isfinite(f_aero.y) && std::isfinite(f_aero.z)) {
        r_host_forces[i].x += f_aero.x;
        r_host_forces[i].y += f_aero.y;
        r_host_forces[i].z += f_aero.z;
      }

      const float t_env = p_temp[size_t(i)];
      float &T = st.temperature[i];
      float &ch = st.char_amount[i];
      if (t_env > T) {
        T += (t_env - T) * std::min(1.0f, 2.5f * macro_dt);
      }
      else {
        T = std::max(0.0f, T - 0.15f * macro_dt);
      }
      if (coupling_in->burn_rate > 0.0f && T > coupling_in->ignition_temp && ch < 0.99f) {
        const float burn_d = coupling_in->burn_rate * (T - coupling_in->ignition_temp + 0.5f) *
                             macro_dt;
        ch = std::min(1.0f, ch + burn_d);
        T = std::min(T + 0.8f * burn_d, 4.0f);
        if (coupling_out != nullptr) {
          coupling::CouplingMomentumDeposit dep{};
          dep.pos = q_pos[size_t(i)];
          dep.radius = std::max(r, pv.dx);
          dep.heat_emit = 1.5f * burn_d;
          dep.smoke_emit = 0.8f * burn_d;
          dep.fuel_emit = 0.3f * burn_d;
          coupling_out->pyro_thermal_deposits.push_back(dep);
        }
      }
    }

    if (coupling_in->burn_rate > 0.0f && !st.xpbd_edges.is_empty()) {
      for (XpbdEdgeConstraint &e : st.xpbd_edges) {
        if ((e.flags & 1) != 0) {
          continue;
        }
        const float c_avg = 0.5f * (st.char_amount[e.v0] + st.char_amount[e.v1]);
        if (c_avg >= 0.95f) {
          e.flags |= 1;
          r_edges_modified = true;
        }
        else if (c_avg > 0.05f) {
          const float shrink = std::max(1.0f - 0.12f * coupling_in->burn_rate * c_avg * macro_dt,
                                        0.9f);
          e.rest_length = std::max(e.rest_length * shrink, 0.002f);
          r_edges_modified = true;
        }
      }
    }
  }
  return true;
}

static void step_cpu_avbd(UnifiedDeformableState &st,
                          const float delta_time,
                          const float sim_time,
                          const DeformableSolverSettings &settings,
                          const HostColliderCache &cols,
                          const Span<DeformableForceDesc> forces,
                          DeformableStepStats &r_stats,
                          const Span<cuda::DeformableCudaVec3> host_coupling_forces = {},
                          CpuRbdWrenchCollector *cpu_wrenches = nullptr)
{
  const int n = int(st.pos.size());
  if (n == 0) {
    return;
  }

  float3 gravity(0.0f), wind_vel(0.0f), custom_force(0.0f);
  float air_drag = 0.0f, air_lift = 0.0f, turb_str = 0.0f, turb_scale = 2.0f, turb_speed = 1.0f;
  Vector<cuda::DeformableCudaForce> extra_forces;
  for (const DeformableForceDesc &f : forces) {
    if (!f.enable) {
      continue;
    }
    const bool has_tag = !f.body_tag.empty();
    if (!has_tag && f.kind == DeformableForceKind::GravityWind) {
      gravity += f.gravity;
      wind_vel += f.wind_velocity;
      air_drag += f.air_drag;
      air_lift += f.air_lift;
    }
    else if (!has_tag && f.kind == DeformableForceKind::Turbulence) {
      turb_str += f.turbulence_strength;
      turb_scale = f.turbulence_scale;
      turb_speed = f.turbulence_speed;
    }
    else if (!has_tag && f.kind == DeformableForceKind::CustomField) {
      custom_force += f.custom_force;
    }
    else {
      auto emit_force = [&](const int32_t bid) {
        cuda::DeformableCudaForce cf;
        cf.kind = int32_t(f.kind);
        cf.body_id_filter = bid;
        cf.center = {f.center.x, f.center.y, f.center.z};
        cf.axis = {f.axis.x, f.axis.y, f.axis.z};
        cf.vec = (f.kind == DeformableForceKind::GravityWind) ?
                     cuda::DeformableCudaVec3{f.gravity.x, f.gravity.y, f.gravity.z} :
                     cuda::DeformableCudaVec3{f.custom_force.x, f.custom_force.y, f.custom_force.z};
        cf.strength = (f.kind == DeformableForceKind::Turbulence) ? f.turbulence_strength :
                                                                    f.strength;
        cf.pull_strength = f.pull_strength;
        cf.falloff_radius = f.falloff_radius;
        cf.scale = f.turbulence_scale;
        cf.speed = f.turbulence_speed;
        if (f.kind == DeformableForceKind::GravityWind) {
          if (math::length_squared(f.gravity) > 0.0f) {
            extra_forces.append(cf);
          }
          if (math::length_squared(f.wind_velocity) > 0.0f || f.air_drag > 0.0f ||
              f.air_lift > 0.0f)
          {
            cf.kind = 6; /* Local wind and drag/lift. */
            cf.vec = {f.wind_velocity.x, f.wind_velocity.y, f.wind_velocity.z};
            cf.strength = f.air_drag;
            cf.pull_strength = f.air_lift;
            extra_forces.append(cf);
          }
          return;
        }
        extra_forces.append(cf);
      };
      if (!has_tag) {
        emit_force(-1);
      }
      else {
        Vector<int> matched;
        for (const int bi : IndexRange(st.bodies.size())) {
          if (match_tag_pattern(f.body_tag, st.bodies[bi].tag)) {
            matched.append(bi);
          }
        }
        if (f.kind == DeformableForceKind::GravityWind && !matched.is_empty() &&
            int(matched.size()) == int(st.bodies.size()))
        {
          gravity += f.gravity;
          wind_vel += f.wind_velocity;
          air_drag += f.air_drag;
          air_lift += f.air_lift;
        }
        else {
          for (const int bi : matched) {
            emit_force(bi);
          }
        }
      }
    }
  }

  const int substeps = std::max(settings.substeps, 1);
  const int iters = std::max(settings.iterations, 1);
  const int col_passes = std::max(settings.collision_passes, 0);
  const float h = delta_time / float(substeps);
  const float inv_h = 1.0f / std::max(h, 1e-6f);
  const float inv_h2 = inv_h * inv_h;

  Array<float3> x_tilde(n);
  Array<float3> cheb_prev1(n);
  Array<float3> cheb_prev2(n);
  Array<float3> pos_iter_start(n);
  Array<uint8_t> in_contact(n, 0);
  Array<uint8_t> hit_this_pass(n, 0);
  const int num_edges = int(st.xpbd_edges.size());
  Array<float> edge_lambda(num_edges, 0.0f);
  Array<float> edge_beta(num_edges, 0.0f);
  Array<float> hinge_prev_theta(st.hinges.size(), 0.0f);
  int contact_count = 0;

  auto hash_cell = [](const int cx, const int cy, const int cz, const uint32_t mask) -> uint32_t {
    uint32_t hh = (uint32_t(cx) * 73856093u) ^ (uint32_t(cy) * 19349663u) ^
                  (uint32_t(cz) * 83492791u);
    hh ^= (hh >> 13);
    hh *= 1274126177u;
    hh ^= (hh >> 16);
    return hh & mask;
  };

  auto project_colliders_ground = [&](const float substep_t, const bool sync_avbd_inertia) {
    hit_this_pass.fill(0);
    threading::parallel_for(IndexRange(n), 256, [&](const IndexRange range) {
      for (const int vi : range) {
        if (st.inv_mass[vi] <= 0.0f) {
          continue;
        }
        float3 xi = st.pos[vi];
        const float3 xi_orig = xi;
        const float3 xi_prev = st.prev_pos[vi];
        const float r_i = st.radius[vi];
        for (const int k : IndexRange(cols.metas.size())) {
          const auto &m = cols.metas[k];
          const float margin_k = r_i + m.thickness + settings.collision_margin;
          const bool must_in = (m.is_closed != 0 && k < 32 &&
                                ((st.collider_inside_mask[vi] & (1u << uint32_t(k))) != 0u));
          if (!must_in) {
            if (xi.x < m.aabb_min.x - margin_k || xi.x > m.aabb_max.x + margin_k ||
                xi.y < m.aabb_min.y - margin_k || xi.y > m.aabb_max.y + margin_k ||
                xi.z < m.aabb_min.z - margin_k || xi.z > m.aabb_max.z + margin_k)
            {
              continue;
            }
          }
          float3 cp, pn;
          float d2 = m.is_closed ? 1e30f : (margin_k * margin_k);
          const int ti = host_bvh_closest_tri(
              xi, substep_t, d2, m, cols.bvh_nodes, cols.tris, cp, pn, d2);
          if (ti < 0) {
            continue;
          }
          const float dist = std::sqrt(std::max(d2, 0.0f));
          const float3 xi_before_col = xi;
          if (m.is_closed) {
            const float want_sign = must_in ? -1.0f : 1.0f;
            const float sd = (math::dot(xi - cp, pn) >= 0.0f) ? dist : -dist;
            const float pen = margin_k - want_sign * sd;
            if (pen > 0.0f) {
              const float3 n_p = pn * want_sign;
              const float3 rel_pre = xi - xi_prev;
              const float ldPnml = std::max(pen, std::abs(math::dot(rel_pre, n_p)));
              const float3 tan = rel_pre - n_p * math::dot(rel_pre, n_p);
              const float tlen = math::length(tan);
              const float mu_s = std::max(st.friction_static[vi], m.friction_static);
              const float mu_d = std::max(st.friction_dynamic[vi], m.friction_dynamic);
              if (tlen > 1e-7f && mu_s > 0.0f) {
                xi -= (tlen <= mu_s * ldPnml) ? tan : (tan * std::min(mu_d * ldPnml / tlen, 1.0f));
              }
              xi += n_p * pen;
              in_contact[vi] = 1;
              hit_this_pass[vi] = 1;
            }
          }
          else if (dist < margin_k) {
            float3 n_p = (dist > 1e-7f) ? ((xi - cp) / dist) : pn;
            const float pen = margin_k - dist;
            xi += n_p * pen;
            in_contact[vi] = 1;
            hit_this_pass[vi] = 1;
          }
          if (cpu_wrenches != nullptr && m.rbd_body_id >= 0) {
            cpu_wrenches->add(m.rbd_body_id,
                              xi,
                              float3(m.rbd_com.x, m.rbd_com.y, m.rbd_com.z),
                              xi - xi_before_col,
                              1.0f / st.inv_mass[vi],
                              inv_h);
          }
        }
        if (settings.ground_plane) {
          const float pen = (settings.ground_height + r_i) - xi.z;
          if (pen > 0.0f) {
            xi.z += pen;
            const float tx = xi.x - xi_prev.x;
            const float ty = xi.y - xi_prev.y;
            const float tlen = std::sqrt(tx * tx + ty * ty);
            const float mu_s = std::max(st.friction_static[vi], settings.ground_friction);
            const float mu_d = std::max(st.friction_dynamic[vi], settings.ground_friction * 0.8f);
            if (tlen > 1e-7f && mu_s > 0.0f) {
              if (tlen <= mu_s * pen) {
                xi.x = xi_prev.x;
                xi.y = xi_prev.y;
              }
              else {
                const float s = std::min(mu_d * pen / tlen, 1.0f);
                xi.x -= tx * s;
                xi.y -= ty * s;
              }
            }
            in_contact[vi] = 1;
            hit_this_pass[vi] = 1;
          }
        }
        st.pos[vi] = xi;
        if (sync_avbd_inertia && hit_this_pass[vi]) {
          cheb_prev1[vi] = xi;
          cheb_prev2[vi] = xi;
        }
        (void)xi_orig;
      }
    });
  };

  for (int sub = 0; sub < substeps; ++sub) {
    const float substep_t = float(sub + 1) / float(substeps);
    const float sub_t = sim_time + float(sub) * h;
    const int sub_cnt = st.xpbd_substep_counter + sub;
    (void)sub_cnt;
    in_contact.fill(0);

    threading::parallel_for(IndexRange(n), 512, [&](const IndexRange range) {
      for (const int i : range) {
        const float3 p_cur = st.pos[i];
        const float3 v_cur = st.vel[i];
        const float3 v_prev_old = st.prev_vel[i];
        st.plast_pos[i] = st.prev_pos[i];
        st.prev_pos[i] = p_cur;
        st.vlast_vel[i] = v_prev_old;
        st.prev_vel[i] = v_cur;
        const float im = st.inv_mass[i];
        if (im <= 0.0f) {
          x_tilde[i] = p_cur;
          cheb_prev1[i] = p_cur;
          cheb_prev2[i] = p_cur;
          continue;
        }
        float3 v = v_cur;
        const float vd = std::clamp(settings.global_damping + st.damping[i], 0.0f, 0.99f);
        if (vd > 0.0f) {
          v *= std::pow(1.0f - vd, 24.0f * h);
        }
        float3 acc = gravity + custom_force;
        if (turb_str > 0.0f) {
          const float px = p_cur.x * turb_scale + sub_t * turb_speed;
          const float py = p_cur.y * turb_scale - 0.7f * sub_t * turb_speed;
          const float pz = p_cur.z * turb_scale + 0.5f * sub_t * turb_speed;
          acc += float3(std::sin(py) * std::cos(pz) - std::cos(py) * std::sin(px),
                        std::sin(pz) * std::cos(px) - std::cos(pz) * std::sin(py),
                        std::sin(px) * std::cos(py) - std::cos(px) * std::sin(pz)) *
                 turb_str;
        }
        const int my_body = st.body_id[i];
        for (const cuda::DeformableCudaForce &ef : extra_forces) {
          if (ef.body_id_filter >= 0 && ef.body_id_filter != my_body) {
            continue;
          }
          const float3 to_p = p_cur - float3(ef.center.x, ef.center.y, ef.center.z);
          const float dist = math::length(to_p);
          float fall = 1.0f;
          if (ef.falloff_radius > 1e-5f) {
            if (dist >= ef.falloff_radius) {
              continue;
            }
            const float t = 1.0f - dist / ef.falloff_radius;
            fall = t * t * (3.0f - 2.0f * t);
          }
          if (ef.kind == 0 || ef.kind == 5) {
            acc += float3(ef.vec.x, ef.vec.y, ef.vec.z) * fall;
          }
          else if (ef.kind == 1) {
            const float px = p_cur.x * ef.scale + sub_t * ef.speed;
            const float py = p_cur.y * ef.scale - 0.7f * sub_t * ef.speed;
            const float pz = p_cur.z * ef.scale + 0.5f * sub_t * ef.speed;
            acc += float3(std::sin(py) * std::cos(pz) - std::cos(py) * std::sin(px),
                          std::sin(pz) * std::cos(px) - std::cos(pz) * std::sin(py),
                          std::sin(px) * std::cos(py) - std::cos(px) * std::sin(pz)) *
                   (ef.strength * fall);
          }
          else if (ef.kind == 2) {
            const float3 ax = safe_normalize(
                float3(ef.axis.x, ef.axis.y, ef.axis.z), float3(0.0f, 0.0f, 1.0f));
            const float3 radial = to_p - ax * math::dot(to_p, ax);
            const float rlen = math::length(radial);
            if (rlen > 1e-5f) {
              const float3 rdir = radial / rlen;
              const float3 tangent = math::cross(ax, rdir);
              const float core = rlen / (rlen + 0.15f);
              acc += tangent * (ef.strength * fall * core) -
                     rdir * (ef.pull_strength * fall * core);
            }
          }
          else if (ef.kind == 3) {
            const float3 rdir = (dist > 1e-5f) ? (to_p / dist) : float3(0.0f, 0.0f, 1.0f);
            const float soft = 1.0f / (1.0f + dist * dist * 0.25f);
            acc += rdir * (ef.strength * fall * soft);
          }
          else if (ef.kind == 4) {
            const float dk = std::max(ef.strength * fall, 0.0f);
            if (dk > 0.0f) {
              v *= 1.0f / (1.0f + dk * h);
            }
          }
          else if (ef.kind == 6) {
            const float dk = std::clamp(ef.strength * fall, 0.0f, 20.0f);
            if (dk > 0.0f) {
              const float3 wv(ef.vec.x, ef.vec.y, ef.vec.z);
              acc += (wv - v_cur) * dk;
            }
          }
        }
        if (!host_coupling_forces.is_empty() && i < int(host_coupling_forces.size())) {
          const auto &cf = host_coupling_forces[i];
          acc += float3(cf.x, cf.y, cf.z) * im;
        }
        if (settings.air_resistance > 0.0f) {
          const float3 vr = v - wind_vel;
          v = wind_vel + vr / (1.0f + settings.air_resistance * math::length(vr) * h);
        }
        const float3 v_new = v + acc * h;
        const float3 y_i = p_cur + v_new * h;
        x_tilde[i] = y_i;

        /* Full Implicit Euler inertial prediction x_warm == y_i (kappa = 1.0): preserves 100% of
         * gravity after upward impacts and gives exact 0.00000 free-fall parity with GPU AVBD. */
        const float kappa = (settings.warm_start_factor > 0.0f) ? 1.0f : 0.0f;
        const float3 x_warm = p_cur + (v + acc * (kappa * h)) * h;
        st.pos[i] = x_warm;
        st.vel[i] = v_new;
        cheb_prev1[i] = x_warm;
        cheb_prev2[i] = x_warm;
      }
    });

    /* Hard kinematic lock for non-breakable high-stiffness Pin/Attach to Target in CPU AVBD:
     * temporarily sets inv_mass = 0 during elastic/contact passes so target drift is 0.0000m,
     * then restores material inv_mass right before velocity calculation. */
    Vector<std::pair<int, float>> saved_hard_pin_im;
    if (cpu_wrenches == nullptr && !st.constraints.is_empty()) {
      for (const BilateralConstraint &bc : st.constraints) {
        if (bc.broken || bc.user_disabled || bc.breakable || bc.v0 < 0 || bc.v1 >= 0 ||
            bc.stiffness < 1e5f)
        {
          continue;
        }
        const bool is_lock = (bc.kind == DeformableConstraintKind::Pin) ||
                             (bc.kind == DeformableConstraintKind::Attach && !bc.slide_on_surface);
        if (!is_lock) {
          continue;
        }
        const float3 tgt = math::interpolate(bc.prev_target_pos, bc.target_pos, substep_t);
        st.pos[bc.v0] = tgt;
        x_tilde[bc.v0] = tgt;
        cheb_prev1[bc.v0] = tgt;
        cheb_prev2[bc.v0] = tgt;
        if (st.inv_mass[bc.v0] > 0.0f) {
          saved_hard_pin_im.append({bc.v0, st.inv_mass[bc.v0]});
          st.inv_mass[bc.v0] = 0.0f;
        }
      }
    }

    if ((air_drag > 0.0f || air_lift > 0.0f) && !st.cloth_tris.is_empty()) {
      for (const ClothTriangle &t : st.cloth_tris) {
        if (t.torn) {
          continue;
        }
        const float3 cn = math::cross(st.pos[t.v[1]] - st.pos[t.v[0]],
                                      st.pos[t.v[2]] - st.pos[t.v[0]]);
        const float area2 = math::length(cn);
        if (area2 < 1e-9f) {
          continue;
        }
        const float3 n_vec = cn / area2;
        const float area = 0.5f * area2;
        const float3 v_tri = (st.vel[t.v[0]] + st.vel[t.v[1]] + st.vel[t.v[2]]) / 3.0f;
        const float3 v_rel = wind_vel - v_tri;
        const float vn = math::dot(v_rel, n_vec);
        const float3 f_v = (n_vec * (air_drag * area * vn * std::abs(vn)) +
                            (v_rel - n_vec * vn) * (air_lift * area * std::abs(vn))) /
                           3.0f;
        for (int k = 0; k < 3; ++k) {
          const int vi = t.v[k];
          if (st.inv_mass[vi] > 0.0f) {
            x_tilde[vi] += f_v * (st.inv_mass[vi] * h * h);
          }
        }
      }
    }

    if (air_drag > 0.0f && !st.hair_segs.is_empty()) {
      for (const HairSegment &seg : st.hair_segs) {
        const float3 edge = st.pos[seg.v1] - st.pos[seg.v0];
        const float seg_len = math::length(edge);
        if (seg_len < 1e-6f) {
          continue;
        }
        const float3 dir = edge / seg_len;
        const float3 v_seg = (st.vel[seg.v0] + st.vel[seg.v1]) * 0.5f;
        const float3 v_rel = wind_vel - v_seg;
        const float vt = math::dot(v_rel, dir);
        const float3 v_perp = v_rel - dir * vt;
        const float v_perp_len = math::length(v_perp);

        const float r_avg = std::max(0.5f * (st.radius[seg.v0] + st.radius[seg.v1]), 0.002f);
        const float proj_area = seg_len * (2.0f * r_avg);
        const float3 f_drag = v_perp * (air_drag * proj_area * v_perp_len);
        const float3 f_tan = dir * (0.1f * air_drag * proj_area * vt * std::abs(vt));
        const float3 f_v = (f_drag + f_tan) * 0.5f;
        const int vs[2] = {seg.v0, seg.v1};
        for (int k = 0; k < 2; ++k) {
          const int vi = vs[k];
          if (st.inv_mass[vi] > 0.0f) {
            x_tilde[vi] += f_v * (st.inv_mass[vi] * h * h);
          }
        }
      }
    }

    /* Memoryless single-substep edge duals & initial penalty (zero cross-frame ratcheting!). */
    std::fill(edge_lambda.begin(), edge_lambda.end(), 0.0f);
    threading::parallel_for(IndexRange(num_edges), 512, [&](const IndexRange range) {
      for (const int ei : range) {
        const XpbdEdgeConstraint &e = st.xpbd_edges[ei];
        const float wsum = st.inv_mass[e.v0] + st.inv_mass[e.v1];
        if ((e.flags & 1) != 0 || wsum <= 0.0f || e.stiffness <= 0.0f) {
          edge_beta[ei] = 0.0f;
          continue;
        }
        const float m_eff = 2.0f / wsum;
        const float l0 = std::max(e.rest_length, 5e-3f);
        const float res_lin = std::clamp(1.0f / l0, 4.0f, 96.0f);
        edge_beta[ei] = std::min(e.stiffness,
                                 std::max(8.0f * m_eff * inv_h2 * res_lin, 128.0f * m_eff * inv_h2));
      }
    });

    /* Precompute previous-step hinge angles ONCE per substep (eliminates 4*iters redundant atan2s). */
    threading::parallel_for(IndexRange(st.hinges.size()), 256, [&](const IndexRange range) {
      for (const int hi : range) {
        const DihedralHinge &hg = st.hinges[hi];
        if (!hg.active || hg.stiffness <= 0.0f || hg.damping <= 0.0f) {
          hinge_prev_theta[hi] = 0.0f;
          continue;
        }
        const float3 q0 = st.prev_pos[hg.v[0]];
        const float3 q1 = st.prev_pos[hg.v[1]];
        const float3 q2 = st.prev_pos[hg.v[2]];
        const float3 q3 = st.prev_pos[hg.v[3]];
        const float3 pe = q1 - q0;
        const float pel = math::length(pe);
        const float3 pn1_r = math::cross(pe, q2 - q0);
        const float3 pn2_r = math::cross(q3 - q0, pe);
        const float pa1 = math::length(pn1_r);
        const float pa2 = math::length(pn2_r);
        if (pel > 1e-7f && pa1 > 1e-7f && pa2 > 1e-7f) {
          const float3 pn1 = pn1_r / pa1;
          const float3 pn2 = pn2_r / pa2;
          hinge_prev_theta[hi] = std::atan2(math::dot(math::cross(pn1, pn2), pe / pel),
                                            std::clamp(math::dot(pn1, pn2), -1.0f, 1.0f));
        }
        else {
          hinge_prev_theta[hi] = hg.rest_angle;
        }
      }
    });

    /* Single pre-elastic collider manifold projection (shifts x_tilde ONCE onto collider tangent
     * plane so VBD never suction-wraps into colliders and matches 2-vertex L_edge inertial origin). */
    project_colliders_ground(substep_t, st.tets.is_empty());

    const bool use_edge_al = (num_edges > 0);
    const bool has_elastic = use_edge_al || !st.cloth_tris.is_empty() || !st.hinges.is_empty() ||
                             !st.tets.is_empty() || !st.hair_segs.is_empty() ||
                             !st.constraints.is_empty();
    if (has_elastic) {
      int cheb_base_it = 0;
      float cheb_omega = 1.0f;
      constexpr float kChebRho = 0.92f;

      for (int it = 0; it < iters; ++it) {
        threading::parallel_for(IndexRange(n), 1024, [&](const IndexRange r) {
          for (const int vi : r) {
            pos_iter_start[vi] = st.pos[vi];
          }
        });

        for (int c = 0; c < st.coloring.num_colors; ++c) {
          const int b_start = st.coloring.color_offsets[c];
          const int b_end = st.coloring.color_offsets[c + 1];
          threading::parallel_for(IndexRange(b_start, b_end - b_start), 256, [&](const IndexRange r) {
            for (const int idx : r) {
              const int vi = st.coloring.color_verts[idx];
              const float im = st.inv_mass[vi];
              if (im <= 0.0f || st.is_grain_flag[vi]) {
                continue;
              }
              const double m_inv_h2 = double(inv_h2) / double(im);
              const float3 xi = st.pos[vi];
              SymMat3d H;
              H.add_diag(m_inv_h2);
              double gx = double(xi.x - x_tilde[vi].x) * m_inv_h2;
              double gy = double(xi.y - x_tilde[vi].y) * m_inv_h2;
              double gz = double(xi.z - x_tilde[vi].z) * m_inv_h2;
              auto add_g = [&](const float3 &dg) {
                gx += double(dg.x);
                gy += double(dg.y);
                gz += double(dg.z);
              };

              if (use_edge_al) {
                for (int e = st.vert_xpbd_edge_offsets[vi]; e < st.vert_xpbd_edge_offsets[vi + 1]; ++e)
                {
                  const int ei = st.vert_xpbd_edge_indices[e];
                  const XpbdEdgeConstraint &ec = st.xpbd_edges[ei];
                  if ((ec.flags & 1) != 0) {
                    continue;
                  }
                  const int other = (vi == ec.v0) ? ec.v1 : ec.v0;
                  const float3 diff = xi - st.pos[other];
                  const float dist = math::length(diff);
                  if (dist < 1e-7f) {
                    continue;
                  }
                  const float C = dist - ec.rest_length;
                  const bool is_tether = ((ec.flags & 2) != 0);
                  if (is_tether && C <= 0.0f) {
                    continue;
                  }
                  const float k_stretch = ec.stiffness;
                  const float k_comp = (ec.compress_stiffness >= 0.0f) ? ec.compress_stiffness :
                                                                         k_stretch;
                  const float l0 = std::max(ec.rest_length, 5e-3f);
                  const float res_lin = std::clamp(1.0f / l0, 4.0f, 96.0f);
                  const float beta_in = (edge_beta[ei] > 0.0f) ?
                                            edge_beta[ei] :
                                            float(std::max(16.0 * double(res_lin), 256.0) * m_inv_h2);
                  const float beta_cap = float(std::max(96.0 * double(res_lin), 2048.0) * m_inv_h2);
                  float beta = 0.0f;
                  float f_al = 0.0f;
                  if (C > 0.0f && k_stretch > 0.0f) {
                    const float bp = std::min(k_stretch, std::min(beta_in, beta_cap));
                    const float dp = 1.0f + bp / k_stretch;
                    beta = bp / dp;
                    f_al = (std::max(edge_lambda[ei], 0.0f) + bp * C) / dp;
                  }
                  else if (!is_tether && k_comp > 0.0f && C < 0.0f) {
                    const float bm = std::min(k_comp, std::min(beta_in, beta_cap));
                    const float dm = 1.0f + bm / k_comp;
                    beta = bm / dm;
                    f_al = (bm * C) / dm;
                  }
                  if (beta <= 0.0f) {
                    continue;
                  }
                  const float3 dir = diff / dist;
                  const float damp_k = std::min(beta * ec.damping_ratio, float(0.5 * m_inv_h2));
                  float f_tot = f_al;
                  if (damp_k > 0.0f) {
                    const float3 rel_dx = (xi - st.prev_pos[vi]) -
                                          (st.pos[other] - st.prev_pos[other]);
                    f_tot += damp_k * math::dot(rel_dx, dir);
                  }
                  add_g(dir * f_tot);
                  H.add_outer(dir, double(beta + damp_k));
                  if (f_al > 0.0f) {
                    const double geo = double(f_al) / double(dist);
                    H.add_diag(geo);
                    H.add_outer(dir, -geo);
                  }
                }
              }
              else {
                for (int e = st.vert_tri_offsets[vi]; e < st.vert_tri_offsets[vi + 1]; ++e) {
                  const ClothTriangle &t = st.cloth_tris[st.vert_tri_indices[e]];
                  if (t.torn || t.collision_only) {
                    continue;
                  }
                  const float3 d1 = st.pos[t.v[1]] - st.pos[t.v[0]];
                  const float3 d2 = st.pos[t.v[2]] - st.pos[t.v[0]];
                  const float3 f0 = d1 * t.dm_inv00 + d2 * t.dm_inv10;
                  const float3 f1 = d1 * t.dm_inv01 + d2 * t.dm_inv11;
                  float w0 = 0.0f, w1 = 0.0f;
                  if (vi == t.v[0]) {
                    w0 = -(t.dm_inv00 + t.dm_inv10);
                    w1 = -(t.dm_inv01 + t.dm_inv11);
                  }
                  else if (vi == t.v[1]) {
                    w0 = t.dm_inv00;
                    w1 = t.dm_inv01;
                  }
                  else {
                    w0 = t.dm_inv10;
                    w1 = t.dm_inv11;
                  }
                  float s0, s1, cv, sv;
                  float3 u0, u1;
                  host_svd_3x2(f0, f1, s0, s1, cv, sv, u0, u1);
                  const float tr_s = s0 + s1 - 2.0f;
                  const float3 g0 = u0 * (2.0f * t.mu * (s0 - 1.0f) + t.lambda * tr_s);
                  const float3 g1 = u1 * (2.0f * t.mu * (s1 - 1.0f) + t.lambda * tr_s);
                  const float3 p0 = g0 * cv - g1 * sv;
                  const float3 p1 = g0 * sv + g1 * cv;
                  add_g((p0 * w0 + p1 * w1) * t.rest_area);
                  H.add_diag(double(t.rest_area) * 2.0 * double(t.mu) *
                             double(w0 * w0 + w1 * w1));
                  if (t.lambda > 0.0f) {
                    H.add_outer(u0 * (w0 * cv + w1 * sv) + u1 * (-w0 * sv + w1 * cv),
                                double(t.rest_area) * double(t.lambda));
                  }
                }
              }

              for (int e = st.vert_hinge_offsets[vi]; e < st.vert_hinge_offsets[vi + 1]; ++e) {
                const int hi = st.vert_hinge_indices[e];
                const DihedralHinge &hg = st.hinges[hi];
                if (!hg.active || hg.stiffness <= 0.0f) {
                  continue;
                }
                const float3 p0 = st.pos[hg.v[0]];
                const float3 p1 = st.pos[hg.v[1]];
                const float3 p2 = st.pos[hg.v[2]];
                const float3 p3 = st.pos[hg.v[3]];
                const float3 edge = p1 - p0;
                const float elen = math::length(edge);
                const float3 n1_raw = math::cross(edge, p2 - p0);
                const float3 n2_raw = math::cross(p3 - p0, edge);
                const float a1 = math::length(n1_raw);
                const float a2 = math::length(n2_raw);
                if (elen < 1e-7f || a1 < 1e-7f || a2 < 1e-7f) {
                  continue;
                }
                const float3 n1 = n1_raw / a1;
                const float3 n2 = n2_raw / a2;
                const float theta = std::atan2(math::dot(math::cross(n1, n2), edge / elen),
                                               std::clamp(math::dot(n1, n2), -1.0f, 1.0f));
                const float dtheta = wrap_angle(theta - hg.rest_angle);
                float3 dtheta_dx(0.0f);
                if (vi == hg.v[2]) {
                  dtheta_dx = n1 * (-elen / a1);
                }
                else if (vi == hg.v[3]) {
                  dtheta_dx = n2 * (-elen / a2);
                }
                else if (vi == hg.v[0]) {
                  dtheta_dx = n1 * (math::dot(p1 - p2, edge) / (elen * a1)) +
                              n2 * (math::dot(p1 - p3, edge) / (elen * a2));
                }
                else if (vi == hg.v[1]) {
                  dtheta_dx = n1 * (math::dot(p2 - p0, edge) / (elen * a1)) +
                              n2 * (math::dot(p3 - p0, edge) / (elen * a2));
                }
                const float dtheta_vel = (hg.damping > 0.0f) ?
                                             wrap_angle(theta - hinge_prev_theta[hi]) :
                                             0.0f;
                const float kb = hg.stiffness * (hg.rest_edge_len * hg.rest_edge_len) /
                                 std::max(hg.rest_area, 1e-6f);
                const float damp_k = kb * hg.damping * 2.0f;
                add_g(dtheta_dx * (kb * dtheta + damp_k * dtheta_vel));
                H.add_outer(dtheta_dx, double(kb + damp_k));
              }

              for (int e = st.vert_tet_offsets[vi]; e < st.vert_tet_offsets[vi + 1]; ++e) {
                const SoftbodyTet &tet = st.tets[st.vert_tet_indices[e]];
                if (tet.torn) {
                  continue;
                }
                const float3 ds0 = st.pos[tet.v[1]] - st.pos[tet.v[0]];
                const float3 ds1 = st.pos[tet.v[2]] - st.pos[tet.v[0]];
                const float3 ds2 = st.pos[tet.v[3]] - st.pos[tet.v[0]];
                const float3 f0 = ds0 * tet.dm_inv[0] + ds1 * tet.dm_inv[1] + ds2 * tet.dm_inv[2];
                const float3 f1 = ds0 * tet.dm_inv[3] + ds1 * tet.dm_inv[4] + ds2 * tet.dm_inv[5];
                const float3 f2 = ds0 * tet.dm_inv[6] + ds1 * tet.dm_inv[7] + ds2 * tet.dm_inv[8];
                const float J = math::dot(f0, math::cross(f1, f2));
                const float alpha = 1.0f + tet.mu / std::max(tet.lambda, 1e-5f);
                const float dJ_s = tet.lambda * (J - alpha);
                const float3 cof0 = math::cross(f1, f2);
                const float3 cof1 = math::cross(f2, f0);
                const float3 cof2 = math::cross(f0, f1);
                const float3 p0 = f0 * tet.mu + cof0 * dJ_s;
                const float3 p1 = f1 * tet.mu + cof1 * dJ_s;
                const float3 p2 = f2 * tet.mu + cof2 * dJ_s;
                float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
                if (vi == tet.v[0]) {
                  w0 = -(tet.dm_inv[0] + tet.dm_inv[1] + tet.dm_inv[2]);
                  w1 = -(tet.dm_inv[3] + tet.dm_inv[4] + tet.dm_inv[5]);
                  w2 = -(tet.dm_inv[6] + tet.dm_inv[7] + tet.dm_inv[8]);
                }
                else if (vi == tet.v[1]) {
                  w0 = tet.dm_inv[0]; w1 = tet.dm_inv[3]; w2 = tet.dm_inv[6];
                }
                else if (vi == tet.v[2]) {
                  w0 = tet.dm_inv[1]; w1 = tet.dm_inv[4]; w2 = tet.dm_inv[7];
                }
                else {
                  w0 = tet.dm_inv[2]; w1 = tet.dm_inv[5]; w2 = tet.dm_inv[8];
                }
                add_g((p0 * w0 + p1 * w1 + p2 * w2) * tet.rest_volume);
                H.add_diag(double(tet.rest_volume) * double(tet.mu) *
                           double(w0 * w0 + w1 * w1 + w2 * w2));
                H.add_outer(cof0 * w0 + cof1 * w1 + cof2 * w2,
                            double(tet.rest_volume) * double(tet.lambda));
              }

              if (!use_edge_al) {
                for (int e = st.vert_rod_offsets[vi]; e < st.vert_rod_offsets[vi + 1]; ++e) {
                  const HairSegment &seg = st.hair_segs[st.vert_rod_indices[e]];
                  if (vi == seg.v0 || vi == seg.v1) {
                    const int other = (vi == seg.v0) ? seg.v1 : seg.v0;
                    const float3 diff = xi - st.pos[other];
                    const float dist = math::length(diff);
                    if (dist > 1e-7f) {
                      const float3 dir = diff / dist;
                      const float err = dist - seg.rest_length;
                      add_g(dir * (seg.stretch_stiffness * err));
                      H.add_outer(dir, double(seg.stretch_stiffness));
                      if (err > 0.0f) {
                        H.add_diag(double(seg.stretch_stiffness * err / dist));
                      }
                    }
                  }
                  if (seg.next_seg >= 0 && seg.bend_stiffness > 0.0f) {
                    const HairSegment &nxt = st.hair_segs[seg.next_seg];
                    const float3 mid_err = (st.pos[seg.v0] + st.pos[nxt.v1]) * 0.5f -
                                           st.pos[seg.v1];
                    const float coeff = (vi == seg.v1) ? -1.0f : 0.5f;
                    add_g(mid_err * (seg.bend_stiffness * coeff));
                    H.add_diag(double(seg.bend_stiffness * coeff * coeff));
                  }
                }
              }

              const float inv_substeps = 1.0f / std::max(float(substeps), 1.0f);
              for (int e = st.vert_cons_offsets[vi]; e < st.vert_cons_offsets[vi + 1]; ++e) {
                const BilateralConstraint &bc = st.constraints[st.vert_cons_indices[e]];
                if (bc.broken || bc.user_disabled) {
                  continue;
                }
                if (bc.v1 >= 0 && vi == bc.v1 && !bc.affect_target) {
                  continue;
                }
                const float beta = std::min(std::max(bc.penalty, bc.stiffness),
                                            float(64.0 * m_inv_h2));
                const float damp_k = bc.damping * beta;
                if (bc.kind == DeformableConstraintKind::Attach && bc.slide_on_surface) {
                  const float3 tgt = math::interpolate(
                      bc.prev_target_pos, bc.target_pos, substep_t);
                  const float3 n = bc.target_normal;
                  const float d = math::dot(xi - tgt, n);
                  add_g(n * (bc.lambda.x + beta * d));
                  H.add_outer(n, double(beta));
                  if (damp_k > 0.0f) {
                    const float3 tgt_step = (bc.target_pos - bc.prev_target_pos) * inv_substeps;
                    const float rel_n = math::dot((xi - st.prev_pos[vi]) - tgt_step, n);
                    add_g(n * (damp_k * rel_n));
                    H.add_outer(n, double(damp_k));
                  }
                }
                else if (bc.kind == DeformableConstraintKind::Pin ||
                         bc.kind == DeformableConstraintKind::Attach)
                {
                  const float3 tgt = math::interpolate(bc.prev_target_pos, bc.target_pos, substep_t);
                  add_g(bc.lambda + (xi - tgt) * beta);
                  H.add_diag(double(beta));
                  if (damp_k > 0.0f) {
                    const float3 tgt_step = (bc.target_pos - bc.prev_target_pos) * inv_substeps;
                    add_g(((xi - st.prev_pos[vi]) - tgt_step) * damp_k);
                    H.add_diag(double(damp_k));
                  }
                }
                else if (bc.kind == DeformableConstraintKind::Tether) {
                  float3 other_p, other_prev;
                  if (bc.v1 >= 0) {
                    const int other = (vi == bc.v0) ? bc.v1 : bc.v0;
                    other_p = st.pos[other];
                    other_prev = st.prev_pos[other];
                  }
                  else {
                    other_p = math::interpolate(bc.prev_target_pos, bc.target_pos, substep_t);
                    other_prev = other_p - (bc.target_pos - bc.prev_target_pos) * inv_substeps;
                  }
                  const float3 diff = xi - other_p;
                  const float dist = math::length(diff);
                  const float err = dist - bc.rest_length;
                  if (err > 0.0f && dist > 1e-7f) {
                    const float3 dir = diff / dist;
                    const float eff_force = std::max(bc.lambda.x + beta * err, 0.0f);
                    add_g(dir * eff_force);
                    H.add_outer(dir, double(beta));
                    if (eff_force > 0.0f) {
                      const double geo = double(eff_force / dist);
                      H.add_diag(geo);
                      H.add_outer(dir, -geo);
                    }
                    if (damp_k > 0.0f) {
                      const float3 rel_dx = (xi - st.prev_pos[vi]) - (other_p - other_prev);
                      add_g(dir * (damp_k * math::dot(rel_dx, dir)));
                      H.add_outer(dir, double(damp_k));
                    }
                  }
                }
                else if (bc.v0 >= 0 && bc.v1 >= 0) {
                  const int other = (vi == bc.v0) ? bc.v1 : bc.v0;
                  const float sign = (vi == bc.v0) ? 1.0f : -1.0f;
                  const float3 diff = xi - st.pos[other];
                  const float dist = math::length(diff);
                  if (bc.rest_length <= 1e-6f) {
                    add_g(bc.lambda * sign + diff * beta);
                    H.add_diag(double(beta));
                    if (damp_k > 0.0f) {
                      add_g(((xi - st.prev_pos[vi]) - (st.pos[other] - st.prev_pos[other])) * damp_k);
                      H.add_diag(double(damp_k));
                    }
                  }
                  else if (dist > 1e-7f) {
                    const float3 dir = diff / dist;
                    const float err = dist - bc.rest_length;
                    const float eff_force = bc.lambda.x + beta * err;
                    add_g(dir * eff_force);
                    H.add_outer(dir, double(beta));
                    if (eff_force > 0.0f) {
                      const double geo = double(eff_force / dist);
                      H.add_diag(geo);
                      H.add_outer(dir, -geo);
                    }
                    if (damp_k > 0.0f) {
                      const float3 rel_dx = (xi - st.prev_pos[vi]) -
                                            (st.pos[other] - st.prev_pos[other]);
                      add_g(dir * (damp_k * math::dot(rel_dx, dir)));
                      H.add_outer(dir, double(damp_k));
                    }
                  }
                }
              }

              const float3 dx = solve_spd_3x3_f64(H, -gx, -gy, -gz);
              const float max_step = std::max(settings.max_velocity * h, 0.05f);
              const float dl = math::length(dx);
              st.pos[vi] = xi + dx * ((dl > max_step) ? (max_step / dl) : 1.0f);
            }
          });
        }

        /* Monotone-safeguarded Chebyshev semi-iterative acceleration across color sweep. */
        const int k_rel = it - cheb_base_it;
        if (k_rel <= 0) {
          cheb_omega = 1.0f;
        }
        else if (k_rel == 1) {
          cheb_omega = 2.0f / (2.0f - kChebRho * kChebRho);
        }
        else {
          cheb_omega = 4.0f / (4.0f - kChebRho * kChebRho * cheb_omega);
        }
        if (cheb_omega > 1.001f) {
          const float w_acc = cheb_omega;
          threading::parallel_for(IndexRange(n), 512, [&](const IndexRange r) {
            for (const int vi : r) {
              if (st.inv_mass[vi] <= 0.0f || st.is_grain_flag[vi]) {
                continue;
              }
              const float3 x_gs = st.pos[vi];
              const float3 p1 = cheb_prev1[vi];
              const float3 p2 = cheb_prev2[vi];
              const float3 dx_gs = x_gs - pos_iter_start[vi];
              const float3 dmom = p1 - p2;
              const float l_gs2 = math::length_squared(dx_gs);
              const float l_mom2 = math::length_squared(dmom);
              float3 x_out = x_gs;
              if (k_rel >= 2 && l_gs2 > 1e-14f && math::dot(dx_gs, dmom) >= 0.0f &&
                  l_mom2 <= 9.0f * l_gs2)
              {
                x_out = p2 + (x_gs - p2) * w_acc;
              }
              cheb_prev2[vi] = p1;
              cheb_prev1[vi] = x_out;
              st.pos[vi] = x_out;
            }
          });
        }
        else {
          threading::parallel_for(IndexRange(n), 512, [&](const IndexRange r) {
            for (const int vi : r) {
              cheb_prev2[vi] = cheb_prev1[vi];
              cheb_prev1[vi] = st.pos[vi];
            }
          });
        }

        /* Within-substep memoryless tensile AL update (strictly zeroed when C <= 0). */
        if (use_edge_al && (((it + 1) % 5 == 0) || (it + 1 == iters))) {
          threading::parallel_for(IndexRange(num_edges), 512, [&](const IndexRange r) {
            for (const int ei : r) {
              const XpbdEdgeConstraint &ec = st.xpbd_edges[ei];
              if ((ec.flags & 1) != 0 || ec.stiffness <= 0.0f) {
                continue;
              }
              const float C = math::distance(st.pos[ec.v1], st.pos[ec.v0]) - ec.rest_length;
              if (C <= 0.0f) {
                edge_lambda[ei] = 0.0f;
                continue;
              }
              const float wsum_e = st.inv_mass[ec.v0] + st.inv_mass[ec.v1];
              const float m_pair_h2 = (wsum_e > 0.0f) ? ((2.0f / wsum_e) * inv_h2) : 1.0f;
              const float l0 = std::max(ec.rest_length, 5e-3f);
              const float res_lin = std::clamp(1.0f / l0, 4.0f, 96.0f);
              const float max_beta_ref = std::max(48.0f * m_pair_h2 * res_lin, 1024.0f * m_pair_h2);
              const float beta_stored = std::min(std::max(edge_beta[ei], 1.0f), max_beta_ref);
              const float beta = std::min(ec.stiffness, beta_stored);
              constexpr float omega_d = 0.75f;
              const float denom = 1.0f + (omega_d * beta) / ec.stiffness;
              const float lam_cap = 80.0f * m_pair_h2 * l0;
              edge_lambda[ei] = std::clamp(
                  (std::max(edge_lambda[ei], 0.0f) + omega_d * beta * C) / denom, 0.0f, lam_cap);
              if (C > 5e-4f * l0) {
                edge_beta[ei] = std::min(std::min(ec.stiffness, max_beta_ref), beta_stored * 1.60f);
              }
            }
          });
        }

        if (((it + 1) % 4 == 0) || (it + 1 == iters)) {
          for (BilateralConstraint &bc : st.constraints) {
            if (bc.broken || bc.user_disabled) {
              continue;
            }
            const float k_true = std::max(bc.stiffness, 1.0f);
            const float beta = std::min(std::max(bc.penalty, bc.stiffness), k_true);
            constexpr float omega_d = 0.85f;
            const float denom = 1.0f + (omega_d * beta) / k_true;
            if (bc.kind == DeformableConstraintKind::Attach && bc.slide_on_surface) {
              const float3 tgt = math::interpolate(bc.prev_target_pos, bc.target_pos, substep_t);
              const float d = math::dot(st.pos[bc.v0] - tgt, bc.target_normal);
              bc.lambda.x = (bc.lambda.x + omega_d * beta * d) / denom;
              if (bc.breakable && std::abs(bc.lambda.x) > bc.break_threshold) {
                bc.broken = true;
              }
              bc.penalty = std::min(beta * 1.5f, k_true);
            }
            else if (bc.kind == DeformableConstraintKind::Pin ||
                     bc.kind == DeformableConstraintKind::Attach)
            {
              const float3 tgt = math::interpolate(bc.prev_target_pos, bc.target_pos, substep_t);
              const float3 err = st.pos[bc.v0] - tgt;
              bc.lambda = (bc.lambda + err * (omega_d * beta)) / denom;
              if (bc.breakable && math::length(bc.lambda) > bc.break_threshold) {
                bc.broken = true;
              }
              bc.penalty = std::min(beta * 1.5f, k_true);
            }
            else if (bc.kind == DeformableConstraintKind::Tether) {
              const float3 p0 = st.pos[bc.v0];
              const float3 p1 = (bc.v1 >= 0) ?
                                    st.pos[bc.v1] :
                                    math::interpolate(bc.prev_target_pos, bc.target_pos, substep_t);
              const float err = math::length(p0 - p1) - bc.rest_length;
              if (err > 0.0f) {
                bc.lambda.x = std::max((bc.lambda.x + omega_d * beta * err) / denom, 0.0f);
                if (bc.breakable && bc.lambda.x > bc.break_threshold) {
                  bc.broken = true;
                }
                bc.penalty = std::min(beta * 1.5f, k_true);
              }
              else {
                bc.lambda.x = 0.0f;
                bc.penalty = bc.stiffness;
              }
            }
            else if (bc.v0 >= 0 && bc.v1 >= 0) {
              const float3 diff = st.pos[bc.v0] - st.pos[bc.v1];
              if (bc.rest_length <= 1e-6f) {
                bc.lambda = (bc.lambda + diff * (omega_d * beta)) / denom;
                if (bc.breakable && math::length(bc.lambda) > bc.break_threshold) {
                  bc.broken = true;
                }
                bc.penalty = std::min(beta * 1.5f, k_true);
              }
              else {
                const float err = math::length(diff) - bc.rest_length;
                bc.lambda.x = (bc.lambda.x + omega_d * beta * err) / denom;
                if (bc.breakable && std::abs(bc.lambda.x) > bc.break_threshold) {
                  bc.broken = true;
                }
                bc.penalty = std::min(beta * 1.5f, k_true);
              }
            }
          }
        }

        for (const BalloonCavity &bal : st.balloons) {
          float cur_vol = 0.0f;
          Array<float3> bgrad(n, float3(0.0f));
          const float3 p_ref = st.pos[bal.vert_offset];
          for (int ti = bal.tri_offset; ti < bal.tri_offset + bal.tri_count; ++ti) {
            const ClothTriangle &t = st.cloth_tris[ti];
            if (!t.torn) {
              const float3 p0 = st.pos[t.v[0]] - p_ref;
              const float3 p1 = st.pos[t.v[1]] - p_ref;
              const float3 p2 = st.pos[t.v[2]] - p_ref;
              cur_vol += math::dot(p0, math::cross(p1, p2)) / 6.0f;
              const float3 g_v = math::cross(p1 - p0, p2 - p0) / 6.0f;
              for (int k = 0; k < 3; ++k) {
                bgrad[t.v[k]] += g_v;
              }
            }
          }
          float sum_w_g2 = 0.0f;
          for (int vi = 0; vi < n; ++vi) {
            if (st.inv_mass[vi] > 0.0f) {
              sum_w_g2 += st.inv_mass[vi] * math::dot(bgrad[vi], bgrad[vi]);
            }
          }
          const float C = cur_vol - bal.rest_volume * bal.overpressure;
          const float denom = std::max(sum_w_g2 + 1.0f / std::max(bal.stiffness * h * h, 1e-6f),
                                       1e-8f);
          const float lam = std::clamp(-C / denom, -20.0f, 20.0f);
          for (int vi = 0; vi < n; ++vi) {
            if (st.inv_mass[vi] > 0.0f && math::dot(bgrad[vi], bgrad[vi]) > 0.0f) {
              const float3 dp = bgrad[vi] * (lam * st.inv_mass[vi]);
              const float dl = math::length(dp);
              st.pos[vi] += (dl > 0.05f) ? (dp * (0.05f / dl)) : dp;
            }
          }
        }

        if (col_passes > 0 && (((it + 1) * col_passes) / iters > (it * col_passes) / iters)) {
          project_colliders_ground(substep_t, true);
          cheb_base_it = it + 1;
        }
      }
    }

    /* CPU Spatial Hash Grain-Grain hard projection + friction. */
    const int G = int(st.grain_indices.size());
    if (G > 0 && settings.enable_self_collision) {
      const float g_cell = std::max(
          (st.has_grain_cohesion ? 1.35f : 1.05f) * (2.0f * st.max_grain_radius + settings.collision_margin),
          0.008f);
      const float inv_gc = 1.0f / g_cell;
      const uint32_t tsize = 65536u;
      const uint32_t tmask = tsize - 1u;
      Array<int> head(tsize, -1);
      Array<int> next_g(G, -1);
      for (int gi = 0; gi < G; ++gi) {
        const float3 &p = st.pos[st.grain_indices[gi]];
        const uint32_t slot = hash_cell(int(std::floor(p.x * inv_gc)),
                                        int(std::floor(p.y * inv_gc)),
                                        int(std::floor(p.z * inv_gc)),
                                        tmask);
        next_g[gi] = head[slot];
        head[slot] = gi;
      }
      const int g_iters = std::max(iters, 6);
      for (int git = 0; git < g_iters; ++git) {
        for (int gi = 0; gi < G; ++gi) {
          const int vi = st.grain_indices[gi];
          const float im_i = st.inv_mass[vi];
          if (im_i <= 0.0f) {
            continue;
          }
          const float3 &xi = st.pos[vi];
          const int cx = int(std::floor(xi.x * inv_gc));
          const int cy = int(std::floor(xi.y * inv_gc));
          const int cz = int(std::floor(xi.z * inv_gc));
          for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
              for (int dx = -1; dx <= 1; ++dx) {
                int gj = head[hash_cell(cx + dx, cy + dy, cz + dz, tmask)];
                while (gj >= 0) {
                  if (gj > gi) {
                    const int vj = st.grain_indices[gj];
                    const float3 diff = st.pos[vi] - st.pos[vj];
                    const float d2 = math::dot(diff, diff);
                    const float min_d = st.radius[vi] + st.radius[vj] + settings.collision_margin;
                    if (d2 < min_d * min_d && d2 > 1e-12f) {
                      const float dist = std::sqrt(d2);
                      const float3 n_vec = diff / dist;
                      const float pen = min_d - dist;
                      const float im_j = st.inv_mass[vj];
                      const float denom = std::max(im_i + im_j, 1e-12f);
                      st.pos[vi] += n_vec * (pen * im_i / denom);
                      st.pos[vj] -= n_vec * (pen * im_j / denom);
                      in_contact[vi] = 1;
                      in_contact[vj] = 1;
                      ++contact_count;
                    }
                  }
                  gj = next_g[gj];
                }
              }
            }
          }
        }
        project_colliders_ground(substep_t, false);
      }
    }

    /* CPU Point-Triangle self-collision & multi-layer cloth stacking (matches GPU logic). */
    if (!st.cloth_tris.is_empty() && settings.enable_self_collision) {
      /* Build active stitch/glue seam exclusion set (Houdini Vellum parity: stitched seam pairs
       * do not push each other apart via self-collision!). */
      Set<uint64_t> stitched_pairs;
      for (const BilateralConstraint &bc : st.constraints) {
        if (!bc.broken && !bc.user_disabled && bc.v0 >= 0 && bc.v1 >= 0 &&
            bc.v0 < n && bc.v1 < n)
        {
          const float r_pad = st.radius[bc.v0] + st.radius[bc.v1] +
                              settings.collision_margin * 2.0f + 0.002f;
          if (bc.kind == DeformableConstraintKind::Stitch ||
              bc.kind == DeformableConstraintKind::Glue ||
              (bc.kind == DeformableConstraintKind::Distance && bc.rest_length <= r_pad))
          {
            const uint32_t lo = uint32_t(std::min(bc.v0, bc.v1));
            const uint32_t hi = uint32_t(std::max(bc.v0, bc.v1));
            stitched_pairs.add((uint64_t(lo) << 32) | uint64_t(hi));
          }
        }
      }
      auto is_stitched_cpu = [&](const int a, const int b) -> bool {
        if (stitched_pairs.is_empty()) {
          return false;
        }
        const uint32_t lo = uint32_t(std::min(a, b));
        const uint32_t hi = uint32_t(std::max(a, b));
        return stitched_pairs.contains((uint64_t(lo) << 32) | uint64_t(hi));
      };
      const float t_cell = std::clamp(st.avg_tri_edge_len * 1.5f, 0.02f, 0.15f);
      const float inv_tc = 1.0f / t_cell;
      const uint32_t tsize = 65536u;
      const uint32_t tmask = tsize - 1u;
      Vector<Vector<int>> buckets(tsize);
      for (const int ti : IndexRange(st.cloth_tris.size())) {
        const ClothTriangle &t = st.cloth_tris[ti];
        if (t.torn || !st.self_collide_flag[t.v[0]]) {
          continue;
        }
        const float pad = t.thickness + st.max_surface_radius + settings.collision_margin;
        const float3 bmin_t = math::min(st.pos[t.v[0]], math::min(st.pos[t.v[1]], st.pos[t.v[2]])) -
                              float3(pad);
        const float3 bmax_t = math::max(st.pos[t.v[0]], math::max(st.pos[t.v[1]], st.pos[t.v[2]])) +
                              float3(pad);
        const int x0 = int(std::floor(bmin_t.x * inv_tc));
        const int y0 = int(std::floor(bmin_t.y * inv_tc));
        const int z0 = int(std::floor(bmin_t.z * inv_tc));
        const int x1 = std::min(x0 + 3, int(std::floor(bmax_t.x * inv_tc)));
        const int y1 = std::min(y0 + 3, int(std::floor(bmax_t.y * inv_tc)));
        const int z1 = std::min(z0 + 3, int(std::floor(bmax_t.z * inv_tc)));
        for (int cz = z0; cz <= z1; ++cz) {
          for (int cy = y0; cy <= y1; ++cy) {
            for (int cx = x0; cx <= x1; ++cx) {
              buckets[hash_cell(cx, cy, cz, tmask)].append(ti);
            }
          }
        }
      }
      for (int vi = 0; vi < n; ++vi) {
        if (!st.self_collide_flag[vi]) {
          continue;
        }
        const float3 xi = st.pos[vi];
        const int cx = int(std::floor(xi.x * inv_tc));
        const int cy = int(std::floor(xi.y * inv_tc));
        const int cz = int(std::floor(xi.z * inv_tc));
        for (const int ti : buckets[hash_cell(cx, cy, cz, tmask)]) {
          const ClothTriangle &t = st.cloth_tris[ti];
          if (is_stitched_cpu(vi, t.v[0]) || is_stitched_cpu(vi, t.v[1]) ||
              is_stitched_cpu(vi, t.v[2]))
          {
            continue;
          }
          const float min_d = st.radius[vi] + t.thickness + settings.collision_margin;
          if (!st.is_grain_flag[vi] && st.body_id[vi] == t.body_index) {
            if (vi == t.v[0] || vi == t.v[1] || vi == t.v[2]) {
              continue;
            }
            const float excl = std::max(min_d * 2.15f, st.rest_edge_len[vi] * 1.40f);
            const float e2 = excl * excl;
            if (math::distance_squared(st.rest_pos[vi], st.rest_pos[t.v[0]]) < e2 ||
                math::distance_squared(st.rest_pos[vi], st.rest_pos[t.v[1]]) < e2 ||
                math::distance_squared(st.rest_pos[vi], st.rest_pos[t.v[2]]) < e2)
            {
              continue;
            }
          }
          float3 bary;
          int feat = 6;
          const float3 cp = host_closest_point_tri_feat(
              st.pos[vi], st.pos[t.v[0]], st.pos[t.v[1]], st.pos[t.v[2]], bary, feat);
          const float3 diff = st.pos[vi] - cp;
          const float d2 = math::dot(diff, diff);
          if (d2 < min_d * min_d && d2 > 1e-12f) {
            const float dist = std::sqrt(d2);
            const float3 n_vec = diff / dist;
            const float pen = std::min(min_d - dist, 0.08f);
            const float im_v = st.inv_mass[vi];
            const float ground_tol = settings.ground_height + t.thickness + 0.0025f;
            const bool block_down = (st.is_grain_flag[vi] != 0 && settings.ground_plane &&
                                     n_vec.z > 0.15f);
            const float im_a = (block_down && st.pos[t.v[0]].z <= ground_tol) ?
                                   0.0f :
                                   st.inv_mass[t.v[0]];
            const float im_b = (block_down && st.pos[t.v[1]].z <= ground_tol) ?
                                   0.0f :
                                   st.inv_mass[t.v[1]];
            const float im_c = (block_down && st.pos[t.v[2]].z <= ground_tol) ?
                                   0.0f :
                                   st.inv_mass[t.v[2]];
            const float denom = im_v + bary.x * bary.x * im_a + bary.y * bary.y * im_b +
                                bary.z * bary.z * im_c;
            if (denom > 1e-12f) {
              const float inv_d = 1.0f / denom;
              st.pos[vi] += n_vec * (pen * im_v * inv_d);
              st.pos[t.v[0]] -= n_vec * (pen * bary.x * im_a * inv_d);
              st.pos[t.v[1]] -= n_vec * (pen * bary.y * im_b * inv_d);
              st.pos[t.v[2]] -= n_vec * (pen * bary.z * im_c * inv_d);
              in_contact[vi] = 1;
              ++contact_count;
            }
          }
        }
      }
    }

    project_colliders_ground(substep_t, false);

    /* Restore true material inv_mass for kinematically locked Pin-to-Target vertices so calc_v
     * records their exact moving target velocity (and un-pinning preserves release momentum!). */
    for (const auto &saved : saved_hard_pin_im) {
      st.inv_mass[saved.first] = saved.second;
    }

    for (BilateralConstraint &bc : st.constraints) {
      bc.lambda *= 0.90f;
      bc.penalty = std::max(bc.stiffness, bc.penalty * 0.90f);
    }

    threading::parallel_for(IndexRange(n), 512, [&](const IndexRange range) {
      for (const int i : range) {
        if (st.inv_mass[i] <= 0.0f) {
          st.vel[i] = float3(0.0f);
          continue;
        }
        float3 v = (st.pos[i] - st.prev_pos[i]) * inv_h;
        const float spd = math::length(v);
        if (in_contact[i] && spd < (st.is_grain_flag[i] ? 0.045f : 0.015f)) {
          v *= 0.25f;
        }
        if (spd > settings.max_velocity && spd > 1e-6f) {
          v *= (settings.max_velocity / spd);
        }
        st.vel[i] = v;
      }
    });
  }

  st.xpbd_substep_counter += substeps;
  r_stats.active_contacts = contact_count;
  r_stats.solver_iterations_done = substeps * iters;
}

/* -------------------------------------------------------------------- */
/** Contiguous Crack-Tip Zipper Tearing & Plasticity */

struct OrderedFanResult {
  bool valid = false;
  bool is_open = false;
  bool is_crack_mouth = false;
  bool has_torn_boundary = false;
  bool has_multi_comp = false;
  int boundary_start = -1;
  int boundary_end = -1;
  Vector<int, 12> ord_tris;
  Vector<int, 12> spokes; /* Size k for closed ring, k+1 for open chain. */
  Vector<int, 12> comp_a; /* Used only when has_multi_comp is true. */
  Vector<int, 12> comp_b;
};

static OrderedFanResult analyze_vertex_fan(const int v,
                                           const UnifiedDeformableState &st,
                                           const Span<int> vert_tris)
{
  OrderedFanResult res;
  struct FanTri {
    int ti;
    int a;
    int b;
  };
  struct SpokeEntry {
    int spoke;
    int f0;
    int f1;
    int deg;
  };
  Vector<FanTri, 12> fan;
  Vector<SpokeEntry, 16> spoke_adj;
  auto add_spoke = [&](const int spk, const int fi) -> bool {
    for (SpokeEntry &se : spoke_adj) {
      if (se.spoke == spk) {
        if (se.deg >= 2) {
          return false; /* Non-manifold fan spoke (>2 tris). */
        }
        se.f1 = fi;
        se.deg = 2;
        return true;
      }
    }
    spoke_adj.append(SpokeEntry{spk, fi, -1, 1});
    return true;
  };
  auto find_spoke = [&](const int spk) -> const SpokeEntry * {
    for (const SpokeEntry &se : spoke_adj) {
      if (se.spoke == spk) {
        return &se;
      }
    }
    return nullptr;
  };

  for (const int ti : vert_tris) {
    const ClothTriangle &t = st.cloth_tris[ti];
    if (t.torn) {
      continue;
    }
    int other[2] = {-1, -1};
    int oc = 0;
    for (int k = 0; k < 3; ++k) {
      if (t.v[k] != v && oc < 2) {
        other[oc++] = t.v[k];
      }
    }
    if (oc != 2) {
      return res;
    }
    const int fi = int(fan.size());
    fan.append(FanTri{ti, other[0], other[1]});
    if (!add_spoke(other[0], fi) || !add_spoke(other[1], fi)) {
      return res;
    }
  }

  const int k = int(fan.size());
  if (k < 2) {
    return res;
  }

  Vector<int, 12> boundary_spokes;
  for (const SpokeEntry &se : spoke_adj) {
    if (se.deg == 1) {
      boundary_spokes.append(se.spoke);
    }
  }

  /* Connected components of fan triangles (handles pinch bridges where two cracks meet). */
  Vector<uint8_t, 12> visited(k, 0);
  auto trace_from = [&](const int start_spoke, const int start_fi) {
    Vector<int, 12> tri_seq;
    Vector<int, 12> spk_seq;
    int cur_fi = start_fi;
    int cur_spk = start_spoke;
    spk_seq.append(cur_spk);
    while (cur_fi >= 0 && !visited[cur_fi]) {
      visited[cur_fi] = 1;
      tri_seq.append(cur_fi);
      const FanTri &ft = fan[cur_fi];
      const int next_spk = (ft.a == cur_spk) ? ft.b : ft.a;
      spk_seq.append(next_spk);
      int next_fi = -1;
      if (const SpokeEntry *se = find_spoke(next_spk)) {
        if (se->f0 != cur_fi && !visited[se->f0]) {
          next_fi = se->f0;
        }
        else if (se->deg == 2 && se->f1 != cur_fi && !visited[se->f1]) {
          next_fi = se->f1;
        }
      }
      cur_fi = next_fi;
      cur_spk = next_spk;
    }
    return std::make_pair(std::move(tri_seq), std::move(spk_seq));
  };

  if (boundary_spokes.is_empty()) {
    /* Closed ring (interior vertex: potential nucleation site). */
    auto [tri_seq, spk_seq] = trace_from(fan[0].a, 0);
    if (int(tri_seq.size()) != k) {
      /* Multiple disconnected closed fans around pinch vertex. */
      res.valid = true;
      res.has_multi_comp = true;
      for (const int fi : tri_seq) {
        res.comp_a.append(fan[fi].ti);
      }
      for (int fi = 0; fi < k; ++fi) {
        if (!visited[fi]) {
          res.comp_b.append(fan[fi].ti);
        }
      }
      return res;
    }
    res.valid = true;
    res.is_open = false;
    for (const int fi : tri_seq) {
      res.ord_tris.append(fan[fi].ti);
    }
    for (int i = 0; i < k; ++i) {
      res.spokes.append(spk_seq[i]);
    }
    return res;
  }

  /* Open fan: check if it's a single chain or multiple components meeting at a pinch. */
  const int b0 = boundary_spokes[0];
  const SpokeEntry *b0_se = find_spoke(b0);
  if (!b0_se) {
    return res;
  }
  const int start_fi = b0_se->f0;
  auto [tri_seq, spk_seq] = trace_from(b0, start_fi);
  if (int(tri_seq.size()) != k) {
    res.valid = true;
    res.has_multi_comp = true;
    for (const int fi : tri_seq) {
      res.comp_a.append(fan[fi].ti);
    }
    for (int fi = 0; fi < k; ++fi) {
      if (!visited[fi]) {
        res.comp_b.append(fan[fi].ti);
      }
    }
    return res;
  }

  if (boundary_spokes.size() != 2) {
    return res;
  }

  res.valid = true;
  res.is_open = true;
  res.boundary_start = spk_seq.first();
  res.boundary_end = spk_seq.last();
  const bool t0 = (st.torn_flag[res.boundary_start] != 0);
  const bool t1 = (st.torn_flag[res.boundary_end] != 0);
  res.has_torn_boundary = (t0 || t1);
  res.is_crack_mouth = (t0 && t1 &&
                        math::distance_squared(st.rest_pos[res.boundary_start],
                                               st.rest_pos[res.boundary_end]) < 1e-10f);
  res.ord_tris.reserve(k);
  for (const int fi : tri_seq) {
    res.ord_tris.append(fan[fi].ti);
  }
  res.spokes = std::move(spk_seq);
  return res;
}

static bool patch_xpbd_constraints_after_tear(UnifiedDeformableState &st,
                                              HostCudaPackCache &pc,
                                              const int orig_n,
                                              const Span<int> split_orig_verts,
                                              const Map<int, int> &split_parent)
{
  const int new_n = int(st.pos.size());
  if (new_n <= orig_n || st.xpbd_edge_color_offsets.size() < 2 ||
      int(split_orig_verts.size()) > 1024)
  {
    return false;
  }

  /* Pre-cache per-body mesh quad-map metadata ONCE per body (avoids per-tri SharedCache calls). */
  struct BodyQuadInfo {
    bool valid = false;
    Span<int> ctri_faces;
    OffsetIndices<int> faces;
  };
  Array<BodyQuadInfo> body_quad_info(st.bodies.size());
  Array<uint8_t> body_checked(st.bodies.size(), 0);
  for (const int v : split_orig_verts) {
    const int bi = st.body_id[v];
    if (bi < 0 || bi >= int(st.bodies.size())) {
      return false;
    }
    if (body_checked[bi]) {
      continue;
    }
    body_checked[bi] = 1;
    const BodySlice &bs = st.bodies[bi];
    if (const Mesh *m = bs.template_geo.get_mesh()) {
      if (m->faces_num > 0) {
        if (bs.tri_count != int(m->corner_tris().size())) {
          return false;
        }
        if (ELEM(bs.kind, DeformableBodyKind::Cloth, DeformableBodyKind::Balloon) &&
            bs.vert_count > 0)
        {
          body_quad_info[bi].valid = true;
          body_quad_info[bi].ctri_faces = m->corner_tri_faces();
          body_quad_info[bi].faces = m->faces();
        }
      }
    }
  }

  Array<uint8_t> affected_v(new_n, 0);
  for (const int v : split_orig_verts) {
    if (v >= 0 && v < new_n) {
      affected_v[v] = 1;
    }
  }
  for (int v = orig_n; v < new_n; ++v) {
    affected_v[v] = 1;
  }

  auto pair_key = [](const int a, const int b) -> uint64_t {
    const uint32_t lo = uint32_t(std::min(a, b));
    const uint32_t hi = uint32_t(std::max(a, b));
    return (uint64_t(lo) << 32) | uint64_t(hi);
  };
  auto root_orig = [&](int v) -> int {
    int guard = 0;
    while (v >= orig_n && guard < 16) {
      const int *p = split_parent.lookup_ptr(v);
      if (!p) {
        break;
      }
      v = *p;
      ++guard;
    }
    return v;
  };

  /* 1. Patch xpbd_bends in parallel (~0.04 ms): splitting a vertex into disjoint copies can
   *    NEVER introduce a vertex conflict in any existing bend color batch! */
  const int num_bends = int(st.xpbd_bends.size());
  const int total_tris = int(st.cloth_tris.size());
  if (num_bends > 0) {
    threading::parallel_for(IndexRange(num_bends), 1024, [&](const IndexRange r) {
      for (const int bi_idx : r) {
        XpbdBendConstraint &b = st.xpbd_bends[bi_idx];
        if (!b.active) {
          continue;
        }
        if (!affected_v[b.v0] && !affected_v[b.v1] && !affected_v[b.v2] && !affected_v[b.v3]) {
          continue;
        }
        if (b.tri0 < 0 || b.tri0 >= total_tris || b.tri1 < 0 || b.tri1 >= total_tris) {
          b.active = 0;
          continue;
        }
        const ClothTriangle &t0 = st.cloth_tris[b.tri0];
        const ClothTriangle &t1 = st.cloth_tris[b.tri1];
        if (t0.torn || t1.torn) {
          b.active = 0;
          continue;
        }
        int shared[3];
        int sc = 0;
        int w0 = -1;
        for (int k = 0; k < 3; ++k) {
          const int tv = t0.v[k];
          if (tv == t1.v[0] || tv == t1.v[1] || tv == t1.v[2]) {
            shared[sc++] = tv;
          }
          else {
            w0 = tv;
          }
        }
        int w1 = -1;
        for (int k = 0; k < 3; ++k) {
          const int tv = t1.v[k];
          if (tv != t0.v[0] && tv != t0.v[1] && tv != t0.v[2]) {
            w1 = tv;
          }
        }
        if (sc != 2 || w0 < 0 || w1 < 0) {
          b.active = 0;
          continue;
        }
        if (b.quad_split_kind == 3) {
          /* Quad axis-edge symmetric hinge touching a freshly split vertex: deactivate cleanly
           * to guarantee zero cross-crack bend coupling during live tearing. */
          b.active = 0;
          continue;
        }
        if (b.quad_split_kind == 2) {
          /* Cross-diagonal '\' hinge: shared[0..1] are the wings (v0, v1), w0/w1 are the edge (v2, v3). */
          const float d0_v0 = math::distance_squared(st.rest_pos[shared[0]], st.rest_pos[b.v0]);
          const float d1_v0 = math::distance_squared(st.rest_pos[shared[1]], st.rest_pos[b.v0]);
          const int new_v0 = (d0_v0 <= d1_v0) ? shared[0] : shared[1];
          const int new_v1 = (d0_v0 <= d1_v0) ? shared[1] : shared[0];
          const float dw0_v2 = math::distance_squared(st.rest_pos[w0], st.rest_pos[b.v2]);
          const float dw1_v2 = math::distance_squared(st.rest_pos[w1], st.rest_pos[b.v2]);
          b.v0 = new_v0;
          b.v1 = new_v1;
          b.v2 = (dw0_v2 <= dw1_v2) ? w0 : w1;
          b.v3 = (dw0_v2 <= dw1_v2) ? w1 : w0;
          continue;
        }
        const float d0_v2 = math::distance_squared(st.rest_pos[shared[0]], st.rest_pos[b.v2]);
        const float d1_v2 = math::distance_squared(st.rest_pos[shared[1]], st.rest_pos[b.v2]);
        const int new_v2 = (d0_v2 <= d1_v2) ? shared[0] : shared[1];
        const int new_v3 = (d0_v2 <= d1_v2) ? shared[1] : shared[0];
        const float dw0_v0 = math::distance_squared(st.rest_pos[w0], st.rest_pos[b.v0]);
        const float dw1_v0 = math::distance_squared(st.rest_pos[w1], st.rest_pos[b.v0]);
        b.v0 = (dw0_v0 <= dw1_v0) ? w0 : w1;
        b.v1 = (dw0_v0 <= dw1_v0) ? w1 : w0;
        b.v2 = new_v2;
        b.v3 = new_v3;
      }
    });
  }

  /* 2. Collect ONLY live triangle edges and quad cross-diagonals touching an affected vertex. */
  Map<uint64_t, int> live_tri_edges;
  Map<uint64_t, int> live_quad_diags;
  Set<uint64_t> live_cloth_tri_diags;
  Set<uint64_t> visited_quad_orig_pairs;
  Array<uint8_t> visited_quad_orig_v(new_n, 0);
  Set<int64_t> visited_quads;
  Vector<int> affected_tris;
  Set<int> affected_tri_set;
  for (int v = 0; v < new_n; ++v) {
    if (!affected_v[v]) {
      continue;
    }
    const int tb = st.vert_tri_offsets[v];
    const int te = st.vert_tri_offsets[v + 1];
    for (int e = tb; e < te; ++e) {
      const int ti = st.vert_tri_indices[e];
      if (affected_tri_set.add(ti)) {
        affected_tris.append(ti);
      }
    }
  }
  for (const int ti : affected_tris) {
    const ClothTriangle &t = st.cloth_tris[ti];
    if (t.torn || t.collision_only) {
      continue;
    }
    const int pairs[3][2] = {{t.v[0], t.v[1]}, {t.v[1], t.v[2]}, {t.v[2], t.v[0]}};
    for (int k = 0; k < 3; ++k) {
      const int a = pairs[k][0];
      const int b = pairs[k][1];
      if (a != b && (affected_v[a] || affected_v[b])) {
        const float rest_l = math::distance(st.rest_pos[a], st.rest_pos[b]);
        if (rest_l >= 1e-6f) {
          live_tri_edges.add(pair_key(a, b), t.body_index);
        }
      }
    }
    /* Check quad partner for live post-split opposite cross-diagonal (bit 4 = 16). */
    const BodySlice &bs = st.bodies[t.body_index];
    const BodyQuadInfo &bqi = body_quad_info[t.body_index];
    if (bqi.valid) {
      const int local_ti = ti - bs.tri_offset;
      if (local_ti >= 0 && local_ti < bs.tri_count) {
        const Span<int> ctri_faces = bqi.ctri_faces;
        const int fi = ctri_faces[local_ti];
        if (bqi.faces[fi].size() == 4) {
          const int64_t qk = (int64_t(t.body_index) << 32) | uint32_t(fi);
          if (visited_quads.add(qk)) {
            int partner_local = -1;
            if (local_ti + 1 < bs.tri_count && ctri_faces[local_ti + 1] == fi) {
              partner_local = local_ti + 1;
            }
            else if (local_ti - 1 >= 0 && ctri_faces[local_ti - 1] == fi) {
              partner_local = local_ti - 1;
            }
            if (partner_local >= 0) {
              const ClothTriangle &t0 = st.cloth_tris[bs.tri_offset +
                                                      std::min(local_ti, partner_local)];
              const ClothTriangle &t1 = st.cloth_tris[bs.tri_offset +
                                                      std::max(local_ti, partner_local)];
              /* Record all pre-split vertex pairs of this quad so even an unsplit cross-
               * diagonal bridging a split main diagonal is reliably invalidated! */
              int qorig[6];
              int qoc = 0;
              auto push_qo = [&](const int gv) {
                const int rv = root_orig(gv);
                for (int qi = 0; qi < qoc; ++qi) {
                  if (qorig[qi] == rv) {
                    return;
                  }
                }
                if (qoc < 6) {
                  qorig[qoc++] = rv;
                }
              };
              for (int k = 0; k < 3; ++k) {
                push_qo(t0.v[k]);
                push_qo(t1.v[k]);
              }
              for (int ia = 0; ia < qoc; ++ia) {
                if (qorig[ia] >= 0 && qorig[ia] < new_n) {
                  visited_quad_orig_v[qorig[ia]] = 1;
                }
                for (int ib = ia + 1; ib < qoc; ++ib) {
                  visited_quad_orig_pairs.add(pair_key(qorig[ia], qorig[ib]));
                }
              }
              if (!t0.torn && !t1.torn) {
                int shared_cnt = 0;
                int shared_v[2] = {-1, -1};
                int u0 = -1, u1 = -1;
                for (int k0 = 0; k0 < 3; ++k0) {
                  const int v0 = t0.v[k0];
                  if (v0 == t1.v[0] || v0 == t1.v[1] || v0 == t1.v[2]) {
                    if (shared_cnt < 2) {
                      shared_v[shared_cnt] = v0;
                    }
                    ++shared_cnt;
                  }
                  else {
                    u0 = v0;
                  }
                }
                for (int k1 = 0; k1 < 3; ++k1) {
                  const int v1 = t1.v[k1];
                  if (v1 != t0.v[0] && v1 != t0.v[1] && v1 != t0.v[2]) {
                    u1 = v1;
                  }
                }
                auto has_tri_edge = [&](const int a, const int b) -> bool {
                  const int tb = st.vert_tri_offsets[a];
                  const int te = st.vert_tri_offsets[a + 1];
                  for (int e_i = tb; e_i < te; ++e_i) {
                    const ClothTriangle &tr = st.cloth_tris[st.vert_tri_indices[e_i]];
                    if (!tr.torn && !tr.collision_only &&
                        (tr.v[0] == b || tr.v[1] == b || tr.v[2] == b))
                    {
                      return true;
                    }
                  }
                  return false;
                };
                if (shared_cnt == 2 && u0 >= 0 && u1 >= 0 && u0 != u1 && !has_tri_edge(u0, u1)) {
                  live_quad_diags.add(pair_key(u0, u1), t.body_index);
                  if (bs.kind == DeformableBodyKind::Cloth && shared_v[0] >= 0 &&
                      shared_v[1] >= 0 && shared_v[0] != shared_v[1])
                  {
                    live_cloth_tri_diags.add(pair_key(shared_v[0], shared_v[1]));
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  /* 3. Patch existing xpbd_edges touching affected_v in-place & capture pre-split templates. */
  Map<uint64_t, XpbdEdgeConstraint> orig_tri_tpl;
  Map<uint64_t, XpbdEdgeConstraint> orig_diag_tpl;
  Map<uint64_t, Vector<uint64_t, 4>> orig_to_live_tri;
  for (const auto &item : live_tri_edges.items()) {
    const int a = int(item.key >> 32);
    const int b = int(item.key & 0xffffffffULL);
    orig_to_live_tri.lookup_or_add_default(pair_key(root_orig(a), root_orig(b))).append(item.key);
  }

  int dead_edges = 0;
  for (XpbdEdgeConstraint &e : st.xpbd_edges) {
    if ((e.flags & 1) != 0) {
      ++dead_edges;
      continue;
    }
    const bool is_diag = (e.flags & 16) != 0;
    if (!affected_v[e.v0] && !affected_v[e.v1]) {
      if (!is_diag || !visited_quad_orig_v[e.v0] || !visited_quad_orig_v[e.v1] ||
          !visited_quad_orig_pairs.contains(pair_key(e.v0, e.v1)))
      {
        continue;
      }
    }
    const uint64_t ek = pair_key(e.v0, e.v1);
    if (!is_diag) {
      orig_tri_tpl.add(ek, e);
      auto sync_cloth_tri_diag = [&](const uint64_t live_k) {
        if (e.body_index >= 0 && e.body_index < int(st.bodies.size()) &&
            st.bodies[e.body_index].kind == DeformableBodyKind::Cloth)
        {
          if (live_cloth_tri_diags.contains(live_k)) {
            e.compress_stiffness = 0.0f;
            e.flags |= 32;
          }
          else if ((e.flags & 32) != 0) {
            /* Quad tore down this triangulation diagonal: it is now a free boundary edge. */
            e.compress_stiffness = st.bodies[e.body_index].compress_stiffness;
            e.flags &= ~32;
          }
        }
      };
      if (live_tri_edges.remove(ek)) {
        sync_cloth_tri_diag(ek);
        continue;
      }
      /* Try moving edge in-place to one unclaimed live split copy (0 color conflicts!). */
      bool moved = false;
      if (auto *live_list = orig_to_live_tri.lookup_ptr(ek)) {
        for (const uint64_t lk : *live_list) {
          if (live_tri_edges.remove(lk)) {
            e.v0 = int(lk >> 32);
            e.v1 = int(lk & 0xffffffffULL);
            sync_cloth_tri_diag(lk);
            moved = true;
            break;
          }
        }
      }
      if (!moved) {
        e.flags |= 1;
        ++dead_edges;
      }
    }
    else {
      orig_diag_tpl.add(ek, e);
      if (live_quad_diags.remove(ek)) {
        continue;
      }
      e.flags |= 1;
      ++dead_edges;
    }
  }

  /* 4. Construct remaining newly formed seam edges & moved quad cross-diagonals. */
  Vector<XpbdEdgeConstraint> new_edges;
  new_edges.reserve(live_tri_edges.size() + live_quad_diags.size());
  auto append_new_edge = [&](const uint64_t key, const int body_idx, const bool is_diag) {
    const int a = int(key >> 32);
    const int b = int(key & 0xffffffffULL);
    const uint64_t ok = pair_key(root_orig(a), root_orig(b));
    const XpbdEdgeConstraint *tpl = is_diag ? orig_diag_tpl.lookup_ptr(ok) :
                                              orig_tri_tpl.lookup_ptr(ok);
    const BodySlice &bs = st.bodies[body_idx];
    const bool is_cloth_diag = (bs.kind == DeformableBodyKind::Cloth) &&
                               (is_diag || live_cloth_tri_diags.contains(key));
    XpbdEdgeConstraint ne;
    if (tpl != nullptr) {
      ne = *tpl;
      ne.v0 = a;
      ne.v1 = b;
      ne.flags = is_diag ? 16 : (is_cloth_diag ? 32 : 0);
      if (is_cloth_diag) {
        ne.compress_stiffness = 0.0f;
      }
      else if ((tpl->flags & 32) != 0) {
        /* Quad tore down this diagonal: restore structural compression on the new seam edge. */
        ne.compress_stiffness = bs.compress_stiffness;
      }
    }
    else {
      const float rls = std::clamp(bs.rest_length_scale, 0.1f, 3.0f);
      const float base_l = math::distance(st.rest_pos[a], st.rest_pos[b]);
      if (base_l * rls < 1e-6f) {
        return;
      }
      ne.v0 = a;
      ne.v1 = b;
      ne.body_index = body_idx;
      ne.base_rest_length = base_l;
      ne.rest_length = base_l * rls;
      ne.stiffness = bs.stretch_stiffness;
      ne.compress_stiffness = is_cloth_diag ? 0.0f : bs.compress_stiffness;
      ne.damping_ratio = bs.stretch_damping;
      ne.break_threshold = bs.enable_tearing ? bs.tear_threshold : 0.0f;
      ne.flags = is_diag ? 16 : (is_cloth_diag ? 32 : 0);
    }
    new_edges.append(ne);
  };
  for (const auto &item : live_tri_edges.items()) {
    append_new_edge(item.key, item.value, false);
  }
  for (const auto &item : live_quad_diags.items()) {
    append_new_edge(item.key, item.value, true);
  }

  /* 5. Assign conflict-free colors to new_edges in O(E) and compact/merge color batches. */
  if (!new_edges.is_empty() || dead_edges > 0) {
    std::sort(new_edges.begin(),
              new_edges.end(),
              [](const XpbdEdgeConstraint &a, const XpbdEdgeConstraint &b) {
                if (a.v0 != b.v0) {
                  return a.v0 < b.v0;
                }
                return a.v1 < b.v1;
              });
    int num_colors = std::max(0, int(st.xpbd_edge_color_offsets.size()) - 1);
    Vector<int> new_edge_color(new_edges.size(), 0);
    if (!new_edges.is_empty()) {
      Array<uint8_t> need_mask(new_n, 0);
      for (const XpbdEdgeConstraint &ne : new_edges) {
        need_mask[ne.v0] = 1;
        need_mask[ne.v1] = 1;
      }
      Map<int, uint64_t> used_lo;
      Map<int, uint64_t> used_hi;
      for (int c = 0; c < num_colors; ++c) {
        const int bs = st.xpbd_edge_color_offsets[c];
        const int be = st.xpbd_edge_color_offsets[c + 1];
        const uint64_t bit = (c < 64) ? (1ULL << uint64_t(c)) :
                                        ((c < 128) ? (1ULL << uint64_t(c - 64)) : 0ULL);
        for (int idx = bs; idx < be; ++idx) {
          const XpbdEdgeConstraint &e = st.xpbd_edges[idx];
          if ((e.flags & 1) != 0) {
            continue;
          }
          if (need_mask[e.v0] && st.inv_mass[e.v0] > 0.0f) {
            if (c < 64) {
              used_lo.lookup_or_add_default(e.v0) |= bit;
            }
            else if (c < 128) {
              used_hi.lookup_or_add_default(e.v0) |= bit;
            }
          }
          if (need_mask[e.v1] && st.inv_mass[e.v1] > 0.0f) {
            if (c < 64) {
              used_lo.lookup_or_add_default(e.v1) |= bit;
            }
            else if (c < 128) {
              used_hi.lookup_or_add_default(e.v1) |= bit;
            }
          }
        }
      }
      for (const int ni : IndexRange(new_edges.size())) {
        const XpbdEdgeConstraint &ne = new_edges[ni];
        uint64_t ulo = 0ULL, uhi = 0ULL;
        if (st.inv_mass[ne.v0] > 0.0f) {
          ulo |= used_lo.lookup_default(ne.v0, 0ULL);
          uhi |= used_hi.lookup_default(ne.v0, 0ULL);
        }
        if (st.inv_mass[ne.v1] > 0.0f) {
          ulo |= used_lo.lookup_default(ne.v1, 0ULL);
          uhi |= used_hi.lookup_default(ne.v1, 0ULL);
        }
        int c = 127;
        if (~ulo != 0ULL) {
          c = ctz64_nonzero(~ulo);
        }
        else if (~uhi != 0ULL) {
          c = 64 + ctz64_nonzero(~uhi);
        }
        new_edge_color[ni] = c;
        num_colors = std::max(num_colors, c + 1);
        const uint64_t bit = (c < 64) ? (1ULL << uint64_t(c)) :
                                        ((c < 128) ? (1ULL << uint64_t(c - 64)) : 0ULL);
        if (st.inv_mass[ne.v0] > 0.0f) {
          if (c < 64) {
            used_lo.lookup_or_add_default(ne.v0) |= bit;
          }
          else if (c < 128) {
            used_hi.lookup_or_add_default(ne.v0) |= bit;
          }
        }
        if (st.inv_mass[ne.v1] > 0.0f) {
          if (c < 64) {
            used_lo.lookup_or_add_default(ne.v1) |= bit;
          }
          else if (c < 128) {
            used_hi.lookup_or_add_default(ne.v1) |= bit;
          }
        }
      }
    }

    const int old_num_colors = std::max(0, int(st.xpbd_edge_color_offsets.size()) - 1);
    Vector<Vector<int, 4>> new_by_color(num_colors);
    for (const int ni : IndexRange(new_edges.size())) {
      new_by_color[new_edge_color[ni]].append(ni);
    }
    Vector<XpbdEdgeConstraint> merged_edges;
    merged_edges.reserve(st.xpbd_edges.size() + new_edges.size());
    Vector<int> merged_offsets;
    merged_offsets.reserve(num_colors + 1);
    merged_offsets.append(0);
    for (int c = 0; c < num_colors; ++c) {
      if (c < old_num_colors) {
        const int bs = st.xpbd_edge_color_offsets[c];
        const int be = st.xpbd_edge_color_offsets[c + 1];
        if (dead_edges == 0) {
          merged_edges.extend(st.xpbd_edges.as_span().slice(bs, be - bs));
        }
        else {
          for (int idx = bs; idx < be; ++idx) {
            if ((st.xpbd_edges[idx].flags & 1) == 0) {
              merged_edges.append(st.xpbd_edges[idx]);
            }
          }
        }
      }
      for (const int ni : new_by_color[c]) {
        merged_edges.append(new_edges[ni]);
      }
      if (int(merged_edges.size()) > merged_offsets.last()) {
        merged_offsets.append(int(merged_edges.size()));
      }
    }
    st.xpbd_edges = std::move(merged_edges);
    st.xpbd_edge_color_offsets = std::move(merged_offsets);
  }

  /* 6. Rebuild vertex -> xpbd_edge CSR in O(E). */
  st.vert_xpbd_edge_offsets.reinitialize(new_n + 1);
  st.vert_xpbd_edge_offsets.fill(0);
  for (const int ei : IndexRange(st.xpbd_edges.size())) {
    const XpbdEdgeConstraint &e = st.xpbd_edges[ei];
    if ((e.flags & 1) == 0) {
      if (e.v0 >= 0 && e.v0 < new_n) {
        st.vert_xpbd_edge_offsets[e.v0 + 1]++;
      }
      if (e.v1 >= 0 && e.v1 < new_n) {
        st.vert_xpbd_edge_offsets[e.v1 + 1]++;
      }
    }
  }
  for (int v = 0; v < new_n; ++v) {
    st.vert_xpbd_edge_offsets[v + 1] += st.vert_xpbd_edge_offsets[v];
  }
  st.vert_xpbd_edge_indices.reinitialize(st.vert_xpbd_edge_offsets.last());
  Vector<int> ecur = st.vert_xpbd_edge_offsets;
  for (const int ei : IndexRange(st.xpbd_edges.size())) {
    const XpbdEdgeConstraint &e = st.xpbd_edges[ei];
    if ((e.flags & 1) == 0) {
      if (e.v0 >= 0 && e.v0 < new_n) {
        st.vert_xpbd_edge_indices[ecur[e.v0]++] = ei;
      }
      if (e.v1 >= 0 && e.v1 < new_n) {
        st.vert_xpbd_edge_indices[ecur[e.v1]++] = ei;
      }
    }
  }

  /* 7. Incrementally extend AVBD extended vertex coloring (zero 2.5 ms DSatur rebuild!). */
  if (st.coloring.num_colors > 0 && st.coloring.num_colors < 128 &&
      int(st.coloring.vertex_color.size()) == orig_n)
  {
    st.coloring.vertex_color.resize(new_n, -1);
    for (int vn = orig_n; vn < new_n; ++vn) {
      uint64_t ulo = 0ULL, uhi = 0ULL;
      auto mark_nbr = [&](const int u) {
        if (u >= 0 && u < new_n && u != vn) {
          const int uc = st.coloring.vertex_color[u];
          if (uc >= 0 && uc < 64) {
            ulo |= (1ULL << uint64_t(uc));
          }
          else if (uc >= 64 && uc < 128) {
            uhi |= (1ULL << uint64_t(uc - 64));
          }
        }
      };
      for (int e = st.vert_tri_offsets[vn]; e < st.vert_tri_offsets[vn + 1]; ++e) {
        const ClothTriangle &t = st.cloth_tris[st.vert_tri_indices[e]];
        if (!t.torn && !t.collision_only) {
          mark_nbr(t.v[0]);
          mark_nbr(t.v[1]);
          mark_nbr(t.v[2]);
        }
      }
      for (int e = st.vert_xpbd_edge_offsets[vn]; e < st.vert_xpbd_edge_offsets[vn + 1]; ++e) {
        const XpbdEdgeConstraint &ed = st.xpbd_edges[st.vert_xpbd_edge_indices[e]];
        if ((ed.flags & 1) == 0) {
          mark_nbr(ed.v0);
          mark_nbr(ed.v1);
        }
      }
      if (pc.avbd_colored_with_hinges) {
        for (int e = st.vert_hinge_offsets[vn]; e < st.vert_hinge_offsets[vn + 1]; ++e) {
          const DihedralHinge &hg = st.hinges[st.vert_hinge_indices[e]];
          if (hg.active) {
            mark_nbr(hg.v[0]);
            mark_nbr(hg.v[1]);
            mark_nbr(hg.v[2]);
            mark_nbr(hg.v[3]);
          }
        }
      }
      for (int e = st.vert_cons_offsets[vn]; e < st.vert_cons_offsets[vn + 1]; ++e) {
        const BilateralConstraint &bc = st.constraints[st.vert_cons_indices[e]];
        if (!bc.broken && !bc.user_disabled) {
          mark_nbr(bc.v0);
          mark_nbr(bc.v1);
        }
      }
      const int parent_c = st.coloring.vertex_color[root_orig(vn)];
      int c = -1;
      if (parent_c >= 0 && parent_c < 64 && (ulo & (1ULL << uint64_t(parent_c))) == 0ULL) {
        c = parent_c;
      }
      else if (parent_c >= 64 && parent_c < 128 &&
               (uhi & (1ULL << uint64_t(parent_c - 64))) == 0ULL)
      {
        c = parent_c;
      }
      else if (~ulo != 0ULL) {
        c = ctz64_nonzero(~ulo);
      }
      else if (~uhi != 0ULL) {
        c = 64 + ctz64_nonzero(~uhi);
      }
      if (c < 0 || c >= 128) {
        st.coloring = VertexColoring{};
        break;
      }
      st.coloring.vertex_color[vn] = c;
      st.coloring.num_colors = std::max(st.coloring.num_colors, c + 1);
    }
    if (st.coloring.num_colors > 0) {
      const int nc = st.coloring.num_colors;
      st.coloring.color_offsets.reinitialize(nc + 1);
      st.coloring.color_offsets.fill(0);
      for (int i = 0; i < new_n; ++i) {
        const int c = st.coloring.vertex_color[i];
        if (c >= 0 && c < nc) {
          st.coloring.color_offsets[c + 1]++;
        }
      }
      for (int c = 0; c < nc; ++c) {
        st.coloring.color_offsets[c + 1] += st.coloring.color_offsets[c];
      }
      st.coloring.color_verts.reinitialize(st.coloring.color_offsets.last());
      Vector<int> cur = st.coloring.color_offsets;
      for (int i = 0; i < new_n; ++i) {
        const int c = st.coloring.vertex_color[i];
        if (c >= 0 && c < nc) {
          st.coloring.color_verts[cur[c]++] = i;
        }
      }
    }
  }
  else {
    st.coloring = VertexColoring{};
  }
  return true;
}

static int apply_plasticity_and_tearing(UnifiedDeformableState &st,
                                        HostCudaPackCache &pc,
                                        const bool separate_cracks,
                                        const bool write_point_strain_stress = false)
{
  bool any_tear = false;
  bool any_plast = false;
  for (const BodySlice &bs : st.bodies) {
    any_tear |= bs.enable_tearing;
    any_plast |= bs.enable_plasticity;
  }
  if (!any_tear && !any_plast) {
    return 0;
  }

  int newly_torn = 0;
  const int num_tris = int(st.cloth_tris.size());
  Vector<float> tri_s0(num_tris, 0.0f);
  Vector<float> tri_s1(num_tris, 0.0f);
  Vector<float3> tri_u0(num_tris, float3(1.0f, 0.0f, 0.0f));

  /* 1. Compute cloth principal stretch SVD in parallel + plasticity update (single pass also
   *    feeds NeDO point-domain strain/stress, eliminating duplicate 60k-SVD CPU loops!). */
  std::atomic<bool> plast_dirty{false};
  std::atomic<bool> any_tri_can_tear{false};
  threading::parallel_for(IndexRange(num_tris), 512, [&](const IndexRange r) {
    bool local_dirty = false;
    bool local_can_tear = false;
    for (const int ti : r) {
      ClothTriangle &t = st.cloth_tris[ti];
      if (t.torn || t.collision_only) {
        continue;
      }
      const BodySlice &bs = st.bodies[t.body_index];
      if (!bs.enable_tearing && !bs.enable_plasticity && !write_point_strain_stress) {
        continue;
      }
      const float3 d1 = st.pos[t.v[1]] - st.pos[t.v[0]];
      const float3 d2 = st.pos[t.v[2]] - st.pos[t.v[0]];
      const float3 f0 = d1 * t.dm_inv00 + d2 * t.dm_inv10;
      const float3 f1 = d1 * t.dm_inv01 + d2 * t.dm_inv11;
      float s0, s1, cv, sv;
      float3 u0, u1;
      host_svd_3x2(f0, f1, s0, s1, cv, sv, u0, u1);
      tri_s0[ti] = s0;
      tri_s1[ti] = s1;
      tri_u0[ti] = u0;
      if (bs.enable_tearing && bs.tear_threshold > 0.0f) {
        const float trigger = bs.has_splits ? 1.005f : (bs.tear_threshold * 0.96f);
        if (s0 > trigger) {
          local_can_tear = true;
        }
      }

      if (bs.enable_plasticity && (s0 - 1.0f) > bs.plastic_yield) {
        /* Unconditionally stable isotropic stretch plasticity (preserves positive det(Dm^-1)!). */
        const float rate = std::clamp(bs.plastic_rate * 0.04f, 0.0f, 0.15f);
        const float target_s = std::clamp(s0, 0.85f, 1.35f);
        const float eff_s = 1.0f + (target_s - 1.0f) * rate;
        const float inv_s = 1.0f / eff_s;
        t.dm_inv00 *= inv_s;
        t.dm_inv01 *= inv_s;
        t.dm_inv10 *= inv_s;
        t.dm_inv11 *= inv_s;
        t.rest_area *= (eff_s * eff_s);
        local_dirty = true;
      }
    }
    if (local_dirty) {
      plast_dirty.store(true, std::memory_order_relaxed);
    }
    if (local_can_tear) {
      any_tri_can_tear.store(true, std::memory_order_relaxed);
    }
  });
  if (write_point_strain_stress) {
    threading::parallel_for(st.pos.index_range(), 1024, [&](const IndexRange r) {
      for (const int i : r) {
        float strain = 0.0f, stress = 0.0f;
        int count = 0;
        if (i + 1 < int(st.vert_tri_offsets.size())) {
          for (int k = st.vert_tri_offsets[i]; k < st.vert_tri_offsets[i + 1]; ++k) {
            const int ti = st.vert_tri_indices[k];
            const ClothTriangle &t = st.cloth_tris[ti];
            if (t.torn || t.collision_only) {
              continue;
            }
            const float extension = std::max(tri_s0[ti] - 1.0f, 0.0f);
            strain += extension;
            stress += extension * (t.mu + t.lambda);
            count++;
          }
        }
        st.strain[i] = strain / float(std::max(count, 1));
        st.stress[i] = stress / float(std::max(count, 1));
      }
    });
  }
  if (plast_dirty.load(std::memory_order_relaxed)) {
    st.gpu_dirty_tris = true;
  }

  /* 1b. Dihedral Hinge Bending Plasticity (authentic foil/paper permanent creasing!). */
  if (any_plast && !st.hinges.is_empty()) {
    std::atomic<bool> hinge_dirty{false};
    threading::parallel_for(IndexRange(st.hinges.size()), 512, [&](const IndexRange r) {
      bool local_hd = false;
      for (const int hi : r) {
        DihedralHinge &hg = st.hinges[hi];
        if (!hg.active) {
          continue;
        }
        const BodySlice &bs = st.bodies[hg.body_index];
        if (!bs.enable_plasticity) {
          continue;
        }
        const float3 &p0 = st.pos[hg.v[0]];
        const float3 &p1 = st.pos[hg.v[1]];
        const float3 &p2 = st.pos[hg.v[2]];
        const float3 &p3 = st.pos[hg.v[3]];
        const float3 e = p1 - p0;
        const float elen = math::length(e);
        const float3 n1_r = math::cross(e, p2 - p0);
        const float3 n2_r = math::cross(p3 - p0, e);
        const float a1 = math::length(n1_r);
        const float a2 = math::length(n2_r);
        if (elen < 1e-6f || a1 < 1e-7f || a2 < 1e-7f) {
          continue;
        }
        const float3 n1 = n1_r / a1;
        const float3 n2 = n2_r / a2;
        const float theta = std::atan2(math::dot(math::cross(n1, n2), e / elen),
                                       std::clamp(math::dot(n1, n2), -1.0f, 1.0f));
        const float dtheta = wrap_angle(theta - hg.rest_angle);
        /* UI Plastic Yield is in degrees (default 15 deg); convert to radians. */
        const float yield_rad = std::max(bs.plastic_yield * (float(M_PI) / 180.0f), 1e-4f);
        if (std::abs(dtheta) > yield_rad) {
          const float rate = std::clamp(bs.plastic_rate * 0.25f, 0.0f, 0.6f);
          hg.rest_angle = wrap_angle(hg.rest_angle + dtheta * rate);
          local_hd = true;
        }
      }
      if (local_hd) {
        hinge_dirty.store(true, std::memory_order_relaxed);
      }
    });
    if (hinge_dirty.load(std::memory_order_relaxed)) {
      st.gpu_dirty_hinges = true;
    }
  }

  /* 1c. Houdini 22 XPBD Dihedral Bend Plasticity (plasticDeformation with hardening!). */
  if (any_plast && !st.xpbd_bends.is_empty()) {
    std::atomic<bool> bend_dirty{false};
    threading::parallel_for(IndexRange(st.xpbd_bends.size()), 512, [&](const IndexRange r) {
      bool local_bd = false;
      for (const int bi_idx : r) {
        XpbdBendConstraint &b = st.xpbd_bends[bi_idx];
        if (!b.active) {
          continue;
        }
        const BodySlice &bs = st.bodies[b.body_index];
        if (!bs.enable_plasticity) {
          continue;
        }
        const float3 &p0 = st.pos[b.v0];
        const float3 &p1 = st.pos[b.v1];
        const float3 &p2 = st.pos[b.v2];
        const float3 &p3 = st.pos[b.v3];
        const float3 e = p3 - p2;
        const float elen = math::length(e);
        const float3 n1_r = math::cross(p3 - p0, p2 - p0);
        const float3 n2_r = math::cross(p2 - p1, p3 - p1);
        const float n1l2 = math::dot(n1_r, n1_r);
        const float n2l2 = math::dot(n2_r, n2_r);
        if (elen < 1e-7f || n1l2 < 1e-12f || n2l2 < 1e-12f) {
          continue;
        }
        const float3 n1 = n1_r / std::sqrt(n1l2);
        const float3 n2 = n2_r / std::sqrt(n2l2);
        const float s = (math::dot(math::cross(n1, n2), e) > 0.0f) ? 1.0f : -1.0f;
        const float phi = s * std::acos(std::clamp(math::dot(n1, n2), -1.0f, 1.0f));
        const float diff = wrap_angle(phi - b.rest_angle_rad);
        /* UI Plastic Yield is in degrees (default 15 deg); convert to radians before comparing. */
        const float thresh_rad = std::max(bs.plastic_yield * (float(M_PI) / 180.0f), 1e-4f);
        if (std::abs(diff) > thresh_rad) {
          const float excess = (diff > 0.0f) ? (diff - thresh_rad) : (diff + thresh_rad);
          const float u = std::exp(-bs.plastic_rate * (1.0f / 24.0f));
          const float v = 1.0f - u;
          b.rest_angle_rad = wrap_angle(b.rest_angle_rad + v * excess);
          if (bs.plastic_hardening != 1.0f && b.stiffness > 0.0f) {
            const float exp_val = (u + v * bs.plastic_hardening) * std::log(b.stiffness + 1.0f);
            const float max_k = std::max(bs.bend_stiffness * 10.0f, 1e5f);
            b.stiffness = std::clamp(std::exp(exp_val) - 1.0f, 0.0f, max_k);
          }
          local_bd = true;
        }
      }
      if (local_bd) {
        bend_dirty.store(true, std::memory_order_relaxed);
      }
    });
    if (bend_dirty.load(std::memory_order_relaxed)) {
      st.gpu_dirty_hinges = true;
    }
  }
  /* Note: Cloth / thin-shell plasticity acts purely on dihedral bend angles (1c), matching
   * Houdini Vellum Cloth Bend Plasticity. In-plane edge lengths remain inextensible so sheet
   * metal preserves surface area and buckles into clean folds rather than shrinking into noise. */

  /* 2. Contiguous Crack-Tip Zipper Tearing:
   *    - Mini-pass 0: propagate active crack mouths AND allow at most 1 well-separated nucleation
   *      per body so biaxial tension creates crisp continuous rips instead of a Voronoi web.
   *    - Mini-passes 1..2: controlled zipper propagation along active crack mouths. */
  bool topology_changed = false;
  if (any_tear && any_tri_can_tear.load(std::memory_order_relaxed) && !st.cloth_tris.is_empty()) {
    constexpr int MAX_MINI_PASSES = 6;
    constexpr int MAX_NUCLEATIONS_PER_BODY_FRAME = 1;
    constexpr int MAX_PROP_PER_PASS = 16;

    Vector<int> body_nucleations(st.bodies.size(), 0);
    Vector<Vector<float3>> body_torn_rest(st.bodies.size());
    Vector<Vector<float3>> body_branch_world(st.bodies.size());
    Vector<Vector<float3>> body_pin_rest(st.bodies.size());
    Vector<float> body_rest_diag(st.bodies.size(), 1.0f);
    for (int bi = 0; bi < int(st.bodies.size()); ++bi) {
      const BodySlice &bs = st.bodies[bi];
      if (bs.vert_count > 0) {
        float3 bmin(1e30f), bmax(-1e30f);
        for (int vi = bs.vert_offset; vi < bs.vert_offset + bs.vert_count; ++vi) {
          bmin = math::min(bmin, st.rest_pos[vi]);
          bmax = math::max(bmax, st.rest_pos[vi]);
          if (st.inv_mass[vi] <= 0.0f) {
            body_pin_rest[bi].append(st.rest_pos[vi]);
          }
        }
        body_rest_diag[bi] = std::max(math::length(bmax - bmin), 0.1f);
      }
    }
    for (const BilateralConstraint &bc : st.constraints) {
      if (!bc.broken && !bc.user_disabled && bc.v0 >= 0 && bc.v1 < 0 &&
          (bc.kind == DeformableConstraintKind::Pin || bc.kind == DeformableConstraintKind::Attach))
      {
        body_pin_rest[st.body_id[bc.v0]].append(st.rest_pos[bc.v0]);
      }
    }
    for (int vi = 0; vi < int(st.pos.size()); ++vi) {
      if (st.torn_flag[vi] != 0) {
        const int bi = st.body_id[vi];
        body_torn_rest[bi].append(st.rest_pos[vi]);
        if (st.split_count[vi] >= 2) {
          const float el = std::max(st.rest_edge_len[vi], 0.01f);
          const float sep2 = (3.5f * el) * (3.5f * el);
          bool dup = false;
          for (const float3 &bp : body_branch_world[bi]) {
            if (math::distance_squared(st.pos[vi], bp) < sep2) {
              dup = true;
              break;
            }
          }
          if (!dup) {
            body_branch_world[bi].append(st.pos[vi]);
          }
        }
      }
    }

    auto tri_centroid = [&](const int ti) -> float3 {
      const ClothTriangle &t = st.cloth_tris[ti];
      return (st.pos[t.v[0]] + st.pos[t.v[1]] + st.pos[t.v[2]]) * (1.0f / 3.0f);
    };

    const int orig_n = int(st.pos.size());
    Vector<int> split_orig_verts;
    Map<int, int> split_parent;
    /* Flat O(1)-indexed per-vertex tri/hinge overrides during mini-passes avoid up to 5 redundant
     * full rebuild_tri_hinge_csr(st) passes AND eliminate 60k+ hash lookups per tear frame! */
    Vector<int> ov_tri_slot(orig_n, -1);
    Vector<int> ov_hinge_slot(orig_n, -1);
    Vector<Vector<int, 12>> ov_tri_lists;
    Vector<Vector<int, 16>> ov_hinge_lists;
    auto set_vert_tris_ov = [&](const int vi, Vector<int, 12> &&lst) {
      if (vi >= int(ov_tri_slot.size())) {
        ov_tri_slot.resize(vi + 1, -1);
      }
      if (ov_tri_slot[vi] < 0) {
        ov_tri_slot[vi] = int(ov_tri_lists.size());
        ov_tri_lists.append(std::move(lst));
      }
      else {
        ov_tri_lists[ov_tri_slot[vi]] = std::move(lst);
      }
    };
    auto set_vert_hinges_ov = [&](const int vi, Vector<int, 16> &&lst) {
      if (vi >= int(ov_hinge_slot.size())) {
        ov_hinge_slot.resize(vi + 1, -1);
      }
      if (ov_hinge_slot[vi] < 0) {
        ov_hinge_slot[vi] = int(ov_hinge_lists.size());
        ov_hinge_lists.append(std::move(lst));
      }
      else {
        ov_hinge_lists[ov_hinge_slot[vi]] = std::move(lst);
      }
    };
    auto get_vert_tris = [&](const int vi) -> Span<int> {
      if (vi >= 0 && vi < int(ov_tri_slot.size()) && ov_tri_slot[vi] >= 0) {
        return ov_tri_lists[ov_tri_slot[vi]].as_span();
      }
      if (vi >= 0 && vi < orig_n && vi + 1 < int(st.vert_tri_offsets.size())) {
        const int tb = st.vert_tri_offsets[vi];
        const int te = st.vert_tri_offsets[vi + 1];
        return st.vert_tri_indices.as_span().slice(tb, te - tb);
      }
      return {};
    };
    auto get_vert_hinges = [&](const int vi) -> Span<int> {
      if (vi >= 0 && vi < int(ov_hinge_slot.size()) && ov_hinge_slot[vi] >= 0) {
        return ov_hinge_lists[ov_hinge_slot[vi]].as_span();
      }
      if (vi >= 0 && vi < orig_n && vi + 1 < int(st.vert_hinge_offsets.size())) {
        const int hb = st.vert_hinge_offsets[vi];
        const int he = st.vert_hinge_offsets[vi + 1];
        return st.vert_hinge_indices.as_span().slice(hb, he - hb);
      }
      return {};
    };

    for (int pass = 0; pass < MAX_MINI_PASSES; ++pass) {
      const int cur_n = int(st.pos.size());
      struct SplitCandidate {
        int vert;
        int body_idx;
        float max_s0;
        float max_s1;
        float nucl_thresh;
        float base_prop_thresh;
        float3 pull_dir;
        bool is_crack_tip;
        bool is_lip_branch;
        OrderedFanResult fan;
      };
      Vector<SplitCandidate> prop_cands;
      Vector<SplitCandidate> nucl_cands;
      Vector<int> body_has_active_tip(st.bodies.size(), 0);
      Vector<Vector<float3>> body_tip_rest(st.bodies.size());

      for (int vi = 0; vi < cur_n; ++vi) {
        if (st.inv_mass[vi] <= 0.0f || st.split_count[vi] >= 2 || st.is_grain_flag[vi]) {
          continue;
        }
        const int bi = st.body_id[vi];
        const BodySlice &bs = st.bodies[bi];
        if (!bs.enable_tearing || bs.tear_threshold <= 0.0f) {
          continue;
        }
        const Span<int> v_tris = get_vert_tris(vi);
        if (int(v_tris.size()) < 2) {
          continue;
        }

        /* Griffith fracture-toughness ratio: crack tips propagate at 28% of nucleation excess
         * strain so tears unzip cleanly past the impactor diameter instead of cradling it! */
        const float base_prop_raw = std::max(1.0f + (bs.tear_threshold - 1.0f) * 0.28f, 1.025f);
        float peak_s0_check = 0.0f;
        const bool self_torn = (st.torn_flag[vi] != 0);
        int torn_tri_hits = 0;
        for (const int ti : v_tris) {
          const ClothTriangle &t = st.cloth_tris[ti];
          if (!t.torn) {
            peak_s0_check = std::max(peak_s0_check, tri_s0[ti]);
            if (bs.has_splits &&
                (st.torn_flag[t.v[0]] != 0 || st.torn_flag[t.v[1]] != 0 ||
                 st.torn_flag[t.v[2]] != 0))
            {
              torn_tri_hits++;
            }
          }
        }
        const bool near_torn = self_torn || (torn_tri_hits > 0);
        /* Fast exact reject BEFORE analyze_vertex_fan():
         * An intact vertex with zero torn 1-ring neighbors can NEVER be a crack mouth,
         * bowtie pinch, or lip branch — it can only nucleate on pass 0 above tear_threshold! */
        if (near_torn) {
          if (peak_s0_check <= 1.005f) {
            continue;
          }
          if (!self_torn && torn_tri_hits < 2 && peak_s0_check <= base_prop_raw * 0.96f) {
            continue;
          }
        }
        else {
          if (pass > 0 || peak_s0_check <= bs.tear_threshold * 0.96f) {
            continue;
          }
        }

        OrderedFanResult fan = analyze_vertex_fan(vi, st, v_tris);
        if (!fan.valid) {
          continue;
        }
        /* Bowtie pinch bridges (where two cracks meet or a crack reaches a free outer border)
         * release cleanly at slight tension (> 1.005) without leaving single-vertex threads! */
        if (!fan.has_multi_comp && peak_s0_check <= base_prop_raw * 0.96f) {
          continue;
        }

        /* Two-tier rest-space pin-hem reinforcement:
         *  - Nucleation shield (0.22 * diag): prevents finite-iter boundary clamping stress from
         *    nucleating tears along the mounting frame instead of the central impactor zone!
         *  - Propagation stop-hem (0.11 * diag): lets central rips open wide (~75-80% of span)
         *    while arresting crack tips cleanly before they saw off the pinned mounting border! */
        float hem_boost_nucl = 1.0f;
        float hem_boost_prop = 1.0f;
        const float el = std::max(st.rest_edge_len[vi], 0.01f);
        float d_pin = 1e30f;
        if (!body_pin_rest[bi].is_empty()) {
          const float hem_w_nucl = std::max(10.0f * el, 0.23f * body_rest_diag[bi]);
          const float hem_w_prop = std::max(8.0f * el, 0.15f * body_rest_diag[bi]);
          const float max_w2 = hem_w_nucl * hem_w_nucl;
          const float3 rp = st.rest_pos[vi];
          float min_d2 = max_w2;
          const Span<float3> pins = body_pin_rest[bi];
          const int p_stride = (pins.size() > 256) ? (int(pins.size()) / 128) : 1;
          for (int pi = 0; pi < int(pins.size()); pi += p_stride) {
            const float d2 = math::distance_squared(rp, pins[pi]);
            if (d2 < min_d2) {
              min_d2 = d2;
            }
          }
          if (min_d2 < max_w2) {
            d_pin = std::sqrt(min_d2);
            const float tn = std::clamp(1.0f - d_pin / hem_w_nucl, 0.0f, 1.0f);
            hem_boost_nucl = 1.0f + 1.85f * (tn * tn * (3.0f - 2.0f * tn));
            if (d_pin < hem_w_prop) {
              const float tp = std::clamp(1.0f - d_pin / hem_w_prop, 0.0f, 1.0f);
              hem_boost_prop = 1.0f + 2.60f * (tp * tp * (3.0f - 2.0f * tp));
            }
          }
        }
        if (fan.has_multi_comp && d_pin < 3.5f * el) {
          continue;
        }
        const uint32_t vh = uint32_t(vi * 2654435761u) ^ uint32_t(bi * 2246822519u);
        const float jitter = 1.0f + (float(vh & 1023u) / 1023.0f - 0.5f) * 0.06f;
        const float nucl_thresh = bs.tear_threshold * jitter * hem_boost_nucl;
        const float prop_thresh = fan.has_multi_comp ? 1.005f :
                                                       (base_prop_raw * jitter * hem_boost_prop);
        float max_s0 = 0.0f;
        float max_s1 = 0.0f;
        float3 pull_sum(0.0f);
        bool has_dir = false;
        for (const int ti : v_tris) {
          const ClothTriangle &t = st.cloth_tris[ti];
          if (t.torn) {
            continue;
          }
          const float s0 = tri_s0[ti];
          max_s1 = std::max(max_s1, tri_s1[ti]);
          if (s0 > prop_thresh) {
            max_s0 = std::max(max_s0, s0);
            const float3 u0 = tri_u0[ti];
            const float3 aligned_u = (has_dir && math::dot(pull_sum, u0) < 0.0f) ? -u0 : u0;
            pull_sum += aligned_u * (s0 - prop_thresh + 0.01f);
            has_dir = true;
          }
        }
        if (max_s0 <= prop_thresh || !has_dir) {
          continue;
        }

        const float3 pull_dir = safe_normalize(pull_sum, float3(1.0f, 0.0f, 0.0f));
        const bool is_tip = fan.is_crack_mouth || fan.has_multi_comp;
        if (is_tip) {
          body_tip_rest[bi].append(st.rest_pos[vi]);
          prop_cands.append(SplitCandidate{vi,
                                           bi,
                                           max_s0,
                                           max_s1,
                                           nucl_thresh,
                                           prop_thresh,
                                           pull_dir,
                                           true,
                                           false,
                                           std::move(fan)});
          body_has_active_tip[bi] = 1;
        }
        else if (pass == 0 && int(fan.ord_tris.size()) >= 4 && max_s0 > nucl_thresh &&
                 !fan.has_torn_boundary)
        {
          nucl_cands.append(SplitCandidate{vi,
                                           bi,
                                           max_s0,
                                           max_s1,
                                           nucl_thresh,
                                           prop_thresh,
                                           pull_dir,
                                           false,
                                           false,
                                           std::move(fan)});
        }
        else if (pass == 0 && fan.is_open && fan.has_torn_boundary && !fan.is_crack_mouth &&
                 int(fan.ord_tris.size()) >= 3 && max_s0 > nucl_thresh * 1.03f)
        {
          /* Stretched crack-lip T-branching: when a round sphere plunges into a 1D buttonhole
           * slit, hoop tension along the two open lips branches perpendicularly into a 4-petal
           * cross-rip so the sphere punches cleanly through! */
          nucl_cands.append(SplitCandidate{vi,
                                           bi,
                                           max_s0,
                                           max_s1,
                                           nucl_thresh,
                                           prop_thresh,
                                           pull_dir,
                                           false,
                                           true,
                                           std::move(fan)});
        }
      }

      std::sort(prop_cands.begin(), prop_cands.end(), [](const auto &a, const auto &b) {
        return a.max_s0 > b.max_s0;
      });
      std::sort(nucl_cands.begin(), nucl_cands.end(), [](const auto &a, const auto &b) {
        return a.max_s0 > b.max_s0;
      });

      Vector<uint8_t> touched(cur_n, 0);
      int pass_splits = 0;

      auto execute_split = [&](const SplitCandidate &cand) -> bool {
        const int v = cand.vert;
        if (touched[v]) {
          return false;
        }
        const float3 pv = st.pos[v];
        const OrderedFanResult &fan = cand.fan;
        Vector<int, 12> side_a, side_b;

        if (fan.has_multi_comp) {
          side_a = fan.comp_a;
          side_b = fan.comp_b;
        }
        else if (fan.is_open) {
          /* Zipper the open crack mouth cleanly from boundary_start/end to interior spoke m. */
          const int k = int(fan.ord_tris.size());
          const float3 fwd_dir = fan.is_crack_mouth ?
                                     safe_normalize(st.rest_pos[v] - st.rest_pos[fan.boundary_start],
                                                    float3(0.0f)) :
                                     float3(0.0f);
          int best_m = -1;
          float best_score = -1e9f;
          const int min_side = (k >= 4) ? 2 : 1;
          for (int m = min_side; m <= k - min_side; ++m) {
            float3 avg_a(0.0f), avg_b(0.0f);
            for (int i = 0; i < m; ++i) {
              avg_a += tri_centroid(fan.ord_tris[i]) - pv;
            }
            for (int i = m; i < k; ++i) {
              avg_b += tri_centroid(fan.ord_tris[i]) - pv;
            }
            avg_a /= float(m);
            avg_b /= float(k - m);
            const float3 open_vec = safe_normalize(avg_a - avg_b, float3(0.0f));
            const float tension_align = std::abs(math::dot(open_vec, cand.pull_dir));
            float fwd_align = 0.0f;
            if (fan.is_crack_mouth) {
              const float3 edge_fwd = safe_normalize(st.rest_pos[fan.spokes[m]] - st.rest_pos[v],
                                                     float3(0.0f));
              fwd_align = math::dot(edge_fwd, fwd_dir);
              if (fwd_align < 0.15f) {
                continue;
              }
            }
            const float score = 0.55f * tension_align + 0.45f * fwd_align;
            if (score > best_score) {
              best_score = score;
              best_m = m;
            }
          }
          if (best_m < 0) {
            return false;
          }
          for (int i = 0; i < best_m; ++i) {
            side_a.append(fan.ord_tris[i]);
          }
          for (int i = best_m; i < k; ++i) {
            side_b.append(fan.ord_tris[i]);
          }
        }
        else {
          /* Closed ring nucleation: cut along optimal opposite spoke pair perpendicular to u0. */
          const int k = int(fan.ord_tris.size());
          int best_i = -1, best_j = -1;
          float best_score = -1e9f;
          for (int i = 0; i < k; ++i) {
            for (int len = 2; len <= k - 2; ++len) {
              const int j = (i + len) % k;
              if (j < i && len < k - len) {
                continue;
              }
              float3 avg_a(0.0f), avg_b(0.0f);
              for (int s = 0; s < len; ++s) {
                avg_a += tri_centroid(fan.ord_tris[(i + s) % k]) - pv;
              }
              for (int s = len; s < k; ++s) {
                avg_b += tri_centroid(fan.ord_tris[(i + s) % k]) - pv;
              }
              avg_a /= float(len);
              avg_b /= float(k - len);
              const float3 open_vec = safe_normalize(avg_a - avg_b, float3(0.0f));
              const float balance = 1.0f - std::abs(float(len) - float(k) * 0.5f) / float(k);
              const float score = std::abs(math::dot(open_vec, cand.pull_dir)) + 0.08f * balance;
              if (score > best_score) {
                best_score = score;
                best_i = i;
                best_j = j;
              }
            }
          }
          if (best_i < 0) {
            return false;
          }
          int idx = best_i;
          while (idx != best_j) {
            side_a.append(fan.ord_tris[idx]);
            idx = (idx + 1) % k;
          }
          while (idx != best_i) {
            side_b.append(fan.ord_tris[idx]);
            idx = (idx + 1) % k;
          }
        }

        const int min_req = (fan.has_multi_comp || (fan.is_open && int(fan.ord_tris.size()) < 4)) ?
                                1 :
                                2;
        if (int(side_a.size()) < min_req || int(side_b.size()) < min_req) {
          return false;
        }

        Map<int, uint8_t> tri_side;
        for (const int ti : side_a) {
          tri_side.add_overwrite(ti, 1);
        }
        for (const int ti : side_b) {
          tri_side.add_overwrite(ti, 2);
        }

        const int v_new = int(st.pos.size());
        const int bi = st.body_id[v];
        st.pos.append(st.pos[v]);
        st.prev_pos.append(st.prev_pos[v]);
        st.plast_pos.append(st.plast_pos[v]);
        st.rest_pos.append(st.rest_pos[v]);
        st.vel.append(st.vel[v]);
        st.prev_vel.append(st.prev_vel[v]);
        st.vlast_vel.append(st.vlast_vel[v]);
        st.fallback_flag[v] = 1;
        st.fallback_flag.append(1);
        st.inv_mass.append(st.inv_mass[v]);
        st.rest_inv_mass.append(st.rest_inv_mass[v]);
        st.radius.append(st.radius[v]);
        st.rest_edge_len.append(st.rest_edge_len[v]);
        st.damping.append(st.damping[v]);
        st.friction_static.append(st.friction_static[v]);
        st.friction_dynamic.append(st.friction_dynamic[v]);
        st.cohesion.append(st.cohesion[v]);
        st.grain_kr.append(st.grain_kr[v]);
        st.grain_wr.append(st.grain_wr[v]);
        st.grain_ka.append(st.grain_ka[v]);
        st.grain_shock_scale.append(st.grain_shock_scale[v]);
        st.body_id.append(bi);
        st.island_id.append(v_new);
        st.collision_group.append(st.collision_group[v]);
        st.self_collide_flag.append(st.self_collide_flag[v]);
        st.is_grain_flag.append(0);
        st.split_count.append(uint8_t(st.split_count[v] + 1));
        st.collider_inside_mask.append(st.collider_inside_mask[v]);
        st.stress.append(st.stress[v]);
        st.strain.append(st.strain[v]);
        st.torn_flag.append(1);
        st.torn_flag[v] = 1;
        st.split_count[v]++;

        for (const int ti : side_a) {
          for (int k = 0; k < 3; ++k) {
            if (st.cloth_tris[ti].v[k] < cur_n) {
              touched[st.cloth_tris[ti].v[k]] = 1;
            }
          }
        }
        float mass_a = 0.0f, mass_b = 0.0f;
        const float eff_cloth_thick = st.bodies[bi].eff_cloth_thick;
        const float dens = st.bodies[bi].density * eff_cloth_thick;
        for (const int ti : side_a) {
          mass_a += st.cloth_tris[ti].rest_area * dens / 3.0f;
        }
        for (const int ti : side_b) {
          ClothTriangle &t = st.cloth_tris[ti];
          mass_b += t.rest_area * dens / 3.0f;
          for (int k = 0; k < 3; ++k) {
            if (t.v[k] < cur_n) {
              touched[t.v[k]] = 1;
            }
            if (t.v[k] == v) {
              t.v[k] = v_new;
            }
          }
        }
        const float im_a = 1.0f / std::max(mass_a, 1e-8f);
        const float im_b = 1.0f / std::max(mass_b, 1e-8f);
        st.rest_inv_mass[v] = im_a;
        st.rest_inv_mass[v_new] = im_b;
        st.inv_mass[v] = im_a;
        st.inv_mass[v_new] = im_b;

        if (separate_cracks && st.self_collide_flag[v] && mass_a + mass_b > 0.0f) {
          /* Coincident children have no separating plane. Open the crack by the
           * precision required for two DAT clearances on each side. Preserve the
           * mass center and the incoming velocity of both sides. */
          auto fan_center = [&](const Span<int> fan_tris) {
            float3 offset(0.0f);
            for (const int ti : fan_tris) {
              offset += tri_centroid(ti) - pv;
            }
            return offset / float(fan_tris.size());
          };
          const float3 dir = safe_normalize(fan_center(side_a) - fan_center(side_b), cand.pull_dir);
          const float eps = std::max(
              1e-6f, 4.0f * std::numeric_limits<float>::epsilon() * math::length(pv));
          const float3 opening = dir * (4.0f * eps);
          const float3 da = opening * (mass_b / (mass_a + mass_b));
          const float3 db = opening * (mass_a / (mass_a + mass_b));
          st.pos[v] += da;
          st.pos[v_new] -= db;
          st.prev_pos[v] += da;
          st.prev_pos[v_new] -= db;
          st.plast_pos[v] += da;
          st.plast_pos[v_new] -= db;
        }

        Vector<int, 16> old_vh(get_vert_hinges(v));
        Vector<int, 16> kept_vh_a;
        Vector<int, 16> kept_vh_b;
        for (const int hi : old_vh) {
          DihedralHinge &hg = st.hinges[hi];
          if (!hg.active) {
            continue;
          }
          const uint8_t s0 = tri_side.lookup_default(hg.tri0, 0);
          const uint8_t s1 = tri_side.lookup_default(hg.tri1, 0);
          if (s0 != 0 && s1 != 0 && s0 != s1) {
            hg.active = false;
          }
          else if (s0 == 2 || s1 == 2) {
            for (int k = 0; k < 4; ++k) {
              if (hg.v[k] == v) {
                hg.v[k] = v_new;
              }
            }
            kept_vh_b.append(hi);
          }
          else {
            kept_vh_a.append(hi);
          }
        }
        Vector<int, 12> new_va = side_a;
        Vector<int, 12> new_vb = side_b;
        std::sort(new_va.begin(), new_va.end());
        std::sort(new_vb.begin(), new_vb.end());
        set_vert_tris_ov(v, std::move(new_va));
        set_vert_tris_ov(v_new, std::move(new_vb));
        set_vert_hinges_ov(v, std::move(kept_vh_a));
        set_vert_hinges_ov(v_new, std::move(kept_vh_b));

        split_orig_verts.append(v);
        split_parent.add_overwrite(v_new, v);
        st.bodies[bi].has_splits = true;
        st.bodies[bi].split_vert_globals.append(v_new);
        body_torn_rest[bi].append(st.rest_pos[v]);
        topology_changed = true;
        ++newly_torn;
        ++pass_splits;
        return true;
      };

      /* Propagate active crack tips first. */
      for (const SplitCandidate &cand : prop_cands) {
        if (pass_splits >= MAX_PROP_PER_PASS) {
          break;
        }
        execute_split(cand);
      }

      /* Pass 0: allow 1 primary nucleation + up to 2 perpendicular crack-lip T-branches (1 per
       * open lip -> loop-free '+'/'X' tree cut -> 4 wide petals with ZERO detached confetti!). */
      if (pass == 0) {
        for (const SplitCandidate &cand : nucl_cands) {
          const int bi = cand.body_idx;
          const float el = std::max(st.rest_edge_len[cand.vert], 0.01f);
          if (cand.is_lip_branch) {
            if (int(body_branch_world[bi].size()) >= 2 || int(body_torn_rest[bi].size()) < 10) {
              continue;
            }
            const float tip_sep2 = (6.0f * el) * (6.0f * el);
            const float3 rp = st.rest_pos[cand.vert];
            bool near_tip = false;
            for (const float3 &tp : body_tip_rest[bi]) {
              if (math::distance_squared(rp, tp) < tip_sep2) {
                near_tip = true;
                break;
              }
            }
            if (near_tip) {
              continue;
            }
            const float branch_sep = std::max(7.0f * el, 0.10f * body_rest_diag[bi]);
            const float world_sep2 = branch_sep * branch_sep;
            const float3 wp = st.pos[cand.vert];
            bool near_branch = false;
            for (const float3 &bp : body_branch_world[bi]) {
              if (math::distance_squared(wp, bp) < world_sep2) {
                near_branch = true;
                break;
              }
            }
            if (near_branch) {
              continue;
            }
            if (execute_split(cand)) {
              body_branch_world[bi].append(wp);
            }
            continue;
          }

          if (body_nucleations[bi] >= MAX_NUCLEATIONS_PER_BODY_FRAME) {
            continue;
          }
          const int existing_torn = int(body_torn_rest[bi].size());
          if (existing_torn > 0 && cand.max_s0 < cand.nucl_thresh * 1.65f) {
            continue;
          }
          const float min_sep = std::clamp(body_rest_diag[bi] * 0.35f, el * 22.0f, 0.90f);
          const float min_sep2 = min_sep * min_sep;
          const float3 rp = st.rest_pos[cand.vert];
          bool too_close = false;
          for (const float3 &tp : body_torn_rest[bi]) {
            if (math::distance_squared(rp, tp) < min_sep2) {
              too_close = true;
              break;
            }
          }
          if (too_close) {
            continue;
          }
          if (execute_split(cand)) {
            body_nucleations[bi]++;
          }
        }
      }

      if (pass_splits == 0) {
        break;
      }
    }

    if (topology_changed) {
      threading::parallel_invoke(
          true,
          [&]() { rebuild_tri_hinge_csr(st); },
          [&]() { rebuild_other_csr(st); },
          [&]() { rebuild_particle_lists(st, /*preserve_rest_edge_len=*/true); });
      if (!patch_xpbd_constraints_after_tear(st, pc, orig_n, split_orig_verts, split_parent)) {
        build_xpbd_constraints_and_coloring(st);
        st.coloring = VertexColoring{};
      }
      pc.max_bend_stiffness_dirty = true;
      pc.structural_cons_cache.valid = false;
      st.gpu_dirty_topology = true;
      st.output_cache_dirty = true;
      st.constraints_cache_dirty = true;
    }
  }

  /* 3. Softbody tetrahedra fracture. */
  for (SoftbodyTet &tet : st.tets) {
    if (tet.torn) {
      continue;
    }
    const BodySlice &bs = st.bodies[tet.body_index];
    if (!bs.enable_tearing || tet.tear_threshold <= 0.0f) {
      continue;
    }
    const float3 ds0 = st.pos[tet.v[1]] - st.pos[tet.v[0]];
    const float3 ds1 = st.pos[tet.v[2]] - st.pos[tet.v[0]];
    const float3 ds2 = st.pos[tet.v[3]] - st.pos[tet.v[0]];
    const float3 f0 = ds0 * tet.dm_inv[0] + ds1 * tet.dm_inv[1] + ds2 * tet.dm_inv[2];
    const float3 f1 = ds0 * tet.dm_inv[3] + ds1 * tet.dm_inv[4] + ds2 * tet.dm_inv[5];
    const float3 f2 = ds0 * tet.dm_inv[6] + ds1 * tet.dm_inv[7] + ds2 * tet.dm_inv[8];
    const float frob = std::sqrt(
        (math::dot(f0, f0) + math::dot(f1, f1) + math::dot(f2, f2)) / 3.0f);
    if (frob > tet.tear_threshold) {
      tet.torn = true;
      for (int k = 0; k < 4; ++k) {
        st.torn_flag[tet.v[k]] = 1;
      }
      st.gpu_dirty_topology = true;
      ++newly_torn;
    }
  }
  return newly_torn;
}

/* -------------------------------------------------------------------- */
/** Fast Parallel Output Geometry Reconstruction */

static MStringProperty make_vellum_mstring(const StringRef s)
{
  MStringProperty out{};
  const int len = std::min(int(s.size()), int(sizeof(out.s) - 1));
  if (len > 0) {
    std::memcpy(out.s, s.data(), size_t(len));
  }
  out.s[len] = '\0';
  out.s_len = char(len);
  return out;
}

static std::optional<DeformableConstraintKind> parse_vellum_constraint_type(const StringRef s)
{
  if (s.is_empty()) {
    return std::nullopt;
  }
  std::string lo;
  lo.reserve(s.size());
  for (const char c : s) {
    lo.push_back((c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c);
  }
  if (lo == "pin") {
    return DeformableConstraintKind::Pin;
  }
  if (lo == "attach") {
    return DeformableConstraintKind::Attach;
  }
  if (lo == "stitch") {
    return DeformableConstraintKind::Stitch;
  }
  if (lo == "distance" || lo == "strut" || lo == "struts") {
    return DeformableConstraintKind::Distance;
  }
  if (lo == "tether") {
    return DeformableConstraintKind::Tether;
  }
  if (lo == "glue") {
    return DeformableConstraintKind::Glue;
  }
  if (lo == "weld") {
    return DeformableConstraintKind::Weld;
  }
  return std::nullopt;
}

static StringRef vellum_constraint_kind_name(const DeformableConstraintKind k)
{
  switch (k) {
    case DeformableConstraintKind::Pin:
      return "pin";
    case DeformableConstraintKind::Attach:
      return "attach";
    case DeformableConstraintKind::Stitch:
      return "stitch";
    case DeformableConstraintKind::Distance:
      return "distance";
    case DeformableConstraintKind::Tether:
      return "tether";
    case DeformableConstraintKind::Glue:
      return "glue";
    case DeformableConstraintKind::Weld:
      return "weld";
  }
  return "";
}

static bke::GeometrySet build_body_output_geometry(const UnifiedDeformableState &st,
                                                   const BodySlice &bs)
{
  if (bs.vert_count <= 0) {
    return bke::GeometrySet();
  }
  const MStringProperty body_tag_ms = make_vellum_mstring(bs.tag);

  if (bs.kind == DeformableBodyKind::Grains) {
    PointCloud *pc = BKE_pointcloud_new_nomain(PointCloudType::Points, bs.vert_count);
    MutableSpan<float3> ppos = pc->positions_for_write();
    bke::MutableAttributeAccessor attrs = pc->attributes_for_write();
    auto vel_attr = attrs.lookup_or_add_for_write_span<float3>("velocity", bke::AttrDomain::Point);
    auto rad_attr = attrs.lookup_or_add_for_write_span<float>("radius", bke::AttrDomain::Point);
    auto vid_attr = attrs.lookup_or_add_for_write_span<int>("vellum_vert_id",
                                                            bke::AttrDomain::Point);
    auto tag_attr = attrs.lookup_or_add_for_write_span<MStringProperty>("body_tag",
                                                                        bke::AttrDomain::Point);
    threading::parallel_for(IndexRange(bs.vert_count), 1024, [&](const IndexRange r) {
      for (const int i : r) {
        const int g = bs.vert_offset + i;
        ppos[i] = st.pos[g];
        if (vel_attr) {
          vel_attr.span[i] = st.vel[g];
        }
        if (rad_attr) {
          rad_attr.span[i] = st.radius[g];
        }
        if (vid_attr) {
          vid_attr.span[i] = g;
        }
        if (tag_attr) {
          tag_attr.span[i] = body_tag_ms;
        }
      }
    });
    vel_attr.finish();
    rad_attr.finish();
    vid_attr.finish();
    tag_attr.finish();
    return bke::GeometrySet::from_pointcloud(pc);
  }

  if (bs.kind == DeformableBodyKind::Hair) {
    bke::GeometrySet out = bs.template_geo;
    if (Curves *curves = out.get_curves_for_write()) {
      bke::CurvesGeometry &cg = curves->geometry.wrap();
      MutableSpan<float3> cpos = cg.positions_for_write();
      const int count = std::min(int(cpos.size()), bs.vert_count);
      bke::MutableAttributeAccessor attrs = cg.attributes_for_write();
      auto vid_attr = attrs.lookup_or_add_for_write_span<int>("vellum_vert_id",
                                                              bke::AttrDomain::Point);
      auto tag_attr = attrs.lookup_or_add_for_write_span<MStringProperty>("body_tag",
                                                                          bke::AttrDomain::Point);
      threading::parallel_for(IndexRange(count), 1024, [&](const IndexRange r) {
        for (const int i : r) {
          cpos[i] = st.pos[bs.vert_offset + i];
          if (vid_attr) {
            vid_attr.span[i] = bs.vert_offset + i;
          }
          if (tag_attr) {
            tag_attr.span[i] = body_tag_ms;
          }
        }
      });
      vid_attr.finish();
      tag_attr.finish();
      cg.tag_positions_changed();
    }
    return out;
  }

  if (bs.kind == DeformableBodyKind::Softbody && !bs.surface_tet_idx.is_empty()) {
    /* Automatic smooth barycentric surface skinning for AutoTet softbodies. */
    bke::GeometrySet out = bs.template_geo;
    if (Mesh *mesh = out.get_mesh_for_write()) {
      MutableSpan<float3> mpos = mesh->vert_positions_for_write();
      const int count = std::min(int(mpos.size()), int(bs.surface_tet_idx.size()));
      bke::MutableAttributeAccessor attrs = mesh->attributes_for_write();
      auto vel_attr = attrs.lookup_or_add_for_write_span<float3>("velocity", bke::AttrDomain::Point);
      auto rest_attr = attrs.lookup_or_add_for_write_span<float3>("rest_position",
                                                                  bke::AttrDomain::Point);
      auto torn_attr = attrs.lookup_or_add_for_write_span<bool>("torn", bke::AttrDomain::Point);
      auto tag_attr = attrs.lookup_or_add_for_write_span<MStringProperty>("body_tag",
                                                                          bke::AttrDomain::Point);
      threading::parallel_for(IndexRange(count), 1024, [&](const IndexRange r) {
        for (const int i : r) {
          const SoftbodyTet &t = st.tets[bs.surface_tet_idx[i]];
          const float4 &b = bs.surface_tet_bary[i];
          mpos[i] = st.pos[t.v[0]] * b.x + st.pos[t.v[1]] * b.y + st.pos[t.v[2]] * b.z +
                    st.pos[t.v[3]] * b.w;
          if (vel_attr) {
            vel_attr.span[i] = st.vel[t.v[0]] * b.x + st.vel[t.v[1]] * b.y +
                               st.vel[t.v[2]] * b.z + st.vel[t.v[3]] * b.w;
          }
          if (rest_attr) {
            rest_attr.span[i] = st.rest_pos[t.v[0]] * b.x + st.rest_pos[t.v[1]] * b.y +
                                st.rest_pos[t.v[2]] * b.z + st.rest_pos[t.v[3]] * b.w;
          }
          if (torn_attr) {
            torn_attr.span[i] = t.torn;
          }
          if (tag_attr) {
            tag_attr.span[i] = body_tag_ms;
          }
        }
      });
      vel_attr.finish();
      rest_attr.finish();
      torn_attr.finish();
      tag_attr.finish();
      mesh->tag_positions_changed();
    }
    return out;
  }

  /* Cloth, Balloon, Softbody Mesh output (preserving 100% area along split tearing seams!). */
  bke::GeometrySet out;
  Vector<int> global_verts;
  if (bs.has_splits) {
    const int n_out = bs.vert_count + int(bs.split_vert_globals.size());
    global_verts.reserve(n_out);
    Map<int, int> split_map;
    for (int i = 0; i < bs.vert_count; ++i) {
      global_verts.append(bs.vert_offset + i);
    }
    for (int i = 0; i < int(bs.split_vert_globals.size()); ++i) {
      const int g = bs.split_vert_globals[i];
      split_map.add_overwrite(g, bs.vert_count + i);
      global_verts.append(g);
    }
    auto to_local = [&](const int g) -> int {
      if (g >= bs.vert_offset && g < bs.vert_offset + bs.vert_count) {
        return g - bs.vert_offset;
      }
      return split_map.lookup(g);
    };

    Vector<int3> live_tris;
    live_tris.reserve(bs.tri_count);
    for (int ti = bs.tri_offset; ti < bs.tri_offset + bs.tri_count; ++ti) {
      const ClothTriangle &t = st.cloth_tris[ti];
      if (!t.torn) {
        live_tris.append(int3(to_local(t.v[0]), to_local(t.v[1]), to_local(t.v[2])));
      }
    }
    Mesh *split_mesh = BKE_mesh_new_nomain(
        n_out, 0, int(live_tris.size()), int(live_tris.size() * 3));
    MutableSpan<int> face_offsets = split_mesh->face_offsets_for_write();
    MutableSpan<int> corner_verts = split_mesh->corner_verts_for_write();
    threading::parallel_for(IndexRange(live_tris.size()), 1024, [&](const IndexRange r) {
      for (const int fi : r) {
        face_offsets[fi] = fi * 3;
        corner_verts[fi * 3 + 0] = live_tris[fi].x;
        corner_verts[fi * 3 + 1] = live_tris[fi].y;
        corner_verts[fi * 3 + 2] = live_tris[fi].z;
      }
    });
    face_offsets.last() = int(live_tris.size() * 3);
    bke::mesh_calc_edges(*split_mesh, false, false);
    if (const Mesh *src_m = bs.template_geo.get_mesh()) {
      BKE_mesh_copy_parameters_for_eval(split_mesh, src_m);
    }
    out = bke::GeometrySet::from_mesh(split_mesh);
  }
  else {
    out = bs.template_geo;
  }

  if (Mesh *mesh = out.get_mesh_for_write()) {
    MutableSpan<float3> mpos = mesh->vert_positions_for_write();
    const int count = bs.has_splits ? int(global_verts.size()) :
                                      std::min(int(mpos.size()), bs.vert_count);
    bke::MutableAttributeAccessor attrs = mesh->attributes_for_write();
    auto vel_attr = attrs.lookup_or_add_for_write_span<float3>("velocity", bke::AttrDomain::Point);
    auto rest_attr = attrs.lookup_or_add_for_write_span<float3>("rest_position",
                                                                bke::AttrDomain::Point);
    auto strain_attr = attrs.lookup_or_add_for_write_span<float>("strain", bke::AttrDomain::Point);
    auto stress_attr = attrs.lookup_or_add_for_write_span<float>("stress", bke::AttrDomain::Point);
    auto torn_attr = attrs.lookup_or_add_for_write_span<bool>("torn", bke::AttrDomain::Point);
    auto vid_attr = attrs.lookup_or_add_for_write_span<int>("vellum_vert_id",
                                                            bke::AttrDomain::Point);
    auto tag_attr = attrs.lookup_or_add_for_write_span<MStringProperty>("body_tag",
                                                                        bke::AttrDomain::Point);
    threading::parallel_for(IndexRange(count), 1024, [&](const IndexRange r) {
      for (const int i : r) {
        const int g = bs.has_splits ? global_verts[i] : (bs.vert_offset + i);
        mpos[i] = st.pos[g];
        if (vel_attr) {
          vel_attr.span[i] = st.vel[g];
        }
        if (rest_attr) {
          rest_attr.span[i] = st.rest_pos[g];
        }
        if (strain_attr) {
          strain_attr.span[i] = st.strain[g];
        }
        if (stress_attr) {
          stress_attr.span[i] = st.stress[g];
        }
        if (torn_attr) {
          torn_attr.span[i] = (st.torn_flag[g] != 0);
        }
        if (vid_attr) {
          vid_attr.span[i] = g;
        }
        if (tag_attr) {
          tag_attr.span[i] = body_tag_ms;
        }
      }
    });
    vel_attr.finish();
    rest_attr.finish();
    strain_attr.finish();
    stress_attr.finish();
    torn_attr.finish();
    vid_attr.finish();
    tag_attr.finish();
    mesh->tag_positions_changed();
  }
  return out;
}

static void pack_cuda_topology(const UnifiedDeformableState &st, HostCudaPackCache &pc)
{
  const int n_tris = int(st.cloth_tris.size());
  pc.tris.reinitialize(n_tris);
  threading::parallel_for(IndexRange(n_tris), 2048, [&](const IndexRange r) {
    for (const int i : r) {
      const ClothTriangle &t = st.cloth_tris[i];
      pc.tris[i] = {t.v[0],
                    t.v[1],
                    t.v[2],
                    t.body_index,
                    t.dm_inv00,
                    t.dm_inv01,
                    t.dm_inv10,
                    t.dm_inv11,
                    t.rest_area,
                    t.mu,
                    t.lambda,
                    t.tear_threshold,
                    t.thickness,
                    t.friction_static,
                    t.friction_dynamic,
                    (t.torn ? 1 : 0) | (t.collision_only ? 2 : 0) | (int(t.quad_part) << 2)};
    }
  });
  const int n_hinges = int(st.hinges.size());
  pc.hinges.reinitialize(n_hinges);
  float max_hk = 0.0f;
  threading::parallel_for(IndexRange(n_hinges), 2048, [&](const IndexRange r) {
    for (const int i : r) {
      const DihedralHinge &hg = st.hinges[i];
      pc.hinges[i] = {hg.v[0],
                      hg.v[1],
                      hg.v[2],
                      hg.v[3],
                      hg.rest_angle,
                      hg.rest_edge_len,
                      hg.rest_area,
                      hg.stiffness,
                      hg.damping,
                      hg.active ? 1 : 0};
    }
  });
  for (const DihedralHinge &hg : st.hinges) {
    if (hg.active) {
      max_hk = std::max(max_hk, hg.stiffness);
    }
  }
  pc.max_hinge_stiffness = max_hk;
  pc.tets.reinitialize(st.tets.size());
  for (const int i : IndexRange(st.tets.size())) {
    const SoftbodyTet &tet = st.tets[i];
    cuda::DeformableCudaTet ct = {};
    ct.v0 = tet.v[0];
    ct.v1 = tet.v[1];
    ct.v2 = tet.v[2];
    ct.v3 = tet.v[3];
    for (int k = 0; k < 9; ++k) {
      ct.dm_inv[k] = tet.dm_inv[k];
    }
    ct.rest_volume = tet.rest_volume;
    ct.mu = tet.mu;
    ct.lambda = tet.lambda;
    ct.tear_threshold = tet.tear_threshold;
    ct.flags = tet.torn ? 1 : 0;
    pc.tets[i] = ct;
  }
  pc.balloons.reinitialize(st.balloons.size());
  for (const int i : IndexRange(st.balloons.size())) {
    const BalloonCavity &b = st.balloons[i];
    pc.balloons[i] = {b.vert_offset,
                      b.vert_count,
                      b.tri_offset,
                      b.tri_count,
                      b.rest_volume,
                      b.overpressure,
                      b.stiffness,
                      b.damping_ratio};
  }
  pc.shape_matches.reinitialize(st.shape_matches.size());
  for (const int i : IndexRange(st.shape_matches.size())) {
    const ShapeMatchBody &sm = st.shape_matches[i];
    pc.shape_matches[i] = {sm.vert_offset,
                           sm.vert_count,
                           sm.stiffness,
                           sm.rest_cm.x,
                           sm.rest_cm.y,
                           sm.rest_cm.z,
                           sm.total_mass};
  }
  const int n_edges = int(st.xpbd_edges.size());
  pc.xpbd_edges.reinitialize(n_edges);
  threading::parallel_for(IndexRange(n_edges), 2048, [&](const IndexRange r) {
    for (const int i : r) {
      const XpbdEdgeConstraint &e = st.xpbd_edges[i];
      pc.xpbd_edges[i] = {e.v0,
                          e.v1,
                          e.rest_length,
                          e.stiffness,
                          e.compress_stiffness,
                          e.damping_ratio,
                          e.break_threshold,
                          e.flags};
    }
  });
  pc.xpbd_edge_color_offsets = st.xpbd_edge_color_offsets;

  const int n_bends = int(st.xpbd_bends.size());
  pc.xpbd_bends.reinitialize(n_bends);
  threading::parallel_for(IndexRange(n_bends), 2048, [&](const IndexRange r) {
    for (const int i : r) {
      const XpbdBendConstraint &b = st.xpbd_bends[i];
      pc.xpbd_bends[i] = {b.v0,
                          b.v1,
                          b.v2,
                          b.v3,
                          b.rest_angle_rad,
                          b.stiffness,
                          b.damping_ratio,
                          b.active};
    }
  });
  float max_bk = 0.0f;
  for (const XpbdBendConstraint &b : st.xpbd_bends) {
    if (b.active) {
      max_bk = std::max(max_bk, b.stiffness);
    }
  }
  pc.max_xpbd_bend_stiffness = max_bk;
  pc.max_bend_stiffness_dirty = false;
  pc.xpbd_bend_color_offsets = st.xpbd_bend_color_offsets;

  pc.xpbd_tets.reinitialize(st.xpbd_tets.size());
  for (const int i : IndexRange(st.xpbd_tets.size())) {
    const XpbdTetArapConstraint &t = st.xpbd_tets[i];
    cuda::DeformableCudaXpbdTet ct = {};
    ct.v0 = t.v0;
    ct.v1 = t.v1;
    ct.v2 = t.v2;
    ct.v3 = t.v3;
    for (int k = 0; k < 9; ++k) {
      ct.dm_inv[k] = t.dm_inv[k];
    }
    ct.rest_volume = t.rest_volume;
    ct.stiffness = t.stiffness;
    ct.vol_stiffness = t.vol_stiffness;
    ct.damping_ratio = t.damping_ratio;
    ct.flags = t.flags;
    pc.xpbd_tets[i] = ct;
  }
  pc.xpbd_tet_color_offsets = st.xpbd_tet_color_offsets;
  pc.xpbd_cons_color_offsets = st.xpbd_cons_color_offsets;
  pc.xpbd_cons_color_indices = st.xpbd_cons_color_indices;
  pc.rods.reinitialize(st.hair_segs.size());
  for (const int i : IndexRange(st.hair_segs.size())) {
    const HairSegment &s = st.hair_segs[i];
    pc.rods[i] = {s.v0,
                  s.v1,
                  s.next_seg,
                  s.rest_length,
                  s.stretch_stiffness,
                  s.bend_stiffness,
                  s.twist_stiffness,
                  to_cvec3(s.rest_dir)};
  }

  /* Filter color batches to exclude grains, isolated vertices, and pure-tet vertices when tets
   * are solved via colored TETARAPNORMVOL (avoids redundant vertex-block launches on S4 tets). */
  pc.color_offsets.clear();
  pc.color_verts.clear();
  pc.color_offsets.append(0);
  const bool has_xpbd_tets = !st.xpbd_tets.is_empty();
  for (int c = 0; c < st.coloring.num_colors; ++c) {
    const int b_start = st.coloring.color_offsets[c];
    const int b_end = st.coloring.color_offsets[c + 1];
    for (int idx = b_start; idx < b_end; ++idx) {
      const int vi = st.coloring.color_verts[idx];
      if (!st.is_grain_flag[vi] && st.inv_mass[vi] > 0.0f) {
        const bool has_elem = (st.vert_tri_offsets[vi + 1] > st.vert_tri_offsets[vi]) ||
                              (st.vert_xpbd_edge_offsets[vi + 1] >
                               st.vert_xpbd_edge_offsets[vi]) ||
                              (st.vert_hinge_offsets[vi + 1] > st.vert_hinge_offsets[vi]) ||
                              (!has_xpbd_tets &&
                               (st.vert_tet_offsets[vi + 1] > st.vert_tet_offsets[vi])) ||
                              (st.vert_rod_offsets[vi + 1] > st.vert_rod_offsets[vi]) ||
                              (st.vert_cons_offsets[vi + 1] > st.vert_cons_offsets[vi]);
        if (has_elem) {
          pc.color_verts.append(vi);
        }
      }
    }
    if (int(pc.color_verts.size()) > pc.color_offsets.last()) {
      pc.color_offsets.append(int(pc.color_verts.size()));
    }
  }

  /* Count distinct connected non-grain mesh/tet/rod islands in O(N) via Union-Find canonical
   * roots (`island_id[i] == i`) so GPU solvers can detect multi-layer stacking in O(1). */
  int32_t unique_islands = 0;
  const int n_verts = int(st.island_id.size());
  const bool has_tri_off = (int(st.vert_tri_offsets.size()) > n_verts);
  const bool has_tet_off = (int(st.vert_tet_offsets.size()) > n_verts);
  const bool has_rod_off = (int(st.vert_rod_offsets.size()) > n_verts);
  for (int i = 0; i < n_verts; ++i) {
    if (i < int(st.is_grain_flag.size()) && st.is_grain_flag[i] != 0) {
      continue;
    }
    if (st.island_id[i] == i) {
      const bool has_elem = (has_tri_off && st.vert_tri_offsets[i + 1] > st.vert_tri_offsets[i]) ||
                            (has_tet_off && st.vert_tet_offsets[i + 1] > st.vert_tet_offsets[i]) ||
                            (has_rod_off && st.vert_rod_offsets[i + 1] > st.vert_rod_offsets[i]);
      if (has_elem) {
        unique_islands++;
      }
    }
  }
  pc.num_islands = std::max(1, unique_islands);
}

static void pack_cuda_constraints(const UnifiedDeformableState &st, HostCudaPackCache &pc)
{
  pc.cons.reinitialize(st.constraints.size());
  pc.cons_targets_prev.reinitialize(st.constraints.size());
  pc.cons_targets_curr.reinitialize(st.constraints.size());
  pc.cons_targets_normal.reinitialize(st.constraints.size());
  pc.xpbd_cons_color_offsets = st.xpbd_cons_color_offsets;
  pc.xpbd_cons_color_indices = st.xpbd_cons_color_indices;
  for (const int i : IndexRange(st.constraints.size())) {
    const BilateralConstraint &bc = st.constraints[i];
    pc.cons[i] = {int32_t(bc.kind),
                  bc.v0,
                  bc.v1,
                  to_cvec3(bc.prev_target_pos),
                  to_cvec3(bc.target_pos),
                  to_cvec3(bc.target_normal),
                  bc.rest_length,
                  bc.stiffness,
                  bc.damping,
                  bc.break_threshold,
                  to_cvec3(bc.lambda),
                  bc.penalty,
                  ((bc.broken || bc.user_disabled) ? 1 : 0) | (bc.breakable ? 2 : 0) |
                      (bc.slide_on_surface ? 4 : 0) | (!bc.affect_target ? 8 : 0)};
    pc.cons_targets_prev[i] = to_cvec3(bc.prev_target_pos);
    pc.cons_targets_curr[i] = to_cvec3(bc.target_pos);
    pc.cons_targets_normal[i] = to_cvec3(bc.target_normal);
  }
}

/* -------------------------------------------------------------------- */
/** Multi-Threaded CPU Mirror of Houdini 22 XPBD Vellum Solver */

static void step_cpu_xpbd(UnifiedDeformableState &st,
                          const float delta_time,
                          const float sim_time,
                          const DeformableSolverSettings &settings,
                          const HostColliderCache &cols,
                          const Span<DeformableForceDesc> forces,
                          DeformableStepStats &r_stats,
                          const Span<cuda::DeformableCudaVec3> host_coupling_forces = {},
                          CpuRbdWrenchCollector *cpu_wrenches = nullptr,
                          const DeformableCouplingInputs *coupling_in = nullptr)
{
  const int n = int(st.pos.size());
  if (n == 0) {
    return;
  }

  float3 gravity(0.0f), wind_vel(0.0f), custom_force(0.0f);
  float turb_str = 0.0f, turb_scale = 2.0f, turb_speed = 1.0f;
  Vector<cuda::DeformableCudaForce> extra_forces;
  for (const DeformableForceDesc &f : forces) {
    if (!f.enable) {
      continue;
    }
    const bool has_tag = !f.body_tag.empty();
    if (!has_tag && f.kind == DeformableForceKind::GravityWind) {
      gravity += f.gravity;
      wind_vel += f.wind_velocity;
    }
    else if (!has_tag && f.kind == DeformableForceKind::Turbulence) {
      turb_str += f.turbulence_strength;
      turb_scale = f.turbulence_scale;
      turb_speed = f.turbulence_speed;
    }
    else if (!has_tag && f.kind == DeformableForceKind::CustomField) {
      custom_force += f.custom_force;
    }
    else {
      auto emit_force = [&](const int32_t bid) {
        cuda::DeformableCudaForce cf;
        cf.kind = int32_t(f.kind);
        cf.body_id_filter = bid;
        cf.center = {f.center.x, f.center.y, f.center.z};
        cf.axis = {f.axis.x, f.axis.y, f.axis.z};
        cf.vec = (f.kind == DeformableForceKind::GravityWind) ?
                     cuda::DeformableCudaVec3{f.gravity.x, f.gravity.y, f.gravity.z} :
                     cuda::DeformableCudaVec3{f.custom_force.x, f.custom_force.y, f.custom_force.z};
        cf.strength = (f.kind == DeformableForceKind::Turbulence) ? f.turbulence_strength :
                                                                    f.strength;
        cf.pull_strength = f.pull_strength;
        cf.falloff_radius = f.falloff_radius;
        cf.scale = f.turbulence_scale;
        cf.speed = f.turbulence_speed;
        if (f.kind == DeformableForceKind::GravityWind) {
          if (math::length_squared(f.gravity) > 0.0f) {
            extra_forces.append(cf);
          }
          if (math::length_squared(f.wind_velocity) > 0.0f || f.air_drag > 0.0f ||
              f.air_lift > 0.0f)
          {
            cf.kind = 6; /* Local wind and drag/lift. */
            cf.vec = {f.wind_velocity.x, f.wind_velocity.y, f.wind_velocity.z};
            cf.strength = f.air_drag;
            cf.pull_strength = f.air_lift;
            extra_forces.append(cf);
          }
          return;
        }
        extra_forces.append(cf);
      };
      if (!has_tag) {
        emit_force(-1);
      }
      else {
        Vector<int> matched;
        for (const int bi : IndexRange(st.bodies.size())) {
          if (match_tag_pattern(f.body_tag, st.bodies[bi].tag)) {
            matched.append(bi);
          }
        }
        if (f.kind == DeformableForceKind::GravityWind && !matched.is_empty() &&
            int(matched.size()) == int(st.bodies.size()))
        {
          gravity += f.gravity;
          wind_vel += f.wind_velocity;
        }
        else {
          for (const int bi : matched) {
            emit_force(bi);
          }
        }
      }
    }
  }

  const int substeps = std::max(settings.substeps, 1);
  const int iters = std::max(settings.iterations, 1);
  const int smooth_iters = std::max(settings.smoothing_iterations, 0);
  const int col_passes = std::max(settings.collision_passes, 0);
  const int post_col_passes = std::max(settings.post_collision_passes, 0);
  const float h = delta_time / float(substeps);
  const float inv_h = 1.0f / std::max(h, 1e-6f);

  Array<uint8_t> in_contact(n, 0);
  Array<float> L_edge(st.xpbd_edges.size() * 2, 0.0f);
  Array<float> L_bend(st.xpbd_bends.size(), 0.0f);
  Array<float> L_tet(st.xpbd_tets.size() * 2, 0.0f);
  Array<float> L_cons(st.constraints.size(), 0.0f);
  Array<float> L_bal(st.balloons.size(), 0.0f);

  auto project_cols = [&](const float substep_t) {
    threading::parallel_for(IndexRange(n), 256, [&](const IndexRange range) {
      for (const int vi : range) {
        if (st.inv_mass[vi] <= 0.0f) {
          continue;
        }
        float3 xi = st.pos[vi];
        const float3 xi_prev = st.prev_pos[vi];
        const float r_i = st.radius[vi];
        for (const int k : IndexRange(cols.metas.size())) {
          const auto &m = cols.metas[k];
          const float margin_k = r_i + m.thickness + settings.collision_margin;
          const bool must_in = (m.is_closed != 0 && k < 32 &&
                                ((st.collider_inside_mask[vi] & (1u << uint32_t(k))) != 0u));
          if (!must_in) {
            if (xi.x < m.aabb_min.x - margin_k || xi.x > m.aabb_max.x + margin_k ||
                xi.y < m.aabb_min.y - margin_k || xi.y > m.aabb_max.y + margin_k ||
                xi.z < m.aabb_min.z - margin_k || xi.z > m.aabb_max.z + margin_k)
            {
              continue;
            }
          }
          float3 cp, pn;
          float d2 = m.is_closed ? 1e30f : (margin_k * margin_k);
          const int ti = host_bvh_closest_tri(
              xi, substep_t, d2, m, cols.bvh_nodes, cols.tris, cp, pn, d2);
          if (ti < 0) {
            continue;
          }
          const float dist = std::sqrt(std::max(d2, 0.0f));
          const float3 xi_before_col = xi;
          if (m.is_closed) {
            const float want_sign = must_in ? -1.0f : 1.0f;
            const float sd = (math::dot(xi - cp, pn) >= 0.0f) ? dist : -dist;
            const float pen = margin_k - want_sign * sd;
            if (pen > 0.0f) {
              const float3 n_p = pn * want_sign;
              const float3 rel_pre = xi - xi_prev;
              const float ldPnml = std::max(pen, std::abs(math::dot(rel_pre, n_p)));
              const float3 tan = rel_pre - n_p * math::dot(rel_pre, n_p);
              const float tlen = math::length(tan);
              const float mu_s = std::max(st.friction_static[vi], m.friction_static);
              const float mu_d = std::max(st.friction_dynamic[vi], m.friction_dynamic);
              if (tlen > 1e-7f && mu_s > 0.0f) {
                xi -= (tlen <= mu_s * ldPnml) ? tan : (tan * std::min(mu_d * ldPnml / tlen, 1.0f));
              }
              xi += n_p * pen;
              in_contact[vi] = 1;
            }
          }
          else if (dist < margin_k) {
            const float3 n_p = (dist > 1e-7f) ? ((xi - cp) / dist) : pn;
            xi += n_p * (margin_k - dist);
            in_contact[vi] = 1;
          }
          if (cpu_wrenches != nullptr && m.rbd_body_id >= 0) {
            cpu_wrenches->add(m.rbd_body_id,
                              xi,
                              float3(m.rbd_com.x, m.rbd_com.y, m.rbd_com.z),
                              xi - xi_before_col,
                              1.0f / st.inv_mass[vi],
                              inv_h);
          }
        }
        if (settings.ground_plane) {
          const float pen = (settings.ground_height + r_i) - xi.z;
          if (pen > 0.0f) {
            const float ldPnml = pen;
            const float tx = xi.x - xi_prev.x;
            const float ty = xi.y - xi_prev.y;
            const float tlen = std::sqrt(tx * tx + ty * ty);
            const float mu_s = std::max(st.friction_static[vi], settings.ground_friction);
            const float mu_d = std::max(st.friction_dynamic[vi], settings.dynamic_scale);
            if (tlen > 1e-7f && mu_s > 0.0f) {
              if (tlen <= mu_s * ldPnml) {
                xi.x = xi_prev.x;
                xi.y = xi_prev.y;
              }
              else {
                const float s = std::min(mu_d * ldPnml / tlen, 1.0f);
                xi.x -= tx * s;
                xi.y -= ty * s;
              }
            }
            xi.z += pen;
            in_contact[vi] = 1;
          }
        }
        st.pos[vi] = xi;
      }
    });
  };

  for (int sub = 0; sub < substeps; ++sub) {
    const float substep_t = float(sub + 1) / float(substeps);
    const float sub_t = sim_time + float(sub) * h;
    const int sub_cnt = st.xpbd_substep_counter + sub;
    (void)sub_cnt;
    in_contact.fill(0);
    L_edge.fill(0.0f);
    L_bend.fill(0.0f);
    L_tet.fill(0.0f);
    L_cons.fill(0.0f);
    L_bal.fill(0.0f);

    threading::parallel_for(IndexRange(n), 512, [&](const IndexRange r) {
      for (const int i : r) {
        const float3 p_cur = st.pos[i];
        const float3 p_prev_old = st.prev_pos[i];
        const float3 v_cur = st.vel[i];
        const float3 v_prev_old = st.prev_vel[i];
        st.plast_pos[i] = p_prev_old;
        st.prev_pos[i] = p_cur;
        st.vlast_vel[i] = v_prev_old;
        st.prev_vel[i] = v_cur;
        const float im = st.inv_mass[i];
        if (im <= 0.0f) {
          st.fallback_flag[i] = 0;
          continue;
        }
        float3 v = v_cur;
        const float vd = std::clamp(settings.global_damping + st.damping[i], 0.0f, 0.99f);
        if (vd > 0.0f) {
          v *= std::pow(1.0f - vd, 24.0f * h);
        }
        float3 acc = gravity + custom_force;
        if (turb_str > 0.0f) {
          const float px = p_cur.x * turb_scale + sub_t * turb_speed;
          const float py = p_cur.y * turb_scale - 0.7f * sub_t * turb_speed;
          const float pz = p_cur.z * turb_scale + 0.5f * sub_t * turb_speed;
          acc += float3(std::sin(py) * std::cos(pz) - std::cos(py) * std::sin(px),
                        std::sin(pz) * std::cos(px) - std::cos(pz) * std::sin(py),
                        std::sin(px) * std::cos(py) - std::cos(px) * std::sin(pz)) *
                 turb_str;
        }
        const int my_body = st.body_id[i];
        for (const cuda::DeformableCudaForce &ef : extra_forces) {
          if (ef.body_id_filter >= 0 && ef.body_id_filter != my_body) {
            continue;
          }
          const float3 to_p = p_cur - float3(ef.center.x, ef.center.y, ef.center.z);
          const float dist = math::length(to_p);
          float fall = 1.0f;
          if (ef.falloff_radius > 1e-5f) {
            if (dist >= ef.falloff_radius) {
              continue;
            }
            const float t = 1.0f - dist / ef.falloff_radius;
            fall = t * t * (3.0f - 2.0f * t);
          }
          if (ef.kind == 0) {
            acc += float3(ef.vec.x, ef.vec.y, ef.vec.z) * fall;
          }
          else if (ef.kind == 1) {
            const float px = p_cur.x * ef.scale + sub_t * ef.speed;
            const float py = p_cur.y * ef.scale - 0.7f * sub_t * ef.speed;
            const float pz = p_cur.z * ef.scale + 0.5f * sub_t * ef.speed;
            acc += float3(std::sin(py) * std::cos(pz) - std::cos(py) * std::sin(px),
                          std::sin(pz) * std::cos(px) - std::cos(pz) * std::sin(py),
                          std::sin(px) * std::cos(py) - std::cos(px) * std::sin(pz)) *
                   (ef.strength * fall);
          }
          else if (ef.kind == 2) {
            const float3 ax = safe_normalize(
                float3(ef.axis.x, ef.axis.y, ef.axis.z), float3(0.0f, 0.0f, 1.0f));
            const float3 radial = to_p - ax * math::dot(to_p, ax);
            const float rlen = math::length(radial);
            if (rlen > 1e-5f) {
              const float3 rdir = radial / rlen;
              const float3 tangent = math::cross(ax, rdir);
              const float core = rlen / (rlen + 0.15f);
              acc += tangent * (ef.strength * fall * core) -
                     rdir * (ef.pull_strength * fall * core);
            }
          }
          else if (ef.kind == 3) {
            const float3 rdir = (dist > 1e-5f) ? (to_p / dist) : float3(0.0f, 0.0f, 1.0f);
            const float soft = 1.0f / (1.0f + dist * dist * 0.25f);
            acc += rdir * (ef.strength * fall * soft);
          }
          else if (ef.kind == 4) {
            const float dk = std::max(ef.strength * fall, 0.0f);
            if (dk > 0.0f) {
              v *= 1.0f / (1.0f + dk * h);
            }
          }
          else if (ef.kind == 5) {
            acc += float3(ef.vec.x, ef.vec.y, ef.vec.z) * fall;
          }
          else if (ef.kind == 6) {
            const float dk = std::clamp(ef.strength * fall, 0.0f, 20.0f);
            if (dk > 0.0f) {
              const float3 wv(ef.vec.x, ef.vec.y, ef.vec.z);
              acc += (wv - v_cur) * dk;
            }
          }
        }
        if (!host_coupling_forces.is_empty() && i < int(host_coupling_forces.size())) {
          const auto &cf = host_coupling_forces[i];
          acc += float3(cf.x, cf.y, cf.z) * im;
        }
        if (settings.air_resistance > 0.0f) {
          const float3 vr = v - wind_vel;
          v = wind_vel + vr / (1.0f + settings.air_resistance * math::length(vr) * h);
        }
        v += acc * h;
        if (settings.second_order_integration && sub_cnt > 0 && st.fallback_flag[i] == 0) {
          const float3 newv = v_cur * (4.0f / 3.0f) - v_prev_old * (1.0f / 3.0f) +
                              (v - v_cur) * (2.0f / 3.0f);
          st.pos[i] = p_cur * (4.0f / 3.0f) - p_prev_old * (1.0f / 3.0f) +
                      newv * (2.0f * h / 3.0f);
        }
        else {
          st.pos[i] = p_cur + v * h;
        }
        st.vel[i] = v;
      }
    });

    const int n_ec = std::max(0, int(st.xpbd_edge_color_offsets.size()) - 1);
    const int n_bc = std::max(0, int(st.xpbd_bend_color_offsets.size()) - 1);
    const int n_tc = std::max(0, int(st.xpbd_tet_color_offsets.size()) - 1);
    for (int it = 0; it < iters; ++it) {
      for (int c = 0; c < n_ec; ++c) {
        const int cs = st.xpbd_edge_color_offsets[c];
        const int ce = st.xpbd_edge_color_offsets[c + 1];
        threading::parallel_for(IndexRange(cs, ce - cs), 256, [&](const IndexRange r) {
          for (const int idx : r) {
            const XpbdEdgeConstraint &e = st.xpbd_edges[idx];
            if (e.flags & 1) {
              continue;
            }
            const float w0 = st.inv_mass[e.v0];
            const float w1 = st.inv_mass[e.v1];
            const float wsum = w0 + w1;
            if (wsum <= 0.0f) {
              continue;
            }
            float3 n_vec = st.pos[e.v1] - st.pos[e.v0];
            const float d = math::length(n_vec);
            if (d < 1e-6f) {
              continue;
            }
            const float C = d - e.rest_length;
            if ((e.flags & 2) && C <= 0.0f) {
              continue;
            }
            const int loff = (C < 0.0f && e.compress_stiffness >= 0.0f) ? 1 : 0;
            const float ks = loff ? e.compress_stiffness : e.stiffness;
            if (ks <= 0.0f) {
              continue;
            }
            n_vec /= d;
            const float alpha = 1.0f / (ks * h * h);
            float dsum = 0.0f, gamma = 1.0f;
            if (e.damping_ratio > 0.0f) {
              const float gr = e.damping_ratio / h;
              dsum = gr * (-math::dot(n_vec, st.pos[e.v0] - st.prev_pos[e.v0]) +
                           math::dot(n_vec, st.pos[e.v1] - st.prev_pos[e.v1]));
              gamma = 1.0f + gr;
            }
            const float l = L_edge[idx * 2 + loff];
            const float dL = (-C - alpha * l - dsum) / (gamma * wsum + alpha);
            const float3 dp = n_vec * (-dL);
            if (w0 > 0.0f) {
              st.pos[e.v0] += dp * w0;
            }
            if (w1 > 0.0f) {
              st.pos[e.v1] -= dp * w1;
            }
            L_edge[idx * 2 + loff] = l + dL;
          }
        });
      }
      for (int c = 0; c < n_bc; ++c) {
        const int cs = st.xpbd_bend_color_offsets[c];
        const int ce = st.xpbd_bend_color_offsets[c + 1];
        threading::parallel_for(IndexRange(cs, ce - cs), 256, [&](const IndexRange r) {
          for (const int idx : r) {
            const XpbdBendConstraint &b = st.xpbd_bends[idx];
            if (!b.active || b.stiffness <= 0.0f) {
              continue;
            }
            const float w0 = st.inv_mass[b.v0], w1 = st.inv_mass[b.v1];
            const float w2 = st.inv_mass[b.v2], w3 = st.inv_mass[b.v3];
            if (w0 + w1 + w2 + w3 <= 0.0f) {
              continue;
            }
            const float3 p0 = st.pos[b.v0], p1 = st.pos[b.v1];
            const float3 p2 = st.pos[b.v2], p3 = st.pos[b.v3];
            const float3 e = p3 - p2;
            const float elen = math::length(e);
            float3 n1 = math::cross(p3 - p0, p2 - p0);
            float3 n2 = math::cross(p2 - p1, p3 - p1);
            const float n1l2 = math::dot(n1, n1);
            const float n2l2 = math::dot(n2, n2);
            if (elen < 1e-12f || n1l2 < 1e-12f || n2l2 < 1e-12f) {
              continue;
            }
            n1 /= n1l2;
            n2 /= n2l2;
            const float invE = 1.0f / elen;
            const float s = (math::dot(math::cross(n1, n2), e) > 0.0f) ? 1.0f : -1.0f;
            const float3 g0 = n1 * (s * elen);
            const float3 g1 = n2 * (s * elen);
            const float3 g2 = (n1 * (math::dot(p0 - p3, e) * invE) +
                               n2 * (math::dot(p1 - p3, e) * invE)) *
                              s;
            const float3 g3 = (n1 * (math::dot(p2 - p0, e) * invE) +
                               n2 * (math::dot(p2 - p1, e) * invE)) *
                              s;
            const float wsum = w0 * math::dot(g0, g0) + w1 * math::dot(g1, g1) +
                               w2 * math::dot(g2, g2) + w3 * math::dot(g3, g3);
            if (wsum <= 1e-14f) {
              continue;
            }
            const float alpha = 1.0f / (b.stiffness * h * h);
            const float phi = std::atan2(math::dot(math::cross(n1, n2), e) * invE,
                                         math::dot(n1, n2));
            const float C = wrap_angle(phi - b.rest_angle_rad) * s;
            float dsum = 0.0f, gamma = 1.0f;
            if (b.damping_ratio > 0.0f) {
              const float gr = b.damping_ratio / h;
              dsum = gr * (math::dot(g0, p0 - st.prev_pos[b.v0]) +
                           math::dot(g1, p1 - st.prev_pos[b.v1]) +
                           math::dot(g2, p2 - st.prev_pos[b.v2]) +
                           math::dot(g3, p3 - st.prev_pos[b.v3]));
              gamma = 1.0f + gr;
            }
            const float dL = (-C - alpha * L_bend[idx] - dsum) / (gamma * wsum + alpha);
            if (w0 > 0.0f) st.pos[b.v0] += g0 * (dL * w0);
            if (w1 > 0.0f) st.pos[b.v1] += g1 * (dL * w1);
            if (w2 > 0.0f) st.pos[b.v2] += g2 * (dL * w2);
            if (w3 > 0.0f) st.pos[b.v3] += g3 * (dL * w3);
            L_bend[idx] += dL;
          }
        });
      }
      for (int c = 0; c < n_tc; ++c) {
        const int cs = st.xpbd_tet_color_offsets[c];
        const int ce = st.xpbd_tet_color_offsets[c + 1];
        threading::parallel_for(IndexRange(cs, ce - cs), 128, [&](const IndexRange r) {
          for (const int idx : r) {
            XpbdTetArapConstraint &t = st.xpbd_tets[idx];
            if ((t.flags & 1) != 0 || t.stiffness <= 0.0f || t.rest_volume <= 1e-12f) {
              continue;
            }
            const float w0 = st.inv_mass[t.v0], w1 = st.inv_mass[t.v1];
            const float w2 = st.inv_mass[t.v2], w3 = st.inv_mass[t.v3];
            if (w0 + w1 + w2 + w3 <= 0.0f) {
              continue;
            }
            float3 p0 = st.pos[t.v0], p1 = st.pos[t.v1], p2 = st.pos[t.v2], p3 = st.pos[t.v3];
            const float3 ds0 = p0 - p3, ds1 = p1 - p3, ds2 = p2 - p3;
            const float3 f0 = ds0 * t.dm_inv[0] + ds1 * t.dm_inv[3] + ds2 * t.dm_inv[6];
            const float3 f1 = ds0 * t.dm_inv[1] + ds1 * t.dm_inv[4] + ds2 * t.dm_inv[7];
            const float3 f2 = ds0 * t.dm_inv[2] + ds1 * t.dm_inv[5] + ds2 * t.dm_inv[8];
            /* Warm-started 3-step Mueller quaternion polar decomposition R = polar(F). */
            float4 q = t.rot_quat;
            float ql = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
            q = (ql > 1e-6f) ? (q / ql) : float4(0.0f, 0.0f, 0.0f, 1.0f);
            auto quat_cols = [](const float4 &qq, float3 &r0, float3 &r1, float3 &r2) {
              const float x = qq.x, y = qq.y, z = qq.z, w = qq.w;
              r0 = float3(1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y + w * z), 2.0f * (x * z - w * y));
              r1 = float3(2.0f * (x * y - w * z), 1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z + w * x));
              r2 = float3(2.0f * (x * z + w * y), 2.0f * (y * z - w * x), 1.0f - 2.0f * (x * x + y * y));
            };
            float3 r0, r1, r2;
            for (int pk = 0; pk < 3; ++pk) {
              quat_cols(q, r0, r1, r2);
              const float3 om = (math::cross(r0, f0) + math::cross(r1, f1) + math::cross(r2, f2)) /
                                (std::abs(math::dot(r0, f0) + math::dot(r1, f1) + math::dot(r2, f2)) + 1e-6f);
              const float oml = math::length(om);
              if (oml < 1e-6f) {
                break;
              }
              const float ha = 0.5f * oml;
              const float3 ax = om * (std::sin(ha) / oml);
              const float cw = std::cos(ha);
              q = float4(cw * q.x + ax.x * q.w + ax.y * q.z - ax.z * q.y,
                         cw * q.y - ax.x * q.z + ax.y * q.w + ax.z * q.x,
                         cw * q.z + ax.x * q.y - ax.y * q.x + ax.z * q.w,
                         cw * q.w - ax.x * q.x - ax.y * q.y - ax.z * q.z);
              q /= std::max(std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w), 1e-8f);
            }
            t.rot_quat = q;
            quat_cols(q, r0, r1, r2);
            const float3 d0 = f0 - r0, d1 = f1 - r1, d2 = f2 - r2;
            const float C_arap = std::sqrt(math::dot(d0, d0) + math::dot(d1, d1) + math::dot(d2, d2));
            if (C_arap > 1e-7f) {
              const float invC = 1.0f / C_arap;
              const float3 g0 = (d0 * t.dm_inv[0] + d1 * t.dm_inv[1] + d2 * t.dm_inv[2]) * invC;
              const float3 g1 = (d0 * t.dm_inv[3] + d1 * t.dm_inv[4] + d2 * t.dm_inv[5]) * invC;
              const float3 g2 = (d0 * t.dm_inv[6] + d1 * t.dm_inv[7] + d2 * t.dm_inv[8]) * invC;
              const float3 g3 = -(g0 + g1 + g2);
              const float ws = w0 * math::dot(g0, g0) + w1 * math::dot(g1, g1) +
                               w2 * math::dot(g2, g2) + w3 * math::dot(g3, g3);
              if (ws > 1e-14f) {
                const float alpha = 1.0f / (6.0f * t.rest_volume * t.stiffness * h * h);
                float dsum = 0.0f, gamma = 1.0f;
                if (t.damping_ratio > 0.0f) {
                  const float gr = t.damping_ratio / h;
                  dsum = gr * (math::dot(g0, p0 - st.prev_pos[t.v0]) +
                               math::dot(g1, p1 - st.prev_pos[t.v1]) +
                               math::dot(g2, p2 - st.prev_pos[t.v2]) +
                               math::dot(g3, p3 - st.prev_pos[t.v3]));
                  gamma = 1.0f + gr;
                }
                const float dL = (-C_arap - alpha * L_tet[idx * 2] - dsum) / (gamma * ws + alpha);
                if (w0 > 0.0f) p0 += g0 * (dL * w0);
                if (w1 > 0.0f) p1 += g1 * (dL * w1);
                if (w2 > 0.0f) p2 += g2 * (dL * w2);
                if (w3 > 0.0f) p3 += g3 * (dL * w3);
                L_tet[idx * 2] += dL;
              }
            }
            if ((t.flags & 2) != 0 && t.vol_stiffness > 0.0f) {
              const float3 e10 = p1 - p0, e20 = p2 - p0, e30 = p3 - p0;
              const float vol = math::dot(math::cross(e20, e10), e30) / 6.0f;
              const float C_vol = vol - t.rest_volume;
              const float3 gv1 = math::cross(e30, e20) / 6.0f;
              const float3 gv2 = math::cross(e10, e30) / 6.0f;
              const float3 gv3 = math::cross(e20, e10) / 6.0f;
              const float3 gv0 = -(gv1 + gv2 + gv3);
              const float ws_v = w0 * math::dot(gv0, gv0) + w1 * math::dot(gv1, gv1) +
                                 w2 * math::dot(gv2, gv2) + w3 * math::dot(gv3, gv3);
              if (ws_v > 1e-16f) {
                const float alpha_v = (t.vol_stiffness >= 1e30f) ?
                                          0.0f :
                                          (1.0f / (t.vol_stiffness * h * h));
                const float dLv = (-C_vol - alpha_v * L_tet[idx * 2 + 1]) / (ws_v + alpha_v);
                if (w0 > 0.0f) p0 += gv0 * (dLv * w0);
                if (w1 > 0.0f) p1 += gv1 * (dLv * w1);
                if (w2 > 0.0f) p2 += gv2 * (dLv * w2);
                if (w3 > 0.0f) p3 += gv3 * (dLv * w3);
                L_tet[idx * 2 + 1] += dLv;
              }
            }
            if (w0 > 0.0f) st.pos[t.v0] = p0;
            if (w1 > 0.0f) st.pos[t.v1] = p1;
            if (w2 > 0.0f) st.pos[t.v2] = p2;
            if (w3 > 0.0f) st.pos[t.v3] = p3;
          }
        });
      }
      for (int bi = 0; bi < int(st.balloons.size()); ++bi) {
        const BalloonCavity &bal = st.balloons[bi];
        if (bal.tri_count <= 0 || bal.vert_count <= 0 || bal.rest_volume <= 1e-8f) {
          continue;
        }
        Array<float3> grad(bal.vert_count, float3(0.0f));
        double vol = 0.0;
        const float3 p_ref = st.pos[bal.vert_offset];
        for (int ti = bal.tri_offset; ti < bal.tri_offset + bal.tri_count; ++ti) {
          const ClothTriangle &t = st.cloth_tris[ti];
          if (t.torn) {
            continue;
          }
          const float3 p0 = st.pos[t.v[0]] - p_ref;
          const float3 p1 = st.pos[t.v[1]] - p_ref;
          const float3 p2 = st.pos[t.v[2]] - p_ref;
          const float3 g0 = math::cross(p1, p2);
          grad[t.v[0] - bal.vert_offset] += g0;
          grad[t.v[1] - bal.vert_offset] += math::cross(p2, p0);
          grad[t.v[2] - bal.vert_offset] += math::cross(p0, p1);
          vol += double(math::dot(p0, g0)) / 6.0;
        }
        double wsum = 0.0, dsum = 0.0;
        for (int i = 0; i < bal.vert_count; ++i) {
          const int vi = bal.vert_offset + i;
          wsum += double(st.inv_mass[vi]) * double(math::dot(grad[i], grad[i]));
          dsum += double(math::dot(grad[i], st.pos[vi] - st.prev_pos[vi]));
        }
        if (wsum > 1e-12) {
          const double C = vol - double(bal.rest_volume) * double(bal.overpressure);
          const double alpha = 1.0 / (double(bal.stiffness) * double(h) * double(h));
          double gamma = 1.0;
          if (bal.damping_ratio > 0.0f) {
            const double gr = double(bal.damping_ratio) / double(h);
            dsum *= gr;
            gamma = 1.0 + gr;
          }
          const double dL = (-C - alpha * double(L_bal[bi]) - dsum) / (gamma * wsum + alpha);
          L_bal[bi] += float(dL);
          for (int i = 0; i < bal.vert_count; ++i) {
            const int vi = bal.vert_offset + i;
            if (st.inv_mass[vi] > 0.0f) {
              st.pos[vi] += grad[i] * float(double(st.inv_mass[vi]) * dL);
            }
          }
        }
      }
      for (int ci = 0; ci < int(st.constraints.size()); ++ci) {
        BilateralConstraint &bc = st.constraints[ci];
        if (bc.broken || bc.user_disabled || bc.stiffness <= 0.0f || bc.v0 < 0) {
          continue;
        }
        const float w0 = st.inv_mass[bc.v0];
        const float alpha = 1.0f / (bc.stiffness * h * h);
        if (bc.v1 < 0) {
          if (w0 <= 0.0f) {
            continue;
          }
          const float3 tgt = math::interpolate(bc.prev_target_pos, bc.target_pos, substep_t);
          const float3 diff = st.pos[bc.v0] - tgt;
          const float dist = math::length(diff);
          if (dist < 1e-7f) {
            continue;
          }
          const float rl = (bc.kind == DeformableConstraintKind::Tether) ? bc.rest_length : 0.0f;
          if (bc.kind == DeformableConstraintKind::Tether && dist <= rl) {
            continue;
          }
          const float3 n_v = diff / dist;
          const float dL = (-(dist - rl) - alpha * L_cons[ci]) / (w0 + alpha);
          const float3 dp = n_v * (dL * w0);
          st.pos[bc.v0] += dp;
          L_cons[ci] += dL;
          if (cpu_wrenches != nullptr && coupling_in != nullptr &&
              coupling_in->constraint_rbd_ids != nullptr && bc.desc_index >= 0 &&
              bc.desc_index < coupling_in->num_constraints)
          {
            const int32_t bid = coupling_in->constraint_rbd_ids[bc.desc_index];
            if (bid >= 0 && size_t(bid) < cpu_wrenches->impulses.size()) {
              const auto &com = cpu_wrenches->impulses[size_t(bid)].com;
              cpu_wrenches->add(
                  bid, st.pos[bc.v0], float3(com.x, com.y, com.z), dp, 1.0f / w0, inv_h);
            }
          }
        }
        else {
          const float w1 = bc.affect_target ? st.inv_mass[bc.v1] : 0.0f;
          const float wsum = w0 + w1;
          if (wsum <= 0.0f) {
            continue;
          }
          const float3 diff = st.pos[bc.v1] - st.pos[bc.v0];
          const float dist = math::length(diff);
          if (dist < 1e-7f) {
            continue;
          }
          const float C = dist - bc.rest_length;
          if (bc.kind == DeformableConstraintKind::Tether && C <= 0.0f) {
            continue;
          }
          const float3 n_v = diff / dist;
          const float dL = (-C - alpha * L_cons[ci]) / (wsum + alpha);
          if (w0 > 0.0f) st.pos[bc.v0] -= n_v * (dL * w0);
          if (w1 > 0.0f) st.pos[bc.v1] += n_v * (dL * w1);
          L_cons[ci] += dL;
          if (bc.breakable && bc.break_threshold > 0.0f &&
              std::abs(L_cons[ci]) / (h * h) > bc.break_threshold)
          {
            bc.broken = true;
          }
        }
      }
      if (col_passes > 0 && (((it + 1) * col_passes) / iters > (it * col_passes) / iters)) {
        project_cols(substep_t);
      }
    }

    if (smooth_iters > 0 && post_col_passes > 0) {
      project_cols(substep_t);
    }

    threading::parallel_for(IndexRange(n), 512, [&](const IndexRange r) {
      for (const int i : r) {
        if (st.inv_mass[i] <= 0.0f) {
          st.vel[i] = float3(0.0f);
          st.fallback_flag[i] = 0;
          continue;
        }
        float3 v_out;
        if (settings.second_order_integration && sub_cnt > 0) {
          const bool was_fb = (st.fallback_flag[i] != 0);
          v_out = (st.pos[i] * 3.0f - st.prev_pos[i] * 4.0f + st.plast_pos[i]) * (0.5f * inv_h);
          const float accel = math::length(v_out - st.prev_vel[i]) * inv_h;
          const bool contact_or_spike = (in_contact[i] != 0) ||
                                        (accel > settings.max_acceleration);
          const bool fb = was_fb || contact_or_spike;
          /* Only carry fallback into the NEXT substep if this substep hit contact or a spike
           * (so exiting contact takes 1 clean BDF1 substep before re-entering BDF2). */
          st.fallback_flag[i] = contact_or_spike ? 1 : 0;
          if (fb) {
            v_out = (st.pos[i] - st.prev_pos[i]) * inv_h;
          }
        }
        else {
          v_out = (st.pos[i] - st.prev_pos[i]) * inv_h;
          st.fallback_flag[i] = 1;
        }
        const float spd = math::length(v_out);
        if (spd > settings.max_velocity && spd > 1e-6f) {
          v_out *= (settings.max_velocity / spd);
        }
        st.vel[i] = v_out;
      }
    });
  }
  st.xpbd_substep_counter += substeps;
  r_stats.solver_iterations_done = substeps * iters;
}

}  // namespace

bool deformable_cuda_is_available()
{
#ifdef WITH_DEFORMABLE_CUDA
  return cuda::deformable_cuda_runtime_available();
#else
  return false;
#endif
}

void clear_deformable_cache(const std::string &world_token)
{
  std::lock_guard<std::mutex> lock(g_cache_mutex);
  if (world_token.empty()) {
    g_world_cache.clear();
  }
  else {
    g_world_cache.erase(world_token);
  }
}

DeformableSimResult step_deformable_world(
    const std::string &world_token,
    const int step_index,
    const float sim_time,
    const float delta_time,
    const bool reset_simulation,
    const DeformableSolverSettings &settings,
    const Span<DeformableBodyDesc> bodies,
    const Span<DeformableConstraintDesc> constraints,
    const Span<DeformableColliderDesc> colliders,
    const Span<DeformableForceDesc> forces,
    const Span<DeformablePropertyOverrideDesc> property_overrides,
    const Span<DeformableBodyDesc> spawn_bodies)
{
  return step_deformable_world(world_token,
                               step_index,
                               sim_time,
                               delta_time,
                               reset_simulation,
                               settings,
                               bodies,
                               constraints,
                               colliders,
                               forces,
                               property_overrides,
                               spawn_bodies,
                               nullptr,
                               nullptr);
}

DeformableSimResult step_deformable_world(
    const std::string &world_token,
    const int step_index,
    const float sim_time,
    const float delta_time,
    const bool reset_simulation,
    const DeformableSolverSettings &settings,
    const Span<DeformableBodyDesc> bodies,
    const Span<DeformableConstraintDesc> constraints,
    const Span<DeformableColliderDesc> colliders,
    const Span<DeformableForceDesc> forces,
    const Span<DeformablePropertyOverrideDesc> property_overrides,
    const Span<DeformableBodyDesc> spawn_bodies,
    const DeformableCouplingInputs *coupling_in,
    DeformableCouplingOutputs *coupling_out)
{
  const auto t_start = std::chrono::steady_clock::now();
  DeformableSimResult result;

  if (bodies.is_empty() && spawn_bodies.is_empty()) {
    result.status_message = "No Vellum bodies connected";
    return result;
  }

  std::shared_ptr<UnifiedDeformableState> state;
  {
    static bool atexit_registered = false;
    std::lock_guard<std::mutex> lock(g_cache_mutex);
    if (!atexit_registered) {
      std::atexit([]() { clear_deformable_cache(); });
      atexit_registered = true;
    }
    auto &slot = g_world_cache[world_token];
    if (!slot || reset_simulation) {
      slot = std::make_shared<UnifiedDeformableState>();
    }
    state = slot;
  }

  if (!state->cuda_pack_cache) {
    state->cuda_pack_cache = std::make_shared<HostCudaPackCache>();
  }
  auto &pc = *static_cast<HostCudaPackCache *>(state->cuda_pack_cache.get());

  const uint64_t topo_hash = hash_bodies_topology(bodies, constraints);
  const bool did_reset = (state->topology_hash != topo_hash ||
                          (state->pos.is_empty() && spawn_bodies.is_empty()) || reset_simulation);
  if (did_reset) {
    assemble_unified_state(*state, bodies, constraints);
    pc.colliders.rigid_refs.clear();
    pc.structural_cons_cache.valid = false;
    pc.max_bend_stiffness_dirty = true;
    state->topology_hash = topo_hash;
    state->collider_hash = 0;
    state->constraint_targets_hash = 0;
  }

  /* Rebuild collider BVH & angle-weighted pseudo-normals ONLY when colliders actually change. */
  const auto t_col0 = std::chrono::steady_clock::now();
  const uint64_t col_hash = hash_colliders(colliders);
  bool colliders_dirty = (col_hash != state->collider_hash) || did_reset;
  if (colliders_dirty) {
    build_collider_cache(colliders, pc.colliders);
    state->collider_hash = col_hash;
  }
  /* Attach multi-physics RBD body IDs & COMs onto collider metas for 2-way wrench reduction. */
  int32_t num_coupled_rbd_bodies = 0;
  Vector<coupling::CouplingVec3> coupled_rbd_coms;
  if (coupling_in != nullptr) {
    for (auto &meta : pc.colliders.metas) {
      int32_t new_bid = -1;
      cuda::DeformableCudaVec3 new_com = {0.0f, 0.0f, 0.0f};
      const int32_t ci = meta.source_collider_index;
      if (ci >= 0 && ci < coupling_in->num_colliders) {
        if (coupling_in->collider_rbd_ids != nullptr) {
          new_bid = coupling_in->collider_rbd_ids[ci];
        }
        if (coupling_in->collider_coms != nullptr) {
          const auto &c = coupling_in->collider_coms[ci];
          new_com = {c.x, c.y, c.z};
        }
      }
      if (meta.rbd_body_id != new_bid || std::fabs(meta.rbd_com.x - new_com.x) > 1e-6f ||
          std::fabs(meta.rbd_com.y - new_com.y) > 1e-6f ||
          std::fabs(meta.rbd_com.z - new_com.z) > 1e-6f)
      {
        meta.rbd_body_id = new_bid;
        meta.rbd_com = new_com;
        colliders_dirty = true;
      }
      if (new_bid >= 0) {
        num_coupled_rbd_bodies = std::max(num_coupled_rbd_bodies, new_bid + 1);
      }
    }
    if (coupling_in->constraint_rbd_ids != nullptr) {
      for (int32_t ci = 0; ci < coupling_in->num_constraints; ++ci) {
        if (coupling_in->constraint_rbd_ids[ci] >= 0) {
          num_coupled_rbd_bodies = std::max(num_coupled_rbd_bodies,
                                            coupling_in->constraint_rbd_ids[ci] + 1);
        }
      }
    }
    if (num_coupled_rbd_bodies > 0) {
      coupled_rbd_coms.resize(num_coupled_rbd_bodies, coupling::CouplingVec3{});
      for (const auto &meta : pc.colliders.metas) {
        if (meta.rbd_body_id >= 0 && meta.rbd_body_id < num_coupled_rbd_bodies) {
          coupled_rbd_coms[meta.rbd_body_id] = coupling::CouplingVec3{
              meta.rbd_com.x, meta.rbd_com.y, meta.rbd_com.z};
        }
      }
    }
  }
  const float col_ms = std::chrono::duration<float, std::milli>(
                           std::chrono::steady_clock::now() - t_col0)
                           .count();

  /* Live Continuous Body Emission (Houdini Vellum Source inside Simulation Zone Effectors!). */
  int spawned_start_v = int(state->pos.size());
  bool did_spawn = false;
  if (!spawn_bodies.is_empty()) {
    const int prev_n = int(state->pos.size());
    for (const DeformableBodyDesc &sb : spawn_bodies) {
      bool has_geo = false;
      if (const Mesh *m = sb.geometry.get_mesh()) {
        has_geo = (m->verts_num > 0);
      }
      else if (const Curves *c = sb.geometry.get_curves()) {
        has_geo = (c->geometry.point_num > 0);
      }
      else if (const PointCloud *p = sb.geometry.get_pointcloud()) {
        has_geo = (p->totpoint > 0);
      }
      if (!has_geo) {
        continue;
      }
      append_body_to_state(*state, sb);
    }
    const int new_n = int(state->pos.size());
    if (new_n > prev_n) {
      spawned_start_v = prev_n;
      did_spawn = true;
      /* Initialize inside/outside collider side bitmask ONLY for newly spawned particles. */
      if (!pc.colliders.metas.is_empty()) {
        const int limit = std::min(int(pc.colliders.metas.size()), 32);
        threading::parallel_for(IndexRange(prev_n, new_n - prev_n), 256, [&](const IndexRange r) {
          for (const int vi : r) {
            const float3 p = state->pos[vi];
            uint32_t mask = 0u;
            for (int k = 0; k < limit; ++k) {
              const auto &m = pc.colliders.metas[k];
              if (!m.is_closed) {
                continue;
              }
              if (p.x < m.aabb_min.x || p.x > m.aabb_max.x || p.y < m.aabb_min.y ||
                  p.y > m.aabb_max.y || p.z < m.aabb_min.z || p.z > m.aabb_max.z)
              {
                continue;
              }
              float3 cp, pn;
              float d2 = 1e30f;
              if (host_bvh_closest_tri(
                      p, 1.0f, 1e30f, m, pc.colliders.bvh_nodes, pc.colliders.tris, cp, pn, d2) >=
                  0)
              {
                if (math::dot(p - cp, pn) < 0.0f) {
                  mask |= (1u << uint32_t(k));
                }
              }
            }
            state->collider_inside_mask[vi] = mask;
          }
        });
      }
      build_csr_adjacency(*state);
      rebuild_particle_lists(*state);
      build_xpbd_constraints_and_coloring(*state);
      state->coloring = VertexColoring{};
      state->gpu_dirty_topology = true;
      state->output_cache_dirty = true;
      state->constraints_cache_dirty = true;
    }
  }

  /* 0. Attribute & State Write-Back from Vellum Pack / Vellum Property(Geometry) via
   *    vellum_vert_id! Supports:
   *      - Live solver state overrides: position (P), velocity, pin (updates inv_mass)
   *      - Custom Point attributes (Bool, Float, Int32, Float3, String) persisted on template_geo
   *    Only marks gpu_dirty_topology when position/velocity/pin actually changed. */
  bool attr_writeback_any = false;
  bool solver_state_writeback_any = false;
  for (const DeformablePropertyOverrideDesc &po : property_overrides) {
    if (!po.enable || po.attr_geometry.is_empty() || state->pos.is_empty()) {
      continue;
    }
    auto sync_attrs_from = [&](const bke::AttributeAccessor src_attrs, const int src_n) {
      if (src_n <= 0) {
        return;
      }
      const auto vid_attr = src_attrs.lookup<int>("vellum_vert_id", bke::AttrDomain::Point);
      const VArraySpan<int> vid_span = vid_attr ? VArraySpan<int>(vid_attr.varray) :
                                                  VArraySpan<int>();
      const int total_v = int(state->pos.size());
      /* Guard against duplicate vellum_vert_id (e.g. newly joined un-simulated geometry with
       * default ID 0) overwriting existing simulated particle 0! */
      Array<int> resolved_g(src_n, -1);
      if (!vid_span.is_empty()) {
        Array<uint8_t> seen_g(total_v, 0);
        for (int i = 0; i < src_n; ++i) {
          const int g = vid_span[i];
          if (g >= 0 && g < total_v && !seen_g[g]) {
            seen_g[g] = 1;
            resolved_g[i] = g;
          }
        }
      }
      else if (src_n == total_v) {
        for (int i = 0; i < src_n; ++i) {
          resolved_g[i] = i;
        }
      }
      auto resolve_global_v = [&](const int i) -> int { return resolved_g[i]; };
      /* 0a. Live position write-back (Set Position / Transform / Wrangle v@P). */
      if (const auto pos_attr = src_attrs.lookup<float3>("position", bke::AttrDomain::Point)) {
        const VArraySpan<float3> p_in(pos_attr.varray);
        for (int i = 0; i < src_n; ++i) {
          const int g = resolve_global_v(i);
          if (g >= 0 && math::distance_squared(p_in[i], state->pos[g]) > 1e-12f) {
            state->pos[g] = p_in[i];
            state->prev_pos[g] = p_in[i];
            solver_state_writeback_any = true;
          }
        }
      }
      /* 0b. Live velocity write-back (Wrangle v@velocity). */
      if (const auto vel_attr = src_attrs.lookup<float3>("velocity", bke::AttrDomain::Point)) {
        const VArraySpan<float3> v_in(vel_attr.varray);
        for (int i = 0; i < src_n; ++i) {
          const int g = resolve_global_v(i);
          if (g >= 0 && math::distance_squared(v_in[i], state->vel[g]) > 1e-12f) {
            state->vel[g] = v_in[i];
            solver_state_writeback_any = true;
          }
        }
      }
      /* 0c. Live pin write-back (Bool or Int32 "pin" attribute -> inv_mass). */
      if (const auto pin_b = src_attrs.lookup<bool>("pin", bke::AttrDomain::Point)) {
        const VArraySpan<bool> pin_in(pin_b.varray);
        for (int i = 0; i < src_n; ++i) {
          const int g = resolve_global_v(i);
          if (g < 0) {
            continue;
          }
          const bool want_pin = pin_in[i];
          const bool is_pin = (state->inv_mass[g] <= 0.0f);
          if (want_pin && !is_pin) {
            state->inv_mass[g] = 0.0f;
            state->vel[g] = float3(0.0f);
            solver_state_writeback_any = true;
          }
          else if (!want_pin && is_pin) {
            state->inv_mass[g] = (g < int(state->rest_inv_mass.size()) &&
                                  state->rest_inv_mass[g] > 0.0f) ?
                                     state->rest_inv_mass[g] :
                                     1.0f;
            solver_state_writeback_any = true;
          }
        }
      }
      else if (const auto pin_i = src_attrs.lookup<int>("pin", bke::AttrDomain::Point)) {
        const VArraySpan<int> pin_in(pin_i.varray);
        for (int i = 0; i < src_n; ++i) {
          const int g = resolve_global_v(i);
          if (g < 0) {
            continue;
          }
          const bool want_pin = (pin_in[i] != 0);
          const bool is_pin = (state->inv_mass[g] <= 0.0f);
          if (want_pin && !is_pin) {
            state->inv_mass[g] = 0.0f;
            state->vel[g] = float3(0.0f);
            solver_state_writeback_any = true;
          }
          else if (!want_pin && is_pin) {
            state->inv_mass[g] = (g < int(state->rest_inv_mass.size()) &&
                                  state->rest_inv_mass[g] > 0.0f) ?
                                     state->rest_inv_mass[g] :
                                     1.0f;
            solver_state_writeback_any = true;
          }
        }
      }
      src_attrs.foreach_attribute([&](const bke::AttributeIter &iter) {
        if (iter.domain != bke::AttrDomain::Point) {
          return;
        }
        const StringRef aname = iter.name;
        if (aname == "position" || aname == "velocity" || aname == "rest_position" ||
            aname == "strain" || aname == "stress" || aname == "torn" ||
            aname == "vellum_vert_id" || aname == "radius" || aname.startswith("."))
        {
          return;
        }
        auto sync_typed_attr = [&](auto type_tag, auto differs_fn) {
          using T = decltype(type_tag);
          const VArraySpan<T> s(src_attrs.lookup<T>(aname, bke::AttrDomain::Point).varray);
          for (BodySlice &bs : state->bodies) {
            if (!match_tag_pattern(po.body_tag, bs.tag)) {
              continue;
            }
            const Mesh *tm_ro = bs.template_geo.get_mesh();
            if (!tm_ro) {
              continue;
            }
            /* Read-only diff check avoids CoW mesh/attribute copies on unchanged frames. */
            const bke::AttributeAccessor dst_ro = tm_ro->attributes();
            const bool existed = dst_ro.contains(aname);
            bool needs_write = !existed;
            if (!needs_write) {
              if (const auto existing_attr = dst_ro.lookup<T>(aname, bke::AttrDomain::Point)) {
                const VArraySpan<T> dst_s(existing_attr.varray);
                if (!vid_span.is_empty()) {
                  for (int i = 0; i < src_n; ++i) {
                    const int g = resolved_g[i];
                    if (g >= bs.vert_offset && g < bs.vert_offset + bs.vert_count) {
                      const int li = g - bs.vert_offset;
                      if (li < int(dst_s.size()) && differs_fn(dst_s[li], s[i])) {
                        needs_write = true;
                        break;
                      }
                    }
                  }
                }
                else if (src_n == bs.vert_count) {
                  const int cnt = std::min(src_n, int(dst_s.size()));
                  for (int li = 0; li < cnt; ++li) {
                    if (differs_fn(dst_s[li], s[li])) {
                      needs_write = true;
                      break;
                    }
                  }
                }
                else if (src_n == total_v) {
                  const int cnt = std::min(bs.vert_count, int(dst_s.size()));
                  for (int li = 0; li < cnt; ++li) {
                    if (differs_fn(dst_s[li], s[bs.vert_offset + li])) {
                      needs_write = true;
                      break;
                    }
                  }
                }
              }
              else {
                needs_write = true;
              }
            }
            if (!needs_write) {
              continue;
            }
            Mesh *tm = bs.template_geo.get_mesh_for_write();
            if (!tm) {
              continue;
            }
            bke::MutableAttributeAccessor dst = tm->attributes_for_write();
            auto w = dst.lookup_or_add_for_write_span<T>(aname, bke::AttrDomain::Point);
            if (!w) {
              continue;
            }
            if (!vid_span.is_empty()) {
              for (int i = 0; i < src_n; ++i) {
                const int g = resolved_g[i];
                if (g >= bs.vert_offset && g < bs.vert_offset + bs.vert_count) {
                  const int li = g - bs.vert_offset;
                  if (li < int(w.span.size()) && differs_fn(w.span[li], s[i])) {
                    w.span[li] = s[i];
                  }
                }
              }
            }
            else if (src_n == bs.vert_count) {
              const int cnt = std::min(src_n, int(w.span.size()));
              for (int li = 0; li < cnt; ++li) {
                if (differs_fn(w.span[li], s[li])) {
                  w.span[li] = s[li];
                }
              }
            }
            else if (src_n == total_v) {
              const int cnt = std::min(bs.vert_count, int(w.span.size()));
              for (int li = 0; li < cnt; ++li) {
                if (differs_fn(w.span[li], s[bs.vert_offset + li])) {
                  w.span[li] = s[bs.vert_offset + li];
                }
              }
            }
            /* Fast in-place mirror onto cached_cloth_geo when updating an already-present
             * Point attribute on a non-split cloth/balloon body: avoids triggering full
             * output_cache_dirty mesh rebuild + join_geometries every frame (e.g. S10 stitched). */
            bool mirrored_to_cache = false;
            if (existed && !state->output_cache_dirty && !bs.has_splits &&
                ELEM(bs.kind, DeformableBodyKind::Cloth, DeformableBodyKind::Balloon) &&
                !state->cached_cloth_geo.is_empty())
            {
              if (const Mesh *cm_ro = state->cached_cloth_geo.get_mesh()) {
                const std::optional<bke::AttributeMetaData> cmeta =
                    cm_ro->attributes().lookup_meta_data(aname);
                if (cmeta && cmeta->domain == bke::AttrDomain::Point &&
                    cmeta->data_type == iter.data_type &&
                    int(state->cached_cloth_vmap.size()) == cm_ro->verts_num)
                {
                  if (Mesh *cm = state->cached_cloth_geo.get_mesh_for_write()) {
                    bke::MutableAttributeAccessor cattrs = cm->attributes_for_write();
                    auto cw = cattrs.lookup_for_write_span<T>(aname);
                    if (cw && cw.domain == bke::AttrDomain::Point &&
                        int(cw.span.size()) == int(state->cached_cloth_vmap.size()))
                    {
                      const Span<int> vmap = state->cached_cloth_vmap;
                      const int cache_n = int(vmap.size());
                      const int w_n = int(w.span.size());
                      const int v_lo = bs.vert_offset;
                      const int v_hi = bs.vert_offset + bs.vert_count;
                      for (int ci = 0; ci < cache_n; ++ci) {
                        const int g = vmap[ci];
                        if (g >= v_lo && g < v_hi) {
                          const int li = g - v_lo;
                          if (li < w_n) {
                            cw.span[ci] = w.span[li];
                          }
                        }
                      }
                      mirrored_to_cache = true;
                    }
                    cw.finish();
                  }
                }
              }
            }
            w.finish();
            if (!mirrored_to_cache) {
              attr_writeback_any = true;
            }
          }
        };
        if (iter.data_type == bke::AttrType::Bool) {
          sync_typed_attr(bool{}, [](const bool a, const bool b) { return a != b; });
        }
        else if (iter.data_type == bke::AttrType::Float) {
          sync_typed_attr(float{}, [](const float a, const float b) {
            return std::fabs(a - b) > 1e-7f;
          });
        }
        else if (iter.data_type == bke::AttrType::Int32) {
          sync_typed_attr(int{}, [](const int a, const int b) { return a != b; });
        }
        else if (iter.data_type == bke::AttrType::Float3) {
          sync_typed_attr(float3{}, [](const float3 &a, const float3 &b) {
            return math::distance_squared(a, b) > 1e-12f;
          });
        }
      });
    };
    if (const Mesh *m = po.attr_geometry.get_mesh()) {
      sync_attrs_from(m->attributes(), m->verts_num);
    }
    else if (const Curves *c = po.attr_geometry.get_curves()) {
      sync_attrs_from(c->geometry.wrap().attributes(), c->geometry.point_num);
    }
    else if (const PointCloud *pc_g = po.attr_geometry.get_pointcloud()) {
      sync_attrs_from(pc_g->attributes(), pc_g->totpoint);
    }
  }
  if (attr_writeback_any) {
    state->output_cache_dirty = true;
  }
  if (solver_state_writeback_any) {
    state->gpu_dirty_state = true;
  }

  /* Mid-Simulation Dynamic Constraint Creation: append any newly arrived Vellum Constraints
   * bundle against LIVE deformed positions without resetting the simulation! */
  if (!constraints.is_empty() && !state->pos.is_empty()) {
    Map<std::string, int> key_to_cd_idx;
    for (const int ci : IndexRange(constraints.size())) {
      if (!constraints[ci].constraint_key.empty()) {
        key_to_cd_idx.add_overwrite(constraints[ci].constraint_key, ci);
      }
    }
    for (BilateralConstraint &bc : state->constraints) {
      if (!bc.constraint_key.empty()) {
        if (const int *mapped = key_to_cd_idx.lookup_ptr(bc.constraint_key)) {
          bc.desc_index = *mapped;
        }
      }
    }
    const int prev_cnum = int(state->constraints.size());
    Array<Array<uint8_t>> cd_live_masks(constraints.size());
    Array<Array<uint8_t>> cd_live_covered(constraints.size());
    Array<bool> cd_has_live_mask(constraints.size(), false);
    for (const int ci : IndexRange(constraints.size())) {
      const DeformableConstraintDesc &cd = constraints[ci];
      if (!cd.enable) {
        continue;
      }
      if (eval_live_selection_mask(*state, cd, cd_live_masks[ci], cd_live_covered[ci])) {
        cd_has_live_mask[ci] = true;
      }
      if (cd.constraint_key.empty()) {
        continue;
      }
      if (!state->active_constraint_keys.contains(cd.constraint_key)) {
        append_constraints_for_desc(
            *state,
            ci,
            cd,
            /*use_live_pos=*/true,
            cd_has_live_mask[ci] ? cd_live_masks[ci].as_span() : Span<uint8_t>(),
            cd_has_live_mask[ci] ? cd_live_covered[ci].as_span() : Span<uint8_t>());
      }
      else if (did_spawn) {
        /* Scheme B: Zero-frame-delay incremental binding ONLY for newly spawned vertices
         * [spawned_start_v, N) when an already-active Vellum Constraints descriptor is present. */
        Set<uint64_t> existing_pairs;
        existing_pairs.reserve(state->constraints.size());
        for (const BilateralConstraint &bc : state->constraints) {
          if (bc.broken) {
            continue;
          }
          if (bc.v0 >= 0 && bc.v1 >= 0) {
            const uint32_t lo = uint32_t(std::min(bc.v0, bc.v1));
            const uint32_t hi = uint32_t(std::max(bc.v0, bc.v1));
            existing_pairs.add((uint64_t(lo) << 32) | uint64_t(hi));
          }
        }
        append_constraints_for_desc(
            *state,
            ci,
            cd,
            /*use_live_pos=*/true,
            cd_has_live_mask[ci] ? cd_live_masks[ci].as_span() : Span<uint8_t>(),
            cd_has_live_mask[ci] ? cd_live_covered[ci].as_span() : Span<uint8_t>(),
            &existing_pairs,
            spawned_start_v);
      }
    }
    if (int(state->constraints.size()) > prev_cnum) {
      const int n = int(state->pos.size());
      state->xpbd_cons_color_indices.reinitialize(state->constraints.size());
      for (int i = 0; i < int(state->constraints.size()); ++i) {
        state->xpbd_cons_color_indices[i] = i;
      }
      color_and_sort_xpbd_constraints(
          n, state->inv_mass, state->xpbd_cons_color_indices, state->xpbd_cons_color_offsets,
          [&](const int ci, int vs[4]) {
            vs[0] = state->constraints[ci].v0;
            if (state->constraints[ci].v1 >= 0) {
              vs[1] = state->constraints[ci].v1;
              return 2;
            }
            return 1;
          });
      rebuild_cons_csr(*state);
      state->coloring = VertexColoring{};
      state->gpu_dirty_constraints = true;
      state->constraints_cache_dirty = true;
    }

    /* Dynamic per-frame Constraint Enable/Disable (note: Selection Attribute is an activation
     * trigger mask — once created, constraints stay active until explicitly removed via Vellum
     * Property Remove Constraints or Enable = False). */
    for (BilateralConstraint &bc : state->constraints) {
      if (bc.broken || bc.desc_index < 0 || bc.desc_index >= int(constraints.size())) {
        continue;
      }
      const DeformableConstraintDesc &cd = constraints[bc.desc_index];
      const bool want_disabled = !cd.enable;
      if (bc.user_disabled != want_disabled) {
        bc.user_disabled = want_disabled;
        state->gpu_dirty_constraints = true;
      }
    }
  }

  /* Track animated Pin / Attach (Glue & Slide) / Tether target geometry changes without resetting AVBD duals. */
  bool constraint_targets_dirty = false;
  if (!state->constraints.is_empty()) {
    uint64_t tgt_hash = 14695981039346656037ULL;
    bool has_sliding_attach = false;
    auto mix_f3 = [&](const float3 &p) {
      uint32_t ux, uy, uz;
      std::memcpy(&ux, &p.x, 4);
      std::memcpy(&uy, &p.y, 4);
      std::memcpy(&uz, &p.z, 4);
      tgt_hash = (tgt_hash ^ (uint64_t(ux) | (uint64_t(uy) << 32))) * 1099511628211ULL;
      tgt_hash = (tgt_hash ^ uint64_t(uz)) * 1099511628211ULL;
    };
    for (const DeformableConstraintDesc &cd : constraints) {
      if (!cd.enable) {
        continue;
      }
      if (cd.kind == DeformableConstraintKind::Attach && cd.slide_on_surface) {
        has_sliding_attach = true;
      }
      if (cd.kind != DeformableConstraintKind::Pin &&
          cd.kind != DeformableConstraintKind::Attach &&
          cd.kind != DeformableConstraintKind::Tether)
      {
        continue;
      }
      if (const Mesh *tm = cd.target_geometry.get_mesh()) {
        const Span<float3> tp = tm->vert_positions();
        const int stride = (tp.size() <= 1024) ? 1 : std::max(1, int(tp.size()) / 256);
        for (int i = 0; i < int(tp.size()); i += stride) {
          mix_f3(tp[i]);
        }
        if (!tp.is_empty()) {
          mix_f3(tp.last());
        }
      }
    }
    const bool mesh_moved = (state->constraint_targets_hash != 0 &&
                             tgt_hash != state->constraint_targets_hash);
    if (mesh_moved || has_sliding_attach) {
      /* Build BVHs lazily only for target meshes with active sliding Attach constraints. */
      Array<std::optional<bke::BVHTreeFromMesh>> slide_bvhs(constraints.size());
      for (const int ci : IndexRange(constraints.size())) {
        if (constraints[ci].enable && constraints[ci].kind == DeformableConstraintKind::Attach &&
            constraints[ci].slide_on_surface)
        {
          if (const Mesh *tm = constraints[ci].target_geometry.get_mesh()) {
            if (tm->faces_num > 0) {
              slide_bvhs[ci].emplace(tm->bvh_corner_tris());
            }
          }
        }
      }

      for (BilateralConstraint &bc : state->constraints) {
        if (bc.broken || bc.desc_index < 0 || bc.desc_index >= int(constraints.size())) {
          continue;
        }
        const DeformableConstraintDesc &cd = constraints[bc.desc_index];
        if (!cd.enable) {
          continue;
        }
        if ((bc.kind == DeformableConstraintKind::Pin ||
             (bc.kind == DeformableConstraintKind::Tether && bc.v1 < 0)) &&
            bc.target_vert >= 0)
        {
          if (const Mesh *tm = cd.target_geometry.get_mesh()) {
            const Span<float3> tpos = tm->vert_positions();
            if (bc.target_vert < int(tpos.size())) {
              bc.prev_target_pos = bc.target_pos;
              bc.target_pos = tpos[bc.target_vert];
              constraint_targets_dirty = true;
            }
          }
        }
        else if (bc.kind == DeformableConstraintKind::Attach) {
          if (const Mesh *tm = cd.target_geometry.get_mesh()) {
            if (bc.slide_on_surface && slide_bvhs[bc.desc_index].has_value()) {
              /* Live closest-surface re-projection: updates tangent plane (point + normal) so
               * vertex glides frictionlessly along curved/inclined surfaces without tangential drag. */
              bke::BVHTreeFromMesh &bvh = *slide_bvhs[bc.desc_index];
              BVHTreeNearest nearest = {};
              nearest.index = -1;
              nearest.dist_sq = 1e30f;
              if (BLI_bvhtree_find_nearest(
                      bvh.tree, state->pos[bc.v0], &nearest, bvh.nearest_callback, &bvh) != -1)
              {
                float3 tn = safe_normalize(float3(nearest.no), bc.target_normal);
                const Span<int3> t_ctris = tm->corner_tris();
                if (nearest.index >= 0 && nearest.index < int(t_ctris.size())) {
                  const Span<float3> tpos = tm->vert_positions();
                  const Span<int> t_cverts = tm->corner_verts();
                  const int3 &ct = t_ctris[nearest.index];
                  const float3 a = tpos[t_cverts[ct[0]]];
                  const float3 b = tpos[t_cverts[ct[1]]];
                  const float3 cc = tpos[t_cverts[ct[2]]];
                  tn = safe_normalize(math::cross(b - a, cc - a), tn);
                }
                bc.prev_target_pos = float3(nearest.co);
                bc.target_pos = float3(nearest.co);
                bc.target_normal = tn;
                constraint_targets_dirty = true;
              }
            }
            else if (mesh_moved && bc.target_tri >= 0) {
              /* Exact animated barycentric Glue tracking on moving/deforming target mesh. */
              const Span<float3> tpos = tm->vert_positions();
              const Span<int> t_cverts = tm->corner_verts();
              const Span<int3> t_ctris = tm->corner_tris();
              if (bc.target_tri < int(t_ctris.size())) {
                const int3 &ct = t_ctris[bc.target_tri];
                const float3 p_new = tpos[t_cverts[ct[0]]] * bc.bary.x +
                                     tpos[t_cverts[ct[1]]] * bc.bary.y +
                                     tpos[t_cverts[ct[2]]] * bc.bary.z;
                bc.prev_target_pos = bc.target_pos;
                bc.target_pos = p_new;
                constraint_targets_dirty = true;
              }
            }
          }
        }
      }
    }
    state->constraint_targets_hash = tgt_hash;
  }

  /* Apply per-frame Simulation Zone Vellum Property Effector overrides without resetting state. */
  bool prop_edges_dirty = false;
  bool prop_bends_dirty = false;
  bool prop_damping_dirty = false;
  bool prop_balloons_dirty = false;
  for (const DeformablePropertyOverrideDesc &po : property_overrides) {
    if (!po.enable) {
      continue;
    }
    const bool bilateral_only_override = (po.body_tag == "__bilateral_only__");
    if (!bilateral_only_override) {
    for (const int bi : IndexRange(state->bodies.size())) {
      BodySlice &bs = state->bodies[bi];
      if (!po.body_tag.empty() && bs.tag != po.body_tag) {
        continue;
      }
      if (po.set_rest_length_scale) {
        const float rls = std::clamp(po.rest_length_scale, 0.1f, 3.0f);
        const float old_rls = std::max(bs.rest_length_scale, 0.1f);
        const float ratio = rls / old_rls;
        bs.rest_length_scale = rls;
        for (XpbdEdgeConstraint &e : state->xpbd_edges) {
          if (e.body_index == bi) {
            e.rest_length = std::max(e.base_rest_length * rls, 1e-6f);
          }
        }
        if (std::fabs(ratio - 1.0f) > 1e-5f) {
          const float inv_ratio = 1.0f / ratio;
          const float ratio2 = ratio * ratio;
          for (int ti = bs.tri_offset; ti < bs.tri_offset + bs.tri_count; ++ti) {
            ClothTriangle &tr = state->cloth_tris[ti];
            tr.dm_inv00 *= inv_ratio;
            tr.dm_inv01 *= inv_ratio;
            tr.dm_inv10 *= inv_ratio;
            tr.dm_inv11 *= inv_ratio;
            tr.rest_area *= ratio2;
          }
          state->gpu_dirty_tris = true;
        }
        prop_edges_dirty = true;
      }
      if (po.set_stretch_stiffness) {
        const float ks = std::max(po.stretch_stiffness, 0.0f);
        bs.stretch_stiffness = ks;
        for (XpbdEdgeConstraint &e : state->xpbd_edges) {
          if (e.body_index == bi) {
            e.stiffness = ks;
          }
        }
        const float E_mod = std::clamp(ks, 1.0f, 6000.0f);
        const float nu = 0.25f;
        const float mu = std::min(E_mod / (2.0f * (1.0f + nu)), 4000.0f);
        const float lam = E_mod * nu / ((1.0f + nu) * (1.0f - 2.0f * nu));
        for (int ti = bs.tri_offset; ti < bs.tri_offset + bs.tri_count; ++ti) {
          state->cloth_tris[ti].mu = mu;
          state->cloth_tris[ti].lambda = lam;
        }
        state->gpu_dirty_tris = true;
        prop_edges_dirty = true;
      }
      if (po.set_bend_stiffness) {
        const float kb = std::max(po.bend_stiffness, 0.0f);
        bs.bend_stiffness = kb;
        for (XpbdBendConstraint &b : state->xpbd_bends) {
          if (b.body_index == bi) {
            b.stiffness = kb;
          }
        }
        for (DihedralHinge &hg : state->hinges) {
          if (hg.body_index == bi) {
            hg.stiffness = kb;
          }
        }
        state->gpu_dirty_hinges = true;
        prop_bends_dirty = true;
      }
      if (po.set_overpressure) {
        const float op = std::clamp(po.overpressure, 0.1f, 10.0f);
        for (BalloonCavity &bal : state->balloons) {
          if (bal.body_index == bi) {
            bal.overpressure = op;
            prop_balloons_dirty = true;
          }
        }
      }
      if (po.set_damping) {
        const float dm = std::clamp(po.damping, 0.0f, 1.0f);
        for (int vi = bs.vert_offset; vi < bs.vert_offset + bs.vert_count; ++vi) {
          state->damping[vi] = dm;
        }
        prop_damping_dirty = true;
      }
      if (po.set_compress_stiffness) {
        const float kc = std::max(po.compress_stiffness, 0.0f);
        bs.compress_stiffness = kc;
        const bool is_cloth = (bs.kind == DeformableBodyKind::Cloth);
        for (XpbdEdgeConstraint &e : state->xpbd_edges) {
          if (e.body_index == bi) {
            e.compress_stiffness = (is_cloth && (e.flags & (16 | 32)) != 0) ? 0.0f : kc;
          }
        }
        prop_edges_dirty = true;
      }
      if (po.set_friction) {
        const float fs = std::max(po.friction_static, 0.0f);
        const float fd = std::max(po.friction_dynamic, 0.0f);
        for (int vi = bs.vert_offset; vi < bs.vert_offset + bs.vert_count; ++vi) {
          state->friction_static[vi] = fs;
          state->friction_dynamic[vi] = fd;
        }
        for (int ti = bs.tri_offset; ti < bs.tri_offset + bs.tri_count; ++ti) {
          state->cloth_tris[ti].friction_static = fs;
          state->cloth_tris[ti].friction_dynamic = fd;
        }
        state->gpu_dirty_tris = true;
        prop_damping_dirty = true;
      }
      if (po.set_grain_cohesion) {
        const float gc = std::clamp(po.grain_cohesion, 0.0f, 1.0f);
        for (int vi = bs.vert_offset; vi < bs.vert_offset + bs.vert_count; ++vi) {
          state->cohesion[vi] = gc;
        }
        prop_damping_dirty = true;
      }
      if (po.set_tear_threshold) {
        bs.enable_tearing = true;
        bs.tear_threshold = std::max(po.tear_threshold, 1.01f);
        for (int ti = bs.tri_offset; ti < bs.tri_offset + bs.tri_count; ++ti) {
          state->cloth_tris[ti].tear_threshold = bs.tear_threshold;
        }
      }
      if (po.set_rest_blend && !po.rest_blend_geometry.is_empty()) {
        const float w = std::clamp(po.rest_blend_weight, 0.0f, 1.0f);
        const Mesh *tm = po.rest_blend_geometry.get_mesh();
        const Curves *tc = po.rest_blend_geometry.get_curves();
        Span<float3> tgt_pos;
        if (tm) {
          tgt_pos = tm->vert_positions();
        }
        else if (tc) {
          tgt_pos = tc->geometry.wrap().positions();
        }
        const bool use_closest_surface = (po.rest_blend_sample_mode == 1 && tm && tm->faces_num > 0);
        const bool can_blend = (w > 1e-6f) &&
                               (use_closest_surface ||
                                (!tgt_pos.is_empty() && int(tgt_pos.size()) >= bs.vert_count));
        if (can_blend) {
          if (use_closest_surface) {
            bke::BVHTreeFromMesh bvh = tm->bvh_corner_tris();
            const Span<int> t_cverts = tm->corner_verts();
            const Span<int3> t_ctris = tm->corner_tris();
            for (int local_i = 0; local_i < bs.vert_count; ++local_i) {
              const int vi = bs.vert_offset + local_i;
              BVHTreeNearest nearest = {};
              nearest.index = -1;
              nearest.dist_sq = 1e30f;
              if (BLI_bvhtree_find_nearest(
                      bvh.tree, state->pos[vi], &nearest, bvh.nearest_callback, &bvh) != -1 &&
                  nearest.index >= 0 && nearest.index < int(t_ctris.size()))
              {
                const int3 &ct = t_ctris[nearest.index];
                const float3 a = tgt_pos[t_cverts[ct[0]]];
                const float3 b = tgt_pos[t_cverts[ct[1]]];
                const float3 c = tgt_pos[t_cverts[ct[2]]];
                float3 bary(1.0f, 0.0f, 0.0f);
                const float3 cp = closest_point_on_triangle(state->pos[vi], a, b, c, bary);
                state->rest_pos[vi] = math::interpolate(state->rest_pos[vi], cp, w);
                if (po.rest_blend_positions && state->inv_mass[vi] > 0.0f) {
                  state->pos[vi] = math::interpolate(state->pos[vi], cp, w * 0.25f);
                }
              }
            }
          }
          else {
            for (int local_i = 0; local_i < bs.vert_count; ++local_i) {
              const int vi = bs.vert_offset + local_i;
              state->rest_pos[vi] = math::interpolate(state->rest_pos[vi], tgt_pos[local_i], w);
              if (po.rest_blend_positions && state->inv_mass[vi] > 0.0f) {
                state->pos[vi] = math::interpolate(state->pos[vi], tgt_pos[local_i], w * 0.25f);
              }
            }
          }
          if (po.rest_blend_edges) {
            for (XpbdEdgeConstraint &e : state->xpbd_edges) {
              if (e.body_index == bi && e.v0 >= 0 && e.v1 >= 0) {
                const float new_l = std::max(
                    math::distance(state->rest_pos[e.v0], state->rest_pos[e.v1]), 1e-6f);
                e.base_rest_length = new_l;
                e.rest_length = std::max(new_l * bs.rest_length_scale, 1e-6f);
              }
            }
            prop_edges_dirty = true;
          }
          if (po.rest_blend_bends) {
            for (XpbdBendConstraint &bc : state->xpbd_bends) {
              if (bc.body_index == bi) {
                const float3 &p0 = state->rest_pos[bc.v0];
                const float3 &p1 = state->rest_pos[bc.v1];
                const float3 &p2 = state->rest_pos[bc.v2];
                const float3 &p3 = state->rest_pos[bc.v3];
                const float3 e = p3 - p2;
                const float el = math::length(e);
                const float3 n1 = math::cross(e, p0 - p2);
                const float3 n2 = math::cross(p1 - p2, e);
                const float a1 = math::length(n1);
                const float a2 = math::length(n2);
                if (el > 1e-7f && a1 > 1e-7f && a2 > 1e-7f) {
                  const float3 u1 = n1 / a1;
                  const float3 u2 = n2 / a2;
                  const float cos_t = std::clamp(math::dot(u1, u2), -1.0f, 1.0f);
                  const float sin_t = math::dot(math::cross(u1, u2), e / el);
                  bc.rest_angle_rad = std::atan2(sin_t, cos_t);
                }
              }
            }
            for (DihedralHinge &hg : state->hinges) {
              if (hg.body_index == bi) {
                const float3 &p0 = state->rest_pos[hg.v[0]];
                const float3 &p1 = state->rest_pos[hg.v[1]];
                const float3 &p2 = state->rest_pos[hg.v[2]];
                const float3 &p3 = state->rest_pos[hg.v[3]];
                const float3 e = p1 - p0;
                const float el = math::length(e);
                const float3 n1 = math::cross(e, p2 - p0);
                const float3 n2 = math::cross(p3 - p0, e);
                const float a1 = math::length(n1);
                const float a2 = math::length(n2);
                if (el > 1e-7f && a1 > 1e-7f && a2 > 1e-7f) {
                  const float3 u1 = n1 / a1;
                  const float3 u2 = n2 / a2;
                  const float cos_t = std::clamp(math::dot(u1, u2), -1.0f, 1.0f);
                  const float sin_t = math::dot(math::cross(u1, u2), e / el);
                  hg.rest_angle = std::atan2(sin_t, cos_t);
                }
              }
            }
            state->gpu_dirty_hinges = true;
            prop_bends_dirty = true;
          }
          if (po.rest_blend_positions) {
            state->gpu_dirty_topology = true;
          }
        }
      }
    }
    }
      /* Vellum Pack Constraints Edge-Geometry Sync:
       *   - Deleted edges (missing vellum_cid) immediately release those constraints!
       *   - Modified Edge attrs (stiffness/damping/restlength/breakthreshold) update live on GPU!
       *   - Newly joined edges (vellum_cid < 0 or missing) snap endpoints to nearest live particles
       *     and create brand-new constraints without needing any manual vertex IDs! */
      if (po.has_constraints_override) {
        const int orig_cnum = int(state->constraints.size());
        const int orig_snum = int(state->xpbd_edges.size());
        const int orig_bnum = int(state->xpbd_bends.size());
        Array<uint8_t> kept_cids(orig_cnum, 0);
        Array<uint8_t> kept_sids(bilateral_only_override ? 0 : orig_snum, 0);
        Array<uint8_t> kept_bids(bilateral_only_override ? 0 : orig_bnum, 0);
        bool added_new_edges = false;
        if (const Mesh *cm = po.constraints_geometry.get_mesh()) {
          const Span<float3> cpos = cm->vert_positions();
          const Span<int2> cedges = cm->edges();
          const bke::AttributeAccessor cattrs = cm->attributes();
          const auto cid_attr = cattrs.lookup<int>("vellum_cid", bke::AttrDomain::Edge);
          const auto stiff_attr = cattrs.lookup<float>("stiffness", bke::AttrDomain::Edge);
          const auto damp_attr = cattrs.lookup<float>("damping", bke::AttrDomain::Edge);
          const auto restl_attr = cattrs.lookup<float>("restlength", bke::AttrDomain::Edge);
          const auto brk_attr = cattrs.lookup<float>("breakthreshold", bke::AttrDomain::Edge);
          const auto kind_attr = cattrs.lookup<int>("constraint_kind", bke::AttrDomain::Edge);
          const auto ctype_attr = cattrs.lookup<MStringProperty>("constraint_type",
                                                                 bke::AttrDomain::Edge);
          const auto cname_attr = cattrs.lookup<MStringProperty>("constraint_name",
                                                                 bke::AttrDomain::Edge);
          const auto vid_attr = cattrs.lookup<int>("vellum_vert_id", bke::AttrDomain::Point);
          const VArraySpan<int> cids = cid_attr ? VArraySpan<int>(cid_attr.varray) :
                                                  VArraySpan<int>();
          const VArraySpan<float> stiffs = stiff_attr ? VArraySpan<float>(stiff_attr.varray) :
                                                        VArraySpan<float>();
          const VArraySpan<float> damps = damp_attr ? VArraySpan<float>(damp_attr.varray) :
                                                      VArraySpan<float>();
          const VArraySpan<float> restls = restl_attr ? VArraySpan<float>(restl_attr.varray) :
                                                        VArraySpan<float>();
          const VArraySpan<float> brks = brk_attr ? VArraySpan<float>(brk_attr.varray) :
                                                    VArraySpan<float>();
          const VArraySpan<int> kinds = kind_attr ? VArraySpan<int>(kind_attr.varray) :
                                                    VArraySpan<int>();
          const VArraySpan<MStringProperty> ctypes =
              ctype_attr ? VArraySpan<MStringProperty>(ctype_attr.varray) :
                           VArraySpan<MStringProperty>();
          const VArraySpan<MStringProperty> cnames =
              cname_attr ? VArraySpan<MStringProperty>(cname_attr.varray) :
                           VArraySpan<MStringProperty>();
          const VArraySpan<int> vids = vid_attr ? VArraySpan<int>(vid_attr.varray) :
                                                  VArraySpan<int>();

          /* Lazily populate active vertex pairs ONLY when a newly joined edge arrives. */
          Set<uint64_t> active_pairs;
          bool active_pairs_built = false;
          auto ensure_active_pairs = [&]() {
            if (active_pairs_built) {
              return;
            }
            active_pairs_built = true;
            active_pairs.reserve(orig_cnum);
            for (const int ci : IndexRange(orig_cnum)) {
              const BilateralConstraint &bc = state->constraints[ci];
              if (!bc.user_disabled && !bc.broken && bc.v0 >= 0 && bc.v1 >= 0) {
                const uint32_t lo = uint32_t(std::min(bc.v0, bc.v1));
                const uint32_t hi = uint32_t(std::max(bc.v0, bc.v1));
                active_pairs.add((uint64_t(lo) << 32) | uint64_t(hi));
              }
            }
          };

          /* Lazy exact 3D spatial hash for O(1) nearest-particle lookup on new custom edges. */
          struct CellKey3 {
            int32_t x, y, z;
            bool operator==(const CellKey3 &o) const = default;
            uint64_t hash() const
            {
              return (uint64_t(uint32_t(x)) * 73856093ULL) ^
                     (uint64_t(uint32_t(y)) * 19349663ULL) ^
                     (uint64_t(uint32_t(z)) * 83492791ULL);
            }
          };
          Map<CellKey3, Vector<int, 8>> pos_hash;
          bool pos_hash_built = false;
          const float hash_cell = std::max(state->avg_tri_edge_len * 2.0f, 0.04f);
          const float inv_hash_cell = 1.0f / hash_cell;
          const float hash_cell2 = hash_cell * hash_cell;
          auto ensure_pos_hash = [&]() {
            if (pos_hash_built) {
              return;
            }
            pos_hash_built = true;
            pos_hash.reserve(state->pos.size());
            for (const int vi : IndexRange(state->pos.size())) {
              const float3 &p = state->pos[vi];
              const CellKey3 ck{int32_t(std::floor(p.x * inv_hash_cell)),
                                int32_t(std::floor(p.y * inv_hash_cell)),
                                int32_t(std::floor(p.z * inv_hash_cell))};
              pos_hash.lookup_or_add_default(ck).append(vi);
            }
          };

          auto find_nearest_particle = [&](const float3 &p, const int excl) -> int {
            if (int(state->pos.size()) >= 128) {
              ensure_pos_hash();
              const int32_t cx = int32_t(std::floor(p.x * inv_hash_cell));
              const int32_t cy = int32_t(std::floor(p.y * inv_hash_cell));
              const int32_t cz = int32_t(std::floor(p.z * inv_hash_cell));
              int best = -1;
              float best_d2 = 1e30f;
              for (int32_t dz = -1; dz <= 1; ++dz) {
                for (int32_t dy = -1; dy <= 1; ++dy) {
                  for (int32_t dx = -1; dx <= 1; ++dx) {
                    if (const auto *bucket = pos_hash.lookup_ptr(CellKey3{cx + dx, cy + dy, cz + dz}))
                    {
                      for (const int vi : *bucket) {
                        if (vi == excl) {
                          continue;
                        }
                        const float d2 = math::distance_squared(p, state->pos[vi]);
                        if (d2 < best_d2 || (d2 == best_d2 && (best < 0 || vi < best))) {
                          best_d2 = d2;
                          best = vi;
                        }
                      }
                    }
                  }
                }
              }
              if (best >= 0 && best_d2 <= hash_cell2) {
                return best;
              }
            }
            int best = -1;
            float best_d2 = 1e30f;
            for (const int vi : IndexRange(state->pos.size())) {
              if (vi == excl) {
                continue;
              }
              const float d2 = math::distance_squared(p, state->pos[vi]);
              if (d2 < best_d2) {
                best_d2 = d2;
                best = vi;
              }
            }
            return best;
          };

          auto resolve_endpoint = [&](const int mesh_vi, const int excl) -> int {
            if (mesh_vi >= 0 && mesh_vi < int(vids.size())) {
              const int gv = vids[mesh_vi];
              if (gv >= 0 && gv < int(state->pos.size()) && gv != excl &&
                  math::distance_squared(cpos[mesh_vi], state->pos[gv]) < 1e-4f)
              {
                return gv;
              }
            }
            return find_nearest_particle(cpos[mesh_vi], excl);
          };

          /* Collect newly joined custom edges first so we can sort them canonically by (v0, v1)
           * for 100% bit-exact determinism even if upstream Wrangle/GN emitted edges in parallel! */
          Vector<BilateralConstraint> pending_new_cons;
          constexpr int kCidDomainShift = 28;
          constexpr int kCidIndexMask = (1 << kCidDomainShift) - 1;
          const int num_cedges = int(cedges.size());

          auto process_bilateral_or_new_edge = [&](const int ei) {
            const int cid_raw = (ei < int(cids.size())) ? cids[ei] : 0;
            const int cid_domain = (cid_raw > 0) ? (cid_raw >> kCidDomainShift) : -1;
            const int cid = (cid_raw > 0) ? ((cid_raw & kCidIndexMask) - 1) : -1;
            if (cid_domain == 0 && cid >= 0 && cid < orig_cnum) {
              kept_cids[cid] = 1;
              BilateralConstraint &bc = state->constraints[cid];
              const StringRef ctype_str = (ei < int(ctypes.size()) && ctypes[ei].s_len > 0) ?
                                              StringRef(ctypes[ei].s, size_t(ctypes[ei].s_len)) :
                                              StringRef();
              if (!ctype_str.is_empty()) {
                if (const auto parsed = parse_vellum_constraint_type(ctype_str)) {
                  if (bc.kind != *parsed) {
                    bc.kind = *parsed;
                    state->gpu_dirty_constraints = true;
                    state->constraints_cache_dirty = true;
                  }
                }
              }
              if (ei < int(stiffs.size()) && std::abs(bc.stiffness - stiffs[ei]) > 1e-6f) {
                bc.stiffness = std::max(stiffs[ei], 0.0f);
                bc.penalty = bc.stiffness;
                state->gpu_dirty_constraints = true;
                state->constraints_cache_dirty = true;
              }
              if (ei < int(damps.size()) && std::abs(bc.damping - damps[ei]) > 1e-6f) {
                bc.damping = std::max(damps[ei], 0.0f);
                state->gpu_dirty_constraints = true;
                state->constraints_cache_dirty = true;
              }
              if (ei < int(restls.size()) && std::abs(bc.rest_length - restls[ei]) > 1e-6f) {
                bc.rest_length = std::max(restls[ei], 0.0f);
                state->gpu_dirty_constraints = true;
                state->constraints_cache_dirty = true;
              }
              if (ei < int(brks.size()) && std::abs(bc.break_threshold - brks[ei]) > 1e-6f) {
                bc.break_threshold = std::max(brks[ei], 0.0f);
                bc.breakable = (bc.break_threshold > 0.0f);
                state->gpu_dirty_constraints = true;
                state->constraints_cache_dirty = true;
              }
            }
            else if (cid_domain != 1 && cid_domain != 2 && !state->pos.is_empty()) {
              /* Newly joined custom edge: bind by vellum_vert_id if present, else nearest live particle! */
              ensure_active_pairs();
              const int2 e = cedges[ei];
              const int v0 = resolve_endpoint(e[0], -1);
              const int v1 = resolve_endpoint(e[1], v0);
              if (v0 >= 0 && v1 >= 0 && v0 != v1) {
                const uint32_t lo = uint32_t(std::min(v0, v1));
                const uint32_t hi = uint32_t(std::max(v0, v1));
                const uint64_t pk = (uint64_t(lo) << 32) | uint64_t(hi);
                if (active_pairs.contains(pk)) {
                  return;
                }
                active_pairs.add(pk);
                BilateralConstraint bc;
                DeformableConstraintKind kind = DeformableConstraintKind::Stitch;
                if (ei < int(ctypes.size()) && ctypes[ei].s_len > 0) {
                  if (const auto parsed = parse_vellum_constraint_type(
                          StringRef(ctypes[ei].s, size_t(ctypes[ei].s_len))))
                  {
                    kind = *parsed;
                  }
                }
                else if (ei < int(kinds.size()) && kinds[ei] > 0) {
                  kind = DeformableConstraintKind(std::clamp(kinds[ei], 0, 6));
                }
                bc.kind = kind;
                bc.v0 = v0;
                bc.v1 = v1;
                bc.rest_length = (ei < int(restls.size()) && restls[ei] >= 0.0f) ?
                                     restls[ei] :
                                     math::distance(state->pos[v0], state->pos[v1]);
                bc.stiffness = (ei < int(stiffs.size()) && stiffs[ei] > 0.0f) ? stiffs[ei] : 1e8f;
                bc.penalty = bc.stiffness;
                bc.damping = (ei < int(damps.size()) && damps[ei] >= 0.0f) ? damps[ei] : 0.01f;
                bc.break_threshold = (ei < int(brks.size()) && brks[ei] > 0.0f) ? brks[ei] : 0.0f;
                bc.breakable = (bc.break_threshold > 0.0f);
                if (ei < int(cnames.size()) && cnames[ei].s_len > 0) {
                  bc.constraint_name.assign(cnames[ei].s, size_t(cnames[ei].s_len));
                }
                pending_new_cons.append(std::move(bc));
                added_new_edges = true;
              }
            }
          };

          if (bilateral_only_override) {
            for (const int ei : IndexRange(num_cedges)) {
              process_bilateral_or_new_edge(ei);
            }
          }
          else if (num_cedges >= 1024) {
            /* Parallel structural stretch/bend scan; mark non-structural edges for ordered pass. */
            Array<uint8_t> non_struct_edge(num_cedges, 0);
            std::atomic<bool> par_edges_dirty{false};
            std::atomic<bool> par_bends_dirty{false};
            std::atomic<bool> any_non_struct{false};
            threading::parallel_for(IndexRange(num_cedges), 1024, [&](const IndexRange r) {
              bool l_ed = false, l_bd = false, l_ns = false;
              for (const int ei : r) {
                const int cid_raw = (ei < int(cids.size())) ? cids[ei] : 0;
                const int cid_domain = (cid_raw > 0) ? (cid_raw >> kCidDomainShift) : -1;
                const int cid = (cid_raw > 0) ? ((cid_raw & kCidIndexMask) - 1) : -1;
                if (cid_domain == 1 && cid >= 0 && cid < orig_snum) {
                  kept_sids[cid] = 1;
                  XpbdEdgeConstraint &se = state->xpbd_edges[cid];
                  if (ei < int(stiffs.size()) && std::abs(se.stiffness - stiffs[ei]) > 1e-6f) {
                    se.stiffness = std::max(stiffs[ei], 0.0f);
                    l_ed = true;
                  }
                  if (ei < int(damps.size()) && std::abs(se.damping_ratio - damps[ei]) > 1e-6f) {
                    se.damping_ratio = std::max(damps[ei], 0.0f);
                    l_ed = true;
                  }
                  if (ei < int(restls.size()) && std::abs(se.rest_length - restls[ei]) > 1e-6f) {
                    se.rest_length = std::max(restls[ei], 1e-6f);
                    l_ed = true;
                  }
                  if (ei < int(brks.size()) && std::abs(se.break_threshold - brks[ei]) > 1e-6f) {
                    se.break_threshold = std::max(brks[ei], 0.0f);
                    l_ed = true;
                  }
                }
                else if (cid_domain == 2 && cid >= 0 && cid < orig_bnum) {
                  kept_bids[cid] = 1;
                  XpbdBendConstraint &sb = state->xpbd_bends[cid];
                  if (ei < int(stiffs.size()) && std::abs(sb.stiffness - stiffs[ei]) > 1e-6f) {
                    sb.stiffness = std::max(stiffs[ei], 0.0f);
                    l_bd = true;
                  }
                  if (ei < int(damps.size()) && std::abs(sb.damping_ratio - damps[ei]) > 1e-6f) {
                    sb.damping_ratio = std::max(damps[ei], 0.0f);
                    l_bd = true;
                  }
                  if (ei < int(restls.size()) && std::abs(sb.rest_angle_rad - restls[ei]) > 1e-6f) {
                    sb.rest_angle_rad = restls[ei];
                    l_bd = true;
                  }
                }
                else {
                  non_struct_edge[ei] = 1;
                  l_ns = true;
                }
              }
              if (l_ed) {
                par_edges_dirty.store(true, std::memory_order_relaxed);
              }
              if (l_bd) {
                par_bends_dirty.store(true, std::memory_order_relaxed);
              }
              if (l_ns) {
                any_non_struct.store(true, std::memory_order_relaxed);
              }
            });
            if (par_edges_dirty.load(std::memory_order_relaxed)) {
              prop_edges_dirty = true;
              state->constraints_cache_dirty = true;
              pc.structural_cons_cache.valid = false;
            }
            if (par_bends_dirty.load(std::memory_order_relaxed)) {
              prop_bends_dirty = true;
              state->constraints_cache_dirty = true;
              pc.structural_cons_cache.valid = false;
            }
            if (any_non_struct.load(std::memory_order_relaxed)) {
              for (const int ei : IndexRange(num_cedges)) {
                if (non_struct_edge[ei]) {
                  process_bilateral_or_new_edge(ei);
                }
              }
            }
          }
          else {
            for (const int ei : IndexRange(num_cedges)) {
              const int cid_raw = (ei < int(cids.size())) ? cids[ei] : 0;
              const int cid_domain = (cid_raw > 0) ? (cid_raw >> kCidDomainShift) : -1;
              const int cid = (cid_raw > 0) ? ((cid_raw & kCidIndexMask) - 1) : -1;
              if (cid_domain == 1 && cid >= 0 && cid < orig_snum) {
                kept_sids[cid] = 1;
                XpbdEdgeConstraint &se = state->xpbd_edges[cid];
                if (ei < int(stiffs.size()) && std::abs(se.stiffness - stiffs[ei]) > 1e-6f) {
                  se.stiffness = std::max(stiffs[ei], 0.0f);
                  prop_edges_dirty = true;
                  state->constraints_cache_dirty = true;
                  pc.structural_cons_cache.valid = false;
                }
                if (ei < int(damps.size()) && std::abs(se.damping_ratio - damps[ei]) > 1e-6f) {
                  se.damping_ratio = std::max(damps[ei], 0.0f);
                  prop_edges_dirty = true;
                  state->constraints_cache_dirty = true;
                  pc.structural_cons_cache.valid = false;
                }
                if (ei < int(restls.size()) && std::abs(se.rest_length - restls[ei]) > 1e-6f) {
                  se.rest_length = std::max(restls[ei], 1e-6f);
                  prop_edges_dirty = true;
                  state->constraints_cache_dirty = true;
                  pc.structural_cons_cache.valid = false;
                }
                if (ei < int(brks.size()) && std::abs(se.break_threshold - brks[ei]) > 1e-6f) {
                  se.break_threshold = std::max(brks[ei], 0.0f);
                  prop_edges_dirty = true;
                  state->constraints_cache_dirty = true;
                  pc.structural_cons_cache.valid = false;
                }
              }
              else if (cid_domain == 2 && cid >= 0 && cid < orig_bnum) {
                kept_bids[cid] = 1;
                XpbdBendConstraint &sb = state->xpbd_bends[cid];
                if (ei < int(stiffs.size()) && std::abs(sb.stiffness - stiffs[ei]) > 1e-6f) {
                  sb.stiffness = std::max(stiffs[ei], 0.0f);
                  prop_bends_dirty = true;
                  state->constraints_cache_dirty = true;
                  pc.structural_cons_cache.valid = false;
                }
                if (ei < int(damps.size()) && std::abs(sb.damping_ratio - damps[ei]) > 1e-6f) {
                  sb.damping_ratio = std::max(damps[ei], 0.0f);
                  prop_bends_dirty = true;
                  state->constraints_cache_dirty = true;
                  pc.structural_cons_cache.valid = false;
                }
                if (ei < int(restls.size()) && std::abs(sb.rest_angle_rad - restls[ei]) > 1e-6f) {
                  sb.rest_angle_rad = restls[ei];
                  prop_bends_dirty = true;
                  state->constraints_cache_dirty = true;
                  pc.structural_cons_cache.valid = false;
                }
              }
              else {
                process_bilateral_or_new_edge(ei);
              }
            }
          }
          if (!pending_new_cons.is_empty()) {
            std::sort(pending_new_cons.begin(),
                      pending_new_cons.end(),
                      [](const BilateralConstraint &a, const BilateralConstraint &b) {
                        const int alo = std::min(a.v0, a.v1), ahi = std::max(a.v0, a.v1);
                        const int blo = std::min(b.v0, b.v1), bhi = std::max(b.v0, b.v1);
                        if (alo != blo) {
                          return alo < blo;
                        }
                        if (ahi != bhi) {
                          return ahi < bhi;
                        }
                        return int(a.kind) < int(b.kind);
                      });
            for (BilateralConstraint &bc : pending_new_cons) {
              state->constraints.append(std::move(bc));
            }
          }
        }
        /* Disable any pre-existing constraint whose edge was deleted via Delete Geometry
         * (only after Frame 1 init, since Frame 1 Simulation Input has no unpacked Constraints yet). */
        if (!did_reset) {
          for (int ci = 0; ci < orig_cnum; ++ci) {
            BilateralConstraint &bc = state->constraints[ci];
            if (!bc.user_disabled && !bc.broken && kept_cids[ci] == 0) {
              bc.user_disabled = true;
              state->gpu_dirty_constraints = true;
              state->constraints_cache_dirty = true;
            }
          }
          if (!bilateral_only_override) {
            std::atomic<bool> del_edges{false};
            threading::parallel_for(IndexRange(orig_snum), 2048, [&](const IndexRange r) {
              bool local_d = false;
              for (const int si : r) {
                XpbdEdgeConstraint &se = state->xpbd_edges[si];
                if ((se.flags & 1) == 0 && kept_sids[si] == 0) {
                  se.flags |= 1;
                  local_d = true;
                }
              }
              if (local_d) {
                del_edges.store(true, std::memory_order_relaxed);
              }
            });
            if (del_edges.load(std::memory_order_relaxed)) {
              prop_edges_dirty = true;
              state->constraints_cache_dirty = true;
              pc.structural_cons_cache.valid = false;
            }
            std::atomic<bool> del_bends{false};
            threading::parallel_for(IndexRange(orig_bnum), 2048, [&](const IndexRange r) {
              bool local_d = false;
              for (const int bi : r) {
                XpbdBendConstraint &sb = state->xpbd_bends[bi];
                if (sb.active != 0 && kept_bids[bi] == 0) {
                  sb.active = 0;
                  local_d = true;
                }
              }
              if (local_d) {
                del_bends.store(true, std::memory_order_relaxed);
              }
            });
            if (del_bends.load(std::memory_order_relaxed)) {
              prop_bends_dirty = true;
              state->constraints_cache_dirty = true;
              pc.structural_cons_cache.valid = false;
            }
          }
        }
        if (added_new_edges) {
          state->constraints_cache_dirty = true;
          const int n = int(state->pos.size());
          state->xpbd_cons_color_indices.reinitialize(state->constraints.size());
          for (int i = 0; i < int(state->constraints.size()); ++i) {
            state->xpbd_cons_color_indices[i] = i;
          }
          color_and_sort_xpbd_constraints(
              n, state->inv_mass, state->xpbd_cons_color_indices, state->xpbd_cons_color_offsets,
              [&](const int ci, int vs[4]) {
                vs[0] = state->constraints[ci].v0;
                if (state->constraints[ci].v1 >= 0) {
                  vs[1] = state->constraints[ci].v1;
                  return 2;
                }
                return 1;
              });
          rebuild_cons_csr(*state);
          state->gpu_dirty_constraints = true;
        }
      }
  }

  if (state->gpu_init_collider_sides && !state->pos.is_empty() &&
      settings.device == DeformableDeviceMode::CPU)
  {
    init_host_collider_sides(*state, pc.colliders);
    state->gpu_init_collider_sides = false;
  }

  float last_cuda_kern_ms = 0.0f;
  float last_cuda_d2h_ms = 0.0f;
  float tear_ms = 0.0f;
  bool nedo_step_succeeded = false;
  if (delta_time > 1e-6f && !state->pos.is_empty()) {
    if (settings.engine == DeformableEngineMode::IPC_EXACT) {
      Vector<ColliderTriangle> ipc_cols;
      extract_collider_triangles_for_ipc(colliders, ipc_cols);
      step_deformable_ipc(*state, delta_time, settings, ipc_cols, forces, result.stats);
    }
    else if (settings.engine == DeformableEngineMode::NEDO) {
      cuda::DeformableCudaParams cp;
      cp.engine_mode = 3;
      cp.delta_time = delta_time;
      cp.sim_time = sim_time;
      cp.substeps = settings.substeps;
      cp.iterations = settings.nedo_iterations;
      cp.nedo_iterations = settings.nedo_iterations;
      cp.second_order_integration = (settings.second_order_integration &&
                                     state->balloons.is_empty() &&
                                     state->grain_indices.is_empty()) ?
                                        1 :
                                        0;
      cp.substep_counter_start = state->xpbd_substep_counter;
      cp.max_acceleration = settings.max_acceleration;
      cp.smoothing_iterations = settings.smoothing_iterations;
      cp.collision_passes = settings.collision_passes;
      cp.post_collision_passes = settings.post_collision_passes;
      cp.nedo_enable_dat = settings.nedo_enable_dat ? 1 : 0;
      cp.nedo_enforce_min_rate = 0;
      cp.nedo_query_radius = settings.nedo_query_radius;
      cp.nedo_dat_gamma = 0.85f;
      cp.air_resistance = settings.air_resistance;
      cp.static_threshold = settings.static_threshold;
      cp.dynamic_scale = settings.dynamic_scale;
      cp.global_damping = settings.global_damping;
      cp.max_velocity = settings.max_velocity;
      cp.enable_self_collision = settings.enable_self_collision ? 1 : 0;
      cp.layer_shock = settings.layer_shock;
      cp.contact_stiffness = settings.contact_stiffness;
      cp.collision_margin = settings.collision_margin;
      cp.ground_plane = settings.ground_plane ? 1 : 0;
      cp.ground_height = settings.ground_height;
      cp.ground_friction = settings.ground_friction;

      cp.gravity = {0.0f, 0.0f, 0.0f};
      cp.wind_velocity = {0.0f, 0.0f, 0.0f};
      cp.air_drag = 0.0f;
      cp.air_lift = 0.0f;
      cp.turbulence_strength = 0.0f;
      cp.turbulence_scale = 2.0f;
      cp.turbulence_speed = 1.0f;
      cp.custom_force = {0.0f, 0.0f, 0.0f};
      cp.cloth_density = 500.0f;
      for (const BodySlice &bd : state->bodies) {
        if (bd.kind == DeformableBodyKind::Cloth || bd.kind == DeformableBodyKind::Balloon) {
          cp.cloth_density = std::max(bd.density, 1e-3f);
          break;
        }
      }
      Vector<cuda::DeformableCudaForce> fields;
      for (const DeformableForceDesc &f : forces) {
        if (!f.enable) {
          continue;
        }
        const bool global = f.body_tag.empty();
        if (global && f.kind == DeformableForceKind::GravityWind) {
          cp.gravity = to_cvec3(
              float3(cp.gravity.x, cp.gravity.y, cp.gravity.z) + f.gravity);
          cp.wind_velocity =
              to_cvec3(float3(cp.wind_velocity.x, cp.wind_velocity.y,
                              cp.wind_velocity.z) +
                       f.wind_velocity);
          cp.air_drag += f.air_drag;
          cp.air_lift += f.air_lift;
          continue;
        }
        if (global && f.kind == DeformableForceKind::Turbulence) {
          cp.turbulence_strength += f.turbulence_strength;
          cp.turbulence_scale = f.turbulence_scale;
          cp.turbulence_speed = f.turbulence_speed;
          continue;
        }
        if (global && f.kind == DeformableForceKind::CustomField) {
          cp.custom_force = to_cvec3(
              float3(cp.custom_force.x, cp.custom_force.y, cp.custom_force.z) + f.custom_force);
          continue;
        }
        auto add_field = [&](int body) {
          cuda::DeformableCudaForce field;
          field.kind = int(f.kind);
          field.body_id_filter = body;
          field.vec = to_cvec3(f.custom_force);
          field.center = to_cvec3(f.center);
          field.axis = to_cvec3(f.axis);
          field.strength = f.strength;
          field.pull_strength = f.pull_strength;
          field.falloff_radius = f.falloff_radius;
          field.scale = f.turbulence_scale;
          field.speed = f.turbulence_speed;
          if (f.kind == DeformableForceKind::Turbulence) {
            field.strength = f.turbulence_strength;
          }
          if (f.kind == DeformableForceKind::GravityWind) {
            if (math::length_squared(f.gravity) > 0.0f) {
              field.vec = to_cvec3(f.gravity);
              fields.append(field);
            }
            if (math::length_squared(f.wind_velocity) == 0.0f &&
                f.air_drag == 0.0f && f.air_lift == 0.0f)
              return;
            field.kind = 6; /* Local wind and drag/lift. */
            field.strength = f.air_drag;
            field.pull_strength = f.air_lift;
            field.vec = to_cvec3(f.wind_velocity);
          }
          fields.append(field);
        };
        if (global)
          add_field(-1);
        else {
          Vector<int> matched;
          for (const int i : state->bodies.index_range()) {
            if (match_tag_pattern(f.body_tag, state->bodies[i].tag))
              matched.append(i);
          }
          if (f.kind == DeformableForceKind::GravityWind && !matched.is_empty() &&
              int(matched.size()) == int(state->bodies.size()))
          {
            cp.gravity = to_cvec3(
                float3(cp.gravity.x, cp.gravity.y, cp.gravity.z) + f.gravity);
            cp.wind_velocity =
                to_cvec3(float3(cp.wind_velocity.x, cp.wind_velocity.y,
                                cp.wind_velocity.z) +
                         f.wind_velocity);
            cp.air_drag += f.air_drag;
            cp.air_lift += f.air_lift;
          }
          else {
            for (const int i : matched) {
              add_field(i);
            }
          }
        }
      }

      if (state->gpu_dirty_topology) {
        pack_cuda_topology(*state, pc);
      }
      else {
        if (state->gpu_dirty_tris) {
          pc.tris.reinitialize(state->cloth_tris.size());
          for (const int i : IndexRange(state->cloth_tris.size())) {
            const ClothTriangle &t = state->cloth_tris[i];
            pc.tris[i] = {t.v[0],
                          t.v[1],
                          t.v[2],
                          t.body_index,
                          t.dm_inv00,
                          t.dm_inv01,
                          t.dm_inv10,
                          t.dm_inv11,
                          t.rest_area,
                          t.mu,
                          t.lambda,
                          t.tear_threshold,
                          t.thickness,
                          t.friction_static,
                          t.friction_dynamic,
                          (t.torn ? 1 : 0) | (t.collision_only ? 2 : 0) | (int(t.quad_part) << 2)};
          }
        }
        if (state->gpu_dirty_tris || prop_edges_dirty) {
          pc.xpbd_edges.reinitialize(state->xpbd_edges.size());
          for (const int i : IndexRange(state->xpbd_edges.size())) {
            const XpbdEdgeConstraint &e = state->xpbd_edges[i];
            pc.xpbd_edges[i] = {e.v0,
                                e.v1,
                                e.rest_length,
                                e.stiffness,
                                e.compress_stiffness,
                                e.damping_ratio,
                                e.break_threshold,
                                e.flags};
          }
        }
        if (state->gpu_dirty_hinges || prop_bends_dirty) {
          float max_hk = 0.0f;
          pc.hinges.reinitialize(state->hinges.size());
          for (const int i : IndexRange(state->hinges.size())) {
            const DihedralHinge &hg = state->hinges[i];
            pc.hinges[i] = {hg.v[0],
                            hg.v[1],
                            hg.v[2],
                            hg.v[3],
                            hg.rest_angle,
                            hg.rest_edge_len,
                            hg.rest_area,
                            hg.stiffness,
                            hg.damping,
                            hg.active ? 1 : 0};
            if (hg.active) {
              max_hk = std::max(max_hk, hg.stiffness);
            }
          }
          float max_bk = 0.0f;
          pc.xpbd_bends.reinitialize(state->xpbd_bends.size());
          for (const int i : IndexRange(state->xpbd_bends.size())) {
            const XpbdBendConstraint &b = state->xpbd_bends[i];
            pc.xpbd_bends[i] = {b.v0,
                                b.v1,
                                b.v2,
                                b.v3,
                                b.rest_angle_rad,
                                b.stiffness,
                                b.damping_ratio,
                                b.active};
            if (b.active) {
              max_bk = std::max(max_bk, b.stiffness);
            }
          }
          pc.max_hinge_stiffness = max_hk;
          pc.max_xpbd_bend_stiffness = max_bk;
          pc.max_bend_stiffness_dirty = false;
        }
        if (prop_balloons_dirty) {
          pc.balloons.reinitialize(state->balloons.size());
          for (const int i : IndexRange(state->balloons.size())) {
            const BalloonCavity &bal = state->balloons[i];
            pc.balloons[i] = {bal.vert_offset,
                              bal.vert_count,
                              bal.tri_offset,
                              bal.tri_count,
                              bal.rest_volume,
                              bal.overpressure,
                              bal.stiffness,
                              bal.damping_ratio};
          }
        }
      }
      if (state->gpu_dirty_topology || state->gpu_dirty_constraints) {
        pack_cuda_constraints(*state, pc);
      }
      else if (constraint_targets_dirty) {
        pc.cons_targets_prev.reinitialize(state->constraints.size());
        pc.cons_targets_curr.reinitialize(state->constraints.size());
        pc.cons_targets_normal.reinitialize(state->constraints.size());
        for (const int i : IndexRange(state->constraints.size())) {
          pc.cons_targets_prev[i] = to_cvec3(state->constraints[i].prev_target_pos);
          pc.cons_targets_curr[i] = to_cvec3(state->constraints[i].target_pos);
          pc.cons_targets_normal[i] = to_cvec3(state->constraints[i].target_normal);
        }
      }

      cuda::DeformableCudaHostView view;
      view.extra_forces = fields.data();
      view.num_extra_forces = int(fields.size());
      view.body_id = state->body_id.data();
      view.num_verts = int32_t(state->pos.size());
      view.pos = reinterpret_cast<cuda::DeformableCudaVec3 *>(state->pos.data());
      view.prev_pos = reinterpret_cast<cuda::DeformableCudaVec3 *>(state->prev_pos.data());
      view.rest_pos = reinterpret_cast<const cuda::DeformableCudaVec3 *>(state->rest_pos.data());
      view.vel = reinterpret_cast<cuda::DeformableCudaVec3 *>(state->vel.data());
      view.prev_vel = reinterpret_cast<cuda::DeformableCudaVec3 *>(state->prev_vel.data());
      view.inv_mass = state->inv_mass.data();
      view.radius = state->radius.data();
      view.rest_edge_len = state->rest_edge_len.data();
      view.damping = state->damping.data();
      view.damping_dirty = prop_damping_dirty;
      view.state_dirty = state->gpu_dirty_state;
      view.friction_static = state->friction_static.data();
      view.friction_dynamic = state->friction_dynamic.data();
      view.cohesion = state->cohesion.data();
      view.grain_kr = state->grain_kr.data();
      view.grain_wr = state->grain_wr.data();
      view.grain_ka = state->grain_ka.data();
      view.grain_shock_scale = state->grain_shock_scale.data();
      view.self_collide_flag = state->self_collide_flag.data();
      view.is_grain_flag = state->is_grain_flag.data();
      view.island_id = state->island_id.data();
      view.num_islands = pc.num_islands;
      view.collision_group = state->collision_group.data();
      view.collider_inside_mask = state->collider_inside_mask.data();
      bool any_plast_or_tear = false;
      for (const BodySlice &bs : state->bodies) {
        any_plast_or_tear |= (bs.enable_plasticity || bs.enable_tearing);
      }
      view.stress = state->stress.data();
      view.strain = state->strain.data();
      view.need_strain_stress = any_plast_or_tear;

      view.num_grains = int32_t(state->grain_indices.size());
      view.grain_indices = state->grain_indices.data();
      view.num_surface_verts = int32_t(state->surface_indices.size());
      view.surface_indices = state->surface_indices.data();
      view.max_grain_radius = state->max_grain_radius;
      view.max_surface_radius = state->max_surface_radius;
      view.grain_cell_size = std::max(
          (state->has_grain_cohesion ? 1.35f : 1.05f) *
              (2.0f * state->max_grain_radius + settings.collision_margin),
          0.01f);
      const float contact_d = 2.0f * state->max_surface_radius + settings.collision_margin;
      view.tri_cell_size = std::clamp(
          std::max(state->avg_tri_edge_len * 1.15f, contact_d * 1.35f),
          0.004f,
          0.16f);

      view.num_tris = int32_t(pc.tris.size());
      view.tris = pc.tris.data();
      view.tris_dirty = state->gpu_dirty_tris;
      view.num_xpbd_edges = int32_t(pc.xpbd_edges.size());
      view.xpbd_edges = pc.xpbd_edges.data();
      view.xpbd_edges_dirty = state->gpu_dirty_tris || prop_edges_dirty;
      view.num_xpbd_edge_colors = std::max(0, int32_t(pc.xpbd_edge_color_offsets.size()) - 1);
      view.xpbd_edge_color_offsets = pc.xpbd_edge_color_offsets.data();

      view.num_xpbd_bends = int32_t(pc.xpbd_bends.size());
      view.xpbd_bends = pc.xpbd_bends.data();
      view.xpbd_bends_dirty = state->gpu_dirty_hinges || prop_bends_dirty;
      view.num_xpbd_bend_colors = std::max(0, int32_t(pc.xpbd_bend_color_offsets.size()) - 1);
      view.xpbd_bend_color_offsets = pc.xpbd_bend_color_offsets.data();
      if (pc.max_bend_stiffness_dirty) {
        float max_bk = 0.0f;
        for (const auto &bd_k : pc.xpbd_bends) {
          if (bd_k.active) {
            max_bk = std::max(max_bk, bd_k.stiffness);
          }
        }
        pc.max_xpbd_bend_stiffness = max_bk;
        pc.max_bend_stiffness_dirty = false;
      }
      view.max_xpbd_bend_stiffness = pc.max_xpbd_bend_stiffness;

      view.num_xpbd_tets = int32_t(pc.xpbd_tets.size());
      view.xpbd_tets = pc.xpbd_tets.data();
      view.num_xpbd_tet_colors = std::max(0, int32_t(pc.xpbd_tet_color_offsets.size()) - 1);
      view.xpbd_tet_color_offsets = pc.xpbd_tet_color_offsets.data();

      view.num_xpbd_cons_colors = std::max(0, int32_t(pc.xpbd_cons_color_offsets.size()) - 1);
      view.xpbd_cons_color_offsets = pc.xpbd_cons_color_offsets.data();
      view.xpbd_cons_color_indices = pc.xpbd_cons_color_indices.data();
      view.xpbd_cons_color_indices_count = int32_t(pc.xpbd_cons_color_indices.size());
      view.vert_cons_offsets = state->vert_cons_offsets.data();
      view.vert_cons_indices = state->vert_cons_indices.data();
      view.vert_cons_indices_count = int32_t(state->vert_cons_indices.size());

      view.num_hinges = int32_t(pc.hinges.size());
      view.hinges = pc.hinges.data();
      view.hinges_dirty = state->gpu_dirty_hinges || prop_bends_dirty;
      view.num_tets = int32_t(pc.tets.size());
      view.tets = pc.tets.data();
      view.num_balloons = int32_t(pc.balloons.size());
      view.balloons = pc.balloons.data();
      view.balloons_dirty = prop_balloons_dirty;
      view.num_shape_matches = int32_t(pc.shape_matches.size());
      view.shape_matches = pc.shape_matches.data();
      view.num_rods = int32_t(pc.rods.size());
      view.rods = pc.rods.data();
      view.num_constraints = int32_t(pc.cons.size());
      view.constraints = pc.cons.data();
      view.constraints_dirty = state->gpu_dirty_constraints;
      view.constraint_targets_dirty = constraint_targets_dirty;
      view.constraint_targets_prev = pc.cons_targets_prev.data();
      view.constraint_targets_curr = pc.cons_targets_curr.data();
      view.constraint_targets_normal = pc.cons_targets_normal.data();

      view.colliders_dirty = colliders_dirty;
      view.init_collider_sides = state->gpu_init_collider_sides;
      view.num_collider_metas = int32_t(pc.colliders.metas.size());
      view.collider_metas = pc.colliders.metas.data();
      view.num_collider_tris = int32_t(pc.colliders.tris.size());
      view.collider_tris = pc.colliders.tris.data();
      view.num_collider_pts = int32_t(pc.colliders.pts.size());
      view.collider_pts = pc.colliders.pts.data();
      view.num_bvh_nodes = int32_t(pc.colliders.bvh_nodes.size());
      view.bvh_nodes = pc.colliders.bvh_nodes.data();

      bool used_cuda = false;
      const cuda::DeformableCudaStepResult nres = nedo::deformable_nedo_dispatch_step(
          pc.nedo_handle,
          state->gpu_dirty_topology,
          settings.device != DeformableDeviceMode::CPU,
          settings.nedo_weights_path,
          cp,
          view,
          used_cuda);
      if (nres.success) {
        /* Persist GPU-broken Stitch/Tether/Glue flags across live topology rebuilds! */
        const int nc_nedo = std::min(int(state->constraints.size()), int(pc.cons.size()));
        for (int ci = 0; ci < nc_nedo; ++ci) {
          if (!state->constraints[ci].user_disabled && (pc.cons[ci].flags & 1) != 0) {
            state->constraints[ci].broken = true;
          }
        }
        nedo_step_succeeded = true;
        state->gpu_dirty_topology = false;
        state->gpu_dirty_state = false;
        state->gpu_dirty_tris = false;
        state->gpu_dirty_hinges = false;
        state->gpu_dirty_constraints = false;
        state->gpu_init_collider_sides = false;
        state->xpbd_substep_counter += settings.substeps;
        /* Point-domain strain & stress are computed in apply_plasticity_and_tearing() from its
         * single triangle SVD pass (eliminates 60k redundant triangle SVDs every frame!). */
        result.stats.used_cuda = used_cuda;
        result.stats.active_contacts = nres.active_contacts;
        result.stats.solver_iterations_done = settings.substeps * settings.nedo_iterations;
        last_cuda_kern_ms = nres.kernel_ms;
        last_cuda_d2h_ms = nres.d2h_ms;
        if (!nres.error.empty()) {
          result.status_message = nres.error;
        }
      }
      else {
        result.status_message = "NeDO error: " + nres.error;
      }
    }
    else {
      bool ran_cuda = false;
#ifdef WITH_DEFORMABLE_CUDA
      if (settings.device != DeformableDeviceMode::CPU && cuda::deformable_cuda_runtime_available())
      {
        cuda::DeformableCudaParams cp;
        cp.engine_mode = (settings.engine == DeformableEngineMode::XPBD_VELLUM) ? 0 : 1;
        cp.delta_time = delta_time;
        cp.sim_time = sim_time;
        cp.substeps = settings.substeps;
        cp.iterations = settings.iterations;
        cp.smoothing_iterations = settings.smoothing_iterations;
        cp.collision_passes = settings.collision_passes;
        cp.post_collision_passes = settings.post_collision_passes;
        /* Pressurized balloon cavities & granular sand/snow use momentum-conserving BDF1 to
         * prevent BDF2 contact-transition energy injection (balloon rolling & grain buzzing). */
        cp.second_order_integration = (settings.second_order_integration &&
                                       state->balloons.is_empty() &&
                                       state->grain_indices.is_empty()) ?
                                          1 :
                                          0;
        cp.substep_counter_start = state->xpbd_substep_counter;
        cp.max_acceleration = settings.max_acceleration;
        cp.air_resistance = settings.air_resistance;
        cp.static_threshold = settings.static_threshold;
        cp.dynamic_scale = settings.dynamic_scale;
        cp.warm_start_factor = settings.warm_start_factor;
        cp.global_damping = settings.global_damping;
        cp.max_velocity = settings.max_velocity;
        cp.enable_self_collision = settings.enable_self_collision ? 1 : 0;
        cp.layer_shock = settings.layer_shock;
        cp.contact_stiffness = settings.contact_stiffness;
        cp.collision_margin = settings.collision_margin;
        cp.ground_plane = settings.ground_plane ? 1 : 0;
        cp.ground_height = settings.ground_height;
        cp.ground_friction = settings.ground_friction;

        cp.gravity = {0.0f, 0.0f, 0.0f};
        cp.wind_velocity = {0.0f, 0.0f, 0.0f};
        cp.air_drag = 0.0f;
        cp.air_lift = 0.0f;
        cp.turbulence_strength = 0.0f;
        cp.custom_force = {0.0f, 0.0f, 0.0f};
        cp.cloth_density = 500.0f;
        for (const BodySlice &bd : state->bodies) {
          if (bd.kind == DeformableBodyKind::Cloth || bd.kind == DeformableBodyKind::Balloon) {
            cp.cloth_density = std::max(bd.density, 1e-3f);
            break;
          }
        }
        Vector<cuda::DeformableCudaForce> gpu_extra_forces;
        for (const DeformableForceDesc &f : forces) {
          if (!f.enable) {
            continue;
          }
          const bool has_tag = !f.body_tag.empty();
          if (!has_tag && f.kind == DeformableForceKind::GravityWind) {
            cp.gravity.x += f.gravity.x;
            cp.gravity.y += f.gravity.y;
            cp.gravity.z += f.gravity.z;
            cp.wind_velocity.x += f.wind_velocity.x;
            cp.wind_velocity.y += f.wind_velocity.y;
            cp.wind_velocity.z += f.wind_velocity.z;
            cp.air_drag += f.air_drag;
            cp.air_lift += f.air_lift;
          }
          else if (!has_tag && f.kind == DeformableForceKind::Turbulence) {
            cp.turbulence_strength += f.turbulence_strength;
            cp.turbulence_scale = f.turbulence_scale;
            cp.turbulence_speed = f.turbulence_speed;
          }
          else if (!has_tag && f.kind == DeformableForceKind::CustomField) {
            cp.custom_force.x += f.custom_force.x;
            cp.custom_force.y += f.custom_force.y;
            cp.custom_force.z += f.custom_force.z;
          }
          else {
            auto push_cf = [&](const int32_t bid) {
              cuda::DeformableCudaForce cf;
              cf.kind = int32_t(f.kind);
              cf.body_id_filter = bid;
              cf.center = {f.center.x, f.center.y, f.center.z};
              cf.axis = {f.axis.x, f.axis.y, f.axis.z};
              cf.vec = (f.kind == DeformableForceKind::GravityWind) ?
                           cuda::DeformableCudaVec3{f.gravity.x, f.gravity.y, f.gravity.z} :
                           cuda::DeformableCudaVec3{
                               f.custom_force.x, f.custom_force.y, f.custom_force.z};
              cf.strength = (f.kind == DeformableForceKind::Turbulence) ? f.turbulence_strength :
                                                                          f.strength;
              cf.pull_strength = f.pull_strength;
              cf.falloff_radius = f.falloff_radius;
              cf.scale = f.turbulence_scale;
              cf.speed = f.turbulence_speed;
              if (f.kind == DeformableForceKind::GravityWind) {
                if (math::length_squared(f.gravity) > 0.0f) {
                  gpu_extra_forces.append(cf);
                }
                if (math::length_squared(f.wind_velocity) > 0.0f || f.air_drag > 0.0f ||
                    f.air_lift > 0.0f)
                {
                  cf.kind = 6; /* Local wind and drag/lift. */
                  cf.vec = {f.wind_velocity.x, f.wind_velocity.y, f.wind_velocity.z};
                  cf.strength = f.air_drag;
                  cf.pull_strength = f.air_lift;
                  gpu_extra_forces.append(cf);
                }
                return;
              }
              gpu_extra_forces.append(cf);
            };
            if (!has_tag) {
              push_cf(-1);
            }
            else {
              Vector<int> matched;
              for (const int bi : IndexRange(state->bodies.size())) {
                if (match_tag_pattern(f.body_tag, state->bodies[bi].tag)) {
                  matched.append(bi);
                }
              }
              if (f.kind == DeformableForceKind::GravityWind && !matched.is_empty() &&
                  int(matched.size()) == int(state->bodies.size()))
              {
                cp.gravity.x += f.gravity.x;
                cp.gravity.y += f.gravity.y;
                cp.gravity.z += f.gravity.z;
                cp.wind_velocity.x += f.wind_velocity.x;
                cp.wind_velocity.y += f.wind_velocity.y;
                cp.wind_velocity.z += f.wind_velocity.z;
                cp.air_drag += f.air_drag;
                cp.air_lift += f.air_lift;
              }
              else {
                for (const int bi : matched) {
                  push_cf(bi);
                }
              }
            }
          }
        }

        /* Lazily compute DSatur extended vertex coloring ONLY when AVBD mode actually needs it!
         * Soft-bend cloth omits 2-ring hinge cliques (4-5 colors vs 16) while coloring all
         * xpbd_edges (including quad cross-diagonals & hair 2-hop bends); re-colors automatically
         * if Vellum Property live-raises bend_stiffness > 0.01f. */
        if (settings.engine == DeformableEngineMode::VBD_XPBD && !state->pos.is_empty()) {
          if (pc.max_bend_stiffness_dirty || state->gpu_dirty_topology ||
              state->gpu_dirty_hinges || prop_bends_dirty)
          {
            float max_bk = 0.0f;
            for (const XpbdBendConstraint &bd : state->xpbd_bends) {
              if (bd.active) {
                max_bk = std::max(max_bk, bd.stiffness);
              }
            }
            float max_hk = 0.0f;
            for (const DihedralHinge &hg : state->hinges) {
              if (hg.active) {
                max_hk = std::max(max_hk, hg.stiffness);
              }
            }
            pc.max_xpbd_bend_stiffness = max_bk;
            pc.max_hinge_stiffness = max_hk;
            pc.max_bend_stiffness_dirty = false;
          }
          const float max_avbd_bend_k = std::max(pc.max_xpbd_bend_stiffness,
                                                 pc.max_hinge_stiffness);
          const bool need_hinge_colors = (max_avbd_bend_k > 0.01f);
          if (state->coloring.num_colors == 0 || !pc.avbd_colored_for_gpu ||
              (need_hinge_colors && !pc.avbd_colored_with_hinges))
          {
            state->coloring = compute_extended_vertex_coloring_with_edges(
                int(state->pos.size()),
                state->cloth_tris,
                state->xpbd_edges,
                state->hinges,
                need_hinge_colors,
                state->xpbd_tets.is_empty() ? Span<SoftbodyTet>(state->tets) : Span<SoftbodyTet>(),
                state->hair_segs,
                state->constraints);
            pc.avbd_colored_for_gpu = true;
            pc.avbd_colored_with_hinges = need_hinge_colors;
            state->gpu_dirty_topology = true;
          }
        }

        if (state->gpu_dirty_topology) {
          pack_cuda_topology(*state, pc);
        }
        else {
          if (state->gpu_dirty_tris) {
            pc.tris.reinitialize(state->cloth_tris.size());
            for (const int i : IndexRange(state->cloth_tris.size())) {
              const ClothTriangle &t = state->cloth_tris[i];
              pc.tris[i] = {t.v[0],
                            t.v[1],
                            t.v[2],
                            t.body_index,
                            t.dm_inv00,
                            t.dm_inv01,
                            t.dm_inv10,
                            t.dm_inv11,
                            t.rest_area,
                            t.mu,
                            t.lambda,
                            t.tear_threshold,
                            t.thickness,
                            t.friction_static,
                            t.friction_dynamic,
                            (t.torn ? 1 : 0) | (t.collision_only ? 2 : 0) | (int(t.quad_part) << 2)};
            }
          }
          if (state->gpu_dirty_tris || prop_edges_dirty) {
            pc.xpbd_edges.reinitialize(state->xpbd_edges.size());
            for (const int i : IndexRange(state->xpbd_edges.size())) {
              const XpbdEdgeConstraint &e = state->xpbd_edges[i];
              pc.xpbd_edges[i] = {e.v0,
                                  e.v1,
                                  e.rest_length,
                                  e.stiffness,
                                  e.compress_stiffness,
                                  e.damping_ratio,
                                  e.break_threshold,
                                  e.flags};
            }
          }
          if (state->gpu_dirty_hinges || prop_bends_dirty) {
            float max_hk = 0.0f;
            pc.hinges.reinitialize(state->hinges.size());
            for (const int i : IndexRange(state->hinges.size())) {
              const DihedralHinge &hg = state->hinges[i];
              pc.hinges[i] = {hg.v[0],
                              hg.v[1],
                              hg.v[2],
                              hg.v[3],
                              hg.rest_angle,
                              hg.rest_edge_len,
                              hg.rest_area,
                              hg.stiffness,
                              hg.damping,
                              hg.active ? 1 : 0};
              if (hg.active) {
                max_hk = std::max(max_hk, hg.stiffness);
              }
            }
            float max_bk = 0.0f;
            pc.xpbd_bends.reinitialize(state->xpbd_bends.size());
            for (const int i : IndexRange(state->xpbd_bends.size())) {
              const XpbdBendConstraint &b = state->xpbd_bends[i];
              pc.xpbd_bends[i] = {b.v0,
                                  b.v1,
                                  b.v2,
                                  b.v3,
                                  b.rest_angle_rad,
                                  b.stiffness,
                                  b.damping_ratio,
                                  b.active};
              if (b.active) {
                max_bk = std::max(max_bk, b.stiffness);
              }
            }
            pc.max_hinge_stiffness = max_hk;
            pc.max_xpbd_bend_stiffness = max_bk;
            pc.max_bend_stiffness_dirty = false;
          }
          if (prop_balloons_dirty) {
            pc.balloons.reinitialize(state->balloons.size());
            for (const int i : IndexRange(state->balloons.size())) {
              const BalloonCavity &bal = state->balloons[i];
              pc.balloons[i] = {bal.vert_offset,
                                bal.vert_count,
                                bal.tri_offset,
                                bal.tri_count,
                                bal.rest_volume,
                                bal.overpressure,
                                bal.stiffness,
                                bal.damping_ratio};
            }
          }
        }
        if (state->gpu_dirty_topology || state->gpu_dirty_constraints) {
          pack_cuda_constraints(*state, pc);
        }
        else if (constraint_targets_dirty) {
          pc.cons_targets_prev.reinitialize(state->constraints.size());
          pc.cons_targets_curr.reinitialize(state->constraints.size());
          pc.cons_targets_normal.reinitialize(state->constraints.size());
          for (const int i : IndexRange(state->constraints.size())) {
            pc.cons_targets_prev[i] = to_cvec3(state->constraints[i].prev_target_pos);
            pc.cons_targets_curr[i] = to_cvec3(state->constraints[i].target_pos);
            pc.cons_targets_normal[i] = to_cvec3(state->constraints[i].target_normal);
          }
        }

        cuda::DeformableCudaHostView view;
        view.num_verts = int32_t(state->pos.size());
        view.pos = reinterpret_cast<cuda::DeformableCudaVec3 *>(state->pos.data());
        view.prev_pos = reinterpret_cast<cuda::DeformableCudaVec3 *>(state->prev_pos.data());
        view.rest_pos = reinterpret_cast<const cuda::DeformableCudaVec3 *>(state->rest_pos.data());
        view.vel = reinterpret_cast<cuda::DeformableCudaVec3 *>(state->vel.data());
        view.prev_vel = reinterpret_cast<cuda::DeformableCudaVec3 *>(state->prev_vel.data());
        view.inv_mass = state->inv_mass.data();
        view.radius = state->radius.data();
        view.rest_edge_len = state->rest_edge_len.data();
        view.damping = state->damping.data();
        view.damping_dirty = prop_damping_dirty;
        view.state_dirty = state->gpu_dirty_state;
        view.friction_static = state->friction_static.data();
        view.friction_dynamic = state->friction_dynamic.data();
        view.cohesion = state->cohesion.data();
        view.grain_kr = state->grain_kr.data();
        view.grain_wr = state->grain_wr.data();
        view.grain_ka = state->grain_ka.data();
        view.grain_shock_scale = state->grain_shock_scale.data();
        view.body_id = state->body_id.data();
        view.island_id = state->island_id.data();
        view.num_islands = pc.num_islands;
        view.collision_group = state->collision_group.data();
        view.self_collide_flag = state->self_collide_flag.data();
        view.is_grain_flag = state->is_grain_flag.data();
        view.collider_inside_mask = state->collider_inside_mask.data();
        bool any_plast_or_tear = false;
        for (const BodySlice &bs : state->bodies) {
          any_plast_or_tear |= (bs.enable_plasticity || bs.enable_tearing);
        }
        view.stress = state->stress.data();
        view.strain = state->strain.data();
        view.need_strain_stress = any_plast_or_tear;

        view.num_grains = int32_t(state->grain_indices.size());
        view.grain_indices = state->grain_indices.data();
        view.num_surface_verts = int32_t(state->surface_indices.size());
        view.surface_indices = state->surface_indices.data();

        view.num_tris = int32_t(pc.tris.size());
        view.tris = pc.tris.data();
        view.tris_dirty = state->gpu_dirty_tris;
        view.num_hinges = int32_t(pc.hinges.size());
        view.hinges = pc.hinges.data();
        view.hinges_dirty = state->gpu_dirty_hinges;
        view.num_tets = int32_t(pc.tets.size());
        view.tets = pc.tets.data();
        view.num_balloons = int32_t(pc.balloons.size());
        view.balloons = pc.balloons.data();
        view.balloons_dirty = prop_balloons_dirty;
        view.num_shape_matches = int32_t(pc.shape_matches.size());
        view.shape_matches = pc.shape_matches.data();
        view.num_extra_forces = int32_t(gpu_extra_forces.size());
        view.extra_forces = gpu_extra_forces.data();
        view.num_rods = int32_t(pc.rods.size());
        view.rods = pc.rods.data();

        view.num_constraints = int32_t(pc.cons.size());
        view.constraints = pc.cons.data();
        view.constraints_dirty = state->gpu_dirty_constraints;
        view.constraint_targets_dirty = constraint_targets_dirty;
        view.constraint_targets_prev = pc.cons_targets_prev.data();
        view.constraint_targets_curr = pc.cons_targets_curr.data();
        view.constraint_targets_normal = pc.cons_targets_normal.data();

        view.colliders_dirty = colliders_dirty;
        view.init_collider_sides = state->gpu_init_collider_sides;
        view.num_collider_metas = int32_t(pc.colliders.metas.size());
        view.collider_metas = pc.colliders.metas.data();
        view.num_collider_tris = int32_t(pc.colliders.tris.size());
        view.collider_tris = pc.colliders.tris.data();
        view.num_collider_pts = int32_t(pc.colliders.pts.size());
        view.collider_pts = pc.colliders.pts.data();
        view.num_bvh_nodes = int32_t(pc.colliders.bvh_nodes.size());
        view.bvh_nodes = pc.colliders.bvh_nodes.data();

        const float grain_base = 2.0f * state->max_grain_radius + settings.collision_margin;
        view.grain_cell_size = std::max(
            (state->has_grain_cohesion ? 1.35f : 1.05f) * grain_base + 0.001f, 0.008f);
        const float contact_d = 2.0f * state->max_surface_radius + settings.collision_margin;
        view.tri_cell_size = std::clamp(
            std::max(state->avg_tri_edge_len * 1.15f, contact_d * 1.35f),
            0.004f,
            0.16f);
        view.max_grain_radius = state->max_grain_radius;
        view.max_surface_radius = state->max_surface_radius;

        view.vert_tri_offsets = state->vert_tri_offsets.data();
        view.vert_tri_indices = state->vert_tri_indices.data();
        view.vert_tri_indices_count = int32_t(state->vert_tri_indices.size());
        view.vert_hinge_offsets = state->vert_hinge_offsets.data();
        view.vert_hinge_indices = state->vert_hinge_indices.data();
        view.vert_hinge_indices_count = int32_t(state->vert_hinge_indices.size());
        view.vert_tet_offsets = state->vert_tet_offsets.data();
        view.vert_tet_indices = state->vert_tet_indices.data();
        view.vert_tet_indices_count = int32_t(state->vert_tet_indices.size());
        view.vert_rod_offsets = state->vert_rod_offsets.data();
        view.vert_rod_indices = state->vert_rod_indices.data();
        view.vert_rod_indices_count = int32_t(state->vert_rod_indices.size());
        view.vert_cons_offsets = state->vert_cons_offsets.data();
        view.vert_cons_indices = state->vert_cons_indices.data();
        view.vert_cons_indices_count = int32_t(state->vert_cons_indices.size());
        view.num_colors = std::max(0, int32_t(pc.color_offsets.size()) - 1);
        view.color_offsets = pc.color_offsets.data();
        view.color_verts = pc.color_verts.data();
        view.color_verts_count = int32_t(pc.color_verts.size());

        view.num_xpbd_edges = int32_t(pc.xpbd_edges.size());
        view.xpbd_edges = pc.xpbd_edges.data();
        view.num_xpbd_edge_colors = std::max(0, int32_t(pc.xpbd_edge_color_offsets.size()) - 1);
        view.xpbd_edge_color_offsets = pc.xpbd_edge_color_offsets.data();
        view.xpbd_edges_dirty = state->gpu_dirty_tris || prop_edges_dirty;

        view.num_xpbd_bends = int32_t(pc.xpbd_bends.size());
        view.xpbd_bends = pc.xpbd_bends.data();
        view.num_xpbd_bend_colors = std::max(0, int32_t(pc.xpbd_bend_color_offsets.size()) - 1);
        view.xpbd_bend_color_offsets = pc.xpbd_bend_color_offsets.data();
        view.xpbd_bends_dirty = state->gpu_dirty_hinges || prop_bends_dirty;
        if (pc.max_bend_stiffness_dirty) {
          float max_bk = 0.0f;
          for (const auto &bd_k : pc.xpbd_bends) {
            if (bd_k.active) {
              max_bk = std::max(max_bk, bd_k.stiffness);
            }
          }
          pc.max_xpbd_bend_stiffness = max_bk;
          pc.max_bend_stiffness_dirty = false;
        }
        view.max_xpbd_bend_stiffness = pc.max_xpbd_bend_stiffness;

        view.vert_xpbd_edge_offsets = state->vert_xpbd_edge_offsets.data();
        view.vert_xpbd_edge_indices = state->vert_xpbd_edge_indices.data();
        view.vert_xpbd_edge_indices_count = int32_t(state->vert_xpbd_edge_indices.size());

        view.num_xpbd_tets = int32_t(pc.xpbd_tets.size());
        view.xpbd_tets = pc.xpbd_tets.data();
        view.num_xpbd_tet_colors = std::max(0, int32_t(pc.xpbd_tet_color_offsets.size()) - 1);
        view.xpbd_tet_color_offsets = pc.xpbd_tet_color_offsets.data();

        view.num_xpbd_cons_colors = std::max(0, int32_t(pc.xpbd_cons_color_offsets.size()) - 1);
        view.xpbd_cons_color_offsets = pc.xpbd_cons_color_offsets.data();
        view.xpbd_cons_color_indices = pc.xpbd_cons_color_indices.data();
        view.xpbd_cons_color_indices_count = int32_t(pc.xpbd_cons_color_indices.size());

        /* Attach multi-physics coupling view for GPU zero-round-trip FLIP/Pyro & RBD wrenches. */
        cuda::DeformableCudaCouplingView cuda_coupling;
        Vector<cuda::DeformableCudaVec3> host_coupling_forces_for_gpu;
        if (coupling_in != nullptr || coupling_out != nullptr) {
          ensure_coupling_arrays(*state);
          if (coupling_in != nullptr) {
            cuda_coupling.flip_field = coupling_in->flip_field;
            cuda_coupling.porous_drag = coupling_in->porous_drag;
            cuda_coupling.buoyancy_scale = coupling_in->buoyancy_scale;
            cuda_coupling.wetness_rate = coupling_in->wetness_rate;
            cuda_coupling.pyro_field = coupling_in->pyro_field;
            cuda_coupling.aero_drag = coupling_in->aero_drag;
            cuda_coupling.aero_lift = coupling_in->aero_lift;
            cuda_coupling.burn_rate = coupling_in->burn_rate;
            cuda_coupling.ignition_temp = coupling_in->ignition_temp;

            /* Propagate constraint RBD body IDs onto packed GPU constraints. */
            if (coupling_in->constraint_rbd_ids != nullptr && !pc.cons.is_empty()) {
              const int nc = std::min(int(state->constraints.size()), int(pc.cons.size()));
              for (int ci = 0; ci < nc; ++ci) {
                const int di = state->constraints[ci].desc_index;
                int32_t bid = -1;
                if (di >= 0 && di < coupling_in->num_constraints) {
                  bid = coupling_in->constraint_rbd_ids[di];
                }
                if (pc.cons[ci].rbd_body_id != bid) {
                  pc.cons[ci].rbd_body_id = bid;
                  if (bid >= 0 && bid < num_coupled_rbd_bodies) {
                    const auto &c = coupled_rbd_coms[bid];
                    pc.cons[ci].rbd_com = {c.x, c.y, c.z};
                  }
                  view.constraints_dirty = true;
                }
              }
            }

            /* If either field is host-resident while Vellum runs on GPU, sample on host and pass
             * per-vertex forces cleanly without breaking GPU execution! */
            const bool need_host_flip = (coupling_in->flip_field != nullptr &&
                                         coupling_in->flip_field->valid &&
                                         !coupling_in->flip_field->on_device);
            const bool need_host_pyro = (coupling_in->pyro_field != nullptr &&
                                         coupling_in->pyro_field->valid &&
                                         !coupling_in->pyro_field->on_device);
            if (need_host_flip || need_host_pyro) {
              bool host_edges_burned = false;
              if (compute_host_fluid_pyro_coupling(*state,
                                                   delta_time,
                                                   coupling_in,
                                                   coupling_out,
                                                   need_host_flip,
                                                   need_host_pyro,
                                                   host_coupling_forces_for_gpu,
                                                   host_edges_burned))
              {
                cuda_coupling.host_coupling_force = host_coupling_forces_for_gpu.data();
                if (host_edges_burned) {
                  pc.xpbd_edges.reinitialize(state->xpbd_edges.size());
                  for (const int i : IndexRange(state->xpbd_edges.size())) {
                    const XpbdEdgeConstraint &e = state->xpbd_edges[i];
                    pc.xpbd_edges[i] = {e.v0,
                                        e.v1,
                                        e.rest_length,
                                        e.stiffness,
                                        e.compress_stiffness,
                                        e.damping_ratio,
                                        e.break_threshold,
                                        e.flags};
                  }
                  view.xpbd_edges = pc.xpbd_edges.data();
                  view.xpbd_edges_dirty = true;
                }
              }
            }
          }
          cuda_coupling.wetness = state->wetness.data();
          cuda_coupling.temperature = state->temperature.data();
          cuda_coupling.char_amount = state->char_amount.data();
          cuda_coupling.num_rbd_bodies = num_coupled_rbd_bodies;
          cuda_coupling.rbd_body_coms = coupled_rbd_coms.is_empty() ? nullptr :
                                                                      coupled_rbd_coms.data();
          if (coupling_out != nullptr) {
            cuda_coupling.want_rbd_wrenches = (num_coupled_rbd_bodies > 0);
            cuda_coupling.want_flip_deposits = true;
            cuda_coupling.want_pyro_deposits = true;
            cuda_coupling.out_rbd_wrenches = &coupling_out->rbd_wrenches;
            cuda_coupling.out_flip_deposits = &coupling_out->flip_porous_deposits;
            cuda_coupling.out_pyro_deposits = &coupling_out->pyro_thermal_deposits;
          }
          view.coupling = &cuda_coupling;
        }

        const cuda::DeformableCudaStepResult cres = cuda::deformable_cuda_step(
            state->cuda_handle, state->gpu_dirty_topology, cp, view);
        if (cres.success) {
          /* Normalize CUDA atomicAdd(strain/3) only when strain was computed & downloaded. */
          if (view.need_strain_stress) {
            threading::parallel_for(IndexRange(state->pos.size()), 1024, [&](const IndexRange r) {
              for (const int vi : r) {
                const int deg = state->vert_tri_offsets[vi + 1] - state->vert_tri_offsets[vi];
                if (deg > 0) {
                  const float norm_s = 3.0f / float(deg);
                  state->strain[vi] *= norm_s;
                  state->stress[vi] *= norm_s;
                }
              }
            });
          }
          /* Persist GPU-broken Stitch/Tether/Glue flags across live topology rebuilds even when
           * plasticity/tearing strain download is inactive. */
          const int nc = std::min(int(state->constraints.size()), int(pc.cons.size()));
          for (int ci = 0; ci < nc; ++ci) {
            if (!state->constraints[ci].user_disabled && (pc.cons[ci].flags & 1) != 0) {
              state->constraints[ci].broken = true;
            }
          }
          state->gpu_dirty_topology = false;
          state->gpu_dirty_state = false;
          state->gpu_dirty_tris = false;
          state->gpu_dirty_hinges = false;
          state->gpu_dirty_constraints = false;
          state->gpu_init_collider_sides = false;
          state->xpbd_substep_counter += settings.substeps;
          result.stats.used_cuda = true;
          result.stats.active_contacts = cres.active_contacts;
          result.stats.solver_iterations_done = settings.substeps * settings.iterations;
          ran_cuda = true;
          last_cuda_kern_ms = cres.kernel_ms;
          last_cuda_d2h_ms = cres.d2h_ms;
        }
        else {
          result.status_message = "CUDA fallback to CPU: " + cres.error;
        }
      }
#endif
      if (!ran_cuda) {
        if (state->gpu_init_collider_sides) {
          init_host_collider_sides(*state, pc.colliders);
          state->gpu_init_collider_sides = false;
        }
        Vector<cuda::DeformableCudaVec3> cpu_coupling_forces;
        bool cpu_edges_burned = false;
        if (coupling_in != nullptr) {
          compute_host_fluid_pyro_coupling(*state,
                                           delta_time,
                                           coupling_in,
                                           coupling_out,
                                           true,
                                           true,
                                           cpu_coupling_forces,
                                           cpu_edges_burned);
        }
        CpuRbdWrenchCollector cpu_wrenches;
        CpuRbdWrenchCollector *cpu_wrenches_ptr = nullptr;
        if (coupling_out != nullptr && num_coupled_rbd_bodies > 0) {
          cpu_wrenches.init(num_coupled_rbd_bodies, coupled_rbd_coms.as_span());
          cpu_wrenches_ptr = &cpu_wrenches;
        }
        if (settings.engine == DeformableEngineMode::XPBD_VELLUM) {
          step_cpu_xpbd(*state,
                        delta_time,
                        sim_time,
                        settings,
                        pc.colliders,
                        forces,
                        result.stats,
                        cpu_coupling_forces.as_span(),
                        cpu_wrenches_ptr,
                        coupling_in);
        }
        else {
          if (!state->pos.is_empty() &&
              (state->coloring.num_colors == 0 || pc.avbd_colored_for_gpu ||
               !pc.avbd_colored_with_hinges))
          {
            state->coloring = compute_extended_vertex_coloring_with_edges(int(state->pos.size()),
                                                                          state->cloth_tris,
                                                                          state->xpbd_edges,
                                                                          state->hinges,
                                                                          true,
                                                                          state->tets,
                                                                          state->hair_segs,
                                                                          state->constraints);
            pc.avbd_colored_for_gpu = false;
            pc.avbd_colored_with_hinges = true;
          }
          step_cpu_avbd(*state,
                        delta_time,
                        sim_time,
                        settings,
                        pc.colliders,
                        forces,
                        result.stats,
                        cpu_coupling_forces.as_span(),
                        cpu_wrenches_ptr);
        }
        if (cpu_wrenches_ptr != nullptr && coupling_out != nullptr) {
          cpu_wrenches.finalize(delta_time, coupling_out->rbd_wrenches);
        }
      }
    }

    const auto t_tear0 = std::chrono::steady_clock::now();
    result.stats.torn_elements = apply_plasticity_and_tearing(
        *state,
        pc,
        settings.engine == DeformableEngineMode::NEDO && settings.nedo_enable_dat &&
            settings.enable_self_collision,
        /*write_point_strain_stress=*/(settings.engine == DeformableEngineMode::NEDO &&
                                       nedo_step_succeeded));
    tear_ms = std::chrono::duration<float, std::milli>(
                  std::chrono::steady_clock::now() - t_tear0)
                  .count();
  }

  state->step_index = step_index;
  state->sim_time = sim_time + delta_time;

  /* Fast Pre-Joined Output Geometry Reconstruction:
   * Joins multi-body category topologies ONCE when output_cache_dirty, then updates ONLY
   * vertex positions in parallel each frame (zero per-frame join_geometries / edge rebuild!). */
  const auto t_out0 = std::chrono::steady_clock::now();
  auto join_if_nonempty = [](Span<bke::GeometrySet> geos) -> bke::GeometrySet {
    if (geos.is_empty()) {
      return bke::GeometrySet();
    }
    if (geos.size() == 1) {
      return geos[0];
    }
    return join_geometries(geos, {});
  };

  if (state->output_cache_dirty) {
    state->cached_cloth_geo.clear();
    state->cached_cloth_vmap.clear();
    state->cached_cloth_has_strain = false;
    state->cached_soft_geo.clear();
    state->cached_soft_vmap.clear();
    state->cached_soft_tet_idx.clear();
    state->cached_soft_tet_bary.clear();
    state->cached_hair_geo.clear();
    state->cached_hair_vmap.clear();

    Vector<bke::GeometrySet> cloth_geos, soft_geos, hair_geos;
    for (const BodySlice &bs : state->bodies) {
      if (bs.vert_count <= 0) {
        continue;
      }
      if (bs.kind == DeformableBodyKind::Cloth || bs.kind == DeformableBodyKind::Balloon) {
        bke::GeometrySet bg = build_body_output_geometry(*state, bs);
        if (!bg.is_empty()) {
          cloth_geos.append(std::move(bg));
          state->cached_cloth_has_strain |= (bs.enable_plasticity || bs.enable_tearing);
          for (int i = 0; i < bs.vert_count; ++i) {
            state->cached_cloth_vmap.append(bs.vert_offset + i);
          }
          if (bs.has_splits) {
            for (const int g : bs.split_vert_globals) {
              state->cached_cloth_vmap.append(g);
            }
          }
        }
      }
      else if (bs.kind == DeformableBodyKind::Softbody) {
        bke::GeometrySet bg = build_body_output_geometry(*state, bs);
        if (!bg.is_empty()) {
          soft_geos.append(std::move(bg));
          if (!bs.surface_tet_idx.is_empty()) {
            for (int i = 0; i < int(bs.surface_tet_idx.size()); ++i) {
              state->cached_soft_tet_idx.append(bs.surface_tet_idx[i]);
              state->cached_soft_tet_bary.append(bs.surface_tet_bary[i]);
              state->cached_soft_vmap.append(-1);
            }
          }
          else {
            for (int i = 0; i < bs.vert_count; ++i) {
              state->cached_soft_vmap.append(bs.vert_offset + i);
              state->cached_soft_tet_idx.append(-1);
              state->cached_soft_tet_bary.append(float4(0.0f));
            }
          }
        }
      }
      else if (bs.kind == DeformableBodyKind::Hair) {
        bke::GeometrySet bg = build_body_output_geometry(*state, bs);
        if (!bg.is_empty()) {
          hair_geos.append(std::move(bg));
          for (int i = 0; i < bs.vert_count; ++i) {
            state->cached_hair_vmap.append(bs.vert_offset + i);
          }
        }
      }
    }
    state->cached_cloth_geo = join_if_nonempty(cloth_geos);
    /* The separating planes protect the original triangle diagonals, even if
     * the deformed quad would have been tessellated differently by Blender.
     * Retain the solved diagonals without changing polygon or vertex IDs. */
    if (settings.engine == DeformableEngineMode::NEDO) {
      if (Mesh *mesh = state->cached_cloth_geo.get_mesh_for_write()) {
        /* Custom effectors can invalidate the output cache every step. Reuse the
         * original corner indices instead of tessellating the deformed surface. */
        Vector<int3> solved;
        int offset = 0;
        for (const BodySlice &bs : state->bodies) {
          if (bs.vert_count <= 0 ||
              (bs.kind != DeformableBodyKind::Cloth && bs.kind != DeformableBodyKind::Balloon))
          {
            continue;
          }
          if (bs.has_splits) {
            /* The rebuilt tear mesh already consists of triangles. */
            for (int i = bs.tri_offset; i < bs.tri_offset + bs.tri_count; ++i) {
              if (!state->cloth_tris[i].torn) {
                solved.append(int3(offset, offset + 1, offset + 2));
                offset += 3;
              }
            }
          }
          else if (const Mesh *original = bs.template_geo.get_mesh()) {
            for (const int3 &tri : original->corner_tris()) {
              solved.append(tri + int3(offset));
            }
            offset += original->corners_num;
          }
        }
        if (offset == mesh->corners_num && solved.size() == offset - 2 * mesh->faces_num) {
          auto &cache = mesh->runtime->corner_tris_cache;
          cache.frozen.emplace().ensure([&](Array<int3> &tris) {
            tris = Array<int3>(solved.as_span());
          });
        }
      }
    }
    state->cached_soft_geo = join_if_nonempty(soft_geos);
    state->cached_hair_geo = join_if_nonempty(hair_geos);
    state->output_cache_dirty = false;
  }

  /* Fast parallel position & velocity update on pre-joined category caches (copy-on-write only!).
   * Keeping "velocity" synchronized prevents stale Frame-1 velocities from tripping
   * solver_state_writeback_any / gpu_dirty_state in Post-Solve Custom Effectors (e.g. S10). */
  if (!state->cached_cloth_geo.is_empty()) {
    result.cloth_geometry = state->cached_cloth_geo;
    if (Mesh *mesh = result.cloth_geometry.get_mesh_for_write()) {
      MutableSpan<float3> mpos = mesh->vert_positions_for_write();
      const int count = std::min(int(mpos.size()), int(state->cached_cloth_vmap.size()));
      const Span<int> vmap = state->cached_cloth_vmap;
      bke::MutableAttributeAccessor attrs = mesh->attributes_for_write();
      auto vel_attr = attrs.lookup_for_write_span<float3>("velocity");
      const bool has_vel = vel_attr && vel_attr.domain == bke::AttrDomain::Point &&
                           int(vel_attr.span.size()) >= count;
      if (state->cached_cloth_has_strain) {
        auto strain_attr = attrs.lookup_or_add_for_write_span<float>("strain", bke::AttrDomain::Point);
        auto stress_attr = attrs.lookup_or_add_for_write_span<float>(
            "stress", bke::AttrDomain::Point);
        auto torn_attr = attrs.lookup_or_add_for_write_span<bool>("torn", bke::AttrDomain::Point);
        threading::parallel_for(IndexRange(count), 1024, [&](const IndexRange r) {
          for (const int i : r) {
            const int g = vmap[i];
            mpos[i] = state->pos[g];
            if (has_vel) {
              vel_attr.span[i] = state->vel[g];
            }
            if (strain_attr) {
              strain_attr.span[i] = state->strain[g];
            }
            if (stress_attr) {
              stress_attr.span[i] = state->stress[g];
            }
            if (torn_attr) {
              torn_attr.span[i] = (state->torn_flag[g] != 0);
            }
          }
        });
        strain_attr.finish();
        stress_attr.finish();
        torn_attr.finish();
      }
      else {
        threading::parallel_for(IndexRange(count), 1024, [&](const IndexRange r) {
          for (const int i : r) {
            const int g = vmap[i];
            mpos[i] = state->pos[g];
            if (has_vel) {
              vel_attr.span[i] = state->vel[g];
            }
          }
        });
      }
      vel_attr.finish();
      mesh->tag_positions_changed();
    }
  }

  if (!state->cached_soft_geo.is_empty()) {
    result.softbody_geometry = state->cached_soft_geo;
    if (Mesh *mesh = result.softbody_geometry.get_mesh_for_write()) {
      MutableSpan<float3> mpos = mesh->vert_positions_for_write();
      const int count = std::min(int(mpos.size()), int(state->cached_soft_vmap.size()));
      const Span<int> vmap = state->cached_soft_vmap;
      const Span<int> tidx = state->cached_soft_tet_idx;
      const Span<float4> tbary = state->cached_soft_tet_bary;
      bke::MutableAttributeAccessor attrs = mesh->attributes_for_write();
      auto vel_attr = attrs.lookup_for_write_span<float3>("velocity");
      const bool has_vel = vel_attr && vel_attr.domain == bke::AttrDomain::Point &&
                           int(vel_attr.span.size()) >= count;
      threading::parallel_for(IndexRange(count), 1024, [&](const IndexRange r) {
        for (const int i : r) {
          const int ti = tidx[i];
          if (ti >= 0) {
            const SoftbodyTet &t = state->tets[ti];
            const float4 &b = tbary[i];
            mpos[i] = state->pos[t.v[0]] * b.x + state->pos[t.v[1]] * b.y +
                      state->pos[t.v[2]] * b.z + state->pos[t.v[3]] * b.w;
            if (has_vel) {
              vel_attr.span[i] = state->vel[t.v[0]] * b.x + state->vel[t.v[1]] * b.y +
                                 state->vel[t.v[2]] * b.z + state->vel[t.v[3]] * b.w;
            }
          }
          else {
            const int g = vmap[i];
            mpos[i] = state->pos[g];
            if (has_vel) {
              vel_attr.span[i] = state->vel[g];
            }
          }
        }
      });
      vel_attr.finish();
      mesh->tag_positions_changed();
    }
  }

  if (!state->cached_hair_geo.is_empty()) {
    result.hair_geometry = state->cached_hair_geo;
    if (Curves *curves = result.hair_geometry.get_curves_for_write()) {
      bke::CurvesGeometry &cg = curves->geometry.wrap();
      MutableSpan<float3> cpos = cg.positions_for_write();
      const int count = std::min(int(cpos.size()), int(state->cached_hair_vmap.size()));
      const Span<int> vmap = state->cached_hair_vmap;
      threading::parallel_for(IndexRange(count), 1024, [&](const IndexRange r) {
        for (const int i : r) {
          cpos[i] = state->pos[vmap[i]];
        }
      });
      cg.tag_positions_changed();
    }
  }

  if (!state->grain_indices.is_empty()) {
    const int ng = int(state->grain_indices.size());
    PointCloud *pc_out = BKE_pointcloud_new_nomain(PointCloudType::Points, ng);
    MutableSpan<float3> ppos = pc_out->positions_for_write();
    bke::MutableAttributeAccessor attrs = pc_out->attributes_for_write();
    auto rad_attr = attrs.lookup_or_add_for_write_span<float>("radius", bke::AttrDomain::Point);
    const Span<int32_t> gidx = state->grain_indices;
    threading::parallel_for(IndexRange(ng), 1024, [&](const IndexRange r) {
      for (const int i : r) {
        const int g = gidx[i];
        ppos[i] = state->pos[g];
        if (rad_attr) {
          rad_attr.span[i] = state->radius[g];
        }
      }
    });
    rad_attr.finish();
    result.grains_geometry = bke::GeometrySet::from_pointcloud(pc_out);
  }

  Vector<bke::GeometrySet> active_cats;
  if (!result.cloth_geometry.is_empty()) {
    active_cats.append(result.cloth_geometry);
  }
  if (!result.softbody_geometry.is_empty()) {
    active_cats.append(result.softbody_geometry);
  }
  if (!result.hair_geometry.is_empty()) {
    active_cats.append(result.hair_geometry);
  }
  if (!result.grains_geometry.is_empty()) {
    active_cats.append(result.grains_geometry);
  }
  result.combined_geometry = join_if_nonempty(active_cats);

  /* Constraints Edge Mesh is now built LAZILY via build_deformable_constraints_geometry_for_world
   * only when Vellum Unpack's "Constraints" output socket is actually connected! This eliminates
   * 700MB+ per-frame RAM churn & 1.5s first-frame freezes on high-res cloth. */
  if (state->output_cache_dirty || state->gpu_dirty_constraints || state->gpu_dirty_topology ||
      prop_edges_dirty || prop_bends_dirty || result.stats.torn_elements > 0)
  {
    state->constraints_cache_dirty = true;
    if (state->output_cache_dirty || state->gpu_dirty_topology || prop_edges_dirty ||
        prop_bends_dirty || result.stats.torn_elements > 0)
    {
      pc.structural_cons_cache.valid = false;
    }
  }
  const float out_ms = std::chrono::duration<float, std::milli>(
                           std::chrono::steady_clock::now() - t_out0)
                           .count();

  result.stats.total_particles = int(state->pos.size());
  result.stats.total_triangles = int(state->cloth_tris.size());
  result.stats.total_tets = int(state->tets.size());
  result.stats.total_rods = int(state->hair_segs.size());
  result.stats.total_grains = int(state->grain_indices.size());
  result.stats.color_batches = state->coloring.num_colors;
  const auto t_end = std::chrono::steady_clock::now();
  result.stats.step_ms = std::chrono::duration<float, std::milli>(t_end - t_start).count();

  static const bool enable_prof = (std::getenv("VELLUM_PROFILE") != nullptr);
  if (enable_prof && (step_index == 2 || step_index == 15 || step_index == 30)) {
    std::fprintf(stderr,
                 "[VELLUM_PROF] step=%d N=%d T=%d G=%d | col=%.2fms kern=%.2fms d2h=%.2fms "
                 "tear=%.2fms out=%.2fms total=%.2fms\n",
                 step_index,
                 result.stats.total_particles,
                 result.stats.total_triangles,
                 result.stats.total_grains,
                 col_ms,
                 last_cuda_kern_ms,
                 last_cuda_d2h_ms,
                 tear_ms,
                 out_ms,
                 result.stats.step_ms);
  }

  return result;
}

bke::GeometrySet build_deformable_constraints_geometry_for_world(const std::string &world_token,
                                                                 const int expected_step)
{
  using namespace deformable;
  std::shared_ptr<UnifiedDeformableState> state;
  {
    std::lock_guard<std::mutex> lock(g_cache_mutex);
    auto it = g_world_cache.find(world_token);
    if (it == g_world_cache.end() || !it->second) {
      return bke::GeometrySet();
    }
    state = it->second;
  }
  const bool bilateral_only = (expected_step == -2);
  if (expected_step >= 0 && state->step_index != expected_step) {
    return bke::GeometrySet();
  }

  const int n_pos = int(state->pos.size());
  if (n_pos <= 0) {
    return bke::GeometrySet();
  }

  /* Fast Bilateral-Only Mode (`expected_step == -2`):
   * Used when static closure analysis proves a Custom Effector only inspects/mutates bilateral
   * constraints (e.g. S10 Dynamic Zipper). Emits ONLY active bilateral edges (~48 edges = ~40 KB
   * instead of 17.5k structural edges = 14 MB), eliminating 100% of structural MStringProperty
   * churn inside both the builder and downstream DeleteGeometry + JoinGeometry! */
  if (bilateral_only) {
    Vector<int> active_cids;
    Vector<int> anchor_cids;
    active_cids.reserve(state->constraints.size());
    for (const int ci : IndexRange(state->constraints.size())) {
      const BilateralConstraint &bc = state->constraints[ci];
      if (!bc.user_disabled && !bc.broken && bc.v0 >= 0 && bc.v0 < n_pos) {
        active_cids.append(ci);
        if (bc.v1 < 0 || bc.v1 >= n_pos) {
          anchor_cids.append(ci);
        }
      }
    }
    const int n_bilat = int(active_cids.size());
    const int nv = n_pos + int(anchor_cids.size());
    Mesh *cm = BKE_mesh_new_nomain(nv, n_bilat, 0, 0);
    MutableSpan<float3> cpos = cm->vert_positions_for_write();
    cpos.slice(0, n_pos).copy_from(state->pos);
    for (const int ak : IndexRange(anchor_cids.size())) {
      cpos[n_pos + ak] = state->constraints[anchor_cids[ak]].target_pos;
    }
    if (n_bilat > 0) {
      MutableSpan<int2> cedges = cm->edges_for_write();
      bke::MutableAttributeAccessor cattrs = cm->attributes_for_write();
      auto cid_w = cattrs.lookup_or_add_for_write_span<int>("vellum_cid", bke::AttrDomain::Edge);
      auto pt0_w = cattrs.lookup_or_add_for_write_span<int>("pt0", bke::AttrDomain::Edge);
      auto pt1_w = cattrs.lookup_or_add_for_write_span<int>("pt1", bke::AttrDomain::Edge);
      auto stiff_w = cattrs.lookup_or_add_for_write_span<float>("stiffness",
                                                                bke::AttrDomain::Edge);
      auto damp_w = cattrs.lookup_or_add_for_write_span<float>("damping", bke::AttrDomain::Edge);
      auto restl_w = cattrs.lookup_or_add_for_write_span<float>("restlength",
                                                                bke::AttrDomain::Edge);
      auto brk_w = cattrs.lookup_or_add_for_write_span<float>("breakthreshold",
                                                              bke::AttrDomain::Edge);
      auto cname_w = cattrs.lookup_or_add_for_write_span<MStringProperty>("constraint_name",
                                                                          bke::AttrDomain::Edge);
      auto ctype_w = cattrs.lookup_or_add_for_write_span<MStringProperty>("constraint_type",
                                                                          bke::AttrDomain::Edge);
      auto ctag_w = cattrs.lookup_or_add_for_write_span<MStringProperty>("body_tag",
                                                                         bke::AttrDomain::Edge);
      int anchor_cursor = 0;
      for (const int i : IndexRange(n_bilat)) {
        const int ci = active_cids[i];
        const BilateralConstraint &bc = state->constraints[ci];
        const int v1_idx = (bc.v1 >= 0 && bc.v1 < n_pos) ? bc.v1 : (n_pos + anchor_cursor++);
        cedges[i] = int2(bc.v0, v1_idx);
        if (cid_w) {
          cid_w.span[i] = ci + 1;
        }
        if (pt0_w) {
          pt0_w.span[i] = bc.v0;
        }
        if (pt1_w) {
          pt1_w.span[i] = bc.v1;
        }
        if (stiff_w) {
          stiff_w.span[i] = bc.stiffness;
        }
        if (damp_w) {
          damp_w.span[i] = bc.damping;
        }
        if (restl_w) {
          restl_w.span[i] = bc.rest_length;
        }
        if (brk_w) {
          brk_w.span[i] = bc.breakable ? bc.break_threshold : 0.0f;
        }
        if (cname_w) {
          cname_w.span[i] = make_vellum_mstring(bc.constraint_name);
        }
        if (ctype_w) {
          ctype_w.span[i] = make_vellum_mstring(vellum_constraint_kind_name(bc.kind));
        }
        if (ctag_w) {
          const int b0 = (bc.v0 >= 0 && bc.v0 < int(state->body_id.size())) ?
                             state->body_id[bc.v0] :
                             -1;
          ctag_w.span[i] = make_vellum_mstring(
              (b0 >= 0 && b0 < int(state->bodies.size())) ? state->bodies[b0].tag : "");
        }
      }
      cid_w.finish();
      pt0_w.finish();
      pt1_w.finish();
      stiff_w.finish();
      damp_w.finish();
      restl_w.finish();
      brk_w.finish();
      cname_w.finish();
      ctype_w.finish();
      ctag_w.finish();
    }
    return bke::GeometrySet::from_mesh(cm);
  }

  if (!state->cuda_pack_cache) {
    state->cuda_pack_cache = std::make_shared<HostCudaPackCache>();
  }
  auto &pc = *static_cast<HostCudaPackCache *>(state->cuda_pack_cache.get());

  if (state->constraints_cache_dirty ||
      (state->cached_constraints_geo.is_empty() &&
       (!state->constraints.is_empty() || !state->xpbd_edges.is_empty() ||
        !state->xpbd_bends.is_empty())))
  {
    state->cached_constraints_geo.clear();
    state->cached_constraints_anchor_cids.clear();

    Vector<int> active_cids;
    active_cids.reserve(state->constraints.size());
    for (const int ci : IndexRange(state->constraints.size())) {
      const BilateralConstraint &bc = state->constraints[ci];
      if (!bc.user_disabled && !bc.broken && bc.v0 >= 0 && bc.v0 < n_pos) {
        active_cids.append(ci);
        if (bc.v1 < 0 || bc.v1 >= n_pos) {
          state->cached_constraints_anchor_cids.append(ci);
        }
      }
    }

    /* Rebuild immutable structural stretch+bend cache ONLY when structural topology/props changed. */
    CachedStructuralConstraints &sc = pc.structural_cons_cache;
    if (!sc.valid) {
      Vector<int> active_sids;
      Vector<int> active_bids;
      active_sids.reserve(state->xpbd_edges.size());
      active_bids.reserve(state->xpbd_bends.size());
      for (const int si : IndexRange(state->xpbd_edges.size())) {
        const XpbdEdgeConstraint &se = state->xpbd_edges[si];
        if ((se.flags & 1) == 0 && se.v0 >= 0 && se.v0 < n_pos && se.v1 >= 0 && se.v1 < n_pos) {
          active_sids.append(si);
        }
      }
      for (const int bi : IndexRange(state->xpbd_bends.size())) {
        const XpbdBendConstraint &sb = state->xpbd_bends[bi];
        if (sb.active != 0 && sb.v0 >= 0 && sb.v0 < n_pos && sb.v1 >= 0 && sb.v1 < n_pos) {
          active_bids.append(bi);
        }
      }
      sc.n_stretch = int(active_sids.size());
      sc.n_bend = int(active_bids.size());
      const size_t n_struct = size_t(sc.n_stretch + sc.n_bend);
      sc.edges.resize(n_struct);
      sc.cids.resize(n_struct);
      sc.pt0.resize(n_struct);
      sc.pt1.resize(n_struct);
      sc.stiff.resize(n_struct);
      sc.damp.resize(n_struct);
      sc.restl.resize(n_struct);
      sc.brk.resize(n_struct);
      sc.cname.resize(n_struct);
      sc.ctype.resize(n_struct);
      sc.ctag.resize(n_struct);

      const MStringProperty stretch_ms = make_vellum_mstring("stretch");
      const MStringProperty bend_ms = make_vellum_mstring("bend");
      const MStringProperty empty_ms = make_vellum_mstring("");
      Array<MStringProperty> body_tag_ms(state->bodies.size());
      for (const int bi : IndexRange(state->bodies.size())) {
        body_tag_ms[bi] = make_vellum_mstring(state->bodies[bi].tag);
      }

      constexpr int kStretchCidBit = (1 << 28);
      threading::parallel_for(IndexRange(sc.n_stretch), 1024, [&](const IndexRange r) {
        for (const int i : r) {
          const int si = active_sids[i];
          const XpbdEdgeConstraint &se = state->xpbd_edges[si];
          sc.edges[i] = int2(se.v0, se.v1);
          sc.cids[i] = kStretchCidBit | (si + 1);
          sc.pt0[i] = se.v0;
          sc.pt1[i] = se.v1;
          sc.stiff[i] = se.stiffness;
          sc.damp[i] = se.damping_ratio;
          sc.restl[i] = se.rest_length;
          sc.brk[i] = se.break_threshold;
          sc.cname[i] = stretch_ms;
          sc.ctype[i] = stretch_ms;
          sc.ctag[i] = (se.body_index >= 0 && se.body_index < int(body_tag_ms.size())) ?
                           body_tag_ms[se.body_index] :
                           empty_ms;
        }
      });

      constexpr int kBendCidBit = (2 << 28);
      threading::parallel_for(IndexRange(sc.n_bend), 1024, [&](const IndexRange r) {
        for (const int i : r) {
          const int dst_i = sc.n_stretch + i;
          const int bi = active_bids[i];
          const XpbdBendConstraint &sb = state->xpbd_bends[bi];
          sc.edges[dst_i] = int2(sb.v0, sb.v1);
          sc.cids[dst_i] = kBendCidBit | (bi + 1);
          sc.pt0[dst_i] = sb.v0;
          sc.pt1[dst_i] = sb.v1;
          sc.stiff[dst_i] = sb.stiffness;
          sc.damp[dst_i] = sb.damping_ratio;
          sc.restl[dst_i] = sb.rest_angle_rad;
          sc.brk[dst_i] = 0.0f;
          sc.cname[dst_i] = bend_ms;
          sc.ctype[dst_i] = bend_ms;
          sc.ctag[dst_i] = (sb.body_index >= 0 && sb.body_index < int(body_tag_ms.size())) ?
                               body_tag_ms[sb.body_index] :
                               empty_ms;
        }
      });
      sc.valid = true;
    }

    const int n_bilat = int(active_cids.size());
    const int n_struct = sc.n_stretch + sc.n_bend;
    const int ne = n_bilat + n_struct;
    if (ne > 0) {
      const int nv = n_pos + int(state->cached_constraints_anchor_cids.size());
      Mesh *cm = BKE_mesh_new_nomain(nv, ne, 0, 0);
      MutableSpan<float3> cpos = cm->vert_positions_for_write();
      MutableSpan<int2> cedges = cm->edges_for_write();
      cpos.slice(0, n_pos).copy_from(state->pos);
      for (const int ak : IndexRange(state->cached_constraints_anchor_cids.size())) {
        cpos[n_pos + ak] = state->constraints[state->cached_constraints_anchor_cids[ak]].target_pos;
      }

      bke::MutableAttributeAccessor cattrs = cm->attributes_for_write();
      auto cid_w = cattrs.lookup_or_add_for_write_span<int>("vellum_cid", bke::AttrDomain::Edge);
      auto pt0_w = cattrs.lookup_or_add_for_write_span<int>("pt0", bke::AttrDomain::Edge);
      auto pt1_w = cattrs.lookup_or_add_for_write_span<int>("pt1", bke::AttrDomain::Edge);
      auto stiff_w = cattrs.lookup_or_add_for_write_span<float>("stiffness",
                                                                bke::AttrDomain::Edge);
      auto damp_w = cattrs.lookup_or_add_for_write_span<float>("damping", bke::AttrDomain::Edge);
      auto restl_w = cattrs.lookup_or_add_for_write_span<float>("restlength",
                                                                bke::AttrDomain::Edge);
      auto brk_w = cattrs.lookup_or_add_for_write_span<float>("breakthreshold",
                                                              bke::AttrDomain::Edge);
      auto cname_w = cattrs.lookup_or_add_for_write_span<MStringProperty>("constraint_name",
                                                                          bke::AttrDomain::Edge);
      auto ctype_w = cattrs.lookup_or_add_for_write_span<MStringProperty>("constraint_type",
                                                                          bke::AttrDomain::Edge);
      auto ctag_w = cattrs.lookup_or_add_for_write_span<MStringProperty>("body_tag",
                                                                         bke::AttrDomain::Edge);

      int anchor_cursor = 0;
      for (const int i : IndexRange(n_bilat)) {
        const int ci = active_cids[i];
        const BilateralConstraint &bc = state->constraints[ci];
        const int v1_idx = (bc.v1 >= 0 && bc.v1 < n_pos) ? bc.v1 : (n_pos + anchor_cursor++);
        cedges[i] = int2(bc.v0, v1_idx);
        if (cid_w) {
          cid_w.span[i] = ci + 1;
        }
        if (pt0_w) {
          pt0_w.span[i] = bc.v0;
        }
        if (pt1_w) {
          pt1_w.span[i] = bc.v1;
        }
        if (stiff_w) {
          stiff_w.span[i] = bc.stiffness;
        }
        if (damp_w) {
          damp_w.span[i] = bc.damping;
        }
        if (restl_w) {
          restl_w.span[i] = bc.rest_length;
        }
        if (brk_w) {
          brk_w.span[i] = bc.breakable ? bc.break_threshold : 0.0f;
        }
        if (cname_w) {
          cname_w.span[i] = make_vellum_mstring(bc.constraint_name);
        }
        if (ctype_w) {
          ctype_w.span[i] = make_vellum_mstring(vellum_constraint_kind_name(bc.kind));
        }
        if (ctag_w) {
          const int b0 = (bc.v0 >= 0 && bc.v0 < int(state->body_id.size())) ?
                             state->body_id[bc.v0] :
                             -1;
          ctag_w.span[i] = make_vellum_mstring(
              (b0 >= 0 && b0 < int(state->bodies.size())) ? state->bodies[b0].tag : "");
        }
      }

      if (n_struct > 0) {
        threading::parallel_for(IndexRange(n_struct), 2048, [&](const IndexRange r) {
          const int dst_off = n_bilat + int(r.first());
          const int src_off = int(r.first());
          const int cnt = int(r.size());
          cedges.slice(dst_off, cnt).copy_from(Span<int2>(sc.edges.data() + src_off, cnt));
          if (cid_w) {
            cid_w.span.slice(dst_off, cnt).copy_from(Span<int>(sc.cids.data() + src_off, cnt));
          }
          if (pt0_w) {
            pt0_w.span.slice(dst_off, cnt).copy_from(Span<int>(sc.pt0.data() + src_off, cnt));
          }
          if (pt1_w) {
            pt1_w.span.slice(dst_off, cnt).copy_from(Span<int>(sc.pt1.data() + src_off, cnt));
          }
          if (stiff_w) {
            stiff_w.span.slice(dst_off, cnt).copy_from(Span<float>(sc.stiff.data() + src_off, cnt));
          }
          if (damp_w) {
            damp_w.span.slice(dst_off, cnt).copy_from(Span<float>(sc.damp.data() + src_off, cnt));
          }
          if (restl_w) {
            restl_w.span.slice(dst_off, cnt).copy_from(Span<float>(sc.restl.data() + src_off, cnt));
          }
          if (brk_w) {
            brk_w.span.slice(dst_off, cnt).copy_from(Span<float>(sc.brk.data() + src_off, cnt));
          }
          if (cname_w) {
            cname_w.span.slice(dst_off, cnt)
                .copy_from(Span<MStringProperty>(sc.cname.data() + src_off, cnt));
          }
          if (ctype_w) {
            ctype_w.span.slice(dst_off, cnt)
                .copy_from(Span<MStringProperty>(sc.ctype.data() + src_off, cnt));
          }
          if (ctag_w) {
            ctag_w.span.slice(dst_off, cnt)
                .copy_from(Span<MStringProperty>(sc.ctag.data() + src_off, cnt));
          }
        });
      }

      cid_w.finish();
      pt0_w.finish();
      pt1_w.finish();
      stiff_w.finish();
      damp_w.finish();
      restl_w.finish();
      brk_w.finish();
      cname_w.finish();
      ctype_w.finish();
      ctag_w.finish();
      state->cached_constraints_geo = bke::GeometrySet::from_mesh(cm);
    }
    state->constraints_cache_dirty = false;
  }

  bke::GeometrySet out;
  if (!state->cached_constraints_geo.is_empty()) {
    out = state->cached_constraints_geo;
    if (Mesh *cm = out.get_mesh_for_write()) {
      MutableSpan<float3> cpos = cm->vert_positions_for_write();
      const int copy_n = std::min(int(cpos.size()), n_pos);
      if (copy_n > 0) {
        cpos.slice(0, copy_n).copy_from(state->pos.as_span().slice(0, copy_n));
      }
      const int n_anc = int(state->cached_constraints_anchor_cids.size());
      for (int ak = 0; ak < n_anc && (n_pos + ak) < int(cpos.size()); ++ak) {
        const int ci = state->cached_constraints_anchor_cids[ak];
        if (ci >= 0 && ci < int(state->constraints.size())) {
          cpos[n_pos + ak] = state->constraints[ci].target_pos;
        }
      }
      cm->tag_positions_changed();
    }
  }
  return out;
}

bke::GeometrySet build_initial_deformable_constraints_geometry(
    const Span<DeformableBodyDesc> bodies,
    const Span<DeformableConstraintDesc> constraints)
{
  using namespace deformable;
  if (bodies.is_empty()) {
    return bke::GeometrySet();
  }
  const uint64_t topo_hash = hash_bodies_topology(bodies, constraints);
  static std::mutex s_init_cons_mutex;
  static uint64_t s_cached_hash = 0;
  static bool s_cached_valid = false;
  static bke::GeometrySet s_cached_geo;
  {
    std::lock_guard<std::mutex> lock(s_init_cons_mutex);
    if (s_cached_valid && s_cached_hash == topo_hash) {
      return s_cached_geo;
    }
  }

  UnifiedDeformableState st;
  assemble_unified_state(st, bodies, constraints);

  const int n_pos = int(st.pos.size());
  Vector<int> active_cids;
  Vector<int> active_sids;
  Vector<int> active_bids;
  Vector<int> anchor_cids;
  active_cids.reserve(st.constraints.size());
  active_sids.reserve(st.xpbd_edges.size());
  active_bids.reserve(st.xpbd_bends.size());

  for (const int ci : IndexRange(st.constraints.size())) {
    const BilateralConstraint &bc = st.constraints[ci];
    if (!bc.user_disabled && !bc.broken && bc.v0 >= 0 && bc.v0 < n_pos) {
      active_cids.append(ci);
      if (bc.v1 < 0 || bc.v1 >= n_pos) {
        anchor_cids.append(ci);
      }
    }
  }
  for (const int si : IndexRange(st.xpbd_edges.size())) {
    const XpbdEdgeConstraint &se = st.xpbd_edges[si];
    if ((se.flags & 1) == 0 && se.v0 >= 0 && se.v0 < n_pos && se.v1 >= 0 && se.v1 < n_pos) {
      active_sids.append(si);
    }
  }
  for (const int bi : IndexRange(st.xpbd_bends.size())) {
    const XpbdBendConstraint &sb = st.xpbd_bends[bi];
    if (sb.active != 0 && sb.v0 >= 0 && sb.v0 < n_pos && sb.v1 >= 0 && sb.v1 < n_pos) {
      active_bids.append(bi);
    }
  }

  const int n_bilat = int(active_cids.size());
  const int n_stretch = int(active_sids.size());
  const int n_bend = int(active_bids.size());
  const int ne = n_bilat + n_stretch + n_bend;
  if (ne <= 0 || n_pos <= 0) {
    /* Cache empty result too (e.g. Tet Softbody / Grains) so it NEVER re-runs TetGen! */
    std::lock_guard<std::mutex> lock(s_init_cons_mutex);
    s_cached_hash = topo_hash;
    s_cached_valid = true;
    s_cached_geo.clear();
    return bke::GeometrySet();
  }

  const int nv = n_pos + int(anchor_cids.size());
  Mesh *cm = BKE_mesh_new_nomain(nv, ne, 0, 0);
  MutableSpan<float3> cpos = cm->vert_positions_for_write();
  MutableSpan<int2> cedges = cm->edges_for_write();
  cpos.slice(0, n_pos).copy_from(st.pos);
  for (const int ak : IndexRange(anchor_cids.size())) {
    cpos[n_pos + ak] = st.constraints[anchor_cids[ak]].target_pos;
  }

  bke::MutableAttributeAccessor cattrs = cm->attributes_for_write();
  auto cid_w = cattrs.lookup_or_add_for_write_span<int>("vellum_cid", bke::AttrDomain::Edge);
  auto pt0_w = cattrs.lookup_or_add_for_write_span<int>("pt0", bke::AttrDomain::Edge);
  auto pt1_w = cattrs.lookup_or_add_for_write_span<int>("pt1", bke::AttrDomain::Edge);
  auto stiff_w = cattrs.lookup_or_add_for_write_span<float>("stiffness", bke::AttrDomain::Edge);
  auto damp_w = cattrs.lookup_or_add_for_write_span<float>("damping", bke::AttrDomain::Edge);
  auto restl_w = cattrs.lookup_or_add_for_write_span<float>("restlength", bke::AttrDomain::Edge);
  auto brk_w = cattrs.lookup_or_add_for_write_span<float>("breakthreshold", bke::AttrDomain::Edge);
  auto cname_w = cattrs.lookup_or_add_for_write_span<MStringProperty>("constraint_name",
                                                                      bke::AttrDomain::Edge);
  auto ctype_w = cattrs.lookup_or_add_for_write_span<MStringProperty>("constraint_type",
                                                                      bke::AttrDomain::Edge);
  auto ctag_w = cattrs.lookup_or_add_for_write_span<MStringProperty>("body_tag",
                                                                     bke::AttrDomain::Edge);
  const MStringProperty stretch_ms = make_vellum_mstring("stretch");
  const MStringProperty bend_ms = make_vellum_mstring("bend");

  int anchor_cursor = 0;
  for (const int i : IndexRange(n_bilat)) {
    const int ci = active_cids[i];
    const BilateralConstraint &bc = st.constraints[ci];
    const int v1_idx = (bc.v1 >= 0 && bc.v1 < n_pos) ? bc.v1 : (n_pos + anchor_cursor++);
    cedges[i] = int2(bc.v0, v1_idx);
    if (cid_w) {
      cid_w.span[i] = ci + 1;
    }
    if (pt0_w) {
      pt0_w.span[i] = bc.v0;
    }
    if (pt1_w) {
      pt1_w.span[i] = bc.v1;
    }
    if (stiff_w) {
      stiff_w.span[i] = bc.stiffness;
    }
    if (damp_w) {
      damp_w.span[i] = bc.damping;
    }
    if (restl_w) {
      restl_w.span[i] = bc.rest_length;
    }
    if (brk_w) {
      brk_w.span[i] = bc.breakable ? bc.break_threshold : 0.0f;
    }
    if (cname_w) {
      cname_w.span[i] = make_vellum_mstring(bc.constraint_name);
    }
    if (ctype_w) {
      ctype_w.span[i] = make_vellum_mstring(vellum_constraint_kind_name(bc.kind));
    }
    if (ctag_w) {
      const int b0 = (bc.v0 >= 0 && bc.v0 < int(st.body_id.size())) ? st.body_id[bc.v0] : -1;
      ctag_w.span[i] = make_vellum_mstring(
          (b0 >= 0 && b0 < int(st.bodies.size())) ? st.bodies[b0].tag : "");
    }
  }

  constexpr int kStretchCidBit = (1 << 28);
  threading::parallel_for(IndexRange(n_stretch), 1024, [&](const IndexRange r) {
    for (const int i : r) {
      const int ei = n_bilat + i;
      const int si = active_sids[i];
      const XpbdEdgeConstraint &se = st.xpbd_edges[si];
      cedges[ei] = int2(se.v0, se.v1);
      if (cid_w) {
        cid_w.span[ei] = kStretchCidBit | (si + 1);
      }
      if (pt0_w) {
        pt0_w.span[ei] = se.v0;
      }
      if (pt1_w) {
        pt1_w.span[ei] = se.v1;
      }
      if (stiff_w) {
        stiff_w.span[ei] = se.stiffness;
      }
      if (damp_w) {
        damp_w.span[ei] = se.damping_ratio;
      }
      if (restl_w) {
        restl_w.span[ei] = se.rest_length;
      }
      if (brk_w) {
        brk_w.span[ei] = se.break_threshold;
      }
      if (cname_w) {
        cname_w.span[ei] = stretch_ms;
      }
      if (ctype_w) {
        ctype_w.span[ei] = stretch_ms;
      }
      if (ctag_w) {
        ctag_w.span[ei] = make_vellum_mstring(
            (se.body_index >= 0 && se.body_index < int(st.bodies.size())) ?
                st.bodies[se.body_index].tag :
                "");
      }
    }
  });

  constexpr int kBendCidBit = (2 << 28);
  threading::parallel_for(IndexRange(n_bend), 1024, [&](const IndexRange r) {
    for (const int i : r) {
      const int ei = n_bilat + n_stretch + i;
      const int bi = active_bids[i];
      const XpbdBendConstraint &sb = st.xpbd_bends[bi];
      cedges[ei] = int2(sb.v0, sb.v1);
      if (cid_w) {
        cid_w.span[ei] = kBendCidBit | (bi + 1);
      }
      if (pt0_w) {
        pt0_w.span[ei] = sb.v0;
      }
      if (pt1_w) {
        pt1_w.span[ei] = sb.v1;
      }
      if (stiff_w) {
        stiff_w.span[ei] = sb.stiffness;
      }
      if (damp_w) {
        damp_w.span[ei] = sb.damping_ratio;
      }
      if (restl_w) {
        restl_w.span[ei] = sb.rest_angle_rad;
      }
      if (brk_w) {
        brk_w.span[ei] = 0.0f;
      }
      if (cname_w) {
        cname_w.span[ei] = bend_ms;
      }
      if (ctype_w) {
        ctype_w.span[ei] = bend_ms;
      }
      if (ctag_w) {
        ctag_w.span[ei] = make_vellum_mstring(
            (sb.body_index >= 0 && sb.body_index < int(st.bodies.size())) ?
                st.bodies[sb.body_index].tag :
                "");
      }
    }
  });

  cid_w.finish();
  pt0_w.finish();
  pt1_w.finish();
  stiff_w.finish();
  damp_w.finish();
  restl_w.finish();
  brk_w.finish();
  cname_w.finish();
  ctype_w.finish();
  ctag_w.finish();

  bke::GeometrySet out = bke::GeometrySet::from_mesh(cm);
  {
    std::lock_guard<std::mutex> lock(s_init_cons_mutex);
    s_cached_hash = topo_hash;
    s_cached_valid = true;
    s_cached_geo = out;
  }
  return out;
}


}  // namespace blender::geometry
