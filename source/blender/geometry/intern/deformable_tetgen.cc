/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Fast BCC (Body-Centered Cubic) lattice tetrahedralization for Softbody FEM,
 * barycentric surface cage binding, and deformable post-processing (cage deform,
 * Taubin smoothing, thickness extrusion).
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_index_range.hh"
#include "BLI_map.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "BKE_attribute.hh"
#include "BKE_bvhutils.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_edges.hh"

#include "DNA_mesh_types.h"

#include "GEO_deformable_solver.hh"
#include "deformable_types.hh"

namespace blender::geometry {

static bool point_inside_mesh_raycast(const bke::BVHTreeFromMesh &bvh, const float3 &p)
{
  /* Cast a slightly tilted ray to avoid hitting axis-aligned edges/vertices. */
  const float3 dir = math::normalize(float3(0.314159f, 0.728318f, 0.609123f));
  float3 origin = p;
  int hits = 0;
  for (int guard = 0; guard < 64; ++guard) {
    BVHTreeRayHit hit;
    hit.index = -1;
    hit.dist = 1e30f;
    if (BLI_bvhtree_ray_cast(bvh.tree,
                             origin,
                             dir,
                             0.0f,
                             &hit,
                             bvh.raycast_callback,
                             const_cast<bke::BVHTreeFromMesh *>(&bvh)) == -1)
    {
      break;
    }
    ++hits;
    origin = origin + dir * (hit.dist + 1e-4f);
  }
  return (hits & 1) != 0;
}

static float4 compute_tet_barycentric(const float3 &p,
                                      const float3 &a,
                                      const float3 &b,
                                      const float3 &c,
                                      const float3 &d)
{
  const float3 vap = p - a;
  const float3 vbp = p - b;
  const float3 vab = b - a;
  const float3 vac = c - a;
  const float3 vad = d - a;
  const float3 vbc = c - b;
  const float3 vbd = d - b;

  const float va6 = math::dot(vbp, math::cross(vbd, vbc));
  const float vb6 = math::dot(vap, math::cross(vac, vad));
  const float vc6 = math::dot(vap, math::cross(vad, vab));
  const float vd6 = math::dot(vap, math::cross(vab, vac));
  const float v6 = math::dot(vab, math::cross(vac, vad));
  const float inv_v6 = (std::abs(v6) > 1e-12f) ? (1.0f / v6) : 0.0f;
  return float4(va6 * inv_v6, vb6 * inv_v6, vc6 * inv_v6, vd6 * inv_v6);
}

TetrahedralizeResult tetrahedralize_surface_mesh(const bke::GeometrySet &surface_geo,
                                                 const TetrahedralizeOptions &options)
{
  TetrahedralizeResult result;
  const Mesh *src_mesh = surface_geo.get_mesh();
  if (!src_mesh || src_mesh->verts_num < 4 || src_mesh->faces_num < 1) {
    return result;
  }

  const Span<float3> src_pos = src_mesh->vert_positions();
  const std::optional<Bounds<float3>> bounds_opt = bounds::min_max(src_pos);
  if (!bounds_opt.has_value()) {
    return result;
  }

  const float h = std::max(options.voxel_size, 1e-3f);
  const float3 pad_eps = float3(h * 0.02f);
  const float3 bmin = bounds_opt->min - pad_eps;
  const float3 bmax = bounds_opt->max + pad_eps;
  const float3 extent = bmax - bmin;

  const int nx = std::clamp(int(std::ceil(extent.x / h)) + 1, 2, 64);
  const int ny = std::clamp(int(std::ceil(extent.y / h)) + 1, 2, 64);
  const int nz = std::clamp(int(std::ceil(extent.z / h)) + 1, 2, 64);
  const float3 step(extent.x / float(nx - 1), extent.y / float(ny - 1), extent.z / float(nz - 1));

  bke::BVHTreeFromMesh bvh = src_mesh->bvh_corner_tris();

  /* Pass 1: Parallel voxel inside/intersecting-surface classification (read-only BVH queries). */
  const int cx_n = nx - 1;
  const int cy_n = ny - 1;
  const int cz_n = nz - 1;
  const int total_cells = cx_n * cy_n * cz_n;
  Array<uint8_t> keep_cell(total_cells, 0);
  const float3 half_pad = step * 0.60f;
  const float surface_pad_sq = math::length_squared(half_pad);

  threading::parallel_for(IndexRange(total_cells), 256, [&](const IndexRange range) {
    for (const int cid : range) {
      const int iz = cid / (cx_n * cy_n);
      const int rem = cid - iz * (cx_n * cy_n);
      const int iy = rem / cx_n;
      const int ix = rem - iy * cx_n;
      const float3 center = bmin + float3((ix + 0.5f) * step.x,
                                          (iy + 0.5f) * step.y,
                                          (iz + 0.5f) * step.z);
      bool keep = point_inside_mesh_raycast(bvh, center);
      if (!keep) {
        BVHTreeNearest nearest = {};
        nearest.index = -1;
        nearest.dist_sq = surface_pad_sq;
        if (BLI_bvhtree_find_nearest(
                bvh.tree, center, &nearest, bvh.nearest_callback, &bvh) != -1)
        {
          const float3 cp(nearest.co);
          if (std::fabs(cp.x - center.x) <= half_pad.x &&
              std::fabs(cp.y - center.y) <= half_pad.y &&
              std::fabs(cp.z - center.z) <= half_pad.z)
          {
            keep = true;
          }
        }
      }
      keep_cell[cid] = keep ? 1 : 0;
    }
  });

  /* Pass 2: Fast flat-array vertex emission and 5-tetrahedron Kuhn decomposition. */
  Vector<float3> tet_verts;
  Array<int> grid_to_vert(nx * ny * nz, -1);
  auto get_or_add_grid_vert = [&](const int ix, const int iy, const int iz) -> int {
    const int flat = (iz * ny + iy) * nx + ix;
    int idx = grid_to_vert[flat];
    if (idx < 0) {
      idx = int(tet_verts.size());
      grid_to_vert[flat] = idx;
      tet_verts.append(bmin + float3(ix * step.x, iy * step.y, iz * step.z));
    }
    return idx;
  };

  Vector<int4> tets;
  for (int iz = 0; iz < cz_n; ++iz) {
    for (int iy = 0; iy < cy_n; ++iy) {
      for (int ix = 0; ix < cx_n; ++ix) {
        if (!keep_cell[(iz * cy_n + iy) * cx_n + ix]) {
          continue;
        }

        const int v000 = get_or_add_grid_vert(ix, iy, iz);
        const int v100 = get_or_add_grid_vert(ix + 1, iy, iz);
        const int v010 = get_or_add_grid_vert(ix, iy + 1, iz);
        const int v110 = get_or_add_grid_vert(ix + 1, iy + 1, iz);
        const int v001 = get_or_add_grid_vert(ix, iy, iz + 1);
        const int v101 = get_or_add_grid_vert(ix + 1, iy, iz + 1);
        const int v011 = get_or_add_grid_vert(ix, iy + 1, iz + 1);
        const int v111 = get_or_add_grid_vert(ix + 1, iy + 1, iz + 1);

        if (((ix + iy + iz) & 1) == 0) {
          tets.append(int4(v000, v100, v110, v101));
          tets.append(int4(v000, v110, v010, v011));
          tets.append(int4(v000, v001, v101, v011));
          tets.append(int4(v111, v110, v101, v011));
          tets.append(int4(v000, v110, v101, v011));
        }
        else {
          tets.append(int4(v100, v110, v010, v111));
          tets.append(int4(v100, v000, v010, v001));
          tets.append(int4(v100, v101, v111, v001));
          tets.append(int4(v011, v010, v001, v111));
          tets.append(int4(v100, v010, v001, v111));
        }
      }
    }
  }

  /* Inversion-safe conforming snap for exterior cage vertices so softbodies rest flush on
   * ground/colliders instead of hovering on an inflated voxel border. */
  if (options.surface_conforming && bvh.tree && !tets.is_empty()) {
    const int num_v = int(tet_verts.size());
    const int num_t = int(tets.size());
    Array<uint8_t> is_outside(num_v, 0);
    Array<float3> nearest_pt(num_v, float3(0.0f));
    threading::parallel_for(IndexRange(num_v), 256, [&](const IndexRange range) {
      for (const int vi : range) {
        const float3 &p = tet_verts[vi];
        if (!point_inside_mesh_raycast(bvh, p)) {
          BVHTreeNearest nearest = {};
          nearest.index = -1;
          nearest.dist_sq = 1e30f;
          if (BLI_bvhtree_find_nearest(
                  bvh.tree, p, &nearest, bvh.nearest_callback, &bvh) != -1)
          {
            is_outside[vi] = 1;
            nearest_pt[vi] = float3(nearest.co);
          }
        }
      }
    });

    auto tet_signed_vol6 = [&](const int4 &t, const int vi_override, const float3 &p_override) {
      const float3 p0 = (t.x == vi_override) ? p_override : tet_verts[t.x];
      const float3 p1 = (t.y == vi_override) ? p_override : tet_verts[t.y];
      const float3 p2 = (t.z == vi_override) ? p_override : tet_verts[t.z];
      const float3 p3 = (t.w == vi_override) ? p_override : tet_verts[t.w];
      return math::dot(p1 - p0, math::cross(p2 - p0, p3 - p0));
    };

    Array<float> init_vol6(num_t, 0.0f);
    Array<int> v_tet_count(num_v, 0);
    for (int ti = 0; ti < num_t; ++ti) {
      const int4 &t = tets[ti];
      init_vol6[ti] = tet_signed_vol6(t, -1, float3(0.0f));
      v_tet_count[t.x]++;
      v_tet_count[t.y]++;
      v_tet_count[t.z]++;
      v_tet_count[t.w]++;
    }
    Array<int> v_tet_off(num_v + 1, 0);
    for (int vi = 0; vi < num_v; ++vi) {
      v_tet_off[vi + 1] = v_tet_off[vi] + v_tet_count[vi];
    }
    Array<int> v_tet_idx(v_tet_off[num_v]);
    Array<int> cursor(num_v, 0);
    for (int ti = 0; ti < num_t; ++ti) {
      const int4 &t = tets[ti];
      v_tet_idx[v_tet_off[t.x] + cursor[t.x]++] = ti;
      v_tet_idx[v_tet_off[t.y] + cursor[t.y]++] = ti;
      v_tet_idx[v_tet_off[t.z] + cursor[t.z]++] = ti;
      v_tet_idx[v_tet_off[t.w] + cursor[t.w]++] = ti;
    }

    /* Four damped passes shrink exterior vertices smoothly in lockstep (~94% toward surface)
     * while strictly preserving every incident tet's orientation and >= 15% of rest volume. */
    constexpr float kStepFracs[4] = {1.0f, 0.7f, 0.4f, 0.2f};
    for (int pass = 0; pass < 4; ++pass) {
      for (int vi = 0; vi < num_v; ++vi) {
        if (!is_outside[vi]) {
          continue;
        }
        const float3 p_cur = tet_verts[vi];
        const float3 delta = (nearest_pt[vi] - p_cur) * 0.50f;
        if (math::length_squared(delta) <= 1e-10f) {
          continue;
        }
        const int s = v_tet_off[vi];
        const int e = v_tet_off[vi + 1];
        for (const float frac : kStepFracs) {
          const float3 p_try = p_cur + delta * frac;
          bool valid = true;
          for (int k = s; k < e; ++k) {
            const int ti = v_tet_idx[k];
            const float v0 = init_vol6[ti];
            if (std::fabs(v0) <= 1e-12f) {
              continue;
            }
            const float v1 = tet_signed_vol6(tets[ti], vi, p_try);
            if (v1 * v0 <= 0.0f || std::fabs(v1) < std::max(0.15f * std::fabs(v0), 1e-8f)) {
              valid = false;
              break;
            }
          }
          if (valid) {
            tet_verts[vi] = p_try;
            break;
          }
        }
      }
    }
  }

  /* bvh is RAII-owned by src_mesh / bke::BVHTreeFromMesh. */

  if (tets.is_empty()) {
    return result;
  }

  /* Build Blender Mesh representing the tetrahedral cage (boundary + internal faces as tris
   * and a custom face/corner attribute storing tet indices for direct Softbody FEM ingestion). */
  Vector<int3> tri_faces;
  tri_faces.reserve(tets.size() * 4);
  for (const int4 &t : tets) {
    tri_faces.append(int3(t.x, t.y, t.z));
    tri_faces.append(int3(t.x, t.z, t.w));
    tri_faces.append(int3(t.x, t.w, t.y));
    tri_faces.append(int3(t.y, t.w, t.z));
  }

  Mesh *tet_mesh = BKE_mesh_new_nomain(
      int(tet_verts.size()), 0, int(tri_faces.size()), int(tri_faces.size() * 3));
  tet_mesh->vert_positions_for_write().copy_from(tet_verts);
  MutableSpan<int> face_offsets = tet_mesh->face_offsets_for_write();
  MutableSpan<int> corner_verts = tet_mesh->corner_verts_for_write();
  for (const int fi : IndexRange(tri_faces.size())) {
    face_offsets[fi] = fi * 3;
    corner_verts[fi * 3 + 0] = tri_faces[fi].x;
    corner_verts[fi * 3 + 1] = tri_faces[fi].y;
    corner_verts[fi * 3 + 2] = tri_faces[fi].z;
  }
  face_offsets.last() = int(tri_faces.size() * 3);
  bke::mesh_calc_edges(*tet_mesh, false, false);

  /* Store tet ID on every face (4 consecutive faces per tet) so Softbody Solver recovers exact tets. */
  bke::MutableAttributeAccessor attrs = tet_mesh->attributes_for_write();
  if (auto tet_id_attr = attrs.lookup_or_add_for_write_span<int>(
          "deformable_tet_id", bke::AttrDomain::Face))
  {
    for (const int fi : IndexRange(tri_faces.size())) {
      tet_id_attr.span[fi] = fi / 4;
    }
    tet_id_attr.finish();
  }

  result.tet_mesh = bke::GeometrySet::from_mesh(tet_mesh);
  result.tet_count = int(tets.size());
  result.vertex_count = int(tet_verts.size());
  return result;
}

bke::GeometrySet deformable_post_process(const bke::GeometrySet &sim_geo,
                                         const bke::GeometrySet &render_mesh_geo,
                                         const DeformablePostProcessOptions &options)
{
  bke::GeometrySet out = (options.apply_cage_deform && render_mesh_geo.has_mesh()) ?
                             render_mesh_geo :
                             sim_geo;
  if (!out.has_mesh()) {
    return out;
  }

  Mesh *mesh = out.get_mesh_for_write();
  if (!mesh || mesh->verts_num == 0) {
    return out;
  }

  /* Exact tetrahedral barycentric cage deform with k=4 Shepard IDW fallback outside cage. */
  if (options.apply_cage_deform && sim_geo.has_mesh() && render_mesh_geo.has_mesh()) {
    const Mesh *cage = sim_geo.get_mesh();
    const Span<float3> cage_pos = cage->vert_positions();
    const auto rest_attr = cage->attributes().lookup<float3>("rest_position",
                                                             bke::AttrDomain::Point);
    if (rest_attr && cage_pos.size() >= 4) {
      const VArraySpan<float3> cage_rest(rest_attr.varray);
      MutableSpan<float3> render_pos = mesh->vert_positions_for_write();

      struct RestTet {
        int v[4];
        float3 bmin;
        float3 bmax;
      };
      Vector<RestTet> rest_tets;
      const auto tet_id_attr = cage->attributes().lookup<int>("deformable_tet_id",
                                                              bke::AttrDomain::Face);
      if (tet_id_attr && cage->faces_num >= 4) {
        const OffsetIndices<int> faces = cage->faces();
        const Span<int> cverts = cage->corner_verts();
        const int num_tets = cage->faces_num / 4;
        rest_tets.reserve(num_tets);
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
            float3 tbmin = math::min(math::min(cage_rest[tv[0]], cage_rest[tv[1]]),
                                     math::min(cage_rest[tv[2]], cage_rest[tv[3]]));
            float3 tbmax = math::max(math::max(cage_rest[tv[0]], cage_rest[tv[1]]),
                                     math::max(cage_rest[tv[2]], cage_rest[tv[3]]));
            const float pad = math::length(tbmax - tbmin) * 0.15f;
            tbmin -= float3(pad);
            tbmax += float3(pad);
            rest_tets.append(RestTet{{tv[0], tv[1], tv[2], tv[3]}, tbmin, tbmax});
          }
        }
      }

      for (const int vi : IndexRange(render_pos.size())) {
        const float3 p = render_pos[vi];
        bool bound = false;
        if (!rest_tets.is_empty()) {
          float best_min_b = -0.25f;
          float4 best_b(0.0f);
          int best_ti = -1;
          for (const int ti : IndexRange(rest_tets.size())) {
            const RestTet &rt = rest_tets[ti];
            if (p.x < rt.bmin.x || p.x > rt.bmax.x || p.y < rt.bmin.y || p.y > rt.bmax.y ||
                p.z < rt.bmin.z || p.z > rt.bmax.z)
            {
              continue;
            }
            const float4 b = compute_tet_barycentric(
                p, cage_rest[rt.v[0]], cage_rest[rt.v[1]], cage_rest[rt.v[2]], cage_rest[rt.v[3]]);
            if (b.x + b.y + b.z + b.w < 0.5f) {
              continue;
            }
            const float min_b = math::min(math::min(b.x, b.y), math::min(b.z, b.w));
            if (min_b > best_min_b) {
              best_min_b = min_b;
              best_b = b;
              best_ti = ti;
              if (min_b >= -1e-4f) {
                break;
              }
            }
          }
          if (best_ti >= 0) {
            const RestTet &rt = rest_tets[best_ti];
            render_pos[vi] = cage_pos[rt.v[0]] * best_b.x + cage_pos[rt.v[1]] * best_b.y +
                             cage_pos[rt.v[2]] * best_b.z + cage_pos[rt.v[3]] * best_b.w;
            bound = true;
          }
        }
        if (!bound) {
          float3 disp_accum(0.0f);
          float w_sum = 0.0f;
          int best_idx[4] = {-1, -1, -1, -1};
          float best_d2[4] = {1e30f, 1e30f, 1e30f, 1e30f};
          for (const int ci : IndexRange(cage_rest.size())) {
            const float d2 = math::distance_squared(p, cage_rest[ci]);
            if (d2 < best_d2[3]) {
              best_d2[3] = d2;
              best_idx[3] = ci;
              for (int k = 3; k > 0 && best_d2[k] < best_d2[k - 1]; --k) {
                std::swap(best_d2[k], best_d2[k - 1]);
                std::swap(best_idx[k], best_idx[k - 1]);
              }
            }
          }
          for (int k = 0; k < 4; ++k) {
            if (best_idx[k] >= 0) {
              const float w = 1.0f / (best_d2[k] + 1e-6f);
              disp_accum += (cage_pos[best_idx[k]] - cage_rest[best_idx[k]]) * w;
              w_sum += w;
            }
          }
          if (w_sum > 0.0f) {
            render_pos[vi] = p + disp_accum / w_sum;
          }
        }
      }
    }
  }

  /* Optional post-sim Detangle normal-separation polish (Houdini Vellum Post-Process Detangle). */
  if (options.detangle_iterations > 0 && mesh->verts_num > 0 && mesh->edges_num > 0) {
    MutableSpan<float3> pos = mesh->vert_positions_for_write();
    const Span<int2> edges = mesh->edges();
    const int n = mesh->verts_num;
    Array<float3> avg_pos(n);
    Array<int> deg(n);
    for (int it = 0; it < options.detangle_iterations; ++it) {
      mesh->tag_positions_changed();
      const Span<float3> vn = mesh->vert_normals();
      avg_pos.fill(float3(0.0f));
      deg.fill(0);
      for (const int2 &e : edges) {
        avg_pos[e[0]] += pos[e[1]];
        avg_pos[e[1]] += pos[e[0]];
        deg[e[0]]++;
        deg[e[1]]++;
      }
      for (const int i : IndexRange(n)) {
        if (deg[i] > 0) {
          const float3 lap = (avg_pos[i] / float(deg[i])) - pos[i];
          /* Remove spiky normal-direction inversions while preserving tangential fold silhouette. */
          const float proj = math::dot(lap, vn[i]);
          pos[i] += vn[i] * (proj * 0.35f);
        }
      }
    }
  }

  /* Taubin volume-preserving smoothing (lambda / mu passes). */
  if (options.smooth_iterations > 0 && mesh->edges_num > 0) {
    MutableSpan<float3> pos = mesh->vert_positions_for_write();
    const Span<int2> edges = mesh->edges();
    const int n = mesh->verts_num;
    Array<float3> accum(n);
    Array<int> degree(n);

    auto smooth_pass = [&](const float factor) {
      accum.fill(float3(0.0f));
      degree.fill(0);
      for (const int2 &e : edges) {
        accum[e[0]] += pos[e[1]];
        accum[e[1]] += pos[e[0]];
        degree[e[0]]++;
        degree[e[1]]++;
      }
      for (const int i : IndexRange(n)) {
        if (degree[i] > 0) {
          const float3 avg = accum[i] / float(degree[i]);
          pos[i] += (avg - pos[i]) * factor;
        }
      }
    };

    for (int it = 0; it < options.smooth_iterations; ++it) {
      smooth_pass(options.smooth_lambda);
      smooth_pass(options.smooth_mu);
    }
  }

  /* Optional normal-offset or double-sided Solidify thickness shell (Houdini Vellum Post-Process Extrude). */
  if (std::abs(options.thickness_extrude) > 1e-6f) {
    if (options.solidify_shell && mesh->faces_num > 0) {
      mesh->tag_positions_changed();
      const Span<float3> src_pos = mesh->vert_positions();
      const Span<float3> src_vn = mesh->vert_normals();
      const OffsetIndices<int> src_faces = mesh->faces();
      const Span<int> src_cv = mesh->corner_verts();
      const int nv = mesh->verts_num;
      const int nf = mesh->faces_num;
      const int nc = mesh->corners_num;
      const float half_t = 0.5f * options.thickness_extrude;

      /* Find all boundary directed half-edges so we stitch watertight rim side-walls! */
      Map<uint64_t, int> edge_counts;
      edge_counts.reserve(nc);
      auto pack_undir = [](const int a, const int b) -> uint64_t {
        const uint32_t lo = uint32_t(std::min(a, b));
        const uint32_t hi = uint32_t(std::max(a, b));
        return (uint64_t(lo) << 32) | uint64_t(hi);
      };
      for (const int fi : IndexRange(nf)) {
        const IndexRange f = src_faces[fi];
        const int fsz = int(f.size());
        for (int k = 0; k < fsz; ++k) {
          const int a = src_cv[f[k]];
          const int b = src_cv[f[(k + 1) % fsz]];
          edge_counts.lookup_or_add(pack_undir(a, b), 0)++;
        }
      }
      Vector<int2> rim_edges;
      for (const int fi : IndexRange(nf)) {
        const IndexRange f = src_faces[fi];
        const int fsz = int(f.size());
        for (int k = 0; k < fsz; ++k) {
          const int a = src_cv[f[k]];
          const int b = src_cv[f[(k + 1) % fsz]];
          if (edge_counts.lookup_default(pack_undir(a, b), 0) == 1) {
            rim_edges.append(int2(a, b));
          }
        }
      }

      const int n_rim = int(rim_edges.size());
      Mesh *solid = BKE_mesh_new_nomain(nv * 2, 0, nf * 2 + n_rim, nc * 2 + n_rim * 4);
      BKE_mesh_copy_parameters_for_eval(solid, mesh);
      MutableSpan<float3> dst_pos = solid->vert_positions_for_write();
      for (const int i : IndexRange(nv)) {
        dst_pos[i] = src_pos[i] + src_vn[i] * half_t;
        dst_pos[nv + i] = src_pos[i] - src_vn[i] * half_t;
      }
      MutableSpan<int> dst_foff = solid->face_offsets_for_write();
      MutableSpan<int> dst_cv = solid->corner_verts_for_write();
      int c_cur = 0;
      for (const int fi : IndexRange(nf)) {
        const IndexRange f = src_faces[fi];
        dst_foff[fi] = c_cur;
        for (const int c : f) {
          dst_cv[c_cur++] = src_cv[c];
        }
      }
      for (const int fi : IndexRange(nf)) {
        const IndexRange f = src_faces[fi];
        dst_foff[nf + fi] = c_cur;
        for (int k = int(f.size()) - 1; k >= 0; --k) {
          dst_cv[c_cur++] = nv + src_cv[f[k]];
        }
      }
      for (const int ri : IndexRange(n_rim)) {
        const int a = rim_edges[ri][0];
        const int b = rim_edges[ri][1];
        dst_foff[nf * 2 + ri] = c_cur;
        dst_cv[c_cur++] = b;
        dst_cv[c_cur++] = a;
        dst_cv[c_cur++] = nv + a;
        dst_cv[c_cur++] = nv + b;
      }
      dst_foff.last() = c_cur;
      bke::mesh_calc_edges(*solid, false, false);
      out.replace_mesh(solid);
      mesh = out.get_mesh_for_write();
    }
    else {
      const Span<float3> vnormals = mesh->vert_normals();
      MutableSpan<float3> pos = mesh->vert_positions_for_write();
      for (const int i : IndexRange(pos.size())) {
        pos[i] += vnormals[i] * options.thickness_extrude;
      }
    }
  }

  if (options.recompute_normals) {
    mesh->tag_positions_changed();
  }
  return out;
}

}  // namespace blender::geometry
