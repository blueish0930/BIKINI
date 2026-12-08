/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Armature Skinning (LBS, DQS, Disney OCoR) and Bone Heat Weighting for
 * Geometry Nodes.
 */

#include "GEO_armature_skinning.hh"
#include "GEO_bone_heat_weighting.hh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include <Eigen/Sparse>

#include "BLI_kdtree_new.hh"
#include "BLI_map.hh"
#include "BLI_math_base.hh"
#include "BLI_math_geom.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_string_utils.hh"
#include "BLI_task.hh"
#include "BLI_utildefines.hh"

#include "DNA_mesh_types.h"

#include "BKE_armature_geometry.hh"
#include "BKE_attribute.hh"
#include "BKE_bvhutils.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"
#include "BKE_wrangle_array.hh"

namespace blender::geometry {

/* -------------------------------------------------------------------- */
/** \name Helpers: Bone Endpoints & Deform Frames
 * \{ */

static void extract_bone_rest_segment(const float4x4 &rest_mat, float3 &r_root,
                                      float3 &r_tip) {
  r_root = rest_mat.location();
  r_tip = r_root + rest_mat.y_axis();
}

static float4x4 orthonormal_bone_frame(const float4x4 &mat) {
  float4x4 ortho = math::orthogonalize(mat, math::Axis::Y);
  ortho = math::normalize(ortho);
  ortho.location() = mat.location();
  return ortho;
}

static Array<float4x4>
compute_all_deform_matrices(const bke::ArmatureGeometry &armature) {
  const int bones_num = armature.bones_num();
  Array<float4x4> mats(bones_num);
  for (const int b : IndexRange(bones_num)) {
    mats[b] = armature.compute_deform_matrix(b);
  }
  return mats;
}

static Array<DualQuat>
compute_all_deform_dual_quats(const bke::ArmatureGeometry &armature,
                              const Span<float4x4> deform_mats) {
  const int bones_num = armature.bones_num();
  const Span<float4x4> rest_mats = armature.rest_transforms();
  Array<DualQuat> dquats(bones_num);
  for (const int b : IndexRange(bones_num)) {
    const float4x4 rest_unit = (b < rest_mats.size())
                                   ? orthonormal_bone_frame(rest_mats[b])
                                   : float4x4::identity();
    DualQuat dq = {};
    mat4_to_dquat(&dq, rest_unit.ptr(), deform_mats[b].ptr());
    dquats[b] = dq;
  }
  return dquats;
}

static Array<math::Quaternion>
compute_all_deform_rotations(const Span<DualQuat> dquats) {
  Array<math::Quaternion> rots(dquats.size());
  for (const int b : dquats.index_range()) {
    const float *q = dquats[b].quat;
    rots[b] = math::normalize(math::Quaternion(q[0], q[1], q[2], q[3]));
  }
  return rots;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Attribute Storage Helpers (`WrangleArrayValue` on `Mesh`)
 * \{ */

bool store_skin_weights_on_mesh_by_names(Mesh &mesh,
                                         const Span<std::string> bone_names,
                                         const VertexSkinWeights &weights,
                                         const StringRef names_attribute,
                                         const StringRef weights_attribute) {
  using bke::WrangleArrayValue;
  if (names_attribute.is_empty() || weights_attribute.is_empty() ||
      names_attribute == weights_attribute)
  {
    return false;
  }
  const auto current = mesh.attributes();
  for (const StringRef name : {names_attribute, weights_attribute}) {
    if (!bke::allow_procedural_attribute_access(name) || current.is_builtin(name)) {
      return false;
    }
  }
  if (std::any_of(bone_names.begin(), bone_names.end(),
                  [](const std::string &name) { return name.size() > 255; })) {
    return false;
  }

  bke::MutableAttributeAccessor attributes = mesh.attributes_for_write();
  for (const StringRef name : {names_attribute, weights_attribute}) {
    attributes.remove(name);
    for (int chunk = 1;
         attributes.remove(WrangleArrayValue::chunk_attribute_name(name, chunk));
         chunk++)
    {
    }
  }

  auto names = attributes.lookup_or_add_for_write_only_span<WrangleArrayValue>(
      names_attribute, bke::AttrDomain::Point);
  auto values = attributes.lookup_or_add_for_write_only_span<WrangleArrayValue>(
      weights_attribute, bke::AttrDomain::Point);
  if (!names || !values) {
    if (names) {
      names.finish();
    }
    if (values) {
      values.finish();
    }
    return false;
  }

  Array<int> written(mesh.verts_num, 0);
  auto write_names = [&](const MutableSpan<WrangleArrayValue> dst) {
    threading::parallel_for(
        dst.index_range(), 512, [&](const IndexRange range) {
          Vector<std::string, 8> chunk;
          for (const int vert : range) {
            const Span<int> bones = weights.indices_for_vert(vert);
            int bytes = 0;
            chunk.clear();
            for (const int bone : bones.drop_front(written[vert])) {
              const std::string &name = bone_names[bone];
              if (bytes + int(name.size()) + 1 >
                  WrangleArrayValue::string_buf_size) {
                break;
              }
              bytes += int(name.size()) + 1;
              chunk.append(name);
            }
            dst[vert].set_strings(chunk);
            written[vert] += chunk.size();
            if (written[vert] < bones.size()) {
              dst[vert].truncated = WrangleArrayValue::continued;
              dst[vert].set_total_items(bones.size());
            }
          }
        });
  };

  write_names(names.span);
  threading::parallel_for(
      values.span.index_range(), 512, [&](const IndexRange range) {
        for (const int vert : range) {
          values.span[vert].set_floats(weights.weights_for_vert(vert));
        }
      });
  names.finish();
  values.finish();

  for (int chunk = 1;
       std::any_of(written.index_range().begin(), written.index_range().end(),
                   [&](const int vert) {
                     return written[vert] <
                            weights.indices_for_vert(vert).size();
                   });
       chunk++) {
    auto dst = attributes.lookup_or_add_for_write_only_span<WrangleArrayValue>(
        WrangleArrayValue::chunk_attribute_name(names_attribute, chunk),
        bke::AttrDomain::Point);
    if (!dst) {
      return false;
    }
    write_names(dst.span);
    dst.finish();
  }
  return true;
}

bool store_skin_weights_on_mesh(Mesh &mesh,
                                const bke::ArmatureGeometry &armature,
                                const VertexSkinWeights &weights,
                                const StringRef names_attribute,
                                const StringRef weights_attribute) {
  return store_skin_weights_on_mesh_by_names(
      mesh, armature.names(), weights, names_attribute, weights_attribute);
}

static Vector<VArray<bke::WrangleArrayValue>> binding_array_chunks(const Mesh &mesh,
                                                                  const StringRef name)
{
  using bke::WrangleArrayValue;
  Vector<VArray<WrangleArrayValue>> chunks;
  const auto attributes = mesh.attributes();
  for (int i = 0;; i++) {
    const std::string chunk = i == 0 ? std::string(name) :
                                      WrangleArrayValue::chunk_attribute_name(name, i);
    VArray<WrangleArrayValue> values = *attributes.lookup<WrangleArrayValue>(
        chunk, bke::AttrDomain::Point);
    if (!values) {
      break;
    }
    chunks.append(std::move(values));
  }
  return chunks;
}

static bool unpack_binding_row(const Span<VArray<bke::WrangleArrayValue>> chunks,
                               const int vert,
                               const bke::WrangleArrayKind kind,
                               const auto &append)
{
  int size = 0;
  const bke::WrangleArrayValue first = chunks.first()[vert];
  for (const auto &values : chunks) {
    const bke::WrangleArrayValue value = values[vert];
    if (value.kind != kind) {
      return false;
    }
    append(value);
    size += value.count;
    if (value.truncated != bke::WrangleArrayValue::continued) {
      return size == first.total_items();
    }
  }
  return false;
}

bool read_skin_weights_from_mesh_with_palette(const Mesh &mesh,
                                              Vector<std::string> &r_bone_names,
                                              VertexSkinWeights &r_weights,
                                              const StringRef names_attribute,
                                              const StringRef weights_attribute)
{
  using Kind = bke::WrangleArrayKind;
  const auto name_chunks = binding_array_chunks(mesh, names_attribute);
  const auto weight_chunks = binding_array_chunks(mesh, weights_attribute);
  if (name_chunks.is_empty() || weight_chunks.is_empty()) {
    return false;
  }

  r_bone_names.clear();
  Map<std::string, int> name_to_id;
  r_weights.offsets_data.reinitialize(mesh.verts_num + 1);
  r_weights.bone_indices.clear();
  r_weights.bone_weights.clear();

  Vector<int, 8> indices;
  Vector<float, 8> weights;
  for (const int vert : IndexRange(mesh.verts_num)) {
    r_weights.offsets_data[vert] = int(r_weights.bone_indices.size());
    indices.clear();
    weights.clear();
    const bool names_valid = unpack_binding_row(
        name_chunks, vert, Kind::String, [&](const bke::WrangleArrayValue &chunk) {
          for (const int slot : IndexRange(chunk.count)) {
            std::string bname = chunk.string_at(slot);
            if (bname.empty()) {
              indices.append(-1);
              continue;
            }
            const int id = name_to_id.lookup_or_add_cb(bname, [&]() {
              const int new_id = int(r_bone_names.size());
              r_bone_names.append(bname);
              return new_id;
            });
            indices.append(id);
          }
        });
    const bool weights_valid = unpack_binding_row(
        weight_chunks, vert, Kind::Float, [&](const bke::WrangleArrayValue &chunk) {
          weights.extend(Span<float>(chunk.d.f, chunk.count));
        });
    if (!names_valid || !weights_valid || indices.size() != weights.size()) {
      return false;
    }
    for (const int slot : indices.index_range()) {
      const float weight = weights[slot];
      if (indices[slot] >= 0 && std::isfinite(weight) && weight > 0.0f) {
        r_weights.bone_indices.append(indices[slot]);
        r_weights.bone_weights.append(weight);
      }
    }
  }
  r_weights.offsets_data.last() = int(r_weights.bone_indices.size());
  return true;
}

bool read_skin_weights_from_mesh(const Mesh &mesh,
                                 const bke::ArmatureGeometry &armature,
                                 VertexSkinWeights &r_weights,
                                 const StringRef names_attribute,
                                 const StringRef weights_attribute)
{
  using Kind = bke::WrangleArrayKind;
  const auto name_chunks = binding_array_chunks(mesh, names_attribute);
  const auto weight_chunks = binding_array_chunks(mesh, weights_attribute);
  if (name_chunks.is_empty() || weight_chunks.is_empty()) {
    return false;
  }

  r_weights.offsets_data.reinitialize(mesh.verts_num + 1);
  r_weights.bone_indices.clear();
  r_weights.bone_weights.clear();
  Vector<int, 8> indices;
  Vector<float, 8> weights;
  for (const int vert : IndexRange(mesh.verts_num)) {
    r_weights.offsets_data[vert] = r_weights.bone_indices.size();
    indices.clear();
    weights.clear();
    const bool names_valid = unpack_binding_row(
        name_chunks, vert, Kind::String, [&](const bke::WrangleArrayValue &chunk) {
          for (const int slot : IndexRange(chunk.count)) {
            indices.append(armature.find_bone_index(chunk.string_at(slot)));
          }
        });
    const bool weights_valid = unpack_binding_row(
        weight_chunks, vert, Kind::Float, [&](const bke::WrangleArrayValue &chunk) {
          weights.extend(Span<float>(chunk.d.f, chunk.count));
        });
    if (!names_valid || !weights_valid || indices.size() != weights.size()) {
      return false;
    }
    for (const int slot : indices.index_range()) {
      const float weight = weights[slot];
      if (indices[slot] >= 0 && std::isfinite(weight) && weight > 0.0f) {
        r_weights.bone_indices.append(indices[slot]);
        r_weights.bone_weights.append(weight);
      }
    }
  }
  r_weights.offsets_data.last() = r_weights.bone_indices.size();
  return true;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Bone Heat Weighting (Baran & Popovic, SIGGRAPH 2007)
 * \{ */

bool capture_bone_heat_weights(const Mesh &mesh,
                               const bke::ArmatureGeometry &armature,
                               const IndexMask &bone_selection,
                               const BoneHeatParams &params,
                               VertexSkinWeights &r_weights,
                               std::string *r_error_message) {
  const int verts_num = mesh.verts_num;
  r_weights.offsets_data.reinitialize(verts_num + 1);
  r_weights.bone_indices.clear();
  r_weights.bone_weights.clear();

  if (verts_num == 0 || armature.bones_num() == 0 ||
      bone_selection.is_empty()) {
    r_weights.offsets_data.fill(0);
    return true;
  }

  const int max_influences = std::max(params.max_influences, 1);

  /* Gather selected bone rest segments. */
  const int num_sources = bone_selection.size();
  Array<int> source_to_bone(num_sources);
  Array<float3> source_roots(num_sources);
  Array<float3> source_tips(num_sources);
  const Span<float4x4> rest_transforms = armature.rest_transforms();

  bone_selection.foreach_index([&](const int bone_i, const int src_i) {
    source_to_bone[src_i] = bone_i;
    const float4x4 rest_mat = (bone_i < rest_transforms.size())
                                  ? rest_transforms[bone_i]
                                  : float4x4::identity();
    extract_bone_rest_segment(rest_mat, source_roots[src_i],
                              source_tips[src_i]);
  });

  const Span<float3> vert_positions = mesh.vert_positions();
  Array<Vector<std::pair<int, float>, 4>> per_vert_influences(verts_num);
  if (mesh.faces_num > 0) {
    BoneHeatWeighting solver(mesh, vert_positions, source_roots, source_tips);
    Array<float> solutions(verts_num);
    for (const int src : source_roots.index_range()) {
      if (!solver.solve(src, solutions)) {
        if (r_error_message) {
          *r_error_message = "Bone Heat Weighting: failed to find solution for "
                             "one or more bones";
        }
        r_weights.offsets_data.fill(0);
        return false;
      }
      for (const int vert : solutions.index_range()) {
        const float weight = params.apply_weight_limit
                                 ? bone_heat_limit_weight(solutions[vert])
                                 : std::max(solutions[vert], 0.0f);
        if (weight > 0.0f && std::isfinite(weight)) {
          per_vert_influences[vert].append({source_to_bone[src], weight});
        }
      }
    }
  }

  /* Sort descending, cap to `max_influences`, apply closest-bone fallback if
   * needed, normalize. */
  threading::parallel_for(
      IndexRange(verts_num), 512, [&](const IndexRange range) {
        for (const int v : range) {
          auto &infls = per_vert_influences[v];
          if (infls.is_empty() && params.fallback_closest_bone &&
              num_sources > 0) {
            int best_s = 0;
            float best_dist_sq = std::numeric_limits<float>::max();
            for (int s = 0; s < num_sources; s++) {
              float closest[3];
              closest_to_line_segment_v3(closest, vert_positions[v],
                                         source_roots[s], source_tips[s]);
              const float d2 =
                  math::distance_squared(vert_positions[v], float3(closest));
              if (d2 < best_dist_sq) {
                best_dist_sq = d2;
                best_s = s;
              }
            }
            infls.append({source_to_bone[best_s], 1.0f});
          }

          if (infls.size() > 1) {
            std::sort(infls.begin(), infls.end(),
                      [](const std::pair<int, float> &a,
                         const std::pair<int, float> &b) {
                        if (a.second != b.second) {
                          return a.second > b.second;
                        }
                        return a.first < b.first;
                      });
            if (infls.size() > max_influences) {
              infls.resize(max_influences);
            }
          }

          float sum = 0.0f;
          for (const auto &item : infls) {
            sum += item.second;
          }
          if (sum > 1e-8f) {
            const float inv_sum = 1.0f / sum;
            for (auto &item : infls) {
              item.second *= inv_sum;
            }
          } else {
            infls.clear();
          }
        }
      });

  /* Pack into flat CSR `VertexSkinWeights`. */
  int total_entries = 0;
  for (const int v : IndexRange(verts_num)) {
    r_weights.offsets_data[v] = total_entries;
    total_entries += int(per_vert_influences[v].size());
  }
  r_weights.offsets_data[verts_num] = total_entries;

  r_weights.bone_indices.resize(total_entries);
  r_weights.bone_weights.resize(total_entries);
  threading::parallel_for(
      IndexRange(verts_num), 1024, [&](const IndexRange range) {
        for (const int v : range) {
          const int start = r_weights.offsets_data[v];
          const auto &infls = per_vert_influences[v];
          for (const int k : infls.index_range()) {
            r_weights.bone_indices[start + k] = infls[k].first;
            r_weights.bone_weights[start + k] = infls[k].second;
          }
        }
      });

  return true;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Biharmonic, Proximity, Rigid Shell, Correct & Mirror Capture
 * \{ */

namespace {

static float point_to_segment_distance(const float3 &p, const float3 &a, const float3 &b)
{
  const float3 ab = b - a;
  const float len_sq = math::length_squared(ab);
  if (len_sq <= 1e-12f) {
    return math::distance(p, a);
  }
  const float t = std::clamp(math::dot(p - a, ab) / len_sq, 0.0f, 1.0f);
  return math::distance(p, a + t * ab);
}

static void pack_per_vert_influences(const Span<Vector<std::pair<int, float>, 4>> per_vert,
                                     VertexSkinWeights &r_weights)
{
  const int verts_num = int(per_vert.size());
  r_weights.offsets_data.reinitialize(verts_num + 1);
  int total_entries = 0;
  for (const int v : IndexRange(verts_num)) {
    r_weights.offsets_data[v] = total_entries;
    total_entries += int(per_vert[v].size());
  }
  r_weights.offsets_data[verts_num] = total_entries;

  r_weights.bone_indices.resize(total_entries);
  r_weights.bone_weights.resize(total_entries);
  threading::parallel_for(IndexRange(verts_num), 1024, [&](const IndexRange range) {
    for (const int v : range) {
      const int start = r_weights.offsets_data[v];
      const auto &infls = per_vert[v];
      for (const int k : infls.index_range()) {
        r_weights.bone_indices[start + k] = infls[k].first;
        r_weights.bone_weights[start + k] = infls[k].second;
      }
    }
  });
}

struct DisjointSet {
  Array<int> parent;
  Array<int> rank;

  explicit DisjointSet(const int n) : parent(n), rank(n, 0)
  {
    for (const int i : IndexRange(n)) {
      parent[i] = i;
    }
  }

  int find(int x)
  {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }

  void unite(const int a, const int b)
  {
    int ra = find(a);
    int rb = find(b);
    if (ra == rb) {
      return;
    }
    if (rank[ra] < rank[rb]) {
      std::swap(ra, rb);
    }
    parent[rb] = ra;
    if (rank[ra] == rank[rb]) {
      rank[ra]++;
    }
  }
};

struct BBWRayData {
  float start[3];
  float dir[3];
  int ignore_vert;
  const int3 *corner_tris;
  Span<int> corner_verts;
  Span<float3> positions;
};

static void bbw_bvh_ray_callback(void *userdata,
                                 const int index,
                                 const BVHTreeRay * /*ray*/,
                                 BVHTreeRayHit *hit)
{
  const BBWRayData *data = static_cast<const BBWRayData *>(userdata);
  const int3 &tri = data->corner_tris[index];
  const int v0 = data->corner_verts[tri[0]];
  const int v1 = data->corner_verts[tri[1]];
  const int v2 = data->corner_verts[tri[2]];
  if (v0 == data->ignore_vert || v1 == data->ignore_vert || v2 == data->ignore_vert) {
    return;
  }

  float dist_test = 0.0f;
  if (isect_ray_tri_v3(data->start,
                       data->dir,
                       data->positions[v0],
                       data->positions[v1],
                       data->positions[v2],
                       &dist_test,
                       nullptr))
  {
    if (dist_test > 1e-5f && dist_test < hit->dist) {
      hit->index = index;
      hit->dist = dist_test;
    }
  }
}

static bool bbw_segment_visible(BVHTree *bvhtree,
                                const Span<int3> corner_tris,
                                const Span<int> corner_verts,
                                const Span<float3> positions,
                                const int vert,
                                const float3 &seg_a,
                                const float3 &seg_b)
{
  if (bvhtree == nullptr || corner_tris.is_empty()) {
    return true;
  }
  float closest[3];
  closest_to_line_segment_v3(closest, positions[vert], seg_a, seg_b);
  const float3 delta = float3(closest) - positions[vert];
  const float len = math::length(delta);
  if (len <= 1e-5f) {
    return true;
  }

  BBWRayData data{};
  const float3 dir = delta / len;
  const float3 origin = positions[vert] + dir * (1e-4f * len);
  copy_v3_v3(data.start, origin);
  copy_v3_v3(data.dir, dir);
  data.ignore_vert = vert;
  data.corner_tris = corner_tris.data();
  data.corner_verts = corner_verts;
  data.positions = positions;

  BVHTreeRayHit hit{};
  hit.index = -1;
  hit.dist = len * 0.998f;
  return BLI_bvhtree_ray_cast(
             bvhtree, data.start, data.dir, 0.0f, &hit, bbw_bvh_ray_callback, &data) == -1;
}

}  // namespace

bool capture_bone_biharmonic_weights(const Mesh &mesh,
                                     const bke::ArmatureGeometry &armature,
                                     const IndexMask &bone_selection,
                                     const BoneBiharmonicParams &params,
                                     VertexSkinWeights &r_weights,
                                     std::string *r_error_message)
{
  const int verts_num = mesh.verts_num;
  r_weights.offsets_data.reinitialize(verts_num + 1);
  r_weights.bone_indices.clear();
  r_weights.bone_weights.clear();

  if (verts_num == 0 || armature.bones_num() == 0 || bone_selection.is_empty()) {
    r_weights.offsets_data.fill(0);
    return true;
  }

  const Span<float3> positions = mesh.vert_positions();
  for (const float3 &p : positions) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
      if (r_error_message) {
        *r_error_message = "Biharmonic binding requires finite mesh vertex positions";
      }
      r_weights.offsets_data.fill(0);
      return false;
    }
  }

  const int max_influences = std::max(params.max_influences, 1);
  const int num_sources = int(bone_selection.size());
  Array<int> source_to_bone(num_sources);
  Array<float3> source_roots(num_sources);
  Array<float3> source_tips(num_sources);
  const Span<float4x4> rest_transforms = armature.rest_transforms();

  bone_selection.foreach_index([&](const int bone_i, const int src_i) {
    source_to_bone[src_i] = bone_i;
    const float4x4 rest_mat = (bone_i < rest_transforms.size()) ? rest_transforms[bone_i] :
                                                                  float4x4::identity();
    extract_bone_rest_segment(rest_mat, source_roots[src_i], source_tips[src_i]);
  });

  /* Single selected bone: exact 1.0 weight everywhere. */
  if (num_sources == 1) {
    Array<Vector<std::pair<int, float>, 4>> single(verts_num);
    const int only_bone = source_to_bone[0];
    for (const int v : IndexRange(verts_num)) {
      single[v].append({only_bone, 1.0f});
    }
    pack_per_vert_influences(single, r_weights);
    return true;
  }

  const Span<int2> edges = mesh.edges();
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<int3> corner_tris = mesh.corner_tris();

  /* Point-cloud fallback if mesh has neither faces nor edges. */
  if (corner_tris.is_empty() && edges.is_empty()) {
    Array<Vector<std::pair<int, float>, 4>> fallback(verts_num);
    if (params.fallback_closest_bone) {
      for (const int v : IndexRange(verts_num)) {
        int best_s = 0;
        float best_d = std::numeric_limits<float>::max();
        for (const int s : IndexRange(num_sources)) {
          const float d = point_to_segment_distance(positions[v], source_roots[s], source_tips[s]);
          if (d < best_d) {
            best_d = d;
            best_s = s;
          }
        }
        fallback[v].append({source_to_bone[best_s], 1.0f});
      }
    }
    pack_per_vert_influences(fallback, r_weights);
    return true;
  }

  /* Connected components to guarantee every island receives bone handle constraints. */
  DisjointSet dsu(verts_num);
  for (const int2 &e : edges) {
    dsu.unite(e.x, e.y);
  }
  for (const int3 &tri : corner_tris) {
    const int i0 = corner_verts[tri.x];
    const int i1 = corner_verts[tri.y];
    const int i2 = corner_verts[tri.z];
    dsu.unite(i0, i1);
    dsu.unite(i1, i2);
  }
  Map<int, int> root_to_comp;
  Array<int> vert_comp(verts_num);
  Vector<Vector<int>> comp_verts;
  for (const int v : IndexRange(verts_num)) {
    const int r = dsu.find(v);
    const int c = root_to_comp.lookup_or_add_cb(r, [&]() {
      const int id = int(comp_verts.size());
      comp_verts.append({});
      return id;
    });
    vert_comp[v] = c;
    comp_verts[c].append(v);
  }

  /* Build symmetric cotangent Laplacian L and mixed Voronoi/barycentric mass M. */
  Array<double> mass(verts_num, 0.0);
  Array<double> diag_L(verts_num, 0.0);
  std::vector<Eigen::Triplet<double>> l_triplets;
  l_triplets.reserve(size_t(corner_tris.size()) * 6 + size_t(edges.size()) * 2 + size_t(verts_num));

  auto add_sym_edge = [&](const int u, const int v, const double w) {
    if (u == v || w <= 0.0) {
      return;
    }
    l_triplets.emplace_back(u, v, -w);
    l_triplets.emplace_back(v, u, -w);
    diag_L[u] += w;
    diag_L[v] += w;
  };

  for (const int3 &tri : corner_tris) {
    const int i0 = corner_verts[tri.x];
    const int i1 = corner_verts[tri.y];
    const int i2 = corner_verts[tri.z];
    const double3 p0(positions[i0].x, positions[i0].y, positions[i0].z);
    const double3 p1(positions[i1].x, positions[i1].y, positions[i1].z);
    const double3 p2(positions[i2].x, positions[i2].y, positions[i2].z);

    const double twice_area = math::length(math::cross(p1 - p0, p2 - p0));
    if (twice_area <= 1e-14) {
      continue;
    }
    const double area = 0.5 * twice_area;

    const double cot0 = math::dot(p1 - p0, p2 - p0) / twice_area;
    const double cot1 = math::dot(p2 - p1, p0 - p1) / twice_area;
    const double cot2 = math::dot(p0 - p2, p1 - p2) / twice_area;

    if (cot0 < 0.0) {
      mass[i0] += 0.5 * area;
      mass[i1] += 0.25 * area;
      mass[i2] += 0.25 * area;
    }
    else if (cot1 < 0.0) {
      mass[i1] += 0.5 * area;
      mass[i0] += 0.25 * area;
      mass[i2] += 0.25 * area;
    }
    else if (cot2 < 0.0) {
      mass[i2] += 0.5 * area;
      mass[i0] += 0.25 * area;
      mass[i1] += 0.25 * area;
    }
    else {
      const double l0_sq = math::length_squared(p2 - p1);
      const double l1_sq = math::length_squared(p0 - p2);
      const double l2_sq = math::length_squared(p1 - p0);
      mass[i0] += 0.125 * (l1_sq * cot1 + l2_sq * cot2);
      mass[i1] += 0.125 * (l0_sq * cot0 + l2_sq * cot2);
      mass[i2] += 0.125 * (l0_sq * cot0 + l1_sq * cot1);
    }

    /* Clamped intrinsic-style positive half-cotangents keep L an M-matrix (prevents negative ringing). */
    const double w12 = std::clamp(0.5 * cot0, 1e-5, 1e5);
    const double w20 = std::clamp(0.5 * cot1, 1e-5, 1e5);
    const double w01 = std::clamp(0.5 * cot2, 1e-5, 1e5);
    add_sym_edge(i1, i2, w12);
    add_sym_edge(i2, i0, w20);
    add_sym_edge(i0, i1, w01);
  }

  /* Couple wire edges (either pure wire meshes or mixed surface+wire bridges). */
  const double wire_w = corner_tris.is_empty() ? 1.0 : 1e-4;
  for (const int2 &e : edges) {
    add_sym_edge(e.x, e.y, wire_w);
  }

  for (const int v : IndexRange(verts_num)) {
    if (diag_L[v] > 0.0) {
      l_triplets.emplace_back(v, v, diag_L[v]);
    }
  }

  Eigen::SparseMatrix<double> L(verts_num, verts_num);
  L.setFromTriplets(l_triplets.begin(), l_triplets.end());

  /* Scale-normalized lumped mass M so Q = L^T M^{-1} L is dimensionless across any scene scale. */
  double total_mass = 0.0;
  int mass_count = 0;
  for (const int v : IndexRange(verts_num)) {
    if (mass[v] > 1e-14) {
      total_mass += mass[v];
      mass_count++;
    }
  }
  const double mean_mass = (mass_count > 0) ? (total_mass / double(mass_count)) : 1.0;
  Eigen::VectorXd inv_mass(verts_num);
  for (const int v : IndexRange(verts_num)) {
    const double m_norm = (mass_count > 0 && mass[v] > 0.0) ?
                              std::max(mass[v] / mean_mass, 1e-3) :
                              1.0;
    inv_mass[v] = 1.0 / m_norm;
  }

  Eigen::SparseMatrix<double> Q = L.transpose() * (inv_mass.asDiagonal() * L);

  /* Build triangle BVH for bone-to-vertex visibility checks. */
  BVHTree *bvhtree = nullptr;
  if (!corner_tris.is_empty()) {
    bvhtree = BLI_bvhtree_new(int(corner_tris.size()), 0.0f, 4, 6);
    for (const int t : corner_tris.index_range()) {
      const int3 &tri = corner_tris[t];
      float bb[6];
      INIT_MINMAX(bb, bb + 3);
      minmax_v3v3_v3(bb, bb + 3, positions[corner_verts[tri.x]]);
      minmax_v3v3_v3(bb, bb + 3, positions[corner_verts[tri.y]]);
      minmax_v3v3_v3(bb, bb + 3, positions[corner_verts[tri.z]]);
      BLI_bvhtree_insert(bvhtree, t, bb, 2);
    }
    BLI_bvhtree_balance(bvhtree);
  }

  /* Assemble bone-attachment handle constraints (H_v, target_p[v, s]).
   * Vertices clearly along a single visible bone shaft receive strong attachment constraints,
   * while joint regions remain unconstrained so L^T M^{-1} L produces C1 biharmonic transitions. */
  Array<double> H_diag(verts_num, 0.0);
  Array<Vector<std::pair<int, double>, 2>> target_p(verts_num);
  Array<int> bone_handle_counts(num_sources, 0);
  Array<int> comp_handle_counts(int(comp_verts.size()), 0);

  Array<float> closest_any_dist(verts_num, std::numeric_limits<float>::max());
  Array<int> closest_any_src(verts_num, 0);

  threading::parallel_for(IndexRange(verts_num), 256, [&](const IndexRange range) {
    Vector<std::pair<float, int>, 16> cand;
    for (const int v : range) {
      cand.clear();
      for (const int s : IndexRange(num_sources)) {
        const float d = point_to_segment_distance(positions[v], source_roots[s], source_tips[s]);
        cand.append({d, s});
        if (d < closest_any_dist[v]) {
          closest_any_dist[v] = d;
          closest_any_src[v] = s;
        }
      }
      std::sort(cand.begin(), cand.end(), [](const auto &a, const auto &b) {
        return a.first < b.first || (a.first == b.first && a.second < b.second);
      });

      int s1 = -1;
      int s2 = -1;
      float d1 = std::numeric_limits<float>::max();
      float d2 = std::numeric_limits<float>::max();
      for (const auto &[d, s] : cand) {
        if (bbw_segment_visible(
                bvhtree, corner_tris, corner_verts, positions, v, source_roots[s], source_tips[s]))
        {
          if (s1 < 0) {
            s1 = s;
            d1 = d;
          }
          else {
            s2 = s;
            d2 = d;
            break;
          }
        }
      }

      if (s1 >= 0 && (s2 < 0 || d1 < 0.68f * std::max(d2, 1e-6f))) {
        /* Unambiguous bone shaft handle: strong penalty pins w = 1 on shaft, leaving joints free. */
        const double confidence = (s2 < 0) ?
                                      1.0 :
                                      std::clamp(1.0 - double(d1) / (0.68 * double(d2)), 0.1, 1.0);
        H_diag[v] = 500.0 * confidence * confidence;
        target_p[v].append({s1, 1.0});
      }
    }
  });

  for (const int v : IndexRange(verts_num)) {
    if (H_diag[v] > 0.0) {
      comp_handle_counts[vert_comp[v]]++;
      for (const auto &[s, w] : target_p[v]) {
        if (w > 0.0) {
          bone_handle_counts[s]++;
        }
      }
    }
  }

  /* Ensure every selected bone has explicit attachment handles along its interior segment
   * (critical for short phalanges or tightly packed spine chains where d1/d2 >= 0.68). */
  for (const int s : IndexRange(num_sources)) {
    if (bone_handle_counts[s] > 0) {
      continue;
    }
    constexpr int num_samples = 7;
    for (int k = 1; k <= num_samples; k++) {
      const float t = float(k) / float(num_samples + 1);
      const float3 sample_pt = math::interpolate(source_roots[s], source_tips[s], t);
      int best_v = -1;
      float best_d2 = std::numeric_limits<float>::max();
      for (const int v : IndexRange(verts_num)) {
        const float d2 = math::distance_squared(positions[v], sample_pt);
        if (d2 < best_d2 &&
            bbw_segment_visible(
                bvhtree, corner_tris, corner_verts, positions, v, source_roots[s], source_tips[s]))
        {
          best_d2 = d2;
          best_v = v;
        }
      }
      if (best_v < 0) {
        for (const int v : IndexRange(verts_num)) {
          const float d2 = math::distance_squared(positions[v], sample_pt);
          if (d2 < best_d2) {
            best_d2 = d2;
            best_v = v;
          }
        }
      }
      if (best_v >= 0) {
        /* Add soft multi-bone handle at best_v weighted across any nearly-equidistant bones. */
        if (H_diag[best_v] <= 0.0) {
          const float ref_d = std::max(closest_any_dist[best_v], 1e-5f);
          double sum_w = 0.0;
          for (const int other_s : IndexRange(num_sources)) {
            const float d = point_to_segment_distance(
                positions[best_v], source_roots[other_s], source_tips[other_s]);
            if (d <= ref_d * 1.25f) {
              const double w = 1.0 / math::square(double(std::max(d, 1e-5f)));
              target_p[best_v].append({other_s, w});
              sum_w += w;
            }
          }
          if (sum_w > 0.0) {
            for (auto &item : target_p[best_v]) {
              item.second /= sum_w;
            }
            H_diag[best_v] = 100.0;
            comp_handle_counts[vert_comp[best_v]]++;
          }
        }
      }
    }
  }

  /* Ensure every disconnected mesh component has at least one handle constraint. */
  for (const int c : comp_verts.index_range()) {
    if (comp_handle_counts[c] > 0 || comp_verts[c].is_empty()) {
      continue;
    }
    int best_v = comp_verts[c][0];
    float best_d = closest_any_dist[best_v];
    for (const int v : comp_verts[c]) {
      if (closest_any_dist[v] < best_d) {
        best_d = closest_any_dist[v];
        best_v = v;
      }
    }
    H_diag[best_v] = 100.0;
    target_p[best_v].append({closest_any_src[best_v], 1.0});
  }

  if (bvhtree != nullptr) {
    BLI_bvhtree_free(bvhtree);
  }

  /* Add handle stiffness H + diagonal regularization to Q, then factorize ONCE. */
  const double reg = std::max(double(params.regularization), 1e-8);
  std::vector<Eigen::Triplet<double>> h_triplets;
  h_triplets.reserve(verts_num);
  for (const int v : IndexRange(verts_num)) {
    h_triplets.emplace_back(v, v, H_diag[v] + reg);
  }
  Eigen::SparseMatrix<double> H_mat(verts_num, verts_num);
  H_mat.setFromTriplets(h_triplets.begin(), h_triplets.end());
  const Eigen::SparseMatrix<double> A = Q + H_mat;

  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
  ldlt.compute(A);
  const bool ldlt_ok = (ldlt.info() == Eigen::Success);

  Eigen::SparseLU<Eigen::SparseMatrix<double>> lu;
  if (!ldlt_ok) {
    lu.compute(A);
    if (lu.info() != Eigen::Success) {
      if (r_error_message) {
        *r_error_message = "Biharmonic Weighting: sparse factorization failed";
      }
      r_weights.offsets_data.fill(0);
      return false;
    }
  }

  /* Solve per-bone biharmonic weights (in parallel when SimplicialLDLT succeeded). */
  Array<Array<float>> bone_solutions(num_sources, Array<float>(verts_num, 0.0f));
  auto solve_for_source = [&](const int s) {
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(verts_num);
    for (const int v : IndexRange(verts_num)) {
      double pv = 0.0;
      for (const auto &[src_idx, w] : target_p[v]) {
        if (src_idx == s) {
          pv += w;
        }
      }
      rhs[v] = H_diag[v] * pv + ( (closest_any_src[v] == s) ? reg : 0.0 );
    }
    Eigen::VectorXd sol;
    if (ldlt_ok) {
      sol = ldlt.solve(rhs);
    }
    else {
      sol = lu.solve(rhs);
    }
    for (const int v : IndexRange(verts_num)) {
      const double val = sol[v];
      bone_solutions[s][v] = (std::isfinite(val) && val > 1e-5) ? float(val) : 0.0f;
    }
  };

  if (ldlt_ok) {
    threading::parallel_for(IndexRange(num_sources), 1, [&](const IndexRange range) {
      for (const int s : range) {
        solve_for_source(s);
      }
    });
  }
  else {
    for (const int s : IndexRange(num_sources)) {
      solve_for_source(s);
    }
  }

  /* Clamp >= 0, keep top Max Influences, sort descending, and normalize to sum 1.0. */
  Array<Vector<std::pair<int, float>, 4>> per_vert(verts_num);
  threading::parallel_for(IndexRange(verts_num), 512, [&](const IndexRange range) {
    for (const int v : range) {
      auto &infls = per_vert[v];
      for (const int s : IndexRange(num_sources)) {
        const float w = bone_solutions[s][v];
        if (w > 0.0f) {
          infls.append({source_to_bone[s], w});
        }
      }
      if (infls.is_empty() && params.fallback_closest_bone) {
        infls.append({source_to_bone[closest_any_src[v]], 1.0f});
      }
      if (infls.size() > 1) {
        std::sort(infls.begin(), infls.end(), [](const auto &a, const auto &b) {
          return a.second > b.second || (a.second == b.second && a.first < b.first);
        });
        if (infls.size() > max_influences) {
          infls.resize(max_influences);
        }
      }
      float sum = 0.0f;
      for (const auto &item : infls) {
        sum += item.second;
      }
      if (sum > 1e-8f) {
        const float inv_sum = 1.0f / sum;
        for (auto &item : infls) {
          item.second *= inv_sum;
        }
      }
      else {
        infls.clear();
        if (params.fallback_closest_bone) {
          infls.append({source_to_bone[closest_any_src[v]], 1.0f});
        }
      }
    }
  });

  pack_per_vert_influences(per_vert, r_weights);
  return true;
}

bool capture_bone_proximity_weights(const Mesh &mesh,
                                    const bke::ArmatureGeometry &armature,
                                    const IndexMask &bone_selection,
                                    const BoneProximityParams &params,
                                    VertexSkinWeights &r_weights)
{
  const int verts_num = mesh.verts_num;
  r_weights.offsets_data.reinitialize(verts_num + 1);
  r_weights.bone_indices.clear();
  r_weights.bone_weights.clear();

  if (verts_num == 0 || armature.bones_num() == 0 || bone_selection.is_empty()) {
    r_weights.offsets_data.fill(0);
    return true;
  }

  const Span<float3> positions = mesh.vert_positions();
  for (const float3 &p : positions) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
      r_weights.offsets_data.fill(0);
      return false;
    }
  }

  const int max_influences = std::max(params.max_influences, 1);
  const float radius = params.radius;
  const float exponent = std::clamp(params.falloff_exponent, 0.05f, 32.0f);

  const int num_sources = int(bone_selection.size());
  Array<int> source_to_bone(num_sources);
  Array<float3> source_roots(num_sources);
  Array<float3> source_tips(num_sources);
  const Span<float4x4> rest_transforms = armature.rest_transforms();

  bone_selection.foreach_index([&](const int bone_i, const int src_i) {
    source_to_bone[src_i] = bone_i;
    const float4x4 rest_mat = (bone_i < rest_transforms.size()) ? rest_transforms[bone_i] :
                                                                  float4x4::identity();
    extract_bone_rest_segment(rest_mat, source_roots[src_i], source_tips[src_i]);
  });

  Array<Vector<std::pair<int, float>, 4>> per_vert(verts_num);
  threading::parallel_for(IndexRange(verts_num), 512, [&](const IndexRange range) {
    Vector<std::pair<float, int>, 16> dists;
    for (const int v : range) {
      dists.clear();
      for (const int s : IndexRange(num_sources)) {
        const float d = point_to_segment_distance(positions[v], source_roots[s], source_tips[s]);
        dists.append({d, s});
      }
      std::sort(dists.begin(), dists.end(), [](const auto &a, const auto &b) {
        return a.first < b.first || (a.first == b.first && a.second < b.second);
      });

      auto &infls = per_vert[v];
      const float min_d = dists[0].first;
      const int keep_n = std::min(int(dists.size()), max_influences);

      if (radius > 0.0f && min_d < radius) {
        /* Smooth compact capsule kernel inside `radius` combined with inverse-distance sharpness. */
        const float eps_d = std::max(radius * 1e-4f, 1e-6f);
        const float ref_d = std::max(min_d, eps_d);
        for (int k = 0; k < keep_n; k++) {
          const float d = dists[k].first;
          if (d >= radius) {
            break;
          }
          const float u = d / radius;
          const float compact_window = math::square(1.0f - u);
          const float inv_pow = std::pow(ref_d / std::max(d, eps_d), exponent);
          const float w = compact_window * inv_pow;
          if (w > 0.0f && std::isfinite(w)) {
            infls.append({source_to_bone[dists[k].second], w});
          }
        }
      }

      /* Fallback if `radius <= 0` (unbounded) or vertex lies outside all bone capsules. */
      if (infls.is_empty()) {
        const float ref_d = std::max(min_d, 1e-5f);
        for (int k = 0; k < keep_n; k++) {
          const float d = std::max(dists[k].first, 1e-5f);
          const float w = std::pow(ref_d / d, exponent);
          if (w > 0.0f && std::isfinite(w)) {
            infls.append({source_to_bone[dists[k].second], w});
          }
        }
      }

      if (infls.size() > 1) {
        std::sort(infls.begin(), infls.end(), [](const auto &a, const auto &b) {
          return a.second > b.second || (a.second == b.second && a.first < b.first);
        });
      }

      float sum = 0.0f;
      for (const auto &item : infls) {
        sum += item.second;
      }
      if (sum > 1e-8f) {
        const float inv_sum = 1.0f / sum;
        for (auto &item : infls) {
          item.second *= inv_sum;
        }
      }
      else {
        infls.clear();
        infls.append({source_to_bone[dists[0].second], 1.0f});
      }
    }
  });

  pack_per_vert_influences(per_vert, r_weights);
  return true;
}

bool capture_bone_rigid_shell_weights(const Mesh &mesh,
                                      const bke::ArmatureGeometry &armature,
                                      const IndexMask &bone_selection,
                                      VertexSkinWeights &r_weights)
{
  const int verts_num = mesh.verts_num;
  r_weights.offsets_data.reinitialize(verts_num + 1);
  r_weights.bone_indices.clear();
  r_weights.bone_weights.clear();

  if (verts_num == 0 || armature.bones_num() == 0 || bone_selection.is_empty()) {
    r_weights.offsets_data.fill(0);
    return true;
  }

  const Span<float3> positions = mesh.vert_positions();
  for (const float3 &p : positions) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
      r_weights.offsets_data.fill(0);
      return false;
    }
  }

  const int num_sources = int(bone_selection.size());
  Array<int> source_to_bone(num_sources);
  Array<float3> source_roots(num_sources);
  Array<float3> source_tips(num_sources);
  const Span<float4x4> rest_transforms = armature.rest_transforms();

  bone_selection.foreach_index([&](const int bone_i, const int src_i) {
    source_to_bone[src_i] = bone_i;
    const float4x4 rest_mat = (bone_i < rest_transforms.size()) ? rest_transforms[bone_i] :
                                                                  float4x4::identity();
    extract_bone_rest_segment(rest_mat, source_roots[src_i], source_tips[src_i]);
  });

  /* Partition vertices into connected shells via edges and face loops. */
  DisjointSet dsu(verts_num);
  for (const int2 &e : mesh.edges()) {
    dsu.unite(e.x, e.y);
  }
  const OffsetIndices<int> faces = mesh.faces();
  const Span<int> corner_verts = mesh.corner_verts();
  for (const int f : faces.index_range()) {
    const IndexRange face = faces[f];
    if (face.size() >= 2) {
      const int first_v = corner_verts[face.first()];
      for (const int c : face.drop_front(1)) {
        dsu.unite(first_v, corner_verts[c]);
      }
    }
  }

  Map<int, int> root_to_shell;
  Array<int> vert_shell(verts_num);
  Vector<double3> shell_sum_pos;
  Vector<Vector<int>> shell_verts;

  for (const int v : IndexRange(verts_num)) {
    const int r = dsu.find(v);
    const int shell_i = root_to_shell.lookup_or_add_cb(r, [&]() {
      const int id = int(shell_verts.size());
      shell_sum_pos.append(double3(0.0));
      shell_verts.append({});
      return id;
    });
    vert_shell[v] = shell_i;
    shell_sum_pos[shell_i] += double3(positions[v].x, positions[v].y, positions[v].z);
    shell_verts[shell_i].append(v);
  }

  /* Assign each connected shell 100% rigid weight to the single nearest bone to its centroid
   * (with mean vertex-to-segment distance tie-breaking for coaxial bones). */
  const int num_shells = int(shell_verts.size());
  Array<int> shell_bone(num_shells, source_to_bone[0]);

  threading::parallel_for(IndexRange(num_shells), 64, [&](const IndexRange range) {
    for (const int sh : range) {
      const Span<int> s_verts = shell_verts[sh];
      const double inv_n = 1.0 / double(std::max<int64_t>(s_verts.size(), 1));
      const float3 centroid(float(shell_sum_pos[sh].x * inv_n),
                            float(shell_sum_pos[sh].y * inv_n),
                            float(shell_sum_pos[sh].z * inv_n));

      int best_bone = source_to_bone[0];
      float best_centroid_d = std::numeric_limits<float>::max();
      double best_mean_d = std::numeric_limits<double>::max();

      for (const int s : IndexRange(num_sources)) {
        const float cd = point_to_segment_distance(centroid, source_roots[s], source_tips[s]);
        if (cd < best_centroid_d - 1e-5f) {
          best_centroid_d = cd;
          best_bone = source_to_bone[s];
          best_mean_d = std::numeric_limits<double>::max();
        }
        else if (std::abs(cd - best_centroid_d) <= 1e-5f) {
          if (best_mean_d == std::numeric_limits<double>::max()) {
            /* Lazily compute mean distance for previous best if tied. */
            int prev_s = 0;
            for (const int k : IndexRange(num_sources)) {
              if (source_to_bone[k] == best_bone) {
                prev_s = k;
                break;
              }
            }
            double sum_prev = 0.0;
            for (const int v : s_verts) {
              sum_prev += double(point_to_segment_distance(
                  positions[v], source_roots[prev_s], source_tips[prev_s]));
            }
            best_mean_d = sum_prev * inv_n;
          }
          double sum_cur = 0.0;
          for (const int v : s_verts) {
            sum_cur += double(
                point_to_segment_distance(positions[v], source_roots[s], source_tips[s]));
          }
          const double mean_cur = sum_cur * inv_n;
          if (mean_cur < best_mean_d - 1e-7 ||
              (std::abs(mean_cur - best_mean_d) <= 1e-7 && source_to_bone[s] < best_bone))
          {
            best_centroid_d = std::min(best_centroid_d, cd);
            best_mean_d = mean_cur;
            best_bone = source_to_bone[s];
          }
        }
      }
      shell_bone[sh] = best_bone;
    }
  });

  r_weights.bone_indices.resize(verts_num);
  r_weights.bone_weights.resize(verts_num);
  for (const int v : IndexRange(verts_num)) {
    r_weights.offsets_data[v] = v;
    r_weights.bone_indices[v] = shell_bone[vert_shell[v]];
    r_weights.bone_weights[v] = 1.0f;
  }
  r_weights.offsets_data[verts_num] = verts_num;
  return true;
}

bool correct_skin_weights_on_mesh(Mesh &mesh,
                                  const IndexMask &vertex_selection,
                                  const StringRef names_attribute,
                                  const StringRef weights_attribute,
                                  const SkinWeightCorrectParams &params)
{
  const int verts_num = mesh.verts_num;
  if (verts_num == 0) {
    return true;
  }

  Vector<std::string> bone_palette;
  VertexSkinWeights weights;
  if (!read_skin_weights_from_mesh_with_palette(
          mesh, bone_palette, weights, names_attribute, weights_attribute))
  {
    return false;
  }
  if (vertex_selection.is_empty()) {
    return true;
  }

  Array<bool> is_selected(verts_num, false);
  vertex_selection.foreach_index([&](const int v) { is_selected[v] = true; });

  Array<Vector<std::pair<int, float>, 4>> current(verts_num);
  threading::parallel_for(IndexRange(verts_num), 512, [&](const IndexRange range) {
    for (const int v : range) {
      const Span<int> b_idx = weights.indices_for_vert(v);
      const Span<float> b_w = weights.weights_for_vert(v);
      const int m = std::min(int(b_idx.size()), int(b_w.size()));
      auto &dst = current[v];
      for (int k = 0; k < m; k++) {
        if (b_idx[k] >= 0 && std::isfinite(b_w[k]) && b_w[k] > 0.0f) {
          dst.append({b_idx[k], b_w[k]});
        }
      }
      /* Deduplicate identical bone entries on selected vertices. */
      if (is_selected[v] && dst.size() > 1) {
        std::sort(dst.begin(), dst.end(), [](const auto &a, const auto &b) {
          return a.first < b.first;
        });
        int out_i = 0;
        for (int i = 0; i < dst.size(); i++) {
          if (out_i > 0 && dst[out_i - 1].first == dst[i].first) {
            dst[out_i - 1].second += dst[i].second;
          }
          else {
            dst[out_i++] = dst[i];
          }
        }
        dst.resize(out_i);
      }
    }
  });

  /* Step 1: Topological Laplacian weight smoothing across mesh edges. */
  const int iterations = std::clamp(params.smooth_iterations, 0, 500);
  const float factor = std::clamp(params.smooth_factor, 0.0f, 1.0f);
  if (iterations > 0 && factor > 1e-7f && mesh.edges_num > 0) {
    const Span<int2> edges = mesh.edges();
    Array<int> adj_offsets;
    Array<int> adj_edges;
    const GroupedSpan<int> adjacent = bke::mesh::build_vert_to_edge_map(
        edges, verts_num, adj_offsets, adj_edges);

    Array<Vector<std::pair<int, float>, 4>> next(verts_num);
    for (int iter = 0; iter < iterations; iter++) {
      threading::parallel_for(IndexRange(verts_num), 512, [&](const IndexRange range) {
        Vector<std::pair<int, float>, 32> accum;
        for (const int v : range) {
          const Span<int> v_edges = adjacent[v];
          if (!is_selected[v] || v_edges.is_empty()) {
            next[v] = current[v];
            continue;
          }
          accum.clear();
          const float self_scale = 1.0f - factor;
          if (self_scale > 1e-7f) {
            for (const auto &[b, w] : current[v]) {
              accum.append({b, w * self_scale});
            }
          }
          const float nbr_scale = factor / float(v_edges.size());
          for (const int edge_i : v_edges) {
            const int nbr = bke::mesh::edge_other_vert(edges[edge_i], v);
            for (const auto &[b, w] : current[nbr]) {
              accum.append({b, w * nbr_scale});
            }
          }

          auto &dst = next[v];
          dst.clear();
          if (!accum.is_empty()) {
            std::sort(accum.begin(), accum.end(), [](const auto &a, const auto &b) {
              return a.first < b.first;
            });
            for (int i = 0; i < accum.size();) {
              const int bone = accum[i].first;
              float sum_w = accum[i].second;
              int j = i + 1;
              while (j < accum.size() && accum[j].first == bone) {
                sum_w += accum[j].second;
                j++;
              }
              if (sum_w > 1e-8f) {
                dst.append({bone, sum_w});
              }
              i = j;
            }
          }
        }
      });
      std::swap(current, next);
    }
  }

  /* Step 2: Prune below threshold, sort descending, cap to Max Influences, and normalize. */
  const float threshold = std::max(params.prune_threshold, 0.0f);
  const int max_influences = std::max(params.max_influences, 1);
  const bool do_normalize = params.normalize;

  vertex_selection.foreach_index(
      [&](const int v) {
        auto &infls = current[v];
        int write_i = 0;
        for (int read_i = 0; read_i < infls.size(); read_i++) {
          const float w = infls[read_i].second;
          if (std::isfinite(w) && w > 0.0f && w >= threshold) {
            infls[write_i++] = infls[read_i];
          }
        }
        infls.resize(write_i);

        if (infls.size() > 1) {
          std::sort(infls.begin(), infls.end(), [](const auto &a, const auto &b) {
            return a.second > b.second || (a.second == b.second && a.first < b.first);
          });
          if (infls.size() > max_influences) {
            infls.resize(max_influences);
          }
        }

        if (do_normalize && !infls.is_empty()) {
          float sum = 0.0f;
          for (const auto &item : infls) {
            sum += item.second;
          }
          if (sum > 1e-8f) {
            const float inv_sum = 1.0f / sum;
            for (auto &item : infls) {
              item.second *= inv_sum;
            }
          }
          else {
            infls.clear();
          }
        }
      },
      exec_mode::grain_size(512));

  VertexSkinWeights out_weights;
  pack_per_vert_influences(current, out_weights);
  return store_skin_weights_on_mesh_by_names(
      mesh, bone_palette, out_weights, names_attribute, weights_attribute);
}

std::string flip_bone_side_name(const StringRef name)
{
  if (name.is_empty() || name.size() > 250) {
    return std::string(name);
  }
  const std::string src(name);
  char flipped_buf[264] = {};
  BLI_string_flip_side_name(MutableCStr(flipped_buf, sizeof(flipped_buf)), src.c_str(), false);
  std::string flipped(flipped_buf);
  if (flipped != src) {
    return flipped;
  }

  /* Handle exact or embedded `Left`/`Right`, `left`/`right`, `LEFT`/`RIGHT` tokens
   * that `BLI_string_flip_side_name` skips when length <= 5 or after colons (e.g. Mixamo). */
  struct TokenPair {
    const char *from;
    const char *to;
  };
  static constexpr TokenPair pairs[] = {
      {"Left", "Right"},
      {"Right", "Left"},
      {"LEFT", "RIGHT"},
      {"RIGHT", "LEFT"},
      {"left", "right"},
      {"right", "left"},
  };
  for (const TokenPair &tp : pairs) {
    const size_t pos = src.find(tp.from);
    if (pos != std::string::npos) {
      std::string out = src;
      out.replace(pos, std::strlen(tp.from), tp.to);
      if (out.size() <= 255) {
        return out;
      }
    }
  }

  /* Handle two-character names such as `L` <-> `R` or `.L` <-> `.R`. */
  if (src == "L") {
    return "R";
  }
  if (src == "R") {
    return "L";
  }
  if (src == "l") {
    return "r";
  }
  if (src == "r") {
    return "l";
  }
  return src;
}

bool mirror_skin_weights_on_mesh(Mesh &mesh,
                                 const IndexMask &vertex_selection,
                                 const int axis,
                                 const bool positive_to_negative,
                                 const float search_tolerance,
                                 const bool flip_bone_names,
                                 const StringRef names_attribute,
                                 const StringRef weights_attribute)
{
  const int verts_num = mesh.verts_num;
  if (verts_num == 0) {
    return true;
  }

  Vector<std::string> bone_palette;
  VertexSkinWeights weights;
  if (!read_skin_weights_from_mesh_with_palette(
          mesh, bone_palette, weights, names_attribute, weights_attribute))
  {
    return false;
  }
  if (vertex_selection.is_empty()) {
    return true;
  }

  const int clamped_axis = std::clamp(axis, 0, 2);
  const float tol = std::max(search_tolerance, 0.0f);
  const float max_dist_sq = std::nextafter(tol * tol, std::numeric_limits<float>::max());
  const float seam_eps = 1e-5f;

  /* Precompute flipped bone ID mapping in `bone_palette` (appending newly created flipped names). */
  const int orig_palette_size = int(bone_palette.size());
  Map<std::string, int> name_to_id;
  name_to_id.reserve(orig_palette_size * 2);
  for (const int i : IndexRange(orig_palette_size)) {
    name_to_id.add(bone_palette[i], i);
  }

  Array<int> flipped_bone_id(orig_palette_size);
  for (const int i : IndexRange(orig_palette_size)) {
    if (!flip_bone_names) {
      flipped_bone_id[i] = i;
      continue;
    }
    const std::string flipped_name = flip_bone_side_name(bone_palette[i]);
    flipped_bone_id[i] = name_to_id.lookup_or_add_cb(flipped_name, [&]() {
      const int new_id = int(bone_palette.size());
      bone_palette.append(flipped_name);
      return new_id;
    });
  }

  const Span<float3> positions = mesh.vert_positions();
  const KDTree<float3> tree(positions);

  Array<Vector<std::pair<int, float>, 4>> out_per_vert(verts_num);
  threading::parallel_for(IndexRange(verts_num), 512, [&](const IndexRange range) {
    for (const int v : range) {
      const Span<int> b_idx = weights.indices_for_vert(v);
      const Span<float> b_w = weights.weights_for_vert(v);
      const int m = std::min(int(b_idx.size()), int(b_w.size()));
      for (int k = 0; k < m; k++) {
        out_per_vert[v].append({b_idx[k], b_w[k]});
      }
    }
  });

  vertex_selection.foreach_index(
      [&](const int v) {
        const float coord = positions[v][clamped_axis];
        const bool is_on_seam = std::abs(coord) <= seam_eps;
        const bool is_target_side = positive_to_negative ? (coord < -seam_eps) :
                                                           (coord > seam_eps);
        if (!is_target_side && !is_on_seam) {
          return;
        }

        float3 mirrored = positions[v];
        mirrored[clamped_axis] = -mirrored[clamped_axis];
        const int src_v = tree.find_nearest(mirrored, max_dist_sq);
        if (src_v < 0) {
          return;
        }

        const Span<int> src_idx = weights.indices_for_vert(src_v);
        const Span<float> src_w = weights.weights_for_vert(src_v);
        const int m = std::min(int(src_idx.size()), int(src_w.size()));

        Vector<std::pair<int, float>, 16> combined;
        if (is_on_seam && src_v == v && flip_bone_names) {
          /* Center-plane vertex matched to itself: symmetrize (orig + flipped) * 0.5. */
          for (int k = 0; k < m; k++) {
            const int b = src_idx[k];
            const float hw = 0.5f * src_w[k];
            combined.append({b, hw});
            combined.append({flipped_bone_id[b], hw});
          }
        }
        else {
          for (int k = 0; k < m; k++) {
            combined.append({flipped_bone_id[src_idx[k]], src_w[k]});
          }
        }

        auto &dst = out_per_vert[v];
        dst.clear();
        if (!combined.is_empty()) {
          std::sort(combined.begin(), combined.end(), [](const auto &a, const auto &b) {
            return a.first < b.first;
          });
          for (int i = 0; i < combined.size();) {
            const int bone = combined[i].first;
            float sum_w = combined[i].second;
            int j = i + 1;
            while (j < combined.size() && combined[j].first == bone) {
              sum_w += combined[j].second;
              j++;
            }
            if (sum_w > 0.0f) {
              dst.append({bone, sum_w});
            }
            i = j;
          }
          std::sort(dst.begin(), dst.end(), [](const auto &a, const auto &b) {
            return a.second > b.second || (a.second == b.second && a.first < b.first);
          });
        }
      },
      exec_mode::grain_size(512));

  VertexSkinWeights out_weights;
  pack_per_vert_influences(out_per_vert, out_weights);
  return store_skin_weights_on_mesh_by_names(
      mesh, bone_palette, out_weights, names_attribute, weights_attribute);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Algorithm 1: Linear Blend Skinning (LBS)
 * \{ */

void deform_positions_lbs(MutableSpan<float3> positions,
                          const bke::ArmatureGeometry &armature,
                          const VertexSkinWeights &weights,
                          const IndexMask &vertex_selection) {
  const int bones_num = armature.bones_num();
  if (positions.is_empty() || bones_num == 0 ||
      weights.verts_num() != positions.size() || vertex_selection.is_empty()) {
    return;
  }

  const Array<float4x4> deform_mats = compute_all_deform_matrices(armature);

  vertex_selection.foreach_index(
      [&](const int v) {
        const Span<int> b_indices = weights.indices_for_vert(v);
        const Span<float> b_weights = weights.weights_for_vert(v);
        const int m = std::min(int(b_indices.size()), int(b_weights.size()));
        if (m == 0) {
          return;
        }

        const float3 rest_pos = positions[v];
        float3 accum(0.0f);
        float total_w = 0.0f;
        for (int k = 0; k < m; k++) {
          const int b = b_indices[k];
          const float w = b_weights[k];
          if (b >= 0 && b < bones_num && w > 0.0f) {
            accum += w * math::transform_point(deform_mats[b], rest_pos);
            total_w += w;
          }
        }
        if (total_w > 1e-8f) {
          positions[v] = accum / total_w;
        }
      },
      exec_mode::grain_size(512));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Algorithm 2: Dual Quaternion Skinning (DQS)
 * \{ */

static float3 eval_single_vertex_dqs(const float3 &rest_pos,
                                     const Span<int> b_indices,
                                     const Span<float> b_weights,
                                     const Span<DualQuat> bone_dquats) {
  const int bones_num = int(bone_dquats.size());
  const int m = std::min(int(b_indices.size()), int(b_weights.size()));
  if (m == 0) {
    return rest_pos;
  }

  /* Find dominant-weight bone first so hemisphere alignment is
   * order-independent. */
  int best_k = -1;
  float best_w = 0.0f;
  for (int k = 0; k < m; k++) {
    const int b = b_indices[k];
    const float w = b_weights[k];
    if (b >= 0 && b < bones_num && w > best_w) {
      best_w = w;
      best_k = k;
    }
  }
  if (best_k < 0) {
    return rest_pos;
  }

  DualQuat dq_sum = {};
  float total_w = 0.0f;

  add_weighted_dq_dq_pivot(&dq_sum, &bone_dquats[b_indices[best_k]], rest_pos,
                           best_w, false);
  total_w += best_w;

  for (int k = 0; k < m; k++) {
    if (k == best_k) {
      continue;
    }
    const int b = b_indices[k];
    const float w = b_weights[k];
    if (b >= 0 && b < bones_num && w > 0.0f) {
      add_weighted_dq_dq_pivot(&dq_sum, &bone_dquats[b], rest_pos, w, false);
      total_w += w;
    }
  }

  if (total_w <= 1e-8f) {
    return rest_pos;
  }

  normalize_dq(&dq_sum, total_w);
  const float q_len_sq = dot_v4v4(dq_sum.quat, dq_sum.quat);
  if (q_len_sq <= 1e-12f) {
    return rest_pos;
  }

  float3 out_co = rest_pos;
  mul_v3m3_dq(out_co, nullptr, &dq_sum);
  return out_co;
}

void deform_positions_dqs(MutableSpan<float3> positions,
                          const bke::ArmatureGeometry &armature,
                          const VertexSkinWeights &weights,
                          const IndexMask &vertex_selection) {
  const int bones_num = armature.bones_num();
  if (positions.is_empty() || bones_num == 0 ||
      weights.verts_num() != positions.size() || vertex_selection.is_empty()) {
    return;
  }

  const Array<float4x4> deform_mats = compute_all_deform_matrices(armature);
  const Array<DualQuat> bone_dquats =
      compute_all_deform_dual_quats(armature, deform_mats);

  vertex_selection.foreach_index(
      [&](const int v) {
        positions[v] =
            eval_single_vertex_dqs(positions[v], weights.indices_for_vert(v),
                                   weights.weights_for_vert(v), bone_dquats);
      },
      exec_mode::grain_size(512));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Algorithm 3: Disney Optimized Centers of Rotation (Le & Hodgins,
 * SIGGRAPH 2016)
 * \{ */

namespace {

struct TriPairContrib {
  int tri_index;
  float w_tj;
  float w_tk;
};

using SparseWeights = Vector<std::pair<int, float>, 8>;

struct IntegrationVertex {
  float3 position;
  SparseWeights weights;
};

template <typename Fn>
static void foreach_weight_pair(const SparseWeights &a, const SparseWeights &b,
                                Fn fn) {
  int i = 0;
  int j = 0;
  while (i < a.size() || j < b.size()) {
    if (j == b.size() || (i < a.size() && a[i].first < b[j].first)) {
      fn(a[i].first, a[i].second, 0.0f);
      i++;
    } else if (i == a.size() || b[j].first < a[i].first) {
      fn(b[j].first, 0.0f, b[j].second);
      j++;
    } else {
      fn(a[i].first, a[i].second, b[j].second);
      i++;
      j++;
    }
  }
}

template <typename Fn>
static void subdivide_weight_triangle(const IntegrationVertex &a,
                                      const IntegrationVertex &b,
                                      const IntegrationVertex &c,
                                      const Fn &integrate) {
  /* Equation (4) uses midpoint bisection until the edge's L2 weight distance is
   * <= 0.1. */
  const IntegrationVertex *vertices[] = {&a, &b, &c};
  float max_distance_squared = 0.01f;
  int split_edge = -1;
  for (const int edge : IndexRange(3)) {
    float distance_squared = 0.0f;
    foreach_weight_pair(vertices[edge]->weights,
                        vertices[(edge + 1) % 3]->weights,
                        [&](int, const float w1, const float w2) {
                          const float delta = w1 - w2;
                          distance_squared += delta * delta;
                        });
    if (distance_squared > max_distance_squared) {
      max_distance_squared = distance_squared;
      split_edge = edge;
    }
  }
  if (split_edge == -1) {
    integrate(a, b, c);
    return;
  }

  const IntegrationVertex &start = *vertices[split_edge];
  const IntegrationVertex &end = *vertices[(split_edge + 1) % 3];
  const IntegrationVertex &opposite = *vertices[(split_edge + 2) % 3];
  IntegrationVertex middle{(start.position + end.position) * 0.5f, {}};
  foreach_weight_pair(start.weights, end.weights,
                      [&](const int bone, float w1, float w2) {
                        middle.weights.append({bone, (w1 + w2) * 0.5f});
                      });
  subdivide_weight_triangle(start, middle, opposite, integrate);
  subdivide_weight_triangle(middle, end, opposite, integrate);
}

static uint64_t pack_bone_pair(const int b_low, const int b_high) {
  return (uint64_t(uint32_t(b_low)) << 32) | uint64_t(uint32_t(b_high));
}

/**
 * Extract normalized, unique, bone-index-sorted `(bone, weight)` entries for a
 * vertex.
 */
static void
gather_sorted_vertex_weights(const Span<int> b_indices,
                             const Span<float> b_weights, const int bones_num,
                             Vector<std::pair<int, float>, 8> &r_sorted) {
  r_sorted.clear();
  const int m = std::min(int(b_indices.size()), int(b_weights.size()));
  float sum = 0.0f;
  for (int k = 0; k < m; k++) {
    const int b = b_indices[k];
    const float w = b_weights[k];
    if (b >= 0 && b < bones_num && w > 0.0f) {
      r_sorted.append({b, w});
      sum += w;
    }
  }
  if (r_sorted.is_empty() || sum <= 1e-8f) {
    r_sorted.clear();
    return;
  }

  std::sort(r_sorted.begin(), r_sorted.end(),
            [](const std::pair<int, float> &a, const std::pair<int, float> &b) {
              return a.first < b.first;
            });

  /* Merge duplicate bone indices if any and normalize. */
  const float inv_sum = 1.0f / sum;
  int write_i = 0;
  for (int read_i = 0; read_i < r_sorted.size(); read_i++) {
    const int b = r_sorted[read_i].first;
    const float w = r_sorted[read_i].second * inv_sum;
    if (write_i > 0 && r_sorted[write_i - 1].first == b) {
      r_sorted[write_i - 1].second += w;
    } else {
      r_sorted[write_i++] = {b, w};
    }
  }
  r_sorted.resize(write_i);
}

} // namespace

OCoRCenters compute_ocor_centers(const Mesh &rest_mesh,
                                 const VertexSkinWeights &weights,
                                 const int bones_num, const float sigma) {
  const int verts_num = rest_mesh.verts_num;
  OCoRCenters result;
  result.centers.reinitialize(verts_num);
  result.centers.fill(float3(0.0f));
  result.valid.reinitialize(verts_num);
  result.valid.fill(false);

  if (verts_num == 0 || bones_num < 2 || weights.verts_num() != verts_num) {
    return result;
  }

  const Span<float3> rest_positions = rest_mesh.vert_positions();
  const Span<int> corner_verts = rest_mesh.corner_verts();
  const Span<int3> corner_tris = rest_mesh.corner_tris();
  const int tris_num = int(corner_tris.size());
  if (tris_num == 0) {
    return result;
  }

  const float safe_sigma = std::max(sigma, 1e-4f);
  const float inv_sigma_sq = 1.0f / (safe_sigma * safe_sigma);

  /* Precompute sorted normalized weights per vertex. */
  Array<Vector<std::pair<int, float>, 8>> vert_sorted_weights(verts_num);
  threading::parallel_for(
      IndexRange(verts_num), 512, [&](const IndexRange range) {
        for (const int v : range) {
          gather_sorted_vertex_weights(weights.indices_for_vert(v),
                                       weights.weights_for_vert(v), bones_num,
                                       vert_sorted_weights[v]);
        }
      });

  /* Precompute triangle areas, centroids, and exact sparse bone-pair index
   * `pair_to_tris`. Only triangles where BOTH `w_tj > 0` and `w_tk > 0`
   * contribute to pair `(j < k)` in Le & Hodgins (2016) Eq. 4, making exact
   * OCoR evaluation O(local joint triangles) per vertex. */
  Vector<float> tri_areas;
  Vector<float3> tri_area_centroids;
  Map<uint64_t, Vector<TriPairContrib>> pair_to_tris;

  Vector<std::pair<int, float>, 16> tri_weights;
  auto integrate = [&](const IntegrationVertex &a, const IntegrationVertex &b,
                       const IntegrationVertex &c) {
    const float area = math::area_tri(a.position, b.position, c.position);
    if (area <= 1e-12f) {
      return;
    }

    tri_weights.clear();
    for (const IntegrationVertex *corner : {&a, &b, &c}) {
      for (const auto &bw : corner->weights) {
        tri_weights.append({bw.first, bw.second * (1.0f / 3.0f)});
      }
    }
    if (tri_weights.size() < 2) {
      return;
    }

    std::sort(tri_weights.begin(), tri_weights.end(),
              [](const std::pair<int, float> &a,
                 const std::pair<int, float> &b) { return a.first < b.first; });
    int uniq_n = 0;
    for (int i = 0; i < tri_weights.size(); i++) {
      if (uniq_n > 0 && tri_weights[uniq_n - 1].first == tri_weights[i].first) {
        tri_weights[uniq_n - 1].second += tri_weights[i].second;
      } else {
        tri_weights[uniq_n++] = tri_weights[i];
      }
    }
    tri_weights.resize(uniq_n);

    if (uniq_n < 2) {
      return;
    }

    const int tri_index = tri_areas.append_and_get_index(area);
    tri_area_centroids.append((area / 3.0f) *
                              (a.position + b.position + c.position));
    for (int first = 0; first < uniq_n; first++) {
      for (int second = first + 1; second < uniq_n; second++) {
        const uint64_t key =
            pack_bone_pair(tri_weights[first].first, tri_weights[second].first);
        pair_to_tris.lookup_or_add_default(key).append(TriPairContrib{
            tri_index, tri_weights[first].second, tri_weights[second].second});
      }
    }
  };
  for (const int3 &triangle : corner_tris) {
    const int a = corner_verts[triangle[0]];
    const int b = corner_verts[triangle[1]];
    const int c = corner_verts[triangle[2]];
    subdivide_weight_triangle({rest_positions[a], vert_sorted_weights[a]},
                              {rest_positions[b], vert_sorted_weights[b]},
                              {rest_positions[c], vert_sorted_weights[c]},
                              integrate);
  }

  /* Evaluate `p_i^*` in parallel across all vertices with >= 2 active bone
   * weights. */
  threading::parallel_for(
      IndexRange(verts_num), 256, [&](const IndexRange range) {
        for (const int v : range) {
          const auto &vw = vert_sorted_weights[v];
          if (vw.size() < 2) {
            continue;
          }

          double den = 0.0;
          double num_x = 0.0;
          double num_y = 0.0;
          double num_z = 0.0;

          for (int a = 0; a < vw.size(); a++) {
            const int b_j = vw[a].first;
            const float w_pj = vw[a].second;
            for (int b = a + 1; b < vw.size(); b++) {
              const int b_k = vw[b].first;
              const float w_pk = vw[b].second;
              const Vector<TriPairContrib> *tris =
                  pair_to_tris.lookup_ptr(pack_bone_pair(b_j, b_k));
              if (tris == nullptr) {
                continue;
              }

              const float prod_p = w_pj * w_pk;
              for (const TriPairContrib &tc : *tris) {
                const float diff = w_pj * tc.w_tk - w_pk * tc.w_tj;
                const float sim = prod_p * (tc.w_tj * tc.w_tk) *
                                  std::exp(-(diff * diff) * inv_sigma_sq);
                if (sim <= 0.0f) {
                  continue;
                }
                const double sa = double(sim) * double(tri_areas[tc.tri_index]);
                const float3 &ac = tri_area_centroids[tc.tri_index];
                den += sa;
                num_x += double(sim) * double(ac.x);
                num_y += double(sim) * double(ac.y);
                num_z += double(sim) * double(ac.z);
              }
            }
          }

          if (den > 1e-12) {
            const double inv_den = 1.0 / den;
            result.centers[v] =
                float3(float(num_x * inv_den), float(num_y * inv_den),
                       float(num_z * inv_den));
            result.valid[v] = true;
          }
        }
      });

  return result;
}

static void deform_positions_ocor(MutableSpan<float3> positions,
                                  const bke::ArmatureGeometry &armature,
                                  const VertexSkinWeights &weights,
                                  const IndexMask &vertex_selection,
                                  const Span<float3> centers,
                                  const Span<bool> valid) {
  const int bones_num = armature.bones_num();
  if (positions.is_empty() || bones_num == 0 ||
      weights.verts_num() != positions.size() || vertex_selection.is_empty()) {
    return;
  }

  const Array<float4x4> deform_mats = compute_all_deform_matrices(armature);
  const Array<DualQuat> bone_dquats =
      compute_all_deform_dual_quats(armature, deform_mats);
  const Array<math::Quaternion> bone_rots =
      compute_all_deform_rotations(bone_dquats);

  vertex_selection.foreach_index(
      [&](const int v) {
        const Span<int> b_indices = weights.indices_for_vert(v);
        const Span<float> b_weights = weights.weights_for_vert(v);
        const int m = std::min(int(b_indices.size()), int(b_weights.size()));
        if (m == 0) {
          return;
        }

        const float3 rest_pos = positions[v];

        /* Fallback to DQS for single-bone vertices or degenerate similarity
         * denominator. */
        if (!valid[v]) {
          positions[v] = eval_single_vertex_dqs(rest_pos, b_indices, b_weights,
                                                bone_dquats);
          return;
        }

        /* Find dominant influence for hemisphere-aligned quaternion blending
         * (QLB). */
        int best_k = -1;
        float best_w = 0.0f;
        for (int k = 0; k < m; k++) {
          const int b = b_indices[k];
          const float w = b_weights[k];
          if (b >= 0 && b < bones_num && w > best_w) {
            best_w = w;
            best_k = k;
          }
        }
        if (best_k < 0) {
          return;
        }

        const float3 p_star = centers[v];
        const math::Quaternion q_ref = bone_rots[b_indices[best_k]];

        float4 q_accum(0.0f);
        float3 lbs_p_star(0.0f);
        float3 blended_offset(0.0f);
        const float3 offset = rest_pos - p_star;
        float total_w = 0.0f;

        for (int k = 0; k < m; k++) {
          const int b = b_indices[k];
          const float w = b_weights[k];
          if (b < 0 || b >= bones_num || w <= 0.0f) {
            continue;
          }

          const math::Quaternion &qb = bone_rots[b];
          const float sign = (math::dot(q_ref, qb) < 0.0f) ? -1.0f : 1.0f;
          const float sw = w * sign;
          q_accum.x += sw * qb.w;
          q_accum.y += sw * qb.x;
          q_accum.z += sw * qb.y;
          q_accum.w += sw * qb.z;

          lbs_p_star += w * math::transform_point(deform_mats[b], p_star);
          const DualQuat &dq = bone_dquats[b];
          const float3 scaled_offset =
              dq.scale_weight ? float3x3(float4x4(dq.scale)) * offset : offset;
          blended_offset += w * scaled_offset;
          total_w += w;
        }

        const float q_norm = math::length(q_accum);
        if (total_w <= 1e-8f || q_norm <= 1e-8f) {
          positions[v] = eval_single_vertex_dqs(rest_pos, b_indices, b_weights,
                                                bone_dquats);
          return;
        }

        const float inv_q_norm = 1.0f / q_norm;
        const math::Quaternion r_i(
            q_accum.x * inv_q_norm, q_accum.y * inv_q_norm,
            q_accum.z * inv_q_norm, q_accum.w * inv_q_norm);

        /* Equation (3b), with linearly blended scale and shear applied before
         * rotation. */
        positions[v] =
            (math::transform_point(r_i, blended_offset) + lbs_p_star) / total_w;
      },
      exec_mode::grain_size(512));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name High-level Mesh Skinning Dispatch
 * \{ */

void deform_mesh_with_armature(Mesh &mesh,
                               const bke::ArmatureGeometry &armature,
                               const VertexSkinWeights &weights,
                               const IndexMask &vertex_selection,
                               const SkinningMethod method,
                               const Span<float3> ocor_centers,
                               const Span<bool> ocor_valid) {
  if (mesh.verts_num == 0 || armature.bones_num() == 0 ||
      vertex_selection.is_empty()) {
    return;
  }

  switch (method) {
  case SkinningMethod::LBS: {
    MutableSpan<float3> positions = mesh.vert_positions_for_write();
    deform_positions_lbs(positions, armature, weights, vertex_selection);
    mesh.tag_positions_changed();
    break;
  }
  case SkinningMethod::DQS: {
    MutableSpan<float3> positions = mesh.vert_positions_for_write();
    deform_positions_dqs(positions, armature, weights, vertex_selection);
    mesh.tag_positions_changed();
    break;
  }
  case SkinningMethod::OCoR: {
    MutableSpan<float3> positions = mesh.vert_positions_for_write();
    if (ocor_centers.size() == mesh.verts_num && ocor_valid.size() == mesh.verts_num) {
      deform_positions_ocor(positions, armature, weights, vertex_selection, ocor_centers, ocor_valid);
    }
    else {
      deform_positions_dqs(positions, armature, weights, vertex_selection);
    }
    mesh.tag_positions_changed();
    break;
  }
  }
}

/** \} */

} // namespace blender::geometry
