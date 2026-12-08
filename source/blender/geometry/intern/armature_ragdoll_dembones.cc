/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Bone Ragdoll Solver (XPBD rigid-rod dynamics) and Dem Bones Skinning Converter
 * (Le & Lewis, SIGGRAPH 2019).
 */

#include "GEO_armature_ragdoll_dembones.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/SVD>

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_kdopbvh.hh"
#include "BLI_math_base.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector.hh"
#include "BLI_offset_indices.hh"
#include "BLI_span.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"

#include "BKE_armature_geometry.hh"
#include "BKE_attribute.hh"
#include "BKE_bvhutils.hh"
#include "BKE_mesh.hh"
#include "BKE_wrangle_array.hh"

#include "GEO_armature_constraints.hh"
#include "GEO_armature_skinning.hh"

namespace blender::geometry {

namespace {

/* -------------------------------------------------------------------- */
/** \name Shared Math & Frame Utilities
 * \{ */

static float3 bone_head(const float4x4 &m)
{
  return m.location();
}

static float3 bone_tail(const float4x4 &m)
{
  return m.location() + float3(m.y_axis());
}

static float3 safe_dir(const float3 &v, const float3 &fallback)
{
  const float len = math::length(v);
  if (len > 1e-7f && std::isfinite(len)) {
    return v / len;
  }
  return fallback;
}

static math::Quaternion quat_between_unit_vecs(const float3 &from, const float3 &to)
{
  math::Quaternion q = math::Quaternion::identity();
  rotation_between_vecs_to_quat(
      q, safe_dir(from, float3(0.0f, 1.0f, 0.0f)), safe_dir(to, float3(0.0f, 1.0f, 0.0f)));
  return math::normalize(q);
}

/**
 * Extract a strictly right-handed orthonormal 3x3 rotation frame (`det = +1`)
 * aligned with the bone's primary `+Y` axis.
 */
static float3x3 orthonormal_bone_rot(const float4x4 &m)
{
  const float3 y = safe_dir(float3(m.y_axis()), float3(0.0f, 1.0f, 0.0f));
  float3 x_raw = float3(m.x_axis());
  x_raw -= y * math::dot(x_raw, y);
  if (math::length_squared(x_raw) < 1e-12f || !std::isfinite(x_raw.x + x_raw.y + x_raw.z)) {
    const float3 hint = (std::abs(y.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) :
                                                 float3(1.0f, 0.0f, 0.0f);
    x_raw = math::cross(y, hint);
  }
  const float3 x = safe_dir(x_raw, float3(1.0f, 0.0f, 0.0f));
  const float3 z = math::normalize(math::cross(x, y));
  return float3x3(x, y, z);
}

static float3x3 parallel_transport_frame(const float3x3 &base_rot, const float3 &new_y_unit)
{
  const float3 old_y = safe_dir(base_rot[1], float3(0.0f, 1.0f, 0.0f));
  const math::Quaternion swing = quat_between_unit_vecs(old_y, new_y_unit);
  float3 x_transported = math::transform_point(swing, base_rot[0]);
  x_transported -= new_y_unit * math::dot(x_transported, new_y_unit);
  if (math::length_squared(x_transported) < 1e-12f) {
    const float3 hint = (std::abs(new_y_unit.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) :
                                                          float3(1.0f, 0.0f, 0.0f);
    x_transported = math::cross(new_y_unit, hint);
  }
  const float3 x = math::normalize(x_transported);
  const float3 z = math::normalize(math::cross(x, new_y_unit));
  return float3x3(x, new_y_unit, z);
}

template<typename T>
static void write_bone_attr(bke::MutableAttributeAccessor &attrs,
                            const StringRef name,
                            const Span<T> values)
{
  bke::SpanAttributeWriter<T> writer = attrs.lookup_or_add_for_write_span<T>(
      name, bke::AttrDomain::Bone);
  if (writer) {
    writer.span.copy_from(values);
    writer.finish();
  }
}

struct ColliderInfo {
  const bke::BVHTreeFromMesh *bvh = nullptr;
  float3 bounds_min = float3(0.0f);
  float3 bounds_max = float3(0.0f);
  float diag = 1.0f;
  bool is_closed = false;
  float normal_sign = 1.0f;
};

static ColliderInfo analyze_collider_mesh(const Mesh *mesh, const bke::BVHTreeFromMesh &bvh)
{
  ColliderInfo info;
  if (mesh == nullptr || bvh.tree == nullptr || mesh->faces_num == 0 || mesh->verts_num == 0) {
    return info;
  }
  info.bvh = &bvh;
  const Span<float3> positions = bvh.vert_positions;
  if (const std::optional<Bounds<float3>> bnds = bounds::min_max(positions)) {
    info.bounds_min = bnds->min;
    info.bounds_max = bnds->max;
    info.diag = std::max(math::distance(bnds->min, bnds->max), 1e-3f);
  }

  /* Check whether every mesh edge is shared by exactly 2 faces (closed watertight manifold). */
  if (mesh->edges_num > 0 && mesh->faces_num >= 4) {
    Array<int> edge_face_counts(mesh->edges_num, 0);
    const Span<int> corner_edges = mesh->corner_edges();
    for (const int e : corner_edges) {
      if (e >= 0 && e < mesh->edges_num) {
        edge_face_counts[e]++;
      }
    }
    bool all_two = true;
    for (const int cnt : edge_face_counts) {
      if (cnt != 2) {
        all_two = false;
        break;
      }
    }
    if (all_two) {
      info.is_closed = true;
      double signed_vol_6 = 0.0;
      const Span<int> corner_verts = bvh.corner_verts;
      for (const int3 &tri : bvh.corner_tris) {
        const float3 &v0 = positions[corner_verts[tri[0]]];
        const float3 &v1 = positions[corner_verts[tri[1]]];
        const float3 &v2 = positions[corner_verts[tri[2]]];
        signed_vol_6 += double(math::dot(v0, math::cross(v1, v2)));
      }
      info.normal_sign = (signed_vol_6 >= 0.0) ? 1.0f : -1.0f;
    }
  }
  return info;
}

static bool point_inside_closed_collider(const ColliderInfo &col, const float3 &p)
{
  const bke::BVHTreeFromMesh &bvh = *col.bvh;
  static const float3 dirs[2] = {
      float3(0.37139068f, 0.7130699f, 0.5942249f),
      float3(-0.57735027f, 0.40824829f, -0.70710678f),
  };
  for (const float3 &ray_dir : dirs) {
    BVHTreeRayHit hit{};
    hit.index = -1;
    hit.dist = col.diag * 2.0f + 1.0f;
    BLI_bvhtree_ray_cast(bvh.tree,
                         p,
                         ray_dir,
                         0.0f,
                         &hit,
                         bvh.raycast_callback,
                         const_cast<bke::BVHTreeFromMesh *>(&bvh));
    if (hit.index < 0) {
      return false;
    }
    const float3 hit_n = safe_dir(float3(hit.no), float3(0.0f, 0.0f, 1.0f)) * col.normal_sign;
    const float d = math::dot(ray_dir, hit_n);
    if (std::abs(d) > 1e-3f) {
      return d > 0.0f;
    }
  }
  return false;
}

/**
 * Swept + closest-surface sphere-vs-BVH triangle mesh push-out.
 * - Swept segment ray-cast (`p_prev -> p`) prevents tunneling across thin open meshes (Grid)
 *   and fast moving capsules.
 * - Closed manifold meshes resolve arbitrarily deep interior overlap along outward normals.
 * - Open meshes only push through the underside directly beneath a face interior (never
 *   creating phantom upward cliffs past open border edges).
 */
static float3 capsule_sample_bvh_pushout(const ColliderInfo &col,
                                         const float3 &p_prev,
                                         const float3 &p,
                                         const float radius,
                                         const float max_tunnel_depth,
                                         float3 &r_contact_normal,
                                         bool &r_collided)
{
  r_collided = false;
  if (col.bvh == nullptr || col.bvh->tree == nullptr || radius < 0.0f) {
    return float3(0.0f);
  }
  const bke::BVHTreeFromMesh &bvh = *col.bvh;

  /* 1. Swept ray-cast from substep start `p_prev` to `p` to catch surface crossings. */
  const float3 seg = p - p_prev;
  const float seg_len = math::length(seg);
  if (seg_len > 1e-5f) {
    const float3 ray_dir = seg / seg_len;
    BVHTreeRayHit hit{};
    hit.index = -1;
    hit.dist = seg_len + 1e-4f;
    BLI_bvhtree_ray_cast(bvh.tree,
                         p_prev,
                         ray_dir,
                         0.0f,
                         &hit,
                         bvh.raycast_callback,
                         const_cast<bke::BVHTreeFromMesh *>(&bvh));
    if (hit.index >= 0 && hit.dist <= seg_len + 1e-5f) {
      const float3 tri_n = safe_dir(float3(hit.no), float3(0.0f, 0.0f, 1.0f)) * col.normal_sign;
      float3 push_n = tri_n;
      if (!col.is_closed) {
        const float side = (math::dot(p_prev - float3(hit.co), tri_n) >= -1e-4f) ? 1.0f : -1.0f;
        push_n = tri_n * side;
      }
      const float signed_d = math::dot(p - float3(hit.co), push_n);
      if (signed_d < radius) {
        r_contact_normal = push_n;
        r_collided = true;
        return push_n * (radius - signed_d);
      }
    }
  }

  /* 2. Closest-point & interior containment query at `p`. */
  const float pad = radius + 0.02f;
  const bool in_bounds = (p.x >= col.bounds_min.x - pad && p.x <= col.bounds_max.x + pad &&
                          p.y >= col.bounds_min.y - pad && p.y <= col.bounds_max.y + pad &&
                          p.z >= col.bounds_min.z - pad && p.z <= col.bounds_max.z + pad);
  const float query_dist = col.is_closed ? (in_bounds ? (radius + 0.6f * col.diag) : pad) :
                                           (radius + max_tunnel_depth);

  BVHTreeNearest nearest{};
  nearest.index = -1;
  nearest.dist_sq = query_dist * query_dist;
  BLI_bvhtree_find_nearest(
      bvh.tree, p, &nearest, bvh.nearest_callback, const_cast<bke::BVHTreeFromMesh *>(&bvh));
  if (nearest.index < 0) {
    return float3(0.0f);
  }

  const float3 c = float3(nearest.co);
  const float3 tri_n = safe_dir(float3(nearest.no), float3(0.0f, 0.0f, 1.0f)) * col.normal_sign;
  const float3 diff = p - c;
  const float signed_n = math::dot(diff, tri_n);
  const float dist = math::length(diff);
  const float3 tang_diff = diff - tri_n * signed_n;
  const float tang_sq = math::length_squared(tang_diff);

  if (col.is_closed) {
    const bool under_face = (signed_n < 0.0f) &&
                            (tang_sq <= 1e-6f * std::max(1.0f, dist * dist));
    const bool inside = under_face ||
                        (in_bounds && (signed_n < 0.0f) && point_inside_closed_collider(col, p));
    if (inside) {
      const float3 out_n = (tang_sq <= 1e-6f * std::max(1.0f, dist * dist)) ?
                               tri_n :
                               safe_dir(-diff, tri_n);
      const float3 push = (c - p) + out_n * radius;
      const float push_len = math::length(push);
      if (push_len > 1e-7f) {
        r_contact_normal = push / push_len;
        r_collided = true;
        return push;
      }
      return float3(0.0f);
    }
    if (dist < radius) {
      const float3 push_dir = (dist > 1e-6f) ? (diff / dist) : tri_n;
      r_contact_normal = push_dir;
      r_collided = true;
      return push_dir * (radius - dist);
    }
    return float3(0.0f);
  }

  /* Open/thin mesh (Grid, Plane, Terrain):
   * Only resolve negative-side tunneling when genuinely underneath a triangle interior
   * (`|tang_diff|` tiny), never off open border edges where `nearest.co` lies on the rim. */
  if (signed_n >= 0.0f) {
    if (dist < radius) {
      const float3 push_dir = (dist > 1e-6f) ? (diff / dist) : tri_n;
      r_contact_normal = push_dir;
      r_collided = true;
      return push_dir * (radius - dist);
    }
  }
  else {
    const float tang_tol = std::max(1e-4f, 0.02f * std::max(radius, 0.02f));
    if (tang_sq <= tang_tol * tang_tol && -signed_n < max_tunnel_depth) {
      r_contact_normal = tri_n;
      r_collided = true;
      return tri_n * (radius - signed_n);
    }
    if (dist < radius) {
      const float3 push_dir = (dist > 1e-6f) ? (diff / dist) : tri_n;
      r_contact_normal = push_dir;
      r_collided = true;
      return push_dir * (radius - dist);
    }
  }

  return float3(0.0f);
}

/** \} */

}  // namespace

/* -------------------------------------------------------------------- */
/** \name Part 1: Bone Ragdoll Solver (6-DOF Rigid-Body XPBD + Joint Limits + Active Pose)
 * \{ */

void solve_bone_ragdoll(bke::ArmatureGeometry &armature, const BoneRagdollParams &params)
{
  const int bones_num = armature.bones_num();
  if (bones_num == 0) {
    return;
  }

  const Span<int> parents = armature.parent_indices();
  const Span<int> topo = armature.topological_order();
  const Span<float4x4> rest_mats = armature.rest_transforms();
  const Array<float4x4> orig_world(armature.world_transforms());

  /* Materialize per-bone field inputs with safe fallbacks. */
  Array<bool> is_selected(bones_num, true);
  Array<bool> is_pinned(bones_num, false);
  Array<bool> is_dynamic(bones_num, true);
  Array<float> radii(bones_num, 0.06f);
  Array<float> limit_angles(bones_num, float(65.0 * M_PI / 180.0));
  Array<float> pose_stiff(bones_num, 0.0f);

  for (const int i : IndexRange(bones_num)) {
    const bool sel = params.selection ? params.selection[i] : true;
    const bool pin = params.pin_selection ? params.pin_selection[i] : false;
    is_selected[i] = sel;
    is_pinned[i] = sel && pin;
    is_dynamic[i] = sel && !pin;
    if (params.capsule_radius) {
      radii[i] = std::max(0.0f, params.capsule_radius[i]);
    }
    if (params.joint_limit_angle) {
      limit_angles[i] = std::clamp(params.joint_limit_angle[i], 0.0f, float(M_PI));
    }
    if (params.pose_stiffness) {
      pose_stiff[i] = std::max(0.0f, params.pose_stiffness[i]);
    }
  }

  /* Resolve target/kinematic pose per bone (matched by name if Target Armature is supplied).
   * Unselected bones stay at their incoming `orig_world` transform rather than snapping to target. */
  Array<float4x4> target_world(bones_num);
  for (const int i : IndexRange(bones_num)) {
    target_world[i] = orig_world[i];
    if (is_selected[i] && params.target_armature != nullptr) {
      const int fk_idx = params.target_armature->find_bone_index(armature.names()[i]);
      if (fk_idx >= 0) {
        target_world[i] = params.target_armature->world_transforms()[fk_idx];
      }
    }
  }

  /* Read persisted Simulation Zone state attributes on `AttrDomain::Bone`. */
  bke::MutableAttributeAccessor attrs = armature.attributes_for_write();
  const bke::AttributeReader<float3> prev_head_attr = attrs.lookup<float3>(
      "ragdoll_prev_head", bke::AttrDomain::Bone);
  const bke::AttributeReader<float3> prev_tail_attr = attrs.lookup<float3>(
      "ragdoll_prev_tail", bke::AttrDomain::Bone);
  const bke::AttributeReader<float3> vel_attr = attrs.lookup<float3>("ragdoll_vel",
                                                                     bke::AttrDomain::Bone);
  const bke::AttributeReader<float3> ang_vel_attr = attrs.lookup<float3>("ragdoll_ang_vel",
                                                                         bke::AttrDomain::Bone);
  const bke::AttributeReader<math::Quaternion> rot_attr = attrs.lookup<math::Quaternion>(
      "ragdoll_rot", bke::AttrDomain::Bone);
  const bke::AttributeReader<float> rest_len_attr = attrs.lookup<float>(
      "ragdoll_rest_len", bke::AttrDomain::Bone);
  const bke::AttributeReader<float3> rest_scale_attr = attrs.lookup<float3>(
      "ragdoll_rest_scale", bke::AttrDomain::Bone);

  const bool has_state = bool(prev_head_attr) && bool(prev_tail_attr) && bool(vel_attr);

  /* Precompute invariant rest geometry (NEVER overwritten by simulated frame stretch!). */
  Array<math::Quaternion> q_rest(bones_num);
  Array<float3x3> rest_rot(bones_num);
  Array<float> rest_len(bones_num);
  Array<float3> rest_scale(bones_num);
  Array<float3> parent_com_to_anchor(bones_num, float3(0.0f));
  Array<float3> child_com_to_head(bones_num, float3(0.0f));
  Array<math::Quaternion> q_rel_rest(bones_num, math::Quaternion::identity());

  for (const int i : IndexRange(bones_num)) {
    const float4x4 &rm = rest_mats[i];
    rest_rot[i] = orthonormal_bone_rot(rm);
    q_rest[i] = math::normalize(math::to_quaternion(rest_rot[i]));

    const float len_rest = bke::bone_length_from_transform(rm);
    if (!params.reset && has_state && rest_len_attr) {
      rest_len[i] = std::max(rest_len_attr.varray[i], 1e-4f);
    }
    else if (!params.reset && has_state) {
      rest_len[i] = std::max(len_rest, 1e-4f);
    }
    else {
      const float4x4 &init_mat = params.reset ? target_world[i] : orig_world[i];
      const float len_init = bke::bone_length_from_transform(init_mat);
      rest_len[i] = std::max(len_init > 1e-6f ? len_init : len_rest, 1e-4f);
    }

    if (!params.reset && has_state && rest_scale_attr) {
      rest_scale[i] = rest_scale_attr.varray[i];
    }
    else {
      const float4x4 &src_mat = (!params.reset && has_state) ?
                                    rm :
                                    (params.reset ? target_world[i] : orig_world[i]);
      const float3x3 src_rot = orthonormal_bone_rot(src_mat);
      const float sx = math::length(float3(src_mat.x_axis()));
      const float sy = math::length(float3(src_mat.y_axis()));
      const float sz_mag = math::length(float3(src_mat.z_axis()));
      const float z_sign = (math::dot(src_rot[2], float3(src_mat.z_axis())) < 0.0f) ? -1.0f :
                                                                                      1.0f;
      const float L = rest_len[i];
      rest_scale[i] = float3(
          sx > 1e-6f ? sx : L, sy > 1e-6f ? sy : L, (sz_mag > 1e-6f ? sz_mag : L) * z_sign);
    }

    child_com_to_head[i] = float3(0.0f, -0.5f * rest_len[i], 0.0f);
  }

  for (const int i : topo) {
    const int p = parents[i];
    if (p >= 0 && p < bones_num && p != i) {
      const float3 h_i_rest = bone_head(rest_mats[i]);
      const float3 com_p_rest = 0.5f * (bone_head(rest_mats[p]) + bone_tail(rest_mats[p]));
      const float len_p_rest = std::max(bke::bone_length_from_transform(rest_mats[p]), 1e-6f);
      const float scale_p = rest_len[p] / len_p_rest;
      parent_com_to_anchor[i] = (math::transpose(rest_rot[p]) * (h_i_rest - com_p_rest)) * scale_p;
      q_rel_rest[i] = math::normalize(math::invert_normalized(q_rest[p]) * q_rest[i]);
    }
  }

  /* Mass & principal inertia tensor per bone (conditioned so tiny digits do not whip at 20 rad/s
   * nor outweigh arms/torso). */
  Array<float> bone_mass(bones_num, 0.05f);
  for (const int i : IndexRange(bones_num)) {
    bone_mass[i] = std::max(rest_len[i], 0.05f);
  }
  for (int r = int(topo.size()) - 1; r >= 0; r--) {
    const int i = topo[r];
    const int p = parents[i];
    if (p >= 0 && p < bones_num && p != i) {
      bone_mass[p] += 0.10f * bone_mass[i];
    }
  }

  Array<float> inv_mass(bones_num, 0.0f);
  Array<float3> inv_I_body(bones_num, float3(0.0f));
  for (const int i : IndexRange(bones_num)) {
    if (!is_dynamic[i]) {
      continue;
    }
    const float m = bone_mass[i];
    const float L = rest_len[i];
    const float L_eff = std::max(L, 0.16f);
    const float r_eff = std::max({radii[i], 0.25f * L, 0.06f});
    const float I_perp = m * (L_eff * L_eff / 12.0f + r_eff * r_eff / 4.0f);
    const float I_axis = std::max(m * (r_eff * r_eff / 2.0f + L_eff * L_eff * 0.03f),
                                  0.40f * I_perp);
    inv_mass[i] = 1.0f / m;
    inv_I_body[i] = float3(1.0f / I_perp, 1.0f / I_axis, 1.0f / I_perp);
  }

  /* Initialize 6-DOF rigid-body state `(x_com, q, v_com, omega)` per bone. */
  Array<float3> x_com(bones_num);
  Array<math::Quaternion> q(bones_num);
  Array<float3> v_com(bones_num, float3(0.0f));
  Array<float3> omega(bones_num, float3(0.0f));

  const float influence = std::clamp(params.influence, 0.0f, 1.0f);

  if (params.reset) {
    Array<float3> x_h_out(bones_num);
    Array<float3> x_t_out(bones_num);
    MutableSpan<float4x4> world_out = armature.world_transforms_for_write();
    for (const int i : IndexRange(bones_num)) {
      const float4x4 &reset_src = is_selected[i] ? target_world[i] : orig_world[i];
      const float3x3 rot_t = orthonormal_bone_rot(reset_src);
      q[i] = math::normalize(math::to_quaternion(rot_t));
      const float3 h_pos = bone_head(reset_src);
      const float3 dir = rot_t[1];
      x_h_out[i] = h_pos;
      x_t_out[i] = h_pos + dir * rest_len[i];
      x_com[i] = 0.5f * (x_h_out[i] + x_t_out[i]);
      world_out[i] = is_selected[i] ?
                         armature_constraints::blend_transforms(
                             orig_world[i], target_world[i], influence) :
                         orig_world[i];
    }
    write_bone_attr<float3>(attrs, "ragdoll_prev_head", x_h_out);
    write_bone_attr<float3>(attrs, "ragdoll_prev_tail", x_t_out);
    write_bone_attr<float3>(attrs, "ragdoll_vel", v_com);
    write_bone_attr<float3>(attrs, "ragdoll_ang_vel", omega);
    write_bone_attr<math::Quaternion>(attrs, "ragdoll_rot", q);
    write_bone_attr<float>(attrs, "ragdoll_rest_len", rest_len);
    write_bone_attr<float3>(attrs, "ragdoll_rest_scale", rest_scale);
    return;
  }

  if (has_state) {
    for (const int i : IndexRange(bones_num)) {
      if (!is_selected[i]) {
        const float3x3 rot_0 = orthonormal_bone_rot(orig_world[i]);
        q[i] = math::normalize(math::to_quaternion(rot_0));
        x_com[i] = bone_head(orig_world[i]) + rot_0[1] * (0.5f * rest_len[i]);
        continue;
      }
      const float3 ph = prev_head_attr.varray[i];
      const float3 pt = prev_tail_attr.varray[i];
      x_com[i] = 0.5f * (ph + pt);
      v_com[i] = vel_attr.varray[i];
      if (ang_vel_attr) {
        omega[i] = ang_vel_attr.varray[i];
      }
      if (rot_attr) {
        const math::Quaternion rq = rot_attr.varray[i];
        q[i] = (math::dot(rq, rq) > 1e-8f) ?
                   math::normalize(rq) :
                   math::normalize(math::to_quaternion(orthonormal_bone_rot(orig_world[i])));
      }
      else {
        const float3 dir = safe_dir(pt - ph, rest_rot[i][1]);
        const float3x3 base = orthonormal_bone_rot(orig_world[i]);
        q[i] = math::normalize(math::to_quaternion(parallel_transport_frame(base, dir)));
      }
    }
  }
  else {
    for (const int i : IndexRange(bones_num)) {
      const float3x3 rot_0 = orthonormal_bone_rot(orig_world[i]);
      q[i] = math::normalize(math::to_quaternion(rot_0));
      const float3 h_pos = bone_head(orig_world[i]);
      x_com[i] = h_pos + rot_0[1] * (0.5f * rest_len[i]);
    }
  }

  /* Precompute target pose centers & orientations for kinematic pinning & active pose drive. */
  Array<float3> goal_com(bones_num);
  Array<math::Quaternion> goal_rot(bones_num);
  for (const int i : IndexRange(bones_num)) {
    const float3x3 rot_t = orthonormal_bone_rot(target_world[i]);
    goal_rot[i] = math::normalize(math::to_quaternion(rot_t));
    goal_com[i] = bone_head(target_world[i]) + rot_t[1] * (0.5f * rest_len[i]);
  }
  const Array<float3> kin_start_com(x_com);
  const Array<math::Quaternion> kin_start_rot(q);

  const float dt = std::clamp(params.delta_time, 0.0f, 0.25f);
  const int substeps = std::clamp(params.substeps, 1, 64);
  const float h = dt / float(substeps);
  const float lin_damp = std::max(0.0f, params.linear_damping);
  const float ang_damp = std::max(0.0f, params.angular_damping);
  const bool use_collider = (params.collider_mesh != nullptr &&
                             params.collider_mesh->faces_num > 0);
  const bke::BVHTreeFromMesh bvh = use_collider ? params.collider_mesh->bvh_corner_tris() :
                                                  bke::BVHTreeFromMesh{};
  const ColliderInfo col_info = use_collider ? analyze_collider_mesh(params.collider_mesh, bvh) :
                                               ColliderInfo{};

  struct ContactRecord {
    int bone_idx = -1;
    int tag = 0;
    float3 r_local = float3(0.0f);
    float3 normal = float3(0.0f, 0.0f, 1.0f);
    float lambda_n = 0.0f;
    float surface_gap = 0.0f;
    bool is_floor = false;
    int next_for_bone = -1;
  };

  if (dt > 1e-7f) {
    const float lin_decay = std::exp(-h * lin_damp);
    const float ang_decay = std::exp(-h * ang_damp);
    const int solver_iters = std::clamp(120 / substeps, 18, 42);
    constexpr float friction_mu_s = 0.45f;
    constexpr float friction_mu_d = 0.38f;
    constexpr float max_lin_speed = 25.0f;
    constexpr float max_ang_speed = 25.0f;

    /* Target velocities over this frame for pinned & active-drive bones. */
    const float inv_dt = 1.0f / dt;
    Array<float3> goal_vel(bones_num, float3(0.0f));
    Array<float3> goal_omega(bones_num, float3(0.0f));
    for (const int i : IndexRange(bones_num)) {
      goal_vel[i] = (goal_com[i] - kin_start_com[i]) * inv_dt;
      const math::Quaternion dq_goal = math::canonicalize(
          math::normalize(goal_rot[i] * math::invert_normalized(kin_start_rot[i])));
      if (math::length_squared(dq_goal.imaginary_part()) > 1e-14f) {
        goal_omega[i] = dq_goal.expmap() * inv_dt;
      }
      else {
        goal_omega[i] = 2.0f * dq_goal.imaginary_part() * inv_dt;
      }
    }

    Array<float3> x_prev(bones_num);
    Array<math::Quaternion> q_prev(bones_num);
    Array<float3> lambda_pose_ang(bones_num, float3(0.0f));
    Array<float3> lambda_pose_lin(bones_num, float3(0.0f));
    Array<bool> hit_swing(bones_num, false);
    Array<bool> hit_twist(bones_num, false);
    Array<float3> swing_axis_hit(bones_num, float3(0.0f));
    Array<float3> twist_axis_hit(bones_num, float3(0.0f));
    Array<int> bone_contact_head(bones_num, -1);
    Vector<ContactRecord> contacts;

    auto world_inv_inertia_apply = [&](const int b, const float3 &v_world) -> float3 {
      if (!is_dynamic[b]) {
        return float3(0.0f);
      }
      const float3 v_local = math::transform_point(math::conjugate(q[b]), v_world);
      const float3 res_local = inv_I_body[b] * v_local;
      return math::transform_point(q[b], res_local);
    };

    auto generalized_inv_mass_at = [&](const int b,
                                       const float3 &r_world,
                                       const float3 &dir_unit) -> float {
      if (!is_dynamic[b]) {
        return 0.0f;
      }
      const float3 tau_local = math::transform_point(math::conjugate(q[b]),
                                                     math::cross(r_world, dir_unit));
      return inv_mass[b] + math::dot(tau_local, inv_I_body[b] * tau_local);
    };

    auto generalized_ang_inv_mass = [&](const int b, const float3 &axis_unit) -> float {
      if (!is_dynamic[b]) {
        return 0.0f;
      }
      const float3 a_local = math::transform_point(math::conjugate(q[b]), axis_unit);
      return math::dot(a_local, inv_I_body[b] * a_local);
    };

    auto apply_dq = [&](const int b, const float3 &d_theta) {
      if (!is_dynamic[b]) {
        return;
      }
      const float ang_sq = math::length_squared(d_theta);
      if (ang_sq > 1e-16f) {
        if (ang_sq > 0.01f) {
          q[b] = math::normalize(math::Quaternion::expmap(d_theta) * q[b]);
        }
        else {
          const math::Quaternion dq_lin(
              0.0f, 0.5f * d_theta.x, 0.5f * d_theta.y, 0.5f * d_theta.z);
          const math::Quaternion dq = dq_lin * q[b];
          q[b] = math::normalize(
              math::Quaternion(q[b].w + dq.w, q[b].x + dq.x, q[b].y + dq.y, q[b].z + dq.z));
        }
      }
    };

    auto record_contact = [&](const int b,
                              const int tag,
                              const float3 &r_local,
                              const float3 &normal,
                              const float delta_lambda_n,
                              const bool is_floor) {
      int idx = bone_contact_head[b];
      while (idx >= 0) {
        if (contacts[idx].tag == tag) {
          contacts[idx].r_local = r_local;
          contacts[idx].normal = normal;
          contacts[idx].lambda_n += delta_lambda_n;
          contacts[idx].is_floor = is_floor;
          return;
        }
        idx = contacts[idx].next_for_bone;
      }
      ContactRecord rec;
      rec.bone_idx = b;
      rec.tag = tag;
      rec.r_local = r_local;
      rec.normal = normal;
      rec.lambda_n = delta_lambda_n;
      rec.is_floor = is_floor;
      rec.next_for_bone = bone_contact_head[b];
      bone_contact_head[b] = int(contacts.size());
      contacts.append(rec);
    };

    auto resolve_static_contact = [&](const int b,
                                      const int tag,
                                      const float3 &r_local,
                                      const float3 &n,
                                      const float pen,
                                      const bool is_floor,
                                      const bool apply_friction_and_record) {
      if (pen <= 1e-7f || !is_dynamic[b]) {
        return;
      }
      const float3 r = math::transform_point(q[b], r_local);
      const float w_n = generalized_inv_mass_at(b, r, n);
      if (w_n <= 1e-12f) {
        return;
      }
      const float delta_lambda_n = pen / w_n;
      const float3 P_n = delta_lambda_n * n;
      x_com[b] += inv_mass[b] * P_n;
      apply_dq(b, world_inv_inertia_apply(b, math::cross(r, P_n)));
      if (!apply_friction_and_record) {
        return;
      }
      record_contact(b, tag, r_local, n, delta_lambda_n, is_floor);

      /* Static Coulomb friction at contact point using generalized inverse mass. */
      const float3 r_now = math::transform_point(q[b], r_local);
      const float3 p_now = x_com[b] + r_now;
      const float3 p_prev = x_prev[b] + math::transform_point(q_prev[b], r_local);
      const float3 dp = p_now - p_prev;
      const float3 dp_t = dp - n * math::dot(dp, n);
      const float slip = math::length(dp_t);
      if (slip > 1e-7f) {
        const float3 t_dir = dp_t / slip;
        const float w_t = generalized_inv_mass_at(b, r_now, t_dir);
        if (w_t > 1e-12f) {
          const float p_t = std::min(slip / w_t, friction_mu_s * delta_lambda_n);
          const float3 P_t = (-p_t) * t_dir;
          x_com[b] += inv_mass[b] * P_t;
          apply_dq(b, world_inv_inertia_apply(b, math::cross(r_now, P_t)));
        }
      }
    };

    auto solve_collisions_for_bone = [&](const int i,
                                         const bool use_swept,
                                         const bool apply_friction_and_record) {
      if (!is_dynamic[i]) {
        return;
      }
      const float rad = radii[i];
      const float L = rest_len[i];

      if (params.use_floor) {
        const float min_z = params.floor_height + rad;
        const float3 n_floor(0.0f, 0.0f, 1.0f);
        for (int ep = 0; ep < 2; ep++) {
          const float3 r_local(0.0f, (ep == 0 ? -0.5f : 0.5f) * L, 0.0f);
          const float3 p_w = x_com[i] + math::transform_point(q[i], r_local);
          if (p_w.z < min_z) {
            resolve_static_contact(
                i, ep, r_local, n_floor, min_z - p_w.z, true, apply_friction_and_record);
          }
        }
      }

      if (col_info.bvh != nullptr) {
        const float max_tunnel = std::max(rad * 1.5f, 0.06f);
        const float step_spacing = std::max(0.4f * rad, 0.025f);
        const int mid_count = std::clamp(int(std::ceil(L / step_spacing)) - 1, 0, 30);
        const int total_samples = 2 + mid_count;

        /* Find deepest interior/endpoint sample first, then clean up endpoints, so a bone
         * resting against a flat face does not receive 32x multiplied impulses per iter. */
        int best_idx = -1;
        float best_pen = 0.0f;
        float3 best_push(0.0f);
        float3 best_r_local(0.0f);
        for (int s_idx = 0; s_idx < total_samples; s_idx++) {
          const float s = (s_idx == 0) ? 0.0f :
                          (s_idx == 1) ? 1.0f :
                                         float(s_idx - 1) / float(mid_count + 1);
          const float3 r_local(0.0f, (s - 0.5f) * L, 0.0f);
          const float3 p_w = x_com[i] + math::transform_point(q[i], r_local);
          const float3 p_s = use_swept ? (x_prev[i] + math::transform_point(q_prev[i], r_local)) :
                                         p_w;
          float3 n_col(0.0f);
          bool hit = false;
          const float3 push = capsule_sample_bvh_pushout(
              col_info, p_s, p_w, rad, max_tunnel, n_col, hit);
          if (hit) {
            const float pen = math::length(push);
            if (pen > best_pen) {
              best_pen = pen;
              best_idx = s_idx;
              best_push = push;
              best_r_local = r_local;
            }
          }
        }
        if (best_idx >= 0 && best_pen > 1e-7f) {
          resolve_static_contact(i,
                                 2 + best_idx,
                                 best_r_local,
                                 best_push / best_pen,
                                 best_pen,
                                 false,
                                 apply_friction_and_record);
        }

        /* Also resolve remaining endpoint contacts if a capsule touches at both ends. */
        for (int ep = 0; ep < 2; ep++) {
          if (ep == best_idx) {
            continue;
          }
          const float3 r_local(0.0f, (ep == 0 ? -0.5f : 0.5f) * L, 0.0f);
          const float3 p_w = x_com[i] + math::transform_point(q[i], r_local);
          const float3 p_s = use_swept ? (x_prev[i] + math::transform_point(q_prev[i], r_local)) :
                                         p_w;
          float3 n_col(0.0f);
          bool hit = false;
          const float3 push = capsule_sample_bvh_pushout(
              col_info, p_s, p_w, rad, max_tunnel, n_col, hit);
          if (hit) {
            const float pen = math::length(push);
            if (pen > 1e-7f) {
              resolve_static_contact(i,
                                     2 + ep,
                                     r_local,
                                     push / pen,
                                     pen,
                                     false,
                                     apply_friction_and_record);
            }
          }
        }
      }
    };

    auto solve_joint_pos = [&](const int i) {
      const int p = parents[i];
      if (p < 0 || p >= bones_num || p == i) {
        return;
      }
      const float3 r_1 = math::transform_point(q[p], parent_com_to_anchor[i]);
      const float3 r_2 = math::transform_point(q[i], child_com_to_head[i]);
      const float3 err = (x_com[i] + r_2) - (x_com[p] + r_1);
      const float c = math::length(err);
      if (c > 1e-7f) {
        const float3 n = err / c;
        const float w_1 = generalized_inv_mass_at(p, r_1, n);
        const float w_2 = generalized_inv_mass_at(i, r_2, n);
        const float w_sum = w_1 + w_2;
        if (w_sum > 1e-12f) {
          const float3 P = (c / w_sum) * n;
          if (is_dynamic[p]) {
            x_com[p] += inv_mass[p] * P;
            apply_dq(p, world_inv_inertia_apply(p, math::cross(r_1, P)));
          }
          if (is_dynamic[i]) {
            x_com[i] -= inv_mass[i] * P;
            apply_dq(i, world_inv_inertia_apply(i, math::cross(r_2, -P)));
          }
        }
      }
    };

    auto solve_joint_limits = [&](const int i, const bool record_hits) {
      const int p = parents[i];
      if (p < 0 || p >= bones_num || p == i) {
        return;
      }
      const float max_ang = limit_angles[i];
      if (max_ang >= float(M_PI) - 1e-4f) {
        return;
      }

      /* Rigid joint orientation lock (`limit = 0`): use smooth 3-DOF bilateral expmap error
       * instead of swing-twist decomposition to avoid the cusp singularity at angle == 0. */
      if (max_ang <= 1e-4f) {
        const math::Quaternion q_target = math::normalize(q[p] * q_rel_rest[i]);
        const math::Quaternion q_err = math::canonicalize(
            math::normalize(q_target * math::invert_normalized(q[i])));
        const float3 d_theta = q_err.expmap();
        const float ang = math::length(d_theta);
        if (ang > 1e-6f) {
          const float3 axis_world = d_theta / ang;
          const float w_1 = generalized_ang_inv_mass(p, axis_world);
          const float w_2 = generalized_ang_inv_mass(i, axis_world);
          const float w_sum = w_1 + w_2;
          if (w_sum > 1e-12f) {
            const float3 P_ang = (ang / w_sum) * axis_world;
            if (is_dynamic[p]) {
              apply_dq(p, world_inv_inertia_apply(p, -P_ang));
            }
            if (is_dynamic[i]) {
              apply_dq(i, world_inv_inertia_apply(i, P_ang));
            }
          }
        }
        return;
      }

      /* Hard unilateral XPBD (`alpha = 0`) swing cone + axial twist limits: stateless
       * projection avoids stale lambda sign flips when crossing cone symmetry axes. */
      const math::Quaternion q_target = math::normalize(q[p] * q_rel_rest[i]);
      const math::Quaternion q_diff = math::canonicalize(
          math::normalize(math::invert_normalized(q_target) * q[i]));

      const math::Quaternion q_swing = math::canonicalize(q_diff.swing(math::Axis::Y));
      const float swing_ang = 2.0f * math::safe_acos(std::clamp(q_swing.w, -1.0f, 1.0f));
      if (swing_ang > max_ang && swing_ang > 1e-6f) {
        const float C = swing_ang - max_ang;
        const float3 axis_local = safe_dir(q_swing.imaginary_part(), float3(1.0f, 0.0f, 0.0f));
        const float3 axis_world = safe_dir(math::transform_point(q_target, axis_local),
                                           float3(1.0f, 0.0f, 0.0f));
        const float w_1 = generalized_ang_inv_mass(p, axis_world);
        const float w_2 = generalized_ang_inv_mass(i, axis_world);
        const float w_sum = w_1 + w_2;
        if (w_sum > 1e-12f) {
          const float3 P_ang = (C / w_sum) * axis_world;
          if (is_dynamic[p]) {
            apply_dq(p, world_inv_inertia_apply(p, P_ang));
          }
          if (is_dynamic[i]) {
            apply_dq(i, world_inv_inertia_apply(i, -P_ang));
          }
          if (record_hits) {
            hit_swing[i] = true;
            swing_axis_hit[i] = axis_world;
          }
        }
      }

      const math::Quaternion q_diff_post = math::canonicalize(
          math::normalize(math::invert_normalized(math::normalize(q[p] * q_rel_rest[i])) * q[i]));
      const float twist_ang = float(q_diff_post.twist_angle(math::Axis::Y));
      if (std::abs(twist_ang) > max_ang) {
        const float C = std::abs(twist_ang) - max_ang;
        const float sign = (twist_ang >= 0.0f) ? 1.0f : -1.0f;
        const float3 axis_world = safe_dir(
            math::transform_point(q[i], float3(0.0f, 1.0f, 0.0f)), float3(0.0f, 1.0f, 0.0f)) *
            sign;
        const float w_1 = generalized_ang_inv_mass(p, axis_world);
        const float w_2 = generalized_ang_inv_mass(i, axis_world);
        const float w_sum = w_1 + w_2;
        if (w_sum > 1e-12f) {
          const float3 P_ang = (C / w_sum) * axis_world;
          if (is_dynamic[p]) {
            apply_dq(p, world_inv_inertia_apply(p, P_ang));
          }
          if (is_dynamic[i]) {
            apply_dq(i, world_inv_inertia_apply(i, -P_ang));
          }
          if (record_hits) {
            hit_twist[i] = true;
            twist_axis_hit[i] = axis_world;
          }
        }
      }
    };

    for (int step = 0; step < substeps; step++) {
      const float step_frac = float(step + 1) / float(substeps);
      lambda_pose_ang.fill(float3(0.0f));
      lambda_pose_lin.fill(float3(0.0f));
      hit_swing.fill(false);
      hit_twist.fill(false);
      bone_contact_head.fill(-1);
      contacts.clear();

      /* 0. Split-impulse pre-step depenetration of pre-existing collider overlap (so deep initial
       * overlap like centered Sphere/Cube never converts geometric push-out into `dx / h` velocity). */
      if (step == 0 && (params.use_floor || col_info.bvh != nullptr)) {
        bool has_pre_overlap = false;
        for (const int i : topo) {
          if (!is_dynamic[i]) {
            continue;
          }
          const float rad = radii[i];
          const float L = rest_len[i];
          if (params.use_floor) {
            const float min_z = params.floor_height + rad - 1e-3f;
            for (int ep = 0; ep < 2; ep++) {
              const float3 r_local(0.0f, (ep == 0 ? -0.5f : 0.5f) * L, 0.0f);
              const float3 p_w = x_com[i] + math::transform_point(q[i], r_local);
              if (p_w.z < min_z) {
                has_pre_overlap = true;
                break;
              }
            }
          }
          if (!has_pre_overlap && col_info.bvh != nullptr) {
            const float max_tunnel = std::max(rad * 1.5f, 0.06f);
            const float step_spacing = std::max(0.4f * rad, 0.025f);
            const int mid_count = std::clamp(int(std::ceil(L / step_spacing)) - 1, 0, 30);
            const int total_samples = 2 + mid_count;
            for (int s_idx = 0; s_idx < total_samples; s_idx++) {
              const float s = (s_idx == 0) ? 0.0f :
                              (s_idx == 1) ? 1.0f :
                                             float(s_idx - 1) / float(mid_count + 1);
              const float3 r_local(0.0f, (s - 0.5f) * L, 0.0f);
              const float3 p_w = x_com[i] + math::transform_point(q[i], r_local);
              float3 n_col(0.0f);
              bool hit = false;
              const float3 push = capsule_sample_bvh_pushout(
                  col_info, p_w, p_w, rad, max_tunnel, n_col, hit);
              if (hit && math::length_squared(push) > 1e-6f) {
                has_pre_overlap = true;
                break;
              }
            }
          }
          if (has_pre_overlap) {
            break;
          }
        }
        if (has_pre_overlap) {
          for (int d_iter = 0; d_iter < 16; d_iter++) {
            for (const int i : topo) {
              solve_collisions_for_bone(i, false, false);
            }
            for (int r = bones_num - 1; r >= 0; r--) {
              solve_joint_pos(topo[r]);
            }
            for (const int i : topo) {
              solve_joint_limits(i, false);
              solve_joint_pos(i);
            }
          }
        }
      }

      /* 1. Save substep baseline (`x_prev`, `q_prev`), advance kinematic & dynamic prediction. */
      for (const int i : topo) {
        x_prev[i] = x_com[i];
        q_prev[i] = q[i];

        if (!is_dynamic[i]) {
          if (is_pinned[i]) {
            x_com[i] = math::interpolate(kin_start_com[i], goal_com[i], step_frac);
            q[i] = math::normalize(math::interpolate(kin_start_rot[i], goal_rot[i], step_frac));
          }
          continue;
        }

        v_com[i] = (v_com[i] + h * params.gravity) * lin_decay;
        omega[i] *= ang_decay;

        x_com[i] += h * v_com[i];
        const float3 d_theta = h * omega[i];
        if (math::length_squared(d_theta) > 1e-16f) {
          q[i] = math::normalize(math::Quaternion::expmap(d_theta) * q[i]);
        }
      }

      /* 2. Gauss-Seidel XPBD constraint iterations (Pose Drive -> Collisions -> Joints & Limits). */
      for (int iter = 0; iter < solver_iters; iter++) {
        /* 2a. Unconditionally stable XPBD active ragdoll pose drive (before hard limits so
         * joint limits remain strictly enforced even at high Pose Stiffness). */
        for (const int i : topo) {
          if (!is_dynamic[i] || pose_stiff[i] <= 0.0f) {
            continue;
          }
          const float kp = pose_stiff[i];
          const math::Quaternion q_goal_step = math::normalize(
              math::interpolate(kin_start_rot[i], goal_rot[i], step_frac));
          const math::Quaternion q_err = math::canonicalize(
              math::normalize(q_goal_step * math::invert_normalized(q[i])));
          const float3 d_theta = q_err.expmap();
          const float ang = math::length(d_theta);
          if (ang > 1e-6f) {
            const float3 axis = d_theta / ang;
            const float w = generalized_ang_inv_mass(i, axis);
            if (w > 1e-12f) {
              const float alpha_tilde = w / (kp * h * h);
              const float3 dl = (d_theta - alpha_tilde * lambda_pose_ang[i]) / (w + alpha_tilde);
              lambda_pose_ang[i] += dl;
              apply_dq(i, world_inv_inertia_apply(i, dl));
            }
          }

          const int p = parents[i];
          if (p < 0 || p >= bones_num || p == i) {
            const float3 x_goal_step = math::interpolate(kin_start_com[i], goal_com[i], step_frac);
            const float3 err_lin = x_goal_step - x_com[i];
            const float alpha_tilde = inv_mass[i] / (kp * h * h);
            const float3 dl = (err_lin - alpha_tilde * lambda_pose_lin[i]) /
                              (inv_mass[i] + alpha_tilde);
            lambda_pose_lin[i] += dl;
            x_com[i] += inv_mass[i] * dl;
          }
        }

        /* 2b. Floor plane & BVH swept/interior mesh capsule collision push-out + static friction. */
        for (const int i : topo) {
          solve_collisions_for_bone(i, true, true);
        }

        /* 2c. Symmetric bottom-up then top-down articulated joint anchor & limit sweeps. */
        for (int r = bones_num - 1; r >= 0; r--) {
          const int b = topo[r];
          solve_joint_pos(b);
          solve_joint_limits(b, iter == solver_iters - 1);
          solve_joint_pos(b);
        }
        for (const int i : topo) {
          solve_joint_pos(i);
          solve_joint_limits(i, iter == solver_iters - 1);
          solve_joint_pos(i);
        }
      }

      /* 3. Derive XPBD linear and angular velocities from constrained pose deltas. */
      const float inv_h = 1.0f / h;
      for (const int i : IndexRange(bones_num)) {
        if (!is_dynamic[i]) {
          if (is_pinned[i]) {
            v_com[i] = (x_com[i] - x_prev[i]) * inv_h;
            const math::Quaternion dq = math::canonicalize(
                math::normalize(q[i] * math::invert_normalized(q_prev[i])));
            omega[i] = (math::length_squared(dq.imaginary_part()) > 1e-14f) ?
                           (dq.expmap() * inv_h) :
                           (2.0f * dq.imaginary_part() * inv_h);
          }
          else {
            v_com[i] = float3(0.0f);
            omega[i] = float3(0.0f);
          }
          continue;
        }
        v_com[i] = (x_com[i] - x_prev[i]) * inv_h;
        const math::Quaternion dq = math::canonicalize(
            math::normalize(q[i] * math::invert_normalized(q_prev[i])));
        if (math::length_squared(dq.imaginary_part()) > 1e-14f) {
          omega[i] = dq.expmap() * inv_h;
        }
        else {
          omega[i] = 2.0f * dq.imaginary_part() * inv_h;
        }
        if (!std::isfinite(v_com[i].x + v_com[i].y + v_com[i].z)) {
          v_com[i] = float3(0.0f);
        }
        if (!std::isfinite(omega[i].x + omega[i].y + omega[i].z)) {
          omega[i] = float3(0.0f);
        }
      }

      /* 4. Coupled Articulated Velocity-Level Solve:
       * Project out spurious push-out/approach normal contact velocity + dynamic friction +
       * articulated joint anchor velocities + inelastic joint-stop velocities so impacts
       * never bounce or pump energy into uncontacted connected limbs. */
      for (ContactRecord &rec : contacts) {
        const int b = rec.bone_idx;
        if (!is_dynamic[b] || rec.lambda_n <= 0.0f) {
          continue;
        }
        const float3 p_end = x_com[b] + math::transform_point(q[b], rec.r_local);
        if (rec.is_floor) {
          rec.surface_gap = p_end.z - (params.floor_height + radii[b]);
        }
        else {
          rec.surface_gap = 0.0f;
          if (col_info.bvh != nullptr) {
            BVHTreeNearest nearest{};
            nearest.index = -1;
            const float query_r = radii[b] + 0.03f;
            nearest.dist_sq = query_r * query_r;
            BLI_bvhtree_find_nearest(col_info.bvh->tree,
                                     p_end,
                                     &nearest,
                                     col_info.bvh->nearest_callback,
                                     const_cast<bke::BVHTreeFromMesh *>(col_info.bvh));
            if (nearest.index < 0) {
              rec.surface_gap = 1.0f;
            }
            else {
              rec.surface_gap = std::sqrt(nearest.dist_sq) - radii[b];
            }
          }
        }
      }

      const float gap_tol = 0.02f;
      for (int v_pass = 0; v_pass < 6; v_pass++) {
        /* 4a. Contact normal & dynamic Coulomb friction impulses. */
        for (const ContactRecord &rec : contacts) {
          const int b = rec.bone_idx;
          if (!is_dynamic[b] || rec.lambda_n <= 0.0f || rec.surface_gap > gap_tol) {
            continue;
          }
          const float3 r = math::transform_point(q[b], rec.r_local);
          const float3 n = rec.normal;

          const float3 v_c = v_com[b] + math::cross(omega[b], r);
          const float vn = math::dot(v_c, n);
          const float w_n = generalized_inv_mass_at(b, r, n);
          if (w_n > 1e-12f && (vn < -1e-7f || (rec.surface_gap <= 0.008f && vn > 1e-7f))) {
            const float p_n = -vn / w_n;
            const float3 P_n = p_n * n;
            v_com[b] += inv_mass[b] * P_n;
            omega[b] += world_inv_inertia_apply(b, math::cross(r, P_n));
          }

          const float3 v_c_post = v_com[b] + math::cross(omega[b], r);
          const float3 v_t = v_c_post - n * math::dot(v_c_post, n);
          const float vt_len = math::length(v_t);
          if (vt_len > 1e-6f) {
            const float3 t_dir = v_t / vt_len;
            const float w_t = generalized_inv_mass_at(b, r, t_dir);
            if (w_t > 1e-12f) {
              const float max_fric_j = friction_mu_d * (rec.lambda_n * inv_h);
              const float p_t = std::min(max_fric_j, vt_len / w_t);
              const float3 P_t = (-p_t) * t_dir;
              v_com[b] += inv_mass[b] * P_t;
              omega[b] += world_inv_inertia_apply(b, math::cross(r, P_t));
            }
          }
        }

        /* 4b. Coupled articulated joint anchor velocity + inelastic limit-stop projection. */
        auto solve_joint_vel = [&](const int i) {
          const int p = parents[i];
          if (p < 0 || p >= bones_num || p == i) {
            return;
          }
          const float3 r_1 = math::transform_point(q[p], parent_com_to_anchor[i]);
          const float3 r_2 = math::transform_point(q[i], child_com_to_head[i]);
          const float3 dv = (v_com[i] + math::cross(omega[i], r_2)) -
                            (v_com[p] + math::cross(omega[p], r_1));
          const float dv_len = math::length(dv);
          if (dv_len > 1e-6f) {
            const float3 u = dv / dv_len;
            const float w_1 = generalized_inv_mass_at(p, r_1, u);
            const float w_2 = generalized_inv_mass_at(i, r_2, u);
            const float w_sum = w_1 + w_2;
            if (w_sum > 1e-12f) {
              const float3 P = (dv_len / w_sum) * u;
              if (is_dynamic[p]) {
                v_com[p] += inv_mass[p] * P;
                omega[p] += world_inv_inertia_apply(p, math::cross(r_1, P));
              }
              if (is_dynamic[i]) {
                v_com[i] -= inv_mass[i] * P;
                omega[i] -= world_inv_inertia_apply(i, math::cross(r_2, P));
              }
            }
          }

          if (limit_angles[i] <= 1e-4f) {
            const float3 dw = omega[i] - omega[p];
            const float dw_len = math::length(dw);
            if (dw_len > 1e-6f) {
              const float3 u = dw / dw_len;
              const float w_1 = generalized_ang_inv_mass(p, u);
              const float w_2 = generalized_ang_inv_mass(i, u);
              const float w_sum = w_1 + w_2;
              if (w_sum > 1e-12f) {
                const float3 J = (dw_len / w_sum) * u;
                if (is_dynamic[p]) {
                  omega[p] += world_inv_inertia_apply(p, J);
                }
                if (is_dynamic[i]) {
                  omega[i] -= world_inv_inertia_apply(i, J);
                }
              }
            }
          }
          else {
            if (hit_swing[i]) {
              const float3 u = swing_axis_hit[i];
              const float w_out = math::dot(omega[i] - omega[p], u);
              if (w_out > 1e-6f) {
                const float w_sum = generalized_ang_inv_mass(p, u) +
                                    generalized_ang_inv_mass(i, u);
                if (w_sum > 1e-12f) {
                  const float3 J = (w_out / w_sum) * u;
                  if (is_dynamic[p]) {
                    omega[p] += world_inv_inertia_apply(p, J);
                  }
                  if (is_dynamic[i]) {
                    omega[i] -= world_inv_inertia_apply(i, J);
                  }
                }
              }
            }
            if (hit_twist[i]) {
              const float3 u = twist_axis_hit[i];
              const float w_out = math::dot(omega[i] - omega[p], u);
              if (w_out > 1e-6f) {
                const float w_sum = generalized_ang_inv_mass(p, u) +
                                    generalized_ang_inv_mass(i, u);
                if (w_sum > 1e-12f) {
                  const float3 J = (w_out / w_sum) * u;
                  if (is_dynamic[p]) {
                    omega[p] += world_inv_inertia_apply(p, J);
                  }
                  if (is_dynamic[i]) {
                    omega[i] -= world_inv_inertia_apply(i, J);
                  }
                }
              }
            }
          }
        };

        for (int r = bones_num - 1; r >= 0; r--) {
          solve_joint_vel(topo[r]);
        }
        for (const int i : topo) {
          solve_joint_vel(i);
        }
      }

      /* 5. Time-step-consistent relative joint angular damping + active pose velocity damping. */
      const float k_joint_damp = std::clamp(
          1.0f - std::exp(-h * (6.0f + 4.0f * ang_damp)), 0.0f, 0.40f);
      for (const int i : topo) {
        const int p = parents[i];
        if (p < 0 || p >= bones_num || p == i) {
          continue;
        }
        const float3 w_rel = omega[i] - omega[p];
        const float w_rel_len = math::length(w_rel);
        if (w_rel_len > 1e-6f) {
          const float3 u = w_rel / w_rel_len;
          const float w_1 = generalized_ang_inv_mass(p, u);
          const float w_2 = generalized_ang_inv_mass(i, u);
          const float w_sum = w_1 + w_2;
          if (w_sum > 1e-12f) {
            const float j_mag = (k_joint_damp * w_rel_len) / w_sum;
            const float3 J = j_mag * u;
            if (is_dynamic[p]) {
              omega[p] += world_inv_inertia_apply(p, J);
            }
            if (is_dynamic[i]) {
              omega[i] -= world_inv_inertia_apply(i, J);
            }
          }
        }
      }

      for (const int i : IndexRange(bones_num)) {
        if (!is_dynamic[i] || pose_stiff[i] <= 0.0f) {
          continue;
        }
        const float damp_rate = std::min(18.0f, 0.45f * std::sqrt(pose_stiff[i]));
        const float k_pose = 1.0f - std::exp(-h * damp_rate);
        omega[i] += (goal_omega[i] - omega[i]) * k_pose;
        const int p = parents[i];
        if (p < 0 || p >= bones_num || p == i) {
          v_com[i] += (goal_vel[i] - v_com[i]) * k_pose;
        }
      }

      /* 6. Contact rolling resistance, micro-sleep settling & physical speed safety clamps. */
      const float k_roll = 1.0f - std::exp(-h * 12.0f);
      for (const int i : IndexRange(bones_num)) {
        if (!is_dynamic[i]) {
          continue;
        }
        if (bone_contact_head[i] >= 0) {
          const float3 bone_axis = math::transform_point(q[i], float3(0.0f, 1.0f, 0.0f));
          const float w_roll = math::dot(omega[i], bone_axis);
          omega[i] -= bone_axis * (w_roll * k_roll);
        }
        const float v_mag = math::length(v_com[i]);
        const float w_mag = math::length(omega[i]);
        if (bone_contact_head[i] >= 0 && v_mag < 0.06f && w_mag < 0.35f) {
          v_com[i] *= 0.80f;
          omega[i] *= 0.75f;
        }
        if (v_mag > max_lin_speed) {
          v_com[i] *= (max_lin_speed / v_mag);
        }
        if (w_mag > max_ang_speed) {
          omega[i] *= (max_ang_speed / w_mag);
        }
      }
    }
  }

  /* 4. Reconstruct strictly rigid orthonormal `world_transform` and persist simulation state. */
  Array<float3> x_h_out(bones_num);
  Array<float3> x_t_out(bones_num);
  MutableSpan<float4x4> world_out = armature.world_transforms_for_write();

  for (const int i : topo) {
    if (!is_dynamic[i]) {
      const float4x4 &kin_src = is_selected[i] ? target_world[i] : orig_world[i];
      const float3x3 rot_t = orthonormal_bone_rot(kin_src);
      q[i] = math::normalize(math::to_quaternion(rot_t));
      x_h_out[i] = bone_head(kin_src);
      x_t_out[i] = x_h_out[i] + rot_t[1] * rest_len[i];
      world_out[i] = is_selected[i] ?
                         armature_constraints::blend_transforms(
                             orig_world[i], target_world[i], influence) :
                         orig_world[i];
      continue;
    }

    const float3x3 frame = math::from_rotation<float3x3>(q[i]);
    const float L = rest_len[i];
    const float3 h_pos = x_com[i] - frame[1] * (0.5f * L);
    const float3 t_pos = x_com[i] + frame[1] * (0.5f * L);
    x_h_out[i] = h_pos;
    x_t_out[i] = t_pos;

    float4x4 solved = float4x4::identity();
    solved.x_axis() = frame[0] * rest_scale[i].x;
    solved.y_axis() = frame[1] * L;
    solved.z_axis() = frame[2] * rest_scale[i].z;
    solved.location() = h_pos;

    world_out[i] = armature_constraints::blend_transforms(orig_world[i], solved, influence);
  }

  /* 5. Persist Simulation Zone state attributes on `AttrDomain::Bone`. */
  write_bone_attr<float3>(attrs, "ragdoll_prev_head", x_h_out);
  write_bone_attr<float3>(attrs, "ragdoll_prev_tail", x_t_out);
  write_bone_attr<float3>(attrs, "ragdoll_vel", v_com);
  write_bone_attr<float3>(attrs, "ragdoll_ang_vel", omega);
  write_bone_attr<math::Quaternion>(attrs, "ragdoll_rot", q);
  write_bone_attr<float>(attrs, "ragdoll_rest_len", rest_len);
  write_bone_attr<float3>(attrs, "ragdoll_rest_scale", rest_scale);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Part 2: Dem Bones Skinning Converter (Le & Lewis, SIGGRAPH 2019)
 * \{ */

namespace {

/**
 * Duchi et al. (ICML 2008) O(K log K) Euclidean projection onto the probability simplex
 * `{x >= 0, sum_c x_c = 1}`.
 */
static void project_onto_probability_simplex(MutableSpan<float> x)
{
  const int k = int(x.size());
  if (k == 0) {
    return;
  }
  if (k == 1) {
    x[0] = 1.0f;
    return;
  }

  Vector<float, 32> u(k);
  for (int i = 0; i < k; i++) {
    u[i] = std::isfinite(x[i]) ? x[i] : 0.0f;
  }
  std::sort(u.begin(), u.end(), [](const float a, const float b) { return a > b; });

  float cssv = 0.0f;
  int rho = 0;
  for (int j = 0; j < k; j++) {
    cssv += u[j];
    const float cond = u[j] + (1.0f - cssv) / float(j + 1);
    if (cond > 0.0f) {
      rho = j;
    }
  }

  float sum_rho = 0.0f;
  for (int j = 0; j <= rho; j++) {
    sum_rho += u[j];
  }
  const float theta = (1.0f - sum_rho) / float(rho + 1);

  float final_sum = 0.0f;
  for (int i = 0; i < k; i++) {
    const float val = std::isfinite(x[i]) ? std::max(x[i] + theta, 0.0f) : 0.0f;
    x[i] = val;
    final_sum += val;
  }
  if (final_sum > 1e-8f) {
    const float inv_sum = 1.0f / final_sum;
    for (int i = 0; i < k; i++) {
      x[i] *= inv_sum;
    }
  }
  else {
    const float unif = 1.0f / float(k);
    x.fill(unif);
  }
}

/**
 * Solve weighted orthogonal Procrustes / Kabsch SVD for a 3D rigid transform `M = [R | t]`
 * (`R in SO(3)`, `det(R) = +1`) from cross-covariance `H = sum_i q_centered_i * p_centered_i^T`
 * and centroids `p_bar`, `q_bar`.
 */
static float4x4 solve_rigid_procrustes_svd(const Eigen::Matrix3f &H,
                                           const Eigen::Vector3f &p_bar,
                                           const Eigen::Vector3f &q_bar,
                                           const float4x4 &fallback_mat)
{
  Eigen::Matrix3f R_eig = Eigen::Matrix3f::Identity();
  if (H.allFinite() && H.squaredNorm() > 1e-18f) {
    Eigen::JacobiSVD<Eigen::Matrix3f> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const Eigen::Matrix3f U = svd.matrixU();
    const Eigen::Matrix3f V = svd.matrixV();
    Eigen::Matrix3f S = Eigen::Matrix3f::Identity();
    if ((U * V.transpose()).determinant() < 0.0f) {
      S(2, 2) = -1.0f;
    }
    R_eig = U * S * V.transpose();
  }
  else {
    /* Zero rotational variance (e.g. single point): preserve previous rigid rotation. */
    const float3x3 prev_rot = orthonormal_bone_rot(fallback_mat);
    for (int col = 0; col < 3; col++) {
      for (int row = 0; row < 3; row++) {
        R_eig(row, col) = prev_rot[col][row];
      }
    }
  }

  const Eigen::Vector3f t_eig = q_bar - R_eig * p_bar;
  float4x4 M = float4x4::identity();
  for (int col = 0; col < 3; col++) {
    for (int row = 0; row < 3; row++) {
      M[col][row] = R_eig(row, col);
    }
  }
  M.location() = float3(t_eig.x(), t_eig.y(), t_eig.z());
  return M;
}

static void initialize_proximity_weights(const Span<float3> rest_pos,
                                         const bke::ArmatureGeometry &armature,
                                         const int max_influences,
                                         Array<Vector<std::pair<int, float>, 8>> &r_weights)
{
  const int verts_num = int(rest_pos.size());
  const int bones_num = armature.bones_num();
  const Span<float4x4> rest_mats = armature.rest_transforms();

  Array<float3> seg_a(bones_num);
  Array<float3> seg_b(bones_num);
  for (const int b : IndexRange(bones_num)) {
    seg_a[b] = bone_head(rest_mats[b]);
    seg_b[b] = bone_tail(rest_mats[b]);
  }

  float diag = 1.0f;
  if (const std::optional<Bounds<float3>> bnds = bounds::min_max(rest_pos)) {
    diag = std::max(math::distance(bnds->min, bnds->max), 1e-3f);
  }
  const float eps = 1e-3f * diag + 1e-5f;

  threading::parallel_for(IndexRange(verts_num), 512, [&](const IndexRange range) {
    Vector<std::pair<int, float>, 16> cand;
    for (const int v : range) {
      cand.clear();
      const float3 p = rest_pos[v];
      for (int b = 0; b < bones_num; b++) {
        float closest[3];
        closest_to_line_segment_v3(closest, p, seg_a[b], seg_b[b]);
        const float d = math::distance(p, float3(closest)) + eps;
        const float d2 = d * d;
        const float w = 1.0f / (d2 * d2);
        cand.append({b, w});
      }
      std::sort(cand.begin(),
                cand.end(),
                [](const std::pair<int, float> &a, const std::pair<int, float> &b) {
                  return a.second > b.second;
                });
      if (cand.size() > max_influences) {
        cand.resize(max_influences);
      }
      float sum = 0.0f;
      for (const auto &bw : cand) {
        sum += bw.second;
      }
      auto &dst = r_weights[v];
      dst.clear();
      if (sum > 1e-12f) {
        const float inv_sum = 1.0f / sum;
        for (const auto &bw : cand) {
          dst.append({bw.first, bw.second * inv_sum});
        }
      }
      else if (bones_num > 0) {
        dst.append({0, 1.0f});
      }
    }
  });
}

static float compute_lbs_rms_error(const Span<float3> rest_pos,
                                   const Span<float3> def_pos,
                                   const Span<float4x4> deform_mats,
                                   const Span<Vector<std::pair<int, float>, 8>> weights)
{
  const int verts_num = int(rest_pos.size());
  if (verts_num == 0) {
    return 0.0f;
  }
  double sq_sum = 0.0;
  for (int v = 0; v < verts_num; v++) {
    const float3 p = rest_pos[v];
    float3 pred(0.0f);
    float w_tot = 0.0f;
    for (const auto &bw : weights[v]) {
      pred += bw.second * math::transform_point(deform_mats[bw.first], p);
      w_tot += bw.second;
    }
    if (w_tot <= 1e-8f) {
      pred = p;
    }
    sq_sum += double(math::distance_squared(pred, def_pos[v]));
  }
  return float(std::sqrt(sq_sum / double(verts_num)));
}

}  // namespace

DemBonesResult compute_dem_bones(Mesh &rest_mesh,
                                 const Mesh &deformed_mesh,
                                 bke::ArmatureGeometry &armature,
                                 const DemBonesParams &params)
{
  DemBonesResult result;
  const int verts_num = rest_mesh.verts_num;
  const int bones_num = armature.bones_num();

  if (verts_num == 0 || bones_num == 0) {
    result.success = true;
    return result;
  }
  if (deformed_mesh.verts_num != verts_num) {
    result.error_message = "Rest Mesh and Deformed Mesh must have identical vertex counts";
    return result;
  }

  const Span<float3> rest_pos = rest_mesh.vert_positions();
  const Span<float3> def_pos = deformed_mesh.vert_positions();
  const Span<float4x4> rest_transforms = armature.rest_transforms();

  const int iterations = std::clamp(params.iterations, 1, 200);
  const int max_influences = std::clamp(
      params.max_influences, 1, int(bke::WrangleArrayValue::max_values));
  const float smoothness = std::max(0.0f, params.weight_smoothness);

  /* Build 1-ring vertex adjacency CSR and characteristic local squared edge length. */
  const Span<int2> edges = rest_mesh.edges();
  Array<int> nbr_counts(verts_num, 0);
  for (const int2 &e : edges) {
    if (e[0] >= 0 && e[0] < verts_num && e[1] >= 0 && e[1] < verts_num && e[0] != e[1]) {
      nbr_counts[e[0]]++;
      nbr_counts[e[1]]++;
    }
  }
  Array<int> nbr_offsets(verts_num + 1, 0);
  for (int v = 0; v < verts_num; v++) {
    nbr_offsets[v + 1] = nbr_offsets[v] + nbr_counts[v];
  }
  Array<int> nbr_indices(nbr_offsets.last());
  nbr_counts.fill(0);
  for (const int2 &e : edges) {
    if (e[0] >= 0 && e[0] < verts_num && e[1] >= 0 && e[1] < verts_num && e[0] != e[1]) {
      nbr_indices[nbr_offsets[e[0]] + nbr_counts[e[0]]++] = e[1];
      nbr_indices[nbr_offsets[e[1]] + nbr_counts[e[1]]++] = e[0];
    }
  }

  float global_scale_sq = 1e-2f;
  if (const std::optional<Bounds<float3>> bnds = bounds::min_max(rest_pos)) {
    const float diag = math::distance(bnds->min, bnds->max);
    global_scale_sq = std::max(diag * diag * 1e-3f, 1e-6f);
  }
  Array<float> vert_scale_sq(verts_num, global_scale_sq);
  threading::parallel_for(IndexRange(verts_num), 512, [&](const IndexRange range) {
    for (const int v : range) {
      const int beg = nbr_offsets[v];
      const int end = nbr_offsets[v + 1];
      if (end > beg) {
        float sum_e2 = 0.0f;
        for (int idx = beg; idx < end; idx++) {
          sum_e2 += math::distance_squared(rest_pos[v], rest_pos[nbr_indices[idx]]);
        }
        vert_scale_sq[v] = std::max(sum_e2 / float(end - beg), global_scale_sq * 1e-2f);
      }
    }
  });

  /* Precompute closest 4 rest bones per vertex as candidate fallback for large skeletons. */
  Array<int4> closest_rest_bones(verts_num, int4(-1, -1, -1, -1));
  if (bones_num > 16) {
    Array<float3> seg_a(bones_num);
    Array<float3> seg_b(bones_num);
    for (int b = 0; b < bones_num; b++) {
      seg_a[b] = bone_head(rest_transforms[b]);
      seg_b[b] = bone_tail(rest_transforms[b]);
    }
    threading::parallel_for(IndexRange(verts_num), 512, [&](const IndexRange range) {
      Vector<std::pair<int, float>, 64> dists;
      for (const int v : range) {
        dists.clear();
        for (int b = 0; b < bones_num; b++) {
          float closest[3];
          closest_to_line_segment_v3(closest, rest_pos[v], seg_a[b], seg_b[b]);
          dists.append({b, math::distance_squared(rest_pos[v], float3(closest))});
        }
        const int keep = std::min(4, bones_num);
        std::partial_sort(
            dists.begin(),
            dists.begin() + keep,
            dists.end(),
            [](const std::pair<int, float> &a, const std::pair<int, float> &b) {
              return a.second < b.second;
            });
        for (int c = 0; c < keep; c++) {
          closest_rest_bones[v][c] = dists[c].first;
        }
      }
    });
  }

  /* Step 0: Initialize per-vertex sparse weights from Rest Mesh or proximity fallback. */
  Array<Vector<std::pair<int, float>, 8>> vert_weights(verts_num);
  VertexSkinWeights init_skin_weights;
  bool loaded_existing = read_skin_weights_from_mesh(
      rest_mesh, armature, init_skin_weights, params.bone_names_attr, params.bone_weights_attr);
  int valid_vert_count = 0;
  if (loaded_existing && init_skin_weights.verts_num() == verts_num) {
    for (int v = 0; v < verts_num; v++) {
      const Span<int> inds = init_skin_weights.indices_for_vert(v);
      const Span<float> wgts = init_skin_weights.weights_for_vert(v);
      float sum = 0.0f;
      for (int s = 0; s < inds.size(); s++) {
        if (inds[s] >= 0 && inds[s] < bones_num && wgts[s] > 0.0f) {
          vert_weights[v].append({inds[s], wgts[s]});
          sum += wgts[s];
        }
      }
      if (sum > 1e-8f) {
        for (auto &bw : vert_weights[v]) {
          bw.second /= sum;
        }
        valid_vert_count++;
      }
    }
  }
  if (valid_vert_count == 0) {
    initialize_proximity_weights(rest_pos, armature, max_influences, vert_weights);
  }
  else if (valid_vert_count < verts_num) {
    /* Fill any isolated unweighted vertices via proximity while keeping existing weights. */
    Array<Vector<std::pair<int, float>, 8>> fallback_w(verts_num);
    initialize_proximity_weights(rest_pos, armature, max_influences, fallback_w);
    for (int v = 0; v < verts_num; v++) {
      if (vert_weights[v].is_empty()) {
        vert_weights[v] = std::move(fallback_w[v]);
      }
    }
  }

  /* Initialize bone deform matrices M_k = world_transform[k] * invert(rest_transform[k]). */
  Array<float4x4> deform_mats(bones_num);
  bool all_identity = true;
  for (int k = 0; k < bones_num; k++) {
    deform_mats[k] = armature.compute_deform_matrix(k);
    if (!math::is_equal(deform_mats[k], float4x4::identity(), 1e-4f)) {
      all_identity = false;
    }
  }

  result.initial_rms_error = compute_lbs_rms_error(rest_pos, def_pos, deform_mats, vert_weights);

  /* Helper: Update all bone rigid transforms M_k via weighted Kabsch SVD. */
  Array<float3> current_pred(verts_num, float3(0.0f));
  Array<Vector<std::pair<int, float>>> bone_verts(bones_num);

  auto rebuild_bone_verts_and_pred = [&]() {
    for (int k = 0; k < bones_num; k++) {
      bone_verts[k].clear();
    }
    for (int v = 0; v < verts_num; v++) {
      float3 pred(0.0f);
      for (const auto &bw : vert_weights[v]) {
        if (bw.second > 1e-6f) {
          bone_verts[bw.first].append({v, bw.second});
          pred += bw.second * math::transform_point(deform_mats[bw.first], rest_pos[v]);
        }
      }
      current_pred[v] = pred;
    }
  };

  auto update_bone_transforms = [&](const bool warm_start_direct) {
    if (warm_start_direct) {
      /* Direct weighted Procrustes warm-start when starting from identity rest pose. */
      threading::parallel_for(IndexRange(bones_num), 8, [&](const IndexRange range) {
        for (const int k : range) {
          double w_sum = 0.0;
          Eigen::Vector3d p_acc = Eigen::Vector3d::Zero();
          Eigen::Vector3d q_acc = Eigen::Vector3d::Zero();
          for (const auto &vw : bone_verts[k]) {
            const double w = double(vw.second) * double(vw.second);
            const float3 &p = rest_pos[vw.first];
            const float3 &q = def_pos[vw.first];
            p_acc += w * Eigen::Vector3d(p.x, p.y, p.z);
            q_acc += w * Eigen::Vector3d(q.x, q.y, q.z);
            w_sum += w;
          }
          if (w_sum <= 1e-10) {
            continue;
          }
          const Eigen::Vector3f p_bar = (p_acc / w_sum).cast<float>();
          const Eigen::Vector3f q_bar = (q_acc / w_sum).cast<float>();
          Eigen::Matrix3f H = Eigen::Matrix3f::Zero();
          for (const auto &vw : bone_verts[k]) {
            const float w = vw.second * vw.second;
            const float3 &p = rest_pos[vw.first];
            const float3 &q = def_pos[vw.first];
            const Eigen::Vector3f dp = Eigen::Vector3f(p.x, p.y, p.z) - p_bar;
            const Eigen::Vector3f dq = Eigen::Vector3f(q.x, q.y, q.z) - q_bar;
            H.noalias() += w * (dq * dp.transpose());
          }
          deform_mats[k] = solve_rigid_procrustes_svd(H, p_bar, q_bar, deform_mats[k]);
        }
      });
      /* Recompute full LBS predictions after warm-start. */
      threading::parallel_for(IndexRange(verts_num), 512, [&](const IndexRange range) {
        for (const int v : range) {
          float3 pred(0.0f);
          for (const auto &bw : vert_weights[v]) {
            pred += bw.second * math::transform_point(deform_mats[bw.first], rest_pos[v]);
          }
          current_pred[v] = pred;
        }
      });
    }

    /* Gauss-Seidel block coordinate descent over bones with exact partial LBS residuals! */
    for (int k = 0; k < bones_num; k++) {
      const Span<std::pair<int, float>> supp = bone_verts[k];
      if (supp.is_empty()) {
        continue;
      }

      double w2_sum = 0.0;
      Eigen::Vector3d p_acc = Eigen::Vector3d::Zero();
      Eigen::Vector3d r_acc = Eigen::Vector3d::Zero();
      const float4x4 old_M = deform_mats[k];

      for (const auto &vw : supp) {
        const int v = vw.first;
        const float w = vw.second;
        const float3 old_contrib = w * math::transform_point(old_M, rest_pos[v]);
        /* Partial residual r_vk = q_v - sum_{j != k} w_vj M_j p_v. */
        const float3 r_vk = def_pos[v] - (current_pred[v] - old_contrib);
        const double w2 = double(w) * double(w);
        w2_sum += w2;
        p_acc += w2 * Eigen::Vector3d(rest_pos[v].x, rest_pos[v].y, rest_pos[v].z);
        r_acc += double(w) * Eigen::Vector3d(r_vk.x, r_vk.y, r_vk.z);
      }

      if (w2_sum <= 1e-10) {
        continue;
      }

      const Eigen::Vector3f p_bar = (p_acc / w2_sum).cast<float>();
      const Eigen::Vector3f q_bar = (r_acc / w2_sum).cast<float>();
      Eigen::Matrix3f H = Eigen::Matrix3f::Zero();

      for (const auto &vw : supp) {
        const int v = vw.first;
        const float w = vw.second;
        const float3 old_contrib = w * math::transform_point(old_M, rest_pos[v]);
        const float3 r_vk = def_pos[v] - (current_pred[v] - old_contrib);
        const Eigen::Vector3f p_hat = w *
                                      (Eigen::Vector3f(rest_pos[v].x, rest_pos[v].y, rest_pos[v].z) -
                                       p_bar);
        const Eigen::Vector3f q_hat = Eigen::Vector3f(r_vk.x, r_vk.y, r_vk.z) - w * q_bar;
        H.noalias() += q_hat * p_hat.transpose();
      }

      const float4x4 new_M = solve_rigid_procrustes_svd(H, p_bar, q_bar, old_M);
      deform_mats[k] = new_M;

      /* Incrementally update current_pred for vertices affected by bone k. */
      for (const auto &vw : supp) {
        const int v = vw.first;
        const float w = vw.second;
        current_pred[v] += w * (math::transform_point(new_M, rest_pos[v]) -
                                math::transform_point(old_M, rest_pos[v]));
      }
    }
  };

  /* Alternating Optimization Loop (Le & Lewis 2019). */
  Array<Vector<std::pair<int, float>, 8>> next_weights(verts_num);

  for (int iter = 0; iter < iterations; iter++) {
    if (params.optimize_bones) {
      rebuild_bone_verts_and_pred();
      update_bone_transforms(iter == 0 && all_identity);
      all_identity = false;
    }

    if (params.optimize_weights) {
      threading::parallel_for(IndexRange(verts_num), 256, [&](const IndexRange range) {
        Vector<int, 32> cand_bones;
        Vector<float3, 32> d_vec;
        Vector<float, 32> w_bar;
        Vector<float, 32> w_curr;
        Vector<float, 32> w_trial;
        Vector<float, 32> grad;

        for (const int v : range) {
          cand_bones.clear();
          if (bones_num <= 16) {
            for (int b = 0; b < bones_num; b++) {
              cand_bones.append(b);
            }
          }
          else {
            auto add_cand = [&](const int b) {
              if (b >= 0 && b < bones_num && !cand_bones.contains(b) && cand_bones.size() < 24) {
                cand_bones.append(b);
              }
            };
            for (const auto &bw : vert_weights[v]) {
              add_cand(bw.first);
            }
            for (int idx = nbr_offsets[v]; idx < nbr_offsets[v + 1]; idx++) {
              for (const auto &bw : vert_weights[nbr_indices[idx]]) {
                add_cand(bw.first);
              }
            }
            for (int c = 0; c < 4; c++) {
              add_cand(closest_rest_bones[v][c]);
            }
            std::sort(cand_bones.begin(), cand_bones.end());
          }

          const int K = int(cand_bones.size());
          if (K == 0) {
            next_weights[v].clear();
            continue;
          }
          if (K == 1) {
            next_weights[v].clear();
            next_weights[v].append({cand_bones[0], 1.0f});
            continue;
          }

          const float3 p_v = rest_pos[v];
          const float3 q_v = def_pos[v];
          d_vec.resize(K);
          w_bar.resize(K);
          w_curr.resize(K);
          w_trial.resize(K);
          grad.resize(K);

          float frob_sq = 0.0f;
          for (int c = 0; c < K; c++) {
            const float3 disp = math::transform_point(deform_mats[cand_bones[c]], p_v) - q_v;
            d_vec[c] = disp;
            frob_sq += math::length_squared(disp);
            w_bar[c] = 0.0f;
            w_curr[c] = 0.0f;
          }

          /* Initialize w_curr from current weights. */
          float w_init_sum = 0.0f;
          for (const auto &bw : vert_weights[v]) {
            for (int c = 0; c < K; c++) {
              if (cand_bones[c] == bw.first) {
                w_curr[c] = bw.second;
                w_init_sum += bw.second;
                break;
              }
            }
          }
          if (w_init_sum > 1e-6f) {
            for (int c = 0; c < K; c++) {
              w_curr[c] /= w_init_sum;
            }
          }
          else {
            w_curr.as_mutable_span().fill(1.0f / float(K));
          }

          /* Compute 1-ring neighbor average weights for Laplacian smoothness term. */
          const int nbr_beg = nbr_offsets[v];
          const int nbr_end = nbr_offsets[v + 1];
          const int deg = nbr_end - nbr_beg;
          float mu = 0.0f;
          if (deg > 0 && smoothness > 0.0f) {
            const float inv_deg = 1.0f / float(deg);
            for (int idx = nbr_beg; idx < nbr_end; idx++) {
              const int u = nbr_indices[idx];
              for (const auto &bw : vert_weights[u]) {
                for (int c = 0; c < K; c++) {
                  if (cand_bones[c] == bw.first) {
                    w_bar[c] += bw.second * inv_deg;
                    break;
                  }
                }
              }
            }
            mu = smoothness * vert_scale_sq[v];
          }

          /* Projected Gradient Descent onto probability simplex with exact 1D line search. */
          const float lip = std::max(frob_sq + mu, 1e-8f);
          const float step_eta = 1.0f / lip;
          constexpr int pgd_iters = 16;

          auto run_simplex_pgd = [&](MutableSpan<float> w_vec,
                                     const Span<float3> d_sub,
                                     const Span<float> w_bar_sub,
                                     const int n_iters) {
            const int m = int(w_vec.size());
            float sub_frob = 0.0f;
            for (int c = 0; c < m; c++) {
              sub_frob += math::length_squared(d_sub[c]);
            }
            const float eta = 1.0f / std::max(sub_frob + mu, 1e-8f);
            Vector<float, 32> g_sub(m);
            Vector<float, 32> cand_sub(m);

            for (int pgd = 0; pgd < n_iters; pgd++) {
              float3 res(0.0f);
              for (int c = 0; c < m; c++) {
                res += w_vec[c] * d_sub[c];
              }
              for (int c = 0; c < m; c++) {
                g_sub[c] = math::dot(d_sub[c], res) + mu * (w_vec[c] - w_bar_sub[c]);
                cand_sub[c] = w_vec[c] - eta * g_sub[c];
              }
              project_onto_probability_simplex(cand_sub.as_mutable_span());

              float g_dot_delta = 0.0f;
              float delta_sq = 0.0f;
              float3 d_delta(0.0f);
              for (int c = 0; c < m; c++) {
                const float dl = cand_sub[c] - w_vec[c];
                g_dot_delta += g_sub[c] * dl;
                delta_sq += dl * dl;
                d_delta += dl * d_sub[c];
              }
              if (delta_sq < 1e-14f || g_dot_delta >= -1e-14f) {
                break;
              }
              const float curv = math::length_squared(d_delta) + mu * delta_sq;
              const float alpha = (curv > 1e-14f) ?
                                      std::clamp(-g_dot_delta / curv, 0.0f, 1.0f) :
                                      1.0f;
              for (int c = 0; c < m; c++) {
                w_vec[c] += alpha * (cand_sub[c] - w_vec[c]);
              }
            }
            (void)step_eta;
          };

          run_simplex_pgd(w_curr.as_mutable_span(), d_vec, w_bar, pgd_iters);

          /* Prune to top `max_influences` and polish weights on the active support. */
          Vector<std::pair<int, float>, 32> ranked;
          for (int c = 0; c < K; c++) {
            if (w_curr[c] > 1e-6f) {
              ranked.append({c, w_curr[c]});
            }
          }
          std::sort(ranked.begin(),
                    ranked.end(),
                    [](const std::pair<int, float> &a, const std::pair<int, float> &b) {
                      return a.second > b.second;
                    });

          if (ranked.size() > max_influences) {
            ranked.resize(max_influences);
            const int M = int(ranked.size());
            Vector<float, 16> w_top(M);
            Vector<float3, 16> d_top(M);
            Vector<float, 16> wbar_top(M);
            float top_sum = 0.0f;
            for (int m = 0; m < M; m++) {
              const int c_idx = ranked[m].first;
              w_top[m] = ranked[m].second;
              top_sum += w_top[m];
              d_top[m] = d_vec[c_idx];
              wbar_top[m] = w_bar[c_idx];
            }
            if (top_sum > 1e-8f) {
              for (int m = 0; m < M; m++) {
                w_top[m] /= top_sum;
              }
            }
            run_simplex_pgd(w_top.as_mutable_span(), d_top, wbar_top, 8);
            for (int m = 0; m < M; m++) {
              ranked[m].second = w_top[m];
            }
            std::sort(ranked.begin(),
                      ranked.end(),
                      [](const std::pair<int, float> &a, const std::pair<int, float> &b) {
                        return a.second > b.second;
                      });
          }

          float out_sum = 0.0f;
          for (const auto &cw : ranked) {
            if (cw.second > 1e-5f) {
              out_sum += cw.second;
            }
          }
          auto &dst = next_weights[v];
          dst.clear();
          if (out_sum > 1e-8f) {
            const float inv_out = 1.0f / out_sum;
            for (const auto &cw : ranked) {
              if (cw.second > 1e-5f) {
                dst.append({cand_bones[cw.first], cw.second * inv_out});
              }
            }
          }
          else {
            dst.append({cand_bones[0], 1.0f});
          }
        }
      });

      for (int v = 0; v < verts_num; v++) {
        vert_weights[v] = std::move(next_weights[v]);
      }
    }
  }

  /* Final bone transform polish so M_k matches the exact final pruned `max_influences` weights. */
  if (params.optimize_bones && params.optimize_weights) {
    rebuild_bone_verts_and_pred();
    update_bone_transforms(false);
  }

  result.final_rms_error = compute_lbs_rms_error(rest_pos, def_pos, deform_mats, vert_weights);

  /* Write optimized rigid `world_transform[k] = M_k * rest_transform[k]` to Armature. */
  if (params.optimize_bones) {
    MutableSpan<float4x4> world_out = armature.world_transforms_for_write();
    for (int k = 0; k < bones_num; k++) {
      world_out[k] = deform_mats[k] * rest_transforms[k];
    }
  }

  /* Pack CSR `VertexSkinWeights` and store WrangleArray `bone_names` + `bone_weights` on Mesh. */
  VertexSkinWeights final_skin_weights;
  final_skin_weights.offsets_data.reinitialize(verts_num + 1);
  int total_entries = 0;
  for (int v = 0; v < verts_num; v++) {
    final_skin_weights.offsets_data[v] = total_entries;
    total_entries += int(vert_weights[v].size());
  }
  final_skin_weights.offsets_data[verts_num] = total_entries;
  final_skin_weights.bone_indices.resize(total_entries);
  final_skin_weights.bone_weights.resize(total_entries);

  threading::parallel_for(IndexRange(verts_num), 1024, [&](const IndexRange range) {
    for (const int v : range) {
      const int start = final_skin_weights.offsets_data[v];
      const auto &infls = vert_weights[v];
      for (int s = 0; s < infls.size(); s++) {
        final_skin_weights.bone_indices[start + s] = infls[s].first;
        final_skin_weights.bone_weights[start + s] = infls[s].second;
      }
    }
  });

  if (!store_skin_weights_on_mesh(
          rest_mesh, armature, final_skin_weights, params.bone_names_attr, params.bone_weights_attr))
  {
    result.error_message =
        "Could not store optimized skinning arrays. Use two distinct, writable attribute names";
    return result;
  }

  result.success = true;
  return result;
}

/** \} */

}  // namespace blender::geometry
