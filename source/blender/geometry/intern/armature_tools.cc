/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Skeleton utilities and advanced rig control algorithms for #bke::ArmatureGeometry.
 */

#include "GEO_armature_tools.hh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

#include "BLI_array.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector.hh"
#include "BLI_set.hh"
#include "BLI_span.hh"
#include "BLI_vector.hh"

#include "BKE_armature_geometry.hh"
#include "BKE_attribute.hh"

namespace blender::geometry::armature_tools {

/* -------------------------------------------------------------------- */
/** \name Internal Math & Armature Helpers
 * \{ */

static float3 safe_normalize(const float3 &v, const float3 &fallback)
{
  const float len = math::length(v);
  if (len > 1e-7f && std::isfinite(len)) {
    return v / len;
  }
  return fallback;
}

static float3 perpendicular_fallback(const float3 &dir)
{
  const float3 hint = (std::abs(dir.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) :
                                                 float3(1.0f, 0.0f, 0.0f);
  return safe_normalize(hint - dir * math::dot(hint, dir), float3(0.0f, 0.0f, 1.0f));
}

static float4x4 safe_invert(const float4x4 &m)
{
  bool ok = false;
  const float4x4 inv = math::invert(m, ok);
  return ok ? inv : float4x4::identity();
}

static math::Quaternion rotation_between(const float3 &a, const float3 &b)
{
  math::Quaternion q = math::Quaternion::identity();
  rotation_between_vecs_to_quat(
      q, safe_normalize(a, float3(0.0f, 1.0f, 0.0f)), safe_normalize(b, float3(0.0f, 1.0f, 0.0f)));
  return q;
}

static bool matrix_is_finite(const float4x4 &m)
{
  for (int col = 0; col < 4; col++) {
    for (int row = 0; row < 4; row++) {
      if (!std::isfinite(m[col][row])) {
        return false;
      }
    }
  }
  return true;
}

/**
 * Construct a right-handed orthonormal bone transform with +Y aligned to `y_dir`,
 * +Z aligned as closely as possible to `up_hint`, and exact axis lengths `(sx, sy, sz)`.
 */
static float4x4 build_bone_frame(const float3 &location,
                                 const float3 &y_axis_dir,
                                 const float3 &up_hint,
                                 const float sx,
                                 const float sy,
                                 const float sz)
{
  const float3 y_dir = safe_normalize(y_axis_dir, float3(0.0f, 1.0f, 0.0f));
  float3 z_proj = up_hint - y_dir * math::dot(up_hint, y_dir);
  float3 z_dir = (math::length_squared(z_proj) > 1e-10f) ? math::normalize(z_proj) :
                                                           perpendicular_fallback(y_dir);
  const float3 x_dir = safe_normalize(math::cross(y_dir, z_dir), float3(1.0f, 0.0f, 0.0f));
  z_dir = safe_normalize(math::cross(x_dir, y_dir), float3(0.0f, 0.0f, 1.0f));

  float4x4 result = float4x4::identity();
  result.x_axis() = x_dir * sx;
  result.y_axis() = y_dir * sy;
  result.z_axis() = z_dir * sz;
  result.location() = location;
  return result;
}

static void decompose_trs(const float4x4 &m,
                          float3 &r_loc,
                          math::Quaternion &r_rot,
                          float3 &r_scale)
{
  r_loc = m.location();
  const float sx = math::length(float3(m.x_axis()));
  const float sy = math::length(float3(m.y_axis()));
  const float sz = math::length(float3(m.z_axis()));
  r_scale = float3(sx, sy, sz);

  const float3 y_dir = safe_normalize(float3(m.y_axis()), float3(0.0f, 1.0f, 0.0f));
  const float3 z_hint = safe_normalize(float3(m.z_axis()), float3(0.0f, 0.0f, 1.0f));
  float3 z_proj = z_hint - y_dir * math::dot(z_hint, y_dir);
  float3 z_dir = (math::length_squared(z_proj) > 1e-10f) ? math::normalize(z_proj) :
                                                           perpendicular_fallback(y_dir);
  const float3 x_dir = safe_normalize(math::cross(y_dir, z_dir), float3(1.0f, 0.0f, 0.0f));
  z_dir = safe_normalize(math::cross(x_dir, y_dir), float3(0.0f, 0.0f, 1.0f));

  float3x3 rot_mat;
  rot_mat.x_axis() = x_dir;
  rot_mat.y_axis() = y_dir;
  rot_mat.z_axis() = z_dir;
  r_rot = math::to_quaternion(rot_mat);
}

static float4x4 blend_trs(const float4x4 &a,
                          const float4x4 &b,
                          const float t_pos,
                          const float t_rot,
                          const float t_scale)
{
  float3 loc_a, scale_a;
  float3 loc_b, scale_b;
  math::Quaternion rot_a, rot_b;
  decompose_trs(a, loc_a, rot_a, scale_a);
  decompose_trs(b, loc_b, rot_b, scale_b);

  if (math::dot(rot_a, rot_b) < 0.0f) {
    rot_b = math::Quaternion(-rot_b.w, -rot_b.x, -rot_b.y, -rot_b.z);
  }

  const float3 loc = math::interpolate(loc_a, loc_b, std::clamp(t_pos, 0.0f, 1.0f));
  const math::Quaternion rot = math::interpolate(rot_a, rot_b, std::clamp(t_rot, 0.0f, 1.0f));
  const float3 scale = math::interpolate(scale_a, scale_b, std::clamp(t_scale, 0.0f, 1.0f));
  return math::from_loc_rot_scale<float4x4>(loc, rot, scale);
}

static float4x4 blend_transforms(const float4x4 &a, const float4x4 &b, const float factor)
{
  const float t = std::clamp(factor, 0.0f, 1.0f);
  if (t <= 0.0f) {
    return a;
  }
  if (t >= 1.0f) {
    return b;
  }
  return blend_trs(a, b, t, t, t);
}

static float4x4 aim_bone_segment(const float4x4 &original, const float3 &h, const float3 &t)
{
  const float3 old_y = float3(original.y_axis());
  const float3 new_y = t - h;
  float4x4 result = math::from_rotation<float4x4>(rotation_between(old_y, new_y)) * original;
  result.location() = h;
  const float old_len = bke::bone_length_from_transform(original);
  const float new_len = math::length(new_y);
  if (old_len > 1e-7f) {
    const float ratio = new_len / old_len;
    result.x_axis() = float3(result.x_axis()) * ratio;
    result.z_axis() = float3(result.z_axis()) * ratio;
  }
  result.y_axis() = new_y;
  return result;
}

static void set_world_pose(bke::ArmatureGeometry &armature,
                           const int bone_index,
                           const float4x4 &target_world,
                           const float influence,
                           const bool propagate)
{
  const float4x4 old_world = armature.world_transforms()[bone_index];
  const float4x4 new_world = blend_transforms(old_world, target_world, influence);
  armature.world_transforms_for_write()[bone_index] = new_world;
  if (propagate) {
    const float4x4 delta = new_world * safe_invert(old_world);
    armature.propagate_world_delta_to_children(bone_index, delta);
  }
}

/**
 * Analytical 2-bone IK solver for a parent-child chain `(root, tip)` where `root = parent[tip]`.
 * Moves `tip`'s tail to `target_pos` while preserving bone lengths.
 */
static bool solve_two_bone_ik(bke::ArmatureGeometry &armature,
                              const int tip,
                              const float3 &target_pos,
                              const bool use_pole,
                              const float3 &pole_target,
                              const float influence,
                              const bool propagate)
{
  const int n = armature.bones_num();
  if (tip < 0 || tip >= n) {
    return false;
  }
  const int root = armature.parent_indices()[tip];
  if (root < 0 || root >= n || root == tip) {
    return false;
  }

  const float4x4 root_before = armature.world_transforms()[root];
  const float4x4 tip_before = armature.world_transforms()[tip];
  const float3 origin = root_before.location();
  const float a = bke::bone_length_from_transform(root_before);
  const float b = bke::bone_length_from_transform(tip_before);
  if (std::min(a, b) < 1e-6f || !std::isfinite(a + b)) {
    return false;
  }

  const float3 ray = target_pos - origin;
  const float distance = math::length(ray);
  const float3 axis = safe_normalize(
      ray, safe_normalize(float3(root_before.y_axis()), float3(0.0f, 1.0f, 0.0f)));
  const float min_reach = std::min(a + b, std::abs(a - b) + 1e-6f);
  const float d = std::clamp(distance, min_reach, a + b);
  const float projection = (a * a + d * d - b * b) / (2.0f * d);

  float3 bend = (use_pole ? pole_target : tip_before.location()) - origin;
  bend -= axis * math::dot(axis, bend);
  bend = safe_normalize(bend, perpendicular_fallback(axis));

  const float height = std::sqrt(std::max(0.0f, a * a - projection * projection));
  const float3 mid = origin + axis * projection + bend * height;
  const float3 end = origin + axis * d;

  const float4x4 upper = aim_bone_segment(root_before, origin, mid);
  const float4x4 lower = aim_bone_segment(tip_before, mid, end);

  set_world_pose(armature, root, upper, influence, propagate);
  const float4x4 desired_lower = blend_transforms(tip_before, lower, influence);
  set_world_pose(armature, tip, desired_lower, 1.0f, propagate);
  return true;
}

static float4x4 rotation_around_pivot(const float3 &pivot, const float3 &axis, const float angle)
{
  if (std::abs(angle) <= 1e-7f) {
    return float4x4::identity();
  }
  const float3 unit_axis = safe_normalize(axis, float3(1.0f, 0.0f, 0.0f));
  const math::Quaternion q = math::Quaternion::expmap(unit_axis * angle);
  const float4x4 rot = math::from_rotation<float4x4>(q);
  const float4x4 to_origin = math::from_location<float4x4>(-pivot);
  const float4x4 from_origin = math::from_location<float4x4>(pivot);
  return from_origin * rot * to_origin;
}

static float3 mirror_point(const float3 &p, const MirrorAxis axis)
{
  float3 r = p;
  switch (axis) {
    case MirrorAxis::X:
      r.x = -r.x;
      break;
    case MirrorAxis::Y:
      r.y = -r.y;
      break;
    case MirrorAxis::Z:
      r.z = -r.z;
      break;
  }
  return r;
}

/**
 * Mirror a bone transform across `axis` while maintaining a right-handed orthonormal frame
 * (positive determinant) and preserving exact bone length and axis scales.
 */
static float4x4 mirror_bone_transform(const float4x4 &m, const MirrorAxis axis)
{
  const float3 loc = mirror_point(m.location(), axis);
  const float sx = math::length(float3(m.x_axis()));
  const float sy = math::length(float3(m.y_axis()));
  const float sz = math::length(float3(m.z_axis()));

  const float3 y_mirrored = mirror_point(float3(m.y_axis()), axis);
  const float3 z_mirrored = mirror_point(float3(m.z_axis()), axis);

  return build_bone_frame(loc,
                          y_mirrored,
                          z_mirrored,
                          sx > 1e-7f ? sx : sy,
                          sy > 1e-7f ? sy : 1e-4f,
                          sz > 1e-7f ? sz : sy);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name 1. Orient Bones
 * \{ */

static void orient_transform_array(const bke::ArmatureGeometry &armature,
                                   const Array<bool> &selected,
                                   const OrientBonesParams &params,
                                   MutableSpan<float4x4> transforms)
{
  const int n = armature.bones_num();
  const Span<int> parents = armature.parent_indices();
  const Span<int> topo = armature.topological_order();
  const float3 up_vec = safe_normalize(params.up_vector, float3(0.0f, 0.0f, 1.0f));

  /* Snapshot original head positions so TO_CHILD uses consistent positions. */
  Array<float3> orig_heads(n);
  for (int i = 0; i < n; i++) {
    orig_heads[i] = transforms[i].location();
  }

  for (const int i : topo) {
    if (!selected[i]) {
      continue;
    }

    const float4x4 &m = transforms[i];
    const float3 loc = m.location();
    const float sy = std::max(bke::bone_length_from_transform(m), 1e-6f);
    const float sx_raw = math::length(float3(m.x_axis()));
    const float sz_raw = math::length(float3(m.z_axis()));
    const float sx = sx_raw > 1e-6f ? sx_raw : sy;
    const float sz = sz_raw > 1e-6f ? sz_raw : sy;

    float3 y_dir = safe_normalize(float3(m.y_axis()), float3(0.0f, 1.0f, 0.0f));
    float3 up_hint = up_vec;

    switch (params.aim_mode) {
      case OrientAimMode::ToChild: {
        const Span<int> children = armature.children_of(i);
        if (!children.is_empty()) {
          const int child = children[0];
          const float3 delta = orig_heads[child] - loc;
          if (math::length_squared(delta) > 1e-12f) {
            y_dir = math::normalize(delta);
          }
        }
        up_hint = up_vec;
        break;
      }
      case OrientAimMode::ToVector: {
        up_hint = up_vec;
        break;
      }
      case OrientAimMode::AlignParent: {
        const int p = parents[i];
        if (p >= 0 && p < n && p != i) {
          const float4x4 &pm = transforms[p];
          const float3 py = safe_normalize(float3(pm.y_axis()), float3(0.0f, 1.0f, 0.0f));
          const float3 pz = safe_normalize(float3(pm.z_axis()), up_vec);
          const math::Quaternion q = rotation_between(py, y_dir);
          up_hint = math::transform_point(q, pz);
        }
        else {
          up_hint = up_vec;
        }
        break;
      }
    }

    transforms[i] = build_bone_frame(loc, y_dir, up_hint, sx, sy, sz);
  }
}

void orient_bones(bke::ArmatureGeometry &armature,
                  const IndexMask &selection,
                  const OrientBonesParams &params)
{
  const int n = armature.bones_num();
  if (n == 0 || selection.is_empty() || (!params.update_rest && !params.update_world)) {
    return;
  }

  Array<bool> selected(n, false);
  selection.foreach_index([&](const int i) { selected[i] = true; });

  if (params.update_rest) {
    orient_transform_array(armature, selected, params, armature.rest_transforms_for_write());
  }
  if (params.update_world) {
    orient_transform_array(armature, selected, params, armature.world_transforms_for_write());
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name 2. Mirror Armature
 * \{ */

std::string flip_bone_name(const StringRef name)
{
  std::string s(name.data(), name.size());
  if (s.empty()) {
    return s;
  }

  /* 1. Common Blender suffixes: .L/.R, .l/.r, _L/_R, _l/_r, -L/-R, -l/-r */
  struct Pair {
    const char *a;
    const char *b;
  };
  static constexpr Pair suffixes[] = {
      {".L", ".R"},
      {".l", ".r"},
      {"_L", "_R"},
      {"_l", "_r"},
      {"-L", "-R"},
      {"-l", "-r"},
  };
  for (const Pair &p : suffixes) {
    const size_t len = 2;
    if (s.size() >= len) {
      const std::string tail = s.substr(s.size() - len);
      if (tail == p.a) {
        s.replace(s.size() - len, len, p.b);
        return s;
      }
      if (tail == p.b) {
        s.replace(s.size() - len, len, p.a);
        return s;
      }
    }
  }

  /* 2. Common prefixes: L_/R_, L./R., L-/R- */
  static constexpr Pair prefixes[] = {
      {"L_", "R_"},
      {"l_", "r_"},
      {"L.", "R."},
      {"l.", "r."},
      {"L-", "R-"},
      {"l-", "r-"},
  };
  for (const Pair &p : prefixes) {
    const size_t len = 2;
    if (s.size() >= len) {
      const std::string head = s.substr(0, len);
      if (head == p.a) {
        s.replace(0, len, p.b);
        return s;
      }
      if (head == p.b) {
        s.replace(0, len, p.a);
        return s;
      }
    }
  }

  /* 3. Word tokens: Left/Right, left/right, LEFT/RIGHT */
  static constexpr Pair words[] = {
      {"Left", "Right"},
      {"left", "right"},
      {"LEFT", "RIGHT"},
  };
  for (const Pair &w : words) {
    const std::string wa(w.a);
    const std::string wb(w.b);
    const size_t pos_a = s.find(wa);
    if (pos_a != std::string::npos) {
      s.replace(pos_a, wa.size(), wb);
      return s;
    }
    const size_t pos_b = s.find(wb);
    if (pos_b != std::string::npos) {
      s.replace(pos_b, wb.size(), wa);
      return s;
    }
  }

  return s;
}

void mirror_armature(bke::ArmatureGeometry &armature,
                     const IndexMask &selection,
                     const MirrorArmatureParams &params)
{
  const int n = armature.bones_num();
  if (n == 0 || selection.is_empty()) {
    return;
  }

  if (params.mode == MirrorMode::Pose) {
    /* Snapshot source world transforms so simultaneous L<->R swaps don't overwrite each other. */
    const Array<float4x4> src_world(armature.world_transforms());
    MutableSpan<float4x4> dst_world = armature.world_transforms_for_write();

    selection.foreach_index([&](const int i) {
      const StringRef orig_name = armature.bone_name(i);
      const std::string target_name = params.flip_bone_names ? flip_bone_name(orig_name) :
                                                               std::string(orig_name);
      const int target_idx = armature.find_bone_index(target_name);
      if (target_idx >= 0) {
        dst_world[target_idx] = mirror_bone_transform(src_world[i], params.axis);
      }
    });
    return;
  }

  /* MirrorMode::Skeleton */
  if (!params.keep_original) {
    /* Mirror selected bones in-place. */
    MutableSpan<float4x4> rests = armature.rest_transforms_for_write();
    MutableSpan<float4x4> worlds = armature.world_transforms_for_write();
    MutableSpan<std::string> names = armature.names_for_write();

    selection.foreach_index([&](const int i) {
      rests[i] = mirror_bone_transform(rests[i], params.axis);
      worlds[i] = mirror_bone_transform(worlds[i], params.axis);
      if (params.flip_bone_names) {
        names[i] = flip_bone_name(names[i]);
      }
    });
    armature.tag_names_changed();
    return;
  }

  /* Keep Original == true: append mirrored copies of selected bones and remap parent_index. */
  const Array<int> src_parents(armature.parent_indices());
  const Array<float4x4> src_rests(armature.rest_transforms());
  const Array<float4x4> src_worlds(armature.world_transforms());
  const Array<std::string> src_names(armature.names());

  Set<std::string> used_names;
  for (const std::string &nm : src_names) {
    used_names.add(nm);
  }

  Array<int> orig_to_mirror(n, -1);
  int next_idx = n;
  selection.foreach_index([&](const int i) { orig_to_mirror[i] = next_idx++; });

  const int new_total = next_idx;
  armature.resize(new_total);

  MutableSpan<int> parents = armature.parent_indices_for_write();
  MutableSpan<float4x4> rests = armature.rest_transforms_for_write();
  MutableSpan<float4x4> worlds = armature.world_transforms_for_write();
  MutableSpan<std::string> names = armature.names_for_write();

  selection.foreach_index([&](const int i) {
    const int mi = orig_to_mirror[i];
    std::string mname = params.flip_bone_names ? flip_bone_name(src_names[i]) : src_names[i];
    if (used_names.contains(mname)) {
      /* Ensure unique name if bone had no L/R token or target name already existed. */
      std::string base = mname;
      if (mname == src_names[i]) {
        base += ".Mirrored";
      }
      mname = base;
      int suffix = 1;
      while (used_names.contains(mname)) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), ".%03d", suffix++);
        mname = base + buf;
      }
    }
    used_names.add(mname);

    int mparent = -1;
    const int p = src_parents[i];
    if (p >= 0 && p < n) {
      mparent = (orig_to_mirror[p] >= 0) ? orig_to_mirror[p] : p;
    }

    names[mi] = std::move(mname);
    parents[mi] = mparent;
    rests[mi] = mirror_bone_transform(src_rests[i], params.axis);
    worlds[mi] = mirror_bone_transform(src_worlds[i], params.axis);
  });

  armature.tag_names_changed();
  armature.tag_topology_changed();
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name 3. Rig Doctor
 * \{ */

static void sanitize_transform(float4x4 &m,
                               const float min_len,
                               const bool fix_degenerate,
                               const bool orthogonalize)
{
  const float safe_min = std::max(min_len, 1e-5f);

  if (fix_degenerate && !matrix_is_finite(m)) {
    float3 loc(0.0f);
    if (std::isfinite(m.location().x) && std::isfinite(m.location().y) &&
        std::isfinite(m.location().z))
    {
      loc = m.location();
    }
    m = float4x4::identity();
    m.x_axis() = float3(safe_min, 0.0f, 0.0f);
    m.y_axis() = float3(0.0f, safe_min, 0.0f);
    m.z_axis() = float3(0.0f, 0.0f, safe_min);
    m.location() = loc;
    return;
  }

  /* Ensure affine bottom row. */
  m[0][3] = 0.0f;
  m[1][3] = 0.0f;
  m[2][3] = 0.0f;
  m[3][3] = 1.0f;

  const float3 loc = m.location();
  const float3 x = float3(m.x_axis());
  const float3 y = float3(m.y_axis());
  const float3 z = float3(m.z_axis());

  float sx = math::length(x);
  float sy = math::length(y);
  float sz = math::length(z);

  const float det3 = math::dot(math::cross(x, y), z);
  const bool is_degenerate = (sy < safe_min) || (sx < safe_min) || (sz < safe_min) ||
                             (det3 <= 1e-12f) || !std::isfinite(det3);

  if (fix_degenerate) {
    sy = std::max(sy, safe_min);
    if (sx < safe_min) {
      sx = sy;
    }
    if (sz < safe_min) {
      sz = sy;
    }
  }

  if (orthogonalize || (fix_degenerate && is_degenerate)) {
    const float3 y_dir = safe_normalize(y, float3(0.0f, 1.0f, 0.0f));
    const float3 z_hint = safe_normalize(z, float3(0.0f, 0.0f, 1.0f));
    m = build_bone_frame(loc, y_dir, z_hint, sx, sy, sz);
  }
}

void rig_doctor(bke::ArmatureGeometry &armature, const RigDoctorParams &params)
{
  const int n = armature.bones_num();
  if (n == 0) {
    return;
  }

  /* 1. Fix Duplicate & Empty Names. */
  if (params.fix_duplicate_names) {
    MutableSpan<std::string> names = armature.names_for_write();
    Set<std::string> used_names;
    for (int i = 0; i < n; i++) {
      if (names[i].empty()) {
        names[i] = "Bone";
      }
      if (used_names.contains(names[i])) {
        const std::string base = names[i];
        int suffix = 1;
        std::string candidate;
        do {
          char buf[16];
          std::snprintf(buf, sizeof(buf), ".%03d", suffix++);
          candidate = base + buf;
        } while (used_names.contains(candidate));
        names[i] = std::move(candidate);
      }
      used_names.add(names[i]);
    }
    armature.tag_names_changed();
  }

  /* 2. Fix Cycles & Invalid Parents. */
  if (params.fix_cycles_and_invalid_parents) {
    MutableSpan<int> parents = armature.parent_indices_for_write();
    for (int i = 0; i < n; i++) {
      if (parents[i] < -1 || parents[i] >= n || parents[i] == i) {
        parents[i] = -1;
      }
    }

    /* 0 = unvisited, 1 = on current DFS stack, 2 = verified acyclic. */
    Array<uint8_t> state(n, 0);
    Vector<int> path;
    for (int i = 0; i < n; i++) {
      if (state[i] != 0) {
        continue;
      }
      path.clear();
      int curr = i;
      while (curr >= 0 && state[curr] == 0) {
        state[curr] = 1;
        path.append(curr);
        curr = parents[curr];
      }
      if (curr >= 0 && state[curr] == 1) {
        /* Cycle detected: break it by detaching `curr` from its parent. */
        parents[curr] = -1;
      }
      for (const int visited_node : path) {
        state[visited_node] = 2;
      }
    }
    armature.tag_topology_changed();
  }

  /* 3. Fix Degenerate Transforms & Orthogonalize. */
  if (params.fix_degenerate_transforms || params.orthogonalize) {
    MutableSpan<float4x4> rests = armature.rest_transforms_for_write();
    MutableSpan<float4x4> worlds = armature.world_transforms_for_write();
    for (int i = 0; i < n; i++) {
      sanitize_transform(
          rests[i], params.min_bone_length, params.fix_degenerate_transforms, params.orthogonalize);
      sanitize_transform(worlds[i],
                         params.min_bone_length,
                         params.fix_degenerate_transforms,
                         params.orthogonalize);
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name 4. Reverse Foot
 * \{ */

bool reverse_foot(bke::ArmatureGeometry &armature, const ReverseFootParams &params)
{
  const int n = armature.bones_num();
  if (n == 0) {
    return false;
  }

  const int foot_idx = armature.find_bone_index(params.foot_bone);
  if (foot_idx < 0 || foot_idx >= n) {
    return false;
  }

  int toe_idx = -1;
  if (!params.toe_bone.empty()) {
    toe_idx = armature.find_bone_index(params.toe_bone);
  }
  if (toe_idx < 0) {
    const Span<int> foot_children = armature.children_of(foot_idx);
    if (!foot_children.is_empty()) {
      toe_idx = foot_children[0];
    }
  }
  if (toe_idx == foot_idx) {
    toe_idx = -1;
  }

  const float influence = std::clamp(params.influence, 0.0f, 1.0f);
  if (influence <= 0.0f) {
    return true;
  }

  const float4x4 foot_mat = armature.world_transforms()[foot_idx];
  const float4x4 toe_mat = (toe_idx >= 0) ? armature.world_transforms()[toe_idx] :
                                            float4x4::identity();

  /* Build orthonormal local basis of the foot (X = right/pitch, Y = forward, Z = up). */
  const float3 fy = safe_normalize(float3(foot_mat.y_axis()), float3(0.0f, 1.0f, 0.0f));
  const float3 fz_hint = safe_normalize(float3(foot_mat.z_axis()), float3(0.0f, 0.0f, 1.0f));
  float3 fz_proj = fz_hint - fy * math::dot(fz_hint, fy);
  float3 fz = (math::length_squared(fz_proj) > 1e-10f) ? math::normalize(fz_proj) :
                                                         perpendicular_fallback(fy);
  const float3 fx = safe_normalize(math::cross(fy, fz), float3(1.0f, 0.0f, 0.0f));
  fz = safe_normalize(math::cross(fx, fy), float3(0.0f, 0.0f, 1.0f));

  const float3 foot_head = foot_mat.location();
  const float3 foot_tail = foot_head + float3(foot_mat.y_axis());
  const float3 ball_pivot = (toe_idx >= 0) ? toe_mat.location() : foot_tail;
  const float3 toe_tip = (toe_idx >= 0) ? (toe_mat.location() + float3(toe_mat.y_axis())) :
                                          foot_tail;

  const float3 heel_pivot_world = foot_head + fx * params.heel_pivot.x + fy * params.heel_pivot.y +
                                  fz * params.heel_pivot.z;
  const float3 toe_pivot_world = toe_tip + fx * params.toe_pivot.x + fy * params.toe_pivot.y +
                                 fz * params.toe_pivot.z;

  /* Classic Reverse-Foot Hierarchy:
   *  - Foot Bank: tilt around forward axis `fy` at `ball_pivot`.
   *  - Heel Roll (foot_roll < 0): rotate around `+fx` by `-foot_roll` at `heel_pivot_world`
   *    (lifts toe/front up).
   *  - Toe Tip Roll (foot_roll > toe_break_angle): rotate around `+fx` by `-(foot_roll - break)`
   *    at `toe_pivot_world` (rolls entire foot onto toe tip).
   *  - Ball Roll (foot_roll > 0): rotate foot around `+fx` by `-clamp(foot_roll, 0, break)`
   *    at `ball_pivot` (lifts heel/ankle up while toe stays grounded).
   *  - Toe Raise: rotate toe around `+fx` by `+toe_raise` at `ball_pivot`.
   */
  const float break_angle = std::max(0.0f, params.toe_break_angle);
  const float heel_angle = (params.foot_roll < 0.0f) ? -params.foot_roll : 0.0f;
  const float ball_angle = (params.foot_roll > 0.0f) ?
                               -std::clamp(params.foot_roll, 0.0f, break_angle) :
                               0.0f;
  const float tip_angle = (params.foot_roll > break_angle) ? -(params.foot_roll - break_angle) :
                                                             0.0f;

  const float4x4 m_bank = rotation_around_pivot(ball_pivot, fy, params.foot_bank);
  const float4x4 m_heel = rotation_around_pivot(heel_pivot_world, fx, heel_angle);
  const float4x4 m_tip = rotation_around_pivot(toe_pivot_world, fx, tip_angle);
  const float4x4 m_ball = rotation_around_pivot(ball_pivot, fx, ball_angle);
  const float4x4 m_toe_raise = rotation_around_pivot(ball_pivot, fx, params.toe_raise);

  const float4x4 m_base = m_bank * m_heel * m_tip;
  const float4x4 target_foot = m_base * m_ball * foot_mat;
  const float4x4 target_toe = (toe_idx >= 0) ? (m_base * m_toe_raise * toe_mat) :
                                               float4x4::identity();

  const float4x4 final_foot = blend_transforms(foot_mat, target_foot, influence);
  const float4x4 final_toe = (toe_idx >= 0) ? blend_transforms(toe_mat, target_toe, influence) :
                                              float4x4::identity();

  /* Optionally solve 2-bone analytical IK on the parent leg chain (thigh -> shin). */
  if (params.solve_leg_ik) {
    const int shin_idx = armature.parent_indices()[foot_idx];
    if (shin_idx >= 0 && shin_idx < n && shin_idx != foot_idx) {
      const int thigh_idx = armature.parent_indices()[shin_idx];
      if (thigh_idx >= 0 && thigh_idx < n && thigh_idx != shin_idx) {
        solve_two_bone_ik(armature,
                          shin_idx,
                          final_foot.location(),
                          params.use_pole_target,
                          params.pole_target,
                          influence,
                          true);
      }
    }
  }

  /* Apply final foot transform and propagate to non-toe children. */
  const float4x4 foot_delta = final_foot * safe_invert(armature.world_transforms()[foot_idx]);
  armature.world_transforms_for_write()[foot_idx] = final_foot;
  for (const int child_idx : armature.children_of(foot_idx)) {
    if (child_idx == toe_idx) {
      continue;
    }
    armature.world_transforms_for_write()[child_idx] =
        foot_delta * armature.world_transforms()[child_idx];
    armature.propagate_world_delta_to_children(child_idx, foot_delta);
  }

  /* Apply final toe transform and propagate to toe descendants. */
  if (toe_idx >= 0) {
    const float4x4 toe_delta = final_toe * safe_invert(armature.world_transforms()[toe_idx]);
    armature.world_transforms_for_write()[toe_idx] = final_toe;
    armature.propagate_world_delta_to_children(toe_idx, toe_delta);
  }

  return true;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name 5. Stabilize Joint
 * \{ */

void stabilize_joint(bke::ArmatureGeometry &armature,
                     const IndexMask &selection,
                     const StabilizeJointParams &params)
{
  const int n = armature.bones_num();
  if (n == 0) {
    return;
  }

  Array<bool> selected(n, false);
  selection.foreach_index([&](const int i) { selected[i] = true; });

  bke::MutableAttributeAccessor attrs = armature.attributes_for_write();
  const auto prev_attr = attrs.lookup<float3>("stab_prev_pos", bke::AttrDomain::Bone);
  const auto lock_pos_attr = attrs.lookup<float3>("stab_lock_pos", bke::AttrDomain::Bone);
  const auto locked_attr = attrs.lookup<bool>("stab_locked", bke::AttrDomain::Bone);

  Array<float3> prev_pos(n);
  Array<float3> lock_pos(n);
  Array<bool> locked(n, false);

  const Span<float4x4> orig_worlds = armature.world_transforms();
  for (int i = 0; i < n; i++) {
    const float3 curr = orig_worlds[i].location();
    prev_pos[i] = (!params.reset && prev_attr) ? prev_attr.varray[i] : curr;
    lock_pos[i] = (!params.reset && lock_pos_attr) ? lock_pos_attr.varray[i] : curr;
    locked[i] = (!params.reset && locked_attr) ? locked_attr.varray[i] : false;
  }

  const float speed_thresh = std::max(0.0f, params.speed_threshold);
  const float release_dist = std::max(0.0f, params.release_distance);
  const float height_tol = std::max(0.0f, params.lock_height_tolerance);
  const float influence = std::clamp(params.influence, 0.0f, 1.0f);

  const Span<int> topo = armature.topological_order();
  const Span<int> parents = armature.parent_indices();

  for (const int i : topo) {
    const float3 curr_pos = armature.world_transforms()[i].location();
    if (params.reset || !selected[i]) {
      prev_pos[i] = curr_pos;
      lock_pos[i] = curr_pos;
      locked[i] = false;
      continue;
    }

    const float speed = math::distance(curr_pos, prev_pos[i]);
    const bool near_floor = std::abs(curr_pos.z - params.floor_height) <= height_tol;

    if (!locked[i]) {
      if (near_floor && speed <= speed_thresh) {
        locked[i] = true;
        lock_pos[i] = curr_pos;
      }
    }
    else {
      const float drift = math::distance(curr_pos, lock_pos[i]);
      if (drift > release_dist || curr_pos.z > params.floor_height + height_tol) {
        locked[i] = false;
        lock_pos[i] = curr_pos;
      }
    }

    prev_pos[i] = curr_pos;

    if (locked[i] && influence > 0.0f) {
      const float3 pinned_pos = math::interpolate(curr_pos, lock_pos[i], influence);
      const float4x4 foot_before = armature.world_transforms()[i];
      float4x4 pinned_world = foot_before;
      pinned_world.location() = pinned_pos;
      const float4x4 shift_delta = math::from_location<float4x4>(pinned_pos - curr_pos);

      /* Apply translation pin to the bone and its children first. */
      armature.world_transforms_for_write()[i] = pinned_world;
      armature.propagate_world_delta_to_children(i, shift_delta);

      /* Optionally solve parent 2-bone analytical IK so the leg meets the pinned joint. */
      if (params.solve_leg_ik) {
        const int shin_idx = parents[i];
        if (shin_idx >= 0 && shin_idx < n && shin_idx != i) {
          const int thigh_idx = parents[shin_idx];
          if (thigh_idx >= 0 && thigh_idx < n && thigh_idx != shin_idx) {
            /* Snapshot pinned joint and descendants so IK propagation doesn't slide them. */
            const float4x4 saved_joint = armature.world_transforms()[i];
            solve_two_bone_ik(armature, shin_idx, pinned_pos, false, float3(0.0f), influence, true);
            const float4x4 restore_delta =
                saved_joint * safe_invert(armature.world_transforms()[i]);
            armature.world_transforms_for_write()[i] = saved_joint;
            armature.propagate_world_delta_to_children(i, restore_delta);
          }
        }
      }
    }
  }

  /* Persist simulation-zone state attributes on AttrDomain::Bone. */
  if (auto dst = attrs.lookup_or_add_for_write_span<float3>("stab_prev_pos", bke::AttrDomain::Bone))
  {
    dst.span.copy_from(prev_pos);
    dst.finish();
  }
  if (auto dst = attrs.lookup_or_add_for_write_span<float3>("stab_lock_pos", bke::AttrDomain::Bone))
  {
    dst.span.copy_from(lock_pos);
    dst.finish();
  }
  if (auto dst = attrs.lookup_or_add_for_write_span<bool>("stab_locked", bke::AttrDomain::Bone)) {
    dst.span.copy_from(locked);
    dst.finish();
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name 6. Smooth Bone Motion
 * \{ */

void smooth_bone_motion(bke::ArmatureGeometry &armature,
                        const IndexMask &selection,
                        const SmoothBoneMotionParams &params)
{
  const int n = armature.bones_num();
  if (n == 0) {
    return;
  }

  Array<bool> selected(n, false);
  selection.foreach_index([&](const int i) { selected[i] = true; });

  bke::MutableAttributeAccessor attrs = armature.attributes_for_write();
  const auto prev_attr = attrs.lookup<float4x4>("smooth_prev_world", bke::AttrDomain::Bone);

  Array<float4x4> prev_world(n);
  MutableSpan<float4x4> worlds = armature.world_transforms_for_write();

  const float factor = std::clamp(params.smooth_factor, 0.0f, 1.0f);
  const float influence = std::clamp(params.influence, 0.0f, 1.0f);

  for (int i = 0; i < n; i++) {
    const float4x4 curr = worlds[i];
    if (params.reset || !prev_attr || !selected[i]) {
      prev_world[i] = curr;
      continue;
    }

    const float4x4 filtered = blend_trs(curr,
                                        prev_attr.varray[i],
                                        params.smooth_position ? factor : 0.0f,
                                        params.smooth_rotation ? factor : 0.0f,
                                        params.smooth_scale ? factor : 0.0f);
    prev_world[i] = filtered;
    worlds[i] = blend_transforms(curr, filtered, influence);
  }

  if (auto dst = attrs.lookup_or_add_for_write_span<float4x4>("smooth_prev_world",
                                                              bke::AttrDomain::Bone))
  {
    dst.span.copy_from(prev_world);
    dst.finish();
  }
}

/** \} */

}  // namespace blender::geometry::armature_tools
