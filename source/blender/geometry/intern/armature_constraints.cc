/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "GEO_armature_constraints.hh"

#include <algorithm>
#include <cmath>
#include <limits>

#include "BLI_length_parameterize.hh"
#include "BLI_math_axis_angle.hh"
#include "BLI_math_base.hh"
#include "BLI_math_base_safe.hh"
#include "BLI_math_euler.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_vector.hh"

#include "BKE_armature_geometry.hh"
#include "BKE_bvh.hh"
#include "BKE_curves.hh"
#include "BKE_mesh.hh"
#include "BKE_shrinkwrap.hh"

#include "DNA_modifier_types.h"

#include "IK_solver.h"

namespace blender::geometry::armature_constraints {

/* -------------------------------------------------------------------- */
/** \name Common Math & Space Helpers
 * \{ */

static float4x4 safe_invert(const float4x4 &m) {
  bool success = false;
  const float4x4 inv = math::invert(m, success);
  return success ? inv : float4x4::identity();
}

static math::EulerOrder to_bli_euler_order(const ConstraintEulerOrder order) {
  switch (order) {
  case ConstraintEulerOrder::XYZ:
    return math::EulerOrder::XYZ;
  case ConstraintEulerOrder::XZY:
    return math::EulerOrder::XZY;
  case ConstraintEulerOrder::YXZ:
    return math::EulerOrder::YXZ;
  case ConstraintEulerOrder::YZX:
    return math::EulerOrder::YZX;
  case ConstraintEulerOrder::ZXY:
    return math::EulerOrder::ZXY;
  case ConstraintEulerOrder::ZYX:
    return math::EulerOrder::ZYX;
  }
  return math::EulerOrder::XYZ;
}

static void decompose_trs(const float4x4 &m, float3 &r_loc,
                          math::Quaternion &r_rot, float3 &r_scale) {
  math::to_loc_rot_scale_safe<true>(m, r_loc, r_rot, r_scale);
  r_rot = math::normalize(r_rot);
}

static float4x4 compose_trs(const float3 &loc, const math::Quaternion &rot,
                            const float3 &scale) {
  return math::from_loc_rot_scale<float4x4>(loc, math::normalize(rot), scale);
}

static math::Quaternion rotation_between_unit_vectors(const float3 &from_u,
                                                      const float3 &to_u) {
  const float d = std::clamp(math::dot(from_u, to_u), -1.0f, 1.0f);
  if (d > 1.0f - 1e-6f) {
    return math::Quaternion::identity();
  }
  if (d < -1.0f + 1e-6f) {
    /* 180 degree rotation around an orthogonal axis. */
    float3 ortho = math::cross(float3(1.0f, 0.0f, 0.0f), from_u);
    if (math::length_squared(ortho) < 1e-6f) {
      ortho = math::cross(float3(0.0f, 1.0f, 0.0f), from_u);
    }
    ortho = math::normalize(ortho);
    return math::Quaternion(0.0f, ortho.x, ortho.y, ortho.z);
  }
  const float3 c = math::cross(from_u, to_u);
  const float s = std::sqrt((1.0f + d) * 2.0f);
  const float inv_s = 1.0f / s;
  return math::normalize(
      math::Quaternion(s * 0.5f, c.x * inv_s, c.y * inv_s, c.z * inv_s));
}

static math::Quaternion axis_angle_to_quat(const float3 &axis,
                                           const float angle) {
  const float len = math::length(axis);
  if (len < 1e-8f || std::abs(angle) < 1e-8f) {
    return math::Quaternion::identity();
  }
  const float3 n = axis / len;
  const float half = angle * 0.5f;
  const float s = std::sin(half);
  return math::Quaternion(std::cos(half), n.x * s, n.y * s, n.z * s);
}

static float3x3 build_basis_from_track_and_up(const float3 &track_dir,
                                              const float3 &up_hint,
                                              const ConstraintAxis track_axis,
                                              const ConstraintAxis3 up_axis) {
  const int t_idx = int(track_axis) % 3;
  const float t_sign = (int(track_axis) >= 3) ? -1.0f : 1.0f;
  int u_idx = int(up_axis);
  if (u_idx == t_idx) {
    u_idx = (t_idx + 1) % 3;
  }
  const int side_idx = 3 - t_idx - u_idx;

  const float3 t_vec = math::normalize(track_dir) * t_sign;
  float3 u_vec = up_hint - t_vec * math::dot(up_hint, t_vec);
  if (math::length_squared(u_vec) < 1e-8f) {
    float3 fallback = (std::abs(t_vec.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f)
                                                 : float3(1.0f, 0.0f, 0.0f);
    u_vec = fallback - t_vec * math::dot(fallback, t_vec);
  }
  u_vec = math::normalize(u_vec);

  float3 cols[3];
  cols[t_idx] = t_vec;
  cols[u_idx] = u_vec;
  /* Right-handed basis: det == +1. */
  const float3 cross_tu = math::cross(t_vec, u_vec);
  /* Check cyclic parity of (t_idx, u_idx, side_idx). */
  const bool even_perm = ((t_idx + 1) % 3 == u_idx);
  cols[side_idx] = even_perm ? cross_tu : -cross_tu;

  float3x3 mat;
  mat[0] = cols[0];
  mat[1] = cols[1];
  mat[2] = cols[2];
  return mat;
}

float4x4 compute_space_frame(const ConstraintSpace space, const float4x4 &rest,
                             const float4x4 &parent_world,
                             const float4x4 &parent_rest,
                             const float4x4 &custom_space,
                             const bool has_parent) {
  switch (space) {
  case ConstraintSpace::World:
    return float4x4::identity();
  case ConstraintSpace::Local:
    if (has_parent) {
      return parent_world * safe_invert(parent_rest) * rest;
    }
    return rest;
  case ConstraintSpace::LocalWithParent:
    return has_parent ? parent_world : float4x4::identity();
  case ConstraintSpace::Custom:
    return custom_space;
  }
  return float4x4::identity();
}

float4x4 blend_transforms(const float4x4 &a, const float4x4 &b,
                          const float influence) {
  const float t = std::clamp(influence, 0.0f, 1.0f);
  if (t <= 0.0f) {
    return a;
  }
  if (t >= 1.0f) {
    return b;
  }
  float3 loc_a, scale_a, loc_b, scale_b;
  math::Quaternion rot_a, rot_b;
  decompose_trs(a, loc_a, rot_a, scale_a);
  decompose_trs(b, loc_b, rot_b, scale_b);

  const float3 loc = math::interpolate(loc_a, loc_b, t);
  const math::Quaternion rot = math::interpolate(rot_a, rot_b, t);
  const float3 scale = math::interpolate(scale_a, scale_b, t);
  return compose_trs(loc, rot, scale);
}

float3 axis_to_vector(const ConstraintAxis axis) {
  switch (axis) {
  case ConstraintAxis::PosX:
    return float3(1.0f, 0.0f, 0.0f);
  case ConstraintAxis::PosY:
    return float3(0.0f, 1.0f, 0.0f);
  case ConstraintAxis::PosZ:
    return float3(0.0f, 0.0f, 1.0f);
  case ConstraintAxis::NegX:
    return float3(-1.0f, 0.0f, 0.0f);
  case ConstraintAxis::NegY:
    return float3(0.0f, -1.0f, 0.0f);
  case ConstraintAxis::NegZ:
    return float3(0.0f, 0.0f, -1.0f);
  }
  return float3(0.0f, 1.0f, 0.0f);
}

float3 axis3_to_vector(const ConstraintAxis3 axis) {
  switch (axis) {
  case ConstraintAxis3::X:
    return float3(1.0f, 0.0f, 0.0f);
  case ConstraintAxis3::Y:
    return float3(0.0f, 1.0f, 0.0f);
  case ConstraintAxis3::Z:
    return float3(0.0f, 0.0f, 1.0f);
  }
  return float3(0.0f, 0.0f, 1.0f);
}

static float4x4 owner_frame(const BoneEvalContext &owner,
                            const ConstraintSpace space) {
  return compute_space_frame(space, owner.owner_rest, owner.parent_world,
                             owner.parent_rest, owner.custom_space,
                             owner.has_parent);
}

static float4x4 target_frame(const TargetEvalContext &target,
                             const ConstraintSpace space) {
  return compute_space_frame(space, target.target_rest, target.parent_world,
                             target.parent_rest, target.custom_space,
                             target.has_parent);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Transform Constraints (10)
 * \{ */

float4x4 eval_copy_location(const BoneEvalContext &owner,
                            const TargetEvalContext &target,
                            const CopyLocationParams &params) {
  if (params.influence <= 0.0f) {
    return owner.owner_world;
  }

  const float4x4 o_frame = owner_frame(owner, params.owner_space);
  const float4x4 t_frame = target_frame(target, params.target_space);

  const float4x4 o_mat = safe_invert(o_frame) * owner.owner_world;
  const float4x4 t_mat = safe_invert(t_frame) * target.target_world;

  float3 o_loc, o_scale;
  math::Quaternion o_rot;
  decompose_trs(o_mat, o_loc, o_rot, o_scale);

  const float3 t_loc = t_mat.location();
  const bool use[3] = {params.use_x, params.use_y, params.use_z};
  const bool inv[3] = {params.invert_x, params.invert_y, params.invert_z};

  float3 new_loc = o_loc;
  for (int i = 0; i < 3; i++) {
    if (use[i]) {
      const float val = inv[i] ? -t_loc[i] : t_loc[i];
      new_loc[i] = params.use_offset ? (o_loc[i] + val) : val;
    }
  }

  const float4x4 result_world = o_frame * compose_trs(new_loc, o_rot, o_scale);
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

float4x4 eval_copy_rotation(const BoneEvalContext &owner,
                            const TargetEvalContext &target,
                            const CopyRotationParams &params) {
  if (params.influence <= 0.0f) {
    return owner.owner_world;
  }

  const float4x4 o_frame = owner_frame(owner, params.owner_space);
  const float4x4 t_frame = target_frame(target, params.target_space);

  const float4x4 o_mat = safe_invert(o_frame) * owner.owner_world;
  const float4x4 t_mat = safe_invert(t_frame) * target.target_world;

  float3 o_loc, o_scale, t_loc, t_scale;
  math::Quaternion o_rot, t_rot;
  decompose_trs(o_mat, o_loc, o_rot, o_scale);
  decompose_trs(t_mat, t_loc, t_rot, t_scale);

  const math::EulerOrder order = to_bli_euler_order(params.euler_order);
  const bool use[3] = {params.use_x, params.use_y, params.use_z};
  const bool inv[3] = {params.invert_x, params.invert_y, params.invert_z};

  math::Euler3 o_eul = math::to_euler(o_rot, order);
  math::Euler3 t_eul = math::to_euler(t_rot, order);

  math::Quaternion final_rot = o_rot;
  if (params.mix_mode == CopyRotationMixMode::Replace) {
    math::Euler3 res_eul = o_eul;
    for (int i = 0; i < 3; i++) {
      if (use[i]) {
        res_eul.xyz()[i] = inv[i] ? -t_eul.xyz()[i] : t_eul.xyz()[i];
      }
    }
    final_rot = math::to_quaternion(res_eul);
  } else if (params.mix_mode == CopyRotationMixMode::Add) {
    math::Euler3 res_eul = o_eul;
    for (int i = 0; i < 3; i++) {
      if (use[i]) {
        res_eul.xyz()[i] =
            o_eul.xyz()[i] + (inv[i] ? -t_eul.xyz()[i] : t_eul.xyz()[i]);
      }
    }
    final_rot = math::to_quaternion(res_eul);
  } else {
    /* Before / After: filter target Euler channels, convert to quaternion, and
     * multiply. */
    math::Euler3 filtered_t(order);
    for (int i = 0; i < 3; i++) {
      const float angle = float(t_eul.xyz()[i]);
      filtered_t.xyz()[i] =
          math::AngleRadian(use[i] ? (inv[i] ? -angle : angle) : 0.0f);
    }
    const math::Quaternion q_t = math::to_quaternion(filtered_t);
    if (params.mix_mode == CopyRotationMixMode::Before) {
      final_rot = o_rot * q_t;
    } else {
      final_rot = q_t * o_rot;
    }
  }

  const float4x4 result_world =
      o_frame * compose_trs(o_loc, final_rot, o_scale);
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

float4x4 eval_copy_scale(const BoneEvalContext &owner,
                         const TargetEvalContext &target,
                         const CopyScaleParams &params) {
  if (params.influence <= 0.0f) {
    return owner.owner_world;
  }

  const float4x4 o_frame = owner_frame(owner, params.owner_space);
  const float4x4 t_frame = target_frame(target, params.target_space);

  const float4x4 o_mat = safe_invert(o_frame) * owner.owner_world;
  const float4x4 t_mat = safe_invert(t_frame) * target.target_world;

  float3 o_loc, o_scale, t_loc, t_scale;
  math::Quaternion o_rot, t_rot;
  decompose_trs(o_mat, o_loc, o_rot, o_scale);
  decompose_trs(t_mat, t_loc, t_rot, t_scale);

  if (params.use_make_uniform) {
    const float vol = std::abs(t_scale.x * t_scale.y * t_scale.z);
    const float uniform_s = std::cbrt(vol);
    t_scale = float3(uniform_s);
  }

  const bool use[3] = {params.use_x, params.use_y, params.use_z};
  float3 new_scale = o_scale;
  for (int i = 0; i < 3; i++) {
    if (!use[i]) {
      continue;
    }
    const float sign = (t_scale[i] < 0.0f) ? -1.0f : 1.0f;
    const float powered =
        sign * std::pow(std::max(std::abs(t_scale[i]), 1e-8f), params.power);
    if (params.use_offset) {
      new_scale[i] = params.use_add ? (o_scale[i] + powered - 1.0f)
                                    : (o_scale[i] * powered);
    } else {
      new_scale[i] = powered;
    }
  }

  const float4x4 result_world = o_frame * compose_trs(o_loc, o_rot, new_scale);
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

float4x4 eval_copy_transforms(const BoneEvalContext &owner,
                              const TargetEvalContext &target,
                              const CopyTransformsParams &params) {
  if (params.influence <= 0.0f) {
    return owner.owner_world;
  }

  const float4x4 o_frame = owner_frame(owner, params.owner_space);
  const float4x4 t_frame = target_frame(target, params.target_space);

  const float4x4 o_mat = safe_invert(o_frame) * owner.owner_world;
  const float4x4 t_mat = safe_invert(t_frame) * target.target_world;

  float4x4 res_mat = t_mat;
  switch (params.mix_mode) {
  case CopyTransformsMixMode::Replace:
    res_mat = t_mat;
    break;
  case CopyTransformsMixMode::BeforeFull:
    res_mat = o_mat * t_mat;
    break;
  case CopyTransformsMixMode::AfterFull:
    res_mat = t_mat * o_mat;
    break;
  case CopyTransformsMixMode::BeforeSplit: {
    float3 ol, os, tl, ts;
    math::Quaternion oq, tq;
    decompose_trs(o_mat, ol, oq, os);
    decompose_trs(t_mat, tl, tq, ts);
    res_mat = compose_trs(ol + tl, oq * tq, os * ts);
    break;
  }
  case CopyTransformsMixMode::AfterSplit: {
    float3 ol, os, tl, ts;
    math::Quaternion oq, tq;
    decompose_trs(o_mat, ol, oq, os);
    decompose_trs(t_mat, tl, tq, ts);
    res_mat = compose_trs(ol + tl, tq * oq, os * ts);
    break;
  }
  }

  const float4x4 result_world = o_frame * res_mat;
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

float4x4 eval_limit_location(const BoneEvalContext &owner,
                             const LimitLocationParams &params) {
  if (params.influence <= 0.0f) {
    return owner.owner_world;
  }

  const float4x4 o_frame = owner_frame(owner, params.owner_space);
  const float4x4 o_mat = safe_invert(o_frame) * owner.owner_world;

  float3 loc, scale;
  math::Quaternion rot;
  decompose_trs(o_mat, loc, rot, scale);

  const bool use_min[3] = {params.use_min_x, params.use_min_y,
                           params.use_min_z};
  const bool use_max[3] = {params.use_max_x, params.use_max_y,
                           params.use_max_z};
  for (int i = 0; i < 3; i++) {
    if (use_min[i] && loc[i] < params.min_loc[i]) {
      loc[i] = params.min_loc[i];
    }
    if (use_max[i] && loc[i] > params.max_loc[i]) {
      loc[i] = params.max_loc[i];
    }
  }

  const float4x4 result_world = o_frame * compose_trs(loc, rot, scale);
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

float4x4 eval_limit_rotation(const BoneEvalContext &owner,
                             const LimitRotationParams &params) {
  if (params.influence <= 0.0f) {
    return owner.owner_world;
  }

  const float4x4 o_frame = owner_frame(owner, params.owner_space);
  const float4x4 o_mat = safe_invert(o_frame) * owner.owner_world;

  float3 loc, scale;
  math::Quaternion rot;
  decompose_trs(o_mat, loc, rot, scale);

  const math::EulerOrder order = to_bli_euler_order(params.euler_order);
  math::Euler3 eul = math::to_euler(rot, order);

  const bool use[3] = {params.use_limit_x, params.use_limit_y,
                       params.use_limit_z};
  for (int i = 0; i < 3; i++) {
    if (use[i]) {
      const float lo = std::min(params.min_rot[i], params.max_rot[i]);
      const float hi = std::max(params.min_rot[i], params.max_rot[i]);
      eul.xyz()[i] = math::AngleRadian(std::clamp(float(eul.xyz()[i]), lo, hi));
    }
  }

  const float4x4 result_world =
      o_frame * compose_trs(loc, math::to_quaternion(eul), scale);
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

float4x4 eval_limit_scale(const BoneEvalContext &owner,
                          const LimitScaleParams &params) {
  if (params.influence <= 0.0f) {
    return owner.owner_world;
  }

  const float4x4 o_frame = owner_frame(owner, params.owner_space);
  const float4x4 o_mat = safe_invert(o_frame) * owner.owner_world;

  float3 loc, scale;
  math::Quaternion rot;
  decompose_trs(o_mat, loc, rot, scale);

  const bool use_min[3] = {params.use_min_x, params.use_min_y,
                           params.use_min_z};
  const bool use_max[3] = {params.use_max_x, params.use_max_y,
                           params.use_max_z};
  for (int i = 0; i < 3; i++) {
    if (use_min[i] && scale[i] < params.min_scale[i]) {
      scale[i] = params.min_scale[i];
    }
    if (use_max[i] && scale[i] > params.max_scale[i]) {
      scale[i] = params.max_scale[i];
    }
  }

  const float4x4 result_world = o_frame * compose_trs(loc, rot, scale);
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

float4x4 eval_limit_distance(const BoneEvalContext &owner,
                             const TargetEvalContext &target,
                             const LimitDistanceParams &params) {
  if (params.influence <= 0.0f) {
    return owner.owner_world;
  }

  const float4x4 o_frame = owner_frame(owner, params.owner_space);
  const float4x4 t_frame = target_frame(target, params.target_space);

  const float4x4 o_mat = safe_invert(o_frame) * owner.owner_world;
  const float4x4 t_mat = safe_invert(t_frame) * target.target_world;

  float3 loc, scale;
  math::Quaternion rot;
  decompose_trs(o_mat, loc, rot, scale);

  const float3 t_loc = t_mat.location();
  const float3 diff = loc - t_loc;
  const float dist = math::length(diff);
  const float limit = std::max(params.distance, 0.0f);

  bool clamp = false;
  switch (params.clamp_mode) {
  case LimitDistanceMode::Inside:
    clamp = (dist > limit);
    break;
  case LimitDistanceMode::Outside:
    clamp = (dist < limit);
    break;
  case LimitDistanceMode::OnSurface:
    clamp = true;
    break;
  }

  if (clamp) {
    const float3 dir =
        (dist > 1e-8f) ? (diff / dist) : float3(0.0f, 1.0f, 0.0f);
    loc = t_loc + dir * limit;
  }

  const float4x4 result_world = o_frame * compose_trs(loc, rot, scale);
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

float4x4 eval_maintain_volume(const BoneEvalContext &owner,
                              const MaintainVolumeParams &params) {
  if (params.influence <= 0.0f) {
    return owner.owner_world;
  }

  const float4x4 o_frame = owner_frame(owner, params.owner_space);
  const float4x4 o_mat = safe_invert(o_frame) * owner.owner_world;

  float3 loc, scale;
  math::Quaternion rot;
  decompose_trs(o_mat, loc, rot, scale);

  const int free_idx = int(params.free_axis);
  const float free_s = std::max(std::abs(scale[free_idx]), 1e-6f);
  const float vol = std::max(params.volume, 1e-6f);
  const float inv_sqrt = std::sqrt(vol / free_s);

  float3 new_scale = scale;
  for (int i = 0; i < 3; i++) {
    if (i == free_idx) {
      continue;
    }
    switch (params.mode) {
    case MaintainVolumeMode::Strict:
      new_scale[i] = inv_sqrt;
      break;
    case MaintainVolumeMode::Uniform:
      new_scale[i] = scale[i] * inv_sqrt;
      break;
    case MaintainVolumeMode::SingleAxis:
      new_scale[i] = scale[i] * (vol / free_s);
      break;
    }
  }

  const float4x4 result_world = o_frame * compose_trs(loc, rot, new_scale);
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

float4x4 eval_transformation(const BoneEvalContext &owner,
                             const TargetEvalContext &target,
                             const TransformationParams &params) {
  if (params.influence <= 0.0f) {
    return owner.owner_world;
  }

  const float4x4 o_frame = owner_frame(owner, params.owner_space);
  const float4x4 t_frame = target_frame(target, params.target_space);

  const float4x4 o_mat = safe_invert(o_frame) * owner.owner_world;
  const float4x4 t_mat = safe_invert(t_frame) * target.target_world;

  float3 o_loc, o_scale, t_loc, t_scale;
  math::Quaternion o_rot, t_rot;
  decompose_trs(o_mat, o_loc, o_rot, o_scale);
  decompose_trs(t_mat, t_loc, t_rot, t_scale);

  float3 src_val(0.0f);
  switch (params.map_from) {
  case TransformChannel::Location:
    src_val = t_loc;
    break;
  case TransformChannel::Rotation: {
    const math::EulerXYZ e = math::to_euler(t_rot);
    src_val = float3(float(e.x()), float(e.y()), float(e.z()));
    break;
  }
  case TransformChannel::Scale:
    src_val = t_scale;
    break;
  }

  const int axis_map[3] = {
      std::clamp(params.map_to_x_from, 0, 2),
      std::clamp(params.map_to_y_from, 0, 2),
      std::clamp(params.map_to_z_from, 0, 2),
  };

  float3 mapped(0.0f);
  for (int i = 0; i < 3; i++) {
    const int src_i = axis_map[i];
    const float f_min = params.from_min[src_i];
    const float f_max = params.from_max[src_i];
    const float range = f_max - f_min;
    float fac =
        (std::abs(range) > 1e-8f) ? ((src_val[src_i] - f_min) / range) : 0.0f;
    if (!params.extrapolate) {
      fac = std::clamp(fac, 0.0f, 1.0f);
    }
    mapped[i] = math::interpolate(params.to_min[i], params.to_max[i], fac);
  }

  switch (params.map_to) {
  case TransformChannel::Location:
    if (params.mix_mode == TransformMixMode::Replace) {
      o_loc = mapped;
    } else if (params.mix_mode == TransformMixMode::Multiply) {
      o_loc = o_loc * mapped;
    } else {
      o_loc = o_loc + mapped;
    }
    break;
  case TransformChannel::Rotation: {
    const math::EulerXYZ cur = math::to_euler(o_rot);
    const float3 cur_v(float(cur.x()), float(cur.y()), float(cur.z()));
    float3 next_v = mapped;
    if (params.mix_mode == TransformMixMode::Add) {
      next_v = cur_v + mapped;
    } else if (params.mix_mode == TransformMixMode::Multiply) {
      next_v = cur_v * mapped;
    }
    o_rot = math::to_quaternion(math::EulerXYZ(next_v.x, next_v.y, next_v.z));
    break;
  }
  case TransformChannel::Scale:
    if (params.mix_mode == TransformMixMode::Replace) {
      o_scale = mapped;
    } else if (params.mix_mode == TransformMixMode::Add) {
      o_scale = o_scale + mapped;
    } else {
      o_scale = o_scale * mapped;
    }
    break;
  }

  const float4x4 result_world = o_frame * compose_trs(o_loc, o_rot, o_scale);
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Tracking Constraints (7)
 * \{ */

float4x4 eval_damped_track(const BoneEvalContext &owner,
                           const float3 &target_pos,
                           const DampedTrackParams &params) {
  if (params.influence <= 0.0f) {
    return owner.owner_world;
  }

  float3 loc, scale;
  math::Quaternion rot;
  decompose_trs(owner.owner_world, loc, rot, scale);

  const float3 to_target = target_pos - loc;
  if (math::length_squared(to_target) < 1e-10f) {
    return owner.owner_world;
  }

  const float3 target_dir = math::normalize(to_target);
  const float3 local_axis = axis_to_vector(params.track_axis);
  const float3 current_axis =
      math::normalize(math::transform_point(rot, local_axis));

  const math::Quaternion swing =
      rotation_between_unit_vectors(current_axis, target_dir);
  const math::Quaternion new_rot = math::normalize(swing * rot);
  const float4x4 result_world = compose_trs(loc, new_rot, scale);
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

float4x4 eval_locked_track(const BoneEvalContext &owner,
                           const float3 &target_pos,
                           const LockedTrackParams &params) {
  if (params.influence <= 0.0f) {
    return owner.owner_world;
  }

  const int track_idx = int(params.track_axis) % 3;
  const int lock_idx = int(params.lock_axis);
  if (track_idx == lock_idx) {
    return owner.owner_world;
  }

  float3 loc, scale;
  math::Quaternion rot;
  decompose_trs(owner.owner_world, loc, rot, scale);

  const float3 to_target = target_pos - loc;
  if (math::length_squared(to_target) < 1e-10f) {
    return owner.owner_world;
  }

  const float3 lock_world = math::normalize(
      math::transform_point(rot, axis3_to_vector(params.lock_axis)));
  const float3 track_world = math::normalize(
      math::transform_point(rot, axis_to_vector(params.track_axis)));

  /* Project target direction onto plane perpendicular to lock_world. */
  const float3 proj_target =
      to_target - lock_world * math::dot(to_target, lock_world);
  const float3 proj_track =
      track_world - lock_world * math::dot(track_world, lock_world);

  if (math::length_squared(proj_target) < 1e-10f ||
      math::length_squared(proj_track) < 1e-10f) {
    return owner.owner_world;
  }

  const float3 u_target = math::normalize(proj_target);
  const float3 u_track = math::normalize(proj_track);

  const float cos_a = std::clamp(math::dot(u_track, u_target), -1.0f, 1.0f);
  const float sin_a = math::dot(lock_world, math::cross(u_track, u_target));
  const float angle = std::atan2(sin_a, cos_a);

  const math::Quaternion delta = axis_angle_to_quat(lock_world, angle);
  const math::Quaternion new_rot = math::normalize(delta * rot);
  const float4x4 result_world = compose_trs(loc, new_rot, scale);
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

float4x4 eval_track_to(const BoneEvalContext &owner,
                       const float4x4 &target_world,
                       const TrackToParams &params) {
  if (params.influence <= 0.0f) {
    return owner.owner_world;
  }

  float3 loc, scale;
  math::Quaternion rot;
  decompose_trs(owner.owner_world, loc, rot, scale);

  const float3 target_pos = target_world.location();
  const float3 to_target = target_pos - loc;
  if (math::length_squared(to_target) < 1e-10f) {
    return owner.owner_world;
  }

  float3 up_hint(0.0f, 0.0f, 1.0f);
  if (params.use_target_z) {
    const float3 tz(target_world[2].x, target_world[2].y, target_world[2].z);
    if (math::length_squared(tz) > 1e-8f) {
      up_hint = math::normalize(tz);
    }
  }

  const float3x3 basis = build_basis_from_track_and_up(
      to_target, up_hint, params.track_axis, params.up_axis);
  const math::Quaternion new_rot = math::to_quaternion(basis);
  const float4x4 result_world = compose_trs(loc, new_rot, scale);
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

float4x4 eval_stretch_to(const BoneEvalContext &owner, const float3 &target_pos,
                         const StretchToParams &params) {
  if (params.influence <= 0.0f) {
    return owner.owner_world;
  }

  float3 loc, scale;
  math::Quaternion rot;
  decompose_trs(owner.owner_world, loc, rot, scale);

  const float3 to_target = target_pos - loc;
  const float dist = math::length(to_target);
  if (dist < 1e-8f) {
    return owner.owner_world;
  }

  float rest_len = params.rest_length;
  if (rest_len <= 1e-6f) {
    rest_len = bke::bone_length_from_transform(owner.owner_rest);
    if (rest_len <= 1e-6f) {
      rest_len = 1.0f;
    }
  }

  const float3 target_dir = to_target / dist;
  math::Quaternion new_rot = rot;

  if (params.rotation_mode == StretchRotationMode::Swing) {
    const float3 cur_y =
        math::normalize(math::transform_point(rot, float3(0.0f, 1.0f, 0.0f)));
    const math::Quaternion swing =
        rotation_between_unit_vectors(cur_y, target_dir);
    new_rot = math::normalize(swing * rot);
  } else {
    /* XZ rotation mode: keep X/Z as close to current Z up as possible. */
    const float3 cur_z =
        math::normalize(math::transform_point(rot, float3(0.0f, 0.0f, 1.0f)));
    const float3x3 basis = build_basis_from_track_and_up(
        target_dir, cur_z, ConstraintAxis::PosY, ConstraintAxis3::Z);
    new_rot = math::to_quaternion(basis);
  }

  const float stretch_ratio = dist / rest_len;
  float bulge_scale = 1.0f;
  if (params.volume_mode != StretchVolumeMode::None && stretch_ratio > 1e-6f) {
    float raw = std::pow(1.0f / stretch_ratio, 0.5f * params.bulge);
    if (params.volume_mode == StretchVolumeMode::X ||
        params.volume_mode == StretchVolumeMode::Z) {
      raw = std::pow(1.0f / stretch_ratio, params.bulge);
    }
    if (params.use_bulge_min) {
      raw = std::max(raw, params.bulge_min);
    }
    if (params.use_bulge_max) {
      raw = std::min(raw, params.bulge_max);
    }
    bulge_scale = raw;
  }

  float3 new_scale = scale;
  new_scale.y = scale.y * stretch_ratio;
  if (params.volume_mode == StretchVolumeMode::XZ) {
    new_scale.x = scale.x * bulge_scale;
    new_scale.z = scale.z * bulge_scale;
  } else if (params.volume_mode == StretchVolumeMode::X) {
    new_scale.x = scale.x * bulge_scale;
  } else if (params.volume_mode == StretchVolumeMode::Z) {
    new_scale.z = scale.z * bulge_scale;
  }

  const float4x4 result_world = compose_trs(loc, new_rot, new_scale);
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

/* Helper to sample evaluated curve at normalized factor t in [0, 1]. */
struct CurveSample {
  float3 position = float3(0.0f);
  float3 tangent = float3(0.0f, 1.0f, 0.0f);
  float3 normal = float3(0.0f, 0.0f, 1.0f);
  float radius = 1.0f;
  float total_length = 0.0f;
  bool valid = false;
};

static CurveSample sample_curve_by_factor(const bke::CurvesGeometry &curves,
                                          const int curve_index,
                                          const float factor) {
  CurveSample out;
  if (curves.curves_num() == 0) {
    return out;
  }
  const int c_idx = std::clamp(curve_index, 0, curves.curves_num() - 1);
  const IndexRange eval_range = curves.evaluated_points_by_curve()[c_idx];
  if (eval_range.is_empty()) {
    return out;
  }

  const Span<float3> positions = curves.evaluated_positions().slice(eval_range);
  const Span<float3> tangents = curves.evaluated_tangents().slice(eval_range);
  const Span<float3> normals = curves.evaluated_normals().slice(eval_range);
  const bool cyclic = curves.cyclic()[c_idx];

  if (positions.size() == 1) {
    out.position = positions[0];
    out.tangent = tangents.is_empty() ? float3(0.0f, 1.0f, 0.0f) : tangents[0];
    out.normal = normals.is_empty() ? float3(0.0f, 0.0f, 1.0f) : normals[0];
    out.total_length = 0.0f;
    out.valid = true;
    return out;
  }

  const Span<float> all_evaluated_lengths = curves.evaluated_lengths();
  const Span<float> acc_lengths = bke::curves::evaluated_lengths_for_curve(
      all_evaluated_lengths, curves.evaluated_points_by_curve(), c_idx, cyclic);
  const float total_len = acc_lengths.is_empty() ? 0.0f : acc_lengths.last();
  out.total_length = total_len;

  float t = factor;
  if (cyclic) {
    t = t - std::floor(t);
  } else {
    t = std::clamp(t, 0.0f, 1.0f);
  }

  if (total_len <= 1e-8f) {
    out.position = positions[0];
    out.tangent = tangents[0];
    out.normal = normals[0];
    out.valid = true;
    return out;
  }

  int seg_idx = 0;
  float seg_fac = 0.0f;
  length_parameterize::sample_at_length(acc_lengths, t * total_len, seg_idx,
                                        seg_fac);

  const int i0 = seg_idx;
  const int i1 = (seg_idx + 1) % int(positions.size());

  out.position = math::interpolate(positions[i0], positions[i1], seg_fac);
  out.tangent =
      math::normalize(math::interpolate(tangents[i0], tangents[i1], seg_fac));
  out.normal =
      math::normalize(math::interpolate(normals[i0], normals[i1], seg_fac));
  out.valid = true;
  return out;
}

float4x4 eval_clamp_to(const BoneEvalContext &owner,
                       const bke::CurvesGeometry &curves, const int curve_index,
                       const ClampToParams &params) {
  if (params.influence <= 0.0f || curves.curves_num() == 0) {
    return owner.owner_world;
  }

  const int c_idx = std::clamp(curve_index, 0, curves.curves_num() - 1);
  const IndexRange eval_range = curves.evaluated_points_by_curve()[c_idx];
  if (eval_range.is_empty()) {
    return owner.owner_world;
  }
  const Span<float3> pts = curves.evaluated_positions().slice(eval_range);

  float3 loc, scale;
  math::Quaternion rot;
  decompose_trs(owner.owner_world, loc, rot, scale);

  if (pts.size() == 1) {
    const float4x4 res = compose_trs(pts[0], rot, scale);
    return blend_transforms(owner.owner_world, res, params.influence);
  }

  /* Compute bounding box of curve to support Auto / X / Y / Z main axis
   * projection. */
  float3 bmin = pts[0];
  float3 bmax = pts[0];
  for (const float3 &p : pts) {
    bmin = math::min(bmin, p);
    bmax = math::max(bmax, p);
  }
  const float3 extent = bmax - bmin;

  int axis = 0;
  switch (params.main_axis) {
  case ClampToAxis::Auto:
    if (extent.x >= extent.y && extent.x >= extent.z) {
      axis = 0;
    } else if (extent.y >= extent.z) {
      axis = 1;
    } else {
      axis = 2;
    }
    break;
  case ClampToAxis::X:
    axis = 0;
    break;
  case ClampToAxis::Y:
    axis = 1;
    break;
  case ClampToAxis::Z:
    axis = 2;
    break;
  }

  float3 target_pos = pts[0];
  if (extent[axis] > 1e-6f) {
    float fac = (loc[axis] - bmin[axis]) / extent[axis];
    if (params.cyclic) {
      fac = fac - std::floor(fac);
    } else {
      fac = std::clamp(fac, 0.0f, 1.0f);
    }
    const CurveSample s = sample_curve_by_factor(curves, c_idx, fac);
    if (s.valid) {
      target_pos = s.position;
    }
  } else {
    /* Fallback: closest point on polyline. */
    float best_dist_sq = std::numeric_limits<float>::max();
    for (int i = 0; i < int(pts.size()) - 1; i++) {
      const float3 a = pts[i];
      const float3 b = pts[i + 1];
      const float3 ab = b - a;
      const float len_sq = math::length_squared(ab);
      const float t =
          (len_sq > 1e-10f)
              ? std::clamp(math::dot(loc - a, ab) / len_sq, 0.0f, 1.0f)
              : 0.0f;
      const float3 p = a + ab * t;
      const float d_sq = math::length_squared(loc - p);
      if (d_sq < best_dist_sq) {
        best_dist_sq = d_sq;
        target_pos = p;
      }
    }
  }

  const float4x4 result_world = compose_trs(target_pos, rot, scale);
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

void eval_inverse_kinematics_chain(MutableSpan<float4x4> chain_world,
                                   const Span<float4x4> chain_rest,
                                   const float4x4 &target_world,
                                   const InverseKinematicsParams &params) {
  const int n = int(chain_world.size());
  if (n == 0 || params.influence <= 0.0f) {
    return;
  }

  const float position_weight = math::clamp(params.weight_position, 0.0f, 1.0f);
  const float rotation_weight =
      params.use_rotation ? math::clamp(params.weight_rotation, 0.0f, 1.0f)
                          : 0.0f;
  if (position_weight == 0.0f && rotation_weight == 0.0f) {
    return;
  }

  Array<IK_Segment *> segments(n);
  Array<float3x3> local_rotations(n);
  Array<float3> scales(n);
  Array<float3> offsets(n);
  Array<float> lengths(n);
  const float3 root = chain_world.first().location();
  float3x3 parent_rotation = float3x3::identity();
  float3x3 parent_rest = float3x3::identity();

  for (const int i : IndexRange(n)) {
    float3 location;
    math::Quaternion rotation;
    decompose_trs(chain_world[i], location, rotation, scales[i]);
    const float3x3 world_rotation = math::from_rotation<float3x3>(rotation);
    const float3x3 rest = math::from_rotation<float3x3>(math::to_quaternion(
        math::normalize(math::orthogonalize(chain_rest[i], math::Axis::Y))));
    float3x3 rest_basis = math::transpose(parent_rest) * rest;
    local_rotations[i] = math::transpose(parent_rotation) * world_rotation;
    float3x3 basis = math::transpose(rest_basis) * local_rotations[i];

    offsets[i] = i == 0 ? float3(0.0f)
                        : math::transpose(parent_rotation) *
                              (location - chain_world[i - 1].location() -
                               chain_world[i - 1].y_axis());
    lengths[i] = i == n - 1 && !params.use_tail
                     ? 0.0f
                     : bke::bone_length_from_transform(chain_world[i]);

    int flags = IK_XDOF | IK_YDOF | IK_ZDOF;
    const bool stretch =
        params.use_stretch && params.stretch_factor > 0.0f && lengths[i] > 0.0f;
    if (stretch) {
      flags |= IK_TRANS_YDOF;
    }
    IK_Segment *segment = segments[i] = IK_CreateSegment(flags);
    IK_SetParent(segment, i > 0 ? segments[i - 1] : nullptr);
    IK_SetTransform(segment, offsets[i], rest_basis.ptr(), basis.ptr(),
                    lengths[i]);
    if (params.use_limits) {
      for (int axis = 0; axis < 3; axis++) {
        IK_SetLimit(segment, IK_SegmentAxis(axis),
                    std::min(params.limit_min[axis], params.limit_max[axis]),
                    std::max(params.limit_min[axis], params.limit_max[axis]));
      }
    }
    if (stretch) {
      const float factor = math::clamp(params.stretch_factor, 0.0f, 1.0f);
      IK_SetStiffness(segment, IK_TRANS_Y, 1.0f - factor * factor);
      IK_SetLimit(segment, IK_TRANS_Y, lengths[i], IK_STRETCH_STIFF_MAX);
    }

    parent_rotation = world_rotation;
    parent_rest = rest;
  }

  IK_Solver *solver = IK_CreateSolver(segments.first());
  if (position_weight > 0.0f) {
    float3 goal = target_world.location() - root;
    if (params.use_pole && n > 1) {
      float3 pole = params.pole_target - root;
      IK_SolverSetPoleVectorConstraint(solver, segments.last(), goal, pole,
                                       params.pole_angle, 0);
    }
    IK_SolverAddGoal(solver, segments.last(), goal, position_weight);
  }
  if (rotation_weight > 0.0f) {
    float3x3 goal = math::from_rotation<float3x3>(math::to_quaternion(
        math::normalize(math::orthogonalize(target_world, math::Axis::Y))));
    IK_SolverAddGoalOrientation(solver, segments.last(), goal.ptr(),
                                rotation_weight);
  }
  IK_Solve(solver, params.tolerance, std::max(params.iterations, 1));
  IK_FreeSolver(solver);

  float3 tail = root;
  parent_rotation = float3x3::identity();
  for (const int i : IndexRange(n)) {
    float3x3 change;
    IK_GetBasisChange(segments[i], change.ptr());
    float3 translation;
    IK_GetTranslationChange(segments[i], translation);
    IK_FreeSegment(segments[i]);

    const float3 location = tail + parent_rotation * offsets[i];
    const float3x3 rotation = parent_rotation * local_rotations[i] * change;
    float3 scale = scales[i];
    if (lengths[i] > 1e-6f) {
      scale.y = std::copysign(lengths[i] + translation.y, scale.y);
    }
    const float4x4 solved =
        compose_trs(location, math::to_quaternion(rotation), scale);
    if (std::isfinite(math::length_squared(location)) &&
        std::isfinite(math::length_squared(scale)) &&
        std::isfinite(math::length_squared(rotation[1]))) {
      chain_world[i] =
          blend_transforms(chain_world[i], solved, params.influence);
    }
    tail = location + rotation[1] * (lengths[i] + translation.y);
    parent_rotation = rotation;
  }
}

void eval_spline_ik_chain(MutableSpan<float4x4> chain_world,
                          const Span<float4x4> chain_rest,
                          const bke::CurvesGeometry &curves,
                          const int curve_index, const SplineIKParams &params) {
  const int n = int(chain_world.size());
  if (n == 0 || params.influence <= 0.0f || curves.curves_num() == 0) {
    return;
  }

  Array<float4x4> orig_world(n);
  Array<float> rest_lens(n);
  float total_rest_len = 0.0f;
  for (int i = 0; i < n; i++) {
    orig_world[i] = chain_world[i];
    const float len =
        std::max(bke::bone_length_from_transform(chain_rest[i]), 1e-4f);
    rest_lens[i] = len;
    total_rest_len += len;
  }

  const CurveSample start_sample =
      sample_curve_by_factor(curves, curve_index, 0.0f);
  if (!start_sample.valid) {
    return;
  }
  const float curve_len = std::max(start_sample.total_length, 1e-6f);
  const float3 chain_offset =
      params.chain_offset ? (orig_world[0].location() - start_sample.position)
                          : float3(0.0f);

  float accum_len = 0.0f;
  for (int i = 0; i < n; i++) {
    float t0 = 0.0f;
    float t1 = 1.0f;

    if (params.even_divisions) {
      t0 = float(i) / float(n);
      t1 = float(i + 1) / float(n);
    } else if (params.y_scale_mode == SplineIKYScaleMode::FitCurve) {
      t0 = accum_len / std::max(total_rest_len, 1e-6f);
      t1 = (accum_len + rest_lens[i]) / std::max(total_rest_len, 1e-6f);
    } else {
      t0 = accum_len / curve_len;
      t1 = (accum_len + rest_lens[i]) / curve_len;
    }
    accum_len += rest_lens[i];

    const CurveSample s0 =
        sample_curve_by_factor(curves, curve_index, std::clamp(t0, 0.0f, 1.0f));
    const CurveSample s1 =
        sample_curve_by_factor(curves, curve_index, std::clamp(t1, 0.0f, 1.0f));

    const float3 head = s0.position + chain_offset;
    const float3 tail = s1.position + chain_offset;
    const float3 seg = tail - head;
    const float seg_len = math::length(seg);
    const float3 dir = (seg_len > 1e-6f) ? (seg / seg_len) : s0.tangent;

    float3 orig_loc, orig_scale;
    math::Quaternion orig_rot;
    decompose_trs(orig_world[i], orig_loc, orig_rot, orig_scale);

    const float3x3 basis = build_basis_from_track_and_up(
        dir, s0.normal, ConstraintAxis::PosY, ConstraintAxis3::Z);
    const math::Quaternion new_rot = math::to_quaternion(basis);

    float3 new_scale = orig_scale;
    const float y_ratio =
        (rest_lens[i] > 1e-6f) ? (seg_len / rest_lens[i]) : 1.0f;
    if (params.y_scale_mode == SplineIKYScaleMode::FitCurve) {
      new_scale.y = orig_scale.y * y_ratio;
    } else if (params.y_scale_mode == SplineIKYScaleMode::None) {
      new_scale.y = 1.0f;
    }

    float xz_mult = 1.0f;
    switch (params.xz_scale_mode) {
    case SplineIKXZScaleMode::None:
      xz_mult = 1.0f;
      break;
    case SplineIKXZScaleMode::BoneOriginal:
      xz_mult = 1.0f;
      break;
    case SplineIKXZScaleMode::InverseScale:
      xz_mult = (y_ratio > 1e-6f) ? (1.0f / y_ratio) : 1.0f;
      break;
    case SplineIKXZScaleMode::VolumePreserve: {
      float raw = (y_ratio > 1e-6f)
                      ? std::pow(1.0f / y_ratio, 0.5f * params.bulge)
                      : 1.0f;
      if (params.use_bulge_min) {
        raw = std::max(raw, params.bulge_min);
      }
      if (params.use_bulge_max) {
        raw = std::min(raw, params.bulge_max);
      }
      xz_mult = raw;
      break;
    }
    }
    new_scale.x = orig_scale.x * xz_mult;
    new_scale.z = orig_scale.z * xz_mult;

    const float4x4 solved = compose_trs(head, new_rot, new_scale);
    chain_world[i] = blend_transforms(orig_world[i], solved, params.influence);
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Relationship Constraints (6)
 * \{ */

float4x4 eval_child_of(const BoneEvalContext &owner,
                       const float4x4 &target_world,
                       const ChildOfParams &params) {
  if (params.influence <= 0.0f) {
    return owner.owner_world;
  }

  float3 t_loc, t_scale;
  math::Quaternion t_rot;
  decompose_trs(target_world, t_loc, t_rot, t_scale);

  if (!params.use_loc_x) {
    t_loc.x = 0.0f;
  }
  if (!params.use_loc_y) {
    t_loc.y = 0.0f;
  }
  if (!params.use_loc_z) {
    t_loc.z = 0.0f;
  }

  if (!(params.use_rot_x && params.use_rot_y && params.use_rot_z)) {
    math::EulerXYZ e = math::to_euler(t_rot);
    const float rx = params.use_rot_x ? float(e.x()) : 0.0f;
    const float ry = params.use_rot_y ? float(e.y()) : 0.0f;
    const float rz = params.use_rot_z ? float(e.z()) : 0.0f;
    t_rot = math::to_quaternion(math::EulerXYZ(rx, ry, rz));
  }

  if (!params.use_scale_x) {
    t_scale.x = 1.0f;
  }
  if (!params.use_scale_y) {
    t_scale.y = 1.0f;
  }
  if (!params.use_scale_z) {
    t_scale.z = 1.0f;
  }

  const float4x4 filtered_parent = compose_trs(t_loc, t_rot, t_scale);
  const float4x4 result_world =
      filtered_parent * params.inverse_matrix * owner.owner_world;
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

float4x4 eval_floor(const BoneEvalContext &owner,
                    const TargetEvalContext &target,
                    const FloorParams &params) {
  if (params.influence <= 0.0f) {
    return owner.owner_world;
  }

  const float4x4 o_frame = owner_frame(owner, params.owner_space);
  const float4x4 t_frame = target_frame(target, params.target_space);

  const float4x4 o_mat = safe_invert(o_frame) * owner.owner_world;
  const float4x4 t_mat = safe_invert(t_frame) * target.target_world;

  float3 o_loc, o_scale;
  math::Quaternion o_rot;
  decompose_trs(o_mat, o_loc, o_rot, o_scale);

  const float3 t_loc = t_mat.location();
  float3 normal = axis_to_vector(params.floor_location);
  if (params.use_rotation) {
    float3 tl, ts;
    math::Quaternion tq;
    decompose_trs(t_mat, tl, tq, ts);
    normal = math::normalize(math::transform_point(tq, normal));
  }

  /* Plane: dot(p - t_loc, normal) >= params.offset */
  const float signed_dist = math::dot(o_loc - t_loc, normal);
  if (signed_dist < params.offset) {
    o_loc += normal * (params.offset - signed_dist);
  }

  const float4x4 result_world = o_frame * compose_trs(o_loc, o_rot, o_scale);
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

float4x4 eval_follow_path(const BoneEvalContext &owner,
                          const bke::CurvesGeometry &curves,
                          const int curve_index,
                          const FollowPathParams &params) {
  if (params.influence <= 0.0f || curves.curves_num() == 0) {
    return owner.owner_world;
  }

  const CurveSample sample =
      sample_curve_by_factor(curves, curve_index, params.offset_factor);
  if (!sample.valid) {
    return owner.owner_world;
  }

  float3 loc, scale;
  math::Quaternion rot;
  decompose_trs(owner.owner_world, loc, rot, scale);

  math::Quaternion new_rot = rot;
  if (params.follow_curve) {
    const float3x3 basis = build_basis_from_track_and_up(
        sample.tangent, sample.normal, params.forward_axis, params.up_axis);
    new_rot = math::to_quaternion(basis);
  }

  float3 new_scale = scale;
  if (params.use_curve_radius) {
    new_scale *= sample.radius;
  }

  const float4x4 result_world =
      compose_trs(sample.position, new_rot, new_scale);
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

float4x4 eval_pivot(const BoneEvalContext &owner, const float4x4 &target_world,
                    const PivotParams &params) {
  if (params.influence <= 0.0f) {
    return owner.owner_world;
  }

  float3 o_loc, o_scale;
  math::Quaternion o_rot;
  decompose_trs(owner.owner_world, o_loc, o_rot, o_scale);

  /* Check rotation range condition against owner's local pose rotation. */
  bool active = true;
  if (params.rotation_range != PivotRotationRange::Always) {
    const float4x4 local_frame = owner_frame(owner, ConstraintSpace::Local);
    const float4x4 local_mat = safe_invert(local_frame) * owner.owner_world;
    const math::EulerXYZ eul = math::to_euler(local_mat);
    switch (params.rotation_range) {
    case PivotRotationRange::NegX:
      active = (float(eul.x()) < 0.0f);
      break;
    case PivotRotationRange::NegY:
      active = (float(eul.y()) < 0.0f);
      break;
    case PivotRotationRange::NegZ:
      active = (float(eul.z()) < 0.0f);
      break;
    case PivotRotationRange::PosX:
      active = (float(eul.x()) > 0.0f);
      break;
    case PivotRotationRange::PosY:
      active = (float(eul.y()) > 0.0f);
      break;
    case PivotRotationRange::PosZ:
      active = (float(eul.z()) > 0.0f);
      break;
    case PivotRotationRange::Always:
      break;
    }
  }

  if (!active) {
    return owner.owner_world;
  }

  const float3 pivot_world =
      params.use_relative_location
          ? math::transform_point(target_world, params.offset)
          : (target_world.location() + params.offset);

  /* Rotate owner's location around pivot_world by owner's rotation delta
   * relative to rest. */
  const math::Quaternion rest_q = math::to_quaternion(owner.owner_rest);
  const math::Quaternion delta_q =
      math::normalize(o_rot * math::invert(rest_q));
  const float3 rotated_loc =
      pivot_world + math::transform_point(delta_q, o_loc - pivot_world);

  const float4x4 result_world = compose_trs(rotated_loc, o_rot, o_scale);
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

float4x4 eval_shrinkwrap(const BoneEvalContext &owner, const Mesh &target_mesh,
                         const ShrinkwrapParams &params) {
  if (params.influence <= 0.0f || target_mesh.verts_num == 0) {
    return owner.owner_world;
  }

  float3 loc, scale;
  math::Quaternion rot;
  decompose_trs(owner.owner_world, loc, rot, scale);

  const int type = int(params.shrinkwrap_type);
  const int mode = int(params.wrap_mode);
  const bool align = params.align_axis != ShrinkwrapAlignAxis::None;
  ShrinkwrapTreeData tree;
  if (!BKE_shrinkwrap_init_tree(&tree, const_cast<Mesh *>(&target_mesh), type,
                                mode, align)) {
    return owner.owner_world;
  }

  BVHTreeNearest nearest{};
  nearest.index = -1;
  if (type == MOD_SHRINKWRAP_PROJECT) {
    float3 direction = axis_to_vector(params.project_axis);
    if (params.project_axis_space == ConstraintSpace::Local) {
      direction = math::transform_point(rot, direction);
    }
    BVHTreeRayHit hit{};
    hit.index = -1;
    hit.dist = params.project_limit > 0.0f ? params.project_limit
                                           : BVH_RAYCAST_DIST_MAX;
    if (BKE_shrinkwrap_project_normal(0, loc, direction, nullptr, &tree,
                                      &hit)) {
      nearest.index = hit.index;
      copy_v3_v3(nearest.co, hit.co);
      copy_v3_v3(nearest.no, hit.no);
    }
  } else {
    nearest.dist_sq = std::numeric_limits<float>::max();
    BKE_shrinkwrap_find_nearest_surface(&tree, &nearest, loc, type);
  }

  if (nearest.index < 0) {
    BKE_shrinkwrap_free_tree(&tree);
    return owner.owner_world;
  }

  float3 final_loc = loc;
  float3 hit_normal(0.0f);
  if (type == MOD_SHRINKWRAP_NEAREST_VERTEX) {
    const float3 to_target = float3(nearest.co) - loc;
    const float distance = math::length(to_target);
    if (distance > 1e-8f) {
      final_loc = loc + to_target * ((distance - params.distance) / distance);
    }
    if (align) {
      hit_normal = target_mesh.vert_normals()[nearest.index];
    }
  } else {
    BKE_shrinkwrap_snap_point_to_surface(&tree, nullptr, mode, nearest.index,
                                         nearest.co, nearest.no,
                                         params.distance, loc, final_loc);
    if (align) {
      BKE_shrinkwrap_compute_smooth_normal(&tree, nullptr, nearest.index,
                                           nearest.co, nearest.no, hit_normal);
    }
  }
  BKE_shrinkwrap_free_tree(&tree);

  math::Quaternion final_rot = rot;
  if (align && math::length_squared(hit_normal) > 1e-10f) {
    const int axis = int(params.align_axis) - 1;
    const ConstraintAxis align_ax = ConstraintAxis(axis);
    const float3 local_ax = axis_to_vector(align_ax);
    const float3 cur_ax = math::normalize(math::transform_point(rot, local_ax));
    const math::Quaternion swing =
        rotation_between_unit_vectors(cur_ax, math::normalize(hit_normal));
    final_rot = math::normalize(swing * rot);
  }

  const float4x4 result_world = compose_trs(final_loc, final_rot, scale);
  return blend_transforms(owner.owner_world, result_world, params.influence);
}

/** \} */

} // namespace blender::geometry::armature_constraints
