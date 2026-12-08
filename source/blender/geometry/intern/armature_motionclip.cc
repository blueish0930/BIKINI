/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "GEO_armature_motionclip.hh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

#include "BLI_listbase.hh"
#include "BLI_map.hh"
#include "BLI_string.hh"
#include "BLI_math_axis_angle.hh"
#include "BLI_math_base.hh"
#include "BLI_math_euler.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector.hh"

#include "BKE_action.hh"
#include "BKE_armature.hh"
#include "BKE_armature_geometry.hh"
#include "BKE_attribute.hh"
#include "BKE_curves.hh"
#include "BKE_fcurve.hh"
#include "BKE_pointcloud.hh"

#include "DNA_action_types.h"
#include "DNA_anim_types.h"
#include "DNA_armature_types.h"
#include "DNA_curve_types.h"
#include "DNA_object_types.h"
#include "DNA_pointcloud_types.h"

namespace blender::geometry::motionclip {

namespace {

constexpr float kFrameEps = 1e-4f;
constexpr int kMaxSampleFrames = 10000;

float4x4 safe_invert(const float4x4 &m)
{
  bool ok = false;
  const float4x4 inv = math::invert(m, ok);
  return ok ? inv : float4x4::identity();
}

void decompose_trs(const float4x4 &m,
                   float3 &r_loc,
                   math::Quaternion &r_rot,
                   float3 &r_scale)
{
  math::to_loc_rot_scale_safe<true>(m, r_loc, r_rot, r_scale);
  r_rot = math::normalize(r_rot);
}

float4x4 compose_trs(const float3 &loc, const math::Quaternion &rot, const float3 &scale)
{
  return math::from_loc_rot_scale<float4x4>(loc, math::normalize(rot), scale);
}

math::Quaternion quat_from_z_yaw(const float yaw)
{
  const float half = yaw * 0.5f;
  return math::Quaternion(std::cos(half), 0.0f, 0.0f, std::sin(half));
}

/**
 * Extract world-Z twist angle (in radians) from a relative quaternion `q_rel = rot * inv(rot_0)`.
 */
float extract_z_yaw_from_delta_quat(const math::Quaternion &q_rel)
{
  const float norm = std::hypot(q_rel.w, q_rel.z);
  if (norm < 1e-8f) {
    return 0.0f;
  }
  const float w = q_rel.w / norm;
  const float z = q_rel.z / norm;
  return 2.0f * std::atan2(z, w);
}

int find_primary_root_bone(const bke::ArmatureGeometry &armature, const StringRef root_bone_name)
{
  const int bones_num = armature.bones_num();
  if (bones_num <= 0) {
    return -1;
  }
  if (!root_bone_name.is_empty()) {
    const int idx = armature.find_bone_index(root_bone_name);
    return (idx >= 0 && idx < bones_num) ? idx : -1;
  }
  const Span<int> parents = armature.parent_indices();
  for (int i = 0; i < bones_num; i++) {
    if (parents[i] < 0 || parents[i] >= bones_num || parents[i] == i) {
      return i;
    }
  }
  return 0;
}

/**
 * Compute parent-relative local transforms from world transforms.
 */
void world_to_local_transforms(const bke::ArmatureGeometry &armature,
                               const Span<float4x4> world,
                               MutableSpan<float4x4> r_local)
{
  const int bones_num = armature.bones_num();
  const Span<int> parents = armature.parent_indices();
  Array<float4x4> inv_world(bones_num);
  for (int i = 0; i < bones_num; i++) {
    inv_world[i] = safe_invert(world[i]);
  }
  for (int i = 0; i < bones_num; i++) {
    const int p = parents[i];
    if (p >= 0 && p < bones_num && p != i) {
      r_local[i] = inv_world[p] * world[i];
    }
    else {
      r_local[i] = world[i];
    }
  }
}

/**
 * Reconstruct world transforms from parent-relative local transforms in topological order.
 */
void local_to_world_transforms(const bke::ArmatureGeometry &armature,
                               const Span<float4x4> local,
                               MutableSpan<float4x4> r_world)
{
  const int bones_num = armature.bones_num();
  const Span<int> parents = armature.parent_indices();
  const Span<int> topo = armature.topological_order();
  for (const int i : topo) {
    const int p = parents[i];
    if (p >= 0 && p < bones_num && p != i) {
      r_world[i] = r_world[p] * local[i];
    }
    else {
      r_world[i] = local[i];
    }
  }
}

/**
 * Interpolate two full-skeleton world-space poses in parent-relative local space and reconstruct
 * via topological FK (eliminates chord-shortening / bone stretching during large rotations).
 */
void interpolate_poses_local_fk(const bke::ArmatureGeometry &armature,
                                const Span<float4x4> pose_a,
                                const Span<float4x4> pose_b,
                                const float t,
                                MutableSpan<float4x4> r_world)
{
  if (t <= 0.0f) {
    r_world.copy_from(pose_a);
    return;
  }
  if (t >= 1.0f) {
    r_world.copy_from(pose_b);
    return;
  }
  const int bones_num = armature.bones_num();
  Array<float4x4> loc_a(bones_num);
  Array<float4x4> loc_b(bones_num);
  Array<float4x4> loc_out(bones_num);
  world_to_local_transforms(armature, pose_a, loc_a.as_mutable_span());
  world_to_local_transforms(armature, pose_b, loc_b.as_mutable_span());
  for (int i = 0; i < bones_num; i++) {
    loc_out[i] = interpolate_transform(loc_a[i], loc_b[i], t);
  }
  local_to_world_transforms(armature, loc_out.as_span(), r_world);
}

/**
 * Evaluate `clip` at an exact (already clamped/wrapped) frame timestamp `eval_frame` using
 * parent-relative local FK interpolation.
 */
void evaluate_clip_pose_at_frame(const bke::ArmatureGeometry &armature,
                                 const MotionClipData &clip,
                                 const float eval_frame,
                                 MutableSpan<float4x4> r_transforms)
{
  const int bones_num = clip.bones_num;
  BLI_assert(int(r_transforms.size()) == bones_num);

  if (clip.frames.is_empty() || bones_num <= 0) {
    return;
  }
  if (clip.frames.size() == 1 || eval_frame <= clip.frames.first().frame) {
    r_transforms.copy_from(clip.frames.first().world_transforms);
    return;
  }
  if (eval_frame >= clip.frames.last().frame) {
    r_transforms.copy_from(clip.frames.last().world_transforms);
    return;
  }

  const auto it = std::lower_bound(
      clip.frames.begin(),
      clip.frames.end(),
      eval_frame,
      [](const MotionClipFrame &f, const float target) { return f.frame < target; });

  if (it == clip.frames.begin()) {
    r_transforms.copy_from(it->world_transforms);
    return;
  }
  if (it == clip.frames.end()) {
    r_transforms.copy_from(clip.frames.last().world_transforms);
    return;
  }

  const MotionClipFrame &f1 = *it;
  const MotionClipFrame &f0 = *(it - 1);
  const float span = f1.frame - f0.frame;
  if (span <= 1e-8f) {
    r_transforms.copy_from(f0.world_transforms);
    return;
  }
  const float t = std::clamp((eval_frame - f0.frame) / span, 0.0f, 1.0f);
  interpolate_poses_local_fk(
      armature, f0.world_transforms.as_span(), f1.world_transforms.as_span(), t, r_transforms);
}

/**
 * Build a GeometrySet combining a cloned `armature` (with optional preview pose) and `clip`'s
 * poly `Curves` (one trail spline per bone ordered by frame, no color).
 */
bke::GeometrySet build_motionclip_geometry(const bke::ArmatureGeometry &ref_armature,
                                           const MotionClipData &clip,
                                           const Span<float4x4> preview_pose = {})
{
  bke::GeometrySet out;
  auto arm = std::make_unique<bke::ArmatureGeometry>(ref_armature);
  if (!preview_pose.is_empty() && int(preview_pose.size()) == arm->bones_num()) {
    arm->world_transforms_for_write().copy_from(preview_pose);
  }
  else if (!clip.frames.is_empty() &&
           int(clip.frames.first().world_transforms.size()) == arm->bones_num())
  {
    arm->world_transforms_for_write().copy_from(clip.frames.first().world_transforms);
  }
  out.replace_armature(arm.release());
  if (Curves *curves = write_motionclip_to_curves(clip)) {
    out.replace_curves(curves);
  }
  return out;
}

float4x4 power_matrix(const float4x4 &m, const int exponent)
{
  if (exponent == 0) {
    return float4x4::identity();
  }
  float4x4 base = (exponent > 0) ? m : safe_invert(m);
  int exp = std::abs(exponent);
  float4x4 result = float4x4::identity();
  while (exp > 0) {
    if ((exp & 1) != 0) {
      result = base * result;
    }
    base = base * base;
    exp >>= 1;
  }
  return result;
}

float4x4 compute_cycle_step_matrix(const bke::ArmatureGeometry &armature,
                                   const MotionClipData &clip,
                                   const StringRef root_bone_name)
{
  const int root_idx = find_primary_root_bone(armature, root_bone_name);
  if (root_idx < 0 || clip.frames.size() < 2) {
    return float4x4::identity();
  }
  const float4x4 &m_start = clip.frames.first().world_transforms[root_idx];
  const float4x4 &m_end = clip.frames.last().world_transforms[root_idx];

  float3 loc_start, scale_start, loc_end, scale_end;
  math::Quaternion rot_start, rot_end;
  decompose_trs(m_start, loc_start, rot_start, scale_start);
  decompose_trs(m_end, loc_end, rot_end, scale_end);

  const math::Quaternion q_rel = math::normalize(rot_end * math::invert_normalized(rot_start));
  const float delta_yaw = extract_z_yaw_from_delta_quat(q_rel);

  /* Rigid per-cycle step: T(loc_end) * Rz(delta_yaw) * T(-loc_start). */
  return math::from_location<float4x4>(loc_end) *
         compose_trs(float3(0.0f), quat_from_z_yaw(delta_yaw), float3(1.0f)) *
         math::from_location<float4x4>(-loc_start);
}

void append_unique_sorted_frames(Vector<float> &r_frames, const Span<float> extra)
{
  for (const float f : extra) {
    r_frames.append(f);
  }
  std::sort(r_frames.begin(), r_frames.end());
  Vector<float> dedup;
  dedup.reserve(r_frames.size());
  for (const float f : r_frames) {
    if (dedup.is_empty() || std::abs(f - dedup.last()) > kFrameEps) {
      dedup.append(f);
    }
  }
  r_frames = std::move(dedup);
}

/**
 * Evaluate `clip` at `raw_frame` with `cycle_mode` and optional `LoopOffset` root accumulation.
 */
void evaluate_clip_with_cycle(const bke::ArmatureGeometry &armature,
                              const MotionClipData &clip,
                              const float raw_frame,
                              const MotionClipCycleMode cycle_mode,
                              const StringRef root_bone_name,
                              MutableSpan<float4x4> r_worlds)
{
  const float f_start = clip.frames.first().frame;
  const float f_end = clip.frames.last().frame;
  const float duration = f_end - f_start;

  float eval_frame = raw_frame;
  int cycle_count = 0;

  if (clip.frames.size() <= 1 || duration <= 1e-6f) {
    eval_frame = f_start;
  }
  else {
    switch (cycle_mode) {
      case MotionClipCycleMode::Clamp: {
        eval_frame = std::clamp(raw_frame, f_start, f_end);
        break;
      }
      case MotionClipCycleMode::Loop: {
        const float rel = raw_frame - f_start;
        const float cycles = std::floor(rel / duration);
        eval_frame = f_start + (rel - cycles * duration);
        break;
      }
      case MotionClipCycleMode::PingPong: {
        const float rel = raw_frame - f_start;
        const float period = 2.0f * duration;
        const float m = rel - std::floor(rel / period) * period;
        eval_frame = (m <= duration) ? (f_start + m) : (f_end - (m - duration));
        break;
      }
      case MotionClipCycleMode::LoopOffset: {
        const float rel = raw_frame - f_start;
        const float cycles = std::floor(rel / duration);
        cycle_count = int(cycles);
        eval_frame = f_start + (rel - cycles * duration);
        break;
      }
    }
  }

  evaluate_clip_pose_at_frame(armature, clip, eval_frame, r_worlds);

  if (cycle_mode == MotionClipCycleMode::LoopOffset && cycle_count != 0) {
    const float4x4 step_mat = compute_cycle_step_matrix(armature, clip, root_bone_name);
    const float4x4 accum = power_matrix(step_mat, cycle_count);
    for (int b = 0; b < int(r_worlds.size()); b++) {
      r_worlds[b] = accum * r_worlds[b];
    }
  }
}

/**
 * Helper to collect all FCurves belonging to an Object's assigned Action (supports Blender 5.4
 * layered/slotted Actions and legacy Actions).
 */
void collect_action_fcurves(const Object &object, Vector<const FCurve *> &r_fcurves)
{
  const AnimData *adt = object.adt;
  if (adt == nullptr || adt->action == nullptr) {
    return;
  }
  const bAction *action = adt->action;

  /* Modern slotted/layered Action path. */
  if (action->strip_keyframe_data_array != nullptr && action->strip_keyframe_data_array_num > 0) {
    const int32_t slot_handle = adt->slot_handle;
    for (int s = 0; s < action->strip_keyframe_data_array_num; s++) {
      const ActionStripKeyframeData *kdata = action->strip_keyframe_data_array[s];
      if (kdata == nullptr || kdata->channelbag_array == nullptr) {
        continue;
      }
      for (int c = 0; c < kdata->channelbag_array_num; c++) {
        const ActionChannelbag *bag = kdata->channelbag_array[c];
        if (bag == nullptr || bag->fcurve_array == nullptr) {
          continue;
        }
        if (slot_handle != 0 && bag->slot_handle != slot_handle) {
          continue;
        }
        for (int f = 0; f < bag->fcurve_array_num; f++) {
          if (bag->fcurve_array[f] != nullptr) {
            r_fcurves.append(bag->fcurve_array[f]);
          }
        }
      }
    }
    /* If slot_handle didn't match any bag, fall back to the first channelbag if there is one. */
    if (r_fcurves.is_empty()) {
      for (int s = 0; s < action->strip_keyframe_data_array_num; s++) {
        const ActionStripKeyframeData *kdata = action->strip_keyframe_data_array[s];
        if (kdata == nullptr || kdata->channelbag_array == nullptr ||
            kdata->channelbag_array_num <= 0)
        {
          continue;
        }
        const ActionChannelbag *bag = kdata->channelbag_array[0];
        if (bag != nullptr && bag->fcurve_array != nullptr) {
          for (int f = 0; f < bag->fcurve_array_num; f++) {
            if (bag->fcurve_array[f] != nullptr) {
              r_fcurves.append(bag->fcurve_array[f]);
            }
          }
        }
      }
    }
  }

  /* Legacy FCurves fallback. */
  if (r_fcurves.is_empty()) {
    for (const FCurve &fcu : action->curves) {
      r_fcurves.append(&fcu);
    }
  }
}

struct BoneFCurveChannels {
  const FCurve *loc[3] = {nullptr, nullptr, nullptr};
  const FCurve *quat[4] = {nullptr, nullptr, nullptr, nullptr};
  const FCurve *euler[3] = {nullptr, nullptr, nullptr};
  const FCurve *axis_angle[4] = {nullptr, nullptr, nullptr, nullptr};
  const FCurve *scale[3] = {nullptr, nullptr, nullptr};
};

bool parse_pose_bone_rna_path(const char *rna_path,
                              std::string &r_bone_name,
                              StringRef &r_prop_name)
{
  if (rna_path == nullptr) {
    return false;
  }
  const StringRef path(rna_path);
  constexpr StringRef prefix = "pose.bones[\"";
  if (!path.startswith(prefix)) {
    return false;
  }
  const int64_t rest_start = prefix.size();
  const int64_t close_quote = path.find("\"].", rest_start);
  if (close_quote == StringRef::not_found) {
    return false;
  }
  r_bone_name = path.substr(rest_start, close_quote - rest_start);
  r_prop_name = path.drop_prefix(close_quote + 3);
  return true;
}

float4x4 pose_channel_matrix_from_trs(const float3 &loc,
                                      const short rotmode,
                                      const float quat_wxyz[4],
                                      const float euler_xyz[3],
                                      const float axis_angle_wxyz[4],
                                      const float3 &scale)
{
  float3x3 rot_mat3 = float3x3::identity();
  if (rotmode == ROT_MODE_QUAT) {
    float q[4] = {quat_wxyz[0], quat_wxyz[1], quat_wxyz[2], quat_wxyz[3]};
    normalize_qt(q);
    quat_to_mat3(rot_mat3.ptr(), q);
  }
  else if (rotmode == ROT_MODE_AXISANGLE) {
    float axis[3] = {axis_angle_wxyz[1], axis_angle_wxyz[2], axis_angle_wxyz[3]};
    if (normalize_v3(axis) < 1e-6f) {
      axis[1] = 1.0f;
    }
    axis_angle_to_mat3(rot_mat3.ptr(), axis, axis_angle_wxyz[0]);
  }
  else {
    eulO_to_mat3(rot_mat3.ptr(), euler_xyz, rotmode);
  }

  float4x4 mat = float4x4(rot_mat3);
  mat[0] *= scale.x;
  mat[1] *= scale.y;
  mat[2] *= scale.z;
  mat.location() = loc;
  return mat;
}

struct ArmatureBoneInfo {
  const Bone *bone = nullptr;
  const bPoseChannel *pchan = nullptr;
  int parent_idx = -1;
};

void collect_armature_bones_recursive(const ListBaseT<Bone> &bonebase,
                                      const int parent_idx,
                                      const bPose *pose,
                                      Vector<ArmatureBoneInfo> &r_infos)
{
  for (const Bone &bone : bonebase) {
    const int idx = int(r_infos.size());
    const bPoseChannel *pchan = pose ? BKE_pose_channel_find_name(pose, bone.name) : nullptr;
    r_infos.append({&bone, pchan, parent_idx});
    collect_armature_bones_recursive(bone.childbase, idx, pose, r_infos);
  }
}

}  // namespace

/* -------------------------------------------------------------------- */
/** \name Transform Interpolation & Blending
 * \{ */

float4x4 interpolate_transform(const float4x4 &a, const float4x4 &b, const float t)
{
  if (t <= 0.0f) {
    return a;
  }
  if (t >= 1.0f) {
    return b;
  }
  float3 loc_a, scale_a;
  math::Quaternion rot_a;
  decompose_trs(a, loc_a, rot_a, scale_a);

  float3 loc_b, scale_b;
  math::Quaternion rot_b;
  decompose_trs(b, loc_b, rot_b, scale_b);

  const float3 loc = math::interpolate(loc_a, loc_b, t);
  const math::Quaternion rot = math::interpolate(rot_a, rot_b, t);
  const float3 scale = math::interpolate(scale_a, scale_b, t);
  return compose_trs(loc, rot, scale);
}

float4x4 additive_blend_transform(const float4x4 &base,
                                  const float4x4 &add_pose,
                                  const float4x4 &add_ref,
                                  const float factor)
{
  if (std::abs(factor) < 1e-8f) {
    return base;
  }
  float3 base_loc, base_scale;
  math::Quaternion base_rot;
  decompose_trs(base, base_loc, base_rot, base_scale);

  float3 pose_loc, pose_scale;
  math::Quaternion pose_rot;
  decompose_trs(add_pose, pose_loc, pose_rot, pose_scale);

  float3 ref_loc, ref_scale;
  math::Quaternion ref_rot;
  decompose_trs(add_ref, ref_loc, ref_rot, ref_scale);

  const float3 delta_loc = pose_loc - ref_loc;
  const math::Quaternion delta_rot = math::normalize(pose_rot * math::invert_normalized(ref_rot));
  const float3 scale_ratio(
      (std::abs(ref_scale.x) > 1e-6f) ? (pose_scale.x / ref_scale.x) : 1.0f,
      (std::abs(ref_scale.y) > 1e-6f) ? (pose_scale.y / ref_scale.y) : 1.0f,
      (std::abs(ref_scale.z) > 1e-6f) ? (pose_scale.z / ref_scale.z) : 1.0f);

  const float3 out_loc = base_loc + delta_loc * factor;
  const math::Quaternion scaled_delta_rot = math::interpolate(
      math::Quaternion::identity(), delta_rot, factor);
  const math::Quaternion out_rot = math::normalize(scaled_delta_rot * base_rot);
  const float3 out_scale = base_scale * math::interpolate(float3(1.0f), scale_ratio, factor);
  return compose_trs(out_loc, out_rot, out_scale);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name MotionClip Curves Serialization (with Legacy PointCloud Fallback)
 * \{ */

static bool read_motionclip_from_curves(const bke::ArmatureGeometry &armature,
                                        const Curves &curves_id,
                                        MotionClipData &r_clip)
{
  const bke::CurvesGeometry &curves = curves_id.geometry.wrap();
  const int n_curves = curves.curves_num();
  const int n_pts = curves.points_num();
  if (n_curves <= 0 || n_pts <= 0) {
    return false;
  }

  const bke::AttributeAccessor attrs = curves.attributes();
  const VArray<float> frames_attr = *attrs.lookup<float>(attr_clip_frame, bke::AttrDomain::Point);
  const VArray<float4x4> xform_attr = *attrs.lookup<float4x4>(attr_clip_transform,
                                                              bke::AttrDomain::Point);
  if (!frames_attr || !xform_attr) {
    return false;
  }

  const bke::AttributeReader<int> bone_idx_curve = attrs.lookup<int>(attr_clip_bone_index,
                                                                     bke::AttrDomain::Curve);
  const bke::AttributeReader<int> bone_idx_point =
      bone_idx_curve ? bke::AttributeReader<int>{} :
                       attrs.lookup<int>(attr_clip_bone_index, bke::AttrDomain::Point);

  float fps = 24.0f;
  if (const bke::AttributeReader<float> fps_curve = attrs.lookup<float>(attr_clip_fps,
                                                                        bke::AttrDomain::Curve))
  {
    const float v = fps_curve.varray[0];
    if (std::isfinite(v) && v > 1e-4f) {
      fps = v;
    }
  }
  else if (const bke::AttributeReader<float> fps_pt = attrs.lookup<float>(attr_clip_fps,
                                                                          bke::AttrDomain::Point))
  {
    const float v = fps_pt.varray[0];
    if (std::isfinite(v) && v > 1e-4f) {
      fps = v;
    }
  }

  const int bones_num = armature.bones_num();
  const OffsetIndices points_by_curve = curves.points_by_curve();

  struct RawSample {
    float frame;
    int bone_idx;
    int order;
    float4x4 xform;
  };
  Vector<RawSample> samples;
  samples.reserve(n_pts);

  for (const int c : IndexRange(n_curves)) {
    const IndexRange pts = points_by_curve[c];
    const int curve_bone_idx = bone_idx_curve ? bone_idx_curve.varray[c] : c;
    for (const int p : pts) {
      const int b = bone_idx_point ? bone_idx_point.varray[p] : curve_bone_idx;
      if (b < 0 || b >= bones_num) {
        continue;
      }
      samples.append({frames_attr[p], b, p, xform_attr[p]});
    }
  }
  if (samples.is_empty()) {
    return false;
  }

  std::sort(samples.begin(), samples.end(), [](const RawSample &a, const RawSample &b) {
    if (std::abs(a.frame - b.frame) > kFrameEps) {
      return a.frame < b.frame;
    }
    if (a.bone_idx != b.bone_idx) {
      return a.bone_idx < b.bone_idx;
    }
    return a.order < b.order;
  });

  r_clip.fps = fps;
  r_clip.bones_num = bones_num;

  const Span<float4x4> fallback_rest = armature.rest_transforms();
  int i = 0;
  while (i < int(samples.size())) {
    const float cur_frame = samples[i].frame;
    MotionClipFrame frame_data;
    frame_data.frame = cur_frame;
    frame_data.world_transforms = Array<float4x4>(fallback_rest);
    while (i < int(samples.size()) && std::abs(samples[i].frame - cur_frame) <= kFrameEps) {
      frame_data.world_transforms[samples[i].bone_idx] = samples[i].xform;
      i++;
    }
    r_clip.frames.append(std::move(frame_data));
  }

  return !r_clip.is_empty();
}

static bool read_motionclip_from_pointcloud_legacy(const bke::ArmatureGeometry &armature,
                                                   const PointCloud &pc,
                                                   MotionClipData &r_clip)
{
  if (pc.totpoint <= 0) {
    return false;
  }
  const bke::AttributeAccessor attributes = pc.attributes();
  const VArray<float> frames_attr = *attributes.lookup<float>(attr_clip_frame,
                                                              bke::AttrDomain::Point);
  const VArray<int> bone_idx_attr = *attributes.lookup<int>(attr_clip_bone_index,
                                                            bke::AttrDomain::Point);
  const VArray<float4x4> xform_attr = *attributes.lookup<float4x4>(attr_clip_transform,
                                                                   bke::AttrDomain::Point);
  if (!frames_attr || !bone_idx_attr || !xform_attr) {
    return false;
  }

  float fps = 24.0f;
  if (const VArray<float> fps_attr = *attributes.lookup<float>(attr_clip_fps,
                                                               bke::AttrDomain::Point))
  {
    const float v = fps_attr[0];
    if (std::isfinite(v) && v > 1e-4f) {
      fps = v;
    }
  }

  const int bones_num = armature.bones_num();
  const int n_pts = pc.totpoint;

  struct RawSample {
    float frame;
    int bone_idx;
    int order;
    float4x4 xform;
  };
  Vector<RawSample> samples;
  samples.reserve(n_pts);
  for (int p = 0; p < n_pts; p++) {
    const int b = bone_idx_attr[p];
    if (b < 0 || b >= bones_num) {
      continue;
    }
    samples.append({frames_attr[p], b, p, xform_attr[p]});
  }
  if (samples.is_empty()) {
    return false;
  }

  std::sort(samples.begin(), samples.end(), [](const RawSample &a, const RawSample &b) {
    if (std::abs(a.frame - b.frame) > kFrameEps) {
      return a.frame < b.frame;
    }
    if (a.bone_idx != b.bone_idx) {
      return a.bone_idx < b.bone_idx;
    }
    return a.order < b.order;
  });

  r_clip.fps = fps;
  r_clip.bones_num = bones_num;

  const Span<float4x4> fallback_rest = armature.rest_transforms();
  int i = 0;
  while (i < int(samples.size())) {
    const float cur_frame = samples[i].frame;
    MotionClipFrame frame_data;
    frame_data.frame = cur_frame;
    frame_data.world_transforms = Array<float4x4>(fallback_rest);
    while (i < int(samples.size()) && std::abs(samples[i].frame - cur_frame) <= kFrameEps) {
      frame_data.world_transforms[samples[i].bone_idx] = samples[i].xform;
      i++;
    }
    r_clip.frames.append(std::move(frame_data));
  }

  return !r_clip.is_empty();
}

bool read_motionclip_from_geometry(const bke::GeometrySet &geometry, MotionClipData &r_clip)
{
  r_clip = {};
  const bke::ArmatureGeometry *armature = geometry.get_armature();
  if (armature == nullptr || armature->bones_num() <= 0) {
    return false;
  }
  if (const Curves *curves = geometry.get_curves()) {
    if (read_motionclip_from_curves(*armature, *curves, r_clip)) {
      return true;
    }
  }
  if (const PointCloud *pc = geometry.get_pointcloud()) {
    return read_motionclip_from_pointcloud_legacy(*armature, *pc, r_clip);
  }
  return false;
}

Curves *write_motionclip_to_curves(const MotionClipData &clip)
{
  if (clip.is_empty()) {
    return nullptr;
  }
  const int n_frames = int(clip.frames.size());
  const int n_bones = clip.bones_num;
  const int total_points = n_bones * n_frames;

  Curves *curves_id = bke::curves_new_nomain(total_points, n_bones);
  bke::CurvesGeometry &curves = curves_id->geometry.wrap();
  curves.fill_curve_types(CURVE_TYPE_POLY);

  MutableSpan<int> offsets = curves.offsets_for_write();
  for (int b = 0; b <= n_bones; b++) {
    offsets[b] = b * n_frames;
  }

  MutableSpan<float3> positions = curves.positions_for_write();
  bke::MutableAttributeAccessor attributes = curves.attributes_for_write();

  bke::SpanAttributeWriter<float> frame_writer = attributes.lookup_or_add_for_write_span<float>(
      attr_clip_frame, bke::AttrDomain::Point);
  bke::SpanAttributeWriter<float4x4> xform_writer =
      attributes.lookup_or_add_for_write_span<float4x4>(attr_clip_transform,
                                                        bke::AttrDomain::Point);
  bke::SpanAttributeWriter<int> bone_idx_writer = attributes.lookup_or_add_for_write_span<int>(
      attr_clip_bone_index, bke::AttrDomain::Curve);
  bke::SpanAttributeWriter<float> fps_writer = attributes.lookup_or_add_for_write_span<float>(
      attr_clip_fps, bke::AttrDomain::Curve);

  /* One curve per bone: points are ordered chronologically by ascending `clip_frame`. */
  for (int b = 0; b < n_bones; b++) {
    bone_idx_writer.span[b] = b;
    fps_writer.span[b] = clip.fps;
    const int base = b * n_frames;
    for (int f = 0; f < n_frames; f++) {
      const MotionClipFrame &cf = clip.frames[f];
      const float4x4 &m = cf.world_transforms[b];
      const int p = base + f;
      positions[p] = m.location();
      frame_writer.span[p] = cf.frame;
      xform_writer.span[p] = m;
    }
  }

  frame_writer.finish();
  xform_writer.finish();
  bone_idx_writer.finish();
  fps_writer.finish();

  return curves_id;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name MotionClip Create (Direct Multi-Frame Action Bake)
 * \{ */

bke::GeometrySet create_motionclip_from_object(const Object &object,
                                               const float start_frame,
                                               const float end_frame,
                                               const float frame_step,
                                               const float fps)
{
  if (object.type != OB_ARMATURE || object.data == nullptr) {
    return {};
  }
  std::unique_ptr<bke::ArmatureGeometry> ref_arm = bke::ArmatureGeometry::from_armature_object(
      object);
  if (!ref_arm || ref_arm->bones_num() <= 0) {
    return {};
  }

  const bArmature *arm_dna = id_cast<const bArmature *>(object.data);
  Vector<ArmatureBoneInfo> bone_infos;
  bone_infos.reserve(ref_arm->bones_num());
  collect_armature_bones_recursive(arm_dna->bonebase, -1, object.pose, bone_infos);

  const int bones_num = int(bone_infos.size());
  if (bones_num != ref_arm->bones_num()) {
    return bke::GeometrySet::from_armature(std::move(ref_arm));
  }

  /* Collect FCurves from assigned Action (if any). */
  Vector<const FCurve *> all_fcurves;
  collect_action_fcurves(object, all_fcurves);

  Array<BoneFCurveChannels> bone_fcurves(bones_num);
  for (const FCurve *fcu : all_fcurves) {
    std::string bname;
    StringRef prop;
    if (!parse_pose_bone_rna_path(fcu->rna_path().c_str(), bname, prop)) {
      continue;
    }
    const int idx = ref_arm->find_bone_index(bname);
    if (idx < 0 || idx >= bones_num) {
      continue;
    }
    const int ai = fcu->array_index;
    BoneFCurveChannels &ch = bone_fcurves[idx];
    if (prop == "location" && ai >= 0 && ai < 3) {
      ch.loc[ai] = fcu;
    }
    else if (prop == "rotation_quaternion" && ai >= 0 && ai < 4) {
      ch.quat[ai] = fcu;
    }
    else if (prop == "rotation_euler" && ai >= 0 && ai < 3) {
      ch.euler[ai] = fcu;
    }
    else if (prop == "rotation_axis_angle" && ai >= 0 && ai < 4) {
      ch.axis_angle[ai] = fcu;
    }
    else if (prop == "scale" && ai >= 0 && ai < 3) {
      ch.scale[ai] = fcu;
    }
  }

  /* Precompute rest arm_mat and parent-relative rest offsets for exact Blender pose FK. */
  Array<float4x4> rest_arm_mats(bones_num);
  Array<float4x4> rest_local_mats(bones_num);
  Array<float> bone_lengths(bones_num);
  for (int i = 0; i < bones_num; i++) {
    rest_arm_mats[i] = float4x4(bone_infos[i].bone->arm_mat);
    bone_lengths[i] = std::max(bone_infos[i].bone->length, 1e-5f);
  }
  for (int i = 0; i < bones_num; i++) {
    const int p = bone_infos[i].parent_idx;
    if (p >= 0 && p < bones_num) {
      rest_local_mats[i] = safe_invert(rest_arm_mats[p]) * rest_arm_mats[i];
    }
    else {
      rest_local_mats[i] = rest_arm_mats[i];
    }
  }

  const float safe_step = std::max(frame_step, 0.05f);
  const float safe_fps = (std::isfinite(fps) && fps > 1e-4f) ? fps : 24.0f;
  const float f_lo = std::min(start_frame, end_frame);
  const float f_hi = std::max(start_frame, end_frame);

  Vector<float> sample_frames;
  if (f_hi - f_lo <= kFrameEps) {
    sample_frames.append(f_lo);
  }
  else {
    for (int k = 0; k < kMaxSampleFrames; k++) {
      const float f = f_lo + float(k) * safe_step;
      if (f > f_hi + kFrameEps) {
        break;
      }
      sample_frames.append(std::min(f, f_hi));
    }
    if (sample_frames.is_empty() || std::abs(sample_frames.last() - f_hi) > kFrameEps) {
      if (int(sample_frames.size()) < kMaxSampleFrames) {
        sample_frames.append(f_hi);
      }
    }
  }

  MotionClipData clip;
  clip.fps = safe_fps;
  clip.bones_num = bones_num;
  clip.frames.reserve(sample_frames.size());

  const bool has_action_fcurves = !all_fcurves.is_empty();
  Array<float4x4> pose_mats(bones_num);

  for (const float f : sample_frames) {
    MotionClipFrame cf;
    cf.frame = f;
    cf.world_transforms = Array<float4x4>(bones_num);

    if (!has_action_fcurves) {
      cf.world_transforms.as_mutable_span().copy_from(ref_arm->world_transforms());
      clip.frames.append(std::move(cf));
      continue;
    }

    for (int i = 0; i < bones_num; i++) {
      const ArmatureBoneInfo &info = bone_infos[i];
      const bPoseChannel *pchan = info.pchan;
      const BoneFCurveChannels &ch = bone_fcurves[i];

      float3 loc = pchan ? float3(pchan->loc) : float3(0.0f);
      float quat[4] = {1.0f, 0.0f, 0.0f, 0.0f};
      float euler[3] = {0.0f, 0.0f, 0.0f};
      float axis_angle[4] = {0.0f, 0.0f, 1.0f, 0.0f};
      float3 scale = pchan ? float3(pchan->scale) : float3(1.0f);
      const short rotmode = pchan ? pchan->rotmode : ROT_MODE_QUAT;

      if (pchan != nullptr) {
        std::memcpy(quat, pchan->quat, sizeof(quat));
        std::memcpy(euler, pchan->eul, sizeof(euler));
        axis_angle[0] = pchan->rotAngle;
        axis_angle[1] = pchan->rotAxis[0];
        axis_angle[2] = pchan->rotAxis[1];
        axis_angle[3] = pchan->rotAxis[2];
      }

      for (int k = 0; k < 3; k++) {
        if (ch.loc[k] != nullptr) {
          loc[k] = evaluate_fcurve(ch.loc[k], f);
        }
        if (ch.euler[k] != nullptr) {
          euler[k] = evaluate_fcurve(ch.euler[k], f);
        }
        if (ch.scale[k] != nullptr) {
          scale[k] = evaluate_fcurve(ch.scale[k], f);
        }
      }
      for (int k = 0; k < 4; k++) {
        if (ch.quat[k] != nullptr) {
          quat[k] = evaluate_fcurve(ch.quat[k], f);
        }
        if (ch.axis_angle[k] != nullptr) {
          axis_angle[k] = evaluate_fcurve(ch.axis_angle[k], f);
        }
      }

      const float4x4 chan_mat = pose_channel_matrix_from_trs(
          loc, rotmode, quat, euler, axis_angle, scale);

      const int p = info.parent_idx;
      if (p >= 0 && p < bones_num) {
        pose_mats[i] = pose_mats[p] * rest_local_mats[i] * chan_mat;
      }
      else {
        pose_mats[i] = rest_local_mats[i] * chan_mat;
      }

      const float4x4 len_scale = math::from_scale<float4x4>(float3(bone_lengths[i]));
      cf.world_transforms[i] = pose_mats[i] * len_scale;
    }

    clip.frames.append(std::move(cf));
  }

  return build_motionclip_geometry(*ref_arm, clip, clip.frames.first().world_transforms);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name MotionClip Pack
 * \{ */

bke::GeometrySet pack_motionclip_frame(const bke::GeometrySet &existing_clip_geo,
                                       const bke::GeometrySet &armature_geo,
                                       const float frame,
                                       const float fps,
                                       const bool reset)
{
  const bke::ArmatureGeometry *in_arm = armature_geo.get_armature();
  if (in_arm == nullptr || in_arm->bones_num() <= 0) {
    return reset ? bke::GeometrySet{} : existing_clip_geo;
  }

  const float safe_fps = (std::isfinite(fps) && fps > 1e-4f) ? fps : 24.0f;
  const bke::ArmatureGeometry *ref_arm = in_arm;

  MotionClipData clip;
  const bool has_existing = !reset && read_motionclip_from_geometry(existing_clip_geo, clip);
  if (has_existing) {
    ref_arm = existing_clip_geo.get_armature();
    clip.fps = safe_fps;
  }
  else {
    clip.fps = safe_fps;
    clip.bones_num = ref_arm->bones_num();
    clip.frames.clear();
  }

  /* Build the new frame's bone transforms, matching by name if `in_arm` differs from `ref_arm`. */
  const int ref_bones_num = ref_arm->bones_num();
  MotionClipFrame new_frame;
  new_frame.frame = frame;
  new_frame.world_transforms = Array<float4x4>(ref_arm->rest_transforms());

  if (in_arm == ref_arm) {
    new_frame.world_transforms.as_mutable_span().copy_from(in_arm->world_transforms());
  }
  else {
    const Span<float4x4> in_worlds = in_arm->world_transforms();
    for (int b = 0; b < ref_bones_num; b++) {
      const int src_idx = in_arm->find_bone_index(ref_arm->bone_name(b));
      if (src_idx >= 0 && src_idx < in_arm->bones_num()) {
        new_frame.world_transforms[b] = in_worlds[src_idx];
      }
    }
  }

  /* Insert or replace frame in sorted order. */
  const auto it = std::lower_bound(
      clip.frames.begin(),
      clip.frames.end(),
      frame - kFrameEps,
      [](const MotionClipFrame &f, const float target) { return f.frame < target; });

  if (it != clip.frames.end() && std::abs(it->frame - frame) <= kFrameEps) {
    *it = std::move(new_frame);
  }
  else {
    const int64_t insert_idx = it - clip.frames.begin();
    clip.frames.insert(insert_idx, std::move(new_frame));
  }

  return build_motionclip_geometry(
      *ref_arm, clip, in_arm == ref_arm ? in_arm->world_transforms() : Span<float4x4>{});
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name MotionClip Evaluate
 * \{ */

bke::GeometrySet evaluate_motionclip(const bke::GeometrySet &clip_geo,
                                     const float frame,
                                     const float speed,
                                     const float offset,
                                     const MotionClipCycleMode cycle_mode,
                                     const StringRef root_bone_name)
{
  const bke::ArmatureGeometry *ref_arm = clip_geo.get_armature();
  if (ref_arm == nullptr) {
    return {};
  }

  auto out_arm = std::make_unique<bke::ArmatureGeometry>(*ref_arm);

  MotionClipData clip;
  if (!read_motionclip_from_geometry(clip_geo, clip)) {
    return bke::GeometrySet::from_armature(std::move(out_arm));
  }

  const float raw_frame = frame * speed + offset;
  MutableSpan<float4x4> out_worlds = out_arm->world_transforms_for_write();
  evaluate_clip_with_cycle(*out_arm, clip, raw_frame, cycle_mode, root_bone_name, out_worlds);

  return bke::GeometrySet::from_armature(std::move(out_arm));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name MotionClip Blend & Sequence (Local-Space FK + Sequence Root Alignment)
 * \{ */

bke::GeometrySet blend_motionclips(const bke::GeometrySet &clip_a_geo,
                                   const bke::GeometrySet &clip_b_geo,
                                   const MotionClipBlendMode mode,
                                   const float factor,
                                   const float transition_frames,
                                   const Span<bool> bone_selection,
                                   const bool align_root,
                                   const StringRef root_bone_name)
{
  const bke::ArmatureGeometry *arm_a = clip_a_geo.get_armature();
  const bke::ArmatureGeometry *arm_b = clip_b_geo.get_armature();

  MotionClipData clip_a, clip_b;
  const bool valid_a = read_motionclip_from_geometry(clip_a_geo, clip_a);
  const bool valid_b = read_motionclip_from_geometry(clip_b_geo, clip_b);

  if (!valid_a && !valid_b) {
    return clip_a_geo.has_armature() ? clip_a_geo : clip_b_geo;
  }
  if (!valid_a) {
    return clip_b_geo;
  }
  if (!valid_b) {
    return clip_a_geo;
  }

  const int bones_a = arm_a->bones_num();
  const int bones_b = arm_b->bones_num();
  Array<int> b_index_for_a(bones_a, -1);
  for (int i = 0; i < bones_a; i++) {
    b_index_for_a[i] = arm_b->find_bone_index(arm_a->bone_name(i));
  }

  auto is_bone_selected = [&](const int bone_i) -> bool {
    return bone_selection.is_empty() ||
           (bone_i < int(bone_selection.size()) && bone_selection[bone_i]);
  };

  /* Helper: evaluate Clip B in local space mapped onto Armature A's bone order. */
  Array<float4x4> rest_local_b(bones_b);
  world_to_local_transforms(*arm_b, arm_b->rest_transforms(), rest_local_b.as_mutable_span());

  MotionClipData out_clip;
  out_clip.fps = clip_a.fps;
  out_clip.bones_num = bones_a;

  if (mode == MotionClipBlendMode::Blend || mode == MotionClipBlendMode::Additive) {
    Vector<float> timestamps;
    timestamps.reserve(clip_a.frames.size() + clip_b.frames.size());
    for (const MotionClipFrame &f : clip_a.frames) {
      timestamps.append(f.frame);
    }
    for (const MotionClipFrame &f : clip_b.frames) {
      timestamps.append(f.frame);
    }
    append_unique_sorted_frames(timestamps, {});

    const float blend_w = std::clamp(factor, 0.0f, 1.0f);
    Array<float4x4> pose_a(bones_a);
    Array<float4x4> pose_b(bones_b);
    Array<float4x4> loc_a(bones_a);
    Array<float4x4> loc_b(bones_b);
    Array<float4x4> loc_out(bones_a);

    out_clip.frames.reserve(timestamps.size());
    for (const float t : timestamps) {
      evaluate_clip_pose_at_frame(*arm_a, clip_a, t, pose_a.as_mutable_span());
      evaluate_clip_pose_at_frame(*arm_b, clip_b, t, pose_b.as_mutable_span());
      world_to_local_transforms(*arm_a, pose_a.as_span(), loc_a.as_mutable_span());
      world_to_local_transforms(*arm_b, pose_b.as_span(), loc_b.as_mutable_span());

      for (int i = 0; i < bones_a; i++) {
        const int b_idx = b_index_for_a[i];
        if (b_idx < 0 || !is_bone_selected(i)) {
          loc_out[i] = loc_a[i];
          continue;
        }
        if (mode == MotionClipBlendMode::Blend) {
          loc_out[i] = interpolate_transform(loc_a[i], loc_b[b_idx], blend_w);
        }
        else {
          loc_out[i] = additive_blend_transform(
              loc_a[i], loc_b[b_idx], rest_local_b[b_idx], factor);
        }
      }

      MotionClipFrame out_frame;
      out_frame.frame = t;
      out_frame.world_transforms = Array<float4x4>(bones_a);
      local_to_world_transforms(*arm_a, loc_out.as_span(), out_frame.world_transforms.as_mutable_span());
      out_clip.frames.append(std::move(out_frame));
    }
  }
  else {
    /* SEQUENCE mode: concatenate Clip B after Clip A with smooth transition overlap and optional
     * root XY + Yaw alignment so Clip B continues seamlessly from Clip A's ending root. */
    const float a_start = clip_a.frames.first().frame;
    const float a_end = clip_a.frames.last().frame;
    const float a_dur = std::max(0.0f, a_end - a_start);

    const float b_start = clip_b.frames.first().frame;
    const float b_end = clip_b.frames.last().frame;
    const float b_dur = std::max(0.0f, b_end - b_start);

    const float overlap = std::clamp(transition_frames, 0.0f, std::min(a_dur, b_dur));
    const float b_shift_start = a_end - overlap;
    const float b_offset = b_shift_start - b_start;

    /* Compute optional root alignment transform aligning Clip B's start root to Clip A's root at
     * the splice start `b_shift_start` (XY position + Z yaw). */
    float4x4 b_align_mat = float4x4::identity();
    if (align_root) {
      const int root_a = find_primary_root_bone(*arm_a, root_bone_name);
      const int root_b = (root_a >= 0) ? b_index_for_a[root_a] : -1;
      if (root_a >= 0 && root_b >= 0) {
        Array<float4x4> pose_a_splice(bones_a);
        evaluate_clip_pose_at_frame(*arm_a, clip_a, b_shift_start, pose_a_splice.as_mutable_span());
        const float4x4 &m_a = pose_a_splice[root_a];
        const float4x4 &m_b = clip_b.frames.first().world_transforms[root_b];

        float3 loc_a_r, scale_a_r, loc_b_r, scale_b_r;
        math::Quaternion rot_a_r, rot_b_r;
        decompose_trs(m_a, loc_a_r, rot_a_r, scale_a_r);
        decompose_trs(m_b, loc_b_r, rot_b_r, scale_b_r);

        const math::Quaternion q_rel = math::normalize(rot_a_r * math::invert_normalized(rot_b_r));
        const float delta_yaw = extract_z_yaw_from_delta_quat(q_rel);
        const float3 target_xy(loc_a_r.x, loc_a_r.y, 0.0f);
        const float3 source_xy(loc_b_r.x, loc_b_r.y, 0.0f);
        b_align_mat = math::from_location<float4x4>(target_xy) *
                      compose_trs(float3(0.0f), quat_from_z_yaw(delta_yaw), float3(1.0f)) *
                      math::from_location<float4x4>(-source_xy);
      }
    }

    Vector<float> timestamps;
    timestamps.reserve(clip_a.frames.size() + clip_b.frames.size());
    for (const MotionClipFrame &f : clip_a.frames) {
      timestamps.append(f.frame);
    }
    for (const MotionClipFrame &f : clip_b.frames) {
      timestamps.append(f.frame + b_offset);
    }
    append_unique_sorted_frames(timestamps, {});

    Array<float4x4> pose_a(bones_a);
    Array<float4x4> pose_b(bones_b);
    Array<float4x4> loc_a(bones_a);
    Array<float4x4> loc_b(bones_b);
    Array<float4x4> loc_out(bones_a);

    out_clip.frames.reserve(timestamps.size());
    for (const float f_out : timestamps) {
      MotionClipFrame out_frame;
      out_frame.frame = f_out;
      out_frame.world_transforms = Array<float4x4>(bones_a);
      evaluate_clip_pose_at_frame(*arm_a, clip_a, f_out, pose_a.as_mutable_span());

      if (f_out <= b_shift_start) {
        out_frame.world_transforms.as_mutable_span().copy_from(pose_a);
      }
      else {
        const float t_b = f_out - b_offset;
        evaluate_clip_pose_at_frame(*arm_b, clip_b, t_b, pose_b.as_mutable_span());
        if (align_root) {
          for (int b = 0; b < bones_b; b++) {
            pose_b[b] = b_align_mat * pose_b[b];
          }
        }

        const float w = (f_out >= a_end || overlap <= 1e-6f) ?
                            1.0f :
                            ([&]() {
                              const float u = std::clamp((f_out - b_shift_start) / overlap, 0.0f, 1.0f);
                              return u * u * (3.0f - 2.0f * u);
                            })();

        world_to_local_transforms(*arm_a, pose_a.as_span(), loc_a.as_mutable_span());
        world_to_local_transforms(*arm_b, pose_b.as_span(), loc_b.as_mutable_span());

        for (int i = 0; i < bones_a; i++) {
          const int b_idx = b_index_for_a[i];
          if (b_idx >= 0 && is_bone_selected(i)) {
            loc_out[i] = interpolate_transform(loc_a[i], loc_b[b_idx], w);
          }
          else {
            loc_out[i] = loc_a[i];
          }
        }
        local_to_world_transforms(
            *arm_a, loc_out.as_span(), out_frame.world_transforms.as_mutable_span());
      }

      out_clip.frames.append(std::move(out_frame));
    }
  }

  return build_motionclip_geometry(*arm_a, out_clip);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name MotionClip Retime & Cycle
 * \{ */

bke::GeometrySet retime_motionclip(const bke::GeometrySet &clip_geo,
                                   const bool use_range,
                                   const float start_frame,
                                   const float end_frame,
                                   const float speed,
                                   const float offset,
                                   const bool reverse,
                                   const bool resample,
                                   const float frame_step,
                                   const int cycles,
                                   const MotionClipCycleMode cycle_mode,
                                   const StringRef root_bone_name)
{
  const bke::ArmatureGeometry *ref_arm = clip_geo.get_armature();
  if (ref_arm == nullptr) {
    return {};
  }

  MotionClipData clip;
  if (!read_motionclip_from_geometry(clip_geo, clip)) {
    return clip_geo;
  }

  const float src_start = clip.frames.first().frame;
  const float src_end = clip.frames.last().frame;
  const float range_start = use_range ? std::min(start_frame, end_frame) : src_start;
  const float range_end = use_range ? std::max(start_frame, end_frame) : src_end;
  const float base_dur = std::max(0.0f, range_end - range_start);

  const float safe_speed = (std::abs(speed) > 1e-5f) ? std::abs(speed) : 1.0f;
  const float safe_step = std::max(frame_step, 0.05f);
  const int safe_cycles = std::clamp(cycles, 1, 200);

  /* Build the single-cycle base clip (trimmed + optionally reversed). */
  MotionClipData base_clip;
  base_clip.fps = clip.fps;
  base_clip.bones_num = clip.bones_num;

  Vector<float> base_times;
  if (resample) {
    if (base_dur <= kFrameEps) {
      base_times.append(range_start);
    }
    else {
      for (int k = 0; k < kMaxSampleFrames; k++) {
        const float t = range_start + float(k) * safe_step;
        if (t > range_end + kFrameEps) {
          break;
        }
        base_times.append(std::min(t, range_end));
      }
      if (base_times.is_empty() || std::abs(base_times.last() - range_end) > kFrameEps) {
        if (int(base_times.size()) < kMaxSampleFrames) {
          base_times.append(range_end);
        }
      }
    }
  }
  else {
    if (use_range) {
      base_times.append(range_start);
      for (const MotionClipFrame &f : clip.frames) {
        if (f.frame > range_start + kFrameEps && f.frame < range_end - kFrameEps) {
          base_times.append(f.frame);
        }
      }
      if (base_dur > kFrameEps) {
        base_times.append(range_end);
      }
    }
    else {
      for (const MotionClipFrame &f : clip.frames) {
        base_times.append(f.frame);
      }
    }
  }

  base_clip.frames.reserve(base_times.size());
  for (const float t : base_times) {
    const float sample_t = reverse ? (range_start + (range_end - t)) : t;
    MotionClipFrame cf;
    cf.frame = t;
    cf.world_transforms = Array<float4x4>(clip.bones_num);
    evaluate_clip_pose_at_frame(*ref_arm, clip, sample_t, cf.world_transforms.as_mutable_span());
    base_clip.frames.append(std::move(cf));
  }

  /* Expand cycles + apply speed & offset. */
  MotionClipData out_clip;
  out_clip.fps = clip.fps;
  out_clip.bones_num = clip.bones_num;

  if (safe_cycles <= 1 || base_dur <= kFrameEps) {
    out_clip.frames.reserve(base_clip.frames.size());
    for (MotionClipFrame &cf : base_clip.frames) {
      cf.frame = (cf.frame - range_start) / safe_speed + range_start + offset;
      out_clip.frames.append(std::move(cf));
    }
  }
  else {
    const float4x4 step_mat = (cycle_mode == MotionClipCycleMode::LoopOffset) ?
                                  compute_cycle_step_matrix(*ref_arm, base_clip, root_bone_name) :
                                  float4x4::identity();
    out_clip.frames.reserve(base_clip.frames.size() * safe_cycles);
    for (int c = 0; c < safe_cycles; c++) {
      const bool ping_back = (cycle_mode == MotionClipCycleMode::PingPong) && ((c & 1) != 0);
      const float4x4 accum = (cycle_mode == MotionClipCycleMode::LoopOffset) ?
                                 power_matrix(step_mat, c) :
                                 float4x4::identity();
      const int n_bf = int(base_clip.frames.size());
      for (int i = 0; i < n_bf; i++) {
        /* Skip duplicate boundary frame between cycles. */
        if (c > 0 && i == 0) {
          continue;
        }
        const int src_i = ping_back ? (n_bf - 1 - i) : i;
        const float local_t = base_clip.frames[i].frame - range_start;
        const float out_t = (float(c) * base_dur + local_t) / safe_speed + range_start + offset;

        MotionClipFrame cf;
        cf.frame = out_t;
        cf.world_transforms = Array<float4x4>(clip.bones_num);
        for (int b = 0; b < clip.bones_num; b++) {
          cf.world_transforms[b] = accum * base_clip.frames[src_i].world_transforms[b];
        }
        out_clip.frames.append(std::move(cf));
      }
    }
  }

  return build_motionclip_geometry(*ref_arm, out_clip);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name MotionClip Extract Locomotion
 * \{ */

LocomotionExtractResult extract_motionclip_locomotion(const bke::GeometrySet &clip_geo,
                                                      const StringRef root_bone_name,
                                                      const bool extract_xy,
                                                      const bool extract_z,
                                                      const bool extract_yaw)
{
  LocomotionExtractResult result;
  const bke::ArmatureGeometry *ref_arm = clip_geo.get_armature();
  if (ref_arm == nullptr) {
    return result;
  }

  MotionClipData clip;
  if (!read_motionclip_from_geometry(clip_geo, clip)) {
    result.stabilized_clip = clip_geo;
    return result;
  }

  const int root_idx = find_primary_root_bone(*ref_arm, root_bone_name);
  if (root_idx < 0) {
    result.stabilized_clip = clip_geo;
    return result;
  }

  const int n_frames = int(clip.frames.size());
  const int n_bones = clip.bones_num;

  /* Reference frame-0 root pose for consistent relative XY, Z, and Yaw extraction. */
  float3 loc0, scale0;
  math::Quaternion rot0;
  decompose_trs(clip.frames[0].world_transforms[root_idx], loc0, rot0, scale0);
  const math::Quaternion inv_rot0 = math::invert_normalized(rot0);

  Curves *curves_id = bke::curves_new_nomain_single(n_frames, CURVE_TYPE_POLY);
  bke::CurvesGeometry &curves = curves_id->geometry.wrap();
  MutableSpan<float3> curve_positions = curves.positions_for_write();
  bke::MutableAttributeAccessor curve_attrs = curves.attributes_for_write();

  bke::SpanAttributeWriter<float> frame_writer = curve_attrs.lookup_or_add_for_write_span<float>(
      attr_clip_frame, bke::AttrDomain::Point);
  bke::SpanAttributeWriter<float4x4> loco_xform_writer =
      curve_attrs.lookup_or_add_for_write_span<float4x4>(attr_locomotion_transform,
                                                         bke::AttrDomain::Point);
  bke::SpanAttributeWriter<float> loco_yaw_writer =
      curve_attrs.lookup_or_add_for_write_span<float>(attr_locomotion_yaw, bke::AttrDomain::Point);

  MotionClipData stabilized = clip;

  for (int f = 0; f < n_frames; f++) {
    const float4x4 &m_root = clip.frames[f].world_transforms[root_idx];
    float3 loc, scale;
    math::Quaternion rot;
    decompose_trs(m_root, loc, rot, scale);

    const float3 delta_pos(extract_xy ? (loc.x - loc0.x) : 0.0f,
                           extract_xy ? (loc.y - loc0.y) : 0.0f,
                           extract_z ? (loc.z - loc0.z) : 0.0f);
    float loco_yaw = 0.0f;
    if (extract_yaw) {
      const math::Quaternion q_rel = math::normalize(rot * inv_rot0);
      loco_yaw = extract_z_yaw_from_delta_quat(q_rel);
    }

    const float4x4 loco_mat = compose_trs(delta_pos, quat_from_z_yaw(loco_yaw), float3(1.0f));
    const float4x4 inv_loco_mat = safe_invert(loco_mat);

    for (int b = 0; b < n_bones; b++) {
      stabilized.frames[f].world_transforms[b] = inv_loco_mat * clip.frames[f].world_transforms[b];
    }

    curve_positions[f] = float3(
        extract_xy ? loc.x : loc0.x, extract_xy ? loc.y : loc0.y, extract_z ? loc.z : loc0.z);
    frame_writer.span[f] = clip.frames[f].frame;
    loco_xform_writer.span[f] = loco_mat;
    loco_yaw_writer.span[f] = loco_yaw;
  }

  frame_writer.finish();
  loco_xform_writer.finish();
  loco_yaw_writer.finish();

  result.stabilized_clip = build_motionclip_geometry(
      *ref_arm, stabilized, stabilized.frames.first().world_transforms);
  result.locomotion_path = bke::GeometrySet::from_curves(curves_id);
  return result;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name MotionClip Extract & Update (Procedural Curve Editing)
 * \{ */

bke::GeometrySet extract_motionclip_curves(const bke::GeometrySet &clip_geo,
                                           const Span<bool> bone_selection,
                                           const bool use_range,
                                           const float start_frame,
                                           const float end_frame)
{
  const bke::ArmatureGeometry *ref_arm = clip_geo.get_armature();
  MotionClipData clip;
  if (ref_arm == nullptr || !read_motionclip_from_geometry(clip_geo, clip)) {
    return {};
  }

  const float f_lo = std::min(start_frame, end_frame);
  const float f_hi = std::max(start_frame, end_frame);

  Vector<int> sel_bones;
  for (int b = 0; b < clip.bones_num; b++) {
    if (bone_selection.is_empty() || (b < int(bone_selection.size()) && bone_selection[b])) {
      sel_bones.append(b);
    }
  }
  Vector<int> sel_frames;
  for (int f = 0; f < int(clip.frames.size()); f++) {
    const float fr = clip.frames[f].frame;
    if (!use_range || (fr >= f_lo - kFrameEps && fr <= f_hi + kFrameEps)) {
      sel_frames.append(f);
    }
  }
  if (sel_bones.is_empty() || sel_frames.is_empty()) {
    return {};
  }

  const int n_curves = int(sel_bones.size());
  const int n_pts_per_curve = int(sel_frames.size());
  Curves *curves_id = bke::curves_new_nomain(n_curves * n_pts_per_curve, n_curves);
  bke::CurvesGeometry &curves = curves_id->geometry.wrap();
  curves.fill_curve_types(CURVE_TYPE_POLY);

  MutableSpan<int> offsets = curves.offsets_for_write();
  for (int c = 0; c <= n_curves; c++) {
    offsets[c] = c * n_pts_per_curve;
  }

  MutableSpan<float3> positions = curves.positions_for_write();
  bke::MutableAttributeAccessor attrs = curves.attributes_for_write();

  bke::SpanAttributeWriter<float> frame_w = attrs.lookup_or_add_for_write_span<float>(
      attr_clip_frame, bke::AttrDomain::Point);
  bke::SpanAttributeWriter<float4x4> xform_w = attrs.lookup_or_add_for_write_span<float4x4>(
      attr_clip_transform, bke::AttrDomain::Point);
  bke::SpanAttributeWriter<int> bone_idx_w = attrs.lookup_or_add_for_write_span<int>(
      attr_clip_bone_index, bke::AttrDomain::Curve);
  bke::SpanAttributeWriter<float> fps_w = attrs.lookup_or_add_for_write_span<float>(
      attr_clip_fps, bke::AttrDomain::Curve);

  for (int c = 0; c < n_curves; c++) {
    const int b = sel_bones[c];
    bone_idx_w.span[c] = b;
    fps_w.span[c] = clip.fps;
    const int base = c * n_pts_per_curve;
    for (int k = 0; k < n_pts_per_curve; k++) {
      const MotionClipFrame &cf = clip.frames[sel_frames[k]];
      const float4x4 &m = cf.world_transforms[b];
      const int p = base + k;
      positions[p] = m.location();
      frame_w.span[p] = cf.frame;
      xform_w.span[p] = m;
    }
  }

  frame_w.finish();
  xform_w.finish();
  bone_idx_w.finish();
  fps_w.finish();

  return bke::GeometrySet::from_curves(curves_id);
}

bke::GeometrySet update_motionclip_from_curves(const bke::GeometrySet &clip_geo,
                                               const bke::GeometrySet &curves_geo,
                                               const MotionClipUpdateMode mode,
                                               const float factor)
{
  const bke::ArmatureGeometry *ref_arm = clip_geo.get_armature();
  const Curves *curves_id = curves_geo.get_curves();
  if (ref_arm == nullptr) {
    return {};
  }
  MotionClipData clip;
  if (!read_motionclip_from_geometry(clip_geo, clip) || curves_id == nullptr) {
    return clip_geo;
  }

  const float w = std::clamp(factor, 0.0f, 1.0f);
  if (w <= 1e-6f) {
    return clip_geo;
  }

  const bke::CurvesGeometry &curves = curves_id->geometry.wrap();
  const int n_curves = curves.curves_num();
  const Span<float3> positions = curves.positions();
  const OffsetIndices points_by_curve = curves.points_by_curve();
  const bke::AttributeAccessor attrs = curves.attributes();

  const bke::AttributeReader<float> frames_attr = attrs.lookup<float>(attr_clip_frame,
                                                                      bke::AttrDomain::Point);
  const bke::AttributeReader<float4x4> xform_attr = attrs.lookup<float4x4>(attr_clip_transform,
                                                                           bke::AttrDomain::Point);
  const bke::AttributeReader<int> bone_idx_curve = attrs.lookup<int>(attr_clip_bone_index,
                                                                     bke::AttrDomain::Curve);

  for (int c = 0; c < n_curves; c++) {
    const int b = bone_idx_curve ? bone_idx_curve.varray[c] : c;
    if (b < 0 || b >= clip.bones_num) {
      continue;
    }
    const IndexRange pts = points_by_curve[c];
    for (int k = 0; k < int(pts.size()); k++) {
      const int p = int(pts[k]);
      int target_frame_idx = -1;
      if (frames_attr) {
        const float target_f = frames_attr.varray[p];
        const auto it = std::lower_bound(
            clip.frames.begin(),
            clip.frames.end(),
            target_f - kFrameEps,
            [](const MotionClipFrame &cf, const float val) { return cf.frame < val; });
        if (it != clip.frames.end() && std::abs(it->frame - target_f) <= kFrameEps) {
          target_frame_idx = int(it - clip.frames.begin());
        }
      }
      else if (k < int(clip.frames.size())) {
        target_frame_idx = k;
      }

      if (target_frame_idx < 0) {
        continue;
      }

      float4x4 &dst = clip.frames[target_frame_idx].world_transforms[b];
      if (mode == MotionClipUpdateMode::Transform && xform_attr) {
        dst = interpolate_transform(dst, xform_attr.varray[p], w);
      }
      else {
        const float3 cur_loc = dst.location();
        const float3 new_loc = math::interpolate(cur_loc, positions[p], w);
        dst.location() = new_loc;
      }
    }
  }

  return build_motionclip_geometry(*ref_arm, clip);
}

/** \} */

}  // namespace blender::geometry::motionclip
