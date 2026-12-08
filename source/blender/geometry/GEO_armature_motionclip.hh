/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * \ingroup geo
 *
 * MotionClip non-linear skeletal animation system for Geometry Nodes.
 *
 * A MotionClip is stored in a standard `bke::GeometrySet` with:
 *  1. `ArmatureComponent`: the rest/reference `ArmatureGeometry` (bone names,
 *     parent indices, rest transforms, and preview pose).
 *  2. `CurveComponent`: one poly spline per bone (`N_bones` curves, each with
 *     `N_frames` control points sorted ascending by `clip_frame`), automatically
 *     connecting each bone's motion into a clean trail curve:
 *       - Point domain (`N_bones * N_frames` points):
 *         - `position` (`Float3`): bone world-space head position at that frame
 *         - `"clip_frame"` (`Float`): frame timestamp
 *         - `"clip_transform"` (`Float4x4`): bone world/armature-space 4x4 transform
 *       - Curve domain (`N_bones` curves):
 *         - `"clip_bone_index"` (`Int32`): bone index (`0 .. N_bones - 1`)
 *         - `"clip_fps"` (`Float`): FPS metadata
 */

#include <string>

#include "BLI_array.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_span.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "BKE_geometry_set.hh"

namespace blender {

struct Curves;
struct Object;

namespace bke {
class ArmatureGeometry;
}  // namespace bke

namespace geometry::motionclip {

/** Attribute names stored on the MotionClip Curves. */
inline constexpr StringRef attr_clip_frame = "clip_frame";
inline constexpr StringRef attr_clip_bone_index = "clip_bone_index";
inline constexpr StringRef attr_clip_transform = "clip_transform";
inline constexpr StringRef attr_clip_fps = "clip_fps";

/** Attribute names stored on the Locomotion Path Curves (Point domain). */
inline constexpr StringRef attr_locomotion_transform = "locomotion_transform";
inline constexpr StringRef attr_locomotion_yaw = "locomotion_yaw";

enum class MotionClipCycleMode : int {
  Clamp = 0,
  Loop = 1,
  PingPong = 2,
  LoopOffset = 3,
};

enum class MotionClipBlendMode : int {
  Blend = 0,
  Additive = 1,
  Sequence = 2,
};

enum class MotionClipUpdateMode : int {
  PositionOnly = 0,
  Transform = 1,
};

struct MotionClipFrame {
  float frame = 0.0f;
  Array<float4x4> world_transforms;
};

struct MotionClipData {
  float fps = 24.0f;
  int bones_num = 0;
  /** Keyframes sorted ascending by `frame`. */
  Vector<MotionClipFrame> frames;

  bool is_empty() const
  {
    return bones_num <= 0 || frames.is_empty();
  }
};

/**
 * Smooth TRS matrix interpolation: linear translation + shortest-arc quaternion SLERP + linear
 * scale.
 */
float4x4 interpolate_transform(const float4x4 &a, const float4x4 &b, float t);

/**
 * Additive TRS blend: applies `factor * (add_pose - add_ref)` delta onto `base`.
 */
float4x4 additive_blend_transform(const float4x4 &base,
                                  const float4x4 &add_pose,
                                  const float4x4 &add_ref,
                                  float factor);

/**
 * Read a MotionClip's keyframes from `geometry`'s CurveComponent (with legacy PointCloud fallback)
 * into `r_clip`. Returns false if `geometry` does not contain valid clip data or an armature.
 */
bool read_motionclip_from_geometry(const bke::GeometrySet &geometry, MotionClipData &r_clip);

/**
 * Serialize `clip` into a newly allocated poly `Curves` (one spline per bone ordered by frame).
 * Returns nullptr if `clip` is empty.
 */
Curves *write_motionclip_to_curves(const MotionClipData &clip);

/**
 * Create a multi-frame MotionClip directly from an Armature `Object` and its assigned Action
 * (or static pose if unkeyed) over `[start_frame, end_frame]` at `frame_step`.
 */
bke::GeometrySet create_motionclip_from_object(const Object &object,
                                               float start_frame,
                                               float end_frame,
                                               float frame_step,
                                               float fps);

/**
 * Pack (append or replace) the posed `armature_geo` at `frame` into `existing_clip_geo`.
 * If `reset` is true or `existing_clip_geo` has no clip data, starts a new clip from
 * `armature_geo`. Keeps frames sorted ascending by `frame`.
 */
bke::GeometrySet pack_motionclip_frame(const bke::GeometrySet &existing_clip_geo,
                                       const bke::GeometrySet &armature_geo,
                                       float frame,
                                       float fps,
                                       bool reset);

/**
 * Evaluate `clip_geo` at `frame * speed + offset` using `cycle_mode` and parent-relative local
 * FK TRS/SLERP interpolation. Returns a clean `GeometrySet` containing only an `ArmatureComponent`
 * (no clip curves).
 */
bke::GeometrySet evaluate_motionclip(const bke::GeometrySet &clip_geo,
                                     float frame,
                                     float speed,
                                     float offset,
                                     MotionClipCycleMode cycle_mode,
                                     StringRef root_bone_name = "");

/**
 * Blend, additively layer, or sequence `clip_a_geo` and `clip_b_geo`, matching bones by name,
 * using parent-relative local FK interpolation.
 * `bone_selection` has size `armature_a->bones_num()` (or empty to select all bones).
 * In `Sequence` mode, `align_root` aligns Clip B's root XY & Z yaw to Clip A's ending root.
 */
bke::GeometrySet blend_motionclips(const bke::GeometrySet &clip_a_geo,
                                   const bke::GeometrySet &clip_b_geo,
                                   MotionClipBlendMode mode,
                                   float factor,
                                   float transition_frames,
                                   Span<bool> bone_selection,
                                   bool align_root = true,
                                   StringRef root_bone_name = "");

/**
 * Retime, trim/crop, reverse, resample, and/or cycle a MotionClip into a new MotionClip.
 */
bke::GeometrySet retime_motionclip(const bke::GeometrySet &clip_geo,
                                   bool use_range,
                                   float start_frame,
                                   float end_frame,
                                   float speed,
                                   float offset,
                                   bool reverse,
                                   bool resample,
                                   float frame_step,
                                   int cycles,
                                   MotionClipCycleMode cycle_mode,
                                   StringRef root_bone_name = "");

struct LocomotionExtractResult {
  bke::GeometrySet stabilized_clip;
  bke::GeometrySet locomotion_path;
};

/**
 * Extract root bone locomotion (XY, Z, and/or world-Z Yaw) relative to frame 0 from `clip_geo`.
 * Returns an in-place stabilized MotionClip and a poly Curves `locomotion_path` with per-frame
 * root positions and `"clip_frame"`, `"locomotion_transform"`, `"locomotion_yaw"` attributes.
 */
LocomotionExtractResult extract_motionclip_locomotion(const bke::GeometrySet &clip_geo,
                                                      StringRef root_bone_name,
                                                      bool extract_xy,
                                                      bool extract_z,
                                                      bool extract_yaw);

/**
 * Extract bone motion trail curves from `clip_geo` (filtered by `bone_selection` and optional
 * frame range) for procedural editing with standard Curve Geometry Nodes.
 */
bke::GeometrySet extract_motionclip_curves(const bke::GeometrySet &clip_geo,
                                           Span<bool> bone_selection,
                                           bool use_range,
                                           float start_frame,
                                           float end_frame);

/**
 * Update `clip_geo` using edited motion trail `curves_geo` (matched by `"clip_bone_index"` and
 * `"clip_frame"`), blending by `factor`.
 */
bke::GeometrySet update_motionclip_from_curves(const bke::GeometrySet &clip_geo,
                                               const bke::GeometrySet &curves_geo,
                                               MotionClipUpdateMode mode,
                                               float factor);

}  // namespace geometry::motionclip
}  // namespace blender
