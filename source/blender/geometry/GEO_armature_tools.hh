/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * \ingroup geo
 *
 * Skeleton utilities and advanced rig control algorithms for #bke::ArmatureGeometry:
 *  - Orient Bones
 *  - Mirror Armature (Skeleton & Pose)
 *  - Rig Doctor (skeleton sanitization)
 *  - Reverse Foot roll hierarchy with optional 2-bone analytical leg IK
 *  - Stabilize Joint (contact locking / anti-foot-sliding for Simulation Zone)
 *  - Smooth Bone Motion (exponential TRS / SLERP filter for Simulation Zone)
 */

#include <string>

#include "BLI_index_mask.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_string_ref.hh"

namespace blender {

namespace bke {
class ArmatureGeometry;
}  // namespace bke

namespace geometry::armature_tools {

/* -------------------------------------------------------------------- */
/** \name Orient Bones
 * \{ */

enum class OrientAimMode : int {
  ToChild = 0,
  ToVector = 1,
  AlignParent = 2,
};

struct OrientBonesParams {
  OrientAimMode aim_mode = OrientAimMode::ToChild;
  float3 up_vector = float3(0.0f, 0.0f, 1.0f);
  bool update_rest = true;
  bool update_world = true;
};

/**
 * Recompute orthonormal right-handed bone frames for bones in `selection`, preserving bone
 * location and axis lengths.
 */
void orient_bones(bke::ArmatureGeometry &armature,
                  const IndexMask &selection,
                  const OrientBonesParams &params);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Mirror Armature
 * \{ */

enum class MirrorMode : int {
  Skeleton = 0,
  Pose = 1,
};

enum class MirrorAxis : int {
  X = 0,
  Y = 1,
  Z = 2,
};

struct MirrorArmatureParams {
  MirrorMode mode = MirrorMode::Skeleton;
  MirrorAxis axis = MirrorAxis::X;
  bool flip_bone_names = true;
  bool keep_original = true;
};

/**
 * Flip common left/right naming conventions (`.L`<->`.R`, `_L`<->`_R`, `-L`<->`-R`,
 * `Left`<->`Right`, etc.). Returns the original name if no L/R token is matched.
 */
std::string flip_bone_name(StringRef name);

/**
 * Mirror an armature's skeleton topology (`MirrorMode::Skeleton`) or current world pose
 * (`MirrorMode::Pose`) across `params.axis`, preserving right-handed orthonormal frames.
 */
void mirror_armature(bke::ArmatureGeometry &armature,
                     const IndexMask &selection,
                     const MirrorArmatureParams &params);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Rig Doctor
 * \{ */

struct RigDoctorParams {
  bool fix_duplicate_names = true;
  bool fix_cycles_and_invalid_parents = true;
  bool fix_degenerate_transforms = true;
  float min_bone_length = 0.01f;
  bool orthogonalize = true;
};

/**
 * Sanitize an armature into a valid, cycle-free, uniquely named, orthogonalized skeleton.
 */
void rig_doctor(bke::ArmatureGeometry &armature, const RigDoctorParams &params);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Reverse Foot
 * \{ */

struct ReverseFootParams {
  std::string foot_bone;
  std::string toe_bone;
  float3 heel_pivot = float3(0.0f, -0.05f, 0.0f);
  float3 toe_pivot = float3(0.0f, 0.0f, 0.0f);
  float foot_roll = 0.0f;
  float toe_break_angle = 0.52359878f; /* 30 degrees in radians. */
  float foot_bank = 0.0f;
  float toe_raise = 0.0f;
  bool solve_leg_ik = true;
  float3 pole_target = float3(0.0f, 0.0f, 1.0f);
  bool use_pole_target = false;
  float influence = 1.0f;
};

/**
 * Evaluate a classic reverse-foot roll hierarchy (bank -> heel roll -> toe tip roll -> ball roll
 * + toe raise) and optionally solve 2-bone analytical IK on the parent leg chain.
 * Returns false if `foot_bone` is not found.
 */
bool reverse_foot(bke::ArmatureGeometry &armature, const ReverseFootParams &params);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Stabilize Joint
 * \{ */

struct StabilizeJointParams {
  float speed_threshold = 0.02f;
  float release_distance = 0.15f;
  float floor_height = 0.0f;
  float lock_height_tolerance = 0.08f;
  bool solve_leg_ik = true;
  bool reset = false;
  float influence = 1.0f;
};

/**
 * Simulation-zone contact stabilizer: locks slow near-floor bones to their contact position using
 * `stab_prev_pos`, `stab_lock_pos`, and `stab_locked` attributes on `AttrDomain::Bone`, and
 * optionally solves parent 2-bone analytical IK to prevent foot sliding.
 */
void stabilize_joint(bke::ArmatureGeometry &armature,
                     const IndexMask &selection,
                     const StabilizeJointParams &params);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Smooth Bone Motion
 * \{ */

struct SmoothBoneMotionParams {
  float smooth_factor = 0.5f;
  bool smooth_position = true;
  bool smooth_rotation = true;
  bool smooth_scale = false;
  bool reset = false;
  float influence = 1.0f;
};

/**
 * Simulation-zone temporal bone pose filter: stores `smooth_prev_world` (`Float4x4`) on
 * `AttrDomain::Bone` and blends current pose with previous filtered pose via linear translation,
 * shortest-arc quaternion SLERP, and optional scale interpolation.
 */
void smooth_bone_motion(bke::ArmatureGeometry &armature,
                        const IndexMask &selection,
                        const SmoothBoneMotionParams &params);

/** \} */

}  // namespace geometry::armature_tools
}  // namespace blender
