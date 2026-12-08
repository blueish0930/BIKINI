/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * \ingroup geo
 *
 * Pure math & geometry evaluation engine for all 23 Bone Constraints in Geometry Nodes.
 */

#include "BLI_math_matrix_types.hh"
#include "BLI_math_quaternion_types.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_vector.hh"

namespace blender {

struct Mesh;

namespace bke {
class CurvesGeometry;
}

namespace geometry::armature_constraints {

/* -------------------------------------------------------------------- */
/** \name Common Enums & Helpers
 * \{ */

enum class ConstraintSpace : int {
  World = 0,
  Local = 1,
  LocalWithParent = 2,
  Custom = 3,
};

enum class ConstraintAxis : int {
  PosX = 0,
  PosY = 1,
  PosZ = 2,
  NegX = 3,
  NegY = 4,
  NegZ = 5,
};

enum class ConstraintAxis3 : int {
  X = 0,
  Y = 1,
  Z = 2,
};

enum class ConstraintEulerOrder : int {
  XYZ = 0,
  XZY = 1,
  YXZ = 2,
  YZX = 3,
  ZXY = 4,
  ZYX = 5,
};

enum class CopyRotationMixMode : int {
  Replace = 0,
  Add = 1,
  Before = 2,
  After = 3,
};

enum class CopyTransformsMixMode : int {
  Replace = 0,
  BeforeFull = 1,
  AfterFull = 2,
  BeforeSplit = 3,
  AfterSplit = 4,
};

enum class LimitDistanceMode : int {
  Inside = 0,
  Outside = 1,
  OnSurface = 2,
};

enum class MaintainVolumeMode : int {
  Strict = 0,
  Uniform = 1,
  SingleAxis = 2,
};

enum class TransformChannel : int {
  Location = 0,
  Rotation = 1,
  Scale = 2,
};

enum class TransformMixMode : int {
  Replace = 0,
  Add = 1,
  Multiply = 2,
};

enum class StretchVolumeMode : int {
  XZ = 0,
  X = 1,
  Z = 2,
  None = 3,
};

enum class StretchRotationMode : int {
  XZ = 0,
  Swing = 1,
};

enum class ClampToAxis : int {
  Auto = 0,
  X = 1,
  Y = 2,
  Z = 3,
};

enum class SplineIKYScaleMode : int {
  FitCurve = 0,
  BoneOriginal = 1,
  None = 2,
};

enum class SplineIKXZScaleMode : int {
  None = 0,
  BoneOriginal = 1,
  InverseScale = 2,
  VolumePreserve = 3,
};

enum class PivotRotationRange : int {
  Always = 0,
  NegX = 1,
  NegY = 2,
  NegZ = 3,
  PosX = 4,
  PosY = 5,
  PosZ = 6,
};

enum class ShrinkwrapType : int {
  NearestSurface = 0,
  Project = 1,
  NearestVertex = 2,
  TargetNormalProject = 3,
};

enum class ShrinkwrapMode : int {
  OnSurface = 0,
  Inside = 1,
  Outside = 2,
  OutsideSurface = 3,
  AboveSurface = 4,
};

enum class ShrinkwrapAlignAxis : int {
  None = 0,
  PosX = 1,
  PosY = 2,
  PosZ = 3,
  NegX = 4,
  NegY = 5,
  NegZ = 6,
};

/** Context describing a single bone's transforms and its parent transforms. */
struct BoneEvalContext {
  float4x4 owner_world = float4x4::identity();
  float4x4 owner_rest = float4x4::identity();
  float4x4 parent_world = float4x4::identity();
  float4x4 parent_rest = float4x4::identity();
  float4x4 custom_space = float4x4::identity();
  bool has_parent = false;
};

/** Context describing a single target's transform and optional parent/rest/custom frame. */
struct TargetEvalContext {
  float4x4 target_world = float4x4::identity();
  float4x4 target_rest = float4x4::identity();
  float4x4 parent_world = float4x4::identity();
  float4x4 parent_rest = float4x4::identity();
  float4x4 custom_space = float4x4::identity();
  bool has_parent = false;
};

/** Compute reference frame matrix for a given ConstraintSpace. */
float4x4 compute_space_frame(ConstraintSpace space,
                             const float4x4 &rest,
                             const float4x4 &parent_world,
                             const float4x4 &parent_rest,
                             const float4x4 &custom_space,
                             bool has_parent);

/** Blend two world transforms using TRS decomposition + SLERP. */
float4x4 blend_transforms(const float4x4 &a, const float4x4 &b, float influence);

/** Unit axis vector for a ConstraintAxis. */
float3 axis_to_vector(ConstraintAxis axis);
float3 axis3_to_vector(ConstraintAxis3 axis);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Transform Constraints (10)
 * \{ */

struct CopyLocationParams {
  bool use_x = true;
  bool use_y = true;
  bool use_z = true;
  bool invert_x = false;
  bool invert_y = false;
  bool invert_z = false;
  bool use_offset = false;
  ConstraintSpace owner_space = ConstraintSpace::World;
  ConstraintSpace target_space = ConstraintSpace::World;
  float influence = 1.0f;
};

float4x4 eval_copy_location(const BoneEvalContext &owner,
                            const TargetEvalContext &target,
                            const CopyLocationParams &params);

struct CopyRotationParams {
  bool use_x = true;
  bool use_y = true;
  bool use_z = true;
  bool invert_x = false;
  bool invert_y = false;
  bool invert_z = false;
  ConstraintEulerOrder euler_order = ConstraintEulerOrder::XYZ;
  CopyRotationMixMode mix_mode = CopyRotationMixMode::Replace;
  ConstraintSpace owner_space = ConstraintSpace::World;
  ConstraintSpace target_space = ConstraintSpace::World;
  float influence = 1.0f;
};

float4x4 eval_copy_rotation(const BoneEvalContext &owner,
                            const TargetEvalContext &target,
                            const CopyRotationParams &params);

struct CopyScaleParams {
  bool use_x = true;
  bool use_y = true;
  bool use_z = true;
  float power = 1.0f;
  bool use_make_uniform = false;
  bool use_offset = false;
  bool use_add = false;
  ConstraintSpace owner_space = ConstraintSpace::World;
  ConstraintSpace target_space = ConstraintSpace::World;
  float influence = 1.0f;
};

float4x4 eval_copy_scale(const BoneEvalContext &owner,
                         const TargetEvalContext &target,
                         const CopyScaleParams &params);

struct CopyTransformsParams {
  CopyTransformsMixMode mix_mode = CopyTransformsMixMode::Replace;
  ConstraintSpace owner_space = ConstraintSpace::World;
  ConstraintSpace target_space = ConstraintSpace::World;
  float influence = 1.0f;
};

float4x4 eval_copy_transforms(const BoneEvalContext &owner,
                              const TargetEvalContext &target,
                              const CopyTransformsParams &params);

struct LimitLocationParams {
  bool use_min_x = false;
  bool use_min_y = false;
  bool use_min_z = false;
  bool use_max_x = false;
  bool use_max_y = false;
  bool use_max_z = false;
  float3 min_loc = float3(0.0f);
  float3 max_loc = float3(0.0f);
  ConstraintSpace owner_space = ConstraintSpace::World;
  float influence = 1.0f;
};

float4x4 eval_limit_location(const BoneEvalContext &owner, const LimitLocationParams &params);

struct LimitRotationParams {
  bool use_limit_x = false;
  bool use_limit_y = false;
  bool use_limit_z = false;
  float3 min_rot = float3(0.0f);
  float3 max_rot = float3(0.0f);
  ConstraintEulerOrder euler_order = ConstraintEulerOrder::XYZ;
  ConstraintSpace owner_space = ConstraintSpace::World;
  float influence = 1.0f;
};

float4x4 eval_limit_rotation(const BoneEvalContext &owner, const LimitRotationParams &params);

struct LimitScaleParams {
  bool use_min_x = false;
  bool use_min_y = false;
  bool use_min_z = false;
  bool use_max_x = false;
  bool use_max_y = false;
  bool use_max_z = false;
  float3 min_scale = float3(0.0f);
  float3 max_scale = float3(1.0f);
  ConstraintSpace owner_space = ConstraintSpace::World;
  float influence = 1.0f;
};

float4x4 eval_limit_scale(const BoneEvalContext &owner, const LimitScaleParams &params);

struct LimitDistanceParams {
  float distance = 1.0f;
  LimitDistanceMode clamp_mode = LimitDistanceMode::Inside;
  ConstraintSpace owner_space = ConstraintSpace::World;
  ConstraintSpace target_space = ConstraintSpace::World;
  float influence = 1.0f;
};

float4x4 eval_limit_distance(const BoneEvalContext &owner,
                             const TargetEvalContext &target,
                             const LimitDistanceParams &params);

struct MaintainVolumeParams {
  ConstraintAxis3 free_axis = ConstraintAxis3::Y;
  float volume = 1.0f;
  MaintainVolumeMode mode = MaintainVolumeMode::Strict;
  ConstraintSpace owner_space = ConstraintSpace::Local;
  float influence = 1.0f;
};

float4x4 eval_maintain_volume(const BoneEvalContext &owner, const MaintainVolumeParams &params);

struct TransformationParams {
  TransformChannel map_from = TransformChannel::Location;
  TransformChannel map_to = TransformChannel::Location;
  float3 from_min = float3(0.0f);
  float3 from_max = float3(1.0f);
  float3 to_min = float3(0.0f);
  float3 to_max = float3(1.0f);
  int map_to_x_from = 0;
  int map_to_y_from = 1;
  int map_to_z_from = 2;
  bool extrapolate = false;
  TransformMixMode mix_mode = TransformMixMode::Add;
  ConstraintSpace owner_space = ConstraintSpace::World;
  ConstraintSpace target_space = ConstraintSpace::World;
  float influence = 1.0f;
};

float4x4 eval_transformation(const BoneEvalContext &owner,
                             const TargetEvalContext &target,
                             const TransformationParams &params);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Tracking Constraints (7)
 * \{ */

struct DampedTrackParams {
  ConstraintAxis track_axis = ConstraintAxis::PosY;
  float influence = 1.0f;
};

float4x4 eval_damped_track(const BoneEvalContext &owner,
                           const float3 &target_pos,
                           const DampedTrackParams &params);

struct LockedTrackParams {
  ConstraintAxis track_axis = ConstraintAxis::PosY;
  ConstraintAxis3 lock_axis = ConstraintAxis3::Z;
  float influence = 1.0f;
};

float4x4 eval_locked_track(const BoneEvalContext &owner,
                           const float3 &target_pos,
                           const LockedTrackParams &params);

struct TrackToParams {
  ConstraintAxis track_axis = ConstraintAxis::PosY;
  ConstraintAxis3 up_axis = ConstraintAxis3::Z;
  bool use_target_z = false;
  float influence = 1.0f;
};

float4x4 eval_track_to(const BoneEvalContext &owner,
                       const float4x4 &target_world,
                       const TrackToParams &params);

struct StretchToParams {
  float rest_length = 0.0f; /* <= 0 means auto from owner_rest. */
  float bulge = 1.0f;
  float bulge_min = 0.0f;
  float bulge_max = 100.0f;
  bool use_bulge_min = false;
  bool use_bulge_max = false;
  StretchVolumeMode volume_mode = StretchVolumeMode::XZ;
  StretchRotationMode rotation_mode = StretchRotationMode::XZ;
  float influence = 1.0f;
};

float4x4 eval_stretch_to(const BoneEvalContext &owner,
                         const float3 &target_pos,
                         const StretchToParams &params);

struct ClampToParams {
  ClampToAxis main_axis = ClampToAxis::Auto;
  bool cyclic = false;
  float influence = 1.0f;
};

float4x4 eval_clamp_to(const BoneEvalContext &owner,
                       const bke::CurvesGeometry &curves,
                       int curve_index,
                       const ClampToParams &params);

struct InverseKinematicsParams {
  int chain_length = 0; /* 0 = full chain to root. */
  int iterations = 64;
  float tolerance = 1e-4f;
  bool use_tail = true;
  bool use_rotation = false;
  float weight_position = 1.0f;
  float weight_rotation = 1.0f;
  bool use_pole = false;
  float3 pole_target = float3(0.0f);
  float pole_angle = 0.0f;
  bool use_stretch = false;
  float stretch_factor = 0.0f;
  bool use_limits = false;
  float3 limit_min = float3(-3.14159265f);
  float3 limit_max = float3(3.14159265f);
  float influence = 1.0f;
};

/**
 * Solve IK for a chain ordered from root-most chain bone [0] to constrained tip bone [N-1].
 * Updates `chain_world` in place.
 */
void eval_inverse_kinematics_chain(MutableSpan<float4x4> chain_world,
                                   Span<float4x4> chain_rest,
                                   const float4x4 &target_world,
                                   const InverseKinematicsParams &params);

struct SplineIKParams {
  int chain_length = 0;
  bool even_divisions = false;
  bool chain_offset = false;
  SplineIKYScaleMode y_scale_mode = SplineIKYScaleMode::FitCurve;
  SplineIKXZScaleMode xz_scale_mode = SplineIKXZScaleMode::None;
  float bulge = 1.0f;
  float bulge_min = 0.0f;
  float bulge_max = 100.0f;
  bool use_bulge_min = false;
  bool use_bulge_max = false;
  float influence = 1.0f;
};

/**
 * Solve Spline IK for a chain ordered from root-most chain bone [0] to constrained tip bone [N-1].
 * Updates `chain_world` in place.
 */
void eval_spline_ik_chain(MutableSpan<float4x4> chain_world,
                          Span<float4x4> chain_rest,
                          const bke::CurvesGeometry &curves,
                          int curve_index,
                          const SplineIKParams &params);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Relationship Constraints (6)
 * \{ */

struct ChildOfParams {
  bool use_loc_x = true;
  bool use_loc_y = true;
  bool use_loc_z = true;
  bool use_rot_x = true;
  bool use_rot_y = true;
  bool use_rot_z = true;
  bool use_scale_x = true;
  bool use_scale_y = true;
  bool use_scale_z = true;
  float4x4 inverse_matrix = float4x4::identity();
  float influence = 1.0f;
};

float4x4 eval_child_of(const BoneEvalContext &owner,
                       const float4x4 &target_world,
                       const ChildOfParams &params);

struct FloorParams {
  ConstraintAxis floor_location = ConstraintAxis::PosZ;
  float offset = 0.0f;
  bool use_rotation = false;
  ConstraintSpace owner_space = ConstraintSpace::World;
  ConstraintSpace target_space = ConstraintSpace::World;
  float influence = 1.0f;
};

float4x4 eval_floor(const BoneEvalContext &owner,
                    const TargetEvalContext &target,
                    const FloorParams &params);

struct FollowPathParams {
  float offset_factor = 0.0f;
  bool follow_curve = true;
  ConstraintAxis forward_axis = ConstraintAxis::PosY;
  ConstraintAxis3 up_axis = ConstraintAxis3::Z;
  bool use_curve_radius = false;
  float influence = 1.0f;
};

float4x4 eval_follow_path(const BoneEvalContext &owner,
                          const bke::CurvesGeometry &curves,
                          int curve_index,
                          const FollowPathParams &params);

struct PivotParams {
  float3 offset = float3(0.0f);
  PivotRotationRange rotation_range = PivotRotationRange::Always;
  bool use_relative_location = true;
  float influence = 1.0f;
};

float4x4 eval_pivot(const BoneEvalContext &owner,
                    const float4x4 &target_world,
                    const PivotParams &params);

struct ShrinkwrapParams {
  ShrinkwrapType shrinkwrap_type = ShrinkwrapType::NearestSurface;
  ShrinkwrapMode wrap_mode = ShrinkwrapMode::OnSurface;
  float distance = 0.0f;
  ConstraintAxis project_axis = ConstraintAxis::NegZ;
  ConstraintSpace project_axis_space = ConstraintSpace::World;
  float project_limit = 0.0f; /* 0 = unlimited. */
  ShrinkwrapAlignAxis align_axis = ShrinkwrapAlignAxis::None;
  float influence = 1.0f;
};

float4x4 eval_shrinkwrap(const BoneEvalContext &owner,
                         const Mesh &target_mesh,
                         const ShrinkwrapParams &params);

/** \} */

}  // namespace geometry::armature_constraints
}  // namespace blender
