/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * \ingroup geo
 *
 * Pure geometry/physics algorithms for:
 *  1. Bone Ragdoll Solver (XPBD rigid-rod dynamics, joint cone/twist limits, active ragdoll
 *     pose drive, floor & BVH mesh capsule collision, Simulation Zone state persistence).
 *  2. Dem Bones Skinning Converter (Le & Lewis, SIGGRAPH 2019 alternating Procrustes SVD bone
 *     transform optimization and Duchi et al. simplex-projected gradient weight optimization).
 */

#include <string>

#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_string_ref.hh"
#include "BLI_virtual_array.hh"

namespace blender {

struct Mesh;

namespace bke {
class ArmatureGeometry;
}  // namespace bke

namespace geometry {

/* -------------------------------------------------------------------- */
/** \name Bone Ragdoll Solver
 * \{ */

struct BoneRagdollParams {
  /** Optional target/kinematic armature matched by bone name (may be nullptr). */
  const bke::ArmatureGeometry *target_armature = nullptr;
  /** Optional collision mesh in armature space (may be nullptr). */
  const Mesh *collider_mesh = nullptr;

  /** Per-bone evaluation arrays of size `armature.bones_num()`. */
  VArray<bool> selection;
  VArray<bool> pin_selection;
  VArray<float> capsule_radius;
  VArray<float> joint_limit_angle;
  VArray<float> pose_stiffness;

  float floor_height = 0.0f;
  bool use_floor = true;
  float delta_time = 1.0f / 24.0f;
  int substeps = 6;
  float3 gravity = float3(0.0f, 0.0f, -9.81f);
  float linear_damping = 0.05f;
  float angular_damping = 0.15f;
  bool reset = false;
  float influence = 1.0f;
};

/**
 * Step the XPBD ragdoll simulation on `armature` in-place, reading and writing
 * `ragdoll_prev_head`, `ragdoll_prev_tail`, and `ragdoll_vel` on `bke::AttrDomain::Bone`.
 */
void solve_bone_ragdoll(bke::ArmatureGeometry &armature, const BoneRagdollParams &params);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Dem Bones Skinning Converter (Le & Lewis, SIGGRAPH 2019)
 * \{ */

struct DemBonesParams {
  int iterations = 10;
  int max_influences = 4;
  float weight_smoothness = 0.1f;
  bool optimize_bones = true;
  bool optimize_weights = true;
  StringRef bone_names_attr = "bone_names";
  StringRef bone_weights_attr = "bone_weights";
};

struct DemBonesResult {
  bool success = false;
  float initial_rms_error = 0.0f;
  float final_rms_error = 0.0f;
  std::string error_message;
};

/**
 * Run Dem Bones alternating skinning decomposition on `rest_mesh` (written in-place with
 * optimized `bone_names` + `bone_weights` WrangleArray attributes on `AttrDomain::Point`) and
 * `armature` (written in-place with optimized per-bone `world_transform` matching `deformed_mesh`).
 */
DemBonesResult compute_dem_bones(Mesh &rest_mesh,
                                 const Mesh &deformed_mesh,
                                 bke::ArmatureGeometry &armature,
                                 const DemBonesParams &params);

/** \} */

}  // namespace geometry
}  // namespace blender
