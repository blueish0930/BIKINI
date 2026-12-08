/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * \ingroup geo
 *
 * Pure geometry/math algorithms for Armature Skinning (LBS, Dual Quaternion
 * Skinning, and Disney Optimized Centers of Rotation) and Bone Heat Weight
 * capture on `Mesh` + `bke::ArmatureGeometry`.
 */

#include <string>

#include "BLI_array.hh"
#include "BLI_index_mask.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_offset_indices.hh"
#include "BLI_span.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"


namespace blender {

struct Mesh;

namespace bke {
class ArmatureGeometry;
} // namespace bke

namespace geometry {

enum class SkinningMethod : int8_t {
  /** Linear Blend Skinning: v' = sum_j w_ij * M_j * v_i. */
  LBS = 0,
  /** Dual Quaternion Skinning (Kavan et al. 2007) with antipodality &
     scale-pivot handling. */
  DQS = 1,
  /** Optimized Centers of Rotation (Le & Hodgins, SIGGRAPH 2016). */
  OCoR = 2,
};

/**
 * Compact CSR-style per-vertex skinning weights (`verts_num` vertices).
 * For vertex `v`, its influences are stored in `bone_indices[offsets[v]]` and
 * `bone_weights[offsets[v]]` of matching length.
 */
struct VertexSkinWeights {
  Array<int> offsets_data;
  Vector<int> bone_indices;
  Vector<float> bone_weights;

  OffsetIndices<int> offsets() const {
    if (offsets_data.is_empty()) {
      return {};
    }
    return OffsetIndices<int>(offsets_data.as_span());
  }

  int verts_num() const {
    return offsets_data.is_empty() ? 0 : int(offsets_data.size() - 1);
  }

  Span<int> indices_for_vert(const int v) const {
    const IndexRange range = this->offsets()[v];
    return bone_indices.as_span().slice(range);
  }

  Span<float> weights_for_vert(const int v) const {
    const IndexRange range = this->offsets()[v];
    return bone_weights.as_span().slice(range);
  }
};

struct BoneHeatParams {
  /** Maximum non-zero bone influences retained per vertex (>= 1). */
  int max_influences = 4;
  /** Optional minimum weight threshold before normalization (Blender default
   * ~0.025..0.05). */
  bool apply_weight_limit = true;
  /** Assign unweighted points to the closest segment, including meshes with no
   * faces. */
  bool fallback_closest_bone = true;
};

struct BoneBiharmonicParams {
  /** Maximum non-zero bone influences retained per vertex (>= 1). */
  int max_influences = 4;
  /** Diagonal regularization for singular/disconnected biharmonic blocks. */
  float regularization = 1e-6f;
  /** Assign unweighted points on degenerate/edgeless meshes to closest segment. */
  bool fallback_closest_bone = true;
};

struct BoneProximityParams {
  /** Maximum non-zero bone influences retained per vertex (>= 1). */
  int max_influences = 4;
  /** Capsule capture radius around each bone segment (<= 0 for unbounded). */
  float radius = 0.5f;
  /** Distance falloff exponent (> 0, higher = sharper bone transitions). */
  float falloff_exponent = 2.0f;
};

/**
 * Compute per-vertex bone indices and normalized weights using Blender's
 * official Bone Heat Weighting algorithm (Baran & Popovic, SIGGRAPH 2007):
 *  - Mixed Voronoi/barycentric vertex areas + cotangent Laplacian weights on
 * triangulated mesh
 *  - BVH ray-traced bone-segment-to-vertex visibility check
 *  - Sparse linear least-squares solve `(L + H)^T (L + H) w = (L + H)^T (H p)`
 *  - Weight clamping, top-K pruning (`max_influences`), descending sort, and
 * unit normalization.
 *
 * Operates purely on `const Mesh &` and `const bke::ArmatureGeometry &`
 * (thread-safe, no Object or EditMesh state).
 *
 * \return true on success; false if solver failed (writes diagnostic to
 * `r_error_message` if set).
 */
bool capture_bone_heat_weights(const Mesh &mesh,
                               const bke::ArmatureGeometry &armature,
                               const IndexMask &bone_selection,
                               const BoneHeatParams &params,
                               VertexSkinWeights &r_weights,
                               std::string *r_error_message = nullptr);

/**
 * Compute Bounded Biharmonic Weights (BBW, Jacobson et al., SIGGRAPH 2011):
 *  - Symmetric cotangent Laplacian `L` and scale-normalized mixed Voronoi/barycentric mass `M`
 *  - Sparse SPD biharmonic operator `L^T M^{-1} L + reg * I + H` with visibility-checked
 *    bone-attachment handle constraints
 *  - Shared sparse Cholesky factorization solved per bone via Eigen, clamped >= 0,
 *    top-K pruned (`max_influences`), sorted descending, and normalized to sum 1.0.
 */
bool capture_bone_biharmonic_weights(const Mesh &mesh,
                                     const bke::ArmatureGeometry &armature,
                                     const IndexMask &bone_selection,
                                     const BoneBiharmonicParams &params,
                                     VertexSkinWeights &r_weights,
                                     std::string *r_error_message = nullptr);

/**
 * Fast capsule/segment-distance falloff capture with configurable radius and exponent,
 * top-K influences, and unit normalization.
 */
bool capture_bone_proximity_weights(const Mesh &mesh,
                                    const bke::ArmatureGeometry &armature,
                                    const IndexMask &bone_selection,
                                    const BoneProximityParams &params,
                                    VertexSkinWeights &r_weights);

/**
 * Connected-component (island) rigid shell binding for hard-surface/armor/mech parts:
 * partitions mesh vertices into connected shells via edges/faces and assigns every vertex
 * in each shell 100% weight (1.0) to the single nearest selected bone to that shell.
 */
bool capture_bone_rigid_shell_weights(const Mesh &mesh,
                                      const bke::ArmatureGeometry &armature,
                                      const IndexMask &bone_selection,
                                      VertexSkinWeights &r_weights);

/**
 * Store paired Point-domain `bone_names` and `bone_weights` array attributes
 * using an explicit bone name table indexed by `weights.bone_indices`.
 */
bool store_skin_weights_on_mesh_by_names(Mesh &mesh,
                                         Span<std::string> bone_names,
                                         const VertexSkinWeights &weights,
                                         StringRef names_attribute,
                                         StringRef weights_attribute);

/**
 * Store paired Point-domain `bone_names` and `bone_weights` array attributes.
 * Long name lists continue in hidden attributes.
 */
bool store_skin_weights_on_mesh(Mesh &mesh,
                                const bke::ArmatureGeometry &armature,
                                const VertexSkinWeights &weights,
                                StringRef names_attribute,
                                StringRef weights_attribute);

/**
 * Read paired point arrays into a deduplicated string palette + `VertexSkinWeights`
 * without requiring an `ArmatureGeometry` input.
 */
bool read_skin_weights_from_mesh_with_palette(const Mesh &mesh,
                                              Vector<std::string> &r_bone_names,
                                              VertexSkinWeights &r_weights,
                                              StringRef names_attribute,
                                              StringRef weights_attribute);

/**
 * Read paired point arrays and resolve their names against the current armature.
 * Returns false if the pair is missing or its shape or type is invalid.
 */
bool read_skin_weights_from_mesh(const Mesh &mesh,
                                 const bke::ArmatureGeometry &armature,
                                 VertexSkinWeights &r_weights,
                                 StringRef names_attribute,
                                 StringRef weights_attribute);

struct SkinWeightCorrectParams {
  int smooth_iterations = 0;
  float smooth_factor = 0.5f;
  float prune_threshold = 0.001f;
  int max_influences = 4;
  bool normalize = true;
};

/**
 * Smooth per-vertex skin weights across topological mesh edges (merging bone maps),
 * prune weights below `prune_threshold`, cap to `max_influences` (descending), and
 * optionally normalize to sum 1.0 on selected vertices.
 */
bool correct_skin_weights_on_mesh(Mesh &mesh,
                                  const IndexMask &vertex_selection,
                                  StringRef names_attribute,
                                  StringRef weights_attribute,
                                  const SkinWeightCorrectParams &params);

/**
 * Flip a bone side name (`.L`/`.R`, `_L`/`_R`, `.l`/`.r`, `Left`/`Right`, etc.).
 */
std::string flip_bone_side_name(StringRef name);

/**
 * Mirror per-vertex skin weight arrays across `axis` (0=X, 1=Y, 2=Z) using KDTree
 * vertex matching within `search_tolerance`, optionally flipping bone names.
 */
bool mirror_skin_weights_on_mesh(Mesh &mesh,
                                 const IndexMask &vertex_selection,
                                 int axis,
                                 bool positive_to_negative,
                                 float search_tolerance,
                                 bool flip_bone_names,
                                 StringRef names_attribute,
                                 StringRef weights_attribute);

/**
 * Precomputed per-vertex Optimized Centers of Rotation (Le & Hodgins, SIGGRAPH
 * 2016).
 */
struct OCoRCenters {
  Array<float3> centers;
  Array<bool> valid;
};

/**
 * Precompute per-vertex optimal centers of rotation `p_i^*` from rest-pose
 * `mesh` triangles and `weights` using Le & Hodgins (SIGGRAPH 2016) similarity
 * kernel width `sigma` (default 0.1).
 */
OCoRCenters compute_ocor_centers(const Mesh &rest_mesh,
                                 const VertexSkinWeights &weights,
                                 int bones_num, float sigma = 0.1f);

/**
 * Deform `positions` in-place using Linear Blend Skinning (LBS).
 */
void deform_positions_lbs(MutableSpan<float3> positions,
                          const bke::ArmatureGeometry &armature,
                          const VertexSkinWeights &weights,
                          const IndexMask &vertex_selection);

/**
 * Deform `positions` in-place using Dual Quaternion Skinning (DQS).
 */
void deform_positions_dqs(MutableSpan<float3> positions,
                          const bke::ArmatureGeometry &armature,
                          const VertexSkinWeights &weights,
                          const IndexMask &vertex_selection);

/**
 * High-level Mesh skinning entry point dispatching to LBS, DQS, or OCoR and
 * tagging positions changed.
 */
void deform_mesh_with_armature(Mesh &mesh,
                               const bke::ArmatureGeometry &armature,
                               const VertexSkinWeights &weights,
                               const IndexMask &vertex_selection,
                               SkinningMethod method,
                               Span<float3> ocor_centers = {},
                               Span<bool> ocor_valid = {});

} // namespace geometry
} // namespace blender
