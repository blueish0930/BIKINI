/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"

namespace blender {
struct Mesh;

namespace geometry {
struct LaplacianSystem;

/**
 * Blender's automatic weight solver. The mesh supplies connectivity, while
 * positions and source endpoints must be expressed in the same coordinate space
 * and outlive the solver. Solves one source at a time using a shared
 * factorization.
 */
class BoneHeatWeighting {
  LaplacianSystem *system_;

public:
  BoneHeatWeighting(const Mesh &mesh, Span<float3> positions,
                    Span<float3> roots, Span<float3> tips);
  ~BoneHeatWeighting();

  BoneHeatWeighting(const BoneHeatWeighting &) = delete;
  BoneHeatWeighting &operator=(const BoneHeatWeighting &) = delete;

  bool solve(int source, MutableSpan<float> weights);
};

float bone_heat_limit_weight(float weight);
} // namespace geometry
} // namespace blender
