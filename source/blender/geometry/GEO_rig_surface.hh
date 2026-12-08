/* SPDX-FileCopyrightText: 2026 Blender Authors
 * SPDX-License-Identifier: GPL-2.0-or-later */
#pragma once

#include "BLI_index_mask_fwd.hh"
#include "BLI_virtual_array_fwd.hh"

namespace blender {
struct Mesh;
namespace bke {
class ArmatureGeometry;
}
namespace geometry {
struct VertexSkinWeights;

bool capture_bone_voxel_weights(const Mesh &mesh,
                                const bke::ArmatureGeometry &armature,
                                const IndexMask &selection, int resolution,
                                float falloff, bool validate_interior,
                                int max_influences, VertexSkinWeights &weights);

bool apply_delta_mush(Mesh &deformed, const Mesh &rest,
                      const IndexMask &selection, const VArray<float> &blend,
                      int iterations, float factor, bool pin_borders);
} // namespace geometry
} // namespace blender
