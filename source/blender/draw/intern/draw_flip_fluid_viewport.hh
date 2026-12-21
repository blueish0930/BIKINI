/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <memory>

#include "BLI_math_matrix_types.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"

#include "BKE_pointcloud.hh"

namespace blender {
struct Object;
struct Scene;
namespace gpu {
class Texture;
}
namespace draw {
class View;

struct FlipFluidViewportEntry {
  std::shared_ptr<const bke::PointCloudGpuDisplaySource> source;
  float4x4 ob_to_world = float4x4::identity();
  bool has_material_override = false;
  float3 base_color = float3(0.14f, 0.52f, 0.88f);
  float roughness = 0.08f;
  float transmission = 0.85f;
  float ior = 1.333f;
  bool smooth_surface = true;
};

/** Inspect `ob` (OB_POINTCLOUD) and extract a direct CUDA FLIP zero-copy viewport entry if present. */
bool flip_fluid_try_extract(Object *ob,
                            FlipFluidViewportEntry &r_entry,
                            bool prefer_material = false);

/** Render all GPU-resident FLIP fluid point clouds directly onto `target_color_tx` with
 * pixel-accurate 3D depth occlusion from `scene_depth_tx` (Screen-Space Smooth Fluid Surface
 * or Shaded 3D Fluid Particles, zero-copy on Vulkan & OpenGL). */
void flip_fluid_viewport_composite(Span<FlipFluidViewportEntry> entries,
                                   const View &view,
                                   gpu::Texture *target_color_tx,
                                   gpu::Texture *scene_depth_tx,
                                   const Scene *scene,
                                   bool alpha_is_transmittance,
                                   bool reversed_z);

/** Free static GPU interop resources cleanly before Vulkan/OpenGL context destruction. */
void flip_fluid_viewport_free();

}  // namespace draw
}  // namespace blender
