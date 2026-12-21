/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <memory>

#include "BLI_math_matrix_types.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"

#include "BKE_volume_grid.hh"

namespace blender {
struct Object;
struct Scene;
namespace gpu {
class Texture;
}
namespace draw {
class View;

struct PyroBrickViewportEntry {
  std::shared_ptr<const bke::volume_grid::VolumeGpuDisplaySource> source;
  float4x4 ob_to_world = float4x4::identity();
  bool has_material_override = false;
  bool has_bake_shading = false;
  bke::volume_grid::VolumeGpuShadingParams bake_shading{};
  float3 smoke_color = float3(0.031f, 0.030f, 0.028f);
  float density_scale = 39.0f;
  float shadow_density = 97.0f;
  float fire_intensity = 4.8f;
  float temp_scale = 0.548f;
  float scatter_glow = 0.85f;
  float scatter_radius = 0.095f;
  float ao = 1.25f;
  float steps = 176.0f;
};

/** Inspect `ob` (OB_VOLUME) and extract a direct CUDA sparse-brick entry if present.
 * When `prefer_material` is true (EEVEE / Material Preview), a Volume Shader material
 * (Principled Volume / Volume Scatter / Emission) overrides Pyro Lighting so Shader Editor
 * edits update live in Material Preview, EEVEE, and Cycles simultaneously. */
bool pyro_brick_try_extract(Object *ob,
                            PyroBrickViewportEntry &r_entry,
                            bool prefer_material = false);

/** Raymarch all sparse-brick pyro volumes directly onto `target_color_tx` with pixel-accurate
 * 3D depth occlusion from `scene_depth_tx`.
 * - `alpha_is_transmittance == true` for EEVEE (`combined_tx`, uses `GPU_BLEND_TRANSPARENCY`)
 * - `alpha_is_transmittance == false` for Workbench (`color_tx`, uses `GPU_BLEND_ALPHA_PREMULT`) */
void pyro_brick_viewport_composite(Span<PyroBrickViewportEntry> entries,
                                   const View &view,
                                   gpu::Texture *target_color_tx,
                                   gpu::Texture *scene_depth_tx,
                                   const Scene *scene,
                                   bool alpha_is_transmittance,
                                   bool reversed_z);

/** Free static GPU resources cleanly before Vulkan/OpenGL context destruction. */
void pyro_brick_viewport_free();

}  // namespace draw
}  // namespace blender
