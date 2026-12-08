/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_sim_mask_scalar)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(output_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }
  float solid = texture_load(solid_tx, texel).x;
  float air = texture_load(air_tx, texel).x;
  float value = texture_load(input_tx, texel).x;
  bool is_solid = solid > 0.5f;
  bool is_air = (!is_solid) && (air > 0.5f);
  if (mode == 0 && (is_solid || is_air)) {
    value = 0.0f;
  }
  else if (mode == 1 && is_air) {
    value = 0.0f;
  }
  else if (mode == 2 && is_solid) {
    value = 0.0f;
  }
  else if (mode == 3) {
    /* Smoothly zero vorticity around solid obstacles (2px isotropic halo) so wall-adjacent
     * staircase velocity gradients never inject speckled confinement noise. */
    float max_near = 0.0f;
    float w_sum = 0.0f;
    float s_blur = 0.0f;
    for (int dy = -2; dy <= 2; dy++) {
      for (int dx = -2; dx <= 2; dx++) {
        int2 p = clamp(texel + int2(dx, dy), int2(0), size - int2(1));
        float s = clamp(texture_load(solid_tx, p).x, 0.0f, 1.0f);
        float d2 = float(dx * dx + dy * dy);
        if (d2 <= 2.1f) {
          max_near = max(max_near, s);
        }
        float w = exp(-d2 * 0.45f);
        s_blur += s * w;
        w_sum += w;
      }
    }
    s_blur /= max(w_sum, 1e-5f);
    float mask = clamp(1.0f - max(max(solid, max_near * 0.85f), s_blur * 1.45f), 0.0f, 1.0f);
    value *= mask;
  }
  imageStore(output_img, texel, float4(value, 0.0f, 0.0f, 1.0f));
}
