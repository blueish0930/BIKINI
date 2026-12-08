/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_sim_curl)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(output_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  int2 vmax = max(texture_size(velocity_tx) - int2(1), int2(0));
  int2 pL = clamp(texel - int2(1, 0), int2(0), vmax);
  int2 pR = clamp(texel + int2(1, 0), int2(0), vmax);
  int2 pT = clamp(texel + int2(0, 1), int2(0), vmax);
  int2 pB = clamp(texel - int2(0, 1), int2(0), vmax);

  float L = texture_load(velocity_tx, pL).y;
  float R = texture_load(velocity_tx, pR).y;
  float T = texture_load(velocity_tx, pT).x;
  float B = texture_load(velocity_tx, pB).x;
  float vorticity = 0.5f * ((R - L) - (T - B));
  imageStore(output_img, texel, float4(vorticity, 0.0f, 0.0f, 1.0f));
}
