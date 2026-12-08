/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_non_divergent_residual)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(residual_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float4 w = texture_load(weights_tx, texel);
  float diag = w.x + w.y + w.z + w.w;
  if (diag < 1e-4f) {
    imageStore(residual_img, texel, float4(0.0f));
    return;
  }

  float pC = texture_load(pressure_tx, texel).x;
  float sum_p = 0.0f;
  if (texel.x > 0 && w.x > 0.0f) {
    sum_p += w.x * texture_load(pressure_tx, int2(texel.x - 1, texel.y)).x;
  }
  if (texel.x < size.x - 1 && w.y > 0.0f) {
    sum_p += w.y * texture_load(pressure_tx, int2(texel.x + 1, texel.y)).x;
  }
  if (texel.y > 0 && w.z > 0.0f) {
    sum_p += w.z * texture_load(pressure_tx, int2(texel.x, texel.y - 1)).x;
  }
  if (texel.y < size.y - 1 && w.w > 0.0f) {
    sum_p += w.w * texture_load(pressure_tx, int2(texel.x, texel.y + 1)).x;
  }

  float rhs = texture_load(rhs_tx, texel).x;
  float lap_p = sum_p - diag * pC;
  float res = rhs - lap_p;
  imageStore(residual_img, texel, float4(res, 0.0f, 0.0f, 1.0f));
}
