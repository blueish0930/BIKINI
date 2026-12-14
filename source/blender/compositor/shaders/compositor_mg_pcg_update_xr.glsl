/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_mg_pcg_update_xr)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(x_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float alpha = pcg_scalars[4];
  float x_new = texture_load(x_tx, texel).x + alpha * texture_load(p_tx, texel).x;
  float r_new = texture_load(r_tx, texel).x - alpha * texture_load(ap_tx, texel).x;
  imageStore(x_img, texel, float4(x_new, 0.0f, 0.0f, 1.0f));
  imageStore(r_img, texel, float4(r_new, 0.0f, 0.0f, 1.0f));
  imageStore(neg_r_img, texel, float4(-r_new, 0.0f, 0.0f, 1.0f));
}
