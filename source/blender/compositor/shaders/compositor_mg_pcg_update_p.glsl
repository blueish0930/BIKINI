/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_mg_pcg_update_p)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(p_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float beta = pcg_scalars[3];
  float z_val = texture_load(z_tx, texel).x;
  float p_val = texture_load(p_tx, texel).x;
  imageStore(p_img, texel, float4(z_val + beta * p_val, 0.0f, 0.0f, 1.0f));
}
