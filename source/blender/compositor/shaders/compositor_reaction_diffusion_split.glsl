/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_reaction_diffusion_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_reaction_diffusion_split)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 a_sz = imageSize(a_img);
  int2 b_sz = imageSize(b_img);
  int2 max_sz = max(a_sz, b_sz);
  if (any(greaterThanEqual(texel, max_sz))) {
    return;
  }

  float2 ab = texture_load(state_tx, texel).rg;
  if (all(lessThan(texel, a_sz))) {
    imageStore(a_img, texel, float4(ab.x, 0.0f, 0.0f, 1.0f));
  }
  if (all(lessThan(texel, b_sz))) {
    imageStore(b_img, texel, float4(ab.y, 0.0f, 0.0f, 1.0f));
  }
}
