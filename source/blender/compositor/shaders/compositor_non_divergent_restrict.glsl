/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_non_divergent_restrict)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 coarse_sz = imageSize(coarse_img);
  if (any(greaterThanEqual(texel, coarse_sz))) {
    return;
  }

  int2 fine_sz = texture_size(fine_tx);
  int2 base = texel * 2;
  float sum_v = 0.0f;
  if (base.x < fine_sz.x && base.y < fine_sz.y) {
    sum_v += texture_load(fine_tx, base).x;
  }
  if (base.x + 1 < fine_sz.x && base.y < fine_sz.y) {
    sum_v += texture_load(fine_tx, int2(base.x + 1, base.y)).x;
  }
  if (base.x < fine_sz.x && base.y + 1 < fine_sz.y) {
    sum_v += texture_load(fine_tx, int2(base.x, base.y + 1)).x;
  }
  if (base.x + 1 < fine_sz.x && base.y + 1 < fine_sz.y) {
    sum_v += texture_load(fine_tx, int2(base.x + 1, base.y + 1)).x;
  }

  imageStore(coarse_img, texel, float4(sum_v * rhs_scale, 0.0f, 0.0f, 1.0f));
}
