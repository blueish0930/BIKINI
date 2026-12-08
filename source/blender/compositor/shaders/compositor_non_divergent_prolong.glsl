/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_non_divergent_prolong)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 fine_sz = imageSize(out_fine_img);
  if (any(greaterThanEqual(texel, fine_sz))) {
    return;
  }

  float4 w = texture_load(weights_tx, texel);
  if (w.x + w.y + w.z + w.w < 1e-4f) {
    imageStore(out_fine_img, texel, float4(0.0f));
    return;
  }

  float fine_val = texture_load(fine_tx, texel).x;
  int2 coarse_sz = texture_size(coarse_tx);
  int2 c_texel = (coarse_sz.x == fine_sz.x && coarse_sz.y == fine_sz.y) ?
                     texel :
                     min(texel / 2, max(coarse_sz - int2(1), int2(0)));
  float coarse_val = texture_load(coarse_tx, c_texel).x;
  imageStore(out_fine_img, texel, float4(fine_val + alpha * coarse_val, 0.0f, 0.0f, 1.0f));
}
