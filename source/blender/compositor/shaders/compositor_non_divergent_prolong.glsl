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
  float coarse_val = 0.0f;
  if (coarse_sz.x == fine_sz.x && coarse_sz.y == fine_sz.y) {
    coarse_val = texture_load(coarse_tx, texel).x;
  }
  else {
    /* Clamped cell-centered bilinear prolongation (McAdams et al. 2010),
     * exact transpose of 4x4 full-weighting restriction in compositor_non_divergent_restrict. */
    float cx = 0.5f * float(texel.x) - 0.25f;
    float cy = 0.5f * float(texel.y) - 0.25f;
    int x0 = int(floor(cx));
    int y0 = int(floor(cy));
    float fx = cx - float(x0);
    float fy = cy - float(y0);
    int x0c = clamp(x0, 0, max(coarse_sz.x - 1, 0));
    int x1c = clamp(x0 + 1, 0, max(coarse_sz.x - 1, 0));
    int y0c = clamp(y0, 0, max(coarse_sz.y - 1, 0));
    int y1c = clamp(y0 + 1, 0, max(coarse_sz.y - 1, 0));
    float c00 = texture_load(coarse_tx, int2(x0c, y0c)).x;
    float c10 = texture_load(coarse_tx, int2(x1c, y0c)).x;
    float c01 = texture_load(coarse_tx, int2(x0c, y1c)).x;
    float c11 = texture_load(coarse_tx, int2(x1c, y1c)).x;
    coarse_val = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
  }
  imageStore(out_fine_img, texel, float4(fine_val + alpha * coarse_val, 0.0f, 0.0f, 1.0f));
}
