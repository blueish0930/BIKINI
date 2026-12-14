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
  /* Exact transpose R = P^T of clamped cell-centered bilinear prolongation.
   * Solid cells already carry residual = 0 from compositor_non_divergent_residual. */
  float w1d[4];
  w1d[0] = 0.25f;
  w1d[1] = 0.75f;
  w1d[2] = 0.75f;
  w1d[3] = 0.25f;

  float sum_v = 0.0f;
  for (int dj = 0; dj < 4; dj++) {
    int dy = dj - 1;
    int fy = texel.y * 2 + dy;
    if (fy < 0 || fy >= fine_sz.y) {
      continue;
    }
    float wy = w1d[dj];
    if (dy == 0 && texel.y == 0) {
      wy = 1.0f;
    }
    else if (dy == 1 && texel.y == coarse_sz.y - 1) {
      wy = 1.0f;
    }
    for (int di = 0; di < 4; di++) {
      int dx = di - 1;
      int fx = texel.x * 2 + dx;
      if (fx < 0 || fx >= fine_sz.x) {
        continue;
      }
      float wx = w1d[di];
      if (dx == 0 && texel.x == 0) {
        wx = 1.0f;
      }
      else if (dx == 1 && texel.x == coarse_sz.x - 1) {
        wx = 1.0f;
      }
      sum_v += (wx * wy) * texture_load(fine_tx, int2(fx, fy)).x;
    }
  }

  imageStore(coarse_img, texel, float4(sum_v * rhs_scale, 0.0f, 0.0f, 1.0f));
}
