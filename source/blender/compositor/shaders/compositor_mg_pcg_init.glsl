/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_mg_pcg_init)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(x_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float4 w = texture_load(weights_tx, texel);
  float diag = w.x + w.y + w.z + w.w;
  if (diag < 1e-4f) {
    imageStore(x_img, texel, float4(0.0f));
    imageStore(r_img, texel, float4(0.0f));
    imageStore(neg_r_img, texel, float4(0.0f));
    imageStore(p_img, texel, float4(0.0f));
    return;
  }

  float xC = (use_warm != 0) ? (texture_load(warm_tx, texel).x * warm_scale) : 0.0f;
  float ax = 0.0f;
  if (use_warm != 0) {
    float sum_x = 0.0f;
    if (texel.x > 0 && w.x > 0.0f) {
      sum_x += w.x * texture_load(warm_tx, int2(texel.x - 1, texel.y)).x * warm_scale;
    }
    if (texel.x < size.x - 1 && w.y > 0.0f) {
      sum_x += w.y * texture_load(warm_tx, int2(texel.x + 1, texel.y)).x * warm_scale;
    }
    if (texel.y > 0 && w.z > 0.0f) {
      sum_x += w.z * texture_load(warm_tx, int2(texel.x, texel.y - 1)).x * warm_scale;
    }
    if (texel.y < size.y - 1 && w.w > 0.0f) {
      sum_x += w.w * texture_load(warm_tx, int2(texel.x, texel.y + 1)).x * warm_scale;
    }
    ax = diag * xC - sum_x;
  }

  /* Solve A x = -div where A = -L is SPD: r0 = (-div) - A x0. */
  float div_val = texture_load(div_tx, texel).x;
  float r0 = (-div_val) - ax;
  imageStore(x_img, texel, float4(xC, 0.0f, 0.0f, 1.0f));
  imageStore(r_img, texel, float4(r0, 0.0f, 0.0f, 1.0f));
  imageStore(neg_r_img, texel, float4(-r0, 0.0f, 0.0f, 1.0f));
  imageStore(p_img, texel, float4(0.0f));
}
