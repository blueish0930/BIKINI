/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_eikonal_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_eikonal)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, domain_size))) {
    return;
  }

  /* Pass 0: Initialize T = 0 on source mask (> 0.5), else large sentinel. */
  if (pass_mode == 0) {
    float src = texture_load(source_tx, texel).x;
    float t0 = (src > 0.5f) ? 0.0f : 1.0e6f;
    imageStore(output_img, texel, float4(t0));
    return;
  }

  /* Pass 1: Godunov upwind Eikonal update |grad(T)| = 1 / speed. */
  if (pass_mode == 1) {
    float src = texture_load(source_tx, texel).x;
    if (src > 0.5f) {
      imageStore(output_img, texel, float4(0.0f));
      return;
    }

    int2 max_p = domain_size - int2(1);
    float t_cur = texelFetch(dist_tx, texel, 0).x;
    float t_l = texelFetch(dist_tx, clamp(texel + int2(-1, 0), int2(0), max_p), 0).x;
    float t_r = texelFetch(dist_tx, clamp(texel + int2(1, 0), int2(0), max_p), 0).x;
    float t_d = texelFetch(dist_tx, clamp(texel + int2(0, -1), int2(0), max_p), 0).x;
    float t_u = texelFetch(dist_tx, clamp(texel + int2(0, 1), int2(0), max_p), 0).x;

    float tx = min(t_l, t_r);
    float ty = min(t_d, t_u);
    float a = min(tx, ty);
    float b = max(tx, ty);

    float spd = max(texture_load(speed_tx, texel).x, 1.0e-4f);
    float inv_spd = 1.0f / spd;

    float t_new;
    if (b - a >= inv_spd) {
      t_new = a + inv_spd;
    }
    else {
      float disc = max(0.0f, 2.0f * inv_spd * inv_spd - (a - b) * (a - b));
      t_new = 0.5f * (a + b + sqrt(disc));
    }

    imageStore(output_img, texel, float4(min(t_cur, t_new)));
    return;
  }

  /* Pass 2: Finalize — replace unreached sentinel with 0.0. */
  float t_val = texelFetch(dist_tx, texel, 0).x;
  imageStore(output_img, texel, float4((t_val > 5.0e5f) ? 0.0f : t_val));
}
