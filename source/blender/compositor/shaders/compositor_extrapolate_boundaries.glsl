/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_extrapolate_boundaries_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_extrapolate_boundaries)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, domain_size))) {
    return;
  }

  /* Pass 0: Initialize color & validity from Image and Mask (or Image alpha). */
  if (pass_mode == 0) {
    float4 col = texture_load(src_tx, texel);
    float valid = (use_alpha_mask != 0) ? ((col.a > 1.0e-3f) ? 1.0f : 0.0f) :
                                          ((texture_load(valid_tx, texel).x > 0.5f) ? 1.0f : 0.0f);
    imageStore(output_img, texel, col);
    imageStore(valid_out_img, texel, float4(valid));
    return;
  }

  /* Pass 1: 1-pixel outward extrapolation step. */
  float cur_valid = texture_load(valid_tx, texel).x;
  float4 cur_col = texture_load(src_tx, texel);
  if (cur_valid > 0.5f) {
    imageStore(output_img, texel, cur_col);
    imageStore(valid_out_img, texel, float4(1.0f));
    return;
  }

  int2 max_p = domain_size - int2(1);
  float4 sum_col = float4(0.0f);
  float sum_w = 0.0f;
  float4 best_col = cur_col;
  float best_dist = 1.0e9f;

  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) {
        continue;
      }
      int2 q = texel + int2(dx, dy);
      if (any(lessThan(q, int2(0))) || any(greaterThan(q, max_p))) {
        continue;
      }
      float v = texelFetch(valid_tx, q, 0).x;
      if (v <= 0.5f) {
        continue;
      }
      float4 c = texelFetch(src_tx, q, 0);
      float d = sqrt(float(dx * dx + dy * dy));
      float w = 1.0f / d;

      if (extrap_mode == 0) {
        /* Nearest valid neighbor (4-neighbors preferred over diagonals). */
        if (d < best_dist) {
          best_dist = d;
          best_col = c;
        }
        sum_w += 1.0f;
      }
      else if (extrap_mode == 1) {
        /* Smooth distance-weighted average. */
        sum_col += c * w;
        sum_w += w;
      }
      else {
        /* Linear gradient extrapolation: c_q + (c_q - c_{q+dir}) if q+dir is valid. */
        int2 q2 = q + int2(dx, dy);
        float4 pred = c;
        if (!any(lessThan(q2, int2(0))) && !any(greaterThan(q2, max_p))) {
          float v2 = texelFetch(valid_tx, q2, 0).x;
          if (v2 > 0.5f) {
            float4 c2 = texelFetch(src_tx, q2, 0);
            pred = c + 0.5f * (c - c2);
          }
        }
        sum_col += pred * w;
        sum_w += w;
      }
    }
  }

  if (sum_w > 0.0f) {
    float4 out_col = (extrap_mode == 0) ? best_col : (sum_col / sum_w);
    imageStore(output_img, texel, out_col);
    imageStore(valid_out_img, texel, float4(1.0f));
  }
  else {
    imageStore(output_img, texel, cur_col);
    imageStore(valid_out_img, texel, float4(0.0f));
  }
}
