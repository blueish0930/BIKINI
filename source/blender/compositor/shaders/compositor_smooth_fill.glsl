/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_smooth_fill_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_smooth_fill)

#include "gpu_shader_compositor_texture_utilities.glsl"

float4 sample_bilinear_clamped(sampler2D tx, float2 uv, int2 sz)
{
  float2 fc = uv * float2(sz) - float2(0.5f);
  int2 p0 = int2(floor(fc));
  float2 f = fract(fc);
  int2 max_p = sz - int2(1);
  float4 c00 = texelFetch(tx, clamp(p0, int2(0), max_p), 0);
  float4 c10 = texelFetch(tx, clamp(p0 + int2(1, 0), int2(0), max_p), 0);
  float4 c01 = texelFetch(tx, clamp(p0 + int2(0, 1), int2(0), max_p), 0);
  float4 c11 = texelFetch(tx, clamp(p0 + int2(1, 1), int2(0), max_p), 0);
  return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, domain_size))) {
    return;
  }

  /* Pass 0: Prepare level 0 — valid = (mask <= 0.5 ? 1.0 : 0.0). */
  if (pass_mode == 0) {
    float hole = texture_load(mask_tx, texel).x;
    float valid = (hole <= 0.5f) ? 1.0f : 0.0f;
    float4 col = texture_load(src_tx, texel);
    imageStore(output_img, texel, (valid > 0.5f) ? col : float4(0.0f));
    imageStore(valid_out_img, texel, float4(valid));
    return;
  }

  /* Pass 1: Pull (downsample 2x2) weighted by validity. */
  if (pass_mode == 1) {
    int2 base = texel * 2;
    int2 max_p = aux_size - int2(1);
    float4 sum_col = float4(0.0f);
    float sum_w = 0.0f;
    for (int dy = 0; dy < 2; dy++) {
      for (int dx = 0; dx < 2; dx++) {
        int2 q = clamp(base + int2(dx, dy), int2(0), max_p);
        float w = texelFetch(mask_tx, q, 0).x;
        if (w > 0.001f) {
          sum_col += texelFetch(src_tx, q, 0) * w;
          sum_w += w;
        }
      }
    }
    if (sum_w > 0.001f) {
      imageStore(output_img, texel, sum_col / sum_w);
      imageStore(valid_out_img, texel, float4(1.0f));
    }
    else {
      imageStore(output_img, texel, float4(0.0f));
      imageStore(valid_out_img, texel, float4(0.0f));
    }
    return;
  }

  /* Pass 2: Push (upsample) — fill invalid pixels from coarse_tx. */
  if (pass_mode == 2) {
    float valid = texture_load(mask_tx, texel).x;
    if (valid > 0.5f) {
      imageStore(output_img, texel, texture_load(src_tx, texel));
      imageStore(valid_out_img, texel, float4(1.0f));
      return;
    }
    float2 uv = (float2(texel) + float2(0.5f)) / float2(domain_size);
    float4 coarse_col = sample_bilinear_clamped(coarse_tx, uv, aux_size);
    imageStore(output_img, texel, coarse_col);
    imageStore(valid_out_img, texel, float4(1.0f));
    return;
  }

  /* Pass 3: Harmonic Red-Black SOR relaxation inside hole (valid <= 0.5). */
  if (pass_mode == 3) {
    float valid = texture_load(mask_tx, texel).x;
    float4 c = texture_load(src_tx, texel);
    if (valid > 0.5f) {
      imageStore(output_img, texel, c);
      return;
    }
    if (rb_phase == 1 && ((texel.x + texel.y) & 1) != 0) {
      imageStore(output_img, texel, c);
      return;
    }
    if (rb_phase == 2 && ((texel.x + texel.y) & 1) == 0) {
      imageStore(output_img, texel, c);
      return;
    }
    int2 max_p = domain_size - int2(1);
    float4 cl = texelFetch(src_tx, clamp(texel + int2(-1, 0), int2(0), max_p), 0);
    float4 cr = texelFetch(src_tx, clamp(texel + int2(1, 0), int2(0), max_p), 0);
    float4 cd = texelFetch(src_tx, clamp(texel + int2(0, -1), int2(0), max_p), 0);
    float4 cu = texelFetch(src_tx, clamp(texel + int2(0, 1), int2(0), max_p), 0);
    float4 avg = 0.25f * (cl + cr + cd + cu);
    imageStore(output_img, texel, mix(c, avg, omega));
    return;
  }
}
