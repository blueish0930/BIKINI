/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_compare_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_compare)

#include "gpu_shader_compositor_texture_utilities.glsl"

float4 sample_uv_nearest(sampler2D tx, float2 uv)
{
  int2 sz = texture_size(tx);
  int2 q = clamp(int2(floor(uv * float2(sz))), int2(0), max(sz - int2(1), int2(0)));
  return texture_load(tx, q);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, output_size))) {
    return;
  }

  float2 uv = (float2(texel) + float2(0.5f)) / float2(output_size);
  float4 col_a = sample_uv_nearest(image_a_tx, uv);
  float4 col_b = sample_uv_nearest(image_b_tx, uv);
  float4 out_col = col_a;

  if (compare_mode == 0) {
    /* Wipe: split line oriented by angle_rad at position (normalized so 0..1 sweeps full frame). */
    float2 dir = float2(cos(angle_rad), sin(angle_rad));
    float max_proj = abs(dir.x) + abs(dir.y);
    float proj = dot(uv - float2(0.5f), dir) / max(max_proj, 1.0e-5f) + 0.5f;
    out_col = (proj <= position) ? col_a : col_b;
  }
  else if (compare_mode == 1) {
    /* Side by Side split at position. */
    float split = clamp(position, 1.0e-4f, 1.0f - 1.0e-4f);
    if (uv.x < split) {
      out_col = sample_uv_nearest(image_a_tx, float2(uv.x / split, uv.y));
    }
    else {
      out_col = sample_uv_nearest(image_b_tx, float2((uv.x - split) / (1.0f - split), uv.y));
    }
  }
  else {
    /* Checker: factor uniform carries Size (grid divisions across image). */
    float tiles = max(round(factor), 1.0f);
    int2 cell = int2(floor(uv * tiles));
    bool pick_a = ((cell.x + cell.y) & 1) == 0;
    out_col = pick_a ? col_a : col_b;
  }

  imageStore(result_img, texel, out_col);
}
