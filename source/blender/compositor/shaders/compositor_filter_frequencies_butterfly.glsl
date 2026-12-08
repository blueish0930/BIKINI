/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_filter_frequencies_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_filter_frequencies_butterfly)

#include "gpu_shader_compositor_texture_utilities.glsl"

float2 cmul_2d(float2 a, float2 b)
{
  return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, fft_size))) {
    return;
  }

  int n = (axis_y != 0) ? fft_size.y : fft_size.x;
  int k = (axis_y != 0) ? texel.y : texel.x;

  int h = 1 << stage_idx;
  int q = k & (h - 1);
  int p = k >> (stage_idx + 1);
  int is_upper = (k >> stage_idx) & 1;

  int i0 = p * h + q;
  int i1 = i0 + (n >> 1);

  int2 coord0 = (axis_y != 0) ? int2(texel.x, i0) : int2(i0, texel.y);
  int2 coord1 = (axis_y != 0) ? int2(texel.x, i1) : int2(i1, texel.y);

  float4 v0 = texelFetch(fft_in_tx, coord0, 0);
  float4 v1 = texelFetch(fft_in_tx, coord1, 0);

  float angle = fft_sign * 3.141592653589793f * float(q) / float(h);
  float2 w = float2(cos(angle), sin(angle));

  float2 wb0 = cmul_2d(w, v1.xy);
  float2 wb1 = cmul_2d(w, v1.zw);

  float4 out_val;
  if (is_upper == 0) {
    out_val = float4(v0.xy + wb0, v0.zw + wb1);
  }
  else {
    out_val = float4(v0.xy - wb0, v0.zw - wb1);
  }
  imageStore(fft_out_img, texel, out_val);
}
