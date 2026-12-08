/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_streak_blur_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_streak_blur)

#include "gpu_shader_compositor_texture_utilities.glsl"

float4 bilinear_clamped(sampler2D img_tx, float2 uv, int2 img_size)
{
  if (input_is_single != 0) {
    return texelFetch(img_tx, int2(0), 0);
  }
  float2 pos = uv * float2(img_size) - float2(0.5f);
  int2 p0 = int2(floor(pos));
  float2 f = pos - float2(p0);
  float4 c00 = texelFetch(img_tx, clamp(p0, int2(0), img_size - int2(1)), 0);
  float4 c10 = texelFetch(img_tx, clamp(p0 + int2(1, 0), int2(0), img_size - int2(1)), 0);
  float4 c01 = texelFetch(img_tx, clamp(p0 + int2(0, 1), int2(0), img_size - int2(1)), 0);
  float4 c11 = texelFetch(img_tx, clamp(p0 + int2(1, 1), int2(0), img_size - int2(1)), 0);
  return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, output_size))) {
    return;
  }

  int2 src_size = texture_size(source_tx);
  float2 uv = (float2(texel) + float2(0.5f)) / float2(output_size);
  int count = clamp(sample_count, 1, 128);
  float2 step_uv = streak_dir * (streak_length / float(count));

  float4 base_col = bilinear_clamped(source_tx, uv, src_size);
  float4 accum = float4(0.0f);
  float weight_sum = 0.0f;

  for (int i = -count; i <= count; i++) {
    float dist_norm = abs(float(i)) / float(count);
    float w = pow(clamp(decay, 0.01f, 1.0f), dist_norm * 4.0f);
    float4 c = bilinear_clamped(source_tx, uv + step_uv * float(i), src_size);
    if (threshold > 0.0f) {
      float lum = dot(c.rgb, float3(0.2126f, 0.7152f, 0.0722f));
      float keep = max(lum - threshold, 0.0f) / max(lum, 1.0e-5f);
      c.rgb *= keep;
    }
    accum += c * w;
    weight_sum += w;
  }

  float4 blurred = accum / max(weight_sum, 1.0e-5f);
  if (threshold > 0.0f) {
    imageStore(result_img, texel, float4(base_col.rgb + blurred.rgb, base_col.a));
  }
  else {
    imageStore(result_img, texel, blurred);
  }
}
