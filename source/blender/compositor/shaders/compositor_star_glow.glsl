/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_star_glow_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_star_glow)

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

float3 extract_bright(float3 rgb, float thresh)
{
  float lum = dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
  float keep = max(lum - thresh, 0.0f) / max(lum, 1.0e-5f);
  return rgb * keep;
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, output_size))) {
    return;
  }

  const float two_pi = 6.283185307179586f;
  int2 src_size = texture_size(source_tx);
  float2 uv = (float2(texel) + float2(0.5f)) / float2(output_size);
  float4 base_col = bilinear_clamped(source_tx, uv, src_size);

  int rays = clamp(ray_count, 2, 16);
  const int taps = 16;
  float3 glow = float3(0.0f);
  float weight_total = 0.0f;

  for (int r = 0; r < rays; r++) {
    float theta = angle_offset + (two_pi * float(r)) / float(rays);
    float2 dir = float2(cos(theta), sin(theta));
    float2 step_uv = dir * (ray_length / float(taps));

    for (int i = 1; i <= taps; i++) {
      float t = float(i) / float(taps);
      float w = pow(clamp(decay, 0.01f, 0.999f), t * 6.0f);
      float3 c = bilinear_clamped(source_tx, uv + step_uv * float(i), src_size).rgb;
      glow += extract_bright(c, threshold) * w;
      weight_total += w;
    }
  }

  float3 star = (glow / max(weight_total, 1.0e-5f)) * intensity * float(rays);
  float3 out_rgb = mix(base_col.rgb, base_col.rgb + star, clamp(mix_factor, 0.0f, 1.0f));
  imageStore(result_img, texel, float4(out_rgb, base_col.a));
}
