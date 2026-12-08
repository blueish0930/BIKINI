/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_swirl_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_swirl)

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

  float2 uv = (float2(texel) + float2(0.5f)) / float2(output_size);
  float2 delta = uv - center_uv;
  float dist = length(delta);

  float2 src_uv = uv;
  if (dist < radius && radius > 1.0e-5f) {
    float t = clamp(1.0f - dist / radius, 0.0f, 1.0f);
    float theta = swirl_angle * pow(t, max(falloff_exp, 0.01f));
    float c = cos(theta);
    float s = sin(theta);
    float2 rot = float2(delta.x * c - delta.y * s, delta.x * s + delta.y * c);
    src_uv = center_uv + rot;
  }

  int2 src_size = texture_size(source_tx);
  imageStore(result_img, texel, bilinear_clamped(source_tx, src_uv, src_size));
}
