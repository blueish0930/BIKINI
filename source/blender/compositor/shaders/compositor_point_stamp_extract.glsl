/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_point_stamp_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_point_stamp_extract_float)

#include "gpu_shader_compositor_texture_utilities.glsl"

void extract_float()
{
  auto &sampler_in = sampler_get(compositor_point_stamp_extract_float, input_tx);
  auto &image_out = image_get(compositor_point_stamp_extract_float, output_img);
  const int2 texel = int2(gl_GlobalInvocationID.xy);
  const float4 c = texture_load(sampler_in, texel);
  const float inv_a = (c.w > 1e-8f) ? (1.0f / c.w) : 0.0f;
  imageStore(image_out, texel, float4(c.x * inv_a, 0.0f, 0.0f, 1.0f));
}

void extract_alpha()
{
  auto &sampler_in = sampler_get(compositor_point_stamp_extract_alpha, input_tx);
  auto &image_out = image_get(compositor_point_stamp_extract_alpha, output_img);
  const int2 texel = int2(gl_GlobalInvocationID.xy);
  const float4 c = texture_load(sampler_in, texel);
  imageStore(image_out, texel, float4(c.w, 0.0f, 0.0f, 1.0f));
}

void extract_float2()
{
  auto &sampler_in = sampler_get(compositor_point_stamp_extract_float2, input_tx);
  auto &image_out = image_get(compositor_point_stamp_extract_float2, output_img);
  const int2 texel = int2(gl_GlobalInvocationID.xy);
  const float4 c = texture_load(sampler_in, texel);
  const float inv_a = (c.w > 1e-8f) ? (1.0f / c.w) : 0.0f;
  imageStore(image_out, texel, float4(c.x * inv_a, c.y * inv_a, 0.0f, 1.0f));
}

void extract_float3()
{
  auto &sampler_in = sampler_get(compositor_point_stamp_extract_float3, input_tx);
  auto &image_out = image_get(compositor_point_stamp_extract_float3, output_img);
  const int2 texel = int2(gl_GlobalInvocationID.xy);
  const float4 c = texture_load(sampler_in, texel);
  const float inv_a = (c.w > 1e-8f) ? (1.0f / c.w) : 0.0f;
  imageStore(image_out, texel, float4(c.xyz * inv_a, 1.0f));
}

void extract_float4()
{
  auto &sampler_in = sampler_get(compositor_point_stamp_extract_float4, input_tx);
  auto &image_out = image_get(compositor_point_stamp_extract_float4, output_img);
  const int2 texel = int2(gl_GlobalInvocationID.xy);
  const float4 c = texture_load(sampler_in, texel);
  const float inv_a = (c.w > 1e-8f) ? (1.0f / c.w) : 0.0f;
  imageStore(image_out, texel, float4(c.xyz * inv_a, c.w));
}

void extract_int()
{
  auto &sampler_in = sampler_get(compositor_point_stamp_extract_int, input_tx);
  auto &image_out = image_get(compositor_point_stamp_extract_int, output_img);
  const int2 texel = int2(gl_GlobalInvocationID.xy);
  const float4 c = texture_load(sampler_in, texel);
  const float inv_a = (c.w > 1e-8f) ? (1.0f / c.w) : 0.0f;
  imageStore(image_out, texel, int4(int(round(c.x * inv_a)), 0, 0, 1));
}
