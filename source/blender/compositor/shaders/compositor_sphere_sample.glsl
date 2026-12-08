/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_sphere_sample_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_sphere_sample)

#include "gpu_shader_compositor_texture_utilities.glsl"

float4 bilinear_env(sampler2D img_tx, float2 uv, int2 img_size)
{
  if (input_is_single != 0) {
    return texelFetch(img_tx, int2(0), 0);
  }
  float2 pos = uv * float2(img_size) - float2(0.5f);
  int2 p0 = int2(floor(pos));
  float2 f = pos - float2(p0);

  int x0 = ((p0.x % img_size.x) + img_size.x) % img_size.x;
  int x1 = (((p0.x + 1) % img_size.x) + img_size.x) % img_size.x;
  int y0 = clamp(p0.y, 0, img_size.y - 1);
  int y1 = clamp(p0.y + 1, 0, img_size.y - 1);

  float4 c00 = texelFetch(img_tx, int2(x0, y0), 0);
  float4 c10 = texelFetch(img_tx, int2(x1, y0), 0);
  float4 c01 = texelFetch(img_tx, int2(x0, y1), 0);
  float4 c11 = texelFetch(img_tx, int2(x1, y1), 0);
  return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, output_size))) {
    return;
  }

  const float pi = 3.141592653589793f;
  const float two_pi = 6.283185307179586f;

  float3 dir;
  if (dir_is_single != 0) {
    /* Generate equirectangular sphere direction from domain UV. */
    float2 uv = (float2(texel) + float2(0.5f)) / float2(output_size);
    float phi = (uv.x - 0.5f) * two_pi;
    float theta = (uv.y - 0.5f) * pi;
    float ct = cos(theta);
    dir = float3(ct * cos(phi), ct * sin(phi), sin(theta));
  }
  else {
    float3 raw_dir = texture_load(dir_tx, texel).xyz;
    float len_sq = dot(raw_dir, raw_dir);
    dir = (len_sq > 1.0e-12f) ? (raw_dir * inversesqrt(len_sq)) : float3(0.0f, 0.0f, 1.0f);
  }

  float3x3 rot_mat = float3x3(rot_col0.xyz, rot_col1.xyz, rot_col2.xyz);
  dir = normalize(rot_mat * dir);

  float2 env_uv;
  if (projection_mode == 0) {
    /* Equirectangular: U = longitude, V = latitude. */
    float u = atan(dir.y, dir.x) / two_pi + 0.5f;
    float v = asin(clamp(dir.z, -1.0f, 1.0f)) / pi + 0.5f;
    env_uv = float2(u, v);
  }
  else if (projection_mode == 1) {
    /* Mirror Ball (reflection sphere facing +Y). */
    float3 d = normalize(dir + float3(0.0f, 1.0f, 0.0f));
    env_uv = float2(d.x * 0.5f + 0.5f, d.z * 0.5f + 0.5f);
  }
  else {
    /* Angular / Light Probe map. */
    float r_xy = length(float2(dir.x, dir.z));
    float r = (r_xy > 1.0e-6f) ? (acos(clamp(-dir.y, -1.0f, 1.0f)) / (two_pi * r_xy)) : 0.0f;
    env_uv = float2(0.5f + dir.x * r, 0.5f + dir.z * r);
  }

  int2 env_size = texture_size(env_tx);
  imageStore(result_img, texel, bilinear_env(env_tx, env_uv, env_size));
}
