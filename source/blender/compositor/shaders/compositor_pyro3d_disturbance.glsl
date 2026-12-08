/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_disturbance)

float dist_hash31(int3 p, float seed)
{
  uint n = uint(p.x) * 374761393u + uint(p.y) * 668265263u + uint(p.z) * 2147483647u +
           uint(int(seed * 113.0f)) * 1597334677u;
  n = (n ^ (n >> 13u)) * 1274126177u;
  n = n ^ (n >> 16u);
  return float(n & 0x00FFFFFFu) / 16777215.0f;
}

float dist_noise(float3 p, float seed)
{
  int3 i = int3(floor(p));
  float3 f = fract(p);
  float3 u = f * f * (3.0f - 2.0f * f);

  float n000 = dist_hash31(i + int3(0, 0, 0), seed);
  float n100 = dist_hash31(i + int3(1, 0, 0), seed);
  float n010 = dist_hash31(i + int3(0, 1, 0), seed);
  float n110 = dist_hash31(i + int3(1, 1, 0), seed);
  float n001 = dist_hash31(i + int3(0, 0, 1), seed);
  float n101 = dist_hash31(i + int3(1, 0, 1), seed);
  float n011 = dist_hash31(i + int3(0, 1, 1), seed);
  float n111 = dist_hash31(i + int3(1, 1, 1), seed);

  float nx00 = mix(n000, n100, u.x);
  float nx10 = mix(n010, n110, u.x);
  float nx01 = mix(n001, n101, u.x);
  float nx11 = mix(n011, n111, u.x);
  return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z) * 2.0f - 1.0f;
}

float3 dist_jitter_hat(float3 p, float seed)
{
  float3 p1 = p * 2.09f + float3(19.7f, 37.3f, 61.1f);
  float3 j0 = float3(dist_noise(p + float3(13.1f, 0.0f, 0.0f), seed),
                     dist_noise(p + float3(0.0f, 29.7f, 0.0f), seed + 5.3f),
                     dist_noise(p + float3(0.0f, 0.0f, 53.9f), seed + 11.7f));
  float3 j1 = float3(dist_noise(p1 + float3(13.1f, 0.0f, 0.0f), seed + 17.0f),
                     dist_noise(p1 + float3(0.0f, 29.7f, 0.0f), seed + 23.3f),
                     dist_noise(p1 + float3(0.0f, 0.0f, 53.9f), seed + 31.7f));
  float3 j = 0.68f * j0 + 0.32f * j1;
  float l2 = dot(j, j);
  if (l2 > 1e-8f) {
    return j * inversesqrt(l2);
  }
  return float3(0.0f, 1.0f, 0.0f);
}

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(velocity_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float3 v = texelFetch(velocity_tx, texel, 0).xyz;
  float strength = disturb_params.x;
  float scale = max(disturb_params.y, 0.1f);
  float seed = disturb_params.z;
  float dt = disturb_params.w;

  float ctrl = 1.0f;
  if (control_mode != 0) {
    ctrl = clamp(texelFetch(control_tx, texel, 0).x, 0.0f, 2.0f);
  }
  if (ctrl <= 1e-4f || abs(strength) <= 1e-7f || dt <= 0.0f) {
    imageStore(velocity_img, texel, float4(v, 0.0f));
    return;
  }

  float3 pos = (float3(texel) + 0.5f) / float3(size);
  float3 hat = dist_jitter_hat(pos * scale, seed);

  if (rotate_only != 0) {
    /* Houdini gasDisturb2.cl rotateTo(): conserve speed, rotate direction toward 3D disturbance. */
    float speed = length(v);
    if (speed > 1e-5f) {
      float blend = clamp(strength * ctrl * dt * 0.45f, 0.0f, 0.85f);
      float3 dir = v / speed;
      float3 rotated = mix(dir, hat, blend);
      float rlen = length(rotated);
      if (rlen > 1e-5f) {
        v = (rotated / rlen) * speed;
      }
    }
  }
  else {
    v += hat * (strength * ctrl * dt);
  }

  imageStore(velocity_img, texel, float4(v, 0.0f));
}
