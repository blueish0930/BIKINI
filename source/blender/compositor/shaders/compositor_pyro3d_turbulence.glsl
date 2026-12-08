/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_turbulence)

float turb_hash31(int3 p)
{
  uint n = uint(p.x) * 374761393u + uint(p.y) * 668265263u + uint(p.z) * 2147483647u;
  n = (n ^ (n >> 13u)) * 1274126177u;
  n = n ^ (n >> 16u);
  return float(n & 0x00FFFFFFu) / 16777215.0f;
}

float turb_noise(float3 p)
{
  int3 i = int3(floor(p));
  float3 f = fract(p);
  float3 u = f * f * (3.0f - 2.0f * f);

  float n000 = turb_hash31(i + int3(0, 0, 0));
  float n100 = turb_hash31(i + int3(1, 0, 0));
  float n010 = turb_hash31(i + int3(0, 1, 0));
  float n110 = turb_hash31(i + int3(1, 1, 0));
  float n001 = turb_hash31(i + int3(0, 0, 1));
  float n101 = turb_hash31(i + int3(1, 0, 1));
  float n011 = turb_hash31(i + int3(0, 1, 1));
  float n111 = turb_hash31(i + int3(1, 1, 1));

  float nx00 = mix(n000, n100, u.x);
  float nx10 = mix(n010, n110, u.x);
  float nx01 = mix(n001, n101, u.x);
  float nx11 = mix(n011, n111, u.x);
  return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z) * 2.0f - 1.0f;
}

float3 turb_potential(float3 p)
{
  return float3(turb_noise(p + float3(17.3f, 0.0f, 0.0f)),
                turb_noise(p + float3(0.0f, 43.1f, 0.0f)),
                turb_noise(p + float3(0.0f, 0.0f, 71.7f)));
}

float3 turb_curl(float3 p)
{
  const float e = 0.08f;
  float3 px1 = turb_potential(p + float3(e, 0.0f, 0.0f));
  float3 px0 = turb_potential(p - float3(e, 0.0f, 0.0f));
  float3 py1 = turb_potential(p + float3(0.0f, e, 0.0f));
  float3 py0 = turb_potential(p - float3(0.0f, e, 0.0f));
  float3 pz1 = turb_potential(p + float3(0.0f, 0.0f, e));
  float3 pz0 = turb_potential(p - float3(0.0f, 0.0f, e));

  float inv2e = 1.0f / (2.0f * e);
  float cx = (py1.z - py0.z - (pz1.y - pz0.y)) * inv2e;
  float cy = (pz1.x - pz0.x - (px1.z - px0.z)) * inv2e;
  float cz = (px1.y - px0.y - (py1.x - py0.x)) * inv2e;
  return float3(cx, cy, cz);
}

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(velocity_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float3 v = texelFetch(velocity_tx, texel, 0).xyz;
  float strength_dt = turb_params.x;
  float scale = max(turb_params.y, 0.05f);
  float roughness = clamp(turb_params.z, 0.0f, 1.0f);
  float time_val = turb_params.w;

  float ctrl = 1.0f;
  if (control_mode != 0) {
    ctrl = clamp(texelFetch(control_tx, texel, 0).x, 0.0f, 2.0f);
  }
  if (ctrl <= 1e-4f || abs(strength_dt) <= 1e-7f) {
    imageStore(velocity_img, texel, float4(v, 0.0f));
    return;
  }

  float3 pos = (float3(texel) + 0.5f) / float3(size);
  float3 p = pos * scale + float3(0.0f, -time_val * 0.65f, time_val * 0.37f);

  float3 curl_acc = float3(0.0f);
  float amp = 1.0f;
  float norm_sum = 0.0f;
  int oct = clamp(octaves, 1, 6);
  for (int i = 0; i < oct; i++) {
    curl_acc += turb_curl(p) * amp;
    norm_sum += amp;
    p = p * 2.03f + float3(11.3f, 23.7f, 37.9f);
    amp *= max(roughness, 0.1f);
  }
  if (norm_sum > 1e-5f) {
    curl_acc /= norm_sum;
  }

  v += curl_acc * (strength_dt * ctrl * 0.35f);
  imageStore(velocity_img, texel, float4(v, 0.0f));
}
