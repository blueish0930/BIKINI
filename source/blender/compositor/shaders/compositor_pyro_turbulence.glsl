/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro_turbulence_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro_turbulence)

#include "gpu_shader_compositor_texture_utilities.glsl"

float hash31(float3 p)
{
  p = fract(p * 0.1031f);
  p += dot(p, p.zyx + 31.32f);
  return fract((p.x + p.y) * p.z);
}

float value_field_3d(float3 p)
{
  float3 i = floor(p);
  float3 f = fract(p);
  float3 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);

  float n000 = hash31(i + float3(0.0f, 0.0f, 0.0f));
  float n100 = hash31(i + float3(1.0f, 0.0f, 0.0f));
  float n010 = hash31(i + float3(0.0f, 1.0f, 0.0f));
  float n110 = hash31(i + float3(1.0f, 1.0f, 0.0f));
  float n001 = hash31(i + float3(0.0f, 0.0f, 1.0f));
  float n101 = hash31(i + float3(1.0f, 0.0f, 1.0f));
  float n011 = hash31(i + float3(0.0f, 1.0f, 1.0f));
  float n111 = hash31(i + float3(1.0f, 1.0f, 1.0f));

  float nx00 = mix(n000, n100, u.x);
  float nx10 = mix(n010, n110, u.x);
  float nx01 = mix(n001, n101, u.x);
  float nx11 = mix(n011, n111, u.x);
  return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

float fbm_potential(float2 p, float t, int num_oct)
{
  float sum = 0.0f;
  float amp = 0.5f;
  float freq = 1.0f;
  for (int i = 0; i < num_oct; i++) {
    sum += amp * value_field_3d(float3(p * freq, t * (0.5f + 0.25f * float(i))));
    freq *= 2.03f;
    amp *= 0.5f;
  }
  return sum;
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(velocity_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float2 vel = texture_load(velocity_tx, texel).xy;
  float mask_val = max(texture_load(mask_tx, texel).x, 0.0f);

  int num_oct = clamp(octaves, 1, 8);
  float2 iso_pos = (float2(texel) + 0.5f) / float(max(size.y, 1));
  float2 p = iso_pos * max(scale, 0.01f);
  float eps = 0.01f;

  float dpsi_dx = (fbm_potential(p + float2(eps, 0.0f), time_val, num_oct) -
                   fbm_potential(p - float2(eps, 0.0f), time_val, num_oct)) /
                  (2.0f * eps);
  float dpsi_dy = (fbm_potential(p + float2(0.0f, eps), time_val, num_oct) -
                   fbm_potential(p - float2(0.0f, eps), time_val, num_oct)) /
                  (2.0f * eps);

  /* 2D curl of scalar streamfunction psi: (dpsi/dy, -dpsi/dx). */
  float2 curl_force = float2(dpsi_dy, -dpsi_dx);
  float2 out_vel = vel + curl_force * (strength * mask_val * timestep);
  imageStore(velocity_img, texel, float4(out_vel, 0.0f, 1.0f));
}
