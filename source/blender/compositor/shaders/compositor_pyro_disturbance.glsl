/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro_disturbance_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro_disturbance)

#include "gpu_shader_compositor_texture_utilities.glsl"

float hash12(float2 p)
{
  float3 p3 = fract(float3(p.xyx) * 0.1031f);
  p3 += dot(p3, p3.yzx + 33.33f);
  return fract((p3.x + p3.y) * p3.z) * 2.0f - 1.0f;
}

float2 curl_octave(float2 p)
{
  float2 i = floor(p);
  float2 f = fract(p);
  float2 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
  float2 du = 30.0f * f * f * (f - 1.0f) * (f - 1.0f);

  float h00 = hash12(i + float2(0.0f, 0.0f));
  float h10 = hash12(i + float2(1.0f, 0.0f));
  float h01 = hash12(i + float2(0.0f, 1.0f));
  float h11 = hash12(i + float2(1.0f, 1.0f));

  float k1 = h10 - h00;
  float k2 = h01 - h00;
  float k3 = h00 - h10 - h01 + h11;

  float dndx = du.x * (k1 + k3 * u.y);
  float dndy = du.y * (k2 + k3 * u.x);
  return float2(dndy, -dndx);
}

float2 smooth_block_vec(float2 p)
{
  /* 3-octave locally divergence-free curl disturbance (Kolmogorov billow cascade) sculpts
   * rounded cauliflower lobes without blowing radial holes through the fireball core. */
  float2 c0 = curl_octave(p);
  float2 c1 = curl_octave(p * 2.13f + float2(17.3f, 29.1f));
  float2 c2 = curl_octave(p * 4.37f + float2(53.7f, 11.9f));
  return (c0 * 0.65f + c1 * 0.35f + c2 * 0.18f) * 0.85f;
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

  float2 iso_pos = (float2(texel) + 0.5f) / float(max(size.y, 1));
  float2 coord = iso_pos * max(scale, 0.01f) + float2(seed_time * 1.37f, seed_time * 0.89f);
  float2 disturb = smooth_block_vec(coord);

  float2 out_vel = vel + disturb * (strength * mask_val * timestep);
  imageStore(velocity_img, texel, float4(out_vel, 0.0f, 1.0f));
}
