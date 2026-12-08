/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_raymarch)

float ray_hash21(int2 p, float seed)
{
  uint n = uint(p.x) * 1973u + uint(p.y) * 9277u + uint(int(seed * 127.0f)) * 26699u;
  n = (n ^ (n >> 13u)) * 1274126177u;
  n = n ^ (n >> 16u);
  return float(n & 0x00FFFFFFu) / 16777215.0f;
}

float3 ray_blackbody(float t)
{
  float k = max(t, 0.0f);
  if (k > 3.0f) {
    k = 3.0f + log(1.0f + (k - 3.0f)) * 0.90f;
  }
  const float3 c0 = float3(0.0f, 0.0f, 0.0f);
  const float3 c1 = float3(0.45f, 0.015f, 0.001f);
  const float3 c2 = float3(1.65f, 0.28f, 0.015f);
  const float3 c3 = float3(3.10f, 1.05f, 0.16f);
  const float3 c4 = float3(4.60f, 2.85f, 1.15f);
  const float3 c5 = float3(5.80f, 4.95f, 3.60f);

  if (k < 0.45f) {
    return mix(c0, c1, k / 0.45f);
  }
  if (k < 1.10f) {
    return mix(c1, c2, (k - 0.45f) / 0.65f);
  }
  if (k < 2.00f) {
    return mix(c2, c3, (k - 1.10f) / 0.90f);
  }
  if (k < 3.20f) {
    return mix(c3, c4, (k - 2.00f) / 1.20f);
  }
  return mix(c4, c5, clamp((k - 3.20f) / 2.20f, 0.0f, 1.0f));
}

float2 intersect_unit_box(float3 ro, float3 rd)
{
  float3 inv_rd = 1.0f / rd;
  float3 t0 = (float3(0.0f) - ro) * inv_rd;
  float3 t1 = (float3(1.0f) - ro) * inv_rd;
  float3 tmin = min(t0, t1);
  float3 tmax = max(t0, t1);
  float t_near = max(max(tmin.x, tmin.y), max(tmin.z, 0.0f));
  float t_far = min(min(tmax.x, tmax.y), tmax.z);
  return float2(t_near, t_far);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(color_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float2 uv = (float2(texel) + 0.5f) / float2(size);
  float2 ndc = uv * 2.0f - 1.0f;

  float3 cam_pos = cam_pos_tanfov.xyz;
  float tan_half_fov = cam_pos_tanfov.w;
  float3 cam_fwd = cam_fwd_aspect.xyz;
  float aspect = cam_fwd_aspect.w;
  float3 cam_right = cam_right_steps.xyz;
  int steps = max(int(cam_right_steps.w + 0.5f), 8);
  float3 cam_up = cam_up_jitter.xyz;
  float jitter_seed = cam_up_jitter.w;

  float3 ray_dir = normalize(cam_fwd + cam_right * (ndc.x * aspect * tan_half_fov) +
                             cam_up * (ndc.y * tan_half_fov));
  /* Prevent division by zero in AABB test. */
  if (abs(ray_dir.x) < 1e-6f) {
    ray_dir.x = (ray_dir.x >= 0.0f) ? 1e-6f : -1e-6f;
  }
  if (abs(ray_dir.y) < 1e-6f) {
    ray_dir.y = (ray_dir.y >= 0.0f) ? 1e-6f : -1e-6f;
  }
  if (abs(ray_dir.z) < 1e-6f) {
    ray_dir.z = (ray_dir.z >= 0.0f) ? 1e-6f : -1e-6f;
  }

  float2 hit = intersect_unit_box(cam_pos, ray_dir);
  float t_near = hit.x;
  float t_far = hit.y;
  if (t_far <= t_near) {
    imageStore(color_img, texel, float4(0.0f));
    imageStore(alpha_img, texel, float4(0.0f));
    return;
  }

  float density_scale = max(optical_params.x, 0.0f);
  float flame_int = max(optical_params.y, 0.0f);
  float temp_scale = max(optical_params.z, 0.0f);
  float scatter_glow = max(optical_params.w, 0.0f);
  float3 soot_col = max(smoke_color.rgb, float3(0.0f));

  float ds = (t_far - t_near) / float(steps);
  float jitter = ray_hash21(texel, jitter_seed);
  float t = t_near + ds * jitter;

  float3 accum_rgb = float3(0.0f);
  float T = 1.0f;

  for (int i = 0; i < steps; i++) {
    float3 p = cam_pos + ray_dir * t;
    t += ds;

    float dens = max(texture(density_tx, p).x, 0.0f);
    float temp = max(texture(temperature_tx, p).x, 0.0f);
    float flm = max(texture(flame_tx, p).x, 0.0f);

    if (dens < 1e-4f && temp < 0.05f && flm < 1e-4f) {
      continue;
    }

    float sigma = dens * density_scale;
    float alpha_step = 1.0f - exp(-sigma * ds);
    float slice_att = (sigma > 1e-5f) ? (alpha_step / sigma) : ds;

    if (alpha_step > 1e-5f) {
      float4 shad = texture(shadow_tx, p);
      float3 scat = max(texture(scatter_tx, p).rgb, float3(0.0f));
      float3 smoke_lit = soot_col * shad.rgb;
      float3 fire_scatter = scat * mix(float3(1.0f), soot_col * 2.5f + float3(0.20f, 0.09f, 0.03f), 0.35f) *
                            (scatter_glow * (0.35f + 0.65f * shad.a));
      accum_rgb += T * (smoke_lit + fire_scatter) * alpha_step;
    }

    float fire = max(flm, max(temp - 1.15f, 0.0f) * 0.42f);
    if (fire > 1e-4f && flame_int > 1e-5f) {
      float soot_shield = 1.0f / (1.0f + 0.025f * dens * dens);
      float3 bb = ray_blackbody(temp * temp_scale) * (fire * flame_int * soot_shield);
      accum_rgb += T * bb * slice_att;
    }

    T *= (1.0f - alpha_step);
    if (T < 0.004f) {
      T = 0.0f;
      break;
    }
  }

  float alpha = clamp(1.0f - T, 0.0f, 1.0f);
  imageStore(color_img, texel, float4(accum_rgb, alpha));
  imageStore(alpha_img, texel, float4(alpha, 0.0f, 0.0f, 1.0f));
}
