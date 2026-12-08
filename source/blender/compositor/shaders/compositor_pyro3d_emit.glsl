/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_emit)

float pyro_hash31(int3 p, float seed)
{
  uint n = uint(p.x) * 374761393u + uint(p.y) * 668265263u + uint(p.z) * 2147483647u +
           uint(int(seed * 131.0f)) * 1597334677u;
  n = (n ^ (n >> 13u)) * 1274126177u;
  n = n ^ (n >> 16u);
  return float(n & 0x00FFFFFFu) / 16777215.0f;
}

float pyro_noise3(float3 p, float seed)
{
  int3 i = int3(floor(p));
  float3 f = fract(p);
  float3 u = f * f * (3.0f - 2.0f * f);

  float n000 = pyro_hash31(i + int3(0, 0, 0), seed);
  float n100 = pyro_hash31(i + int3(1, 0, 0), seed);
  float n010 = pyro_hash31(i + int3(0, 1, 0), seed);
  float n110 = pyro_hash31(i + int3(1, 1, 0), seed);
  float n001 = pyro_hash31(i + int3(0, 0, 1), seed);
  float n101 = pyro_hash31(i + int3(1, 0, 1), seed);
  float n011 = pyro_hash31(i + int3(0, 1, 1), seed);
  float n111 = pyro_hash31(i + int3(1, 1, 1), seed);

  float nx00 = mix(n000, n100, u.x);
  float nx10 = mix(n010, n110, u.x);
  float nx01 = mix(n001, n101, u.x);
  float nx11 = mix(n011, n111, u.x);
  float nxy0 = mix(nx00, nx10, u.y);
  float nxy1 = mix(nx01, nx11, u.y);
  return mix(nxy0, nxy1, u.z) * 2.0f - 1.0f;
}

float pyro_fbm3(float3 p, float seed)
{
  float sum = 0.0f;
  float amp = 0.55f;
  for (int i = 0; i < 3; i++) {
    sum += amp * pyro_noise3(p, seed + float(i) * 19.3f);
    p = p * 2.07f + float3(13.7f, 29.1f, 47.3f);
    amp *= 0.5f;
  }
  return sum;
}

float3 pyro_noise3_vec(float3 p, float seed)
{
  return float3(pyro_noise3(p + float3(31.7f, 0.0f, 0.0f), seed),
                pyro_noise3(p + float3(0.0f, 57.3f, 0.0f), seed + 7.1f),
                pyro_noise3(p + float3(0.0f, 0.0f, 89.9f), seed + 17.3f));
}

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(density_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float old_d = texelFetch(density_tx, texel, 0).x;
  float old_t = texelFetch(temperature_tx, texel, 0).x;
  float old_f = texelFetch(fuel_tx, texel, 0).x;
  float3 old_v = texelFetch(velocity_tx, texel, 0).xyz;
  float old_div = texelFetch(div_tx, texel, 0).x;

  float3 pos = (float3(texel) + 0.5f) / float3(size);
  float3 center = center_shape.xyz;
  int shape = int(center_shape.w + 0.5f);
  float3 rad = max(radius_mode.xyz, float3(1e-4f));
  int mode = int(radius_mode.w + 0.5f);

  float3 rel = (pos - center) / rad;
  float dist = 0.0f;
  if (shape == 0) {
    /* Sphere. */
    dist = length(rel);
  }
  else if (shape == 1) {
    /* Hemisphere (cut cleanly at bottom for ground fireball). */
    dist = length(rel);
    if (rel.y < -0.12f) {
      dist = max(dist, 1.0f + (-0.12f - rel.y) * 4.0f);
    }
  }
  else if (shape == 2) {
    /* Box. */
    float3 ar = abs(rel);
    dist = max(ar.x, max(ar.y, ar.z));
  }
  else {
    /* Cylinder along Y. */
    dist = max(length(rel.xz), abs(rel.y));
  }

  float n_scale = max(noise_params.x, 0.1f);
  float n_amp = noise_params.y;
  float seed = noise_params.z;
  float v_noise_amp = noise_params.w;

  /* Quick reject well outside emitter radius + noise margin. */
  if (dist > 1.0f + abs(n_amp) + 0.15f) {
    imageStore(density_img, texel, float4(old_d, 0.0f, 0.0f, 1.0f));
    imageStore(temperature_img, texel, float4(old_t, 0.0f, 0.0f, 1.0f));
    imageStore(fuel_img, texel, float4(old_f, 0.0f, 0.0f, 1.0f));
    imageStore(velocity_img, texel, float4(old_v, 0.0f));
    imageStore(div_img, texel, float4(old_div, 0.0f, 0.0f, 1.0f));
    return;
  }

  float n_val = pyro_fbm3(pos * n_scale, seed);
  float d_pert = dist - n_amp * n_val;
  float mask = smoothstep(1.0f, 0.22f, d_pert);

  if (mask <= 1e-5f) {
    imageStore(density_img, texel, float4(old_d, 0.0f, 0.0f, 1.0f));
    imageStore(temperature_img, texel, float4(old_t, 0.0f, 0.0f, 1.0f));
    imageStore(fuel_img, texel, float4(old_f, 0.0f, 0.0f, 1.0f));
    imageStore(velocity_img, texel, float4(old_v, 0.0f));
    imageStore(div_img, texel, float4(old_div, 0.0f, 0.0f, 1.0f));
    return;
  }

  float tex_var = clamp(0.65f + 0.65f * n_val, 0.15f, 1.6f);
  float emit_m = mask * tex_var;
  float d_add = scale_d_t_f_div.x * emit_m;
  float t_add = scale_d_t_f_div.y * emit_m;
  float f_add = scale_d_t_f_div.z * emit_m;
  float div_add = scale_d_t_f_div.w * mask;

  float3 radial_dir = float3(0.0f);
  float3 offset = pos - center;
  float off_len = length(offset);
  if (off_len > 1e-5f) {
    radial_dir = offset / off_len;
  }
  float3 v_noise = pyro_noise3_vec(pos * (n_scale * 1.15f), seed + 3.7f) * v_noise_amp;
  float3 v_src = (vel_src_burst.xyz + radial_dir * vel_src_burst.w + v_noise) * mask;

  float out_d = old_d;
  float out_t = old_t;
  float out_f = old_f;
  float out_div = old_div;
  float3 out_v = old_v;

  if (mode == 0) {
    out_d = max(old_d + d_add, 0.0f);
    out_t = max(old_t + t_add, 0.0f);
    out_f = max(old_f + f_add, 0.0f);
    out_div = old_div + div_add;
    out_v = old_v + v_src;
  }
  else if (mode == 1) {
    out_d = max(old_d, d_add);
    out_t = max(old_t, t_add);
    out_f = max(old_f, f_add);
    out_div = (abs(div_add) > abs(old_div)) ? div_add : old_div;
    out_v = mix(old_v, v_src, mask);
  }
  else {
    out_d = max(mix(old_d, scale_d_t_f_div.x * tex_var, mask), 0.0f);
    out_t = max(mix(old_t, scale_d_t_f_div.y * tex_var, mask), 0.0f);
    out_f = max(mix(old_f, scale_d_t_f_div.z * tex_var, mask), 0.0f);
    out_div = mix(old_div, scale_d_t_f_div.w, mask);
    out_v = mix(old_v, vel_src_burst.xyz + radial_dir * vel_src_burst.w + v_noise, mask);
  }

  imageStore(density_img, texel, float4(out_d, 0.0f, 0.0f, 1.0f));
  imageStore(temperature_img, texel, float4(out_t, 0.0f, 0.0f, 1.0f));
  imageStore(fuel_img, texel, float4(out_f, 0.0f, 0.0f, 1.0f));
  imageStore(velocity_img, texel, float4(out_v, 0.0f));
  imageStore(div_img, texel, float4(out_div, 0.0f, 0.0f, 1.0f));
}
