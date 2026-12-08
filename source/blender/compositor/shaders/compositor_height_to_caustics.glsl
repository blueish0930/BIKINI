/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_height_to_caustics_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_height_to_caustics)

#include "gpu_shader_compositor_texture_utilities.glsl"

float sample_h_bilinear(float2 pos, int2 max_p)
{
  float2 p = clamp(pos, float2(0.0f), float2(max_p));
  int2 p0 = int2(floor(p));
  float2 f = fract(p);
  int2 p1 = min(p0 + int2(1), max_p);
  float h00 = texelFetch(height_tx, p0, 0).x;
  float h10 = texelFetch(height_tx, int2(p1.x, p0.y), 0).x;
  float h01 = texelFetch(height_tx, int2(p0.x, p1.y), 0).x;
  float h11 = texelFetch(height_tx, p1, 0).x;
  return mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
}

float2 refracted_offset(float2 pos, int2 max_p, float3 inc_ray, float eta, float h_to_slope, float depth_px)
{
  float hl = sample_h_bilinear(pos + float2(-1.0f, 0.0f), max_p);
  float hr = sample_h_bilinear(pos + float2(1.0f, 0.0f), max_p);
  float hd = sample_h_bilinear(pos + float2(0.0f, -1.0f), max_p);
  float hu = sample_h_bilinear(pos + float2(0.0f, 1.0f), max_p);
  float3 n = normalize(
      float3(-0.5f * (hr - hl) * h_to_slope, -0.5f * (hu - hd) * h_to_slope, 1.0f));
  float3 r = refract(inc_ray, n, eta);
  if (dot(r, r) < 1.0e-5f) {
    return float2(0.0f);
  }
  float rz = max(-r.z, 0.15f);
  return (r.xy / rz) * depth_px;
}

float eval_caustic_sample(float2 target_p, int2 max_p, float3 inc_ray, float eta, float h_to_slope, float depth_px)
{
  /* Damped fixed-point back-projection to find surface point landing at target_p. */
  float2 surf_p = target_p;
  for (int it = 0; it < 8; it++) {
    float2 off = refracted_offset(surf_p, max_p, inc_ray, eta, h_to_slope, depth_px);
    surf_p = mix(surf_p, target_p - off, 0.5f);
  }

  /* Jacobian of landing position q(p) = p + offset(p) via central differences. */
  float2 ox_l = refracted_offset(surf_p + float2(-1.0f, 0.0f), max_p, inc_ray, eta, h_to_slope, depth_px);
  float2 ox_r = refracted_offset(surf_p + float2(1.0f, 0.0f), max_p, inc_ray, eta, h_to_slope, depth_px);
  float2 oy_d = refracted_offset(surf_p + float2(0.0f, -1.0f), max_p, inc_ray, eta, h_to_slope, depth_px);
  float2 oy_u = refracted_offset(surf_p + float2(0.0f, 1.0f), max_p, inc_ray, eta, h_to_slope, depth_px);

  float2 d_dx = 0.5f * (ox_r - ox_l);
  float2 d_dy = 0.5f * (oy_u - oy_d);

  float j00 = 1.0f + d_dx.x;
  float j10 = d_dx.y;
  float j01 = d_dy.x;
  float j11 = 1.0f + d_dy.y;

  float det = abs(j00 * j11 - j01 * j10);
  return min(intensity / max(det, 0.04f), 8.0f);
}

float eval_caustic_channel(float2 target_p, int2 max_p, float3 inc_ray, float ch_ior, float h_to_slope, float depth_px)
{
  float eta = 1.0f / max(ch_ior, 1.0001f);
  /* 2x2 sub-pixel supersampling for crisp anti-aliased caustic cusps. */
  float c0 = eval_caustic_sample(target_p + float2(-0.25f, -0.25f), max_p, inc_ray, eta, h_to_slope, depth_px);
  float c1 = eval_caustic_sample(target_p + float2(0.25f, -0.25f), max_p, inc_ray, eta, h_to_slope, depth_px);
  float c2 = eval_caustic_sample(target_p + float2(-0.25f, 0.25f), max_p, inc_ray, eta, h_to_slope, depth_px);
  float c3 = eval_caustic_sample(target_p + float2(0.25f, 0.25f), max_p, inc_ray, eta, h_to_slope, depth_px);
  return 0.25f * (c0 + c1 + c2 + c3);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, domain_size))) {
    return;
  }

  int2 max_p = domain_size - int2(1);
  float scale_px = float(max(domain_size.x, domain_size.y));
  float h_to_slope = height_scale * scale_px * 0.5f;
  float depth_px = depth * scale_px * 0.5f;

  float3 ldir = light_dir;
  float l_len = length(ldir);
  float3 inc_ray = (l_len > 1.0e-5f) ? (-ldir / l_len) : float3(0.0f, 0.0f, -1.0f);
  if (inc_ray.z > -0.1f) {
    inc_ray = normalize(float3(inc_ray.xy, -0.1f));
  }

  float2 p = float2(texel);
  if (dispersion <= 1.0e-5f) {
    float c = eval_caustic_channel(p, max_p, inc_ray, ior, h_to_slope, depth_px);
    imageStore(output_img, texel, float4(c, c, c, 1.0f));
  }
  else {
    float cr = eval_caustic_channel(p, max_p, inc_ray, max(ior - dispersion, 1.001f), h_to_slope, depth_px);
    float cg = eval_caustic_channel(p, max_p, inc_ray, ior, h_to_slope, depth_px);
    float cb = eval_caustic_channel(p, max_p, inc_ray, ior + dispersion, h_to_slope, depth_px);
    imageStore(output_img, texel, float4(cr, cg, cb, 1.0f));
  }
}
