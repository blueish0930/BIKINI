/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_mac_maccormack_color)

#include "gpu_shader_compositor_texture_utilities.glsl"

float bilerp_scalar_clamped(sampler2D sam, float2 pos)
{
  int2 sz = texture_size(sam);
  float2 clamped = clamp(pos, float2(0.0f), float2(max(sz - int2(1), int2(0))));
  int2 i0 = int2(floor(clamped));
  int2 i1 = min(i0 + int2(1), max(sz - int2(1), int2(0)));
  float2 f = clamped - float2(i0);
  float a = texture_load(sam, i0).x;
  float b = texture_load(sam, int2(i1.x, i0.y)).x;
  float c = texture_load(sam, int2(i0.x, i1.y)).x;
  float d = texture_load(sam, i1).x;
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float4 bilerp_color_clamped(sampler2D sam, float2 pos)
{
  int2 sz = texture_size(sam);
  float2 clamped = clamp(pos, float2(0.0f), float2(max(sz - int2(1), int2(0))));
  int2 i0 = int2(floor(clamped));
  int2 i1 = min(i0 + int2(1), max(sz - int2(1), int2(0)));
  float2 f = clamped - float2(i0);
  float4 a = texture_load(sam, i0);
  float4 b = texture_load(sam, int2(i1.x, i0.y));
  float4 c = texture_load(sam, int2(i0.x, i1.y));
  float4 d = texture_load(sam, i1);
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float2 sample_mac_vel_uv(float2 uv, int2 sim_sz)
{
  float2 pos_cell = uv * float2(sim_sz);
  float ux = bilerp_scalar_clamped(u_tx, float2(pos_cell.x, pos_cell.y - 0.5f));
  float vy = bilerp_scalar_clamped(v_tx, float2(pos_cell.x - 0.5f, pos_cell.y));
  return clamp(float2(ux, vy), float2(-10.0f), float2(10.0f));
}

float sample_obs_uv(float2 uv)
{
  int2 obs_sz = texture_size(obstacle_tx);
  return clamp(bilerp_scalar_clamped(obstacle_tx, uv * float2(obs_sz) - float2(0.5f)), 0.0f, 1.0f);
}

float3 trace_rk2_uv(float2 start_uv, float dt, int2 sim_sz, int2 out_size)
{
  float2 uv_scale = float2(float(out_size.y) / float(max(out_size.x, 1)), 1.0f);
  float2 v0 = sample_mac_vel_uv(start_uv, sim_sz);
  float pix_dist = length(v0) * abs(dt) * float(out_size.y);
  int steps = clamp(int(ceil(pix_dist / 1.5f)), 1, 16);
  float sub_dt = dt / float(steps);
  float2 cur_uv = start_uv;
  for (int i = 0; i < steps; i++) {
    float2 v = (i == 0) ? v0 : sample_mac_vel_uv(cur_uv, sim_sz);
    float2 mid_uv = cur_uv - 0.5f * sub_dt * v * uv_scale;
    if (sample_obs_uv(mid_uv) > 0.45f) {
      return float3(cur_uv, 1.0f);
    }
    float2 vm = sample_mac_vel_uv(mid_uv, sim_sz);
    float2 next_uv = cur_uv - sub_dt * vm * uv_scale;
    if (sample_obs_uv(next_uv) > 0.45f) {
      return float3(cur_uv, 1.0f);
    }
    cur_uv = next_uv;
  }
  return float3(cur_uv, 0.0f);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 out_size = imageSize(output_img);
  if (any(greaterThanEqual(texel, out_size))) {
    return;
  }

  float2 uv = (float2(texel) + 0.5f) / float2(max(out_size, int2(1)));
  int2 src_sz = texture_size(field_tx);
  float4 phi_n = bilerp_color_clamped(field_tx, uv * float2(src_sz) - 0.5f);
  float4 phi_hat = texture_load(phi_hat_tx, texel);
  float4 phi_hat_back = texture_load(phi_hat_back_tx, texel);
  float4 corrected = phi_hat + 0.5f * (phi_n - phi_hat_back);

  int2 sim_sz = int2(max(texture_size(u_tx).x - 1, 1), max(texture_size(u_tx).y, 1));
  float3 tr_bwd = trace_rk2_uv(uv, timestep, sim_sz, out_size);
  float3 tr_fwd = trace_rk2_uv(uv, -timestep, sim_sz, out_size);
  float2 src_uv = tr_bwd.xy;
  float2 fwd_uv = tr_fwd.xy;
  bool near_solid = (tr_bwd.z > 0.5f) || (tr_fwd.z > 0.5f) || (sample_obs_uv(uv) > 0.45f) ||
                    (sample_obs_uv(src_uv) > 0.45f) || (sample_obs_uv(fwd_uv) > 0.45f);
  float2 margin = 1.5f / float2(max(src_sz, int2(1)));
  bool near_open_border = (boundary_mode != 1) &&
                          (src_uv.x < margin.x || src_uv.x > 1.0f - margin.x ||
                           fwd_uv.x < margin.x || fwd_uv.x > 1.0f - margin.x ||
                           (boundary_mode == 0 &&
                            (src_uv.y < margin.y || src_uv.y > 1.0f - margin.y ||
                             fwd_uv.y < margin.y || fwd_uv.y > 1.0f - margin.y)));
  float4 res;
  if (near_solid || near_open_border || src_uv.x < 0.0f || src_uv.x > 1.0f || src_uv.y < 0.0f ||
      src_uv.y > 1.0f || fwd_uv.x < 0.0f || fwd_uv.x > 1.0f || fwd_uv.y < 0.0f || fwd_uv.y > 1.0f)
  {
    res = phi_hat;
  }
  else {
    float2 src_coord = src_uv * float2(src_sz) - 0.5f;
    int2 i0 = int2(floor(clamp(src_coord, float2(0.0f), float2(max(src_sz - int2(1), int2(0))))));
    int2 i1 = min(i0 + int2(1), max(src_sz - int2(1), int2(0)));

    float4 n00 = texture_load(field_tx, i0);
    float4 n10 = texture_load(field_tx, int2(i1.x, i0.y));
    float4 n01 = texture_load(field_tx, int2(i0.x, i1.y));
    float4 n11 = texture_load(field_tx, i1);

    float4 min_val = min(min(n00, n10), min(n01, n11));
    float4 max_val = max(max(n00, n10), max(n01, n11));
    res = clamp(corrected, min_val, max_val);
  }

  float decay = exp(-max(dissipation, 0.0f) * abs(timestep));
  res.rgb *= decay;
  if (any(isnan(res)) || any(isinf(res))) {
    res = float4(0.0f, 0.0f, 0.0f, 1.0f);
  }
  imageStore(output_img, texel, res);
}
