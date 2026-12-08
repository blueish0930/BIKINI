/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_mac_advect_color)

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

float4 bilerp_color_boundary(sampler2D sam, float2 pos, int bmode)
{
  int2 sz = texture_size(sam);
  if (bmode == 0) {
    if (pos.x <= -1.0f || pos.y <= -1.0f || pos.x >= float(sz.x) || pos.y >= float(sz.y)) {
      return float4(0.0f);
    }
    int2 i0 = int2(floor(pos));
    int2 i1 = i0 + int2(1);
    float2 f = pos - float2(i0);
    float4 a = (i0.x >= 0 && i0.x < sz.x && i0.y >= 0 && i0.y < sz.y) ? texture_load(sam, i0) :
                                                                         float4(0.0f);
    float4 b = (i1.x >= 0 && i1.x < sz.x && i0.y >= 0 && i0.y < sz.y) ?
                   texture_load(sam, int2(i1.x, i0.y)) :
                   float4(0.0f);
    float4 c = (i0.x >= 0 && i0.x < sz.x && i1.y >= 0 && i1.y < sz.y) ?
                   texture_load(sam, int2(i0.x, i1.y)) :
                   float4(0.0f);
    float4 d = (i1.x >= 0 && i1.x < sz.x && i1.y >= 0 && i1.y < sz.y) ? texture_load(sam, i1) :
                                                                         float4(0.0f);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
  }
  if (bmode == 2) {
    if (pos.x >= float(sz.x)) {
      return float4(0.0f);
    }
    float clamped_y = clamp(pos.y, 0.0f, float(max(sz.y - 1, 0)));
    float clamped_x = max(pos.x, 0.0f);
    int2 i0 = int2(floor(float2(clamped_x, clamped_y)));
    int2 i1 = i0 + int2(1);
    float2 f = float2(clamped_x, clamped_y) - float2(i0);
    int y0 = min(i0.y, max(sz.y - 1, 0));
    int y1 = min(i1.y, max(sz.y - 1, 0));
    float4 a = (i0.x < sz.x) ? texture_load(sam, int2(i0.x, y0)) : float4(0.0f);
    float4 b = (i1.x < sz.x) ? texture_load(sam, int2(i1.x, y0)) : float4(0.0f);
    float4 c = (i0.x < sz.x) ? texture_load(sam, int2(i0.x, y1)) : float4(0.0f);
    float4 d = (i1.x < sz.x) ? texture_load(sam, int2(i1.x, y1)) : float4(0.0f);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
  }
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

float2 trace_rk2_uv(float2 start_uv, float dt, int2 sim_sz, int2 out_size)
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
    float2 vm = sample_mac_vel_uv(mid_uv, sim_sz);
    cur_uv -= sub_dt * vm * uv_scale;
  }
  return cur_uv;
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 out_size = imageSize(output_img);
  if (any(greaterThanEqual(texel, out_size))) {
    return;
  }

  int2 sim_sz = int2(max(texture_size(u_tx).x - 1, 1), max(texture_size(u_tx).y, 1));
  float2 start_uv = (float2(texel) + 0.5f) / float2(max(out_size, int2(1)));
  float2 src_uv = trace_rk2_uv(start_uv, timestep, sim_sz, out_size);
  int2 src_sz = texture_size(field_tx);
  float2 pos = src_uv * float2(src_sz) - 0.5f;

  float4 val = bilerp_color_boundary(field_tx, pos, boundary_mode);
  float decay = exp(-max(dissipation, 0.0f) * abs(timestep));
  val.rgb *= decay;
  if (any(isnan(val)) || any(isinf(val))) {
    val = float4(0.0f, 0.0f, 0.0f, 1.0f);
  }
  imageStore(output_img, texel, val);
}
