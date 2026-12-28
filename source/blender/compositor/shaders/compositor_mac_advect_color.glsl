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

float4 load_color_boundary(sampler2D sam, int2 p, int2 sz, int bmode)
{
  if (bmode == 0) {
    if (p.x < 0 || p.y < 0 || p.x >= sz.x || p.y >= sz.y) {
      return float4(0.0f);
    }
    return texture_load(sam, p);
  }
  if (bmode == 2) {
    if (p.x >= sz.x) {
      return float4(0.0f);
    }
    int xc = max(p.x, 0);
    int yc = clamp(p.y, 0, max(sz.y - 1, 0));
    return texture_load(sam, int2(xc, yc));
  }
  int2 pc = clamp(p, int2(0), max(sz - int2(1), int2(0)));
  return texture_load(sam, pc);
}

float4 catmull_rom_1d_color(float4 p0, float4 p1, float4 p2, float4 p3, float t)
{
  float t2 = t * t;
  float t3 = t2 * t;
  float w0 = -0.5f * t + t2 - 0.5f * t3;
  float w1 = 1.0f - 2.5f * t2 + 1.5f * t3;
  float w2 = 0.5f * t + 2.0f * t2 - 1.5f * t3;
  float w3 = -0.5f * t2 + 0.5f * t3;
  return w0 * p0 + w1 * p1 + w2 * p2 + w3 * p3;
}

float4 bicubic_color_boundary(sampler2D sam, float2 pos, int bmode)
{
  int2 sz = texture_size(sam);
  if (bmode == 0 && (pos.x <= -1.0f || pos.y <= -1.0f || pos.x >= float(sz.x) || pos.y >= float(sz.y)))
  {
    return float4(0.0f);
  }
  if (bmode == 2 && pos.x >= float(sz.x)) {
    return float4(0.0f);
  }
  int2 i0 = int2(floor(pos));
  float2 f = pos - float2(i0);

  float4 p00 = load_color_boundary(sam, i0 + int2(-1, -1), sz, bmode);
  float4 p10 = load_color_boundary(sam, i0 + int2(0, -1), sz, bmode);
  float4 p20 = load_color_boundary(sam, i0 + int2(1, -1), sz, bmode);
  float4 p30 = load_color_boundary(sam, i0 + int2(2, -1), sz, bmode);

  float4 p01 = load_color_boundary(sam, i0 + int2(-1, 0), sz, bmode);
  float4 p11 = load_color_boundary(sam, i0 + int2(0, 0), sz, bmode);
  float4 p21 = load_color_boundary(sam, i0 + int2(1, 0), sz, bmode);
  float4 p31 = load_color_boundary(sam, i0 + int2(2, 0), sz, bmode);

  float4 p02 = load_color_boundary(sam, i0 + int2(-1, 1), sz, bmode);
  float4 p12 = load_color_boundary(sam, i0 + int2(0, 1), sz, bmode);
  float4 p22 = load_color_boundary(sam, i0 + int2(1, 1), sz, bmode);
  float4 p32 = load_color_boundary(sam, i0 + int2(2, 1), sz, bmode);

  float4 p03 = load_color_boundary(sam, i0 + int2(-1, 2), sz, bmode);
  float4 p13 = load_color_boundary(sam, i0 + int2(0, 2), sz, bmode);
  float4 p23 = load_color_boundary(sam, i0 + int2(1, 2), sz, bmode);
  float4 p33 = load_color_boundary(sam, i0 + int2(2, 2), sz, bmode);

  float4 r0 = catmull_rom_1d_color(p00, p10, p20, p30, f.x);
  float4 r1 = catmull_rom_1d_color(p01, p11, p21, p31, f.x);
  float4 r2 = catmull_rom_1d_color(p02, p12, p22, p32, f.x);
  float4 r3 = catmull_rom_1d_color(p03, p13, p23, p33, f.x);
  float4 c = catmull_rom_1d_color(r0, r1, r2, r3, f.y);

  float4 min_v = min(min(p11, p21), min(p12, p22));
  float4 max_v = max(max(p11, p21), max(p12, p22));
  return clamp(c, min_v, max_v);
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

float sample_obs_uv(float2 uv)
{
  int2 obs_sz = texture_size(obstacle_tx);
  return clamp(bilerp_scalar_clamped(obstacle_tx, uv * float2(obs_sz) - float2(0.5f)), 0.0f, 1.0f);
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
    if (sample_obs_uv(mid_uv) > 0.55f) {
      float2 lo = cur_uv;
      float2 hi = mid_uv;
      for (int b = 0; b < 4; b++) {
        float2 m = 0.5f * (lo + hi);
        if (sample_obs_uv(m) > 0.55f) {
          hi = m;
        }
        else {
          lo = m;
        }
      }
      return lo;
    }
    float2 vm = sample_mac_vel_uv(mid_uv, sim_sz);
    float2 next_uv = cur_uv - sub_dt * vm * uv_scale;
    if (sample_obs_uv(next_uv) > 0.55f) {
      float2 lo = cur_uv;
      float2 hi = next_uv;
      for (int b = 0; b < 4; b++) {
        float2 m = 0.5f * (lo + hi);
        if (sample_obs_uv(m) > 0.55f) {
          hi = m;
        }
        else {
          lo = m;
        }
      }
      return lo;
    }
    cur_uv = next_uv;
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

  float4 val = (sample_obs_uv(src_uv) > 0.25f) ?
                   bilerp_color_boundary(field_tx, pos, boundary_mode) :
                   bicubic_color_boundary(field_tx, pos, boundary_mode);
  float decay = exp(-max(dissipation, 0.0f) * abs(timestep));
  val.rgb *= decay;
  if (any(isnan(val)) || any(isinf(val))) {
    val = float4(0.0f, 0.0f, 0.0f, 1.0f);
  }
  imageStore(output_img, texel, val);
}
