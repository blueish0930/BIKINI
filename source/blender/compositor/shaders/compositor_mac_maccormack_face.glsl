/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_mac_maccormack_face)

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

float2 sample_mac_vel(float2 pos_cell)
{
  float ux = bilerp_scalar_clamped(u_tx, float2(pos_cell.x, pos_cell.y - 0.5f));
  float vy = bilerp_scalar_clamped(v_tx, float2(pos_cell.x - 0.5f, pos_cell.y));
  return clamp(float2(ux, vy), float2(-10.0f), float2(10.0f));
}

float2 trace_rk2_cell(float2 start_cell, float dt, float cell_h)
{
  float2 v0 = sample_mac_vel(start_cell);
  float pix_dist = length(v0) * abs(dt) * cell_h;
  int steps = clamp(int(ceil(pix_dist / 1.5f)), 1, 16);
  float sub_dt = dt / float(steps);
  float2 cur = start_cell;
  for (int i = 0; i < steps; i++) {
    float2 v = (i == 0) ? v0 : sample_mac_vel(cur);
    float2 mid = cur - 0.5f * sub_dt * v * cell_h;
    float2 vm = sample_mac_vel(mid);
    cur -= sub_dt * vm * cell_h;
  }
  return cur;
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 out_sz = imageSize(out_face_img);
  if (any(greaterThanEqual(texel, out_sz))) {
    return;
  }

  bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  bool open_y = (boundary_mode == 0);
  if (axis == 0 && !open_x && (texel.x == 0 || texel.x == out_sz.x - 1)) {
    imageStore(out_face_img, texel, float4(0.0f));
    return;
  }
  if (axis != 0 && !open_y && (texel.y == 0 || texel.y == out_sz.y - 1)) {
    imageStore(out_face_img, texel, float4(0.0f));
    return;
  }

  float phi_n = texture_load(field_face_tx, texel).x;
  float phi_hat = texture_load(phi_hat_tx, texel).x;
  float phi_hat_back = texture_load(phi_hat_back_tx, texel).x;
  float corrected = phi_hat + 0.5f * (phi_n - phi_hat_back);

  float cell_h = float(max(texture_size(u_tx).y, 1));
  float2 start_cell = (axis == 0) ? float2(float(texel.x), float(texel.y) + 0.5f) :
                                    float2(float(texel.x) + 0.5f, float(texel.y));
  float2 src_cell = trace_rk2_cell(start_cell, timestep, cell_h);
  float2 fpos = (axis == 0) ? float2(src_cell.x, src_cell.y - 0.5f) :
                              float2(src_cell.x - 0.5f, src_cell.y);

  int2 src_sz = texture_size(field_face_tx);
  float2 fwd_cell = trace_rk2_cell(start_cell, -timestep, cell_h);
  float2 fwd_fpos = (axis == 0) ? float2(fwd_cell.x, fwd_cell.y - 0.5f) :
                                  float2(fwd_cell.x - 0.5f, fwd_cell.y);
  bool near_open = (boundary_mode != 1) &&
                   (fpos.x < 1.5f || fpos.x > float(src_sz.x) - 2.5f ||
                    fwd_fpos.x < 1.5f || fwd_fpos.x > float(src_sz.x) - 2.5f ||
                    (boundary_mode == 0 &&
                     (fpos.y < 1.5f || fpos.y > float(src_sz.y) - 2.5f ||
                      fwd_fpos.y < 1.5f || fwd_fpos.y > float(src_sz.y) - 2.5f)));
  float res;
  if (near_open || fpos.x < 0.0f || fpos.x > float(max(src_sz.x - 1, 0)) || fpos.y < 0.0f ||
      fpos.y > float(max(src_sz.y - 1, 0)) || fwd_fpos.x < 0.0f ||
      fwd_fpos.x > float(max(src_sz.x - 1, 0)) || fwd_fpos.y < 0.0f ||
      fwd_fpos.y > float(max(src_sz.y - 1, 0)))
  {
    res = phi_hat;
  }
  else {
    int2 i0 = int2(floor(clamp(fpos, float2(0.0f), float2(max(src_sz - int2(1), int2(0))))));
    int2 i1 = min(i0 + int2(1), max(src_sz - int2(1), int2(0)));
    float n00 = texture_load(field_face_tx, i0).x;
    float n10 = texture_load(field_face_tx, int2(i1.x, i0.y)).x;
    float n01 = texture_load(field_face_tx, int2(i0.x, i1.y)).x;
    float n11 = texture_load(field_face_tx, i1).x;
    float min_val = min(min(n00, n10), min(n01, n11));
    float max_val = max(max(n00, n10), max(n01, n11));
    res = clamp(corrected, min_val, max_val);
  }

  res *= exp(-max(dissipation, 0.0f) * abs(timestep));
  if (isnan(res) || isinf(res)) {
    res = 0.0f;
  }
  imageStore(out_face_img, texel, float4(res, 0.0f, 0.0f, 1.0f));
}
