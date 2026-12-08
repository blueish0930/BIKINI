/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_mac_advect_face)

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

float bilerp_scalar_boundary(sampler2D sam, float2 pos, int bmode)
{
  int2 sz = texture_size(sam);
  if (bmode == 0) {
    if (pos.x <= -1.0f || pos.y <= -1.0f || pos.x >= float(sz.x) || pos.y >= float(sz.y)) {
      return 0.0f;
    }
    int2 i0 = int2(floor(pos));
    int2 i1 = i0 + int2(1);
    float2 f = pos - float2(i0);
    float a = (i0.x >= 0 && i0.x < sz.x && i0.y >= 0 && i0.y < sz.y) ? texture_load(sam, i0).x :
                                                                        0.0f;
    float b = (i1.x >= 0 && i1.x < sz.x && i0.y >= 0 && i0.y < sz.y) ?
                  texture_load(sam, int2(i1.x, i0.y)).x :
                  0.0f;
    float c = (i0.x >= 0 && i0.x < sz.x && i1.y >= 0 && i1.y < sz.y) ?
                  texture_load(sam, int2(i0.x, i1.y)).x :
                  0.0f;
    float d = (i1.x >= 0 && i1.x < sz.x && i1.y >= 0 && i1.y < sz.y) ? texture_load(sam, i1).x :
                                                                        0.0f;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
  }
  if (bmode == 2) {
    if (pos.x >= float(sz.x)) {
      return 0.0f;
    }
    float clamped_y = clamp(pos.y, 0.0f, float(max(sz.y - 1, 0)));
    float clamped_x = max(pos.x, 0.0f);
    int2 i0 = int2(floor(float2(clamped_x, clamped_y)));
    int2 i1 = i0 + int2(1);
    float2 f = float2(clamped_x, clamped_y) - float2(i0);
    int y0 = min(i0.y, max(sz.y - 1, 0));
    int y1 = min(i1.y, max(sz.y - 1, 0));
    float a = (i0.x < sz.x) ? texture_load(sam, int2(i0.x, y0)).x : 0.0f;
    float b = (i1.x < sz.x) ? texture_load(sam, int2(i1.x, y0)).x : 0.0f;
    float c = (i0.x < sz.x) ? texture_load(sam, int2(i0.x, y1)).x : 0.0f;
    float d = (i1.x < sz.x) ? texture_load(sam, int2(i1.x, y1)).x : 0.0f;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
  }
  /* Closed (1): zero-gradient Neumann clamp on velocity traces. */
  return bilerp_scalar_clamped(sam, pos);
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

  float cell_h = float(max(texture_size(u_tx).y, 1));
  float2 start_cell = (axis == 0) ? float2(float(texel.x), float(texel.y) + 0.5f) :
                                    float2(float(texel.x) + 0.5f, float(texel.y));
  float2 src_cell = trace_rk2_cell(start_cell, timestep, cell_h);
  float2 fpos = (axis == 0) ? float2(src_cell.x, src_cell.y - 0.5f) :
                              float2(src_cell.x - 0.5f, src_cell.y);

  float val = bilerp_scalar_boundary(field_face_tx, fpos, boundary_mode);
  val *= exp(-max(dissipation, 0.0f) * abs(timestep));
  if (isnan(val) || isinf(val)) {
    val = 0.0f;
  }
  imageStore(out_face_img, texel, float4(val, 0.0f, 0.0f, 1.0f));
}
