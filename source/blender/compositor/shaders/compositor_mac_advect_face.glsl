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

float load_scalar_boundary(sampler2D sam, int2 p, int2 sz, int bmode)
{
  if (bmode == 0) {
    if (p.x < 0 || p.y < 0 || p.x >= sz.x || p.y >= sz.y) {
      return 0.0f;
    }
    return texture_load(sam, p).x;
  }
  if (bmode == 2) {
    if (p.x >= sz.x) {
      return 0.0f;
    }
    int xc = max(p.x, 0);
    int yc = clamp(p.y, 0, max(sz.y - 1, 0));
    return texture_load(sam, int2(xc, yc)).x;
  }
  int2 pc = clamp(p, int2(0), max(sz - int2(1), int2(0)));
  return texture_load(sam, pc).x;
}

float catmull_rom_1d(float p0, float p1, float p2, float p3, float t)
{
  float t2 = t * t;
  float t3 = t2 * t;
  float w0 = -0.5f * t + t2 - 0.5f * t3;
  float w1 = 1.0f - 2.5f * t2 + 1.5f * t3;
  float w2 = 0.5f * t + 2.0f * t2 - 1.5f * t3;
  float w3 = -0.5f * t2 + 0.5f * t3;
  return w0 * p0 + w1 * p1 + w2 * p2 + w3 * p3;
}

/* Monotone clamped Catmull-Rom bicubic (Fedkiw et al. 2001): 3rd/4th-order spatial accuracy
 * preserving razor-thin vortex sheets while strictly preventing overshoot/ringing. */
float bicubic_scalar_boundary(sampler2D sam, float2 pos, int bmode)
{
  int2 sz = texture_size(sam);
  if (bmode == 0 && (pos.x <= -1.0f || pos.y <= -1.0f || pos.x >= float(sz.x) || pos.y >= float(sz.y)))
  {
    return 0.0f;
  }
  if (bmode == 2 && pos.x >= float(sz.x)) {
    return 0.0f;
  }
  int2 i0 = int2(floor(pos));
  float2 f = pos - float2(i0);

  float p00 = load_scalar_boundary(sam, i0 + int2(-1, -1), sz, bmode);
  float p10 = load_scalar_boundary(sam, i0 + int2(0, -1), sz, bmode);
  float p20 = load_scalar_boundary(sam, i0 + int2(1, -1), sz, bmode);
  float p30 = load_scalar_boundary(sam, i0 + int2(2, -1), sz, bmode);

  float p01 = load_scalar_boundary(sam, i0 + int2(-1, 0), sz, bmode);
  float p11 = load_scalar_boundary(sam, i0 + int2(0, 0), sz, bmode);
  float p21 = load_scalar_boundary(sam, i0 + int2(1, 0), sz, bmode);
  float p31 = load_scalar_boundary(sam, i0 + int2(2, 0), sz, bmode);

  float p02 = load_scalar_boundary(sam, i0 + int2(-1, 1), sz, bmode);
  float p12 = load_scalar_boundary(sam, i0 + int2(0, 1), sz, bmode);
  float p22 = load_scalar_boundary(sam, i0 + int2(1, 1), sz, bmode);
  float p32 = load_scalar_boundary(sam, i0 + int2(2, 1), sz, bmode);

  float p03 = load_scalar_boundary(sam, i0 + int2(-1, 2), sz, bmode);
  float p13 = load_scalar_boundary(sam, i0 + int2(0, 2), sz, bmode);
  float p23 = load_scalar_boundary(sam, i0 + int2(1, 2), sz, bmode);
  float p33 = load_scalar_boundary(sam, i0 + int2(2, 2), sz, bmode);

  float r0 = catmull_rom_1d(p00, p10, p20, p30, f.x);
  float r1 = catmull_rom_1d(p01, p11, p21, p31, f.x);
  float r2 = catmull_rom_1d(p02, p12, p22, p32, f.x);
  float r3 = catmull_rom_1d(p03, p13, p23, p33, f.x);
  float c = catmull_rom_1d(r0, r1, r2, r3, f.y);

  float min_v = min(min(p11, p21), min(p12, p22));
  float max_v = max(max(p11, p21), max(p12, p22));
  return clamp(c, min_v, max_v);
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

float sample_obs_cell(float2 pos_cell)
{
  return clamp(bilerp_scalar_clamped(obstacle_tx, pos_cell - float2(0.5f)), 0.0f, 1.0f);
}

float sample_obs_vel_axis(float2 pos_cell, int ax)
{
  int2 sz = texture_size(obstacle_vel_tx);
  float2 clamped = clamp(pos_cell - float2(0.5f), float2(0.0f), float2(max(sz - int2(1), int2(0))));
  int2 i0 = int2(floor(clamped));
  int2 i1 = min(i0 + int2(1), max(sz - int2(1), int2(0)));
  float2 f = clamped - float2(i0);
  float2 a = texture_load(obstacle_vel_tx, i0).xy;
  float2 b = texture_load(obstacle_vel_tx, int2(i1.x, i0.y)).xy;
  float2 c = texture_load(obstacle_vel_tx, int2(i0.x, i1.y)).xy;
  float2 d = texture_load(obstacle_vel_tx, i1).xy;
  float2 ov = mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
  return (ax == 0) ? ov.x : ov.y;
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
    if (sample_obs_cell(mid) > 0.55f) {
      /* Bisect to stay cleanly on the fluid side of the solid boundary instead of smearing
       * dead interior obstacle velocities into the wake. */
      float2 lo = cur;
      float2 hi = mid;
      for (int b = 0; b < 4; b++) {
        float2 m = 0.5f * (lo + hi);
        if (sample_obs_cell(m) > 0.55f) {
          hi = m;
        }
        else {
          lo = m;
        }
      }
      return lo;
    }
    float2 vm = sample_mac_vel(mid);
    float2 next_pos = cur - sub_dt * vm * cell_h;
    if (sample_obs_cell(next_pos) > 0.55f) {
      float2 lo = cur;
      float2 hi = next_pos;
      for (int b = 0; b < 4; b++) {
        float2 m = 0.5f * (lo + hi);
        if (sample_obs_cell(m) > 0.55f) {
          hi = m;
        }
        else {
          lo = m;
        }
      }
      return lo;
    }
    cur = next_pos;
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
  /* Faces squarely inside a solid carry the obstacle's own velocity (works for static & moving). */
  float s_here = sample_obs_cell(start_cell);
  if (s_here >= 0.92f) {
    float ov = sample_obs_vel_axis(start_cell, axis);
    imageStore(out_face_img, texel, float4(ov, 0.0f, 0.0f, 1.0f));
    return;
  }

  float2 src_cell = trace_rk2_cell(start_cell, timestep, cell_h);
  float2 fpos = (axis == 0) ? float2(src_cell.x, src_cell.y - 0.5f) :
                              float2(src_cell.x - 0.5f, src_cell.y);

  float val = (sample_obs_cell(src_cell) > 0.25f) ?
                  bilerp_scalar_boundary(field_face_tx, fpos, boundary_mode) :
                  bicubic_scalar_boundary(field_face_tx, fpos, boundary_mode);
  val *= exp(-max(dissipation, 0.0f) * abs(timestep));

  /* Pre-projection tangential No-Slip boundary-layer coupling (forward pass only).
   * Applied BEFORE Vorticity Confinement and MG-PCG Pressure Projection so the final velocity
   * field remains strictly divergence-free even in pure-Neumann Closed domains while shedding
   * crisp boundary-layer vortices from both static and moving obstacles. */
  if (timestep > 0.0f) {
    if (s_here > 0.05f) {
      float ov_here = sample_obs_vel_axis(start_cell, axis);
      val = mix(val, ov_here, 0.5f * s_here);
    }
    float2 perp = (axis == 0) ? float2(0.0f, 1.0f) : float2(1.0f, 0.0f);
    float w_neg = ((axis == 0 && texel.y > 0) || (axis != 0 && texel.x > 0)) ?
                      sample_obs_cell(start_cell - perp) :
                      0.0f;
    float w_pos = ((axis == 0 && texel.y < out_sz.y - 1) ||
                   (axis != 0 && texel.x < out_sz.x - 1)) ?
                      sample_obs_cell(start_cell + perp) :
                      0.0f;
    float s_perp = max(w_neg, w_pos);
    if (s_perp > 0.45f) {
      float ov_neg = sample_obs_vel_axis(start_cell - perp, axis);
      float ov_pos = sample_obs_vel_axis(start_cell + perp, axis);
      float w_sum = w_neg + w_pos;
      float ov_perp = (w_sum > 1e-4f) ? ((w_neg * ov_neg + w_pos * ov_pos) / w_sum) : 0.0f;
      float no_slip_drag = 0.35f * smoothstep(0.45f, 0.95f, s_perp);
      val = mix(val, ov_perp, no_slip_drag);
    }
  }

  if (isnan(val) || isinf(val)) {
    val = 0.0f;
  }
  imageStore(out_face_img, texel, float4(val, 0.0f, 0.0f, 1.0f));
}
