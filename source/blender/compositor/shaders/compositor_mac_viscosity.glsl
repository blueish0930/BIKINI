/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_mac_viscosity)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 sz = imageSize(out_face_img);
  if (any(greaterThanEqual(texel, sz))) {
    return;
  }

  bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  bool open_y = (boundary_mode == 0);
  if (axis == 0 && !open_x && (texel.x == 0 || texel.x == sz.x - 1)) {
    imageStore(out_face_img, texel, float4(0.0f));
    return;
  }
  if (axis != 0 && !open_y && (texel.y == 0 || texel.y == sz.y - 1)) {
    imageStore(out_face_img, texel, float4(0.0f));
    return;
  }

  int2 o_sz = (axis == 0) ? int2(max(sz.x - 1, 1), sz.y) : int2(sz.x, max(sz.y - 1, 1));
  float s_here = 0.0f;
  float ov_here = 0.0f;
  if (axis == 0) {
    int j = clamp(texel.y, 0, max(o_sz.y - 1, 0));
    int i0 = clamp(texel.x - 1, 0, max(o_sz.x - 1, 0));
    int i1 = clamp(texel.x, 0, max(o_sz.x - 1, 0));
    s_here = max(clamp(texture_load(obstacle_tx, int2(i0, j)).x, 0.0f, 1.0f),
                 clamp(texture_load(obstacle_tx, int2(i1, j)).x, 0.0f, 1.0f));
    ov_here = 0.5f * (texture_load(obstacle_vel_tx, int2(i0, j)).x +
                      texture_load(obstacle_vel_tx, int2(i1, j)).x);
  }
  else {
    int i = clamp(texel.x, 0, max(o_sz.x - 1, 0));
    int j0 = clamp(texel.y - 1, 0, max(o_sz.y - 1, 0));
    int j1 = clamp(texel.y, 0, max(o_sz.y - 1, 0));
    s_here = max(clamp(texture_load(obstacle_tx, int2(i, j0)).x, 0.0f, 1.0f),
                 clamp(texture_load(obstacle_tx, int2(i, j1)).x, 0.0f, 1.0f));
    ov_here = 0.5f * (texture_load(obstacle_vel_tx, int2(i, j0)).y +
                      texture_load(obstacle_vel_tx, int2(i, j1)).y);
  }

  if (s_here >= 0.98f) {
    imageStore(out_face_img, texel, float4(ov_here, 0.0f, 0.0f, 1.0f));
    return;
  }

  float orig = texture_load(orig_face_tx, texel).x;
  int2 max_f = max(sz - int2(1), int2(0));
  float uL = texture_load(cur_face_tx, clamp(texel - int2(1, 0), int2(0), max_f)).x;
  float uR = texture_load(cur_face_tx, clamp(texel + int2(1, 0), int2(0), max_f)).x;
  float uB = texture_load(cur_face_tx, clamp(texel - int2(0, 1), int2(0), max_f)).x;
  float uT = texture_load(cur_face_tx, clamp(texel + int2(0, 1), int2(0), max_f)).x;

  float next_v = (orig + visc_coeff * (uL + uR + uB + uT)) / (1.0f + 4.0f * visc_coeff);
  imageStore(out_face_img, texel, float4(next_v, 0.0f, 0.0f, 1.0f));
}
