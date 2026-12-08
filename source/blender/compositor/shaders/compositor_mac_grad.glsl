/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_mac_grad)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 out_sz = imageSize(out_face_img);
  if (any(greaterThanEqual(texel, out_sz))) {
    return;
  }

  int2 p_sz = texture_size(pressure_tx);
  bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  bool open_y = (boundary_mode == 0);
  float u_in = texture_load(face_tx, texel).x;

  float w = 0.0f;
  float ov = 0.0f;
  float p_diff = 0.0f;
  bool closed_wall = false;

  if (axis == 0) {
    int j = clamp(texel.y, 0, max(p_sz.y - 1, 0));
    if (texel.x == 0) {
      if (!open_x) {
        closed_wall = true;
      }
      else {
        float sR = clamp(texture_load(obstacle_tx, int2(0, j)).x, 0.0f, 1.0f);
        w = (sR >= 0.98f) ? 0.0f : clamp(1.0f - sR, 0.0f, 1.0f);
        ov = texture_load(obstacle_vel_tx, int2(0, j)).x;
        p_diff = texture_load(pressure_tx, int2(0, j)).x - 0.0f;
      }
    }
    else if (texel.x == p_sz.x) {
      if (!open_x) {
        closed_wall = true;
      }
      else {
        float sL = clamp(texture_load(obstacle_tx, int2(p_sz.x - 1, j)).x, 0.0f, 1.0f);
        w = (sL >= 0.98f) ? 0.0f : clamp(1.0f - sL, 0.0f, 1.0f);
        ov = texture_load(obstacle_vel_tx, int2(p_sz.x - 1, j)).x;
        p_diff = 0.0f - texture_load(pressure_tx, int2(p_sz.x - 1, j)).x;
      }
    }
    else {
      int2 cL = int2(texel.x - 1, j);
      int2 cR = int2(texel.x, j);
      float sL = clamp(texture_load(obstacle_tx, cL).x, 0.0f, 1.0f);
      float sR = clamp(texture_load(obstacle_tx, cR).x, 0.0f, 1.0f);
      w = (sL >= 0.98f || sR >= 0.98f) ? 0.0f : clamp(1.0f - max(sL, sR), 0.0f, 1.0f);
      ov = 0.5f * (texture_load(obstacle_vel_tx, cL).x + texture_load(obstacle_vel_tx, cR).x);
      p_diff = texture_load(pressure_tx, cR).x - texture_load(pressure_tx, cL).x;
    }
  }
  else {
    int i = clamp(texel.x, 0, max(p_sz.x - 1, 0));
    if (texel.y == 0) {
      if (!open_y) {
        closed_wall = true;
      }
      else {
        float sT = clamp(texture_load(obstacle_tx, int2(i, 0)).x, 0.0f, 1.0f);
        w = (sT >= 0.98f) ? 0.0f : clamp(1.0f - sT, 0.0f, 1.0f);
        ov = texture_load(obstacle_vel_tx, int2(i, 0)).y;
        p_diff = texture_load(pressure_tx, int2(i, 0)).x - 0.0f;
      }
    }
    else if (texel.y == p_sz.y) {
      if (!open_y) {
        closed_wall = true;
      }
      else {
        float sB = clamp(texture_load(obstacle_tx, int2(i, p_sz.y - 1)).x, 0.0f, 1.0f);
        w = (sB >= 0.98f) ? 0.0f : clamp(1.0f - sB, 0.0f, 1.0f);
        ov = texture_load(obstacle_vel_tx, int2(i, p_sz.y - 1)).y;
        p_diff = 0.0f - texture_load(pressure_tx, int2(i, p_sz.y - 1)).x;
      }
    }
    else {
      int2 cB = int2(i, texel.y - 1);
      int2 cT = int2(i, texel.y);
      float sB = clamp(texture_load(obstacle_tx, cB).x, 0.0f, 1.0f);
      float sT = clamp(texture_load(obstacle_tx, cT).x, 0.0f, 1.0f);
      w = (sB >= 0.98f || sT >= 0.98f) ? 0.0f : clamp(1.0f - max(sB, sT), 0.0f, 1.0f);
      ov = 0.5f * (texture_load(obstacle_vel_tx, cB).y + texture_load(obstacle_vel_tx, cT).y);
      p_diff = texture_load(pressure_tx, cT).x - texture_load(pressure_tx, cB).x;
    }
  }

  float face_u = closed_wall ? 0.0f : ((w > 1e-4f) ? (u_in - p_diff) : ov);
  imageStore(out_face_img, texel, float4(face_u, 0.0f, 0.0f, 1.0f));
}
