/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_non_divergent_grad)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(velocity_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float sC = clamp(texture_load(obstacle_tx, texel).x, 0.0f, 1.0f);
  float2 ovelC = texture_load(obstacle_vel_tx, texel).xy;
  if (sC >= 0.98f) {
    imageStore(velocity_img, texel, float4(ovelC, 0.0f, 1.0f));
    return;
  }

  float pC = texture_load(pressure_tx, texel).x;
  bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  bool open_y = (boundary_mode == 0);

  float pL, wL;
  if (texel.x == 0) {
    if (open_x) {
      wL = clamp(1.0f - sC, 0.0f, 1.0f);
      pL = 0.0f;
    }
    else {
      wL = 0.0f;
      pL = pC;
    }
  }
  else {
    int2 tL = int2(texel.x - 1, texel.y);
    float sL = clamp(texture_load(obstacle_tx, tL).x, 0.0f, 1.0f);
    wL = (sL >= 0.98f) ? 0.0f : clamp(1.0f - max(sC, sL), 0.0f, 1.0f);
    pL = (wL > 0.0f) ? texture_load(pressure_tx, tL).x : pC;
  }

  float pR, wR;
  if (texel.x == size.x - 1) {
    if (open_x) {
      wR = clamp(1.0f - sC, 0.0f, 1.0f);
      pR = 0.0f;
    }
    else {
      wR = 0.0f;
      pR = pC;
    }
  }
  else {
    int2 tR = int2(texel.x + 1, texel.y);
    float sR = clamp(texture_load(obstacle_tx, tR).x, 0.0f, 1.0f);
    wR = (sR >= 0.98f) ? 0.0f : clamp(1.0f - max(sC, sR), 0.0f, 1.0f);
    pR = (wR > 0.0f) ? texture_load(pressure_tx, tR).x : pC;
  }

  float pB, wB;
  if (texel.y == 0) {
    if (open_y) {
      wB = clamp(1.0f - sC, 0.0f, 1.0f);
      pB = 0.0f;
    }
    else {
      wB = 0.0f;
      pB = pC;
    }
  }
  else {
    int2 tB = int2(texel.x, texel.y - 1);
    float sB = clamp(texture_load(obstacle_tx, tB).x, 0.0f, 1.0f);
    wB = (sB >= 0.98f) ? 0.0f : clamp(1.0f - max(sC, sB), 0.0f, 1.0f);
    pB = (wB > 0.0f) ? texture_load(pressure_tx, tB).x : pC;
  }

  float pT, wT;
  if (texel.y == size.y - 1) {
    if (open_y) {
      wT = clamp(1.0f - sC, 0.0f, 1.0f);
      pT = 0.0f;
    }
    else {
      wT = 0.0f;
      pT = pC;
    }
  }
  else {
    int2 tT = int2(texel.x, texel.y + 1);
    float sT = clamp(texture_load(obstacle_tx, tT).x, 0.0f, 1.0f);
    wT = (sT >= 0.98f) ? 0.0f : clamp(1.0f - max(sC, sT), 0.0f, 1.0f);
    pT = (wT > 0.0f) ? texture_load(pressure_tx, tT).x : pC;
  }

  float2 vel = texture_load(velocity_tx, texel).xy;
  float wx = wL + wR;
  float wy = wB + wT;
  /* Never divide by tiny wx < 1 on partial obstacle cells (that blows up wall pressure gradient);
   * max(wx, 1.0f) equals 2 on interior fluid (central diff 0.5*(pR-pL)), 1 on clean wall, and
   * smoothly tapers toward 0 inside partial solid rims. */
  float gx = (wx > 1e-4f) ? ((wR * (pR - pC) + wL * (pC - pL)) / max(wx, 1.0f)) : 0.0f;
  float gy = (wy > 1e-4f) ? ((wT * (pT - pC) + wB * (pC - pB)) / max(wy, 1.0f)) : 0.0f;
  vel -= float2(gx, gy);
  if (wx <= 1e-4f) {
    vel.x = ovelC.x;
  }
  if (wy <= 1e-4f) {
    vel.y = ovelC.y;
  }

  if (!open_x) {
    if (texel.x == 0 && vel.x < 0.0f) {
      vel.x = 0.0f;
    }
    if (texel.x == size.x - 1 && vel.x > 0.0f) {
      vel.x = 0.0f;
    }
  }
  if (!open_y) {
    if (texel.y == 0 && vel.y < 0.0f) {
      vel.y = 0.0f;
    }
    if (texel.y == size.y - 1 && vel.y > 0.0f) {
      vel.y = 0.0f;
    }
  }

  imageStore(velocity_img, texel, float4(vel, 0.0f, 1.0f));
}
