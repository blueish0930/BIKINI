/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_non_divergent_div)

#include "gpu_shader_compositor_texture_utilities.glsl"

float axis_metric(float x_norm, float axisym, float ax_x)
{
  if (axisym <= 1e-5f) {
    return 1.0f;
  }
  float dx = x_norm - ax_x;
  float r = sqrt(dx * dx + 0.072f * 0.072f);
  float r_norm = clamp(r / 0.25f, 0.28f, 3.0f);
  return mix(1.0f, r_norm, clamp(axisym, 0.0f, 1.0f));
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(div_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float sC = clamp(texture_load(obstacle_tx, texel).x, 0.0f, 1.0f);
  if (sC >= 0.98f) {
    imageStore(div_img, texel, float4(0.0f));
    return;
  }

  bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  bool open_y = (boundary_mode == 0);

  float2 vC = texture_load(velocity_tx, texel).xy;
  float2 ovC = texture_load(obstacle_vel_tx, texel).xy;

  /* Consistent face-averaged finite-volume fluxes F = w * 0.5*(vC + vN) + (1-w) * ov_face. */
  float fL, wL = 0.0f;
  if (texel.x == 0) {
    if (open_x) {
      wL = clamp(1.0f - sC, 0.0f, 1.0f);
      fL = wL * vC.x + (1.0f - wL) * ovC.x;
    }
    else {
      fL = 0.0f;
    }
  }
  else {
    int2 tL = int2(texel.x - 1, texel.y);
    float sL = clamp(texture_load(obstacle_tx, tL).x, 0.0f, 1.0f);
    wL = (sL >= 0.98f) ? 0.0f : clamp(1.0f - max(sC, sL), 0.0f, 1.0f);
    float ovL = 0.5f * (ovC.x + texture_load(obstacle_vel_tx, tL).x);
    float vL = texture_load(velocity_tx, tL).x;
    fL = wL * 0.5f * (vL + vC.x) + (1.0f - wL) * ovL;
  }

  float fR, wR = 0.0f;
  if (texel.x == size.x - 1) {
    if (open_x) {
      wR = clamp(1.0f - sC, 0.0f, 1.0f);
      fR = wR * vC.x + (1.0f - wR) * ovC.x;
    }
    else {
      fR = 0.0f;
    }
  }
  else {
    int2 tR = int2(texel.x + 1, texel.y);
    float sR = clamp(texture_load(obstacle_tx, tR).x, 0.0f, 1.0f);
    wR = (sR >= 0.98f) ? 0.0f : clamp(1.0f - max(sC, sR), 0.0f, 1.0f);
    float ovR = 0.5f * (ovC.x + texture_load(obstacle_vel_tx, tR).x);
    float vR = texture_load(velocity_tx, tR).x;
    fR = wR * 0.5f * (vC.x + vR) + (1.0f - wR) * ovR;
  }

  float fB, wB = 0.0f;
  if (texel.y == 0) {
    if (open_y) {
      wB = clamp(1.0f - sC, 0.0f, 1.0f);
      fB = wB * vC.y + (1.0f - wB) * ovC.y;
    }
    else {
      fB = 0.0f;
    }
  }
  else {
    int2 tB = int2(texel.x, texel.y - 1);
    float sB = clamp(texture_load(obstacle_tx, tB).x, 0.0f, 1.0f);
    wB = (sB >= 0.98f) ? 0.0f : clamp(1.0f - max(sC, sB), 0.0f, 1.0f);
    float ovB = 0.5f * (ovC.y + texture_load(obstacle_vel_tx, tB).y);
    float vB = texture_load(velocity_tx, tB).y;
    fB = wB * 0.5f * (vB + vC.y) + (1.0f - wB) * ovB;
  }

  float fT, wT = 0.0f;
  if (texel.y == size.y - 1) {
    if (open_y) {
      wT = clamp(1.0f - sC, 0.0f, 1.0f);
      fT = wT * vC.y + (1.0f - wT) * ovC.y;
    }
    else {
      fT = 0.0f;
    }
  }
  else {
    int2 tT = int2(texel.x, texel.y + 1);
    float sT = clamp(texture_load(obstacle_tx, tT).x, 0.0f, 1.0f);
    wT = (sT >= 0.98f) ? 0.0f : clamp(1.0f - max(sC, sT), 0.0f, 1.0f);
    float ovT = 0.5f * (ovC.y + texture_load(obstacle_vel_tx, tT).y);
    float vT = texture_load(velocity_tx, tT).y;
    fT = wT * 0.5f * (vC.y + vT) + (1.0f - wT) * ovT;
  }

  if (wL + wR + wB + wT < 1e-4f) {
    imageStore(div_img, texel, float4(0.0f));
    return;
  }

  float inv_w = 1.0f / float(max(size.x, 1));
  float rL = axis_metric(float(texel.x) * inv_w, axisymmetry, axis_x);
  float rC = axis_metric((float(texel.x) + 0.5f) * inv_w, axisymmetry, axis_x);
  float rR = axis_metric(float(texel.x + 1) * inv_w, axisymmetry, axis_x);

  float extra = texture_load(extra_div_tx, texel).x * extra_div_scale;
  float div_val = (rR * fR - rL * fL) + rC * ((fT - fB) - extra);
  imageStore(div_img, texel, float4(div_val, 0.0f, 0.0f, 1.0f));
}
