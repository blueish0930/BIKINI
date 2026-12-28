/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_mg_init_weights)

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
  int2 size = imageSize(weights_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float sC = clamp(texture_load(obstacle_tx, texel).x, 0.0f, 1.0f);
  if (sC >= 0.98f) {
    imageStore(weights_img, texel, float4(0.0f));
    return;
  }

  bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  bool open_y = (boundary_mode == 0);
  /* Pure-Neumann Closed domains have a constant pressure nullspace (A*1 = 0) which destabilizes
   * MG-PCG dot products when discrete obstacle/divergence rounding is non-zero. Pinning corner
   * gauge weights (p=0) keeps the Galerkin hierarchy strictly SPD across all levels while
   * compositor_mac_grad still enforces zero normal velocity on all 4 closed domain walls. */
  bool closed_pin_corner = (!open_x && !open_y) &&
                           ((texel.x == 0 || texel.x == size.x - 1) &&
                            (texel.y == 0 || texel.y == size.y - 1));

  float wL = 0.0f;
  if (texel.x == 0) {
    wL = (open_x || closed_pin_corner) ? clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f;
  }
  else {
    float sL = clamp(texture_load(obstacle_tx, int2(texel.x - 1, texel.y)).x, 0.0f, 1.0f);
    wL = (sL >= 0.98f) ? 0.0f : clamp(1.0f - max(sC, sL), 0.0f, 1.0f);
  }

  float wR = 0.0f;
  if (texel.x == size.x - 1) {
    wR = (open_x || closed_pin_corner) ? clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f;
  }
  else {
    float sR = clamp(texture_load(obstacle_tx, int2(texel.x + 1, texel.y)).x, 0.0f, 1.0f);
    wR = (sR >= 0.98f) ? 0.0f : clamp(1.0f - max(sC, sR), 0.0f, 1.0f);
  }

  float wB = 0.0f;
  if (texel.y == 0) {
    wB = open_y ? clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f;
  }
  else {
    float sB = clamp(texture_load(obstacle_tx, int2(texel.x, texel.y - 1)).x, 0.0f, 1.0f);
    wB = (sB >= 0.98f) ? 0.0f : clamp(1.0f - max(sC, sB), 0.0f, 1.0f);
  }

  float wT = 0.0f;
  if (texel.y == size.y - 1) {
    wT = open_y ? clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f;
  }
  else {
    float sT = clamp(texture_load(obstacle_tx, int2(texel.x, texel.y + 1)).x, 0.0f, 1.0f);
    wT = (sT >= 0.98f) ? 0.0f : clamp(1.0f - max(sC, sT), 0.0f, 1.0f);
  }

  float inv_w = 1.0f / float(max(size.x, 1));
  float rL = axis_metric(float(texel.x) * inv_w, axisymmetry, axis_x);
  float rC = axis_metric((float(texel.x) + 0.5f) * inv_w, axisymmetry, axis_x);
  float rR = axis_metric(float(texel.x + 1) * inv_w, axisymmetry, axis_x);
  imageStore(weights_img, texel, float4(wL * rL, wR * rR, wB * rC, wT * rC));
}
