/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_mac_curl)

#include "gpu_shader_compositor_texture_utilities.glsl"

float sample_cell_u(int x, int y, int2 cell_sz)
{
  int xc = clamp(x, 0, max(cell_sz.x - 1, 0));
  int yc = clamp(y, 0, max(cell_sz.y - 1, 0));
  float u0 = texture_load(u_tx, int2(xc, yc)).x;
  float u1 = texture_load(u_tx, int2(xc + 1, yc)).x;
  return 0.5f * (u0 + u1);
}

float sample_cell_v(int x, int y, int2 cell_sz)
{
  int xc = clamp(x, 0, max(cell_sz.x - 1, 0));
  int yc = clamp(y, 0, max(cell_sz.y - 1, 0));
  float v0 = texture_load(v_tx, int2(xc, yc)).x;
  float v1 = texture_load(v_tx, int2(xc, yc + 1)).x;
  return 0.5f * (v0 + v1);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(curl_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float sC = clamp(texture_load(obstacle_tx, texel).x, 0.0f, 1.0f);
  /* Preserve real boundary-layer vorticity right outside solid walls; only zero strictly inside
   * solid cells so wall-shed eddies can detach and roll up cleanly. */
  float mask = 1.0f - smoothstep(0.65f, 0.90f, sC);

  float vL = sample_cell_v(texel.x - 1, texel.y, size);
  float vR = sample_cell_v(texel.x + 1, texel.y, size);
  float uB = sample_cell_u(texel.x, texel.y - 1, size);
  float uT = sample_cell_u(texel.x, texel.y + 1, size);

  float omega = 0.5f * ((vR - vL) - (uT - uB)) * mask;
  imageStore(curl_img, texel, float4(omega, 0.0f, 0.0f, 1.0f));
}
