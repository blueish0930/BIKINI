/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro_project_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro_project_jacobi)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(pressure_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float solid_c = texture_load(collision_tx, texel).x;
  if (solid_c > 0.5f) {
    imageStore(pressure_img, texel, float4(0.0f));
    return;
  }

  float pC = texture_load(pressure_tx, texel).x;
  int2 tL = int2(max(texel.x - 1, 0), texel.y);
  int2 tR = int2(min(texel.x + 1, size.x - 1), texel.y);
  int2 tB = int2(texel.x, max(texel.y - 1, 0));
  int2 tT = int2(texel.x, min(texel.y + 1, size.y - 1));

  /* Neumann BC on obstacle faces: solid neighbor inherits center pressure. */
  float pL = (texture_load(collision_tx, tL).x > 0.5f) ? pC : texture_load(pressure_tx, tL).x;
  float pR = (texture_load(collision_tx, tR).x > 0.5f) ? pC : texture_load(pressure_tx, tR).x;
  float pB = (texture_load(collision_tx, tB).x > 0.5f) ? pC : texture_load(pressure_tx, tB).x;
  float pT = (texture_load(collision_tx, tT).x > 0.5f) ? pC : texture_load(pressure_tx, tT).x;

  float rhs = texture_load(rhs_tx, texel).x;
  float p_next = 0.25f * (pL + pR + pB + pT - rhs);
  imageStore(pressure_img, texel, float4(p_next, 0.0f, 0.0f, 1.0f));
}
