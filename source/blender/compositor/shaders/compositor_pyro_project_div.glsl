/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro_project_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro_project_div)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(rhs_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float solid_c = texture_load(collision_tx, texel).x;
  if (solid_c > 0.5f) {
    imageStore(rhs_img, texel, float4(0.0f));
    return;
  }

  int2 tL = int2(max(texel.x - 1, 0), texel.y);
  int2 tR = int2(min(texel.x + 1, size.x - 1), texel.y);
  int2 tB = int2(texel.x, max(texel.y - 1, 0));
  int2 tT = int2(texel.x, min(texel.y + 1, size.y - 1));

  float vL = (texture_load(collision_tx, tL).x > 0.5f) ? 0.0f : texture_load(velocity_tx, tL).x;
  float vR = (texture_load(collision_tx, tR).x > 0.5f) ? 0.0f : texture_load(velocity_tx, tR).x;
  float vB = (texture_load(collision_tx, tB).x > 0.5f) ? 0.0f : texture_load(velocity_tx, tB).y;
  float vT = (texture_load(collision_tx, tT).x > 0.5f) ? 0.0f : texture_load(velocity_tx, tT).y;

  float extra_div = texture_load(extra_div_tx, texel).x;
  float div_val = 0.5f * ((vR - vL) + (vT - vB)) - extra_div;
  imageStore(rhs_img, texel, float4(div_val, 0.0f, 0.0f, 1.0f));
}
