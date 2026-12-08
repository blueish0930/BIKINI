/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_mac_to_collocated)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(velocity_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  int2 u_max = max(texture_size(u_tx) - int2(1), int2(0));
  int2 v_max = max(texture_size(v_tx) - int2(1), int2(0));

  float uL = texture_load(u_tx, min(texel, u_max)).x;
  float uR = texture_load(u_tx, min(texel + int2(1, 0), u_max)).x;
  float vB = texture_load(v_tx, min(texel, v_max)).x;
  float vT = texture_load(v_tx, min(texel + int2(0, 1), v_max)).x;

  imageStore(velocity_img, texel, float4(0.5f * (uL + uR), 0.5f * (vB + vT), 0.0f, 1.0f));
}
