/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_brick_max)

void main()
{
  int3 b_texel = int3(gl_GlobalInvocationID.xyz);
  int3 b_size = imageSize(brick_img);
  if (any(greaterThanEqual(b_texel, b_size))) {
    return;
  }

  int3 f_size = textureSize(density_tx, 0);
  int3 start = max((b_texel * f_size) / b_size - int3(2), int3(0));
  int3 stop = min(((b_texel + int3(1)) * f_size + b_size - int3(1)) / b_size + int3(2), f_size);

  float occ_max = 0.0f;
  for (int z = start.z; z < stop.z; z++) {
    for (int y = start.y; y < stop.y; y++) {
      for (int x = start.x; x < stop.x; x++) {
        int3 c = int3(x, y, z);
        float d = texelFetch(density_tx, c, 0).x;
        float f = texelFetch(flame_tx, c, 0).x;
        float t = texelFetch(temperature_tx, c, 0).x;
        float occ = max(max(d, f), max(t - 0.1f, 0.0f) * 0.25f);
        occ_max = max(occ_max, occ);
      }
    }
  }

  imageStore(brick_img, b_texel, float4(occ_max, 0.0f, 0.0f, 1.0f));
}
