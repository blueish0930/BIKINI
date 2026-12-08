/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_mg_restrict)

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size_c = imageSize(coarse_img);
  if (any(greaterThanEqual(texel, size_c))) {
    return;
  }

  int3 size_f = textureSize(fine_tx, 0);
  int3 base = texel * 2;
  float acc = 0.0f;
  for (int dz = 0; dz < 2; dz++) {
    for (int dy = 0; dy < 2; dy++) {
      for (int dx = 0; dx < 2; dx++) {
        int3 fc = clamp(base + int3(dx, dy, dz), int3(0), size_f - 1);
        acc += texelFetch(fine_tx, fc, 0).x;
      }
    }
  }
  float res = (acc * 0.125f) * rhs_scale;
  imageStore(coarse_img, texel, float4(res, 0.0f, 0.0f, 1.0f));
}
