/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_advect_pack4)

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(packed_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float f0 = texelFetch(f0_tx, texel, 0).x;
  float f1 = texelFetch(f1_tx, texel, 0).x;
  float f2 = texelFetch(f2_tx, texel, 0).x;
  float f3 = texelFetch(f3_tx, texel, 0).x;
  imageStore(packed_img, texel, float4(f0, f1, f2, f3));
}
