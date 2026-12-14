/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_resize_copy_scalar)

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 dst_size = imageSize(dst_img);
  if (any(greaterThanEqual(texel, dst_size))) {
    return;
  }

  int3 src_size = textureSize(src_tx, 0);
  int3 src_c = texel + int3(delta_x, delta_y, delta_z);
  float val = 0.0f;
  if (all(greaterThanEqual(src_c, int3(0))) && all(lessThan(src_c, src_size))) {
    val = texelFetch(src_tx, src_c, 0).x;
  }
  imageStore(dst_img, texel, float4(val, 0.0f, 0.0f, 1.0f));
}
