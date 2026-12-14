/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_mg_pcg_update_xr)

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(x_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float alpha = pcg_scalars[4];
  float x_new = imageLoad(x_img, texel).x + alpha * texelFetch(p_tx, texel, 0).x;
  float r_new = imageLoad(r_img, texel).x - alpha * texelFetch(ap_tx, texel, 0).x;
  imageStore(x_img, texel, float4(x_new, 0.0f, 0.0f, 1.0f));
  imageStore(r_img, texel, float4(r_new, 0.0f, 0.0f, 1.0f));
}
