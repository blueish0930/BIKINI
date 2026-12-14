/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_mg_pcg_update_p)

bool is_open_buf(int3 c, int3 size, int obmask)
{
  return obmask != 0 &&
         (((obmask & 1) != 0 && c.x == size.x - 1) || ((obmask & 2) != 0 && c.y == size.y - 1) ||
          ((obmask & 4) != 0 && c.z == size.z - 1) || ((obmask & 8) != 0 && c.x == 0) ||
          ((obmask & 16) != 0 && c.y == 0) || ((obmask & 32) != 0 && c.z == 0));
}

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(p_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  if ((ground_voxels > 0 && texel.y < ground_voxels) || is_open_buf(texel, size, open_buf_mask)) {
    imageStore(p_img, texel, float4(0.0f));
    return;
  }

  if (mode == 1) {
    float p_val = imageLoad(p_img, texel).x;
    imageStore(p_img, texel, float4(p_val - pcg_scalars[5], 0.0f, 0.0f, 1.0f));
    return;
  }
  if (mode == 2) {
    float r_val = imageLoad(p_img, texel).x;
    float ap_val = texelFetch(z_tx, texel, 0).x;
    imageStore(p_img, texel, float4(r_val - ap_val, 0.0f, 0.0f, 1.0f));
    return;
  }

  float beta = pcg_scalars[3];
  float z_val = texelFetch(z_tx, texel, 0).x;
  float p_val = imageLoad(p_img, texel).x;
  imageStore(p_img, texel, float4(z_val + beta * p_val, 0.0f, 0.0f, 1.0f));
}
