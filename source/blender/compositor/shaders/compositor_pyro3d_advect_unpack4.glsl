/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_advect_unpack4)

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(f0_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float4 v = texelFetch(packed_tx, texel, 0);
  v.x *= damp_params.x;
  v.y *= damp_params.y;
  v.z *= damp_params.x;
  v.w *= damp_params.z;
  if (damp_params.w > 0.5f) {
    v = max(v, float4(0.0f));
  }

  imageStore(f0_img, texel, float4(v.x, 0.0f, 0.0f, 1.0f));
  imageStore(f1_img, texel, float4(v.y, 0.0f, 0.0f, 1.0f));
  imageStore(f2_img, texel, float4(v.z, 0.0f, 0.0f, 1.0f));
  imageStore(f3_img, texel, float4(v.w, 0.0f, 0.0f, 1.0f));
}
