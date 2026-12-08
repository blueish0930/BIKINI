/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_mg_prolong)

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(out_fine_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float3 uvw = (float3(texel) + 0.5f) / float3(size);
  float fine_v = texelFetch(fine_tx, texel, 0).x;
  float coarse_v = texture(coarse_tx, uvw).x;
  imageStore(out_fine_img, texel, float4(fine_v + alpha * coarse_v, 0.0f, 0.0f, 1.0f));
}
