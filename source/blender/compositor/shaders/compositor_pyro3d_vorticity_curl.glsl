/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_vorticity_curl)

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(curl_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float3 vL = texelFetch(velocity_tx, clamp(texel - int3(1, 0, 0), int3(0), size - 1), 0).xyz;
  float3 vR = texelFetch(velocity_tx, clamp(texel + int3(1, 0, 0), int3(0), size - 1), 0).xyz;
  float3 vB = texelFetch(velocity_tx, clamp(texel - int3(0, 1, 0), int3(0), size - 1), 0).xyz;
  float3 vT = texelFetch(velocity_tx, clamp(texel + int3(0, 1, 0), int3(0), size - 1), 0).xyz;
  float3 vK = texelFetch(velocity_tx, clamp(texel - int3(0, 0, 1), int3(0), size - 1), 0).xyz;
  float3 vF = texelFetch(velocity_tx, clamp(texel + int3(0, 0, 1), int3(0), size - 1), 0).xyz;

  /* Voxel-scaled curl w = 0.5 * (dv/d_nbr). */
  float3 curl_v = 0.5f * float3((vT.z - vB.z) - (vF.y - vK.y),
                                (vF.x - vK.x) - (vR.z - vL.z),
                                (vR.y - vL.y) - (vT.x - vB.x));
  imageStore(curl_img, texel, float4(curl_v, length(curl_v)));
}
