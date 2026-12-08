/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_mg_grad)

float fetch_p_bc(int3 nbr, float pC, int3 size, int bmode, int gv)
{
  if (gv > 0 && nbr.y < gv) {
    return pC;
  }
  if (nbr.x < 0 || nbr.x >= size.x || nbr.y < 0 || nbr.y >= size.y || nbr.z < 0 ||
      nbr.z >= size.z)
  {
    return (bmode != 0) ? pC : 0.0f;
  }
  return texelFetch(pressure_tx, nbr, 0).x;
}

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(velocity_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  if (ground_voxels > 0 && texel.y < ground_voxels) {
    imageStore(velocity_img, texel, float4(0.0f));
    return;
  }

  float3 v = texelFetch(velocity_tx, texel, 0).xyz;
  float pC = texelFetch(pressure_tx, texel, 0).x;
  float pL = fetch_p_bc(texel - int3(1, 0, 0), pC, size, boundary_mode, ground_voxels);
  float pR = fetch_p_bc(texel + int3(1, 0, 0), pC, size, boundary_mode, ground_voxels);
  float pB = fetch_p_bc(texel - int3(0, 1, 0), pC, size, boundary_mode, ground_voxels);
  float pT = fetch_p_bc(texel + int3(0, 1, 0), pC, size, boundary_mode, ground_voxels);
  float pK = fetch_p_bc(texel - int3(0, 0, 1), pC, size, boundary_mode, ground_voxels);
  float pF = fetch_p_bc(texel + int3(0, 0, 1), pC, size, boundary_mode, ground_voxels);

  v -= 0.5f * float3(pR - pL, pT - pB, pF - pK);

  if (ground_voxels > 0 && texel.y == ground_voxels) {
    v.y = max(v.y, 0.0f);
  }
  if (boundary_mode != 0) {
    if (texel.x == 0) {
      v.x = max(v.x, 0.0f);
    }
    if (texel.x == size.x - 1) {
      v.x = min(v.x, 0.0f);
    }
    if (texel.y == 0) {
      v.y = max(v.y, 0.0f);
    }
    if (texel.y == size.y - 1) {
      v.y = min(v.y, 0.0f);
    }
    if (texel.z == 0) {
      v.z = max(v.z, 0.0f);
    }
    if (texel.z == size.z - 1) {
      v.z = min(v.z, 0.0f);
    }
  }

  imageStore(velocity_img, texel, float4(v, 0.0f));
}
