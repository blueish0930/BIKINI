/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_mg_residual)

float2 eval_nbr(int3 nbr, int3 size)
{
  if (ground_voxels > 0 && nbr.y < ground_voxels) {
    return float2(0.0f, 0.0f);
  }
  if (nbr.x < 0 || nbr.x >= size.x || nbr.y < 0 || nbr.y >= size.y || nbr.z < 0 ||
      nbr.z >= size.z)
  {
    return (boundary_mode != 0) ? float2(0.0f, 0.0f) : float2(0.0f, 1.0f);
  }
  return float2(texelFetch(pressure_tx, nbr, 0).x, 1.0f);
}

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(residual_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  if (ground_voxels > 0 && texel.y < ground_voxels) {
    imageStore(residual_img, texel, float4(0.0f));
    return;
  }

  float pC = texelFetch(pressure_tx, texel, 0).x;
  float2 acc = float2(0.0f);
  acc += eval_nbr(texel - int3(1, 0, 0), size);
  acc += eval_nbr(texel + int3(1, 0, 0), size);
  acc += eval_nbr(texel - int3(0, 1, 0), size);
  acc += eval_nbr(texel + int3(0, 1, 0), size);
  acc += eval_nbr(texel - int3(0, 0, 1), size);
  acc += eval_nbr(texel + int3(0, 0, 1), size);

  float lp = acc.x - acc.y * pC;
  float rhs = texelFetch(rhs_tx, texel, 0).x;
  imageStore(residual_img, texel, float4(rhs - lp, 0.0f, 0.0f, 1.0f));
}
