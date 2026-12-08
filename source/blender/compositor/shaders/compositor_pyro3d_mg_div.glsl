/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_mg_div)

bool is_solid_cell(int3 c, int3 size, int bmode, int gv)
{
  if (gv > 0 && c.y < gv) {
    return true;
  }
  if (bmode != 0) {
    return (c.x < 0 || c.x >= size.x || c.y < 0 || c.y >= size.y || c.z < 0 || c.z >= size.z);
  }
  return false;
}

float3 fetch_vel_bc(int3 c, float3 vC, int3 size, int bmode, int gv)
{
  if (is_solid_cell(c, size, bmode, gv)) {
    return -vC;
  }
  if (c.x < 0 || c.x >= size.x || c.y < 0 || c.y >= size.y || c.z < 0 || c.z >= size.z) {
    return vC;
  }
  return texelFetch(velocity_tx, c, 0).xyz;
}

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(rhs_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  if (ground_voxels > 0 && texel.y < ground_voxels) {
    imageStore(rhs_img, texel, float4(0.0f));
    return;
  }

  float3 vC = texelFetch(velocity_tx, texel, 0).xyz;
  float3 vL = fetch_vel_bc(texel - int3(1, 0, 0), vC, size, boundary_mode, ground_voxels);
  float3 vR = fetch_vel_bc(texel + int3(1, 0, 0), vC, size, boundary_mode, ground_voxels);
  float3 vB = fetch_vel_bc(texel - int3(0, 1, 0), vC, size, boundary_mode, ground_voxels);
  float3 vT = fetch_vel_bc(texel + int3(0, 1, 0), vC, size, boundary_mode, ground_voxels);
  float3 vK = fetch_vel_bc(texel - int3(0, 0, 1), vC, size, boundary_mode, ground_voxels);
  float3 vF = fetch_vel_bc(texel + int3(0, 0, 1), vC, size, boundary_mode, ground_voxels);

  float div_v = 0.5f * ((vR.x - vL.x) + (vT.y - vB.y) + (vF.z - vK.z));
  float target_div = texelFetch(div_tx, texel, 0).x * cell_h;
  float rhs = div_v - target_div;

  imageStore(rhs_img, texel, float4(rhs, 0.0f, 0.0f, 1.0f));
}
