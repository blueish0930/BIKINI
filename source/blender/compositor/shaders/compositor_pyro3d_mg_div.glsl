/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"
#include "gpu_shader_pyro_blocks_lib.glsl"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_mg_div)

bool is_open_buf(int3 c, int3 size, int obmask)
{
  return obmask != 0 &&
         (((obmask & 1) != 0 && c.x == size.x - 1) || ((obmask & 2) != 0 && c.y == size.y - 1) ||
          ((obmask & 4) != 0 && c.z == size.z - 1) || ((obmask & 8) != 0 && c.x == 0) ||
          ((obmask & 16) != 0 && c.y == 0) || ((obmask & 32) != 0 && c.z == 0));
}

bool is_solid_cell(int3 c, int3 size, int bmode, int gv, int wmask)
{
  if (gv > 0 && c.y < gv) {
    return true;
  }
  if (bmode != 0) {
    if (c.x < 0 && (wmask & 1) != 0) {
      return true;
    }
    if (c.x >= size.x && (wmask & 2) != 0) {
      return true;
    }
    if (c.y < 0 && (wmask & 4) != 0) {
      return true;
    }
    if (c.y >= size.y && (wmask & 8) != 0) {
      return true;
    }
    if (c.z < 0 && (wmask & 16) != 0) {
      return true;
    }
    if (c.z >= size.z && (wmask & 32) != 0) {
      return true;
    }
  }
  return false;
}

float3 fetch_vel_bc(int3 c, float3 vC, int3 size, int bmode, int gv, int wmask, bool compact)
{
  if (is_solid_cell(c, size, bmode, gv, wmask)) {
    return compact ? float3(0.0f) : -vC;
  }
  if (c.x < 0 || c.x >= size.x || c.y < 0 || c.y >= size.y || c.z < 0 || c.z >= size.z) {
    return vC;
  }
  return texelFetch(velocity_tx, c, 0).xyz;
}

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  if (pyro_blocks[0] != 0xffffffffu) {
    int mode_brick = 0;
    uint brick = gl_WorkGroupID.y * 32u + gl_WorkGroupID.x / (mode_brick == 1 ? 2u : 4u);
    if (brick >= pyro_blocks[0]) {
      return;
    }
    texel = pyro_brick_coord(mode_brick, pyro_blocks[4u + brick]);
  }
  int3 size = imageSize(rhs_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  if ((ground_voxels > 0 && texel.y < ground_voxels) || is_open_buf(texel, size, open_buf_mask)) {
    imageStore(rhs_img, texel, float4(0.0f));
    return;
  }

  float3 vC = texelFetch(velocity_tx, texel, 0).xyz;
  float div_v = 0.0f;
  if (stencil_dir > 0) {
    float3 vC_face = vC;
    if (is_solid_cell(texel - int3(1, 0, 0), size, boundary_mode, ground_voxels, wall_mask)) {
      vC_face.x = 0.0f;
    }
    if (is_solid_cell(texel - int3(0, 1, 0), size, boundary_mode, ground_voxels, wall_mask)) {
      vC_face.y = 0.0f;
    }
    if (is_solid_cell(texel - int3(0, 0, 1), size, boundary_mode, ground_voxels, wall_mask)) {
      vC_face.z = 0.0f;
    }
    float3 vR = fetch_vel_bc(
        texel + int3(1, 0, 0), vC, size, boundary_mode, ground_voxels, wall_mask, true);
    float3 vT = fetch_vel_bc(
        texel + int3(0, 1, 0), vC, size, boundary_mode, ground_voxels, wall_mask, true);
    float3 vF = fetch_vel_bc(
        texel + int3(0, 0, 1), vC, size, boundary_mode, ground_voxels, wall_mask, true);
    div_v = (vR.x - vC_face.x) + (vT.y - vC_face.y) + (vF.z - vC_face.z);
  }
  else if (stencil_dir < 0) {
    float3 vC_face = vC;
    if (is_solid_cell(texel + int3(1, 0, 0), size, boundary_mode, ground_voxels, wall_mask)) {
      vC_face.x = 0.0f;
    }
    if (is_solid_cell(texel + int3(0, 1, 0), size, boundary_mode, ground_voxels, wall_mask)) {
      vC_face.y = 0.0f;
    }
    if (is_solid_cell(texel + int3(0, 0, 1), size, boundary_mode, ground_voxels, wall_mask)) {
      vC_face.z = 0.0f;
    }
    float3 vL = fetch_vel_bc(
        texel - int3(1, 0, 0), vC, size, boundary_mode, ground_voxels, wall_mask, true);
    float3 vB = fetch_vel_bc(
        texel - int3(0, 1, 0), vC, size, boundary_mode, ground_voxels, wall_mask, true);
    float3 vK = fetch_vel_bc(
        texel - int3(0, 0, 1), vC, size, boundary_mode, ground_voxels, wall_mask, true);
    div_v = (vC_face.x - vL.x) + (vC_face.y - vB.y) + (vC_face.z - vK.z);
  }
  else {
    float3 vL = fetch_vel_bc(
        texel - int3(1, 0, 0), vC, size, boundary_mode, ground_voxels, wall_mask, false);
    float3 vR = fetch_vel_bc(
        texel + int3(1, 0, 0), vC, size, boundary_mode, ground_voxels, wall_mask, false);
    float3 vB = fetch_vel_bc(
        texel - int3(0, 1, 0), vC, size, boundary_mode, ground_voxels, wall_mask, false);
    float3 vT = fetch_vel_bc(
        texel + int3(0, 1, 0), vC, size, boundary_mode, ground_voxels, wall_mask, false);
    float3 vK = fetch_vel_bc(
        texel - int3(0, 0, 1), vC, size, boundary_mode, ground_voxels, wall_mask, false);
    float3 vF = fetch_vel_bc(
        texel + int3(0, 0, 1), vC, size, boundary_mode, ground_voxels, wall_mask, false);
    div_v = 0.5f * ((vR.x - vL.x) + (vT.y - vB.y) + (vF.z - vK.z));
  }
  float target_div = texelFetch(div_tx, texel, 0).x * cell_h;
  /* Solve SPD (-L) p = target_div - div_v. */
  float rhs = target_div - div_v;
  /* A bad face must not contaminate the entire elliptic solve. Check the
   * exponent directly, including when compiling with fast math enabled. */
  if ((floatBitsToUint(rhs) & 0x7f800000u) == 0x7f800000u) {
    rhs = 0.0f;
  }

  imageStore(rhs_img, texel, float4(rhs, 0.0f, 0.0f, 1.0f));
}
