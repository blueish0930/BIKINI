/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"
#include "gpu_shader_pyro_blocks_lib.glsl"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_mg_residual)

bool is_open_buf(int3 c, int3 size, int obmask)
{
  return obmask != 0 &&
         (((obmask & 1) != 0 && c.x == size.x - 1) || ((obmask & 2) != 0 && c.y == size.y - 1) ||
          ((obmask & 4) != 0 && c.z == size.z - 1) || ((obmask & 8) != 0 && c.x == 0) ||
          ((obmask & 16) != 0 && c.y == 0) || ((obmask & 32) != 0 && c.z == 0));
}

float2 eval_nbr(int3 nbr, int3 size)
{
  if (ground_voxels > 0 && nbr.y < ground_voxels) {
    return float2(0.0f, 0.0f);
  }
  if (nbr.x < 0 || nbr.x >= size.x || nbr.y < 0 || nbr.y >= size.y || nbr.z < 0 ||
      nbr.z >= size.z)
  {
    if (boundary_mode != 0) {
      if ((nbr.x < 0 && (wall_mask & 1) != 0) || (nbr.x >= size.x && (wall_mask & 2) != 0) ||
          (nbr.y < 0 && (wall_mask & 4) != 0) || (nbr.y >= size.y && (wall_mask & 8) != 0) ||
          (nbr.z < 0 && (wall_mask & 16) != 0) || (nbr.z >= size.z && (wall_mask & 32) != 0))
      {
        return float2(0.0f, 0.0f);
      }
    }
    return float2(0.0f, 1.0f);
  }
  if (is_open_buf(nbr, size, open_buf_mask)) {
    return float2(0.0f, 1.0f);
  }
  return float2(texelFetch(pressure_tx, nbr, 0).x, 1.0f);
}

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  if (pyro_blocks[0] != 0xffffffffu) {
    int mode_brick = 0;
    uint slot = pyro_mg_slot(brick_level, mode_brick);
    if (slot >= pyro_blocks[0]) {
      return;
    }
    texel = pyro_mg_coord(brick_level, mode_brick, pyro_blocks[4u + slot]);
  }
  int3 size = imageSize(residual_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  if ((ground_voxels > 0 && texel.y < ground_voxels) || is_open_buf(texel, size, open_buf_mask)) {
    imageStore(residual_img, texel, float4(0.0f));
    return;
  }

  float pC = texelFetch(pressure_tx, texel, 0).x;
  int min_int_y = max(1, ground_voxels + 1);
  float2 acc = float2(0.0f);
  if (all(greaterThan(texel, int3(1, min_int_y, 1))) && all(lessThan(texel, size - 2))) {
    acc.x = texelFetch(pressure_tx, texel - int3(1, 0, 0), 0).x +
            texelFetch(pressure_tx, texel + int3(1, 0, 0), 0).x +
            texelFetch(pressure_tx, texel - int3(0, 1, 0), 0).x +
            texelFetch(pressure_tx, texel + int3(0, 1, 0), 0).x +
            texelFetch(pressure_tx, texel - int3(0, 0, 1), 0).x +
            texelFetch(pressure_tx, texel + int3(0, 0, 1), 0).x;
    acc.y = 6.0f;
  }
  else {
    acc += eval_nbr(texel - int3(1, 0, 0), size);
    acc += eval_nbr(texel + int3(1, 0, 0), size);
    acc += eval_nbr(texel - int3(0, 1, 0), size);
    acc += eval_nbr(texel + int3(0, 1, 0), size);
    acc += eval_nbr(texel - int3(0, 0, 1), size);
    acc += eval_nbr(texel + int3(0, 0, 1), size);
  }

  float ap = acc.y * pC - acc.x;
  float rhs = texelFetch(rhs_tx, texel, 0).x;
  imageStore(residual_img, texel, float4(rhs - ap, 0.0f, 0.0f, 1.0f));
}
