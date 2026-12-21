/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"
#include "gpu_shader_pyro_blocks_lib.glsl"

#ifdef PYRO_VEL_F32
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_mg_grad_f32)
#else
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_mg_grad)
#endif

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

float fetch_p_bc(int3 nbr, float pC, int3 size, int bmode, int gv, int wmask)
{
  if (gv > 0 && nbr.y < gv) {
    return pC;
  }
  if (nbr.x < 0 || nbr.x >= size.x || nbr.y < 0 || nbr.y >= size.y || nbr.z < 0 ||
      nbr.z >= size.z)
  {
    if (bmode != 0) {
      if ((nbr.x < 0 && (wmask & 1) != 0) || (nbr.x >= size.x && (wmask & 2) != 0) ||
          (nbr.y < 0 && (wmask & 4) != 0) || (nbr.y >= size.y && (wmask & 8) != 0) ||
          (nbr.z < 0 && (wmask & 16) != 0) || (nbr.z >= size.z && (wmask & 32) != 0))
      {
        return pC;
      }
    }
    return 0.0f;
  }
  return texelFetch(pressure_tx, nbr, 0).x;
}

bool listed_cell(int3 p, int3 size)
{
  if (any(lessThan(p, int3(0))) || any(greaterThanEqual(p, size)) || p.y < ground_voxels) {
    return false;
  }
  int3 tile = p / 8;
  int3 dims = size / 8;
  return active_flags[(tile.z * dims.y + tile.y) * dims.x + tile.x] != 0u;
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
  float3 grad_p = float3(0.0f);
  if (stencil_dir > 0) {
    float pL = fetch_p_bc(texel - int3(1, 0, 0), pC, size, boundary_mode, ground_voxels, wall_mask);
    float pB = fetch_p_bc(texel - int3(0, 1, 0), pC, size, boundary_mode, ground_voxels, wall_mask);
    float pK = fetch_p_bc(texel - int3(0, 0, 1), pC, size, boundary_mode, ground_voxels, wall_mask);
    grad_p = float3(pC - pL, pC - pB, pC - pK);
    v -= grad_p;
    if (is_solid_cell(texel - int3(1, 0, 0), size, boundary_mode, ground_voxels, wall_mask)) {
      v.x = 0.0f;
    }
    if (is_solid_cell(texel - int3(0, 1, 0), size, boundary_mode, ground_voxels, wall_mask)) {
      v.y = 0.0f;
    }
    if (is_solid_cell(texel - int3(0, 0, 1), size, boundary_mode, ground_voxels, wall_mask)) {
      v.z = 0.0f;
    }
  }
  else if (stencil_dir < 0) {
    float pR = fetch_p_bc(texel + int3(1, 0, 0), pC, size, boundary_mode, ground_voxels, wall_mask);
    float pT = fetch_p_bc(texel + int3(0, 1, 0), pC, size, boundary_mode, ground_voxels, wall_mask);
    float pF = fetch_p_bc(texel + int3(0, 0, 1), pC, size, boundary_mode, ground_voxels, wall_mask);
    grad_p = float3(pR - pC, pT - pC, pF - pC);
    v -= grad_p;
    if (is_solid_cell(texel + int3(1, 0, 0), size, boundary_mode, ground_voxels, wall_mask)) {
      v.x = 0.0f;
    }
    if (is_solid_cell(texel + int3(0, 1, 0), size, boundary_mode, ground_voxels, wall_mask)) {
      v.y = 0.0f;
    }
    if (is_solid_cell(texel + int3(0, 0, 1), size, boundary_mode, ground_voxels, wall_mask)) {
      v.z = 0.0f;
    }
  }
  else {
    float pL = fetch_p_bc(texel - int3(1, 0, 0), pC, size, boundary_mode, ground_voxels, wall_mask);
    float pR = fetch_p_bc(texel + int3(1, 0, 0), pC, size, boundary_mode, ground_voxels, wall_mask);
    float pB = fetch_p_bc(texel - int3(0, 1, 0), pC, size, boundary_mode, ground_voxels, wall_mask);
    float pT = fetch_p_bc(texel + int3(0, 1, 0), pC, size, boundary_mode, ground_voxels, wall_mask);
    float pK = fetch_p_bc(texel - int3(0, 0, 1), pC, size, boundary_mode, ground_voxels, wall_mask);
    float pF = fetch_p_bc(texel + int3(0, 0, 1), pC, size, boundary_mode, ground_voxels, wall_mask);
    grad_p = 0.5f * float3(pR - pL, pT - pB, pF - pK);
    v -= grad_p;
    if (ground_voxels > 0 && texel.y == ground_voxels) {
      v.y = max(v.y, 0.0f);
    }
    if (boundary_mode != 0) {
      if (texel.x == 0 && (wall_mask & 1) != 0) {
        v.x = max(v.x, 0.0f);
      }
      if (texel.x == size.x - 1 && (wall_mask & 2) != 0) {
        v.x = min(v.x, 0.0f);
      }
      if (texel.y == 0 && (wall_mask & 4) != 0) {
        v.y = max(v.y, 0.0f);
      }
      if (texel.y == size.y - 1 && (wall_mask & 8) != 0) {
        v.y = min(v.y, 0.0f);
      }
      if (texel.z == 0 && (wall_mask & 16) != 0) {
        v.z = max(v.z, 0.0f);
      }
      if (texel.z == size.z - 1 && (wall_mask & 32) != 0) {
        v.z = min(v.z, 0.0f);
      }
    }
  }

  /* Repair only invalid MAC components, retaining the two valid faces.
   * The half precision output must never store an infinity. */
  for (int c = 0; c < 3; c++) {
    if ((floatBitsToUint(v[c]) & 0x7fffffffu) > 0x477fe000u) {
      v[c] = 0.0f;
    }
  }
  imageStore(velocity_img, texel, float4(v, 0.0f));

  /* For a forward divergence, the positive MAC face lives in the
   * neighbouring cell. Write the exterior face once, including at a
   * concave brick corner. Omitting it turns a pressure outlet into a wall. */
  if (pyro_blocks[0] != 0xffffffffu && stencil_dir != 0) {
    int sign_step = stencil_dir > 0 ? 1 : -1;
    for (int axis = 0; axis < 3; axis++) {
      if ((texel[axis] & 7) != (sign_step > 0 ? 7 : 0)) {
        continue;
      }
      int3 outer = texel;
      outer[axis] += sign_step;
      if (outer[axis] < 0 || outer[axis] >= size[axis] || outer.y < ground_voxels ||
          listed_cell(outer, size)) {
        continue;
      }
      int owner = 3;
      float3 flux = float3(0.0f);
      for (int j = 0; j < 3; j++) {
        int3 inner = outer;
        inner[j] -= sign_step;
        if (listed_cell(inner, size)) {
          owner = min(owner, j);
          float face = float(sign_step) * texelFetch(pressure_tx, inner, 0).x;
          flux[j] = (floatBitsToUint(face) & 0x7fffffffu) <= 0x477fe000u ? face : 0.0f;
        }
      }
      if (owner == axis) {
        imageStore(velocity_img, outer, float4(flux, 0.0f));
      }
    }
  }
}
