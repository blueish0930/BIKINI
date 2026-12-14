/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_mg_pcg_dot)

shared float sdata[64];

bool is_open_buf(int3 c, int3 size, int obmask)
{
  return obmask != 0 &&
         (((obmask & 1) != 0 && c.x == size.x - 1) || ((obmask & 2) != 0 && c.y == size.y - 1) ||
          ((obmask & 4) != 0 && c.z == size.z - 1) || ((obmask & 8) != 0 && c.x == 0) ||
          ((obmask & 16) != 0 && c.y == 0) || ((obmask & 32) != 0 && c.z == 0));
}

void main()
{
  uint lid = gl_LocalInvocationID.z * 16u + gl_LocalInvocationID.y * 4u + gl_LocalInvocationID.x;

  if (stage == 0) {
    int3 base = int3(gl_GlobalInvocationID.xyz) * 2;
    int3 size = textureSize(a_tx, 0);
    float val = 0.0f;
    for (int dz = 0; dz < 2; dz++) {
      int z = base.z + dz;
      if (z >= size.z) {
        continue;
      }
      for (int dy = 0; dy < 2; dy++) {
        int y = base.y + dy;
        if (y >= size.y || (ground_voxels > 0 && y < ground_voxels)) {
          continue;
        }
        for (int dx = 0; dx < 2; dx++) {
          int x = base.x + dx;
          if (x >= size.x) {
            continue;
          }
          int3 c = int3(x, y, z);
          if (is_open_buf(c, size, open_buf_mask)) {
            continue;
          }
          float av = texelFetch(a_tx, c, 0).x;
          val += (sum_mode != 0) ? av : (av * texelFetch(b_tx, c, 0).x);
        }
      }
    }
    sdata[lid] = val;
    memoryBarrierShared();
    barrier();

    for (uint s = 32u; s > 0u; s >>= 1u) {
      if (lid < s) {
        sdata[lid] += sdata[lid + s];
      }
      memoryBarrierShared();
      barrier();
    }

    if (lid == 0u) {
      uint gid = (gl_WorkGroupID.z * gl_NumWorkGroups.y + gl_WorkGroupID.y) *
                     gl_NumWorkGroups.x +
                 gl_WorkGroupID.x;
      pcg_partial[gid] = sdata[0];
    }
  }
  else {
    float sum = 0.0f;
    for (uint i = lid; i < uint(num_partials); i += 64u) {
      sum += pcg_partial[i];
    }
    sdata[lid] = sum;
    memoryBarrierShared();
    barrier();

    for (uint s = 32u; s > 0u; s >>= 1u) {
      if (lid < s) {
        sdata[lid] += sdata[lid + s];
      }
      memoryBarrierShared();
      barrier();
    }

    if (lid == 0u) {
      float total = sdata[0];
      if (target_slot == 0) {
        float old_rz = pcg_scalars[0];
        pcg_scalars[0] = total;
        pcg_scalars[1] = old_rz;
        if (iter == 0) {
          pcg_scalars[7] = total;
        }
        bool converged = (iter >= 1 && pcg_tol_sq > 0.0f &&
                          (total <= pcg_tol_sq * pcg_scalars[7] || total <= 1e-24f));
        if (converged) {
          pcg_scalars[3] = 0.0f;
          pcg_scalars[4] = 0.0f;
          ind_full[0] = 0u;
          ind_full[1] = 0u;
          ind_full[2] = 0u;
          ind_rbgs[0] = 0u;
          ind_rbgs[1] = 0u;
          ind_rbgs[2] = 0u;
          ind_dot0[0] = 0u;
          ind_dot0[1] = 0u;
          ind_dot0[2] = 0u;
          ind_dot1[0] = 0u;
          ind_dot1[1] = 0u;
          ind_dot1[2] = 0u;
        }
        else {
          pcg_scalars[3] = (iter == 0 || old_rz <= 1e-30f || total <= 1e-30f) ?
                               0.0f :
                               clamp(total / old_rz, 0.0f, 1e4f);
        }
      }
      else if (target_slot == 2) {
        pcg_scalars[2] = total;
        float rz_cur = pcg_scalars[0];
        pcg_scalars[4] = (total <= 1e-30f || rz_cur <= 1e-30f) ?
                             0.0f :
                             clamp(rz_cur / total, 0.0f, 1e6f);
      }
      else if (target_slot == 5) {
        pcg_scalars[5] = (sum_mode != 0) ? (total * inv_active_count) : total;
      }
      else {
        pcg_scalars[6] = total;
      }
    }
  }
}
