/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_mg_pcg_dot)

#include "gpu_shader_compositor_texture_utilities.glsl"

shared float sdata[256];

void main()
{
  uint lid = gl_LocalInvocationID.y * 16u + gl_LocalInvocationID.x;

  if (stage == 0) {
    int2 texel = int2(gl_GlobalInvocationID.xy);
    int2 size = texture_size(a_tx);
    float val = 0.0f;
    if (texel.x < size.x && texel.y < size.y) {
      val = texture_load(a_tx, texel).x * texture_load(b_tx, texel).x;
    }
    sdata[lid] = val;
    barrier();

    for (uint s = 128u; s > 0u; s >>= 1u) {
      if (lid < s) {
        sdata[lid] += sdata[lid + s];
      }
      barrier();
    }

    if (lid == 0u) {
      uint gid = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
      pcg_partial[gid] = sdata[0];
    }
  }
  else {
    /* Stage 1: single workgroup final reduction + scalar alpha/beta computation (race-free). */
    float sum = 0.0f;
    for (uint i = lid; i < uint(num_partials); i += 256u) {
      sum += pcg_partial[i];
    }
    sdata[lid] = sum;
    barrier();

    for (uint s = 128u; s > 0u; s >>= 1u) {
      if (lid < s) {
        sdata[lid] += sdata[lid + s];
      }
      barrier();
    }

    if (lid == 0u) {
      float total = sdata[0];
      if (target_slot == 0) {
        float old_rz = pcg_scalars[0];
        pcg_scalars[0] = total;
        pcg_scalars[1] = old_rz;
        pcg_scalars[3] = (iter == 0 || old_rz <= 1e-24f || total <= 1e-24f) ?
                             0.0f :
                             clamp(total / old_rz, 0.0f, 1e4f);
      }
      else {
        pcg_scalars[2] = total;
        float rz_cur = pcg_scalars[0];
        pcg_scalars[4] = (total <= 1e-24f || rz_cur <= 1e-24f) ?
                             0.0f :
                             clamp(rz_cur / total, 0.0f, 1e6f);
      }
    }
  }
}
