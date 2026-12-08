/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_advect_maccormack)

float3 sample_vel_bc(float3 p, int bmode, float ground_y)
{
  if (p.y < ground_y) {
    p.y = ground_y;
  }
  if (bmode != 0) {
    p = clamp(p, float3(0.0f), float3(1.0f));
  }
  else if (any(lessThan(p, float3(0.0f))) || any(greaterThan(p, float3(1.0f)))) {
    return float3(0.0f);
  }
  return texture(velocity_tx, p).xyz;
}

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(out_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  if (ground_voxels > 0 && texel.y < ground_voxels) {
    imageStore(out_img, texel, float4(0.0f));
    return;
  }

  float4 phi_src = texelFetch(phi_src_tx, texel, 0);
  float4 phi_hat = texelFetch(phi_hat_tx, texel, 0);
  float4 phi_back = texelFetch(phi_back_tx, texel, 0);

  float ground_y = (ground_voxels > 0) ? ((float(ground_voxels) + 0.5f) / float(size.y)) : -1.0f;
  float3 p = (float3(texel) + 0.5f) / float3(size);
  float3 v0 = texelFetch(velocity_tx, texel, 0).xyz;

  float voxel_disp = length(v0 * abs(dt) * float3(size));
  int n_sub = clamp(int(ceil(voxel_disp / 1.5f)), 1, 8);
  float h_dt = dt / float(n_sub);

  for (int i = 0; i < n_sub; i++) {
    float3 va = sample_vel_bc(p, boundary_mode, ground_y);
    float3 p_mid = p - 0.5f * h_dt * va;
    float3 v_mid = sample_vel_bc(p_mid, boundary_mode, ground_y);
    p -= h_dt * v_mid;
    if (ground_voxels > 0 && p.y < ground_y) {
      p.y = ground_y;
    }
    if (boundary_mode != 0) {
      p = clamp(p, float3(0.0f), float3(1.0f));
    }
  }

  /* Fall back to RK2 near open outer borders or solid floor boundary. */
  if (boundary_mode == 0 && (any(lessThan(p, float3(0.0f))) || any(greaterThan(p, float3(1.0f))))) {
    imageStore(out_img, texel, phi_hat * dissipation);
    return;
  }

  float3 vf = clamp(p * float3(size) - 0.5f, float3(0.0f), float3(size - 1));
  int3 i0 = int3(floor(vf));
  int3 i1 = min(i0 + 1, size - 1);

  float4 c000 = texelFetch(phi_src_tx, int3(i0.x, i0.y, i0.z), 0);
  float4 c100 = texelFetch(phi_src_tx, int3(i1.x, i0.y, i0.z), 0);
  float4 c010 = texelFetch(phi_src_tx, int3(i0.x, i1.y, i0.z), 0);
  float4 c110 = texelFetch(phi_src_tx, int3(i1.x, i1.y, i0.z), 0);
  float4 c001 = texelFetch(phi_src_tx, int3(i0.x, i0.y, i1.z), 0);
  float4 c101 = texelFetch(phi_src_tx, int3(i1.x, i0.y, i1.z), 0);
  float4 c011 = texelFetch(phi_src_tx, int3(i0.x, i1.y, i1.z), 0);
  float4 c111 = texelFetch(phi_src_tx, int3(i1.x, i1.y, i1.z), 0);

  float4 bmin = min(min(min(c000, c100), min(c010, c110)),
                    min(min(c001, c101), min(c011, c111)));
  float4 bmax = max(max(max(c000, c100), max(c010, c110)),
                    max(max(c001, c101), max(c011, c111)));

  float4 corrected = phi_hat + 0.5f * (phi_src - phi_back);
  float4 out_val = clamp(corrected, bmin, bmax) * dissipation;
  imageStore(out_img, texel, out_val);
}
