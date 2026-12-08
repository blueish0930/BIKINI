/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_advect_sl)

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

float4 sample_field_bc(float3 p, int bmode, int3 size)
{
  if (bmode == 0) {
    if (any(lessThan(p, float3(0.0f))) || any(greaterThan(p, float3(1.0f)))) {
      return float4(0.0f);
    }
    return texture(field_tx, p);
  }
  float3 half_vox = 0.5f / float3(size);
  return texture(field_tx, clamp(p, half_vox, float3(1.0f) - half_vox));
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

  float4 val = sample_field_bc(p, boundary_mode, size) * dissipation;
  imageStore(out_img, texel, val);
}
