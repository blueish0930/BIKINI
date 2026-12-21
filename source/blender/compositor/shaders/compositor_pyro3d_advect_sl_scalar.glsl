/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"
#include "gpu_shader_pyro_blocks_lib.glsl"

#ifdef PYRO_SCALAR_VEC4
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_advect_sl_vec4)
#else
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_advect_sl_scalar)
#endif

bool out_open(float3 p, int bmode, int wmask)
{
  if (bmode == 0) {
    return any(lessThan(p, float3(0.0f))) || any(greaterThan(p, float3(1.0f)));
  }
  if (p.x < 0.0f && (wmask & 1) == 0) {
    return true;
  }
  if (p.x > 1.0f && (wmask & 2) == 0) {
    return true;
  }
  if (p.y < 0.0f && (wmask & 4) == 0) {
    return true;
  }
  if (p.y > 1.0f && (wmask & 8) == 0) {
    return true;
  }
  if (p.z < 0.0f && (wmask & 16) == 0) {
    return true;
  }
  if (p.z > 1.0f && (wmask & 32) == 0) {
    return true;
  }
  return false;
}

float3 sample_vel_bc(float3 p, int bmode, int wmask, int gv, int3 size)
{
  float3 inv_sz = 1.0f / float3(size);
  float ground_face_y = (gv > 0) ? (float(gv) * inv_sz.y) : -1.0f;
  float ground_center_y = (gv > 0) ? ((float(gv) + 0.5f) * inv_sz.y) : -1.0f;
  if (gv > 0 && p.y < ground_face_y) {
    p.y = ground_face_y;
  }
  float3 half_v = 0.5f * inv_sz;
  float3 px = clamp(p + float3(half_v.x, 0.0f, 0.0f), half_v, float3(1.0f) - half_v);
  float3 py = clamp(p + float3(0.0f, half_v.y, 0.0f), half_v, float3(1.0f) - half_v);
  float3 pz = clamp(p + float3(0.0f, 0.0f, half_v.z), half_v, float3(1.0f) - half_v);
  if (gv > 0) {
    px.y = max(px.y, ground_center_y);
    pz.y = max(pz.y, ground_center_y);
  }
  return float3(
      texture(velocity_tx, px).x, texture(velocity_tx, py).y, texture(velocity_tx, pz).z);
}

#ifdef PYRO_SCALAR_VEC4
float4 sample_field_bc(float3 p, int bmode, int wmask, int gv, int3 size)
{
  if (out_open(p, bmode, wmask)) {
    return float4(0.0f);
  }
  float3 half_vox = 0.5f / float3(size);
  if (gv > 0) {
    p.y = max(p.y, (float(gv) + 0.5f) * (1.0f / float(size.y)));
  }
  return texture(field_tx, clamp(p, half_vox, float3(1.0f) - half_vox));
}
#else
float sample_field_bc(float3 p, int bmode, int wmask, int gv, int3 size)
{
  if (out_open(p, bmode, wmask)) {
    return 0.0f;
  }
  float3 half_vox = 0.5f / float3(size);
  if (gv > 0) {
    p.y = max(p.y, (float(gv) + 0.5f) * (1.0f / float(size.y)));
  }
  return texture(field_tx, clamp(p, half_vox, float3(1.0f) - half_vox)).x;
}
#endif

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
  int3 size = imageSize(out_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  if (ground_voxels > 0 && texel.y < ground_voxels) {
#ifdef PYRO_SCALAR_VEC4
    imageStore(out_img, texel, float4(0.0f));
#else
    imageStore(out_img, texel, float4(0.0f, 0.0f, 0.0f, 1.0f));
#endif
    return;
  }

  float3 vel_scale = vel_scale_dt.xyz;
  float dt = vel_scale_dt.w;
  float ground_y = (ground_voxels > 0) ? ((float(ground_voxels) + 0.5f) / float(size.y)) : -1.0f;
  float3 p = (float3(texel) + 0.5f) / float3(size);
  float3 center_vel = sample_vel_bc(p, boundary_mode, wall_mask, ground_voxels, size);
  float3 v0 = max(abs(texelFetch(velocity_tx, texel, 0).xyz), abs(center_vel));

  float voxel_disp = length(v0 * abs(dt)) / max(inv_vres, 1e-5f);
  int n_sub = clamp(int(ceil(voxel_disp / 1.5f)), 1, 8);
  float h_dt = dt / float(n_sub);

  for (int i = 0; i < n_sub; i++) {
    float3 va = (i == 0 ? center_vel :
                          sample_vel_bc(p, boundary_mode, wall_mask, ground_voxels, size)) *
                vel_scale;
    float3 p_mid = p - 0.5f * h_dt * va;
    float3 v_mid = sample_vel_bc(p_mid, boundary_mode, wall_mask, ground_voxels, size) *
                   vel_scale;
    p -= h_dt * v_mid;
    if (ground_voxels > 0 && p.y < ground_y) {
      p.y = ground_y;
    }
    if (boundary_mode != 0) {
      if ((wall_mask & 1) != 0) {
        p.x = max(p.x, 0.0f);
      }
      if ((wall_mask & 2) != 0) {
        p.x = min(p.x, 1.0f);
      }
      if ((wall_mask & 4) != 0) {
        p.y = max(p.y, 0.0f);
      }
      if ((wall_mask & 8) != 0) {
        p.y = min(p.y, 1.0f);
      }
      if ((wall_mask & 16) != 0) {
        p.z = max(p.z, 0.0f);
      }
      if ((wall_mask & 32) != 0) {
        p.z = min(p.z, 1.0f);
      }
    }
  }

#ifdef PYRO_SCALAR_VEC4
  float4 val = max(
      sample_field_bc(p, boundary_mode, wall_mask, ground_voxels, size) * dissipation,
      float4(0.0f));
  imageStore(out_img, texel, val);
#else
  float val = max(
      sample_field_bc(p, boundary_mode, wall_mask, ground_voxels, size) * dissipation, 0.0f);
  imageStore(out_img, texel, float4(val, 0.0f, 0.0f, 1.0f));
#endif
}
