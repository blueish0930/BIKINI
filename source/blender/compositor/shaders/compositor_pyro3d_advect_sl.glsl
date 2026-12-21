/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"
#include "gpu_shader_pyro_blocks_lib.glsl"

#ifdef PYRO_VEL_F32
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_advect_sl_f32)
#else
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_advect_sl)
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

float3 clamp_domain_p(float3 p, int bmode, int wmask, int gv, int3 size)
{
  float ground_face_y = (gv > 0) ? (float(gv) / float(size.y)) : -1.0f;
  if (gv > 0 && p.y < ground_face_y) {
    p.y = ground_face_y;
  }
  if (bmode != 0) {
    if ((wmask & 1) != 0) {
      p.x = max(p.x, 0.0f);
    }
    if ((wmask & 2) != 0) {
      p.x = min(p.x, 1.0f);
    }
    if ((wmask & 4) != 0) {
      p.y = max(p.y, 0.0f);
    }
    if ((wmask & 8) != 0) {
      p.y = min(p.y, 1.0f);
    }
    if ((wmask & 16) != 0) {
      p.z = max(p.z, 0.0f);
    }
    if ((wmask & 32) != 0) {
      p.z = min(p.z, 1.0f);
    }
  }
  return p;
}

float3 sample_vel_mac(float3 p, int bmode, int wmask, int gv, int3 size)
{
  float3 inv_sz = 1.0f / float3(size);
  float ground_face_y = (gv > 0) ? (float(gv) * inv_sz.y) : -1.0f;
  float ground_center_y = (gv > 0) ? ((float(gv) + 0.5f) * inv_sz.y) : -1.0f;
  p = clamp_domain_p(p, bmode, wmask, gv, size);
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

float3 trace_rk2(float3 p,
                 float3 center_vel,
                 float3 vel_scale,
                 float h_dt,
                 int n_sub,
                 int bmode,
                 int wmask,
                 int gv,
                 int3 size)
{
  for (int i = 0; i < n_sub; i++) {
    float3 va = (i == 0 ? center_vel : sample_vel_mac(p, bmode, wmask, gv, size)) * vel_scale;
    float3 p_mid = p - 0.5f * h_dt * va;
    float3 v_mid = sample_vel_mac(p_mid, bmode, wmask, gv, size) * vel_scale;
    p = clamp_domain_p(p - h_dt * v_mid, bmode, wmask, gv, size);
  }
  return p;
}

float sample_mac_comp(float3 p, int comp, int bmode, int wmask, int gv, int3 size)
{
  p = clamp_domain_p(p, bmode, wmask, gv, size);
  float3 inv_sz = 1.0f / float3(size);
  float3 half_v = 0.5f * inv_sz;
  if (comp == 0) {
    float3 s = clamp(p + float3(half_v.x, 0.0f, 0.0f), half_v, float3(1.0f) - half_v);
    if (gv > 0) {
      s.y = max(s.y, (float(gv) + 0.5f) * inv_sz.y);
    }
    return texture(field_tx, s).x;
  }
  if (comp == 1) {
    float3 s = clamp(p + float3(0.0f, half_v.y, 0.0f), half_v, float3(1.0f) - half_v);
    return texture(field_tx, s).y;
  }
  float3 s = clamp(p + float3(0.0f, 0.0f, half_v.z), half_v, float3(1.0f) - half_v);
  if (gv > 0) {
    s.y = max(s.y, (float(gv) + 0.5f) * inv_sz.y);
  }
  return texture(field_tx, s).z;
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
  int3 size = imageSize(out_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  if (ground_voxels > 0 && texel.y < ground_voxels) {
    imageStore(out_img, texel, float4(0.0f));
    return;
  }

  float3 vel_scale = vel_scale_dt.xyz;
  float dt = vel_scale_dt.w;
  float3 inv_sz = 1.0f / float3(size);
  float3 p_center = (float3(texel) + 0.5f) * inv_sz;
  float3 center_vel = sample_vel_mac(p_center, boundary_mode, wall_mask, ground_voxels, size);
  float3 v0 = max(abs(texelFetch(velocity_tx, texel, 0).xyz), abs(center_vel));

  float voxel_disp = length(v0 * abs(dt)) / max(inv_vres, 1e-5f);
  int n_sub = clamp(int(ceil(voxel_disp / 2.2f)), 1, 8);
  float h_dt = dt / float(n_sub);

  /* Single RK2 trajectory from cell center, then offset to the 3 exact MAC face positions
   * (matches compositor_pyro3d_advect_maccormack.glsl and cuts RK2 velocity fetches by 3x). */
  float3 p_center_end = trace_rk2(
      p_center, center_vel, vel_scale, h_dt, n_sub, boundary_mode, wall_mask, ground_voxels, size);

  float vx_out = 0.0f;
  if (!(texel.x == 0 && boundary_mode != 0 && (wall_mask & 1) != 0)) {
    float3 px_end = clamp_domain_p(p_center_end - float3(0.5f * inv_sz.x, 0.0f, 0.0f),
                                   boundary_mode,
                                   wall_mask,
                                   ground_voxels,
                                   size);
    vx_out = sample_mac_comp(px_end, 0, boundary_mode, wall_mask, ground_voxels, size) *
             dissipation;
  }

  float vy_out = 0.0f;
  if (!((ground_voxels > 0 && texel.y == ground_voxels) ||
        (texel.y == 0 && boundary_mode != 0 && (wall_mask & 4) != 0)))
  {
    float3 py_end = clamp_domain_p(p_center_end - float3(0.0f, 0.5f * inv_sz.y, 0.0f),
                                   boundary_mode,
                                   wall_mask,
                                   ground_voxels,
                                   size);
    vy_out = sample_mac_comp(py_end, 1, boundary_mode, wall_mask, ground_voxels, size) *
             dissipation;
  }

  float vz_out = 0.0f;
  if (!(texel.z == 0 && boundary_mode != 0 && (wall_mask & 16) != 0)) {
    float3 pz_end = clamp_domain_p(p_center_end - float3(0.0f, 0.0f, 0.5f * inv_sz.z),
                                   boundary_mode,
                                   wall_mask,
                                   ground_voxels,
                                   size);
    vz_out = sample_mac_comp(pz_end, 2, boundary_mode, wall_mask, ground_voxels, size) *
             dissipation;
  }

  imageStore(out_img, texel, float4(vx_out, vy_out, vz_out, 0.0f));
}
