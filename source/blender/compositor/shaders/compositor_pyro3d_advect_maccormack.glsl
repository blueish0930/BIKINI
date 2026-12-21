/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"
#include "gpu_shader_pyro_blocks_lib.glsl"

#ifdef PYRO_VEL_F32
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_advect_maccormack_f32)
#else
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_advect_maccormack)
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

float limit_mac_comp(float3 p_end,
                     int comp,
                     float phi_src_c,
                     float phi_hat_c,
                     float phi_back_c,
                     int bmode,
                     int wmask,
                     int gv,
                     int3 size,
                     float diss)
{
  if (out_open(p_end, bmode, wmask)) {
    return phi_hat_c * diss;
  }
  float3 inv_sz = 1.0f / float3(size);
  float3 off = float3(
      (comp == 0) ? 0.5f * inv_sz.x : 0.0f,
      (comp == 1) ? 0.5f * inv_sz.y : 0.0f,
      (comp == 2) ? 0.5f * inv_sz.z : 0.0f);
  float3 p_tex = p_end + off;
  if (gv > 0 && comp != 1) {
    p_tex.y = max(p_tex.y, (float(gv) + 0.5f) * inv_sz.y);
  }
  float3 vf = clamp(p_tex * float3(size) - 0.5f, float3(0.0f), float3(size - 1));
  int3 i0 = int3(floor(vf));
  int3 i1 = min(i0 + 1, size - 1);

  float c000 = texelFetch(phi_src_tx, int3(i0.x, i0.y, i0.z), 0)[comp];
  float c100 = texelFetch(phi_src_tx, int3(i1.x, i0.y, i0.z), 0)[comp];
  float c010 = texelFetch(phi_src_tx, int3(i0.x, i1.y, i0.z), 0)[comp];
  float c110 = texelFetch(phi_src_tx, int3(i1.x, i1.y, i0.z), 0)[comp];
  float c001 = texelFetch(phi_src_tx, int3(i0.x, i0.y, i1.z), 0)[comp];
  float c101 = texelFetch(phi_src_tx, int3(i1.x, i0.y, i1.z), 0)[comp];
  float c011 = texelFetch(phi_src_tx, int3(i0.x, i1.y, i1.z), 0)[comp];
  float c111 = texelFetch(phi_src_tx, int3(i1.x, i1.y, i1.z), 0)[comp];

  float bmin = min(min(min(c000, c100), min(c010, c110)),
                   min(min(c001, c101), min(c011, c111)));
  float bmax = max(max(max(c000, c100), max(c010, c110)),
                   max(max(c001, c101), max(c011, c111)));

  float corrected = phi_hat_c + 0.5f * (phi_src_c - phi_back_c);
  return clamp(corrected, bmin, bmax) * diss;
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

  float3 phi_src = texelFetch(phi_src_tx, texel, 0).xyz;
  float3 phi_hat = texelFetch(phi_hat_tx, texel, 0).xyz;

  float3 vel_scale = vel_scale_dt.xyz;
  float dt = vel_scale_dt.w;
  float3 inv_sz = 1.0f / float3(size);
  float3 p_center = (float3(texel) + 0.5f) * inv_sz;
  float3 center_vel = sample_vel_mac(p_center, boundary_mode, wall_mask, ground_voxels, size);
  float3 v0 = max(abs(texelFetch(velocity_tx, texel, 0).xyz), abs(center_vel));

  float voxel_disp = length(v0 * abs(dt)) / max(inv_vres, 1e-5f);
  /* Damp the correction on fast jets where the reverse characteristic is
   * poorly resolved. Retain the limited second-order term in the rolls. */
  float correction_weight = 1.0f - smoothstep(2.0f, 7.0f, voxel_disp);
  if (correction_weight <= 0.0f) {
    imageStore(out_img, texel, float4(phi_hat * dissipation, 0.0f));
    return;
  }
  int n_sub = clamp(int(ceil(voxel_disp / 2.2f)), 1, 8);
  float h_dt = dt / float(n_sub);
  float3 p_center_end = trace_rk2(
      p_center, center_vel, vel_scale, h_dt, n_sub, boundary_mode, wall_mask, ground_voxels, size);
  /* Fused reverse RK2 trace (-dt) into phi_hat_tx eliminates the phi_back texture & pass. */
  float3 p_center_back = trace_rk2(
      p_center, center_vel, vel_scale, -h_dt, n_sub, boundary_mode, wall_mask, ground_voxels, size);
  float3 half_v = 0.5f * inv_sz;
  float3 pb_clamped = clamp(p_center_back, half_v, float3(1.0f) - half_v);
  if (ground_voxels > 0) {
    pb_clamped.y = max(pb_clamped.y, (float(ground_voxels) + 0.5f) * inv_sz.y);
  }
  float3 phi_back = out_open(p_center_back, boundary_mode, wall_mask) ?
                        float3(0.0f) :
                        texture(phi_hat_tx, pb_clamped).xyz;

  /* Away from boundaries the three MAC offsets cancel on the way back to
   * texture space. Gather the shared eight-texel neighborhood once. Check
   * the rounded coordinates as well to preserve the limiter on grid lines. */
  float3 corner = (p_center_end - half_v) + half_v;
  int3 cell = int3(floor(p_center_end * float3(size) - 0.5f));
  int3 face_cell = int3(floor(corner * float3(size) - 0.5f));
  if (all(equal(cell, face_cell)) && all(greaterThan(cell, int3(0, ground_voxels, 0))) &&
      all(lessThan(cell, size - 1)) && all(greaterThan(texel, int3(0, ground_voxels, 0))))
  {
    int3 i0 = cell;
    int3 i1 = cell + 1;
    float3 c000 = texelFetch(phi_src_tx, int3(i0.x, i0.y, i0.z), 0).xyz;
    float3 c100 = texelFetch(phi_src_tx, int3(i1.x, i0.y, i0.z), 0).xyz;
    float3 c010 = texelFetch(phi_src_tx, int3(i0.x, i1.y, i0.z), 0).xyz;
    float3 c110 = texelFetch(phi_src_tx, int3(i1.x, i1.y, i0.z), 0).xyz;
    float3 c001 = texelFetch(phi_src_tx, int3(i0.x, i0.y, i1.z), 0).xyz;
    float3 c101 = texelFetch(phi_src_tx, int3(i1.x, i0.y, i1.z), 0).xyz;
    float3 c011 = texelFetch(phi_src_tx, int3(i0.x, i1.y, i1.z), 0).xyz;
    float3 c111 = texelFetch(phi_src_tx, int3(i1.x, i1.y, i1.z), 0).xyz;

    float3 bmin = min(min(min(c000, c100), min(c010, c110)),
                     min(min(c001, c101), min(c011, c111)));
    float3 bmax = max(max(max(c000, c100), max(c010, c110)),
                     max(max(c001, c101), max(c011, c111)));

    float3 corrected = phi_hat + 0.5f * correction_weight * (phi_src - phi_back);
    imageStore(out_img, texel, float4(clamp(corrected, bmin, bmax) * dissipation, 0.0f));
    return;
  }

  float vx_out = 0.0f;
  if (!(texel.x == 0 && boundary_mode != 0 && (wall_mask & 1) != 0)) {
    float3 px_end = clamp_domain_p(p_center_end - float3(0.5f * inv_sz.x, 0.0f, 0.0f),
                                   boundary_mode,
                                   wall_mask,
                                   ground_voxels,
                                   size);
    vx_out = limit_mac_comp(px_end,
                            0,
                            phi_src.x,
                            phi_hat.x,
                            phi_back.x,
                            boundary_mode,
                            wall_mask,
                            ground_voxels,
                            size,
                            dissipation);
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
    vy_out = limit_mac_comp(py_end,
                            1,
                            phi_src.y,
                            phi_hat.y,
                            phi_back.y,
                            boundary_mode,
                            wall_mask,
                            ground_voxels,
                            size,
                            dissipation);
  }

  float vz_out = 0.0f;
  if (!(texel.z == 0 && boundary_mode != 0 && (wall_mask & 16) != 0)) {
    float3 pz_end = clamp_domain_p(p_center_end - float3(0.0f, 0.0f, 0.5f * inv_sz.z),
                                   boundary_mode,
                                   wall_mask,
                                   ground_voxels,
                                   size);
    vz_out = limit_mac_comp(pz_end,
                            2,
                            phi_src.z,
                            phi_hat.z,
                            phi_back.z,
                            boundary_mode,
                            wall_mask,
                            ground_voxels,
                            size,
                            dissipation);
  }

  imageStore(out_img, texel, float4(mix(phi_hat * dissipation, float3(vx_out, vy_out, vz_out), correction_weight), 0.0f));
}
