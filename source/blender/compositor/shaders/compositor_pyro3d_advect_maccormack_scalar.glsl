/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"
#include "gpu_shader_pyro_blocks_lib.glsl"

#ifdef PYRO_SCALAR_VEC4
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_advect_maccormack_vec4)
#else
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_advect_maccormack_scalar)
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

#ifdef PYRO_SCALAR_VEC4
  float4 phi_src = texelFetch(phi_src_tx, texel, 0);
  float4 phi_hat = texelFetch(phi_hat_tx, texel, 0);
  /* A zero, nonnegative trilinear predictor implies a zero lower bound
   * in its departure stencil (or open inflow). The reverse sample is
   * nonnegative too, so a zero source clamps to zero in every channel.
   * The fast path assumes identical predictor and limiter footprints. */
  if (skip_empty != 0 && all(equal(phi_hat, float4(0.0f))) && all(equal(phi_src, float4(0.0f)))) {
    imageStore(out_img, texel, float4(0.0f));
    return;
  }
#else
  float phi_src = texelFetch(phi_src_tx, texel, 0).x;
  float phi_hat = texelFetch(phi_hat_tx, texel, 0).x;
#endif

  float3 vel_scale = vel_scale_dt.xyz;
  float dt = vel_scale_dt.w;
  float ground_y = (ground_voxels > 0) ? ((float(ground_voxels) + 0.5f) / float(size.y)) : -1.0f;
  float3 p_start = (float3(texel) + 0.5f) / float3(size);
  float3 p = p_start;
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

  float3 vf = clamp(p * float3(size) - 0.5f, float3(0.0f), float3(size - 1));
  int3 i0 = int3(floor(vf));
  int3 i1 = min(i0 + 1, size - 1);

  /* The predictor is nonnegative. If both local samples are zero and the
   * limiter includes this cell, the reverse correction cannot produce a
   * positive value. This also holds when the departure point is open. */
#ifdef PYRO_SCALAR_VEC4
  bool empty_pair = all(equal(phi_src, float4(0.0f))) && all(equal(phi_hat, float4(0.0f)));
#else
  bool empty_pair = phi_src == 0.0f && phi_hat == 0.0f;
#endif
  if (empty_pair && all(greaterThanEqual(texel, i0)) && all(lessThanEqual(texel, i1))) {
#ifdef PYRO_SCALAR_VEC4
    imageStore(out_img, texel, float4(0.0f));
#else
    imageStore(out_img, texel, float4(0.0f, 0.0f, 0.0f, 1.0f));
#endif
    return;
  }

  /* Fused reverse RK2 trace (-dt) into phi_hat_tx eliminates phi_back texture & pass. */
  float3 p_back = p_start;
  for (int i = 0; i < n_sub; i++) {
    float3 va = (i == 0 ? center_vel :
                          sample_vel_bc(p_back, boundary_mode, wall_mask, ground_voxels, size)) *
                vel_scale;
    float3 p_mid = p_back + 0.5f * h_dt * va;
    float3 v_mid = sample_vel_bc(p_mid, boundary_mode, wall_mask, ground_voxels, size) *
                   vel_scale;
    p_back += h_dt * v_mid;
    if (ground_voxels > 0 && p_back.y < ground_y) {
      p_back.y = ground_y;
    }
    if (boundary_mode != 0) {
      if ((wall_mask & 1) != 0) {
        p_back.x = max(p_back.x, 0.0f);
      }
      if ((wall_mask & 2) != 0) {
        p_back.x = min(p_back.x, 1.0f);
      }
      if ((wall_mask & 4) != 0) {
        p_back.y = max(p_back.y, 0.0f);
      }
      if ((wall_mask & 8) != 0) {
        p_back.y = min(p_back.y, 1.0f);
      }
      if ((wall_mask & 16) != 0) {
        p_back.z = max(p_back.z, 0.0f);
      }
      if ((wall_mask & 32) != 0) {
        p_back.z = min(p_back.z, 1.0f);
      }
    }
  }
  float3 half_vox = 0.5f / float3(size);
  float3 pb_clamped = clamp(p_back, half_vox, float3(1.0f) - half_vox);
  bool back_open = out_open(p_back, boundary_mode, wall_mask);
#ifdef PYRO_SCALAR_VEC4
  float4 phi_back = back_open ? float4(0.0f) : texture(phi_hat_tx, pb_clamped);
#else
  float phi_back = back_open ? 0.0f : texture(phi_hat_tx, pb_clamped).x;
#endif

#ifdef PYRO_SCALAR_VEC4
  if (out_open(p, boundary_mode, wall_mask)) {
    imageStore(out_img, texel, max(phi_hat * dissipation, float4(0.0f)));
    return;
  }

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
  float4 out_val = max(clamp(corrected, bmin, bmax) * dissipation, float4(0.0f));
  imageStore(out_img, texel, out_val);
#else
  if (out_open(p, boundary_mode, wall_mask)) {
    imageStore(out_img, texel, float4(max(phi_hat * dissipation, 0.0f), 0.0f, 0.0f, 1.0f));
    return;
  }

  float c000 = texelFetch(phi_src_tx, int3(i0.x, i0.y, i0.z), 0).x;
  float c100 = texelFetch(phi_src_tx, int3(i1.x, i0.y, i0.z), 0).x;
  float c010 = texelFetch(phi_src_tx, int3(i0.x, i1.y, i0.z), 0).x;
  float c110 = texelFetch(phi_src_tx, int3(i1.x, i1.y, i0.z), 0).x;
  float c001 = texelFetch(phi_src_tx, int3(i0.x, i0.y, i1.z), 0).x;
  float c101 = texelFetch(phi_src_tx, int3(i1.x, i0.y, i1.z), 0).x;
  float c011 = texelFetch(phi_src_tx, int3(i0.x, i1.y, i1.z), 0).x;
  float c111 = texelFetch(phi_src_tx, int3(i1.x, i1.y, i1.z), 0).x;

  float bmin = min(min(min(c000, c100), min(c010, c110)),
                   min(min(c001, c101), min(c011, c111)));
  float bmax = max(max(max(c000, c100), max(c010, c110)),
                   max(max(c001, c101), max(c011, c111)));

  float corrected = phi_hat + 0.5f * (phi_src - phi_back);
  float out_val = max(clamp(corrected, bmin, bmax) * dissipation, 0.0f);
  imageStore(out_img, texel, float4(out_val, 0.0f, 0.0f, 1.0f));
#endif
}
