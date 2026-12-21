/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"
#include "gpu_shader_pyro_blocks_lib.glsl"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_vorticity_curl)

/* 11x7x7 shared velocity tile covering [-1..+9]x[-1..+5]x[-1..+5] around an 8x4x4 workgroup
 * (5.7x fewer RGBA32F fetches than per-thread 24-tap MAC stencil). */
shared float s_vx[539];
shared float s_vy[539];
shared float s_vz[539];

float3 fetch_cell_vel_s(int3 c, int3 base, int3 size)
{
  int min_y = (ground_voxels > 0) ? ground_voxels : 0;
  int3 cc = clamp(c, int3(0, min_y, 0), size - 1);
  int3 lc = clamp(cc - base, int3(0), int3(10, 6, 6));
  int idx0 = (lc.z * 7 + lc.y) * 11 + lc.x;
  float3 v0 = float3(s_vx[idx0], s_vy[idx0], s_vz[idx0]);

  bool closed_nx = (boundary_mode != 0) && ((wall_mask & 1) != 0);
  bool closed_px = (boundary_mode != 0) && ((wall_mask & 2) != 0);
  bool closed_ny = (boundary_mode != 0) && ((wall_mask & 4) != 0);
  bool closed_py = (boundary_mode != 0) && ((wall_mask & 8) != 0);
  bool closed_nz = (boundary_mode != 0) && ((wall_mask & 16) != 0);
  bool closed_pz = (boundary_mode != 0) && ((wall_mask & 32) != 0);

  float uL = (cc.x == 0 && closed_nx) ? 0.0f : v0.x;
  float uR = (cc.x < size.x - 1) ?
                 s_vx[(lc.z * 7 + lc.y) * 11 + min(lc.x + 1, 10)] :
                 (closed_px ? 0.0f : v0.x);

  float vB = ((ground_voxels > 0 && cc.y == ground_voxels) || (cc.y == 0 && closed_ny)) ? 0.0f :
                                                                                         v0.y;
  float vT = (cc.y < size.y - 1) ?
                 s_vy[(lc.z * 7 + min(lc.y + 1, 6)) * 11 + lc.x] :
                 (closed_py ? 0.0f : v0.y);

  float wK = (cc.z == 0 && closed_nz) ? 0.0f : v0.z;
  float wF = (cc.z < size.z - 1) ?
                 s_vz[(min(lc.z + 1, 6) * 7 + lc.y) * 11 + lc.x] :
                 (closed_pz ? 0.0f : v0.z);

  return 0.5f * float3(uL + uR, vB + vT, wK + wF);
}

void main()
{
  int3 size = imageSize(curl_img);
  int3 base = int3(gl_WorkGroupID.xyz) * int3(8, 4, 4) - int3(1);
  int min_y = (ground_voxels > 0) ? ground_voxels : 0;
  uint lid = gl_LocalInvocationID.z * 32u + gl_LocalInvocationID.y * 8u + gl_LocalInvocationID.x;

  for (uint idx = lid; idx < 539u; idx += 128u) {
    int lz = int(idx / 77u);
    int rem = int(idx - uint(lz * 77));
    int ly = rem / 11;
    int lx = rem - ly * 11;
    int3 gc = clamp(base + int3(lx, ly, lz), int3(0, min_y, 0), size - 1);
    float3 v = texelFetch(velocity_tx, gc, 0).xyz;
    s_vx[idx] = v.x;
    s_vy[idx] = v.y;
    s_vz[idx] = v.z;
  }
  memoryBarrierShared();
  barrier();

  int3 texel = int3(gl_GlobalInvocationID.xyz);
  if (pyro_blocks[0] != 0xffffffffu) {
    int mode_brick = 0;
    uint brick = gl_WorkGroupID.y * 32u + gl_WorkGroupID.x / (mode_brick == 1 ? 2u : 4u);
    if (brick >= pyro_blocks[0]) {
      return;
    }
    texel = pyro_brick_coord(mode_brick, pyro_blocks[4u + brick]);
  }
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  if (ground_voxels > 0 && texel.y < ground_voxels) {
    imageStore(curl_img, texel, float4(0.0f));
    return;
  }

  /* Only transverse components enter the curl. For interior cells the
   * six staggered samples have fixed strides in the shared tile. */
  if (all(greaterThan(texel, int3(0, min_y, 0))) && all(lessThan(texel, size - 1))) {
    int3 l = texel - base;
    int j = (l.z * 7 + l.y) * 11 + l.x;
    float dzy = (s_vz[j + 11] + s_vz[j + 88]) - (s_vz[j - 11] + s_vz[j + 66]);
    float dyz = (s_vy[j + 77] + s_vy[j + 88]) - (s_vy[j - 77] + s_vy[j - 66]);
    float dxz = (s_vx[j + 77] + s_vx[j + 78]) - (s_vx[j - 77] + s_vx[j - 76]);
    float dzx = (s_vz[j + 1] + s_vz[j + 78]) - (s_vz[j - 1] + s_vz[j + 76]);
    float dyx = (s_vy[j + 1] + s_vy[j + 12]) - (s_vy[j - 1] + s_vy[j + 10]);
    float dxy = (s_vx[j + 11] + s_vx[j + 12]) - (s_vx[j - 11] + s_vx[j - 10]);
    float3 spin = 0.25f * float3(dzy - dyz, dxz - dzx, dyx - dxy);
    imageStore(curl_img, texel, float4(spin, length(spin)));
    return;
  }

  float3 vL = fetch_cell_vel_s(texel - int3(1, 0, 0), base, size);
  float3 vR = fetch_cell_vel_s(texel + int3(1, 0, 0), base, size);
  float3 vB = fetch_cell_vel_s(texel - int3(0, 1, 0), base, size);
  float3 vT = fetch_cell_vel_s(texel + int3(0, 1, 0), base, size);
  float3 vK = fetch_cell_vel_s(texel - int3(0, 0, 1), base, size);
  float3 vF = fetch_cell_vel_s(texel + int3(0, 0, 1), base, size);

  /* Collocated MAC voxel-scaled curl w = 0.5 * (dv/d_nbr). */
  float3 curl_v = 0.5f * float3((vT.z - vB.z) - (vF.y - vK.y),
                                (vF.x - vK.x) - (vR.z - vL.z),
                                (vR.y - vL.y) - (vT.x - vB.x));
  imageStore(curl_img, texel, float4(curl_v, length(curl_v)));
}
