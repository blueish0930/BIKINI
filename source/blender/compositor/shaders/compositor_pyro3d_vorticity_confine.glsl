/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"
#include "gpu_shader_pyro_blocks_lib.glsl"

#ifdef PYRO_VEL_F32
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_vorticity_confine_f32)
#else
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_vorticity_confine)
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
  int3 size = imageSize(velocity_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  if (ground_voxels > 0 && texel.y < ground_voxels) {
    imageStore(velocity_img, texel, float4(0.0f));
    return;
  }

  float3 v = texelFetch(velocity_tx, texel, 0).xyz;
  float3 omega = texelFetch(curl_tx, texel, 0).xyz;

  float wL = texelFetch(curl_tx, clamp(texel - int3(1, 0, 0), int3(0), size - 1), 0).w;
  float wR = texelFetch(curl_tx, clamp(texel + int3(1, 0, 0), int3(0), size - 1), 0).w;
  float wB = texelFetch(curl_tx, clamp(texel - int3(0, 1, 0), int3(0), size - 1), 0).w;
  float wT = texelFetch(curl_tx, clamp(texel + int3(0, 1, 0), int3(0), size - 1), 0).w;
  float wK = texelFetch(curl_tx, clamp(texel - int3(0, 0, 1), int3(0), size - 1), 0).w;
  float wF = texelFetch(curl_tx, clamp(texel + int3(0, 0, 1), int3(0), size - 1), 0).w;

  float3 eta = 0.5f * float3(wR - wL, wT - wB, wF - wK);
  float eta_len = length(eta);
  if (eta_len > 1e-6f) {
    float3 N = eta / eta_len;
    float3 f_conf = cross(N, omega) * strength_dt;
    /* Proportional velocity-stability cap prevents exponential vorticity runaway at 192+/256+
     * while preserving crisp small-scale curl filaments. */
    float f_cap = min(0.35f * length(v) + 0.12f, 0.85f);
    float f_len = length(f_conf);
    if (f_len > f_cap) {
      f_conf *= f_cap / f_len;
    }
    v += f_conf;
  }

  for (int c = 0; c < 3; c++) {
    if ((floatBitsToUint(v[c]) & 0x7fffffffu) > 0x477fe000u) {
      v[c] = 0.0f;
    }
  }
  imageStore(velocity_img, texel, float4(v, 0.0f));
}
