/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"
#include "gpu_shader_pyro_blocks_lib.glsl"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_advect_unpack4)

/* Unpack Advected (density, temperature, fuel, flame) + Fused Differential Cooling. */
void main()
{
  int3 gid = int3(gl_GlobalInvocationID.xyz);
  if (pyro_blocks[0] != 0xffffffffu) {
    int mode_brick = 0;
    uint brick = gl_WorkGroupID.y * 32u + gl_WorkGroupID.x / (mode_brick == 1 ? 2u : 4u);
    if (brick >= pyro_blocks[0]) {
      return;
    }
    gid = pyro_brick_coord(mode_brick, pyro_blocks[4u + brick]);
  }
  int3 sz = textureSize(packed_tx, 0);
  if (any(greaterThanEqual(gid, sz))) {
    return;
  }

  float4 c = max(texelFetch(packed_tx, gid, 0), float4(0.0f));
  float f_mult = clamp(damp_params.x, 0.0f, 1.0f);
  float d_out = max(c.x * f_mult, 0.0f);
  float f_out = max(c.z * damp_params.z, 0.0f);
  float fl_out = max(c.w * damp_params.w, 0.0f);

  float t_raw = c.y;
  float t_out = 0.0f;
  if (t_raw > 1e-6f) {
    if (cool_params.w > 0.5f) {
      float dx0 = max(texelFetch(packed_tx, max(gid - int3(1, 0, 0), int3(0)), 0).x, 0.0f) *
                  f_mult;
      float dx1 = max(texelFetch(packed_tx, min(gid + int3(1, 0, 0), sz - 1), 0).x, 0.0f) *
                  f_mult;
      float dy0 = max(texelFetch(packed_tx, max(gid - int3(0, 1, 0), int3(0)), 0).x, 0.0f) *
                  f_mult;
      float dy1 = max(texelFetch(packed_tx, min(gid + int3(0, 1, 0), sz - 1), 0).x, 0.0f) *
                  f_mult;
      float dz0 = max(texelFetch(packed_tx, max(gid - int3(0, 0, 1), int3(0)), 0).x, 0.0f) *
                  f_mult;
      float dz1 = max(texelFetch(packed_tx, min(gid + int3(0, 0, 1), sz - 1), 0).x, 0.0f) *
                  f_mult;

      float3 grad_d = 0.5f * float3(dx1 - dx0, dy1 - dy0, dz1 - dz0);
      float gmag_d = length(grad_d);

      float temp_cool = max(cool_params.x, 0.0f);
      float dt = max(cool_params.y, 0.0f);
      float vres = 1.0f / max(cool_params.z, 1e-5f);
      float k_res = clamp((vres - 56.0f) / 140.0f, 0.0f, 1.0f);

      float core_shield = smoothstep(0.18f, 1.15f, d_out);
      float edge_exp = clamp(gmag_d / max(d_out + 0.16f, 0.16f), 0.0f, 1.0f);
      float cool_pow = mix(2.20f, 0.60f, core_shield) +
                       0.90f * edge_exp * (1.0f - 0.68f * core_shield);

      float base_mult = exp(-temp_cool * dt);
      float t_cool = mix(base_mult, pow(max(base_mult, 1e-5f), cool_pow), k_res);
      float t_rad = max(t_raw * t_cool, 0.0f);
      t_rad /= (1.0f + 0.042f * (dt * 24.0f) * k_res * max(t_rad - 2.3f, 0.0f));
      t_rad *= mix(1.0f,
                   0.94f,
                   k_res * (1.0f - 0.70f * core_shield) * edge_exp * clamp(dt * 24.0f, 0.0f, 2.0f));
      t_out = max(t_rad, 0.0f);
    }
    else {
      t_out = max(t_raw * damp_params.y, 0.0f);
    }
  }

  imageStore(f0_img, gid, float4(d_out, 0.0f, 0.0f, 1.0f));
  imageStore(f1_img, gid, float4(t_out, 0.0f, 0.0f, 1.0f));
  imageStore(f2_img, gid, float4(f_out, 0.0f, 0.0f, 1.0f));
  imageStore(f3_img, gid, float4(fl_out, 0.0f, 0.0f, 1.0f));
}
