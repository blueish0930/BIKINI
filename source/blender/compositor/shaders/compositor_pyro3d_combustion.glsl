/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"
#include "gpu_shader_pyro_blocks_lib.glsl"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_combustion)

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
  int3 size = imageSize(density_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float dens = max(texelFetch(density_tx, texel, 0).x, 0.0f);
  float temp = max(texelFetch(temperature_tx, texel, 0).x, 0.0f);
  float fuel = max(texelFetch(fuel_tx, texel, 0).x, 0.0f);
  float flame = max(texelFetch(flame_tx, texel, 0).x, 0.0f);
  float div = texelFetch(div_tx, texel, 0).x;

  float ignition = burn_params.x;
  float burn_rate = max(burn_params.y, 0.0f);
  float smoke_emit = max(burn_params.z, 0.0f);
  float heat_emit = max(burn_params.w, 0.0f);
  float expansion = expand_params.x;
  float flame_decay = max(expand_params.y, 0.0f);
  float dt = max(expand_params.z, 1e-5f);

  float burned = 0.0f;
  if (fuel > 1e-5f && temp >= ignition * 0.85f) {
    float gate = smoothstep(ignition * 0.85f, ignition + 0.25f, temp);
    float burn_frac = 1.0f - exp(-burn_rate * dt);
    burned = fuel * burn_frac * gate;
    fuel = max(fuel - burned, 0.0f);
    dens += burned * smoke_emit;
    temp += burned * heat_emit;
    div += (burned / dt) * expansion * 0.15f;
  }

  flame *= exp(-flame_decay * dt);
  flame = max(flame, (burned / dt) * 0.18f);

  imageStore(density_img, texel, float4(dens, 0.0f, 0.0f, 1.0f));
  imageStore(temperature_img, texel, float4(temp, 0.0f, 0.0f, 1.0f));
  imageStore(fuel_img, texel, float4(fuel, 0.0f, 0.0f, 1.0f));
  imageStore(flame_img, texel, float4(flame, 0.0f, 0.0f, 1.0f));
  imageStore(div_img, texel, float4(div, 0.0f, 0.0f, 1.0f));
}
