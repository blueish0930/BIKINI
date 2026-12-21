/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"
#include "gpu_shader_pyro_blocks_lib.glsl"

#ifdef PYRO_VEL_F32
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_buoyancy_f32)
#else
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_buoyancy)
#endif

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  if (pyro_blocks[0] != 0xffffffffu) {
    uint brick = gl_WorkGroupID.y * 32u + gl_WorkGroupID.x / 4u;
    if (brick >= pyro_blocks[0]) {
      return;
    }
    texel = pyro_brick_coord(0, pyro_blocks[4u + brick]);
  }
  int3 size = imageSize(velocity_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float3 v = texelFetch(velocity_tx, texel, 0).xyz;
  float dens = max(texelFetch(density_tx, texel, 0).x, 0.0f);
  float temp = max(texelFetch(temperature_tx, texel, 0).x, 0.0f);

  float3 dir = dir_dt.xyz;
  float dt = dir_dt.w;
  float buoyancy = force_params.x;
  float gravity = force_params.y;
  float ambient_t = force_params.z;

  float thermal = max(temp - ambient_t, 0.0f);
  float accel = buoyancy * thermal - gravity * dens;
  v += dir * (accel * dt);

  imageStore(velocity_img, texel, float4(v, 0.0f));
}
