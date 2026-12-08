/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro_buoyancy_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro_buoyancy)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(velocity_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float2 vel = texture_load(velocity_tx, texel).xy;
  float temp = texture_load(temperature_tx, texel).x;
  float dens = texture_load(density_tx, texel).x;

  float dir_len = length(direction);
  float2 up_dir = (dir_len > 1e-6f) ? (direction / dir_len) : float2(0.0f, 1.0f);

  float force_mag = buoyancy * (temp - ambient_temp) - gravity * dens;
  float2 out_vel = vel + up_dir * (force_mag * timestep);
  imageStore(velocity_img, texel, float4(out_vel, 0.0f, 1.0f));
}
