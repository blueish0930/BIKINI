/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_cool)

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(temperature_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float temp = max(texelFetch(temperature_tx, texel, 0).x, 0.0f);
  if (temp <= 1e-6f) {
    imageStore(temperature_img, texel, float4(0.0f, 0.0f, 0.0f, 1.0f));
    return;
  }

  float dens = max(texelFetch(density_tx, texel, 0).x, 0.0f);
  float dx0 = texelFetch(density_tx, max(texel - int3(1, 0, 0), int3(0)), 0).x;
  float dx1 = texelFetch(density_tx, min(texel + int3(1, 0, 0), size - 1), 0).x;
  float dy0 = texelFetch(density_tx, max(texel - int3(0, 1, 0), int3(0)), 0).x;
  float dy1 = texelFetch(density_tx, min(texel + int3(0, 1, 0), size - 1), 0).x;
  float dz0 = texelFetch(density_tx, max(texel - int3(0, 0, 1), int3(0)), 0).x;
  float dz1 = texelFetch(density_tx, min(texel + int3(0, 0, 1), size - 1), 0).x;

  float3 grad_d = 0.5f * float3(dx1 - dx0, dy1 - dy0, dz1 - dz0);
  float gmag_d = length(grad_d);

  float temp_cool = max(cool_params.x, 0.0f);
  float dt = max(cool_params.y, 0.0f);
  float vres = 1.0f / max(cool_params.z, 1e-5f);
  float k_res = clamp((vres - 56.0f) / 140.0f, 0.0f, 1.0f);

  float core_shield = smoothstep(0.18f, 1.15f, dens);
  float edge_exp = clamp(gmag_d / max(dens + 0.16f, 0.16f), 0.0f, 1.0f);
  float cool_pow = mix(2.20f, 0.60f, core_shield) + 0.90f * edge_exp * (1.0f - 0.68f * core_shield);

  float base_mult = exp(-temp_cool * dt);
  float t_cool = mix(base_mult, pow(max(base_mult, 1e-5f), cool_pow), k_res);
  float t_rad = max(temp * t_cool, 0.0f);
  /* Stefan-Boltzmann radiative cap: tames initial flash while letting inner folds glow warm. */
  t_rad /= (1.0f + 0.042f * (dt * 24.0f) * k_res * max(t_rad - 2.3f, 0.0f));
  t_rad *= mix(
      1.0f, 0.94f, k_res * (1.0f - 0.70f * core_shield) * edge_exp * clamp(dt * 24.0f, 0.0f, 2.0f));

  imageStore(temperature_img, texel, float4(max(t_rad, 0.0f), 0.0f, 0.0f, 1.0f));
}
