/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro_combustion_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro_combustion)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 d_sz = imageSize(density_img);
  int2 t_sz = imageSize(temperature_img);
  int2 f_sz = imageSize(fuel_img);
  int2 fl_sz = imageSize(flame_img);
  int2 dv_sz = imageSize(divergence_img);
  int2 max_sz = max(max(max(d_sz, t_sz), max(f_sz, fl_sz)), dv_sz);
  if (any(greaterThanEqual(texel, max_sz))) {
    return;
  }

  float dens = max(texture_load(density_tx, texel).x, 0.0f);
  float temp = texture_load(temperature_tx, texel).x;
  float fuel = max(texture_load(fuel_tx, texel).x, 0.0f);

  float burn = 0.0f;
  if (temp >= ignition_temp && fuel > 0.0f) {
    float frac = 1.0f - exp(-max(burn_rate, 0.0f) * max(timestep, 0.0f));
    burn = clamp(fuel * frac, 0.0f, fuel);
  }

  float out_fuel = max(fuel - burn, 0.0f);
  float out_temp = temp + burn * heat_emit;
  float out_dens = dens + burn * smoke_emit;
  float out_flame = (timestep > 1e-5f) ? (burn / timestep) : burn;
  float out_div = out_flame * expansion;

  if (all(lessThan(texel, d_sz))) {
    imageStore(density_img, texel, float4(out_dens, 0.0f, 0.0f, 1.0f));
  }
  if (all(lessThan(texel, t_sz))) {
    imageStore(temperature_img, texel, float4(out_temp, 0.0f, 0.0f, 1.0f));
  }
  if (all(lessThan(texel, f_sz))) {
    imageStore(fuel_img, texel, float4(out_fuel, 0.0f, 0.0f, 1.0f));
  }
  if (all(lessThan(texel, fl_sz))) {
    imageStore(flame_img, texel, float4(out_flame, 0.0f, 0.0f, 1.0f));
  }
  if (all(lessThan(texel, dv_sz))) {
    imageStore(divergence_img, texel, float4(out_div, 0.0f, 0.0f, 1.0f));
  }
}
