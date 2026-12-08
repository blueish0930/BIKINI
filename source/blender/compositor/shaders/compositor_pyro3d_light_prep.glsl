/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_light_prep)

float3 pyro3d_blackbody(float t)
{
  float k = max(t, 0.0f);
  if (k > 3.0f) {
    k = 3.0f + log(1.0f + (k - 3.0f)) * 0.90f;
  }
  const float3 c0 = float3(0.0f, 0.0f, 0.0f);
  const float3 c1 = float3(0.45f, 0.015f, 0.001f);
  const float3 c2 = float3(1.65f, 0.28f, 0.015f);
  const float3 c3 = float3(3.10f, 1.05f, 0.16f);
  const float3 c4 = float3(4.60f, 2.85f, 1.15f);
  const float3 c5 = float3(5.80f, 4.95f, 3.60f);

  if (k < 0.45f) {
    return mix(c0, c1, k / 0.45f);
  }
  if (k < 1.10f) {
    return mix(c1, c2, (k - 0.45f) / 0.65f);
  }
  if (k < 2.00f) {
    return mix(c2, c3, (k - 1.10f) / 0.90f);
  }
  if (k < 3.20f) {
    return mix(c3, c4, (k - 2.00f) / 1.20f);
  }
  return mix(c4, c5, clamp((k - 3.20f) / 2.20f, 0.0f, 1.0f));
}

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(scatter_src_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  int3 src_size = textureSize(density_tx, 0);
  int3 base = texel * 2;
  float dens_acc = 0.0f;
  float temp_acc = 0.0f;
  float flame_acc = 0.0f;
  for (int dz = 0; dz < 2; dz++) {
    for (int dy = 0; dy < 2; dy++) {
      for (int dx = 0; dx < 2; dx++) {
        int3 sc = clamp(base + int3(dx, dy, dz), int3(0), src_size - 1);
        dens_acc += max(texelFetch(density_tx, sc, 0).x, 0.0f);
        temp_acc += max(texelFetch(temperature_tx, sc, 0).x, 0.0f);
        flame_acc += max(texelFetch(flame_tx, sc, 0).x, 0.0f);
      }
    }
  }
  float dens = dens_acc * 0.125f;
  float temp = temp_acc * 0.125f;
  float flm = flame_acc * 0.125f;

  float shadow_dens = light_prep_params.y;
  float flame_int = light_prep_params.z;
  float temp_scale = light_prep_params.w;

  float fire = max(flm, max(temp - 0.75f, 0.0f) * 0.45f);
  float3 emit = pyro3d_blackbody(temp * temp_scale) * (fire * flame_int * 0.20f);
  float sigma_t = dens * shadow_dens;

  imageStore(scatter_src_img, texel, float4(emit, sigma_t));
}
