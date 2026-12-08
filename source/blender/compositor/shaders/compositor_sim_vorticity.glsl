/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_sim_vorticity)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(output_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  int2 cmax = max(texture_size(curl_tx) - int2(1), int2(0));
  float L = texture_load(curl_tx, clamp(texel - int2(1, 0), int2(0), cmax)).x;
  float R = texture_load(curl_tx, clamp(texel + int2(1, 0), int2(0), cmax)).x;
  float T = texture_load(curl_tx, clamp(texel + int2(0, 1), int2(0), cmax)).x;
  float B = texture_load(curl_tx, clamp(texel - int2(0, 1), int2(0), cmax)).x;
  float C = texture_load(curl_tx, clamp(texel, int2(0), cmax)).x;

  float2 force = 0.5f * float2(abs(T) - abs(B), abs(R) - abs(L));
  float f_len = length(force);
  force = (f_len > 1e-6f) ? (force / f_len) * (f_len / (f_len + 0.004f)) : float2(0.0f);
  force *= curl_strength * C;
  force.y *= -1.0f;

  float edge_dist = float(
      min(min(texel.x, size.x - 1 - texel.x), min(texel.y, size.y - 1 - texel.y)));
  force *= smoothstep(0.0f, 3.0f, edge_dist);

  float2 velocity = texture_load(velocity_tx, clamp(texel, int2(0), max(texture_size(velocity_tx) - int2(1), int2(0)))).xy;
  velocity += force * timestep;
  velocity = clamp(velocity, float2(-80.0f), float2(80.0f));
  imageStore(output_img, texel, float4(velocity, 0.0f, 1.0f));
}
