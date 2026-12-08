/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_height_to_shadow_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_height_to_shadow)

#include "gpu_shader_compositor_texture_utilities.glsl"

float sample_h_bilinear(float2 pos, int2 max_p)
{
  float2 p = clamp(pos, float2(0.0f), float2(max_p));
  int2 p0 = int2(floor(p));
  float2 f = fract(p);
  int2 p1 = min(p0 + int2(1), max_p);
  float h00 = texelFetch(height_tx, p0, 0).x;
  float h10 = texelFetch(height_tx, int2(p1.x, p0.y), 0).x;
  float h01 = texelFetch(height_tx, int2(p0.x, p1.y), 0).x;
  float h11 = texelFetch(height_tx, p1, 0).x;
  return mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, domain_size))) {
    return;
  }

  int2 max_p = domain_size - int2(1);
  float h0 = texelFetch(height_tx, texel, 0).x * height_scale;

  int num_steps = max(steps, 4);
  float step_len = max(max_distance, 1.0f) / float(num_steps);
  float jitter = fract(52.9829189f * fract(dot(float2(texel), float2(0.06711056f, 0.00583715f))));

  float visibility = 1.0f;
  float soft_k = max(softness, 1.0e-4f);

  for (int s = 1; s <= num_steps; s++) {
    float dist = (float(s) - 0.5f + 0.5f * jitter) * step_len;
    float2 q = float2(texel) + ray_dir * dist;
    if (q.x < 0.0f || q.y < 0.0f || q.x > float(max_p.x) || q.y > float(max_p.y)) {
      break;
    }

    float h_sample = sample_h_bilinear(q, max_p) * height_scale;
    float ray_h = h0 + dist * tan_elev;

    if (softness <= 1.0e-4f) {
      if (h_sample > ray_h) {
        visibility = 0.0f;
        break;
      }
    }
    else {
      float occ = (h_sample - ray_h) / (dist * soft_k + 1.0e-5f);
      float lit = clamp(1.0f - occ, 0.0f, 1.0f);
      visibility = min(visibility, lit);
      if (visibility <= 0.001f) {
        visibility = 0.0f;
        break;
      }
    }
  }

  imageStore(output_img, texel, float4(visibility));
}
