/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_height_to_ao_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_height_to_ao)

#include "gpu_shader_compositor_texture_utilities.glsl"

float sample_h_clamped(float2 pos, int2 max_p)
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
  float h_center = texelFetch(height_tx, texel, 0).x;

  int num_dirs = max(directions, 4);
  int num_steps = max(steps, 2);
  float scale_px = float(max(domain_size.x, domain_size.y));
  float rad_px = max(radius * scale_px, 1.0f);
  float step_px = rad_px / float(num_steps);

  /* Interleaved gradient hash for angle & step jitter to avoid radial banding. */
  float jitter = fract(52.9829189f * fract(dot(float2(texel), float2(0.06711056f, 0.00583715f))));
  float two_pi = 6.28318530718f;
  float half_pi = 1.57079632679f;
  float ao_sum = 0.0f;

  for (int d = 0; d < num_dirs; d++) {
    float angle = (float(d) + jitter) * (two_pi / float(num_dirs));
    float2 dir = float2(cos(angle), sin(angle));
    float max_slope = bias;

    for (int s = 1; s <= num_steps; s++) {
      float dist_px = (float(s) - 0.5f + 0.5f * jitter) * step_px;
      float dist_uv = dist_px / scale_px;
      float2 q = float2(texel) + dir * dist_px;
      float h_q = sample_h_clamped(q, max_p);
      float dh = (h_q - h_center) * height_scale;
      float cur_slope = dh / max(dist_uv, 1.0e-6f);
      max_slope = max(max_slope, cur_slope);
    }

    float horiz_angle = half_pi - atan(max_slope);
    ao_sum += horiz_angle / half_pi;
  }

  float ao = clamp(ao_sum / float(num_dirs), 0.0f, 1.0f);
  imageStore(output_img, texel, float4(ao));
}
