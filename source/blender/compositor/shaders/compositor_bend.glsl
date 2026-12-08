/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_bend_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_bend)

#include "gpu_shader_compositor_texture_utilities.glsl"

float4 fetch_extended(sampler2D img_tx, int2 coord, int2 img_size, int mode)
{
  if (mode == 0) {
    if (any(lessThan(coord, int2(0))) || any(greaterThanEqual(coord, img_size))) {
      return float4(0.0f);
    }
    return texelFetch(img_tx, coord, 0);
  }
  if (mode == 1) {
    return texelFetch(img_tx, clamp(coord, int2(0), img_size - int2(1)), 0);
  }
  if (mode == 2) {
    int2 wrapped = ((coord % img_size) + img_size) % img_size;
    return texelFetch(img_tx, wrapped, 0);
  }
  int2 period = 2 * img_size;
  int2 m = ((coord % period) + period) % period;
  m = min(m, period - int2(1) - m);
  return texelFetch(img_tx, clamp(m, int2(0), img_size - int2(1)), 0);
}

float4 bilinear_eval(sampler2D img_tx, float2 uv, int2 img_size, int mode)
{
  if (input_is_single != 0) {
    return texelFetch(img_tx, int2(0), 0);
  }
  float2 pos = uv * float2(img_size) - float2(0.5f);
  int2 p0 = int2(floor(pos));
  float2 f = pos - float2(p0);
  float4 c00 = fetch_extended(img_tx, p0, img_size, mode);
  float4 c10 = fetch_extended(img_tx, p0 + int2(1, 0), img_size, mode);
  float4 c01 = fetch_extended(img_tx, p0 + int2(0, 1), img_size, mode);
  float4 c11 = fetch_extended(img_tx, p0 + int2(1, 1), img_size, mode);
  return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, output_size))) {
    return;
  }

  float2 uv = (float2(texel) + float2(0.5f)) / float2(output_size);
  int2 src_size = texture_size(source_tx);

  if (abs(angle_rad) < 1.0e-5f || bend_length <= 1.0e-5f) {
    imageStore(result_img, texel, bilinear_eval(source_tx, uv, src_size, extend_mode));
    return;
  }

  float2 d = dir_vec;
  float d_len = length(d);
  float2 axis = (d_len > 1.0e-6f) ? (d / d_len) : float2(0.0f, 1.0f);
  float2 perp = float2(-axis.y, axis.x);

  float2 rel = uv - center_uv;
  /* Local coordinates: u along bend axis, v perpendicular. */
  float u_dst = dot(rel, axis);
  float v_dst = dot(rel, perp);

  /* Circular arc bend of length L with total bend angle theta:
   * radius R = L / theta. Center of curvature is at (0, R) in local (u, v) space. */
  float radius = bend_length / angle_rad;
  float dx = u_dst;
  float dy = v_dst - radius;

  float radial = length(float2(dx, dy));
  float phi = atan(dx, -dy * sign(angle_rad));
  float signed_r = (angle_rad >= 0.0f) ? radial : -radial;

  float u_src = phi * abs(radius);
  float v_src = radius - signed_r;

  float2 src_uv = center_uv + axis * u_src + perp * v_src;
  float4 col = bilinear_eval(source_tx, src_uv, src_size, extend_mode);
  imageStore(result_img, texel, col);
}
