/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_polar_coordinates_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_polar_coordinates)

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

  const float two_pi = 6.283185307179586f;
  float2 uv = (float2(texel) + float2(0.5f)) / float2(output_size);
  float2 sample_uv;

  if (polar_mode == 0) {
    /* UV to Polar: output U = angle, V = radius; sample Cartesian source. */
    float theta = uv.x * two_pi + angle_offset;
    float radius = uv.y * 0.5f * radial_scale;
    sample_uv = center_uv + float2(cos(theta), sin(theta)) * radius;
  }
  else {
    /* Polar to UV: output Cartesian; sample polar source (U = angle, V = radius). */
    float2 delta = uv - center_uv;
    float radius = length(delta) * 2.0f / max(radial_scale, 1.0e-5f);
    float theta = atan(delta.y, delta.x) - angle_offset;
    float u_polar = fract(theta / two_pi);
    sample_uv = float2(u_polar, radius);
  }

  if (write_uv != 0) {
    imageStore(uv_img, texel, float4(sample_uv, 0.0f, 1.0f));
  }
  if (write_result != 0) {
    int2 src_size = texture_size(source_tx);
    imageStore(result_img, texel, bilinear_eval(source_tx, sample_uv, src_size, extend_mode));
  }
}
