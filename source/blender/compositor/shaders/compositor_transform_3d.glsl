/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_transform_3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_transform_3d)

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
  float2 ndc = uv * 2.0f - float2(1.0f);

  /* Camera at (0, 0, focal_length) looking toward -Z at the transformed image plane z=0. */
  float3 ray_orig = float3(0.0f, 0.0f, focal_length);
  float3 ray_dir = normalize(float3(ndc.x, ndc.y, -focal_length));

  float4x4 inv_mat = float4x4(inv_col0, inv_col1, inv_col2, inv_col3);
  float3 local_orig = (inv_mat * float4(ray_orig, 1.0f)).xyz;
  float3 local_dir = (inv_mat * float4(ray_dir, 0.0f)).xyz;

  if (abs(local_dir.z) < 1.0e-6f) {
    imageStore(result_img, texel, float4(0.0f));
    return;
  }

  float t = -local_orig.z / local_dir.z;
  if (t <= 0.0f) {
    imageStore(result_img, texel, float4(0.0f));
    return;
  }

  float3 hit = local_orig + local_dir * t;
  float2 src_uv = hit.xy * 0.5f + float2(0.5f);

  int2 src_size = texture_size(source_tx);
  imageStore(result_img, texel, bilinear_eval(source_tx, src_uv, src_size, extend_mode));
}
