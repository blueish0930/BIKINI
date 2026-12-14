/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_preview_slice)

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 out_size = imageSize(density_img);
  if (any(greaterThanEqual(texel, out_size))) {
    return;
  }

  float2 uv = (float2(texel) + 0.5f) / float2(out_size);
  float3 bmin = bounds_min_pad.xyz;
  float3 bsize = max(bounds_size_pad.xyz, float3(1e-5f));
  float3 inv_bsize = 1.0f / bsize;

  float max_d = 0.0f;
  float max_t = 0.0f;
  float max_f = 0.0f;

  if (slice_z >= 0.0f) {
    float3 uvw = float3(uv.x, uv.y, clamp(slice_z, 0.0f, 1.0f));
    float3 p = (uvw - bmin) * inv_bsize;
    if (all(greaterThanEqual(p, float3(0.0f))) && all(lessThanEqual(p, float3(1.0f)))) {
      if ((compute_flags & 1) != 0) {
        max_d = texture(density_tx, p).x;
      }
      if ((compute_flags & 2) != 0) {
        max_t = texture(temperature_tx, p).x;
      }
      if ((compute_flags & 4) != 0) {
        max_f = texture(flame_tx, p).x;
      }
    }
  }
  else {
    const int N = 24;
    for (int k = 0; k < N; k++) {
      float z = (float(k) + 0.5f) / float(N);
      float3 uvw = float3(uv.x, uv.y, z);
      float3 p = (uvw - bmin) * inv_bsize;
      if (all(greaterThanEqual(p, float3(0.0f))) && all(lessThanEqual(p, float3(1.0f)))) {
        if ((compute_flags & 1) != 0) {
          max_d = max(max_d, texture(density_tx, p).x);
        }
        if ((compute_flags & 2) != 0) {
          max_t = max(max_t, texture(temperature_tx, p).x);
        }
        if ((compute_flags & 4) != 0) {
          max_f = max(max_f, texture(flame_tx, p).x);
        }
      }
    }
  }

  if ((compute_flags & 1) != 0) {
    imageStore(density_img, texel, float4(max_d, 0.0f, 0.0f, 1.0f));
  }
  if ((compute_flags & 2) != 0) {
    imageStore(temperature_img, texel, float4(max_t, 0.0f, 0.0f, 1.0f));
  }
  if ((compute_flags & 4) != 0) {
    imageStore(flame_img, texel, float4(max_f, 0.0f, 0.0f, 1.0f));
  }
}
