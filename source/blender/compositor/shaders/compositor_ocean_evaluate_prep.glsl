/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_ocean_evaluate_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_ocean_evaluate_prep)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(dx_spec_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  int2 n_pos = texel;
  if (n_pos.x >= size.x / 2) {
    n_pos.x -= size.x;
  }
  if (n_pos.y >= size.y / 2) {
    n_pos.y -= size.y;
  }

  float2 k_vec = float2(n_pos);
  float k_len = length(k_vec);
  float2 ht = texture_load(spectrum_tx, texel).rg;

  /* -i * (k / |k|) * Ht = (ht.y, -ht.x) * (k / |k|). */
  float2 neg_i_ht = float2(ht.y, -ht.x);
  float2 dx_k = (k_len > 1e-5f) ? (neg_i_ht * (k_vec.x / k_len)) : float2(0.0f);
  float2 dy_k = (k_len > 1e-5f) ? (neg_i_ht * (k_vec.y / k_len)) : float2(0.0f);

  imageStore(dx_spec_img, texel, float4(dx_k, 0.0f, 1.0f));
  imageStore(dy_spec_img, texel, float4(dy_k, 0.0f, 1.0f));
}
