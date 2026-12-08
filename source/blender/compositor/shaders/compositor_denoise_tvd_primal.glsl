/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_denoise_tvd_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_denoise_tvd_primal)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, output_size))) {
    return;
  }

  float4 orig = texelFetch(source_tx, texel, 0);
  float4 p_rg = texelFetch(dual_rg_tx, texel, 0);
  float4 p_b = texelFetch(dual_b_tx, texel, 0);

  float4 p_rg_l = (texel.x > 0) ? texelFetch(dual_rg_tx, texel + int2(-1, 0), 0) : float4(0.0f);
  float4 p_rg_d = (texel.y > 0) ? texelFetch(dual_rg_tx, texel + int2(0, -1), 0) : float4(0.0f);
  float4 p_b_l = (texel.x > 0) ? texelFetch(dual_b_tx, texel + int2(-1, 0), 0) : float4(0.0f);
  float4 p_b_d = (texel.y > 0) ? texelFetch(dual_b_tx, texel + int2(0, -1), 0) : float4(0.0f);

  float px_r = (texel.x < output_size.x - 1) ? p_rg.x : 0.0f;
  float py_r = (texel.y < output_size.y - 1) ? p_rg.y : 0.0f;
  float px_g = (texel.x < output_size.x - 1) ? p_rg.z : 0.0f;
  float py_g = (texel.y < output_size.y - 1) ? p_rg.w : 0.0f;
  float px_b = (texel.x < output_size.x - 1) ? p_b.x : 0.0f;
  float py_b = (texel.y < output_size.y - 1) ? p_b.y : 0.0f;

  float div_r = (px_r - p_rg_l.x) + (py_r - p_rg_d.y);
  float div_g = (px_g - p_rg_l.z) + (py_g - p_rg_d.w);
  float div_b = (px_b - p_b_l.x) + (py_b - p_b_d.y);

  float3 u = orig.rgb + lambda_weight * float3(div_r, div_g, div_b);
  imageStore(primal_img, texel, float4(u, orig.a));
}
