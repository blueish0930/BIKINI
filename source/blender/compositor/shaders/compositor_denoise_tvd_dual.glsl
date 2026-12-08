/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_denoise_tvd_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_denoise_tvd_dual)

#include "gpu_shader_compositor_texture_utilities.glsl"

float2 project_dual(float2 p, float2 grad, float ratio)
{
  float2 cand = p + ratio * grad;
  float denom = 1.0f + ratio * length(grad);
  return cand / max(denom, 1.0e-5f);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, output_size))) {
    return;
  }

  float3 u = texelFetch(primal_tx, texel, 0).rgb;
  float3 u_r = (texel.x < output_size.x - 1) ? texelFetch(primal_tx, texel + int2(1, 0), 0).rgb : u;
  float3 u_u = (texel.y < output_size.y - 1) ? texelFetch(primal_tx, texel + int2(0, 1), 0).rgb : u;

  float3 gx = u_r - u;
  float3 gy = u_u - u;

  float4 p_rg = texelFetch(dual_rg_tx, texel, 0);
  float4 p_b = texelFetch(dual_b_tx, texel, 0);

  float2 nr = project_dual(p_rg.xy, float2(gx.r, gy.r), step_ratio);
  float2 ng = project_dual(p_rg.zw, float2(gx.g, gy.g), step_ratio);
  float2 nb = project_dual(p_b.xy, float2(gx.b, gy.b), step_ratio);

  imageStore(dual_rg_out, texel, float4(nr, ng));
  imageStore(dual_b_out, texel, float4(nb, 0.0f, 0.0f));
}
