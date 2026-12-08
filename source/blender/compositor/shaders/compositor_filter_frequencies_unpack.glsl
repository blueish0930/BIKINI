/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_filter_frequencies_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_filter_frequencies_unpack)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, src_size))) {
    return;
  }

  float4 rg_val = texelFetch(rg_tx, texel, 0);
  float4 ba_val = texelFetch(ba_tx, texel, 0);
  float alpha = (input_is_single != 0) ? texelFetch(source_tx, int2(0), 0).a :
                                         texelFetch(source_tx, texel, 0).a;

  float3 rgb = float3(rg_val.x, rg_val.z, ba_val.x) * inv_norm;
  imageStore(result_img, texel, float4(rgb, alpha));
}
