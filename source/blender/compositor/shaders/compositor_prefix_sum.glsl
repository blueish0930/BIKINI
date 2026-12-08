/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_prefix_sum_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_prefix_sum)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, domain_size))) {
    return;
  }

  float4 val = texelFetch(src_tx, texel, 0);

  /* Pass 0: Horizontal Hillis-Steele parallel scan step. */
  if (pass_mode == 0) {
    if (texel.x >= stride) {
      val += texelFetch(src_tx, int2(texel.x - stride, texel.y), 0);
    }
    imageStore(output_img, texel, val);
    return;
  }

  /* Pass 1: Vertical Hillis-Steele parallel scan step. */
  if (pass_mode == 1) {
    if (texel.y >= stride) {
      val += texelFetch(src_tx, int2(texel.x, texel.y - stride), 0);
    }
    imageStore(output_img, texel, val);
    return;
  }

  /* Pass 2: Normalize by row / column / full 2D total sum. */
  int2 total_coord;
  if (scan_mode == 0) {
    total_coord = int2(domain_size.x - 1, texel.y);
  }
  else if (scan_mode == 1) {
    total_coord = int2(texel.x, domain_size.y - 1);
  }
  else {
    total_coord = domain_size - int2(1);
  }

  float4 total = texelFetch(src_tx, total_coord, 0);
  float4 safe_total = float4(abs(total.r) > 1.0e-6f ? total.r : 1.0f,
                             abs(total.g) > 1.0e-6f ? total.g : 1.0f,
                             abs(total.b) > 1.0e-6f ? total.b : 1.0f,
                             abs(total.a) > 1.0e-6f ? total.a : 1.0f);
  imageStore(output_img, texel, val / safe_total);
}
