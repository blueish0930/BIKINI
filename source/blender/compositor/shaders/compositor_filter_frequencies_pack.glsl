/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_filter_frequencies_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_filter_frequencies_pack)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, fft_size))) {
    return;
  }

  float4 c;
  if (input_is_single != 0) {
    c = texelFetch(source_tx, int2(0), 0);
  }
  else {
    int2 clamped = clamp(texel, int2(0), src_size - int2(1));
    c = texelFetch(source_tx, clamped, 0);
  }

  if (channel_pair == 0) {
    imageStore(fft_out_img, texel, float4(c.r, 0.0f, c.g, 0.0f));
  }
  else {
    imageStore(fft_out_img, texel, float4(c.b, 0.0f, c.a, 0.0f));
  }
}
