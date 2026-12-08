/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_filter_frequencies_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_filter_frequencies_mask)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, fft_size))) {
    return;
  }

  float half_w = max(float(fft_size.x) * 0.5f, 1.0f);
  float half_h = max(float(fft_size.y) * 0.5f, 1.0f);
  float fx = (texel.x <= (fft_size.x / 2)) ? (float(texel.x) / half_w) :
                                             (float(fft_size.x - texel.x) / half_w);
  float fy = (texel.y <= (fft_size.y / 2)) ? (float(texel.y) / half_h) :
                                             (float(fft_size.y - texel.y) / half_h);
  float freq = length(float2(fx, fy));

  float soft = max(rolloff, 1.0e-5f);
  float c_lo = min(cutoff_low, cutoff_high);
  float c_hi = max(cutoff_low, cutoff_high);

  float gain = 1.0f;
  if (filter_mode == 0) {
    gain = 1.0f - smoothstep(cutoff_low - soft, cutoff_low + soft, freq);
  }
  else if (filter_mode == 1) {
    gain = smoothstep(cutoff_low - soft, cutoff_low + soft, freq);
  }
  else if (filter_mode == 2) {
    float lo_pass = smoothstep(c_lo - soft, c_lo + soft, freq);
    float hi_pass = 1.0f - smoothstep(c_hi - soft, c_hi + soft, freq);
    gain = lo_pass * hi_pass;
  }
  else {
    float lo_pass = smoothstep(c_lo - soft, c_lo + soft, freq);
    float hi_pass = 1.0f - smoothstep(c_hi - soft, c_hi + soft, freq);
    gain = 1.0f - lo_pass * hi_pass;
  }

  float4 spec = texelFetch(fft_in_tx, texel, 0);
  imageStore(fft_out_img, texel, spec * gain);
}
