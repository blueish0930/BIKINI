/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_fill_connected_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_fill_connected)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, domain_size))) {
    return;
  }

  /* state_tx encodes (seed_ref_r, seed_ref_g, seed_ref_b, filled_flag). */

  /* Pass 0: Initialize flood state from seed_tx and image_tx. */
  if (pass_mode == 0) {
    float s = texture_load(seed_tx, texel).x;
    float4 img = texture_load(image_tx, texel);
    float filled = (s > 0.5f) ? 1.0f : 0.0f;
    imageStore(color_out_img, texel, float4(img.rgb, filled));
    return;
  }

  /* Pass 1: Iterative seed flood-fill propagation. */
  if (pass_mode == 1) {
    float4 st = texture_load(state_tx, texel);
    if (st.a > 0.5f) {
      imageStore(color_out_img, texel, st);
      return;
    }

    float3 img_rgb = texture_load(image_tx, texel).rgb;
    int2 max_p = domain_size - int2(1);

    for (int dy = -1; dy <= 1; dy++) {
      for (int dx = -1; dx <= 1; dx++) {
        if (dx == 0 && dy == 0) {
          continue;
        }
        if (connectivity_8 == 0 && abs(dx) + abs(dy) > 1) {
          continue;
        }
        int2 q = texel + int2(dx, dy);
        if (any(lessThan(q, int2(0))) || any(greaterThan(q, max_p))) {
          continue;
        }
        float4 nst = texelFetch(state_tx, q, 0);
        if (nst.a > 0.5f) {
          float diff = length(img_rgb - nst.rgb);
          if (diff <= tolerance) {
            imageStore(color_out_img, texel, float4(nst.rgb, 1.0f));
            return;
          }
        }
      }
    }

    imageStore(color_out_img, texel, st);
    return;
  }

  /* Pass 2: Finalize Mask and Filled outputs. */
  float4 st = texture_load(state_tx, texel);
  float m = (st.a > 0.5f) ? 1.0f : 0.0f;
  if ((write_mask & 1) != 0) {
    imageStore(mask_out_img, texel, float4(m));
  }
  if ((write_mask & 2) != 0) {
    float4 img = texture_load(image_tx, texel);
    imageStore(color_out_img, texel, mix(img, fill_color, m));
  }
}
