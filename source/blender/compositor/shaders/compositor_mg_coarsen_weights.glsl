/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_mg_coarsen_weights)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 c_sz = imageSize(coarse_weights_img);
  if (any(greaterThanEqual(texel, c_sz))) {
    return;
  }

  int2 f_sz = texture_size(fine_weights_tx);
  int x0 = texel.x * 2;
  int x1_raw = x0 + 1;
  int x1 = min(x1_raw, max(f_sz.x - 1, 0));
  int y0 = texel.y * 2;
  int y1_raw = y0 + 1;
  int y1 = min(y1_raw, max(f_sz.y - 1, 0));

  bool x0_ok = x0 < f_sz.x;
  bool x1_ok = x1_raw < f_sz.x;
  bool y0_ok = y0 < f_sz.y;
  bool y1_ok = y1_raw < f_sz.y;

  float cL = 0.0f;
  if (x0_ok) {
    if (y0_ok) {
      cL += texture_load(fine_weights_tx, int2(x0, y0)).x;
    }
    if (y1_ok) {
      cL += texture_load(fine_weights_tx, int2(x0, y1_raw)).x;
    }
  }

  float cR = 0.0f;
  if (x1 < f_sz.x) {
    if (y0_ok) {
      cR += texture_load(fine_weights_tx, int2(x1, y0)).y;
    }
    if (y1_ok) {
      cR += texture_load(fine_weights_tx, int2(x1, y1_raw)).y;
    }
  }

  float cB = 0.0f;
  if (y0_ok) {
    if (x0_ok) {
      cB += texture_load(fine_weights_tx, int2(x0, y0)).z;
    }
    if (x1_ok) {
      cB += texture_load(fine_weights_tx, int2(x1_raw, y0)).z;
    }
  }

  float cT = 0.0f;
  if (y1 < f_sz.y) {
    if (x0_ok) {
      cT += texture_load(fine_weights_tx, int2(x0, y1)).w;
    }
    if (x1_ok) {
      cT += texture_load(fine_weights_tx, int2(x1_raw, y1)).w;
    }
  }

  /* Exact 2D finite-volume coarse Laplacian scaling (0.5x sum of 2 fine faces):
   * prevents piecewise-constant 2^L Galerkin over-stiffness across deep V-cycles. */
  imageStore(coarse_weights_img, texel, float4(cL, cR, cB, cT) * 0.5f);
}
