/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_mac_from_collocated)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 out_sz = imageSize(out_face_img);
  if (any(greaterThanEqual(texel, out_sz))) {
    return;
  }

  int2 v_sz = (axis == 0) ? int2(max(out_sz.x - 1, 1), out_sz.y) :
                            int2(out_sz.x, max(out_sz.y - 1, 1));
  bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  bool open_y = (boundary_mode == 0);

  float val_new = 0.0f;
  float val_ref = 0.0f;

  if (axis == 0) {
    /* u-face (W + 1, H) */
    if (!open_x && (texel.x == 0 || texel.x == out_sz.x - 1)) {
      imageStore(out_face_img, texel, float4(0.0f));
      return;
    }
    int i0 = clamp(texel.x - 1, 0, max(v_sz.x - 1, 0));
    int i1 = clamp(texel.x, 0, max(v_sz.x - 1, 0));
    int jc = clamp(texel.y, 0, max(v_sz.y - 1, 0));
    val_new = 0.5f * (texture_load(v_new_tx, int2(i0, jc)).x +
                      texture_load(v_new_tx, int2(i1, jc)).x);
    if (add_mode != 0) {
      val_ref = 0.5f * (texture_load(v_ref_tx, int2(i0, jc)).x +
                        texture_load(v_ref_tx, int2(i1, jc)).x);
    }
  }
  else {
    /* v-face (W, H + 1) */
    if (!open_y && (texel.y == 0 || texel.y == out_sz.y - 1)) {
      imageStore(out_face_img, texel, float4(0.0f));
      return;
    }
    int ic = clamp(texel.x, 0, max(v_sz.x - 1, 0));
    int j0 = clamp(texel.y - 1, 0, max(v_sz.y - 1, 0));
    int j1 = clamp(texel.y, 0, max(v_sz.y - 1, 0));
    val_new = 0.5f * (texture_load(v_new_tx, int2(ic, j0)).y +
                      texture_load(v_new_tx, int2(ic, j1)).y);
    if (add_mode != 0) {
      val_ref = 0.5f * (texture_load(v_ref_tx, int2(ic, j0)).y +
                        texture_load(v_ref_tx, int2(ic, j1)).y);
    }
  }

  float out_val = (add_mode != 0) ? (texture_load(base_face_tx, texel).x + (val_new - val_ref)) :
                                    val_new;
  imageStore(out_face_img, texel, float4(out_val, 0.0f, 0.0f, 1.0f));
}
