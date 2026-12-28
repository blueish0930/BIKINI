/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_mac_reflect)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 out_sz = imageSize(out_face_img);
  if (any(greaterThanEqual(texel, out_sz))) {
    return;
  }

  bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  bool open_y = (boundary_mode == 0);
  if (axis == 0 && !open_x && (texel.x == 0 || texel.x == out_sz.x - 1)) {
    imageStore(out_face_img, texel, float4(0.0f));
    return;
  }
  if (axis != 0 && !open_y && (texel.y == 0 || texel.y == out_sz.y - 1)) {
    imageStore(out_face_img, texel, float4(0.0f));
    return;
  }

  int2 obs_sz = texture_size(obstacle_tx);
  float s_face = 0.0f;
  if (axis == 0) {
    int j = clamp(texel.y, 0, max(obs_sz.y - 1, 0));
    int iL = clamp(texel.x - 1, 0, max(obs_sz.x - 1, 0));
    int iR = clamp(texel.x, 0, max(obs_sz.x - 1, 0));
    s_face = max(clamp(texture_load(obstacle_tx, int2(iL, j)).x, 0.0f, 1.0f),
                 clamp(texture_load(obstacle_tx, int2(iR, j)).x, 0.0f, 1.0f));
  }
  else {
    int i = clamp(texel.x, 0, max(obs_sz.x - 1, 0));
    int jB = clamp(texel.y - 1, 0, max(obs_sz.y - 1, 0));
    int jT = clamp(texel.y, 0, max(obs_sz.y - 1, 0));
    s_face = max(clamp(texture_load(obstacle_tx, int2(i, jB)).x, 0.0f, 1.0f),
                 clamp(texture_load(obstacle_tx, int2(i, jT)).x, 0.0f, 1.0f));
  }

  float u_mid = texture_load(mid_face_tx, texel).x;
  float u_half = texture_load(half_face_tx, texel).x;
  /* SIGGRAPH 2018 Advection-Reflection (Zehnder et al.): u_refl = 2 * u_mid - u_half.
   * Smoothly attenuate reflection to pure u_mid on solid cut-cell faces to prevent wall spikes. */
  float refl_w = 1.0f - smoothstep(0.25f, 0.75f, s_face);
  float val = mix(u_mid, 2.0f * u_mid - u_half, refl_w);
  val = clamp(val, -80.0f, 80.0f);
  if (isnan(val) || isinf(val)) {
    val = u_mid;
  }
  imageStore(out_face_img, texel, float4(val, 0.0f, 0.0f, 1.0f));
}
