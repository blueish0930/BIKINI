/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_non_divergent_jacobi)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(pressure_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float4 w = texture_load(weights_tx, texel);
  float diag = w.x + w.y + w.z + w.w;
  if (diag < 1e-4f) {
    imageStore(pressure_img, texel, float4(0.0f));
    return;
  }

  float pC = texture_load(pressure_tx, texel).x;
  if (rb_phase != 0) {
    int parity = (texel.x + texel.y) & 1;
    if ((rb_phase == 1 && parity != 0) || (rb_phase == 2 && parity == 0)) {
      imageStore(pressure_img, texel, float4(pC, 0.0f, 0.0f, 1.0f));
      return;
    }
  }

  float sum_p = 0.0f;
  if (texel.x > 0 && w.x > 0.0f) {
    sum_p += w.x * texture_load(pressure_tx, int2(texel.x - 1, texel.y)).x;
  }
  if (texel.x < size.x - 1 && w.y > 0.0f) {
    sum_p += w.y * texture_load(pressure_tx, int2(texel.x + 1, texel.y)).x;
  }
  if (texel.y > 0 && w.z > 0.0f) {
    sum_p += w.z * texture_load(pressure_tx, int2(texel.x, texel.y - 1)).x;
  }
  if (texel.y < size.y - 1 && w.w > 0.0f) {
    sum_p += w.w * texture_load(pressure_tx, int2(texel.x, texel.y + 1)).x;
  }

  float rhs = texture_load(rhs_tx, texel).x;
  float p_jac = (sum_p - rhs) / diag;
  float p_next = mix(pC, p_jac, omega);
  imageStore(pressure_img, texel, float4(p_next, 0.0f, 0.0f, 1.0f));
}
