/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_non_divergent_jacobi)

#include "gpu_shader_compositor_texture_utilities.glsl"

/* Signed phase counts +/-4 and +/-8 are only used for single-workgroup levels.
 * All lanes hit every barrier, including padding on narrow and odd grids. */
shared float coarse_p[512];

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(pressure_img);
  if (abs(rb_phase) >= 4) {
    bool valid = all(lessThan(texel, size));
    int id = texel.y * 16 + texel.x;
    float4 weights = valid ? texture_load(weights_tx, texel) : float4(0.0f);
    float rhs_value = valid ? texture_load(rhs_tx, texel).x : 0.0f;
    float diagonal = weights.x + weights.y + weights.z + weights.w;
    float value = valid ? texture_load(pressure_tx, texel).x : 0.0f;
    coarse_p[id] = value;
    for (int pass_id = 0; pass_id < abs(rb_phase); pass_id++) {
      barrier();
      int base = (pass_id & 1) * 256;
      int at = base + id;
      if (diagonal < 1e-4f) {
        value = 0.0f;
      }
      else if (((texel.x + texel.y + pass_id) & 1) == (rb_phase < 0 ? 1 : 0)) {
        float total = 0.0f;
        if (texel.x > 0 && weights.x > 0.0f) {
          total += weights.x * coarse_p[at - 1];
        }
        if (texel.x < size.x - 1 && weights.y > 0.0f) {
          total += weights.y * coarse_p[at + 1];
        }
        if (texel.y > 0 && weights.z > 0.0f) {
          total += weights.z * coarse_p[at - 16];
        }
        if (texel.y < size.y - 1 && weights.w > 0.0f) {
          total += weights.w * coarse_p[at + 16];
        }
        value = mix(value, (total - rhs_value) / diagonal, omega);
      }
      coarse_p[256 - base + id] = value;
    }
    if (valid) {
      imageStore(pressure_img, texel, float4(value, 0.0f, 0.0f, 1.0f));
    }
    return;
  }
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
