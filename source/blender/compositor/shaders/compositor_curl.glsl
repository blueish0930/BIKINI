/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_curl_infos.hh"

#ifdef COMPOSITOR_CURL_SCALAR
COMPUTE_SHADER_CREATE_INFO(compositor_curl_scalar)
#else
COMPUTE_SHADER_CREATE_INFO(compositor_curl)
#endif

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, output_size))) {
    return;
  }

  float4 c_l = texture_load(field_tx, texel + int2(-1, 0));
  float4 c_r = texture_load(field_tx, texel + int2(1, 0));
  float4 c_d = texture_load(field_tx, texel + int2(0, -1));
  float4 c_u = texture_load(field_tx, texel + int2(0, 1));

  if (curl_mode == 0) {
    /* Scalar potential -> divergence-free 2D curl vector: (dPsi/dy, -dPsi/dx, 0). */
    float dpsi_dx = 0.5f * (c_r.x - c_l.x) * scale_val;
    float dpsi_dy = 0.5f * (c_u.x - c_d.x) * scale_val;
    imageStore(result_img, texel, float4(dpsi_dy, -dpsi_dx, 0.0f, 1.0f));
  }
  else {
    /* 2D Vector field -> scalar vorticity: dVy/dx - dVx/dy. */
    float dvy_dx = 0.5f * (c_r.y - c_l.y);
    float dvx_dy = 0.5f * (c_u.x - c_d.x);
    float vort = (dvy_dx - dvx_dy) * scale_val;
    imageStore(result_img, texel, float4(vort));
  }
}
