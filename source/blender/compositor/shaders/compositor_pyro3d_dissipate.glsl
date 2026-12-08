/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_dissipate)

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(field_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float val = texelFetch(field_tx, texel, 0).x;
  float rate = max(diss_params.x, 0.0f);
  float dt = max(diss_params.y, 0.0f);
  float cmin = diss_params.z;
  float cmax = max(diss_params.w, cmin + 1e-5f);

  float ctrl = 1.0f;
  if (use_ctrl != 0) {
    float raw_c = texelFetch(control_tx, texel, 0).x;
    ctrl = smoothstep(cmin, cmax, raw_c);
    if (invert_ctrl != 0) {
      ctrl = 1.0f - ctrl;
    }
  }

  float factor = pow(clamp(1.0f - rate * ctrl, 0.0001f, 1.0f), dt);
  float res = max(val * factor, min_value);
  imageStore(field_img, texel, float4(res, 0.0f, 0.0f, 1.0f));
}
