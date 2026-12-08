/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro_dissipate_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro_dissipate)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(output_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float4 field_val = texture_load(field_tx, texel);
  float mask_val = clamp(texture_load(mask_tx, texel).x, 0.0f, 1.0f);
  float decay = exp(-max(rate, 0.0f) * max(timestep, 0.0f) * mask_val);

  float3 out_rgb = max(field_val.rgb * decay, float3(min_value));
  imageStore(output_img, texel, float4(out_rgb, field_val.a));
}
