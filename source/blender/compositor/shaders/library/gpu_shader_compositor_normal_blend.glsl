/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "gpu_shader_compat.hh"

float3 image_normal_blend_unit(float3 normal)
{
  const float length_squared = dot(normal, normal);
  return length_squared > 1e-12f ? normal * inversesqrt(length_squared) : float3(0.0f, 0.0f, 1.0f);
}

[[node]]
void node_image_normal_blend(float4 base_color, float4 detail_color, float factor, int method, float4 &result)
{
  const float3 base = image_normal_blend_unit(base_color.rgb * 2.0f - 1.0f);
  const float3 detail = image_normal_blend_unit(detail_color.rgb * 2.0f - 1.0f);
  const float3 flat_normal = float3(0.0f, 0.0f, 1.0f);
  const float3 weighted = image_normal_blend_unit(mix(flat_normal, detail, clamp(factor, 0.0f, 1.0f)));
  float3 normal;
  /* BlendMethod in node_image_normal_blend.cc. */
  if (method == 1) {
    normal = image_normal_blend_unit(float3(base.xy + weighted.xy, base.z * weighted.z));
  }
  else if (method == 2) {
    normal = image_normal_blend_unit(float3(base.xy + weighted.xy, base.z));
  }
  else {
    const float3 t = base + flat_normal;
    const float3 u = float3(-weighted.xy, weighted.z);
    normal = t.z > 1e-6f ? image_normal_blend_unit(t * dot(t, u) - u * t.z) :
                          float3(weighted.x, -weighted.y, -weighted.z);
  }
  result = float4(normal * 0.5f + 0.5f, 1.0f);
}
