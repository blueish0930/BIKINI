/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_rasterize_curves_infos.hh"

FRAGMENT_SHADER_CREATE_INFO(compositor_rasterize_curves)

void main()
{
  const float along = v_ribbon.x;
  const float perp_d = v_ribbon.y;
  const float seg_len = v_ribbon.z;
  const float hw = max(v_ribbon.w, 0.25f);

  const bool round_start = v_cap_flags.x > 0.5f;
  const bool round_end = v_cap_flags.y > 0.5f;
  const float miter_ext0 = v_cap_flags.z;
  const float miter_ext1 = v_cap_flags.w;

  float sdf_px;
  if (along < 0.0f) {
    if (round_start) {
      sdf_px = length(float2(along, perp_d)) - hw;
    }
    else {
      sdf_px = max(abs(perp_d) - hw, -along - miter_ext0);
    }
  }
  else if (along > seg_len) {
    if (round_end) {
      sdf_px = length(float2(along - seg_len, perp_d)) - hw;
    }
    else {
      sdf_px = max(abs(perp_d) - hw, (along - seg_len) - miter_ext1);
    }
  }
  else {
    sdf_px = abs(perp_d) - hw;
  }

  /* Analytical 1-pixel smooth antialiasing. */
  const float cov = clamp(0.5f - sdf_px, 0.0f, 1.0f);
  if (cov <= 1e-4f) {
    discard;
  }

  out_alpha = float4(cov, cov, cov, cov);
  out_uv = float4(v_uv.x * cov, v_uv.y * cov, 0.0f, cov);
  out_depth = float4(v_depth_eye * cov, v_depth_eye * cov, v_depth_eye * cov, cov);

  out_attr0 = float4(v_attr0.xyz * cov, cov);
  out_attr1 = float4(v_attr1.xyz * cov, cov);
  out_attr2 = float4(v_attr2.xyz * cov, cov);
  out_attr3 = float4(v_attr3.xyz * cov, cov);
}
