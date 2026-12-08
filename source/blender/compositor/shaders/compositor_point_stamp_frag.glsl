/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_point_stamp_infos.hh"

FRAGMENT_SHADER_CREATE_INFO(compositor_point_stamp)

float4 sample_stamp_slot(int slot, float2 uv)
{
  if (slot == 0) {
    return texture(stamp_tx0, uv);
  }
  if (slot == 1) {
    return texture(stamp_tx1, uv);
  }
  if (slot == 2) {
    return texture(stamp_tx2, uv);
  }
  if (slot == 3) {
    return texture(stamp_tx3, uv);
  }
  if (slot == 4) {
    return texture(stamp_tx4, uv);
  }
  if (slot == 5) {
    return texture(stamp_tx5, uv);
  }
  if (slot == 6) {
    return texture(stamp_tx6, uv);
  }
  return texture(stamp_tx7, uv);
}

float4 premul_attr(float4 attr_val, float cover, bool is_alpha_mask)
{
  if (is_alpha_mask) {
    return float4(cover, cover, cover, cover);
  }
  float a = cover * clamp(attr_val.w, 0.0f, 1.0f);
  return float4(attr_val.xyz * a, a);
}

void main()
{
  const int stamp_count = u_stamp_info.x;
  const int float_mask = u_stamp_info.z;
  const int attr_alpha_mask = u_stamp_info.w;

  float cover = 1.0f;
  float4 stamp_col = float4(0.0f);

  if (stamp_count > 0) {
    const int slot = clamp(v_stamp_slot, 0, 7);
    const float4 raw = sample_stamp_slot(slot, v_uv);
    const bool is_float_mask = ((float_mask & (1 << slot)) != 0);
    if (is_float_mask) {
      float a = clamp(raw.x, 0.0f, 1.0f);
      stamp_col = float4(a, a, a, a);
    }
    else {
      stamp_col = raw;
    }

    /* Apply Color Tint and Alpha modifier (preserving premultiplied alpha). */
    const float alpha_mul = v_alpha * clamp(v_tint.w, 0.0f, 1.0f);
    stamp_col = float4(stamp_col.xyz * v_tint.xyz * alpha_mul, stamp_col.w * alpha_mul);
    cover = clamp(stamp_col.w, 0.0f, 1.0f);
    if (cover <= 1e-5f) {
      discard;
    }
  }
  else {
    cover = v_alpha;
    if (cover <= 1e-5f) {
      discard;
    }
    stamp_col = float4(0.0f);
  }

  out_color = stamp_col;
  out_attr0 = premul_attr(v_attr0, cover, (attr_alpha_mask & 1) != 0);
  out_attr1 = premul_attr(v_attr1, cover, (attr_alpha_mask & 2) != 0);
  out_attr2 = premul_attr(v_attr2, cover, (attr_alpha_mask & 4) != 0);
  out_attr3 = premul_attr(v_attr3, cover, (attr_alpha_mask & 8) != 0);
}
