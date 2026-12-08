/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_rasterize_curves_infos.hh"

VERTEX_SHADER_CREATE_INFO(compositor_rasterize_curves)

float2 clip_to_pixel(float4 clip, float2 res)
{
  float inv_w = 1.0f / max(abs(clip.w), 1e-6f);
  float2 ndc = clip.xy * inv_w;
  return (ndc * 0.5f + 0.5f) * res;
}

void main()
{
  const int seg = gl_InstanceID;
  const int sbase = seg * 5;
  const int abase = seg * 8;

  const float4 s0 = curve_seg_buf[sbase + 0]; /* (p0.xyz, width0) */
  const float4 s1 = curve_seg_buf[sbase + 1]; /* (p1.xyz, width1) */
  const float4 sp = curve_seg_buf[sbase + 2]; /* (prev.xyz, u0) */
  const float4 sn = curve_seg_buf[sbase + 3]; /* (next.xyz, u1) */
  const float4 sf = curve_seg_buf[sbase + 4]; /* (has_prev, has_next, is_start, is_end) */

  const float2 res = u_params.xy;
  const float max_joint_scale = max(u_params.z, 1.0f);
  const float proj_scale_y = max(u_params.w, 1e-5f);
  const int joint_mode = u_modes.x;    /* 0 = Round, 1 = Sharp */
  const int endpoint_mode = u_modes.y; /* 0 = Flat, 1 = Round */
  const int is_ortho = u_modes.z;

  const float4 clip0 = u_view_proj * float4(s0.xyz, 1.0f);
  const float4 clip1 = u_view_proj * float4(s1.xyz, 1.0f);

  /* Cull segments completely behind perspective near plane. */
  if (is_ortho == 0 && clip0.w <= 1e-4f && clip1.w <= 1e-4f) {
    gl_Position = float4(2.0f, 2.0f, 2.0f, 1.0f);
    v_ribbon = float4(0.0f);
    v_uv = float2(0.0f);
    v_depth_eye = 0.0f;
    v_cap_flags = float4(0.0f);
    v_attr0 = float4(0.0f);
    v_attr1 = float4(0.0f);
    v_attr2 = float4(0.0f);
    v_attr3 = float4(0.0f);
    return;
  }

  const float2 px0 = clip_to_pixel(clip0, res);
  const float2 px1 = clip_to_pixel(clip1, res);
  const float2 delta = px1 - px0;
  const float seg_len = length(delta);
  const float2 dir = (seg_len > 1e-4f) ? (delta / seg_len) : float2(1.0f, 0.0f);
  const float2 perp = float2(-dir.y, dir.x);

  /* World width -> screen half-width in pixels. */
  const float w_scale0 = 0.5f * proj_scale_y * res.y / max(abs(clip0.w), 1e-4f);
  const float w_scale1 = 0.5f * proj_scale_y * res.y / max(abs(clip1.w), 1e-4f);
  const float hw0 = max(s0.w * 0.5f * w_scale0, 0.25f);
  const float hw1 = max(s1.w * 0.5f * w_scale1, 0.25f);
  const float hw_max = max(hw0, hw1);

  const float aa_px = 1.5f;
  const bool has_prev = sf.x > 0.5f;
  const bool has_next = sf.y > 0.5f;
  const bool is_start = sf.z > 0.5f;
  const bool is_end = sf.w > 0.5f;

  const bool round_start = (is_start && endpoint_mode == 1) || (has_prev && joint_mode == 0);
  const bool round_end = (is_end && endpoint_mode == 1) || (has_next && joint_mode == 0);

  /* Optional miter extension for Sharp joints (clamped by max_joint_scale). */
  float miter_ext0 = 0.0f;
  float miter_ext1 = 0.0f;
  if (has_prev && joint_mode == 1) {
    const float4 clip_p = u_view_proj * float4(sp.xyz, 1.0f);
    const float2 px_p = clip_to_pixel(clip_p, res);
    const float2 d_prev = px0 - px_p;
    const float l_prev = length(d_prev);
    if (l_prev > 1e-4f) {
      const float2 t_prev = d_prev / l_prev;
      const float cos_a = clamp(dot(t_prev, dir), -0.99f, 1.0f);
      const float half_sin = sqrt(max(0.5f * (1.0f - cos_a), 0.0f));
      const float half_cos = sqrt(max(0.5f * (1.0f + cos_a), 1e-4f));
      miter_ext0 = hw0 * min(half_sin / half_cos, max_joint_scale - 1.0f);
    }
  }
  if (has_next && joint_mode == 1) {
    const float4 clip_n = u_view_proj * float4(sn.xyz, 1.0f);
    const float2 px_n = clip_to_pixel(clip_n, res);
    const float2 d_next = px_n - px1;
    const float l_next = length(d_next);
    if (l_next > 1e-4f) {
      const float2 t_next = d_next / l_next;
      const float cos_a = clamp(dot(dir, t_next), -0.99f, 1.0f);
      const float half_sin = sqrt(max(0.5f * (1.0f - cos_a), 0.0f));
      const float half_cos = sqrt(max(0.5f * (1.0f + cos_a), 1e-4f));
      miter_ext1 = hw1 * min(half_sin / half_cos, max_joint_scale - 1.0f);
    }
  }

  const float ext_start = (round_start ? hw0 : miter_ext0) + aa_px;
  const float ext_end = (round_end ? hw1 : miter_ext1) + aa_px;
  const float ext_perp = hw_max + aa_px;

  /* Procedural quad (2 triangles = 6 vertices). */
  const int vid = gl_VertexID % 6;
  float u_end; /* 0 = start, 1 = end */
  float side;  /* -1 or +1 */
  if (vid == 0) {
    u_end = 0.0f;
    side = -1.0f;
  }
  else if (vid == 1) {
    u_end = 1.0f;
    side = -1.0f;
  }
  else if (vid == 2) {
    u_end = 1.0f;
    side = 1.0f;
  }
  else if (vid == 3) {
    u_end = 0.0f;
    side = -1.0f;
  }
  else if (vid == 4) {
    u_end = 1.0f;
    side = 1.0f;
  }
  else {
    u_end = 0.0f;
    side = 1.0f;
  }

  const float along = mix(-ext_start, seg_len + ext_end, u_end);
  const float perp_d = side * ext_perp;
  const float2 px = px0 + dir * along + perp * perp_d;
  const float2 ndc = (px / res) * 2.0f - 1.0f;

  const float t_param = clamp(along / max(seg_len, 1e-4f), 0.0f, 1.0f);
  const float hw = mix(hw0, hw1, t_param);
  const float z_ndc = mix(clip0.z / max(abs(clip0.w), 1e-6f),
                          clip1.z / max(abs(clip1.w), 1e-6f),
                          t_param);

  gl_Position = float4(ndc.x, ndc.y, clamp(z_ndc, -1.0f, 1.0f), 1.0f);

  const float eye_z0 = -dot(u_view_row2, float4(s0.xyz, 1.0f));
  const float eye_z1 = -dot(u_view_row2, float4(s1.xyz, 1.0f));

  v_ribbon = float4(along, perp_d, seg_len, hw);
  v_uv = float2(mix(sp.w, sn.w, t_param), clamp(perp_d / max(hw, 1e-4f) * 0.5f + 0.5f, 0.0f, 1.0f));
  v_depth_eye = mix(eye_z0, eye_z1, t_param);
  v_cap_flags = float4(round_start ? 1.0f : 0.0f,
                       round_end ? 1.0f : 0.0f,
                       miter_ext0,
                       miter_ext1);

  v_attr0 = mix(curve_attr_buf[abase + 0], curve_attr_buf[abase + 1], t_param);
  v_attr1 = mix(curve_attr_buf[abase + 2], curve_attr_buf[abase + 3], t_param);
  v_attr2 = mix(curve_attr_buf[abase + 4], curve_attr_buf[abase + 5], t_param);
  v_attr3 = mix(curve_attr_buf[abase + 6], curve_attr_buf[abase + 7], t_param);
}
