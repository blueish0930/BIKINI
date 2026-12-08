/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_point_stamp_infos.hh"

VERTEX_SHADER_CREATE_INFO(compositor_point_stamp)

float3 quat_rotate(float4 q, float3 v)
{
  /* q = (x, y, z, w) */
  float3 t = 2.0f * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

float4 quat_from_z_angle(float angle)
{
  float half_a = angle * 0.5f;
  return float4(0.0f, 0.0f, sin(half_a), cos(half_a));
}

float4 quat_mul(float4 a, float4 b)
{
  return float4(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
                a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

void main()
{
  const int inst = gl_InstanceID + u_instance_offset;
  const int base_pt = inst * 5;
  const int base_attr = inst * 4;

  const float4 d0 = point_data_buf[base_pt + 0]; /* (pos.xyz, pt_size.x) */
  const float4 d1 = point_data_buf[base_pt + 1]; /* (pt_rot.xyzw) */
  const float4 d2 = point_data_buf[base_pt + 2]; /* (pt_scale.xy, pt_id, pt_alpha) */
  const float4 d3 = point_data_buf[base_pt + 3]; /* (pt_tint.rgba) */
  const float4 d4 = point_data_buf[base_pt + 4]; /* (pt_size.y, has_attr_size, 0, 0) */

  const float3 pos = d0.xyz;
  const float2 sample_uv = clamp(pos.xy, float2(0.0f), float2(1.0f));

  const int base_id = u_modes.x;
  const int tex_flags = u_modes.y;

  /* Sample modifier sockets (2D texture if linked as field/image, else uniform single value). */
  const float sock_size = ((tex_flags & 1) != 0) ? texture(size_tx, sample_uv).x :
                                                   u_size_alpha_cam.x;
  float4 sock_rot = u_rot;
  if ((tex_flags & 2) != 0) {
    /* Compositor ResultType::Quaternion textures store (w, x, y, z); swizzle to (x, y, z, w). */
    const float4 q_raw = texture(rotation_tx, sample_uv);
    sock_rot = (dot(q_raw, q_raw) > 1e-8f) ? normalize(q_raw.yzwx) : float4(0.0f, 0.0f, 0.0f, 1.0f);
  }
  const float2 sock_scale = ((tex_flags & 4) != 0) ? texture(scale_tx, sample_uv).xy : u_scale.xy;
  const int sock_id = ((tex_flags & 8) != 0) ? int(round(texture(index_tx, sample_uv).x)) : base_id;
  const float4 sock_tint = ((tex_flags & 16) != 0) ? texture(tint_tx, sample_uv) : u_tint;
  const float sock_alpha = ((tex_flags & 32) != 0) ? texture(alpha_tx, sample_uv).x :
                                                    u_size_alpha_cam.y;

  /* Combine per-point attributes with socket inputs. */
  const bool has_attr_size = d4.y > 0.5f;
  const float2 base_size = has_attr_size ? abs(float2(d0.w, d4.x)) : float2(abs(sock_size));
  const float2 unit_scale = max(base_size * abs(d2.xy * sock_scale), float2(1e-6f));

  const float4 rot_q = quat_mul(d1, sock_rot);

  const int raw_id = int(round(d2.z)) + sock_id;
  const int stamp_count = u_stamp_info.x;
  int stamp_slot = -1;
  if (stamp_count > 0) {
    int m = raw_id % stamp_count;
    if (m < 0) {
      m += stamp_count;
    }
    stamp_slot = m - u_stamp_info.y;
  }

  /* Procedural quad (2 triangles = 6 vertices). */
  const int vid = gl_VertexID % 6;
  float2 corner_uv;
  if (vid == 0) {
    corner_uv = float2(0.0f, 0.0f);
  }
  else if (vid == 1) {
    corner_uv = float2(1.0f, 0.0f);
  }
  else if (vid == 2) {
    corner_uv = float2(1.0f, 1.0f);
  }
  else if (vid == 3) {
    corner_uv = float2(0.0f, 0.0f);
  }
  else if (vid == 4) {
    corner_uv = float2(1.0f, 1.0f);
  }
  else {
    corner_uv = float2(0.0f, 1.0f);
  }

  const float2 local_xy = (corner_uv - float2(0.5f)) * unit_scale;
  const float3 world = pos + quat_rotate(rot_q, float3(local_xy.x, local_xy.y, 0.0f));

  const float cam_dist = u_size_alpha_cam.z;
  const float denom = cam_dist - world.z;

  /* Cull quads behind camera or outside this stamp batch (when >8 stamps). */
  const bool in_batch = (stamp_count == 0) || (stamp_slot >= 0 && stamp_slot < 8);
  if (denom <= 1e-5f || !in_batch) {
    gl_Position = float4(2.0f, 2.0f, 2.0f, 1.0f);
  }
  else {
    /* Perspective-correct projection matching unit-square [0, 1] -> NDC [-1, 1]:
     * x_ndc = 2 * (0.5 + (world.x - 0.5) * cam_dist / denom) - 1 = 2 * (world.x - 0.5) * cam_dist / denom.
     * Passing clip.w = denom gives hardware perspective-correct UV interpolation! */
    const float clip_x = 2.0f * (world.x - 0.5f) * cam_dist;
    const float clip_y = 2.0f * (world.y - 0.5f) * cam_dist;
    gl_Position = float4(clip_x, clip_y, 0.0f, denom);
  }

  v_uv = corner_uv;
  v_tint = sock_tint * d3;
  v_alpha = clamp(sock_alpha * d2.w, 0.0f, 1.0f);
  v_stamp_slot = stamp_slot;

  v_attr0 = point_attr_buf[base_attr + 0];
  v_attr1 = point_attr_buf[base_attr + 1];
  v_attr2 = point_attr_buf[base_attr + 2];
  v_attr3 = point_attr_buf[base_attr + 3];
}
