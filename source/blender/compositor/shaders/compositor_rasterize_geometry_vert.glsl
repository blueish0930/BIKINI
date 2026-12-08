/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_rasterize_geometry_infos.hh"

VERTEX_SHADER_CREATE_INFO(compositor_rasterize_geometry)

void main()
{
  const float4x4 o2w = float4x4(xform_buf[0], xform_buf[1], xform_buf[2], xform_buf[3]);
  const float4x4 view_proj = float4x4(xform_buf[4], xform_buf[5], xform_buf[6], xform_buf[7]);
  const float3x3 normal_mat = float3x3(xform_buf[8].xyz, xform_buf[9].xyz, xform_buf[10].xyz);
  const float4 plane_info = xform_buf[11]; /* (plane_pos.xyz, z_range) */
  const float4 plane_dir = xform_buf[12];  /* (plane_dir.xyz, clip_behind_flag) */

  const float3 world_pos = (o2w * float4(pos, 1.0f)).xyz;
  const float3 world_nor = normal_mat * nor;

  const int space_mode = u_modes.x;   /* 0 = World, 1 = UV, 2 = Camera */
  const int flatten_uv_z = u_modes.y;
  const int attr_mask = u_modes.w;

  const int corner_id = gl_VertexID;
  v_world_pos = world_pos;
  v_normal = world_nor;
  v_attr0 = ((attr_mask & 1) != 0) ? attr0_buf[corner_id] : float4(0.0f);
  v_attr1 = ((attr_mask & 2) != 0) ? attr1_buf[corner_id] : float4(0.0f);
  v_attr2 = ((attr_mask & 4) != 0) ? attr2_buf[corner_id] : float4(0.0f);
  v_attr3 = ((attr_mask & 8) != 0) ? attr3_buf[corner_id] : float4(0.0f);

  if (space_mode == 1) {
    /* UV Space: map UV [0, 1] -> NDC [-1, 1]. */
    const float2 uv = uv_buf[corner_id];
    const float2 ndc_xy = uv * 2.0f - float2(1.0f);
    float z_ndc = 0.0f;
    if (flatten_uv_z == 0) {
      const float z_range = max(plane_info.w, 1e-3f);
      z_ndc = clamp(world_pos.z / z_range, -1.0f, 1.0f);
    }
    gl_Position = float4(ndc_xy.x, ndc_xy.y, z_ndc, 1.0f);
    v_clip_plane_dist = 1.0f;
  }
  else {
    /* World / Camera Space: project via unified ImageCameraData view_proj matrix. */
    gl_Position = view_proj * float4(world_pos, 1.0f);
    if (plane_dir.w > 0.5f) {
      v_clip_plane_dist = dot(world_pos - plane_info.xyz, plane_dir.xyz);
    }
    else {
      v_clip_plane_dist = 1.0f;
    }
  }
}
