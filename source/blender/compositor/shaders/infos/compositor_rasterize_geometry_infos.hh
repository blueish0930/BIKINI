/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_INTERFACE_INFO(compositor_rasterize_geometry_iface)
SMOOTH(float3, v_world_pos)
SMOOTH(float3, v_normal)
SMOOTH(float, v_clip_plane_dist)
SMOOTH(float4, v_attr0)
SMOOTH(float4, v_attr1)
SMOOTH(float4, v_attr2)
SMOOTH(float4, v_attr3)
GPU_SHADER_INTERFACE_END()

GPU_SHADER_INTERFACE_INFO(compositor_rasterize_geometry_attr_iface)
SMOOTH(float, v_clip_plane_dist)
SMOOTH(float4, v_attr0)
SMOOTH(float4, v_attr1)
SMOOTH(float4, v_attr2)
SMOOTH(float4, v_attr3)
GPU_SHADER_INTERFACE_END()

/**
 * Full-GPU hardware triangle rasterization for Image Process "Rasterize Geometry" (Pass 0).
 * Projects indexed mesh corners (pos, nor from ImageGeometryCache VBO/IBO) in VS; reads optional
 * UV and up to 4 dynamic user attributes via cached SSBOs indexed by gl_VertexID (corner index).
 *
 * MRT (7 color attachments <= GPU_FB_MAX_COLOR_ATTACHMENT + SFLOAT_32_DEPTH):
 *  0 position.xyz + coverage in .w
 *  1 normal.xyz (supports geometric dFdx/dFdy auto-normals)
 *  2 alpha (R-channel float directly into ResultType::Float)
 *  3-6 user attributes 0..3 (float4)
 */
GPU_SHADER_CREATE_INFO(compositor_rasterize_geometry)
VERTEX_IN(0, float3, pos)
VERTEX_IN(1, float3, nor)
STORAGE_BUF(0, read, float4, xform_buf[])
STORAGE_BUF(1, read, float2, uv_buf[])
STORAGE_BUF(2, read, float4, attr0_buf[])
STORAGE_BUF(3, read, float4, attr1_buf[])
STORAGE_BUF(4, read, float4, attr2_buf[])
STORAGE_BUF(5, read, float4, attr3_buf[])
PUSH_CONSTANT(int4, u_modes) /* (space_mode [0=World,1=UV,2=Camera], flatten_uv_z, auto_normals, flags) */
VERTEX_OUT(compositor_rasterize_geometry_iface)
FRAGMENT_OUT(0, float4, out_position)
FRAGMENT_OUT(1, float4, out_normal)
FRAGMENT_OUT(2, float, out_alpha)
FRAGMENT_OUT(3, float4, out_attr0)
FRAGMENT_OUT(4, float4, out_attr1)
FRAGMENT_OUT(5, float4, out_attr2)
FRAGMENT_OUT(6, float4, out_attr3)
VERTEX_SOURCE("compositor_rasterize_geometry_vert.glsl")
FRAGMENT_SOURCE("compositor_rasterize_geometry_frag.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

/**
 * Overflow attribute pass (Pass 1+) for Image Process "Rasterize Geometry".
 * Reuses Pass 0's SFLOAT_32_DEPTH texture with GPU_DEPTH_EQUAL + depth_write=false
 * to rasterize unlimited attributes in batches of 4.
 */
GPU_SHADER_CREATE_INFO(compositor_rasterize_geometry_attr_pass)
VERTEX_IN(0, float3, pos)
VERTEX_IN(1, float3, nor)
STORAGE_BUF(0, read, float4, xform_buf[])
STORAGE_BUF(1, read, float2, uv_buf[])
STORAGE_BUF(2, read, float4, attr0_buf[])
STORAGE_BUF(3, read, float4, attr1_buf[])
STORAGE_BUF(4, read, float4, attr2_buf[])
STORAGE_BUF(5, read, float4, attr3_buf[])
PUSH_CONSTANT(int4, u_modes) /* (space_mode, flatten_uv_z, auto_normals, flags) */
VERTEX_OUT(compositor_rasterize_geometry_attr_iface)
FRAGMENT_OUT(0, float4, out_attr0)
FRAGMENT_OUT(1, float4, out_attr1)
FRAGMENT_OUT(2, float4, out_attr2)
FRAGMENT_OUT(3, float4, out_attr3)
VERTEX_SOURCE("compositor_rasterize_geometry_attr_vert.glsl")
FRAGMENT_SOURCE("compositor_rasterize_geometry_attr_frag.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
