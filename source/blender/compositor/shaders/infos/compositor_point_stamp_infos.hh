/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_INTERFACE_INFO(compositor_point_stamp_iface)
SMOOTH(float2, v_uv)
FLAT(float4, v_tint)
FLAT(float, v_alpha)
FLAT(int, v_stamp_slot)
FLAT(float4, v_attr0)
FLAT(float4, v_attr1)
FLAT(float4, v_attr2)
FLAT(float4, v_attr3)
GPU_SHADER_INTERFACE_END()

/**
 * Full-GPU instanced quad rasterizer for Image Process "Point Stamp".
 * Procedural 6-vertex quad per instance; reads point transforms & per-pass attributes from SSBOs,
 * optionally samples 2D modifier textures in VS, samples up to 8 stamp textures per batch in FS,
 * and writes premultiplied Color + up to 4 attribute MRTs using hardware alpha blending.
 */
GPU_SHADER_CREATE_INFO(compositor_point_stamp)
STORAGE_BUF(0, read, float4, point_data_buf[])
STORAGE_BUF(1, read, float4, point_attr_buf[])
SAMPLER(0, sampler2D, stamp_tx0)
SAMPLER(1, sampler2D, stamp_tx1)
SAMPLER(2, sampler2D, stamp_tx2)
SAMPLER(3, sampler2D, stamp_tx3)
SAMPLER(4, sampler2D, stamp_tx4)
SAMPLER(5, sampler2D, stamp_tx5)
SAMPLER(6, sampler2D, stamp_tx6)
SAMPLER(7, sampler2D, stamp_tx7)
SAMPLER(8, sampler2D, size_tx)
SAMPLER(9, sampler2D, rotation_tx)
SAMPLER(10, sampler2D, scale_tx)
SAMPLER(11, sampler2D, index_tx)
SAMPLER(12, sampler2D, tint_tx)
SAMPLER(13, sampler2D, alpha_tx)
PUSH_CONSTANT(int2, u_res)
PUSH_CONSTANT(float4, u_size_alpha_cam) /* (size, alpha, cam_dist, 0) */
PUSH_CONSTANT(float4, u_rot)            /* quaternion (x, y, z, w) */
PUSH_CONSTANT(float4, u_scale)          /* (scale.x, scale.y, scale.z, 0) */
PUSH_CONSTANT(float4, u_tint)           /* (r, g, b, a) */
PUSH_CONSTANT(int4, u_modes)            /* (base_id, tex_flags, 0, 0) */
PUSH_CONSTANT(int4, u_stamp_info)       /* (stamp_count, batch_offset, float_mask, attr_alpha_mask) */
PUSH_CONSTANT(int, u_instance_offset)
VERTEX_OUT(compositor_point_stamp_iface)
FRAGMENT_OUT(0, float4, out_color)
FRAGMENT_OUT(1, float4, out_attr0)
FRAGMENT_OUT(2, float4, out_attr1)
FRAGMENT_OUT(3, float4, out_attr2)
FRAGMENT_OUT(4, float4, out_attr3)
VERTEX_SOURCE("compositor_point_stamp_vert.glsl")
FRAGMENT_SOURCE("compositor_point_stamp_frag.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

/* Unpremultiply + extract typed attribute maps from premultiplied RGBA MRT textures on GPU. */
GPU_SHADER_CREATE_INFO(compositor_point_stamp_extract_shared)
LOCAL_GROUP_SIZE(16, 16)
SAMPLER(0, sampler2D, input_tx)
COMPUTE_SOURCE("compositor_point_stamp_extract.glsl")
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_point_stamp_extract_float)
ADDITIONAL_INFO(compositor_point_stamp_extract_shared)
IMAGE(0, SFLOAT_16, write, image2D, output_img)
COMPUTE_FUNCTION("extract_float")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_point_stamp_extract_float2)
ADDITIONAL_INFO(compositor_point_stamp_extract_shared)
IMAGE(0, SFLOAT_16_16, write, image2D, output_img)
COMPUTE_FUNCTION("extract_float2")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_point_stamp_extract_float3)
ADDITIONAL_INFO(compositor_point_stamp_extract_shared)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, output_img)
COMPUTE_FUNCTION("extract_float3")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_point_stamp_extract_float4)
ADDITIONAL_INFO(compositor_point_stamp_extract_shared)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, output_img)
COMPUTE_FUNCTION("extract_float4")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_point_stamp_extract_alpha)
ADDITIONAL_INFO(compositor_point_stamp_extract_shared)
IMAGE(0, SFLOAT_16, write, image2D, output_img)
COMPUTE_FUNCTION("extract_alpha")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_point_stamp_extract_int)
ADDITIONAL_INFO(compositor_point_stamp_extract_shared)
IMAGE(0, SINT_16, write, iimage2D, output_img)
COMPUTE_FUNCTION("extract_int")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
