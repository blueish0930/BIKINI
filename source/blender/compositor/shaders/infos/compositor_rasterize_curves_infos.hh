/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_INTERFACE_INFO(compositor_rasterize_curves_iface)
SMOOTH(float4, v_ribbon) /* (along_px, perp_px, seg_len_px, half_w_px) */
SMOOTH(float2, v_uv)
SMOOTH(float, v_depth_eye)
FLAT(float4, v_cap_flags) /* (round_start, round_end, miter_start_tan, miter_end_tan) */
SMOOTH(float4, v_attr0)
SMOOTH(float4, v_attr1)
SMOOTH(float4, v_attr2)
SMOOTH(float4, v_attr3)
GPU_SHADER_INTERFACE_END()

/**
 * Full-GPU ribbon rasterizer for Image Process "Rasterize Curves".
 * Reads curve segments from SSBO (5 float4/seg) + dynamic attributes from SSBO (8 float4/seg),
 * expands screen-space ribbons with Round/Sharp joints and Flat/Round endpoints in VS,
 * and computes analytical AA coverage + MRT outputs (Alpha, UV, Depth, Attr0..3) in FS.
 */
GPU_SHADER_CREATE_INFO(compositor_rasterize_curves)
STORAGE_BUF(0, read, float4, curve_seg_buf[])
STORAGE_BUF(1, read, float4, curve_attr_buf[])
PUSH_CONSTANT(float4x4, u_view_proj)
PUSH_CONSTANT(float4, u_view_row2)
PUSH_CONSTANT(float4, u_params) /* (res.x, res.y, max_joint_scale, proj_scale_y) */
PUSH_CONSTANT(int4, u_modes)    /* (joint_mode, endpoint_mode, is_ortho, pass_index) */
VERTEX_OUT(compositor_rasterize_curves_iface)
FRAGMENT_OUT(0, float4, out_alpha)
FRAGMENT_OUT(1, float4, out_uv)
FRAGMENT_OUT(2, float4, out_depth)
FRAGMENT_OUT(3, float4, out_attr0)
FRAGMENT_OUT(4, float4, out_attr1)
FRAGMENT_OUT(5, float4, out_attr2)
FRAGMENT_OUT(6, float4, out_attr3)
VERTEX_SOURCE("compositor_rasterize_curves_vert.glsl")
FRAGMENT_SOURCE("compositor_rasterize_curves_frag.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
