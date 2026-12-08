/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_uv_adjacency_sample)
DEFINE("COMPOSITOR_UV_ADJACENCY_SAMPLE")
LOCAL_GROUP_SIZE(16, 16)
SAMPLER(0, sampler2D, image_tx)
SAMPLER(1, sampler2D, adjacency_tx)
SAMPLER(2, sampler2D, mask_tx)
SAMPLER(3, sampler2D, seam_mask_tx)
SAMPLER(4, sampler2D, seam_angle_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, output_img)
PUSH_CONSTANT(float2, u_offset)
PUSH_CONSTANT(float, u_radius)
PUSH_CONSTANT(int, u_samples)
PUSH_CONSTANT(float, u_phase)
COMPUTE_SOURCE("compositor_uv_adjacency.glsl")
COMPUTE_FUNCTION("adjacency_sample")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_uv_adjacency_distort)
DEFINE("COMPOSITOR_UV_ADJACENCY_DISTORT")
LOCAL_GROUP_SIZE(16, 16)
SAMPLER(0, sampler2D, image_tx)
SAMPLER(1, sampler2D, adjacency_tx)
SAMPLER(2, sampler2D, vector_tx)
SAMPLER(3, sampler2D, mask_tx)
SAMPLER(4, sampler2D, seam_mask_tx)
SAMPLER(5, sampler2D, seam_angle_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, output_img)
PUSH_CONSTANT(float, u_scale)
PUSH_CONSTANT(int, u_steps)
COMPUTE_SOURCE("compositor_uv_adjacency.glsl")
COMPUTE_FUNCTION("adjacency_distort")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_uv_adjacency_extrapolate)
DEFINE("COMPOSITOR_UV_ADJACENCY_EXTRAPOLATE")
LOCAL_GROUP_SIZE(16, 16)
SAMPLER(0, sampler2D, image_tx)
SAMPLER(1, sampler2D, adjacency_tx)
SAMPLER(2, sampler2D, mask_tx)
SAMPLER(3, sampler2D, seam_mask_tx)
SAMPLER(4, sampler2D, seam_angle_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, output_img)
PUSH_CONSTANT(int, u_fill_unpaired)
COMPUTE_SOURCE("compositor_uv_adjacency.glsl")
COMPUTE_FUNCTION("adjacency_extrapolate")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_uv_adjacency_space_transform)
DEFINE("COMPOSITOR_UV_ADJACENCY_SPACE_TRANSFORM")
LOCAL_GROUP_SIZE(16, 16)
SAMPLER(0, sampler2D, vector_tx)
SAMPLER(1, sampler2D, seam_mask_tx)
SAMPLER(2, sampler2D, seam_angle_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, output_img)
PUSH_CONSTANT(int, u_invert)
PUSH_CONSTANT(int, u_normalize)
COMPUTE_SOURCE("compositor_uv_adjacency.glsl")
COMPUTE_FUNCTION("adjacency_space_transform")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
