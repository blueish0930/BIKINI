/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_transform_3d)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, output_size)
PUSH_CONSTANT(float4, inv_col0)
PUSH_CONSTANT(float4, inv_col1)
PUSH_CONSTANT(float4, inv_col2)
PUSH_CONSTANT(float4, inv_col3)
PUSH_CONSTANT(float, focal_length)
PUSH_CONSTANT(int, extend_mode)
PUSH_CONSTANT(int, input_is_single)
SAMPLER(0, sampler2D, source_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, result_img)
COMPUTE_SOURCE("compositor_transform_3d.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
