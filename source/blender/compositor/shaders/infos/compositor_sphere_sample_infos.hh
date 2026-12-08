/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_sphere_sample)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, output_size)
PUSH_CONSTANT(float4, rot_col0)
PUSH_CONSTANT(float4, rot_col1)
PUSH_CONSTANT(float4, rot_col2)
PUSH_CONSTANT(int, projection_mode)
PUSH_CONSTANT(int, dir_is_single)
PUSH_CONSTANT(int, input_is_single)
SAMPLER(0, sampler2D, env_tx)
SAMPLER(1, sampler2D, dir_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, result_img)
COMPUTE_SOURCE("compositor_sphere_sample.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
