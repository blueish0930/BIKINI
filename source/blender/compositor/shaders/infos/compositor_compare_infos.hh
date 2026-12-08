/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_compare)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, output_size)
PUSH_CONSTANT(int, compare_mode)
PUSH_CONSTANT(float, position)
PUSH_CONSTANT(float, angle_rad)
PUSH_CONSTANT(float, factor)
SAMPLER(0, sampler2D, image_a_tx)
SAMPLER(1, sampler2D, image_b_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, result_img)
COMPUTE_SOURCE("compositor_compare.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
