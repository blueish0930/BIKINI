/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_polar_coordinates)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, output_size)
PUSH_CONSTANT(float2, center_uv)
PUSH_CONSTANT(float, angle_offset)
PUSH_CONSTANT(float, radial_scale)
PUSH_CONSTANT(int, polar_mode)
PUSH_CONSTANT(int, extend_mode)
PUSH_CONSTANT(int, input_is_single)
PUSH_CONSTANT(int, write_result)
PUSH_CONSTANT(int, write_uv)
SAMPLER(0, sampler2D, source_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, result_img)
IMAGE(1, SFLOAT_16_16_16_16, write, image2D, uv_img)
COMPUTE_SOURCE("compositor_polar_coordinates.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
