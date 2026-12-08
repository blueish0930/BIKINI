/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_ocean_spectrum)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int, model)
PUSH_CONSTANT(float, patch_size)
PUSH_CONSTANT(float, wind_speed)
PUSH_CONSTANT(float, wind_direction)
PUSH_CONSTANT(float, chop)
PUSH_CONSTANT(float, depth)
PUSH_CONSTANT(int, seed)
PUSH_CONSTANT(float, time_val)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, spectrum_img)
COMPUTE_SOURCE("compositor_ocean_spectrum.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
