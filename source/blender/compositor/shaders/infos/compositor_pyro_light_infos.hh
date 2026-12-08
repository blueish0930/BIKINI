/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_pyro_light)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(float2, light_direction)
PUSH_CONSTANT(float4, smoke_color)
PUSH_CONSTANT(float, shadow_density)
PUSH_CONSTANT(float, flame_intensity)
PUSH_CONSTANT(float, scatter_glow)
PUSH_CONSTANT(float, ao_strength)
PUSH_CONSTANT(int, steps)
SAMPLER(0, sampler2D, density_tx)
SAMPLER(1, sampler2D, temperature_tx)
SAMPLER(2, sampler2D, flame_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, color_img)
IMAGE(1, SFLOAT_16, write, image2D, alpha_img)
COMPUTE_SOURCE("compositor_pyro_light.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
