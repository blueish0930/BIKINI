/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_pyro_emit)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int, mode)
PUSH_CONSTANT(float, amount)
PUSH_CONSTANT(float, density_scale)
PUSH_CONSTANT(float, temperature_scale)
PUSH_CONSTANT(float, fuel_scale)
PUSH_CONSTANT(float, velocity_scale)
SAMPLER(0, sampler2D, density_tx)
SAMPLER(1, sampler2D, temperature_tx)
SAMPLER(2, sampler2D, fuel_tx)
SAMPLER(3, sampler2D, velocity_tx)
SAMPLER(4, sampler2D, source_tx)
SAMPLER(5, sampler2D, source_velocity_tx)
IMAGE(0, SFLOAT_16, write, image2D, density_img)
IMAGE(1, SFLOAT_16, write, image2D, temperature_img)
IMAGE(2, SFLOAT_16, write, image2D, fuel_img)
IMAGE(3, SFLOAT_16_16, write, image2D, velocity_img)
COMPUTE_SOURCE("compositor_pyro_emit.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
