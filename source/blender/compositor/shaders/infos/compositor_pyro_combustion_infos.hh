/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_pyro_combustion)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(float, ignition_temp)
PUSH_CONSTANT(float, burn_rate)
PUSH_CONSTANT(float, smoke_emit)
PUSH_CONSTANT(float, heat_emit)
PUSH_CONSTANT(float, expansion)
PUSH_CONSTANT(float, timestep)
SAMPLER(0, sampler2D, density_tx)
SAMPLER(1, sampler2D, temperature_tx)
SAMPLER(2, sampler2D, fuel_tx)
IMAGE(0, SFLOAT_16, write, image2D, density_img)
IMAGE(1, SFLOAT_16, write, image2D, temperature_img)
IMAGE(2, SFLOAT_16, write, image2D, fuel_img)
IMAGE(3, SFLOAT_16, write, image2D, flame_img)
IMAGE(4, SFLOAT_16, write, image2D, divergence_img)
COMPUTE_SOURCE("compositor_pyro_combustion.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
