/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_pyro_buoyancy)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(float, buoyancy)
PUSH_CONSTANT(float, gravity)
PUSH_CONSTANT(float, ambient_temp)
PUSH_CONSTANT(float2, direction)
PUSH_CONSTANT(float, timestep)
SAMPLER(0, sampler2D, velocity_tx)
SAMPLER(1, sampler2D, temperature_tx)
SAMPLER(2, sampler2D, density_tx)
IMAGE(0, SFLOAT_16_16, write, image2D, velocity_img)
COMPUTE_SOURCE("compositor_pyro_buoyancy.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
