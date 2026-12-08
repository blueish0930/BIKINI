/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_pyro_advect)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(float, timestep)
PUSH_CONSTANT(float, dissipation)
PUSH_CONSTANT(int, boundary_mode)
SAMPLER(0, sampler2D, field_tx)
SAMPLER(1, sampler2D, velocity_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, output_img)
COMPUTE_SOURCE("compositor_pyro_advect.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_pyro_advect_maccormack)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(float, timestep)
PUSH_CONSTANT(float, dissipation)
PUSH_CONSTANT(int, boundary_mode)
SAMPLER(0, sampler2D, field_tx)
SAMPLER(1, sampler2D, phi_hat_tx)
SAMPLER(2, sampler2D, phi_hat_back_tx)
SAMPLER(3, sampler2D, velocity_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, output_img)
COMPUTE_SOURCE("compositor_pyro_advect_maccormack.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
