/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_pyro_project_div)
LOCAL_GROUP_SIZE(16, 16)
SAMPLER(0, sampler2D, velocity_tx)
SAMPLER(1, sampler2D, extra_div_tx)
SAMPLER(2, sampler2D, collision_tx)
IMAGE(0, SFLOAT_16, write, image2D, rhs_img)
COMPUTE_SOURCE("compositor_pyro_project_div.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_pyro_project_jacobi)
LOCAL_GROUP_SIZE(16, 16)
SAMPLER(0, sampler2D, pressure_tx)
SAMPLER(1, sampler2D, rhs_tx)
SAMPLER(2, sampler2D, collision_tx)
IMAGE(0, SFLOAT_16, write, image2D, pressure_img)
COMPUTE_SOURCE("compositor_pyro_project_jacobi.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_pyro_project_grad)
LOCAL_GROUP_SIZE(16, 16)
SAMPLER(0, sampler2D, velocity_tx)
SAMPLER(1, sampler2D, pressure_tx)
SAMPLER(2, sampler2D, collision_tx)
IMAGE(0, SFLOAT_16_16, write, image2D, velocity_img)
COMPUTE_SOURCE("compositor_pyro_project_grad.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
