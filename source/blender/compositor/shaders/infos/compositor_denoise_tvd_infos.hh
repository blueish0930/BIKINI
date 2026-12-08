/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_denoise_tvd_primal)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, output_size)
PUSH_CONSTANT(float, lambda_weight)
SAMPLER(0, sampler2D, source_tx)
SAMPLER(1, sampler2D, dual_rg_tx)
SAMPLER(2, sampler2D, dual_b_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, primal_img)
COMPUTE_SOURCE("compositor_denoise_tvd_primal.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_denoise_tvd_dual)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, output_size)
PUSH_CONSTANT(float, step_ratio)
SAMPLER(0, sampler2D, primal_tx)
SAMPLER(1, sampler2D, dual_rg_tx)
SAMPLER(2, sampler2D, dual_b_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, dual_rg_out)
IMAGE(1, SFLOAT_16_16_16_16, write, image2D, dual_b_out)
COMPUTE_SOURCE("compositor_denoise_tvd_dual.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
