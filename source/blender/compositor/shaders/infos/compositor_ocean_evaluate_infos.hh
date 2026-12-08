/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_ocean_evaluate_prep)
LOCAL_GROUP_SIZE(16, 16)
SAMPLER(0, sampler2D, spectrum_tx)
IMAGE(0, SFLOAT_32_32_32_32, write, image2D, dx_spec_img)
IMAGE(1, SFLOAT_32_32_32_32, write, image2D, dy_spec_img)
COMPUTE_SOURCE("compositor_ocean_evaluate_prep.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_ocean_evaluate)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(float, choppiness)
PUSH_CONSTANT(float, height_scale)
PUSH_CONSTANT(float, foam_threshold)
SAMPLER(0, sampler2D, height_spatial_tx)
SAMPLER(1, sampler2D, dx_spatial_tx)
SAMPLER(2, sampler2D, dy_spatial_tx)
IMAGE(0, SFLOAT_16, write, image2D, height_img)
IMAGE(1, SFLOAT_16_16_16_16, write, image2D, displacement_img)
IMAGE(2, SFLOAT_16_16_16_16, write, image2D, normal_img)
IMAGE(3, SFLOAT_16, write, image2D, foam_img)
COMPUTE_SOURCE("compositor_ocean_evaluate.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
