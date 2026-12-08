/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_pyro_dissipate)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(float, rate)
PUSH_CONSTANT(float, min_value)
PUSH_CONSTANT(float, timestep)
SAMPLER(0, sampler2D, field_tx)
SAMPLER(1, sampler2D, mask_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, output_img)
COMPUTE_SOURCE("compositor_pyro_dissipate.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
