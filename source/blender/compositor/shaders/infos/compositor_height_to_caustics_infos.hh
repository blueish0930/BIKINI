/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_height_to_caustics)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, domain_size)
PUSH_CONSTANT(float3, light_dir)
PUSH_CONSTANT(float, height_scale)
PUSH_CONSTANT(float, depth)
PUSH_CONSTANT(float, ior)
PUSH_CONSTANT(float, intensity)
PUSH_CONSTANT(float, dispersion)
SAMPLER(0, sampler2D, height_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, output_img)
COMPUTE_SOURCE("compositor_height_to_caustics.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
