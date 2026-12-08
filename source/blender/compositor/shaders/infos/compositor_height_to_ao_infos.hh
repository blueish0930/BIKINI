/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_height_to_ao)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, domain_size)
PUSH_CONSTANT(float, height_scale)
PUSH_CONSTANT(float, radius)
PUSH_CONSTANT(int, directions)
PUSH_CONSTANT(int, steps)
PUSH_CONSTANT(float, bias)
SAMPLER(0, sampler2D, height_tx)
IMAGE(0, SFLOAT_16, write, image2D, output_img)
COMPUTE_SOURCE("compositor_height_to_ao.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
