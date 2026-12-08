/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_curvature)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, domain_size)
PUSH_CONSTANT(int, method)
PUSH_CONSTANT(int, write_mask)
PUSH_CONSTANT(float, scale)
PUSH_CONSTANT(float, radius)
SAMPLER(0, sampler2D, height_tx)
IMAGE(0, SFLOAT_16, write, image2D, curvature_img)
IMAGE(1, SFLOAT_16, write, image2D, convexity_img)
IMAGE(2, SFLOAT_16, write, image2D, concavity_img)
COMPUTE_SOURCE("compositor_curvature.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
