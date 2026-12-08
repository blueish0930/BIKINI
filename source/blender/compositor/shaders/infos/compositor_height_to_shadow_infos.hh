/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_height_to_shadow)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, domain_size)
PUSH_CONSTANT(float2, ray_dir)
PUSH_CONSTANT(float, tan_elev)
PUSH_CONSTANT(float, height_scale)
PUSH_CONSTANT(float, max_distance)
PUSH_CONSTANT(float, softness)
PUSH_CONSTANT(int, steps)
SAMPLER(0, sampler2D, height_tx)
IMAGE(0, SFLOAT_16, write, image2D, output_img)
COMPUTE_SOURCE("compositor_height_to_shadow.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
