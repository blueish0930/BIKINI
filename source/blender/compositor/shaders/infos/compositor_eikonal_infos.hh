/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_eikonal)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, domain_size)
PUSH_CONSTANT(int, pass_mode)
SAMPLER(0, sampler2D, dist_tx)
SAMPLER(1, sampler2D, source_tx)
SAMPLER(2, sampler2D, speed_tx)
IMAGE(0, SFLOAT_16, write, image2D, output_img)
COMPUTE_SOURCE("compositor_eikonal.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
