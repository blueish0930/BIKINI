/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_prefix_sum)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, domain_size)
PUSH_CONSTANT(int, pass_mode)
PUSH_CONSTANT(int, stride)
PUSH_CONSTANT(int, scan_mode)
SAMPLER(0, sampler2D, src_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, output_img)
COMPUTE_SOURCE("compositor_prefix_sum.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
