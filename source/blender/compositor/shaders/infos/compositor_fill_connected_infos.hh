/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_fill_connected)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, domain_size)
PUSH_CONSTANT(int, pass_mode)
PUSH_CONSTANT(int, connectivity_8)
PUSH_CONSTANT(int, write_mask)
PUSH_CONSTANT(float, tolerance)
PUSH_CONSTANT(float4, fill_color)
SAMPLER(0, sampler2D, image_tx)
SAMPLER(1, sampler2D, state_tx)
SAMPLER(2, sampler2D, seed_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, color_out_img)
IMAGE(1, SFLOAT_16, write, image2D, mask_out_img)
COMPUTE_SOURCE("compositor_fill_connected.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
