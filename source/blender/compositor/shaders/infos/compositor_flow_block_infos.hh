/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_flow_block)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int, boundary_mode)
SAMPLER(0, sampler2D, velocity_tx)
SAMPLER(1, sampler2D, collision_tx)
SAMPLER(2, sampler2D, collision_vel_tx)
IMAGE(0, SFLOAT_16_16, write, image2D, velocity_img)
COMPUTE_SOURCE("compositor_flow_block.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
