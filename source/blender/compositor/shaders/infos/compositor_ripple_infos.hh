/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_ripple)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(float, wave_speed)
PUSH_CONSTANT(float, damping)
PUSH_CONSTANT(float, timestep)
PUSH_CONSTANT(float, source_weight)
PUSH_CONSTANT(int, use_adjacency)
PUSH_CONSTANT(int, extrapolate_only)
SAMPLER(0, sampler2D, height_tx)
SAMPLER(1, sampler2D, velocity_tx)
SAMPLER(2, sampler2D, source_tx)
SAMPLER(3, sampler2D, obstacle_tx)
SAMPLER(4, sampler2D, adjacency_tx)
SAMPLER(5, sampler2D, mask_tx)
SAMPLER(6, sampler2D, seam_mask_tx)
IMAGE(0, SFLOAT_16, write, image2D, height_img)
IMAGE(1, SFLOAT_16, write, image2D, velocity_img)
COMPUTE_SOURCE("compositor_ripple.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
