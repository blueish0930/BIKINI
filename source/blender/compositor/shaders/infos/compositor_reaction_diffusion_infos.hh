/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_reaction_diffusion)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(float, diffusion_a)
PUSH_CONSTANT(float, diffusion_b)
PUSH_CONSTANT(float, timestep)
PUSH_CONSTANT(int, use_adjacency)
PUSH_CONSTANT(int, extrapolate_only)
SAMPLER(0, sampler2D, state_tx)
SAMPLER(1, sampler2D, feed_tx)
SAMPLER(2, sampler2D, kill_tx)
SAMPLER(3, sampler2D, adjacency_tx)
SAMPLER(4, sampler2D, mask_tx)
SAMPLER(5, sampler2D, seam_mask_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, state_img)
COMPUTE_SOURCE("compositor_reaction_diffusion.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_reaction_diffusion_split)
LOCAL_GROUP_SIZE(16, 16)
SAMPLER(0, sampler2D, state_tx)
IMAGE(0, SFLOAT_16, write, image2D, a_img)
IMAGE(1, SFLOAT_16, write, image2D, b_img)
COMPUTE_SOURCE("compositor_reaction_diffusion_split.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
