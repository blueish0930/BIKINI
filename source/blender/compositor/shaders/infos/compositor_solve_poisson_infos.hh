/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_solve_poisson)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, domain_size)
PUSH_CONSTANT(int2, aux_size)
PUSH_CONSTANT(int, pass_mode)
PUSH_CONSTANT(int, rb_phase)
PUSH_CONSTANT(float, omega)
PUSH_CONSTANT(float, h2)
SAMPLER(0, sampler2D, u_tx)
SAMPLER(1, sampler2D, rhs_tx)
SAMPLER(2, sampler2D, bval_tx)
SAMPLER(3, sampler2D, bmask_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, output_img)
COMPUTE_SOURCE("compositor_solve_poisson.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
