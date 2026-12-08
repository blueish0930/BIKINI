/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_lattice_deform)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, output_size)
PUSH_CONSTANT(float2, off_bl)
PUSH_CONSTANT(float2, off_br)
PUSH_CONSTANT(float2, off_tl)
PUSH_CONSTANT(float2, off_tr)
PUSH_CONSTANT(float2, off_b)
PUSH_CONSTANT(float2, off_t)
PUSH_CONSTANT(float2, off_l)
PUSH_CONSTANT(float2, off_r)
PUSH_CONSTANT(float2, off_c)
PUSH_CONSTANT(int, mode_3x3)
PUSH_CONSTANT(int, extend_mode)
PUSH_CONSTANT(int, input_is_single)
SAMPLER(0, sampler2D, source_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, result_img)
COMPUTE_SOURCE("compositor_lattice_deform.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
