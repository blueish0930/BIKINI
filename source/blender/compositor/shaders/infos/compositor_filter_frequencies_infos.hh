/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_filter_frequencies_pack)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, src_size)
PUSH_CONSTANT(int2, fft_size)
PUSH_CONSTANT(int, channel_pair)
PUSH_CONSTANT(int, input_is_single)
SAMPLER(0, sampler2D, source_tx)
IMAGE(0, SFLOAT_32_32_32_32, write, image2D, fft_out_img)
COMPUTE_SOURCE("compositor_filter_frequencies_pack.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_filter_frequencies_butterfly)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, fft_size)
PUSH_CONSTANT(int, stage_idx)
PUSH_CONSTANT(int, axis_y)
PUSH_CONSTANT(float, fft_sign)
SAMPLER(0, sampler2D, fft_in_tx)
IMAGE(0, SFLOAT_32_32_32_32, write, image2D, fft_out_img)
COMPUTE_SOURCE("compositor_filter_frequencies_butterfly.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_filter_frequencies_mask)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, fft_size)
PUSH_CONSTANT(int, filter_mode)
PUSH_CONSTANT(float, cutoff_low)
PUSH_CONSTANT(float, cutoff_high)
PUSH_CONSTANT(float, rolloff)
SAMPLER(0, sampler2D, fft_in_tx)
IMAGE(0, SFLOAT_32_32_32_32, write, image2D, fft_out_img)
COMPUTE_SOURCE("compositor_filter_frequencies_mask.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_filter_frequencies_unpack)
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, src_size)
PUSH_CONSTANT(float, inv_norm)
PUSH_CONSTANT(int, input_is_single)
SAMPLER(0, sampler2D, rg_tx)
SAMPLER(1, sampler2D, ba_tx)
SAMPLER(2, sampler2D, source_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, result_img)
COMPUTE_SOURCE("compositor_filter_frequencies_unpack.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
