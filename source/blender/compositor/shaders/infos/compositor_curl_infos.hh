/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "gpu_shader_compat.hh"
#endif

#include "gpu_shader_create_info.hh"

GPU_SHADER_CREATE_INFO(compositor_curl)
DEFINE("COMPOSITOR_CURL_VECTOR")
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, output_size)
PUSH_CONSTANT(int, curl_mode)
PUSH_CONSTANT(float, scale_val)
SAMPLER(0, sampler2D, field_tx)
IMAGE(0, SFLOAT_16_16_16_16, write, image2D, result_img)
COMPUTE_SOURCE("compositor_curl.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()

GPU_SHADER_CREATE_INFO(compositor_curl_scalar)
DEFINE("COMPOSITOR_CURL_SCALAR")
LOCAL_GROUP_SIZE(16, 16)
PUSH_CONSTANT(int2, output_size)
PUSH_CONSTANT(int, curl_mode)
PUSH_CONSTANT(float, scale_val)
SAMPLER(0, sampler2D, field_tx)
IMAGE(0, SFLOAT_16, write, image2D, result_img)
COMPUTE_SOURCE("compositor_curl.glsl")
DO_STATIC_COMPILATION()
GPU_SHADER_CREATE_END()
