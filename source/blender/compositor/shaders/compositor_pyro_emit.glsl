/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro_emit_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro_emit)

#include "gpu_shader_compositor_texture_utilities.glsl"

float emit_scalar(float current_val, float src_mask, float scale_val, float amt, int emit_mode)
{
  float weight = max(src_mask * amt, 0.0f);
  if (emit_mode == 1) {
    /* Max */
    return max(current_val, weight * scale_val);
  }
  if (emit_mode == 2) {
    /* Blend */
    return mix(current_val, scale_val, clamp(weight, 0.0f, 1.0f));
  }
  /* Add */
  return current_val + weight * scale_val;
}

float2 emit_vec2(float2 current_vel, float2 src_vel, float src_mask, float scale_val, float amt, int emit_mode)
{
  float weight = max(src_mask * amt, 0.0f);
  float2 inject = src_vel * scale_val;
  if (emit_mode == 1) {
    /* Max by magnitude when source is active */
    float2 scaled = inject * min(weight, 1.0f);
    return (dot(scaled, scaled) > dot(current_vel, current_vel)) ? scaled : current_vel;
  }
  if (emit_mode == 2) {
    /* Blend */
    return mix(current_vel, inject, clamp(weight, 0.0f, 1.0f));
  }
  /* Add */
  return current_vel + inject * weight;
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 d_size = imageSize(density_img);
  int2 t_size = imageSize(temperature_img);
  int2 f_size = imageSize(fuel_img);
  int2 v_size = imageSize(velocity_img);
  int2 max_size = max(max(d_size, t_size), max(f_size, v_size));
  if (any(greaterThanEqual(texel, max_size))) {
    return;
  }

  float src_mask = texture_load(source_tx, texel).x;

  if (all(lessThan(texel, d_size))) {
    float cur_d = texture_load(density_tx, texel).x;
    float out_d = emit_scalar(cur_d, src_mask, density_scale, amount, mode);
    imageStore(density_img, texel, float4(out_d, 0.0f, 0.0f, 1.0f));
  }

  if (all(lessThan(texel, t_size))) {
    float cur_t = texture_load(temperature_tx, texel).x;
    float out_t = emit_scalar(cur_t, src_mask, temperature_scale, amount, mode);
    imageStore(temperature_img, texel, float4(out_t, 0.0f, 0.0f, 1.0f));
  }

  if (all(lessThan(texel, f_size))) {
    float cur_f = texture_load(fuel_tx, texel).x;
    float out_f = emit_scalar(cur_f, src_mask, fuel_scale, amount, mode);
    imageStore(fuel_img, texel, float4(out_f, 0.0f, 0.0f, 1.0f));
  }

  if (all(lessThan(texel, v_size))) {
    float2 cur_v = texture_load(velocity_tx, texel).xy;
    float2 src_v = texture_load(source_velocity_tx, texel).xy;
    float2 out_v = emit_vec2(cur_v, src_v, src_mask, velocity_scale, amount, mode);
    imageStore(velocity_img, texel, float4(out_v, 0.0f, 1.0f));
  }
}
