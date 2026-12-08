/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_uv_adjacency_infos.hh"

float2 rotate_vec2(float2 v, float angle)
{
  float c = cos(angle);
  float s = sin(angle);
  return float2(v.x * c - v.y * s, v.x * s + v.y * c);
}

/* Exact nearest-texel lookup for discontinuous UV adjacency / mask / angle maps. */
float4 fetch_uv_nearest(sampler2D tx, float2 uv)
{
  int2 sz = textureSize(tx, 0);
  int2 q = clamp(int2(floor(uv * float2(sz))), int2(0), max(sz - int2(1), int2(0)));
  return texelFetch(tx, q, 0);
}

#ifdef COMPOSITOR_UV_ADJACENCY_SAMPLE
COMPUTE_SHADER_CREATE_INFO(compositor_uv_adjacency_sample)

float interleaved_gradient_noise(int2 texel)
{
  float2 p = float2(texel) + 0.5f;
  return fract(52.9829189f * fract(0.06711056f * p.x + 0.00583715f * p.y));
}

void adjacency_sample()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(output_img);
  if (texel.x >= size.x || texel.y >= size.y) {
    return;
  }

  float2 inv_size = 1.0f / float2(max(size, int2(1)));
  float2 base_uv = (float2(texel) + 0.5f) * inv_size;
  float2 center_uv = clamp(base_uv + u_offset, float2(0.0f), float2(1.0f));

  float c_mask = fetch_uv_nearest(mask_tx, center_uv).x;
  float c_seam = fetch_uv_nearest(seam_mask_tx, center_uv).x;
  float2 c_adj = fetch_uv_nearest(adjacency_tx, center_uv).xy;
  float2 resolved_center = (c_mask > 0.5f || c_seam > 0.25f) ? c_adj : center_uv;

  if (u_radius <= 1e-4f || u_samples <= 1) {
    float4 col = texture(image_tx, clamp(resolved_center, float2(0.0f), float2(1.0f)));
    imageStore(output_img, texel, col);
    return;
  }

  /* When evaluating inside a UV seam or boundary gutter, center the filter disk on the
   * resolved surface UV (partner island UV or closest boundary UV) so boundary pixels do not
   * flicker across rasterized triangle edges. */
  bool on_surface = (c_mask > 0.5f || c_seam > 0.25f);
  float2 sample_origin = center_uv;
  if (c_mask <= 0.5f && c_seam > 0.25f) {
    sample_origin = resolved_center;
  }

  float4 accum = texture(image_tx, clamp(resolved_center, float2(0.0f), float2(1.0f)));
  float w_sum = 1.0f;
  int total_taps = clamp(u_samples, 4, 64);
  float2 radius_uv = float2(u_radius) * inv_size;

  /* Vogel / Fibonacci disk with truncated Gaussian importance sampling and per-texel IGN rotation:
   * fills the disk evenly with zero concentric ring banding artifacts. */
  const float golden_angle = 2.399963229728653f;
  const float k_cut = 4.5f;
  const float c_norm = 1.0f - exp(-k_cut);
  float base_angle = (interleaved_gradient_noise(texel) + u_phase) * 6.28318530718f;

  for (int i = 0; i < total_taps; i++) {
    float u = (float(i) + 0.5f) / float(total_taps);
    float r_norm = sqrt(max(-log(max(1.0f - u * c_norm, 1e-6f)) / k_cut, 0.0f));
    float a = float(i) * golden_angle + base_angle;
    float2 delta = float2(cos(a), sin(a)) * (radius_uv * r_norm);
    float2 tap_uv = clamp(sample_origin + delta, float2(0.0f), float2(1.0f));
    float t_mask = fetch_uv_nearest(mask_tx, tap_uv).x;
    float t_seam = fetch_uv_nearest(seam_mask_tx, tap_uv).x;

    if (!on_surface) {
      accum += texture(image_tx, tap_uv);
      w_sum += 1.0f;
      continue;
    }

    if (t_mask > 0.5f) {
      float2 mid_uv = clamp(sample_origin + delta * 0.5f, float2(0.0f), float2(1.0f));
      if (fetch_uv_nearest(mask_tx, mid_uv).x > 0.5f) {
        accum += texture(image_tx, tap_uv);
        w_sum += 1.0f;
        continue;
      }
    }
    else if (t_seam > 0.75f) {
      float2 t_adj = fetch_uv_nearest(adjacency_tx, tap_uv).xy;
      accum += texture(image_tx, clamp(t_adj, float2(0.0f), float2(1.0f)));
      w_sum += 1.0f;
      continue;
    }

    /* Sub-step walk across paired seams when Radius exceeds Padding or when delta spans a UV gap
     * between unrelated islands. */
    float2 cur = sample_origin;
    float2 cur_step = delta * (1.0f / 6.0f);
    bool valid_tap = false;
    bool hit_unpaired = false;
    for (int s = 0; s < 6; s++) {
      float2 next_uv = clamp(cur + cur_step, float2(0.0f), float2(1.0f));
      float n_mask = fetch_uv_nearest(mask_tx, next_uv).x;
      float n_seam = fetch_uv_nearest(seam_mask_tx, next_uv).x;
      if (n_mask > 0.5f) {
        cur = next_uv;
        valid_tap = true;
      }
      else if (n_seam > 0.75f) {
        float2 partner_uv = fetch_uv_nearest(adjacency_tx, next_uv).xy;
        float seam_ang = fetch_uv_nearest(seam_angle_tx, next_uv).x;
        cur = clamp(partner_uv, float2(0.0f), float2(1.0f));
        cur_step = rotate_vec2(cur_step, seam_ang);
        valid_tap = true;
      }
      else if (n_seam > 0.25f) {
        cur = clamp(fetch_uv_nearest(adjacency_tx, next_uv).xy, float2(0.0f), float2(1.0f));
        valid_tap = true;
        hit_unpaired = true;
        break;
      }
      else {
        valid_tap = false;
        break;
      }
    }
    if (valid_tap && !hit_unpaired) {
      accum += texture(image_tx, clamp(cur, float2(0.0f), float2(1.0f)));
      w_sum += 1.0f;
    }
    else if (hit_unpaired) {
      accum += texture(image_tx, cur);
      w_sum += 1.0f;
    }
  }

  imageStore(output_img, texel, accum / max(w_sum, 1e-6f));
}
#endif

#ifdef COMPOSITOR_UV_ADJACENCY_DISTORT
COMPUTE_SHADER_CREATE_INFO(compositor_uv_adjacency_distort)

void adjacency_distort()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(output_img);
  if (texel.x >= size.x || texel.y >= size.y) {
    return;
  }

  float2 inv_size = 1.0f / float2(max(size, int2(1)));
  float2 cur_uv = (float2(texel) + 0.5f) * inv_size;
  int steps = clamp(u_steps, 1, 32);
  float step_scale = u_scale / float(steps);
  float accum_rot = 0.0f;

  for (int s = 0; s < steps; s++) {
    float2 vec = texture(vector_tx, clamp(cur_uv, float2(0.0f), float2(1.0f))).xy;
    float2 dir = rotate_vec2(vec, accum_rot);
    float2 next_uv = clamp(cur_uv + dir * step_scale, float2(0.0f), float2(1.0f));
    float n_mask = fetch_uv_nearest(mask_tx, next_uv).x;
    float n_seam = fetch_uv_nearest(seam_mask_tx, next_uv).x;
    if (n_mask < 0.5f && n_seam > 0.75f) {
      /* Crossed into a paired UV seam gutter: jump to partner UV and rotate tangent frame. */
      float2 partner_uv = fetch_uv_nearest(adjacency_tx, next_uv).xy;
      float seam_ang = fetch_uv_nearest(seam_angle_tx, next_uv).x;
      cur_uv = clamp(partner_uv, float2(0.0f), float2(1.0f));
      accum_rot += seam_ang;
    }
    else if (n_mask < 0.5f && n_seam > 0.25f) {
      /* Unpaired boundary gutter: clamp back onto nearest island edge. */
      cur_uv = clamp(fetch_uv_nearest(adjacency_tx, next_uv).xy, float2(0.0f), float2(1.0f));
    }
    else {
      cur_uv = next_uv;
    }
  }

  float4 col = texture(image_tx, clamp(cur_uv, float2(0.0f), float2(1.0f)));
  imageStore(output_img, texel, col);
}
#endif

#ifdef COMPOSITOR_UV_ADJACENCY_EXTRAPOLATE
COMPUTE_SHADER_CREATE_INFO(compositor_uv_adjacency_extrapolate)

void adjacency_extrapolate()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(output_img);
  if (texel.x >= size.x || texel.y >= size.y) {
    return;
  }

  float2 inv_size = 1.0f / float2(max(size, int2(1)));
  float2 uv = (float2(texel) + 0.5f) * inv_size;
  float inside = fetch_uv_nearest(mask_tx, uv).x;
  if (inside > 0.5f) {
    imageStore(output_img, texel, texture(image_tx, uv));
    return;
  }

  float seam = fetch_uv_nearest(seam_mask_tx, uv).x;
  if (seam > 0.75f || (u_fill_unpaired != 0 && seam > 0.25f)) {
    float2 partner_uv = fetch_uv_nearest(adjacency_tx, uv).xy;
    imageStore(output_img, texel, texture(image_tx, clamp(partner_uv, float2(0.0f), float2(1.0f))));
    return;
  }

  imageStore(output_img, texel, texture(image_tx, uv));
}
#endif

#ifdef COMPOSITOR_UV_ADJACENCY_SPACE_TRANSFORM
COMPUTE_SHADER_CREATE_INFO(compositor_uv_adjacency_space_transform)

void adjacency_space_transform()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(output_img);
  if (texel.x >= size.x || texel.y >= size.y) {
    return;
  }

  float2 inv_size = 1.0f / float2(max(size, int2(1)));
  float2 uv = (float2(texel) + 0.5f) * inv_size;
  float4 v = texture(vector_tx, uv);
  float seam = fetch_uv_nearest(seam_mask_tx, uv).x;
  float seam_ang = fetch_uv_nearest(seam_angle_tx, uv).x;

  float angle = (seam > 0.75f) ? ((u_invert != 0) ? -seam_ang : seam_ang) : 0.0f;
  float2 rot_xy = rotate_vec2(v.xy, angle);
  float3 out_v = float3(rot_xy.x, rot_xy.y, v.z);
  if (u_normalize != 0) {
    float len = length(out_v);
    if (len > 1e-6f) {
      out_v /= len;
    }
  }

  imageStore(output_img, texel, float4(out_v, v.w));
}
#endif
