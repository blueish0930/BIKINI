/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_ripple_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_ripple)

#include "gpu_shader_compositor_texture_utilities.glsl"

float4 fetch_uv_nearest_rip(sampler2D tx, float2 uv)
{
  int2 sz = texture_size(tx);
  int2 q = clamp(int2(floor(clamp(uv, float2(0.0f), float2(1.0f)) * float2(sz))),
                 int2(0),
                 max(sz - int2(1), int2(0)));
  return texture_load(tx, q);
}

float sample_masked_scalar_rip(sampler2D val_tx, sampler2D msk_tx, float2 uv, float fallback_v)
{
  int2 sz = texture_size(val_tx);
  int2 msz = texture_size(msk_tx);
  if (sz.x < 1 || sz.y < 1) {
    return fallback_v;
  }
  float2 cuv = clamp(uv, float2(0.0f), float2(1.0f));
  float2 pos = clamp(cuv * float2(sz) - 0.5f, float2(0.0f), float2(max(sz - int2(1), int2(0))));
  int2 i0 = int2(floor(pos));
  int2 i1 = min(i0 + int2(1), max(sz - int2(1), int2(0)));
  float2 f = pos - float2(i0);

  float wx0 = 1.0f - f.x;
  float wx1 = f.x;
  float wy0 = 1.0f - f.y;
  float wy1 = f.y;

  float sum_v = 0.0f;
  float sum_w = 0.0f;
  int2 taps[4] = {i0, int2(i1.x, i0.y), int2(i0.x, i1.y), i1};
  float wts[4] = {wx0 * wy0, wx1 * wy0, wx0 * wy1, wx1 * wy1};
  for (int k = 0; k < 4; k++) {
    int2 t = taps[k];
    float2 tuv = (float2(t) + 0.5f) / float2(sz);
    int2 mt = clamp(int2(floor(tuv * float2(msz))), int2(0), max(msz - int2(1), int2(0)));
    if (texture_load(msk_tx, mt).x > 0.5f) {
      sum_v += texture_load(val_tx, t).x * wts[k];
      sum_w += wts[k];
    }
  }
  return (sum_w > 1e-5f) ? (sum_v / sum_w) : fallback_v;
}

float tap_adj_height(int2 p, int2 size, float hC)
{
  if (p.x < 0 || p.x >= size.x || p.y < 0 || p.y >= size.y) {
    return hC;
  }
  float2 n_uv = (float2(p) + 0.5f) / float2(max(size, int2(1)));
  if (fetch_uv_nearest_rip(mask_tx, n_uv).x > 0.5f) {
    return (texture_load(obstacle_tx, p).x > 0.5f) ? hC : texture_load(height_tx, p).x;
  }
  if (fetch_uv_nearest_rip(seam_mask_tx, n_uv).x > 0.75f) {
    float2 partner_uv = clamp(fetch_uv_nearest_rip(adjacency_tx, n_uv).xy, float2(0.0f), float2(1.0f));
    if (sample_masked_scalar_rip(obstacle_tx, mask_tx, partner_uv, 0.0f) > 0.5f) {
      return hC;
    }
    return sample_masked_scalar_rip(height_tx, mask_tx, partner_uv, hC);
  }
  return hC;
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(height_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float hC = texture_load(height_tx, texel).x;
  float vC = texture_load(velocity_tx, texel).x;

  if (use_adjacency != 0) {
    float2 uv = (float2(texel) + 0.5f) / float2(max(size, int2(1)));
    float c_mask = fetch_uv_nearest_rip(mask_tx, uv).x;
    float c_seam = fetch_uv_nearest_rip(seam_mask_tx, uv).x;
    if (extrapolate_only != 0) {
      if (c_mask <= 0.5f && c_seam > 0.25f) {
        float2 partner_uv = clamp(fetch_uv_nearest_rip(adjacency_tx, uv).xy, float2(0.0f), float2(1.0f));
        float eh = sample_masked_scalar_rip(height_tx, mask_tx, partner_uv, 0.0f);
        float ev = sample_masked_scalar_rip(velocity_tx, mask_tx, partner_uv, 0.0f);
        imageStore(height_img, texel, float4(eh, 0.0f, 0.0f, 1.0f));
        imageStore(velocity_img, texel, float4(ev, 0.0f, 0.0f, 1.0f));
      }
      else {
        imageStore(height_img, texel, float4(hC, 0.0f, 0.0f, 1.0f));
        imageStore(velocity_img, texel, float4(vC, 0.0f, 0.0f, 1.0f));
      }
      return;
    }
    if (c_mask <= 0.5f) {
      imageStore(height_img, texel, float4(0.0f));
      imageStore(velocity_img, texel, float4(0.0f));
      return;
    }
  }

  float obs = texture_load(obstacle_tx, texel).x;
  if (obs > 0.5f) {
    imageStore(height_img, texel, float4(0.0f));
    imageStore(velocity_img, texel, float4(0.0f));
    return;
  }

  float hL, hR, hB, hT;
  if (use_adjacency != 0) {
    hL = tap_adj_height(texel + int2(-1, 0), size, hC);
    hR = tap_adj_height(texel + int2(1, 0), size, hC);
    hB = tap_adj_height(texel + int2(0, -1), size, hC);
    hT = tap_adj_height(texel + int2(0, 1), size, hC);
  }
  else {
    int2 tL = int2(max(texel.x - 1, 0), texel.y);
    int2 tR = int2(min(texel.x + 1, size.x - 1), texel.y);
    int2 tB = int2(texel.x, max(texel.y - 1, 0));
    int2 tT = int2(texel.x, min(texel.y + 1, size.y - 1));

    /* Reflective Neumann boundary at obstacles. */
    hL = (texture_load(obstacle_tx, tL).x > 0.5f) ? hC : texture_load(height_tx, tL).x;
    hR = (texture_load(obstacle_tx, tR).x > 0.5f) ? hC : texture_load(height_tx, tR).x;
    hB = (texture_load(obstacle_tx, tB).x > 0.5f) ? hC : texture_load(height_tx, tB).x;
    hT = (texture_load(obstacle_tx, tT).x > 0.5f) ? hC : texture_load(height_tx, tT).x;
  }

  float lap = (hL + hR + hB + hT) - 4.0f * hC;
  float src = texture_load(source_tx, texel).x * source_weight;

  /* Clamp CFL factor c^2 * dt^2 <= 0.45 for unconditional stability. */
  float c2 = wave_speed * wave_speed;
  float max_c2 = (timestep > 1e-5f) ? (0.45f / (timestep * timestep)) : c2;
  c2 = min(c2, max_c2);

  float accel = c2 * lap + src;
  float damp = exp(-max(damping, 0.0f) * max(timestep, 0.0f));
  float v_next = (vC + accel * timestep) * damp;
  float h_next = hC + v_next * timestep;

  imageStore(height_img, texel, float4(h_next, 0.0f, 0.0f, 1.0f));
  imageStore(velocity_img, texel, float4(v_next, 0.0f, 0.0f, 1.0f));
}
