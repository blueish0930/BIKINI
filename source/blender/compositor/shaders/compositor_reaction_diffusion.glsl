/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_reaction_diffusion_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_reaction_diffusion)

#include "gpu_shader_compositor_texture_utilities.glsl"

float2 load_wrapped_ab(sampler2D sam, int2 p, int2 size)
{
  int2 wp = (p + size) % size;
  return texture_load(sam, wp).rg;
}

float4 fetch_uv_nearest_rd(sampler2D tx, float2 uv)
{
  int2 sz = texture_size(tx);
  int2 q = clamp(int2(floor(clamp(uv, float2(0.0f), float2(1.0f)) * float2(sz))),
                 int2(0),
                 max(sz - int2(1), int2(0)));
  return texture_load(tx, q);
}

float2 sample_masked_ab(sampler2D st_tx, sampler2D msk_tx, float2 uv, float2 fallback_c)
{
  int2 sz = texture_size(st_tx);
  int2 msz = texture_size(msk_tx);
  if (sz.x < 1 || sz.y < 1) {
    return fallback_c;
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

  float2 sum_ab = float2(0.0f);
  float sum_w = 0.0f;
  int2 taps[4] = {i0, int2(i1.x, i0.y), int2(i0.x, i1.y), i1};
  float wts[4] = {wx0 * wy0, wx1 * wy0, wx0 * wy1, wx1 * wy1};
  for (int k = 0; k < 4; k++) {
    int2 t = taps[k];
    float2 tuv = (float2(t) + 0.5f) / float2(sz);
    int2 mt = clamp(int2(floor(tuv * float2(msz))), int2(0), max(msz - int2(1), int2(0)));
    if (texture_load(msk_tx, mt).x > 0.5f) {
      sum_ab += texture_load(st_tx, t).rg * wts[k];
      sum_w += wts[k];
    }
  }
  return (sum_w > 1e-5f) ? (sum_ab / sum_w) : fallback_c;
}

float2 tap_adj_ab(int2 p, int2 size, float2 center_ab)
{
  if (p.x < 0 || p.x >= size.x || p.y < 0 || p.y >= size.y) {
    return center_ab;
  }
  float2 n_uv = (float2(p) + 0.5f) / float2(max(size, int2(1)));
  if (fetch_uv_nearest_rd(mask_tx, n_uv).x > 0.5f) {
    return texture_load(state_tx, p).rg;
  }
  if (fetch_uv_nearest_rd(seam_mask_tx, n_uv).x > 0.75f) {
    float2 partner_uv = clamp(fetch_uv_nearest_rd(adjacency_tx, n_uv).xy, float2(0.0f), float2(1.0f));
    return sample_masked_ab(state_tx, mask_tx, partner_uv, center_ab);
  }
  return center_ab;
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(state_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float2 c;
  float2 lap;

  if (use_adjacency != 0) {
    float2 uv = (float2(texel) + 0.5f) / float2(max(size, int2(1)));
    float c_mask = fetch_uv_nearest_rd(mask_tx, uv).x;
    float c_seam = fetch_uv_nearest_rd(seam_mask_tx, uv).x;
    c = texture_load(state_tx, texel).rg;

    if (extrapolate_only != 0) {
      if (c_mask <= 0.5f && c_seam > 0.25f) {
        float2 partner_uv = clamp(fetch_uv_nearest_rd(adjacency_tx, uv).xy, float2(0.0f), float2(1.0f));
        float2 ex_ab = sample_masked_ab(state_tx, mask_tx, partner_uv, c);
        imageStore(state_img, texel, float4(ex_ab, 0.0f, 1.0f));
      }
      else {
        imageStore(state_img, texel, float4(c, 0.0f, 1.0f));
      }
      return;
    }

    if (c_mask <= 0.5f) {
      imageStore(state_img, texel, float4(c, 0.0f, 1.0f));
      return;
    }

    lap = -c;
    lap += 0.2f * tap_adj_ab(texel + int2(-1, 0), size, c);
    lap += 0.2f * tap_adj_ab(texel + int2(1, 0), size, c);
    lap += 0.2f * tap_adj_ab(texel + int2(0, -1), size, c);
    lap += 0.2f * tap_adj_ab(texel + int2(0, 1), size, c);
    lap += 0.05f * tap_adj_ab(texel + int2(-1, -1), size, c);
    lap += 0.05f * tap_adj_ab(texel + int2(1, -1), size, c);
    lap += 0.05f * tap_adj_ab(texel + int2(-1, 1), size, c);
    lap += 0.05f * tap_adj_ab(texel + int2(1, 1), size, c);
  }
  else {
    c = load_wrapped_ab(state_tx, texel, size);
    /* 9-point isotropic Laplacian stencil. */
    lap = -c;
    lap += 0.2f * load_wrapped_ab(state_tx, texel + int2(-1, 0), size);
    lap += 0.2f * load_wrapped_ab(state_tx, texel + int2(1, 0), size);
    lap += 0.2f * load_wrapped_ab(state_tx, texel + int2(0, -1), size);
    lap += 0.2f * load_wrapped_ab(state_tx, texel + int2(0, 1), size);
    lap += 0.05f * load_wrapped_ab(state_tx, texel + int2(-1, -1), size);
    lap += 0.05f * load_wrapped_ab(state_tx, texel + int2(1, -1), size);
    lap += 0.05f * load_wrapped_ab(state_tx, texel + int2(-1, 1), size);
    lap += 0.05f * load_wrapped_ab(state_tx, texel + int2(1, 1), size);
  }

  float feed_rate = texture_load(feed_tx, texel).x;
  float kill_rate = texture_load(kill_tx, texel).x;

  float a = c.x;
  float b = c.y;
  float abb = a * b * b;

  float da = diffusion_a * lap.x - abb + feed_rate * (1.0f - a);
  float db = diffusion_b * lap.y + abb - (kill_rate + feed_rate) * b;

  float next_a = clamp(a + da * timestep, 0.0f, 1.0f);
  float next_b = clamp(b + db * timestep, 0.0f, 1.0f);

  imageStore(state_img, texel, float4(next_a, next_b, 0.0f, 1.0f));
}
