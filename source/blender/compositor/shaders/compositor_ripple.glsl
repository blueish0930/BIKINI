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

/* Only axial samples can be remapped across a seam. Diagonal corrections require
 * all four texels of the square to be local, unobstructed water. */
bool local_water(int2 p, int2 size)
{
  if (any(lessThan(p, int2(0))) || any(greaterThanEqual(p, size))) {
    return false;
  }
  if (use_adjacency != 0) {
    float2 uv = (float2(p) + 0.5f) / float2(size);
    if (fetch_uv_nearest_rip(mask_tx, uv).x <= 0.5f) {
      return false;
    }
  }
  return texture_load(obstacle_tx, p).x <= 0.5f;
}

float edge_delta(int2 p, int2 size, float center, bool &is_local)
{
  is_local = local_water(p, size);
  if (is_local) {
    return texture_load(height_tx, p).x - center;
  }
  if (use_adjacency != 0 && all(greaterThanEqual(p, int2(0))) && all(lessThan(p, size))) {
    float2 uv = (float2(p) + 0.5f) / float2(size);
    if (fetch_uv_nearest_rip(mask_tx, uv).x <= 0.5f &&
        fetch_uv_nearest_rip(seam_mask_tx, uv).x > 0.75f)
    {
      float2 partner = clamp(fetch_uv_nearest_rip(adjacency_tx, uv).xy, float2(0.0f), float2(1.0f));
      if (sample_masked_scalar_rip(obstacle_tx, mask_tx, partner, 0.0f) <= 0.5f) {
        return sample_masked_scalar_rip(height_tx, mask_tx, partner, center) - center;
      }
    }
  }
  return 0.0f;
}

float corner_delta(int2 p, int2 size, float center, float edges)
{
  return local_water(p, size) ? (texture_load(height_tx, p).x - center) - edges : 0.0f;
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

  /* Isotropic nine-point Laplacian. Keep in sync with ripple_laplacian() on CPU. */
  bool left, right, bottom, top;
  float l = edge_delta(texel + int2(-1, 0), size, hC, left);
  float r = edge_delta(texel + int2(1, 0), size, hC, right);
  float b = edge_delta(texel + int2(0, -1), size, hC, bottom);
  float t = edge_delta(texel + int2(0, 1), size, hC, top);
  float correction = 0.0f;
  if (left && bottom) {
    correction += corner_delta(texel + int2(-1, -1), size, hC, l + b);
  }
  if (right && bottom) {
    correction += corner_delta(texel + int2(1, -1), size, hC, r + b);
  }
  if (left && top) {
    correction += corner_delta(texel + int2(-1, 1), size, hC, l + t);
  }
  if (right && top) {
    correction += corner_delta(texel + int2(1, 1), size, hC, r + t);
  }
  float lap = (l + r) + (b + t) + correction * (1.0f / 6.0f);
  float src = texture_load(source_tx, texel).x * source_weight;

  /* Clamp CFL factor c^2 * dt^2 <= 0.45 to keep the explicit update stable. */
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
