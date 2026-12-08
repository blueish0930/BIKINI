/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_curvature_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_curvature)

#include "gpu_shader_compositor_texture_utilities.glsl"

float sample_height_bilinear(float2 pos, int2 max_p)
{
  float2 p = clamp(pos, float2(0.0f), float2(max_p));
  int2 p0 = int2(floor(p));
  float2 f = fract(p);
  int2 p1 = min(p0 + int2(1), max_p);
  float h00 = texelFetch(height_tx, p0, 0).x;
  float h10 = texelFetch(height_tx, int2(p1.x, p0.y), 0).x;
  float h01 = texelFetch(height_tx, int2(p0.x, p1.y), 0).x;
  float h11 = texelFetch(height_tx, p1, 0).x;
  return mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, domain_size))) {
    return;
  }

  int2 max_p = domain_size - int2(1);
  float2 center = float2(texel);
  float r = max(radius, 0.5f);

  float hc = sample_height_bilinear(center, max_p) * scale;
  float hl = sample_height_bilinear(center + float2(-r, 0.0f), max_p) * scale;
  float hr = sample_height_bilinear(center + float2(r, 0.0f), max_p) * scale;
  float hd = sample_height_bilinear(center + float2(0.0f, -r), max_p) * scale;
  float hu = sample_height_bilinear(center + float2(0.0f, r), max_p) * scale;

  float h_ld = sample_height_bilinear(center + float2(-r, -r), max_p) * scale;
  float h_rd = sample_height_bilinear(center + float2(r, -r), max_p) * scale;
  float h_lu = sample_height_bilinear(center + float2(-r, r), max_p) * scale;
  float h_ru = sample_height_bilinear(center + float2(r, r), max_p) * scale;

  float inv_2r = 0.5f / r;
  float inv_r2 = 1.0f / (r * r);

  float hx = (hr - hl) * inv_2r;
  float hy = (hu - hd) * inv_2r;
  float hxx = (hr - 2.0f * hc + hl) * inv_r2;
  float hyy = (hu - 2.0f * hc + hd) * inv_r2;
  float hxy = (h_ru - h_lu - h_rd + h_ld) * (0.25f * inv_r2);

  float curv = 0.0f;
  if (method == 0) {
    /* Mean curvature (negated so peaks/ridges are positive convex, valleys negative concave). */
    float denom = pow(1.0f + hx * hx + hy * hy, 1.5f);
    float num = (1.0f + hy * hy) * hxx - 2.0f * hx * hy * hxy + (1.0f + hx * hx) * hyy;
    curv = -0.5f * num / max(denom, 1.0e-6f);
  }
  else if (method == 1) {
    /* Gaussian curvature K = (hxx * hyy - hxy^2) / (1 + hx^2 + hy^2)^2. */
    float denom = 1.0f + hx * hx + hy * hy;
    curv = (hxx * hyy - hxy * hxy) / max(denom * denom, 1.0e-6f);
  }
  else {
    /* Laplacian curvature -(hxx + hyy). */
    curv = -(hxx + hyy);
  }

  float convex = max(curv, 0.0f);
  float concave = max(-curv, 0.0f);

  if ((write_mask & 1) != 0) {
    imageStore(curvature_img, texel, float4(curv));
  }
  if ((write_mask & 2) != 0) {
    imageStore(convexity_img, texel, float4(convex));
  }
  if ((write_mask & 4) != 0) {
    imageStore(concavity_img, texel, float4(concave));
  }
}
