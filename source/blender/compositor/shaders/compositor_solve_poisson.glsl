/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_solve_poisson_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_solve_poisson)

#include "gpu_shader_compositor_texture_utilities.glsl"

float4 sample_bilinear_clamped(sampler2D src_tx, float2 uv, int2 src_size)
{
  float2 fcoord = uv * float2(src_size) - float2(0.5f);
  int2 p0 = int2(floor(fcoord));
  float2 frac = fract(fcoord);
  int2 max_p = src_size - int2(1);
  int2 p00 = clamp(p0, int2(0), max_p);
  int2 p10 = clamp(p0 + int2(1, 0), int2(0), max_p);
  int2 p01 = clamp(p0 + int2(0, 1), int2(0), max_p);
  int2 p11 = clamp(p0 + int2(1, 1), int2(0), max_p);

  float4 c00 = texelFetch(src_tx, p00, 0);
  float4 c10 = texelFetch(src_tx, p10, 0);
  float4 c01 = texelFetch(src_tx, p01, 0);
  float4 c11 = texelFetch(src_tx, p11, 0);
  return mix(mix(c00, c10, frac.x), mix(c01, c11, frac.x), frac.y);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, domain_size))) {
    return;
  }

  /* Pass 0: Initialize u from Dirichlet boundary where bmask > 0.5, else 0. */
  if (pass_mode == 0) {
    float bmask = texture_load(bmask_tx, texel).x;
    float4 bval = texture_load(bval_tx, texel);
    float4 init_val = (bmask > 0.5f) ? bval : float4(0.0f, 0.0f, 0.0f, 1.0f);
    imageStore(output_img, texel, init_val);
    return;
  }

  /* Pass 1: Jacobi / Red-Black SOR relaxation for laplacian(u) = rhs. */
  if (pass_mode == 1) {
    float bmask = texture_load(bmask_tx, texel).x;
    if (bmask > 0.5f) {
      float4 bval = texture_load(bval_tx, texel);
      imageStore(output_img, texel, bval);
      return;
    }

    float4 u_c = texture_load(u_tx, texel);
    if (rb_phase == 1 && ((texel.x + texel.y) & 1) != 0) {
      imageStore(output_img, texel, u_c);
      return;
    }
    if (rb_phase == 2 && ((texel.x + texel.y) & 1) == 0) {
      imageStore(output_img, texel, u_c);
      return;
    }

    int2 max_p = domain_size - int2(1);
    float4 u_l = texelFetch(u_tx, clamp(texel + int2(-1, 0), int2(0), max_p), 0);
    float4 u_r = texelFetch(u_tx, clamp(texel + int2(1, 0), int2(0), max_p), 0);
    float4 u_d = texelFetch(u_tx, clamp(texel + int2(0, -1), int2(0), max_p), 0);
    float4 u_u = texelFetch(u_tx, clamp(texel + int2(0, 1), int2(0), max_p), 0);
    float4 rhs = texture_load(rhs_tx, texel);

    float4 u_jacobi = 0.25f * (u_l + u_r + u_d + u_u - h2 * rhs);
    float4 u_next = mix(u_c, u_jacobi, omega);
    imageStore(output_img, texel, u_next);
    return;
  }

  /* Pass 2: Compute residual r = rhs - laplacian(u) / h^2 (0 on Dirichlet boundary). */
  if (pass_mode == 2) {
    float bmask = texture_load(bmask_tx, texel).x;
    if (bmask > 0.5f) {
      imageStore(output_img, texel, float4(0.0f));
      return;
    }
    int2 max_p = domain_size - int2(1);
    float4 u_c = texelFetch(u_tx, texel, 0);
    float4 u_l = texelFetch(u_tx, clamp(texel + int2(-1, 0), int2(0), max_p), 0);
    float4 u_r = texelFetch(u_tx, clamp(texel + int2(1, 0), int2(0), max_p), 0);
    float4 u_d = texelFetch(u_tx, clamp(texel + int2(0, -1), int2(0), max_p), 0);
    float4 u_u = texelFetch(u_tx, clamp(texel + int2(0, 1), int2(0), max_p), 0);
    float4 rhs = texture_load(rhs_tx, texel);
    float inv_h2 = 1.0f / max(h2, 1.0e-8f);
    float4 lap = (u_l + u_r + u_d + u_u - 4.0f * u_c) * inv_h2;
    imageStore(output_img, texel, rhs - lap);
    return;
  }

  /* Pass 3: Restrict 2x2 average from fine u_tx (size = aux_size) to coarse domain_size. */
  if (pass_mode == 3) {
    int2 base = texel * 2;
    int2 max_p = aux_size - int2(1);
    float4 c00 = texelFetch(u_tx, clamp(base + int2(0, 0), int2(0), max_p), 0);
    float4 c10 = texelFetch(u_tx, clamp(base + int2(1, 0), int2(0), max_p), 0);
    float4 c01 = texelFetch(u_tx, clamp(base + int2(0, 1), int2(0), max_p), 0);
    float4 c11 = texelFetch(u_tx, clamp(base + int2(1, 1), int2(0), max_p), 0);
    if (rb_phase == 1) {
      /* Mask restriction: max of 2x2 fine mask so coarse boundary stays constrained. */
      float m = max(max(c00.x, c10.x), max(c01.x, c11.x));
      imageStore(output_img, texel, float4(m, m, m, 1.0f));
    }
    else {
      imageStore(output_img, texel, 0.25f * (c00 + c10 + c01 + c11));
    }
    return;
  }

  /* Pass 4: Prolongate coarse correction (rhs_tx, size = aux_size) and add to fine u_tx. */
  if (pass_mode == 4) {
    float bmask = texture_load(bmask_tx, texel).x;
    float4 u_c = texture_load(u_tx, texel);
    if (bmask > 0.5f) {
      imageStore(output_img, texel, u_c);
      return;
    }
    float2 uv = (float2(texel) + float2(0.5f)) / float2(domain_size);
    float4 corr = sample_bilinear_clamped(rhs_tx, uv, aux_size);
    imageStore(output_img, texel, u_c + corr);
    return;
  }
}
