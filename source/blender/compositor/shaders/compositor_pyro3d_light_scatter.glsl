/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_light_scatter)

float diff_coeff(float sigma_t, float rad)
{
  return (rad * rad) / (1.0f + 0.14f * sigma_t);
}

float4 accum_light_nbr(int3 nbr, int3 size, float D_c, float rad)
{
  if (nbr.x < 0 || nbr.x >= size.x || nbr.y < 0 || nbr.y >= size.y || nbr.z < 0 ||
      nbr.z >= size.z)
  {
    return float4(0.0f, 0.0f, 0.0f, D_c);
  }
  float3 L_n = texelFetch(scatter_tx, nbr, 0).rgb;
  float sig_n = texelFetch(src_tx, nbr, 0).a;
  float D_n = diff_coeff(sig_n, rad);
  float D_face = (2.0f * D_c * D_n) / max(D_c + D_n, 1e-6f);
  return float4(L_n * D_face, D_face);
}

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(scatter_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float4 L_cur = texelFetch(scatter_tx, texel, 0);
  if (rb_phase != 0) {
    int parity = (texel.x + texel.y + texel.z) & 1;
    if ((rb_phase == 1 && parity != 0) || (rb_phase == 2 && parity == 0)) {
      imageStore(scatter_img, texel, L_cur);
      return;
    }
  }

  float4 src = texelFetch(src_tx, texel, 0);
  float3 emit = src.rgb;
  float sigma_t = src.a;
  float rad = max(scatter_radius, 0.01f);
  float D_c = diff_coeff(sigma_t, rad);

  float4 acc = float4(0.0f);
  acc += accum_light_nbr(texel - int3(1, 0, 0), size, D_c, rad);
  acc += accum_light_nbr(texel + int3(1, 0, 0), size, D_c, rad);
  acc += accum_light_nbr(texel - int3(0, 1, 0), size, D_c, rad);
  acc += accum_light_nbr(texel + int3(0, 1, 0), size, D_c, rad);
  acc += accum_light_nbr(texel - int3(0, 0, 1), size, D_c, rad);
  acc += accum_light_nbr(texel + int3(0, 0, 1), size, D_c, rad);

  float h = 1.0f / float(max(size.y, 1));
  float abs_term = (h * h) * (1.0f + 0.30f * sigma_t);

  float3 L_jac = (acc.rgb + abs_term * emit) / max(acc.w + abs_term, 1e-6f);
  float3 L_next = max(mix(L_cur.rgb, L_jac, omega), float3(0.0f));
  imageStore(scatter_img, texel, float4(L_next, 1.0f));
}
