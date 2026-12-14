/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_light_scatter)

/* Voxel-unit Eddington diffusion coefficient (Houdini pyro_lightscatter):
 * zero in empty air (sigma_t < 0.02) so scattered firelight stays strictly confined inside
 * volumetric smoke rather than haloing empty background air, and resolution-invariant
 * mean free path l_vox = rad * size.y inside dense soot. */
float diff_coeff(float sigma_t, float l_vox)
{
  if (sigma_t < 0.02f) {
    return 0.0f;
  }
  return (l_vox * l_vox) / (1.0f + 0.025f * sigma_t);
}

float4 accum_light_nbr(int3 nbr, int3 size, float D_c, float l_vox)
{
  if (nbr.x < 0 || nbr.x >= size.x || nbr.y < 0 || nbr.y >= size.y || nbr.z < 0 ||
      nbr.z >= size.z)
  {
    return float4(0.0f, 0.0f, 0.0f, D_c);
  }
  float3 L_n = texelFetch(scatter_tx, nbr, 0).rgb;
  float sig_n = texelFetch(src_tx, nbr, 0).a;
  float D_n = diff_coeff(sig_n, l_vox);
  float D_sum = D_c + D_n;
  float D_face = (D_sum > 1e-6f) ? ((2.0f * D_c * D_n) / D_sum) : 0.0f;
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
  if (sigma_t < 0.02f) {
    imageStore(scatter_img, texel, float4(0.0f, 0.0f, 0.0f, 1.0f));
    return;
  }

  float rad = max(scatter_radius, 0.005f);
  float l_vox = clamp(rad * max(virtual_res_half, 4.0f) * 0.28f, 0.25f, 6.5f);
  float D_c = diff_coeff(sigma_t, l_vox);

  float4 acc = float4(0.0f);
  acc += accum_light_nbr(texel - int3(1, 0, 0), size, D_c, l_vox);
  acc += accum_light_nbr(texel + int3(1, 0, 0), size, D_c, l_vox);
  acc += accum_light_nbr(texel - int3(0, 1, 0), size, D_c, l_vox);
  acc += accum_light_nbr(texel + int3(0, 1, 0), size, D_c, l_vox);
  acc += accum_light_nbr(texel - int3(0, 0, 1), size, D_c, l_vox);
  acc += accum_light_nbr(texel + int3(0, 0, 1), size, D_c, l_vox);

  float abs_term = 1.0f + 0.045f * sigma_t;
  float3 L_jac = (acc.rgb + abs_term * emit) / max(acc.w + abs_term, 1e-6f);
  float3 L_next = max(mix(L_cur.rgb, L_jac, omega), float3(0.0f));
  imageStore(scatter_img, texel, float4(L_next, 1.0f));
}
