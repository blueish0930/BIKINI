/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_ocean_evaluate_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_ocean_evaluate)

#include "gpu_shader_compositor_texture_utilities.glsl"

float load_wrapped_r(sampler2D sam, int2 p, int2 size)
{
  int2 wp = (p + size) % size;
  return texture_load(sam, wp).x;
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 h_sz = imageSize(height_img);
  int2 d_sz = imageSize(displacement_img);
  int2 n_sz = imageSize(normal_img);
  int2 f_sz = imageSize(foam_img);
  int2 max_sz = max(max(h_sz, d_sz), max(n_sz, f_sz));
  if (any(greaterThanEqual(texel, max_sz))) {
    return;
  }

  int2 sim_sz = texture_size(height_spatial_tx);
  float h = load_wrapped_r(height_spatial_tx, texel, sim_sz) * height_scale;
  float dx = load_wrapped_r(dx_spatial_tx, texel, sim_sz) * choppiness * height_scale;
  float dy = load_wrapped_r(dy_spatial_tx, texel, sim_sz) * choppiness * height_scale;

  if (all(lessThan(texel, h_sz))) {
    imageStore(height_img, texel, float4(h, 0.0f, 0.0f, 1.0f));
  }

  if (all(lessThan(texel, d_sz))) {
    imageStore(displacement_img, texel, float4(dx, dy, h, 1.0f));
  }

  if (all(lessThan(texel, n_sz)) || all(lessThan(texel, f_sz))) {
    float hL = load_wrapped_r(height_spatial_tx, texel + int2(-1, 0), sim_sz) * height_scale;
    float hR = load_wrapped_r(height_spatial_tx, texel + int2(1, 0), sim_sz) * height_scale;
    float hB = load_wrapped_r(height_spatial_tx, texel + int2(0, -1), sim_sz) * height_scale;
    float hT = load_wrapped_r(height_spatial_tx, texel + int2(0, 1), sim_sz) * height_scale;

    float dxL = load_wrapped_r(dx_spatial_tx, texel + int2(-1, 0), sim_sz) * choppiness * height_scale;
    float dxR = load_wrapped_r(dx_spatial_tx, texel + int2(1, 0), sim_sz) * choppiness * height_scale;
    float dxB = load_wrapped_r(dx_spatial_tx, texel + int2(0, -1), sim_sz) * choppiness * height_scale;
    float dxT = load_wrapped_r(dx_spatial_tx, texel + int2(0, 1), sim_sz) * choppiness * height_scale;

    float dyL = load_wrapped_r(dy_spatial_tx, texel + int2(-1, 0), sim_sz) * choppiness * height_scale;
    float dyR = load_wrapped_r(dy_spatial_tx, texel + int2(1, 0), sim_sz) * choppiness * height_scale;
    float dyB = load_wrapped_r(dy_spatial_tx, texel + int2(0, -1), sim_sz) * choppiness * height_scale;
    float dyT = load_wrapped_r(dy_spatial_tx, texel + int2(0, 1), sim_sz) * choppiness * height_scale;

    float dDx_dx = 0.5f * (dxR - dxL);
    float dDx_dy = 0.5f * (dxT - dxB);
    float dDy_dx = 0.5f * (dyR - dyL);
    float dDy_dy = 0.5f * (dyT - dyB);
    float dH_dx = 0.5f * (hR - hL);
    float dH_dy = 0.5f * (hT - hB);

    if (all(lessThan(texel, n_sz))) {
      float3 tangent_x = float3(1.0f + dDx_dx, dDy_dx, dH_dx);
      float3 tangent_y = float3(dDx_dy, 1.0f + dDy_dy, dH_dy);
      float3 nrm = normalize(cross(tangent_x, tangent_y));
      if (nrm.z < 0.0f) {
        nrm = -nrm;
      }
      imageStore(normal_img, texel, float4(nrm * 0.5f + 0.5f, 1.0f));
    }

    if (all(lessThan(texel, f_sz))) {
      /* Jacobian determinant J = (1 + dDx/dx)(1 + dDy/dy) - (dDx/dy)(dDy/dx). */
      float jacobian = (1.0f + dDx_dx) * (1.0f + dDy_dy) - dDx_dy * dDy_dx;
      float foam = clamp(foam_threshold - jacobian, 0.0f, 1.0f);
      imageStore(foam_img, texel, float4(foam, 0.0f, 0.0f, 1.0f));
    }
  }
}
