/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_flow_block_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_flow_block)

#include "gpu_shader_compositor_texture_utilities.glsl"

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(velocity_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float mask_c = texture_load(collision_tx, texel).x;
  float2 vel = texture_load(velocity_tx, texel).xy;
  float2 cvel = texture_load(collision_vel_tx, texel).xy;

  float col = clamp(mask_c, 0.0f, 1.0f);
  if (col >= 0.999f) {
    imageStore(velocity_img, texel, float4(cvel, 0.0f, 1.0f));
    return;
  }

  int2 tL = int2(max(texel.x - 1, 0), texel.y);
  int2 tR = int2(min(texel.x + 1, size.x - 1), texel.y);
  int2 tB = int2(texel.x, max(texel.y - 1, 0));
  int2 tT = int2(texel.x, min(texel.y + 1, size.y - 1));

  float mL = texture_load(collision_tx, tL).x;
  float mR = texture_load(collision_tx, tR).x;
  float mB = texture_load(collision_tx, tB).x;
  float mT = texture_load(collision_tx, tT).x;

  bool adj_solid = (mL > 0.5f) || (mR > 0.5f) || (mB > 0.5f) || (mT > 0.5f);
  if (boundary_mode == 1) {
    /* Free-Slip: smoothly project out velocity component into obstacle surface while keeping
     * tangential flow along curved anti-aliased masks. */
    float2 grad_m = float2(mR - mL, mT - mB);
    float g_len = length(grad_m);
    if ((col > 1e-4f || adj_solid) && g_len > 1e-5f) {
      float2 nrm = grad_m / g_len;
      float2 v_rel = vel - cvel;
      float vn = dot(v_rel, nrm);
      /* Remove inward component (toward solid) and smoothly damp normal component across rim. */
      float2 v_slip = cvel + (v_rel - nrm * (col > 1e-4f ? vn : max(vn, 0.0f)));
      vel = mix(v_slip, cvel, col);
    }
    else if (col > 1e-4f) {
      vel = mix(vel, cvel, col);
    }
  }
  else {
    /* No-Slip (Houdini correct_collisions style): smooth anti-aliased mix without a jagged
     * 1-pixel staircase adj_solid halo. */
    vel = mix(vel, cvel, col);
  }

  imageStore(velocity_img, texel, float4(vel, 0.0f, 1.0f));
}
