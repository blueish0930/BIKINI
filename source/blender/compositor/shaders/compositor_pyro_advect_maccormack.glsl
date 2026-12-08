/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro_advect_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro_advect_maccormack)

#include "gpu_shader_compositor_texture_utilities.glsl"

float4 bilerp_load(sampler2D sam, float2 pos)
{
  int2 sz = texture_size(sam);
  float2 clamped = clamp(pos, float2(0.0f), float2(sz - int2(1)));
  int2 i0 = int2(floor(clamped));
  int2 i1 = min(i0 + int2(1), sz - int2(1));
  float2 f = clamped - float2(i0);
  float4 a = texture_load(sam, i0);
  float4 b = texture_load(sam, int2(i1.x, i0.y));
  float4 c = texture_load(sam, int2(i0.x, i1.y));
  float4 d = texture_load(sam, i1);
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float4 bilerp_uv(sampler2D sam, float2 uv)
{
  int2 sz = texture_size(sam);
  return bilerp_load(sam, uv * float2(sz) - 0.5f);
}

float2 trace_rk2_cfl(sampler2D vel_tx, float2 start_uv, float dt, int2 out_size)
{
  float2 uv_scale = float2(float(out_size.y) / float(max(out_size.x, 1)), 1.0f);
  float2 v0 = clamp(bilerp_uv(vel_tx, start_uv).xy, float2(-10.0f), float2(10.0f));
  float pix_dist = length(v0) * abs(dt) * float(out_size.y);
  int steps = clamp(int(ceil(pix_dist / 1.5f)), 1, 16);
  float sub_dt = dt / float(steps);
  float2 cur_uv = start_uv;
  for (int i = 0; i < steps; i++) {
    float2 v = (i == 0) ? v0 : clamp(bilerp_uv(vel_tx, cur_uv).xy, float2(-10.0f), float2(10.0f));
    float2 mid_uv = cur_uv - 0.5f * sub_dt * v * uv_scale;
    float2 vm = clamp(bilerp_uv(vel_tx, mid_uv).xy, float2(-10.0f), float2(10.0f));
    cur_uv -= sub_dt * vm * uv_scale;
  }
  return cur_uv;
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 out_size = imageSize(output_img);
  if (any(greaterThanEqual(texel, out_size))) {
    return;
  }

  const float2 uv = (float2(texel) + 0.5f) / float2(out_size);
  const int2 src_size = texture_size(field_tx);
  float4 phi_n = bilerp_load(field_tx, uv * float2(src_size) - 0.5f);
  float4 phi_hat = texture_load(phi_hat_tx, texel);
  float4 phi_hat_back = texture_load(phi_hat_back_tx, texel);

  /* MacCormack error correction: phi_{n+1} = phi_hat + 0.5 * (phi_n - phi_hat_back). */
  float4 corrected = phi_hat + 0.5f * (phi_n - phi_hat_back);

  /* Use the exact same isotropic CFL-substepped RK2 backtrace as the semi-Lagrangian pass. */
  const float2 src_uv = trace_rk2_cfl(velocity_tx, uv, timestep, out_size);
  const float2 margin = 1.5f / float2(max(src_size, int2(1)));
  bool near_open_border = (boundary_mode != 1) &&
                          (src_uv.x < margin.x || src_uv.x > 1.0f - margin.x ||
                           (boundary_mode == 0 &&
                            (src_uv.y < margin.y || src_uv.y > 1.0f - margin.y)));
  float4 res;
  if (near_open_border || src_uv.x < 0.0f || src_uv.x > 1.0f || src_uv.y < 0.0f ||
      src_uv.y > 1.0f)
  {
    /* Fall back to boundary-aware semi-Lagrangian near open/channel domain borders. */
    res = phi_hat;
  }
  else {
    const float2 src_coord = src_uv * float2(src_size) - 0.5f;
    int2 i0 = int2(floor(clamp(src_coord, float2(0.0f), float2(src_size - int2(1)))));
    int2 i1 = min(i0 + int2(1), src_size - int2(1));

    float4 n00 = texture_load(field_tx, i0);
    float4 n10 = texture_load(field_tx, int2(i1.x, i0.y));
    float4 n01 = texture_load(field_tx, int2(i0.x, i1.y));
    float4 n11 = texture_load(field_tx, i1);

    float4 min_val = min(min(n00, n10), min(n01, n11));
    float4 max_val = max(max(n00, n10), max(n01, n11));
    /* Selle et al. (2008) MacCormack limiter: revert RGB/vector coupled components together when
     * exiting stencil extrema to avoid chromatic fringing or directional shear spikes. */
    bool out_rgb = any(lessThan(corrected.xyz, min_val.xyz)) ||
                   any(greaterThan(corrected.xyz, max_val.xyz));
    bool out_w = corrected.w < min_val.w || corrected.w > max_val.w;
    res = float4(out_rgb ? phi_hat.xyz : corrected.xyz, out_w ? phi_hat.w : corrected.w);
  }

  float decay = exp(-max(dissipation, 0.0f) * abs(timestep));
  res.rgb *= decay;
  if (any(isnan(res))) {
    res = float4(0.0f, 0.0f, 0.0f, 1.0f);
  }
  imageStore(output_img, texel, res);
}
