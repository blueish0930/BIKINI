/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_uv_adjacency_sim_infos.hh"

#include "gpu_shader_compositor_texture_utilities.glsl"

float2 rotate_vec2_adj(float2 v, float angle)
{
  float c = cos(angle);
  float s = sin(angle);
  return float2(v.x * c - v.y * s, v.x * s + v.y * c);
}

float4 fetch_uv_nearest_adj(sampler2D tx, float2 uv)
{
  int2 sz = texture_size(tx);
  int2 q = clamp(int2(floor(clamp(uv, float2(0.0f), float2(1.0f)) * float2(sz))),
                 int2(0),
                 max(sz - int2(1), int2(0)));
  return texture_load(tx, q);
}

float4 sample_masked_rgba(sampler2D field_tx,
                          sampler2D msk_tx,
                          float2 uv,
                          float4 fallback_val)
{
  int2 sz = texture_size(field_tx);
  int2 msz = texture_size(msk_tx);
  if (sz.x < 1 || sz.y < 1) {
    return fallback_val;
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

  float4 sum_v = float4(0.0f);
  float sum_w = 0.0f;

  int2 taps[4] = {i0, int2(i1.x, i0.y), int2(i0.x, i1.y), i1};
  float wts[4] = {wx0 * wy0, wx1 * wy0, wx0 * wy1, wx1 * wy1};
  for (int k = 0; k < 4; k++) {
    int2 t = taps[k];
    float2 tuv = (float2(t) + 0.5f) / float2(sz);
    int2 mt = clamp(int2(floor(tuv * float2(msz))), int2(0), max(msz - int2(1), int2(0)));
    if (texture_load(msk_tx, mt).x > 0.5f) {
      sum_v += texture_load(field_tx, t) * wts[k];
      sum_w += wts[k];
    }
  }
  if (sum_w > 1e-5f) {
    return sum_v / sum_w;
  }
  return fallback_val;
}

float obs_weight_adj(float sC, float sN)
{
  return (sN >= 0.98f) ? 0.0f : clamp(1.0f - max(sC, sN), 0.0f, 1.0f);
}

float3 step_uv_across_seam(sampler2D adj_tx,
                           sampler2D msk_tx,
                           sampler2D sm_tx,
                           sampler2D ang_tx,
                           float2 cur_uv,
                           float2 delta_uv,
                           int bmode)
{
  /* Return float3(out_uv.x, out_uv.y, out_rot_delta). */
  float2 next_uv = cur_uv + delta_uv;
  if (next_uv.x < 0.0f || next_uv.x > 1.0f || next_uv.y < 0.0f || next_uv.y > 1.0f) {
    next_uv = clamp(next_uv, float2(0.0f), float2(1.0f));
    if (bmode == 1) {
      return float3(next_uv.x, next_uv.y, 0.0f);
    }
  }

  float n_mask = fetch_uv_nearest_adj(msk_tx, next_uv).x;
  if (n_mask > 0.5f) {
    return float3(next_uv.x, next_uv.y, 0.0f);
  }

  float n_seam = fetch_uv_nearest_adj(sm_tx, next_uv).x;
  if (n_seam > 0.75f) {
    float2 partner_uv = clamp(fetch_uv_nearest_adj(adj_tx, next_uv).xy, float2(0.0f), float2(1.0f));
    float rot_d = fetch_uv_nearest_adj(ang_tx, next_uv).x;
    return float3(partner_uv.x, partner_uv.y, rot_d);
  }
  if (n_seam > 0.25f) {
    /* Unpaired open island edge: clamp onto island boundary. */
    float2 clamp_uv = clamp(fetch_uv_nearest_adj(adj_tx, next_uv).xy, float2(0.0f), float2(1.0f));
    return float3(clamp_uv.x, clamp_uv.y, 0.0f);
  }
  /* Outside island beyond seam padding: hold last valid island coordinate. */
  return float3(cur_uv.x, cur_uv.y, 0.0f);
}

float3 trace_adj_rk2(sampler2D vel_tx,
                     sampler2D adj_tx,
                     sampler2D msk_tx,
                     sampler2D sm_tx,
                     sampler2D ang_tx,
                     float2 start_uv,
                     float dt,
                     int2 out_size,
                     int bmode)
{
  /* Return float3(src_uv.x, src_uv.y, total_rot). */
  float total_rot = 0.0f;
  float2 uv_scale = float2(float(out_size.y) / float(max(out_size.x, 1)), 1.0f);
  float2 v0 = clamp(sample_masked_rgba(vel_tx, msk_tx, start_uv, float4(0.0f)).xy,
                    float2(-10.0f),
                    float2(10.0f));
  float pix_dist = length(v0) * abs(dt) * float(out_size.y);
  int steps = clamp(int(ceil(pix_dist)), 1, 24);
  float sub_dt = dt / float(steps);
  float2 cur_uv = start_uv;

  for (int i = 0; i < steps; i++) {
    float2 v1 = (i == 0) ? v0 :
                           clamp(sample_masked_rgba(vel_tx, msk_tx, cur_uv, float4(0.0f)).xy,
                                 float2(-10.0f),
                                 float2(10.0f));
    float3 mid_res = step_uv_across_seam(adj_tx,
                                         msk_tx,
                                         sm_tx,
                                         ang_tx,
                                         cur_uv,
                                         -0.5f * sub_dt * v1 * uv_scale,
                                         bmode);
    float2 mid_uv = mid_res.xy;
    float rot_mid = mid_res.z;

    float2 vm_local = clamp(sample_masked_rgba(vel_tx, msk_tx, mid_uv, float4(0.0f)).xy,
                            float2(-10.0f),
                            float2(10.0f));
    float2 vm_in_cur = rotate_vec2_adj(vm_local, -rot_mid);

    float3 step_res = step_uv_across_seam(adj_tx,
                                          msk_tx,
                                          sm_tx,
                                          ang_tx,
                                          cur_uv,
                                          -sub_dt * vm_in_cur * uv_scale,
                                          bmode);
    cur_uv = step_res.xy;
    total_rot += step_res.z;
  }
  return float3(cur_uv.x, cur_uv.y, total_rot);
}

#ifdef COMPOSITOR_ADJ_ADVECT
COMPUTE_SHADER_CREATE_INFO(compositor_adj_advect)

void adj_advect()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 out_size = imageSize(output_img);
  if (any(greaterThanEqual(texel, out_size))) {
    return;
  }

  float2 uv = (float2(texel) + 0.5f) / float2(max(out_size, int2(1)));
  float c_mask = fetch_uv_nearest_adj(mask_tx, uv).x;
  float4 center_val = texture_load(field_tx, texel);
  if (c_mask <= 0.5f) {
    imageStore(output_img, texel, center_val);
    return;
  }

  float3 trace_res = trace_adj_rk2(velocity_tx,
                                 adjacency_tx,
                                 mask_tx,
                                 seam_mask_tx,
                                 seam_angle_tx,
                                 uv,
                                 timestep,
                                 out_size,
                                 boundary_mode);
  float2 src_uv = trace_res.xy;
  float total_rot = trace_res.z;
  float4 val = sample_masked_rgba(field_tx, mask_tx, src_uv, center_val);
  float decay = exp(-max(dissipation, 0.0f) * abs(timestep));
  if (is_vector != 0) {
    float2 rvel = rotate_vec2_adj(val.xy, -total_rot) * decay;
    val = float4(rvel.x, rvel.y, val.z, val.w);
  }
  else {
    val.rgb *= decay;
  }
  imageStore(output_img, texel, val);
}
#endif

#ifdef COMPOSITOR_ADJ_MACCORMACK
COMPUTE_SHADER_CREATE_INFO(compositor_adj_maccormack)

void adj_maccormack()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 out_size = imageSize(output_img);
  if (any(greaterThanEqual(texel, out_size))) {
    return;
  }

  float2 uv = (float2(texel) + 0.5f) / float2(max(out_size, int2(1)));
  float4 phi_hat = texture_load(phi_hat_tx, texel);
  float c_mask = fetch_uv_nearest_adj(mask_tx, uv).x;
  float decay = exp(-max(dissipation, 0.0f) * abs(timestep));
  if (c_mask <= 0.5f) {
    float4 ph = phi_hat;
    if (is_vector != 0) {
      ph.xy *= decay;
    }
    else {
      ph.rgb *= decay;
    }
    imageStore(output_img, texel, ph);
    return;
  }

  float4 phi_n = texture_load(field_tx, texel);
  float4 phi_back = texture_load(phi_hat_back_tx, texel);
  float4 corr = phi_hat + 0.5f * (phi_n - phi_back);

  float3 trace_res = trace_adj_rk2(velocity_tx,
                                 adjacency_tx,
                                 mask_tx,
                                 seam_mask_tx,
                                 seam_angle_tx,
                                 uv,
                                 timestep,
                                 out_size,
                                 boundary_mode);
  float2 src_uv = trace_res.xy;
  float total_rot = trace_res.z;

  /* Fall back to semi-Lagrangian when crossing seams or near open boundaries where neighborhood
   * extrema come from different islands/rotations. */
  float4 res;
  if (abs(total_rot) > 1e-4f || fetch_uv_nearest_adj(mask_tx, src_uv).x <= 0.5f) {
    res = phi_hat;
  }
  else {
    int2 src_size = texture_size(field_tx);
    float2 src_coord = clamp(src_uv * float2(src_size) - 0.5f,
                             float2(0.0f),
                             float2(max(src_size - int2(1), int2(0))));
    int2 i0 = int2(floor(src_coord));
    int2 i1 = min(i0 + int2(1), max(src_size - int2(1), int2(0)));

    float4 n00 = texture_load(field_tx, i0);
    float4 n10 = texture_load(field_tx, int2(i1.x, i0.y));
    float4 n01 = texture_load(field_tx, int2(i0.x, i1.y));
    float4 n11 = texture_load(field_tx, i1);
    float4 vmin = min(min(n00, n10), min(n01, n11));
    float4 vmax = max(max(n00, n10), max(n01, n11));
    if (is_vector != 0) {
      res = float4(clamp(corr.xy, vmin.xy, vmax.xy), phi_hat.zw);
    }
    else {
      res = clamp(corr, vmin, vmax);
    }
  }

  if (is_vector != 0) {
    res.xy *= decay;
  }
  else {
    res.rgb *= decay;
  }
  imageStore(output_img, texel, res);
}
#endif

#ifdef COMPOSITOR_ADJ_DIV
COMPUTE_SHADER_CREATE_INFO(compositor_adj_div)

void adj_div()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(div_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float2 uv = (float2(texel) + 0.5f) / float2(max(size, int2(1)));
  if (fetch_uv_nearest_adj(mask_tx, uv).x <= 0.5f) {
    imageStore(div_img, texel, float4(0.0f));
    return;
  }

  float sC = clamp(texture_load(obstacle_tx, texel).x, 0.0f, 1.0f);
  if (sC >= 0.98f) {
    imageStore(div_img, texel, float4(0.0f));
    return;
  }

  bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  bool open_y = (boundary_mode == 0);
  float2 vC = texture_load(velocity_tx, texel).xy;
  float2 ovC = texture_load(obstacle_vel_tx, texel).xy;

  int2 dirs[4] = {int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1)};
  float fluxes[4];
  float weights[4];

  for (int k = 0; k < 4; k++) {
    int2 tN = texel + dirs[k];
    bool is_x = (k < 2);
    float vC_c = is_x ? vC.x : vC.y;
    float ovC_c = is_x ? ovC.x : ovC.y;
    bool open_dir = is_x ? open_x : open_y;

    if (tN.x < 0 || tN.x >= size.x || tN.y < 0 || tN.y >= size.y) {
      weights[k] = open_dir ? clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f;
      fluxes[k] = open_dir ? (weights[k] * vC_c + (1.0f - weights[k]) * ovC_c) : 0.0f;
      continue;
    }

    float2 n_uv = (float2(tN) + 0.5f) / float2(size);
    float n_mask = fetch_uv_nearest_adj(mask_tx, n_uv).x;
    if (n_mask > 0.5f) {
      float sN = clamp(texture_load(obstacle_tx, tN).x, 0.0f, 1.0f);
      float w = obs_weight_adj(sC, sN);
      float2 vN = texture_load(velocity_tx, tN).xy;
      float2 ovN = texture_load(obstacle_vel_tx, tN).xy;
      weights[k] = w;
      fluxes[k] = w * 0.5f * (vC_c + (is_x ? vN.x : vN.y)) +
                  (1.0f - w) * 0.5f * (ovC_c + (is_x ? ovN.x : ovN.y));
      continue;
    }

    float n_seam = fetch_uv_nearest_adj(seam_mask_tx, n_uv).x;
    if (n_seam > 0.75f) {
      float2 partner_uv = clamp(fetch_uv_nearest_adj(adjacency_tx, n_uv).xy,
                                float2(0.0f),
                                float2(1.0f));
      float seam_ang = fetch_uv_nearest_adj(seam_angle_tx, n_uv).x;
      float sN = clamp(sample_masked_rgba(obstacle_tx, mask_tx, partner_uv, float4(0.0f)).x,
                       0.0f,
                       1.0f);
      float w = obs_weight_adj(sC, sN);
      float2 vN = rotate_vec2_adj(
          sample_masked_rgba(velocity_tx, mask_tx, partner_uv, float4(0.0f)).xy, -seam_ang);
      float2 ovN = rotate_vec2_adj(
          sample_masked_rgba(obstacle_vel_tx, mask_tx, partner_uv, float4(0.0f)).xy, -seam_ang);
      weights[k] = w;
      fluxes[k] = w * 0.5f * (vC_c + (is_x ? vN.x : vN.y)) +
                  (1.0f - w) * 0.5f * (ovC_c + (is_x ? ovN.x : ovN.y));
    }
    else {
      weights[k] = open_dir ? clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f;
      fluxes[k] = open_dir ? (weights[k] * vC_c + (1.0f - weights[k]) * ovC_c) : 0.0f;
    }
  }

  if (weights[0] + weights[1] + weights[2] + weights[3] < 1e-4f) {
    imageStore(div_img, texel, float4(0.0f));
    return;
  }

  float extra = texture_load(extra_div_tx, texel).x * extra_div_scale;
  float div_val = (fluxes[1] - fluxes[0]) + (fluxes[3] - fluxes[2]) - extra;
  imageStore(div_img, texel, float4(div_val, 0.0f, 0.0f, 1.0f));
}
#endif

#ifdef COMPOSITOR_ADJ_JACOBI
COMPUTE_SHADER_CREATE_INFO(compositor_adj_jacobi)

void adj_jacobi()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(pressure_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float2 uv = (float2(texel) + 0.5f) / float2(max(size, int2(1)));
  if (fetch_uv_nearest_adj(mask_tx, uv).x <= 0.5f) {
    imageStore(pressure_img, texel, float4(0.0f));
    return;
  }

  float sC = clamp(texture_load(obstacle_tx, texel).x, 0.0f, 1.0f);
  if (sC >= 0.98f) {
    imageStore(pressure_img, texel, float4(0.0f));
    return;
  }

  float pC = texture_load(pressure_tx, texel).x;
  bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  bool open_y = (boundary_mode == 0);
  int2 dirs[4] = {int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1)};

  float sum_wp = 0.0f;
  float diag = 0.0f;

  for (int k = 0; k < 4; k++) {
    int2 tN = texel + dirs[k];
    bool open_dir = (k < 2) ? open_x : open_y;

    if (tN.x < 0 || tN.x >= size.x || tN.y < 0 || tN.y >= size.y) {
      if (open_dir) {
        diag += clamp(1.0f - sC, 0.0f, 1.0f);
      }
      continue;
    }

    float2 n_uv = (float2(tN) + 0.5f) / float2(size);
    float n_mask = fetch_uv_nearest_adj(mask_tx, n_uv).x;
    if (n_mask > 0.5f) {
      float sN = clamp(texture_load(obstacle_tx, tN).x, 0.0f, 1.0f);
      float w = obs_weight_adj(sC, sN);
      diag += w;
      if (w > 0.0f) {
        sum_wp += w * texture_load(pressure_tx, tN).x;
      }
      continue;
    }

    float n_seam = fetch_uv_nearest_adj(seam_mask_tx, n_uv).x;
    if (n_seam > 0.75f) {
      float2 partner_uv = clamp(fetch_uv_nearest_adj(adjacency_tx, n_uv).xy,
                                float2(0.0f),
                                float2(1.0f));
      float sN = clamp(sample_masked_rgba(obstacle_tx, mask_tx, partner_uv, float4(0.0f)).x,
                       0.0f,
                       1.0f);
      float w = obs_weight_adj(sC, sN);
      diag += w;
      if (w > 0.0f) {
        sum_wp += w * sample_masked_rgba(pressure_tx, mask_tx, partner_uv, float4(pC)).x;
      }
    }
    else if (open_dir) {
      diag += clamp(1.0f - sC, 0.0f, 1.0f);
    }
  }

  if (diag < 1e-4f) {
    imageStore(pressure_img, texel, float4(0.0f));
    return;
  }

  float rhs = texture_load(rhs_tx, texel).x;
  float p_jac = (sum_wp - rhs) / diag;
  float p_next = mix(pC, p_jac, omega);
  imageStore(pressure_img, texel, float4(p_next, 0.0f, 0.0f, 1.0f));
}
#endif

#ifdef COMPOSITOR_ADJ_GRAD
COMPUTE_SHADER_CREATE_INFO(compositor_adj_grad)

void adj_grad()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(velocity_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float2 uv = (float2(texel) + 0.5f) / float2(max(size, int2(1)));
  if (fetch_uv_nearest_adj(mask_tx, uv).x <= 0.5f) {
    imageStore(velocity_img, texel, float4(0.0f, 0.0f, 0.0f, 1.0f));
    return;
  }

  float sC = clamp(texture_load(obstacle_tx, texel).x, 0.0f, 1.0f);
  float2 ovC = texture_load(obstacle_vel_tx, texel).xy;
  if (sC >= 0.98f) {
    imageStore(velocity_img, texel, float4(ovC, 0.0f, 1.0f));
    return;
  }

  float pC = texture_load(pressure_tx, texel).x;
  bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  bool open_y = (boundary_mode == 0);
  int2 dirs[4] = {int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1)};
  float pN[4];
  float wN[4];

  for (int k = 0; k < 4; k++) {
    int2 tN = texel + dirs[k];
    bool open_dir = (k < 2) ? open_x : open_y;

    if (tN.x < 0 || tN.x >= size.x || tN.y < 0 || tN.y >= size.y) {
      wN[k] = open_dir ? clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f;
      pN[k] = open_dir ? 0.0f : pC;
      continue;
    }

    float2 n_uv = (float2(tN) + 0.5f) / float2(size);
    float n_mask = fetch_uv_nearest_adj(mask_tx, n_uv).x;
    if (n_mask > 0.5f) {
      float sN = clamp(texture_load(obstacle_tx, tN).x, 0.0f, 1.0f);
      float w = obs_weight_adj(sC, sN);
      wN[k] = w;
      pN[k] = (w > 0.0f) ? texture_load(pressure_tx, tN).x : pC;
      continue;
    }

    float n_seam = fetch_uv_nearest_adj(seam_mask_tx, n_uv).x;
    if (n_seam > 0.75f) {
      float2 partner_uv = clamp(fetch_uv_nearest_adj(adjacency_tx, n_uv).xy,
                                float2(0.0f),
                                float2(1.0f));
      float sN = clamp(sample_masked_rgba(obstacle_tx, mask_tx, partner_uv, float4(0.0f)).x,
                       0.0f,
                       1.0f);
      float w = obs_weight_adj(sC, sN);
      wN[k] = w;
      pN[k] = (w > 0.0f) ? sample_masked_rgba(pressure_tx, mask_tx, partner_uv, float4(pC)).x :
                           pC;
    }
    else {
      wN[k] = open_dir ? clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f;
      pN[k] = open_dir ? 0.0f : pC;
    }
  }

  float wx = wN[0] + wN[1];
  float wy = wN[2] + wN[3];
  float gx = (wx > 1e-4f) ? ((wN[1] * (pN[1] - pC) + wN[0] * (pC - pN[0])) / max(wx, 1.0f)) :
                            0.0f;
  float gy = (wy > 1e-4f) ? ((wN[3] * (pN[3] - pC) + wN[2] * (pC - pN[2])) / max(wy, 1.0f)) :
                            0.0f;

  float2 v = texture_load(velocity_tx, texel).xy - float2(gx, gy);
  if (wx <= 1e-4f) {
    v.x = ovC.x;
  }
  if (wy <= 1e-4f) {
    v.y = ovC.y;
  }
  imageStore(velocity_img, texel, float4(v, 0.0f, 1.0f));
}
#endif

#ifdef COMPOSITOR_ADJ_CURL
COMPUTE_SHADER_CREATE_INFO(compositor_adj_curl)

float2 load_adj_vel(sampler2D vel_tx,
                    sampler2D adj_tx,
                    sampler2D msk_tx,
                    sampler2D sm_tx,
                    sampler2D ang_tx,
                    int2 tN,
                    int2 size,
                    float2 fallback_v)
{
  if (tN.x < 0 || tN.x >= size.x || tN.y < 0 || tN.y >= size.y) {
    return fallback_v;
  }
  float2 n_uv = (float2(tN) + 0.5f) / float2(size);
  if (fetch_uv_nearest_adj(msk_tx, n_uv).x > 0.5f) {
    return texture_load(vel_tx, tN).xy;
  }
  if (fetch_uv_nearest_adj(sm_tx, n_uv).x > 0.75f) {
    float2 partner_uv = clamp(fetch_uv_nearest_adj(adj_tx, n_uv).xy, float2(0.0f), float2(1.0f));
    float seam_ang = fetch_uv_nearest_adj(ang_tx, n_uv).x;
    return rotate_vec2_adj(
        sample_masked_rgba(vel_tx, msk_tx, partner_uv, float4(fallback_v, 0.0f, 1.0f)).xy,
        -seam_ang);
  }
  return fallback_v;
}

void adj_curl()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(curl_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float2 uv = (float2(texel) + 0.5f) / float2(max(size, int2(1)));
  if (fetch_uv_nearest_adj(mask_tx, uv).x <= 0.5f) {
    imageStore(curl_img, texel, float4(0.0f));
    return;
  }

  float sC = clamp(texture_load(obstacle_tx, texel).x, 0.0f, 1.0f);
  float mask = 1.0f - smoothstep(0.05f, 0.55f, sC);
  float2 vC = texture_load(velocity_tx, texel).xy;
  float2 vL = load_adj_vel(
      velocity_tx, adjacency_tx, mask_tx, seam_mask_tx, seam_angle_tx, texel + int2(-1, 0), size, vC);
  float2 vR = load_adj_vel(
      velocity_tx, adjacency_tx, mask_tx, seam_mask_tx, seam_angle_tx, texel + int2(1, 0), size, vC);
  float2 vB = load_adj_vel(
      velocity_tx, adjacency_tx, mask_tx, seam_mask_tx, seam_angle_tx, texel + int2(0, -1), size, vC);
  float2 vT = load_adj_vel(
      velocity_tx, adjacency_tx, mask_tx, seam_mask_tx, seam_angle_tx, texel + int2(0, 1), size, vC);

  float curl_val = 0.5f * ((vR.y - vL.y) - (vT.x - vB.x)) * mask;
  imageStore(curl_img, texel, float4(curl_val, 0.0f, 0.0f, 1.0f));
}
#endif

#ifdef COMPOSITOR_ADJ_VORTICITY
COMPUTE_SHADER_CREATE_INFO(compositor_adj_vorticity)

float load_adj_curl(sampler2D crl_tx,
                    sampler2D adj_tx,
                    sampler2D msk_tx,
                    sampler2D sm_tx,
                    int2 tN,
                    int2 size,
                    float fallback_c)
{
  if (tN.x < 0 || tN.x >= size.x || tN.y < 0 || tN.y >= size.y) {
    return fallback_c;
  }
  float2 n_uv = (float2(tN) + 0.5f) / float2(size);
  if (fetch_uv_nearest_adj(msk_tx, n_uv).x > 0.5f) {
    return texture_load(crl_tx, tN).x;
  }
  if (fetch_uv_nearest_adj(sm_tx, n_uv).x > 0.75f) {
    float2 partner_uv = clamp(fetch_uv_nearest_adj(adj_tx, n_uv).xy, float2(0.0f), float2(1.0f));
    return sample_masked_rgba(crl_tx, msk_tx, partner_uv, float4(fallback_c)).x;
  }
  return fallback_c;
}

void adj_vorticity()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(velocity_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float2 uv = (float2(texel) + 0.5f) / float2(max(size, int2(1)));
  float2 vel = texture_load(velocity_tx, texel).xy;
  if (fetch_uv_nearest_adj(mask_tx, uv).x <= 0.5f) {
    imageStore(velocity_img, texel, float4(vel, 0.0f, 1.0f));
    return;
  }

  float sC = clamp(texture_load(obstacle_tx, texel).x, 0.0f, 1.0f);
  float obs_atten = 1.0f - smoothstep(0.15f, 0.70f, sC);
  float cC = texture_load(curl_tx, texel).x;
  float acL = abs(load_adj_curl(curl_tx, adjacency_tx, mask_tx, seam_mask_tx, texel + int2(-1, 0), size, cC));
  float acR = abs(load_adj_curl(curl_tx, adjacency_tx, mask_tx, seam_mask_tx, texel + int2(1, 0), size, cC));
  float acB = abs(load_adj_curl(curl_tx, adjacency_tx, mask_tx, seam_mask_tx, texel + int2(0, -1), size, cC));
  float acT = abs(load_adj_curl(curl_tx, adjacency_tx, mask_tx, seam_mask_tx, texel + int2(0, 1), size, cC));

  float2 g = 0.5f * float2(acR - acL, acT - acB);
  float gl = length(g);
  float eps_g = 0.015f / max(float(size.y), 32.0f);
  float2 n = (gl > 1e-7f) ? (g / (gl + eps_g)) : float2(0.0f);
  float2 force = curl_strength * float2(n.y * cC, -n.x * cC) * obs_atten;
  float2 out_v = clamp(vel + force * timestep, float2(-80.0f), float2(80.0f));
  imageStore(velocity_img, texel, float4(out_v, 0.0f, 1.0f));
}
#endif

#ifdef COMPOSITOR_ADJ_VISCOSITY
COMPUTE_SHADER_CREATE_INFO(compositor_adj_viscosity)

float2 load_adj_visc_vel(sampler2D vel_tx,
                         sampler2D obs_tx,
                         sampler2D ovel_tx,
                         sampler2D adj_tx,
                         sampler2D msk_tx,
                         sampler2D sm_tx,
                         sampler2D ang_tx,
                         int2 tN,
                         int2 size,
                         float2 fallback_v)
{
  if (tN.x < 0 || tN.x >= size.x || tN.y < 0 || tN.y >= size.y) {
    return fallback_v;
  }
  float2 n_uv = (float2(tN) + 0.5f) / float2(size);
  if (fetch_uv_nearest_adj(msk_tx, n_uv).x > 0.5f) {
    float sN = clamp(texture_load(obs_tx, tN).x, 0.0f, 1.0f);
    if (sN >= 0.98f) {
      return texture_load(ovel_tx, tN).xy;
    }
    return texture_load(vel_tx, tN).xy;
  }
  if (fetch_uv_nearest_adj(sm_tx, n_uv).x > 0.75f) {
    float2 partner_uv = clamp(fetch_uv_nearest_adj(adj_tx, n_uv).xy, float2(0.0f), float2(1.0f));
    float seam_ang = fetch_uv_nearest_adj(ang_tx, n_uv).x;
    float sN = clamp(sample_masked_rgba(obs_tx, msk_tx, partner_uv, float4(0.0f)).x, 0.0f, 1.0f);
    float2 vN = (sN >= 0.98f) ?
                    sample_masked_rgba(ovel_tx, msk_tx, partner_uv, float4(0.0f)).xy :
                    sample_masked_rgba(vel_tx, msk_tx, partner_uv, float4(fallback_v, 0.0f, 1.0f)).xy;
    return rotate_vec2_adj(vN, -seam_ang);
  }
  return fallback_v;
}

void adj_viscosity()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(velocity_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float2 uv = (float2(texel) + 0.5f) / float2(max(size, int2(1)));
  float2 orig_v = texture_load(orig_vel_tx, texel).xy;
  if (fetch_uv_nearest_adj(mask_tx, uv).x <= 0.5f) {
    imageStore(velocity_img, texel, float4(orig_v, 0.0f, 1.0f));
    return;
  }

  float sC = clamp(texture_load(obstacle_tx, texel).x, 0.0f, 1.0f);
  if (sC >= 0.98f) {
    float2 ovC = texture_load(obstacle_vel_tx, texel).xy;
    imageStore(velocity_img, texel, float4(ovC, 0.0f, 1.0f));
    return;
  }

  float2 vC = texture_load(cur_vel_tx, texel).xy;
  float2 vL = load_adj_visc_vel(
      cur_vel_tx, obstacle_tx, obstacle_vel_tx, adjacency_tx, mask_tx, seam_mask_tx, seam_angle_tx, texel + int2(-1, 0), size, vC);
  float2 vR = load_adj_visc_vel(
      cur_vel_tx, obstacle_tx, obstacle_vel_tx, adjacency_tx, mask_tx, seam_mask_tx, seam_angle_tx, texel + int2(1, 0), size, vC);
  float2 vB = load_adj_visc_vel(
      cur_vel_tx, obstacle_tx, obstacle_vel_tx, adjacency_tx, mask_tx, seam_mask_tx, seam_angle_tx, texel + int2(0, -1), size, vC);
  float2 vT = load_adj_visc_vel(
      cur_vel_tx, obstacle_tx, obstacle_vel_tx, adjacency_tx, mask_tx, seam_mask_tx, seam_angle_tx, texel + int2(0, 1), size, vC);

  float2 next_v = (orig_v + visc_coeff * (vL + vR + vB + vT)) / (1.0f + 4.0f * visc_coeff);
  imageStore(velocity_img, texel, float4(next_v, 0.0f, 1.0f));
}
#endif

#ifdef COMPOSITOR_ADJ_EXTRAPOLATE_SIM
COMPUTE_SHADER_CREATE_INFO(compositor_adj_extrapolate_sim)

void adj_extrapolate_sim()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(output_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float2 uv = (float2(texel) + 0.5f) / float2(max(size, int2(1)));
  float4 cur = texture_load(field_tx, texel);
  if (fetch_uv_nearest_adj(mask_tx, uv).x > 0.5f) {
    imageStore(output_img, texel, cur);
    return;
  }

  float seam = fetch_uv_nearest_adj(seam_mask_tx, uv).x;
  if (seam > 0.25f) {
    float2 partner_uv = clamp(fetch_uv_nearest_adj(adjacency_tx, uv).xy, float2(0.0f), float2(1.0f));
    float4 p_val = sample_masked_rgba(field_tx, mask_tx, partner_uv, cur);
    if (is_vector != 0 && seam > 0.75f) {
      float seam_ang = fetch_uv_nearest_adj(seam_angle_tx, uv).x;
      float2 rot = rotate_vec2_adj(p_val.xy, -seam_ang);
      p_val = float4(rot.x, rot.y, p_val.z, p_val.w);
    }
    imageStore(output_img, texel, p_val);
    return;
  }

  imageStore(output_img, texel, cur);
}
#endif
