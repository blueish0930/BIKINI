/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_lattice_deform_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_lattice_deform)

#include "gpu_shader_compositor_texture_utilities.glsl"

float4 fetch_extended(sampler2D img_tx, int2 coord, int2 img_size, int mode)
{
  if (mode == 0) {
    if (any(lessThan(coord, int2(0))) || any(greaterThanEqual(coord, img_size))) {
      return float4(0.0f);
    }
    return texelFetch(img_tx, coord, 0);
  }
  if (mode == 1) {
    return texelFetch(img_tx, clamp(coord, int2(0), img_size - int2(1)), 0);
  }
  if (mode == 2) {
    int2 wrapped = ((coord % img_size) + img_size) % img_size;
    return texelFetch(img_tx, wrapped, 0);
  }
  int2 period = 2 * img_size;
  int2 m = ((coord % period) + period) % period;
  m = min(m, period - int2(1) - m);
  return texelFetch(img_tx, clamp(m, int2(0), img_size - int2(1)), 0);
}

float4 bilinear_eval(sampler2D img_tx, float2 uv, int2 img_size, int mode)
{
  if (input_is_single != 0) {
    return texelFetch(img_tx, int2(0), 0);
  }
  float2 pos = uv * float2(img_size) - float2(0.5f);
  int2 p0 = int2(floor(pos));
  float2 f = pos - float2(p0);
  float4 c00 = fetch_extended(img_tx, p0, img_size, mode);
  float4 c10 = fetch_extended(img_tx, p0 + int2(1, 0), img_size, mode);
  float4 c01 = fetch_extended(img_tx, p0 + int2(0, 1), img_size, mode);
  float4 c11 = fetch_extended(img_tx, p0 + int2(1, 1), img_size, mode);
  return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

float cross2(float2 a, float2 b)
{
  return a.x * b.y - a.y * b.x;
}

float solve_s_from_t(float2 E, float2 F, float2 G, float2 H, float t, bool &ok)
{
  float2 D = E + t * G;
  float2 R = H - t * F;
  float den = dot(D, D);
  if (den > 1e-10f) {
    ok = true;
    return dot(R, D) / den;
  }
  ok = false;
  return 0.0f;
}

bool solve_bilinear_2x2(float2 uv,
                        float2 p00,
                        float2 p10,
                        float2 p01,
                        float2 p11,
                        float2 &out_st)
{
  float2 E = p10 - p00;
  float2 F = p01 - p00;
  float2 G = p11 - p10 - p01 + p00;
  float2 H = uv - p00;

  float det_c = cross2(E + 0.5f * G, F + 0.5f * G);
  float k2 = cross2(G, F);
  float k1 = cross2(E, F) + cross2(H, G);
  float k0 = cross2(H, E);

  if (abs(k2) < 1e-6f) {
    if (abs(k1) < 1e-8f) {
      out_st = uv;
      return false;
    }
    float t = -k0 / k1;
    bool ok = false;
    float s = solve_s_from_t(E, F, G, H, t, ok);
    out_st = ok ? float2(s, t) : uv;
    return ok;
  }

  float disc = k1 * k1 - 4.0f * k0 * k2;
  if (disc < 0.0f) {
    float t_fold = -k1 / (2.0f * k2);
    bool ok_fold = false;
    float s_fold = solve_s_from_t(E, F, G, H, t_fold, ok_fold);
    out_st = ok_fold ? float2(s_fold, t_fold) : uv;
    return false;
  }

  float sq = sqrt(disc);
  float sgn_k1 = (k1 >= 0.0f) ? 1.0f : -1.0f;
  float q = -0.5f * (k1 + sgn_k1 * sq);
  float t_a = (abs(q) > 1e-10f) ? (k0 / q) : ((-k1 + sq) / (2.0f * k2));
  float t_b = q / k2;

  bool ok_a = false;
  bool ok_b = false;
  float s_a = solve_s_from_t(E, F, G, H, t_a, ok_a);
  float s_b = solve_s_from_t(E, F, G, H, t_b, ok_b);

  if (!ok_a && !ok_b) {
    out_st = uv;
    return false;
  }

  bool in_a = ok_a && (s_a >= -1e-4f && s_a <= 1.0001f && t_a >= -1e-4f && t_a <= 1.0001f);
  bool in_b = ok_b && (s_b >= -1e-4f && s_b <= 1.0001f && t_b >= -1e-4f && t_b <= 1.0001f);

  bool pick_a = false;
  if (in_a != in_b) {
    pick_a = in_a;
  }
  else if (!ok_b) {
    pick_a = true;
  }
  else if (!ok_a) {
    pick_a = false;
  }
  else if (abs(det_c) > 1e-6f) {
    float det_a = cross2(E + t_a * G, F + s_a * G);
    float det_b = cross2(E + t_b * G, F + s_b * G);
    bool ori_a = (det_a * det_c) >= 0.0f;
    bool ori_b = (det_b * det_c) >= 0.0f;
    if (ori_a != ori_b) {
      pick_a = ori_a;
    }
    else {
      float2 da = float2(s_a, t_a) - float2(0.5f);
      float2 db = float2(s_b, t_b) - float2(0.5f);
      pick_a = dot(da, da) <= dot(db, db);
    }
  }
  else {
    float2 da = float2(s_a, t_a) - float2(0.5f);
    float2 db = float2(s_b, t_b) - float2(0.5f);
    pick_a = dot(da, da) <= dot(db, db);
  }

  out_st = pick_a ? float2(s_a, t_a) : float2(s_b, t_b);
  return true;
}

/* Quadratic Bernstein basis and derivative for 3x3 Bezier lattice. */
float3 bernstein2(float t)
{
  float omt = 1.0f - t;
  return float3(omt * omt, 2.0f * omt * t, t * t);
}

float3 dbernstein2(float t)
{
  return float3(-2.0f * (1.0f - t), 2.0f * (1.0f - 2.0f * t), 2.0f * t);
}

float2 eval_bezier_3x3(float2 st)
{
  float3 bx = bernstein2(st.x);
  float3 by = bernstein2(st.y);
  float2 row0 = off_bl * bx.x + off_b * bx.y + off_br * bx.z;
  float2 row1 = off_l * bx.x + off_c * bx.y + off_r * bx.z;
  float2 row2 = off_tl * bx.x + off_t * bx.y + off_tr * bx.z;
  return st + row0 * by.x + row1 * by.y + row2 * by.z;
}

void eval_bezier_3x3_jac(float2 st, float2 &out_f, float2 &out_dfds, float2 &out_dfdt)
{
  float3 bx = bernstein2(st.x);
  float3 by = bernstein2(st.y);
  float3 dbx = dbernstein2(st.x);
  float3 dby = dbernstein2(st.y);

  float2 row0 = off_bl * bx.x + off_b * bx.y + off_br * bx.z;
  float2 row1 = off_l * bx.x + off_c * bx.y + off_r * bx.z;
  float2 row2 = off_tl * bx.x + off_t * bx.y + off_tr * bx.z;
  out_f = st + row0 * by.x + row1 * by.y + row2 * by.z;

  float2 drow0 = off_bl * dbx.x + off_b * dbx.y + off_br * dbx.z;
  float2 drow1 = off_l * dbx.x + off_c * dbx.y + off_r * dbx.z;
  float2 drow2 = off_tl * dbx.x + off_t * dbx.y + off_tr * dbx.z;
  out_dfds = float2(1.0f, 0.0f) + drow0 * by.x + drow1 * by.y + drow2 * by.z;
  out_dfdt = float2(0.0f, 1.0f) + row0 * dby.x + row1 * dby.y + row2 * dby.z;
}

bool solve_bezier_3x3(float2 uv, float2 &out_st)
{
  float2 f_c;
  float2 dfds_c;
  float2 dfdt_c;
  eval_bezier_3x3_jac(float2(0.5f, 0.5f), f_c, dfds_c, dfdt_c);
  float det_c = cross2(dfds_c, dfdt_c);

  /* Gather all initial candidate seeds (uv, bilinear corner fit, and 5x5 grid). */
  float2 cands[27];
  float cand_errs[27];
  int cand_count = 0;

  cands[cand_count] = uv;
  float2 d_uv = uv - eval_bezier_3x3(uv);
  cand_errs[cand_count] = dot(d_uv, d_uv);
  cand_count++;

  float2 bil_st = uv;
  if (solve_bilinear_2x2(uv,
                         float2(0.0f, 0.0f) + off_bl,
                         float2(1.0f, 0.0f) + off_br,
                         float2(0.0f, 1.0f) + off_tl,
                         float2(1.0f, 1.0f) + off_tr,
                         bil_st))
  {
    cands[cand_count] = bil_st;
    float2 d_bil = uv - eval_bezier_3x3(bil_st);
    cand_errs[cand_count] = dot(d_bil, d_bil);
    cand_count++;
  }

  for (int j = 0; j < 5; j++) {
    float tj = 0.05f + 0.9f * (float(j) / 4.0f);
    for (int i = 0; i < 5; i++) {
      float si = 0.05f + 0.9f * (float(i) / 4.0f);
      float2 pt = float2(si, tj);
      float2 d_pt = uv - eval_bezier_3x3(pt);
      cands[cand_count] = pt;
      cand_errs[cand_count] = dot(d_pt, d_pt);
      cand_count++;
    }
  }

  /* Pick up to 4 spatially distinct seeds with lowest initial forward-map residuals. */
  float2 seeds[4];
  int num_seeds = 0;
  for (int pass = 0; pass < 4; pass++) {
    int best_idx = -1;
    float best_e = 1e30f;
    for (int idx = 0; idx < cand_count; idx++) {
      bool too_close = false;
      for (int s = 0; s < num_seeds; s++) {
        float2 diff = cands[idx] - seeds[s];
        if (dot(diff, diff) < 0.04f) {
          too_close = true;
          break;
        }
      }
      if (!too_close && cand_errs[idx] < best_e) {
        best_e = cand_errs[idx];
        best_idx = idx;
      }
    }
    if (best_idx < 0) {
      break;
    }
    seeds[num_seeds] = cands[best_idx];
    num_seeds++;
  }

  int best_tier = -1;
  float best_score = 1e30f;
  float2 best_solution = seeds[0];
  bool any_converged = false;

  for (int s = 0; s < num_seeds; s++) {
    float2 st = seeds[s];
    float last_det = 0.0f;
    for (int iter = 0; iter < 16; iter++) {
      float2 F;
      float2 dFds;
      float2 dFdt;
      eval_bezier_3x3_jac(st, F, dFds, dFdt);
      last_det = cross2(dFds, dFdt);
      float2 res = uv - F;
      if (dot(res, res) < 1e-12f) {
        break;
      }
      if (abs(last_det) < 1e-7f) {
        break;
      }
      float2 delta = float2(cross2(res, dFdt), cross2(dFds, res)) / last_det;
      float step_len = length(delta);
      float scale = min(1.0f, 0.35f / max(step_len, 1e-6f));
      st += delta * scale;
    }

    float2 final_f;
    float2 final_dfds;
    float2 final_dfdt;
    eval_bezier_3x3_jac(st, final_f, final_dfds, final_dfdt);
    float2 final_res = uv - final_f;
    float err_sq = dot(final_res, final_res);
    bool converged = err_sq < 4e-6f;
    bool in_bounds = (st.x >= -1e-4f && st.x <= 1.0001f && st.y >= -1e-4f && st.y <= 1.0001f);
    float final_det = cross2(final_dfds, final_dfdt);
    bool ori_ok = (abs(det_c) <= 1e-6f) || ((final_det * det_c) >= 0.0f);

    int tier = 0;
    if (converged && in_bounds && ori_ok) {
      tier = 3;
    }
    else if (converged && in_bounds) {
      tier = 2;
    }
    else if (converged) {
      tier = 1;
    }

    float score = (tier >= 1) ? dot(st - float2(0.5f), st - float2(0.5f)) : err_sq;
    if (tier > best_tier || (tier == best_tier && score < best_score)) {
      best_tier = tier;
      best_score = score;
      best_solution = st;
      any_converged = converged;
    }
    if (tier == 3) {
      break;
    }
  }

  out_st = best_solution;
  return any_converged;
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(texel, output_size))) {
    return;
  }

  float2 uv = (float2(texel) + float2(0.5f)) / float2(output_size);
  float2 src_uv = uv;
  bool valid = true;

  if (mode_3x3 == 0) {
    valid = solve_bilinear_2x2(uv,
                               float2(0.0f, 0.0f) + off_bl,
                               float2(1.0f, 0.0f) + off_br,
                               float2(0.0f, 1.0f) + off_tl,
                               float2(1.0f, 1.0f) + off_tr,
                               src_uv);
  }
  else {
    valid = solve_bezier_3x3(uv, src_uv);
  }

  if (extend_mode == 0 &&
      (!valid || (input_is_single != 0 &&
                  (src_uv.x < 0.0f || src_uv.x > 1.0f || src_uv.y < 0.0f || src_uv.y > 1.0f))))
  {
    imageStore(result_img, texel, float4(0.0f));
    return;
  }

  int2 src_size = texture_size(source_tx);
  imageStore(result_img, texel, bilinear_eval(source_tx, src_uv, src_size, extend_mode));
}
