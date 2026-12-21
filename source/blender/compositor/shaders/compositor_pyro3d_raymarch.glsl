/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_raymarch)

/* Fast C2-continuous 8-tap Tricubic B-Spline lookup for half-res scatter/shadow volumes. */
float4 sample_3d_tricubic_rgba(sampler3D tx, float3 p, float3 sz, float3 inv_sz)
{
  float3 coord = p * sz - 0.5f;
  float3 f = fract(coord);
  float3 coord0 = coord - f;

  float3 f2 = f * f;
  float3 f3 = f2 * f;

  float3 w0 = (1.0f / 6.0f) * (-f3 + 3.0f * f2 - 3.0f * f + 1.0f);
  float3 w1 = (1.0f / 6.0f) * (3.0f * f3 - 6.0f * f2 + 4.0f);
  float3 w2 = (1.0f / 6.0f) * (-3.0f * f3 + 3.0f * f2 + 3.0f * f + 1.0f);
  float3 w3 = (1.0f / 6.0f) * f3;

  float3 g0 = w0 + w1;
  float3 g1 = w2 + w3;
  float3 t0 = ((w1 / g0) - 0.5f + coord0) * inv_sz;
  float3 t1 = ((w3 / g1) + 1.5f + coord0) * inv_sz;

  float4 c000 = texture(tx, float3(t0.x, t0.y, t0.z));
  float4 c100 = texture(tx, float3(t1.x, t0.y, t0.z));
  float4 c010 = texture(tx, float3(t0.x, t1.y, t0.z));
  float4 c110 = texture(tx, float3(t1.x, t1.y, t0.z));
  float4 c001 = texture(tx, float3(t0.x, t0.y, t1.z));
  float4 c101 = texture(tx, float3(t1.x, t0.y, t1.z));
  float4 c011 = texture(tx, float3(t0.x, t1.y, t1.z));
  float4 c111 = texture(tx, float3(t1.x, t1.y, t1.z));

  float4 cx00 = mix(c100, c000, g0.x);
  float4 cx10 = mix(c110, c010, g0.x);
  float4 cx01 = mix(c101, c001, g0.x);
  float4 cx11 = mix(c111, c011, g0.x);
  float4 cxy0 = mix(cx10, cx00, g0.y);
  float4 cxy1 = mix(cx11, cx01, g0.y);
  return mix(cxy1, cxy0, g0.z);
}

float3 sample_3d_tricubic_rgb(sampler3D tx, float3 p, float3 sz, float3 inv_sz)
{
  return sample_3d_tricubic_rgba(tx, p, sz, inv_sz).rgb;
}

float sample_3d_tricubic_r(sampler3D tx, float3 p, float3 sz, float3 inv_sz)
{
  float3 coord = p * sz - 0.5f;
  float3 f = fract(coord);
  float3 coord0 = coord - f;

  float3 f2 = f * f;
  float3 f3 = f2 * f;

  float3 w0 = (1.0f / 6.0f) * (-f3 + 3.0f * f2 - 3.0f * f + 1.0f);
  float3 w1 = (1.0f / 6.0f) * (3.0f * f3 - 6.0f * f2 + 4.0f);
  float3 w2 = (1.0f / 6.0f) * (-3.0f * f3 + 3.0f * f2 + 3.0f * f + 1.0f);
  float3 w3 = (1.0f / 6.0f) * f3;

  float3 g0 = w0 + w1;
  float3 g1 = w2 + w3;
  float3 t0 = ((w1 / g0) - 0.5f + coord0) * inv_sz;
  float3 t1 = ((w3 / g1) + 1.5f + coord0) * inv_sz;

  float c000 = texture(tx, float3(t0.x, t0.y, t0.z)).x;
  float c100 = texture(tx, float3(t1.x, t0.y, t0.z)).x;
  float c010 = texture(tx, float3(t0.x, t1.y, t0.z)).x;
  float c110 = texture(tx, float3(t1.x, t1.y, t0.z)).x;
  float c001 = texture(tx, float3(t0.x, t0.y, t1.z)).x;
  float c101 = texture(tx, float3(t1.x, t0.y, t1.z)).x;
  float c011 = texture(tx, float3(t0.x, t1.y, t1.z)).x;
  float c111 = texture(tx, float3(t1.x, t1.y, t1.z)).x;

  float cx00 = mix(c100, c000, g0.x);
  float cx10 = mix(c110, c010, g0.x);
  float cx01 = mix(c101, c001, g0.x);
  float cx11 = mix(c111, c011, g0.x);
  float cxy0 = mix(cx10, cx00, g0.y);
  float cxy1 = mix(cx11, cx01, g0.y);
  return mix(cxy1, cxy0, g0.z);
}

/* Interleaved Gradient Noise (Jimenez 2014): deterministic anti-aliasing dither without grain. */
float ray_ign(int2 p)
{
  return fract(52.9829189f * fract(dot(float2(p), float2(0.06711056f, 0.00583715f))));
}

float3 ray_blackbody(float t)
{
  float k = max(t, 0.0f);
  if (k > 3.5f) {
    k = 3.5f + log(1.0f + (k - 3.5f)) * 1.15f;
  }
  const float3 c0 = float3(0.0f, 0.0f, 0.0f);
  const float3 c1 = float3(1.15f, 0.04f, 0.0f);
  const float3 c2 = float3(5.80f, 1.08f, 0.0f);
  const float3 c3 = float3(19.50f, 8.60f, 0.02f);
  const float3 c4 = float3(52.00f, 32.00f, 1.60f);
  const float3 c5 = float3(130.00f, 114.00f, 44.00f);

  if (k < 0.45f) {
    return mix(c0, c1, k / 0.45f);
  }
  if (k < 1.10f) {
    return mix(c1, c2, (k - 0.45f) / 0.65f);
  }
  if (k < 2.00f) {
    return mix(c2, c3, (k - 1.10f) / 0.90f);
  }
  if (k < 3.20f) {
    return mix(c3, c4, (k - 2.00f) / 1.20f);
  }
  return mix(c4, c5, clamp((k - 3.20f) / 2.20f, 0.0f, 1.0f));
}

float2 intersect_box(float3 ro, float3 rd, float3 bmin, float3 bmax)
{
  float3 inv_rd = 1.0f / rd;
  float3 t0 = (bmin - ro) * inv_rd;
  float3 t1 = (bmax - ro) * inv_rd;
  float3 tmin = min(t0, t1);
  float3 tmax = max(t0, t1);
  float t_near = max(max(tmin.x, tmin.y), max(tmin.z, 0.0f));
  float t_far = min(min(tmax.x, tmax.y), tmax.z);
  return float2(t_near, t_far);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(color_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float2 uv = (float2(texel) + 0.5f) / float2(size);
  float2 ndc = uv * 2.0f - 1.0f;

  float3 cam_pos = cam_pos_tanfov.xyz;
  float tan_half_fov = cam_pos_tanfov.w;
  float3 cam_fwd = cam_fwd_aspect.xyz;
  float aspect = cam_fwd_aspect.w;
  float3 cam_right = cam_right_steps.xyz;
  int steps = max(int(cam_right_steps.w + 0.5f), 8);
  float3 cam_up = cam_up_inv_vres.xyz;
  float inv_vres = max(cam_up_inv_vres.w, 1e-5f);

  float3 ray_dir = normalize(cam_fwd + cam_right * (ndc.x * aspect * tan_half_fov) +
                             cam_up * (ndc.y * tan_half_fov));
  if (abs(ray_dir.x) < 1e-6f) {
    ray_dir.x = (ray_dir.x >= 0.0f) ? 1e-6f : -1e-6f;
  }
  if (abs(ray_dir.y) < 1e-6f) {
    ray_dir.y = (ray_dir.y >= 0.0f) ? 1e-6f : -1e-6f;
  }
  if (abs(ray_dir.z) < 1e-6f) {
    ray_dir.z = (ray_dir.z >= 0.0f) ? 1e-6f : -1e-6f;
  }

  float3 bmin = bounds_min_pad.xyz;
  float3 bsize = max(bounds_size_pad.xyz, float3(1e-5f));
  float3 bmax = bmin + bsize;
  float3 inv_bsize = 1.0f / bsize;

  float2 hit = intersect_box(cam_pos, ray_dir, bmin, bmax);
  float t_near = hit.x;
  float t_far = hit.y;
  if (t_far <= t_near) {
    imageStore(color_img, texel, float4(0.0f));
    imageStore(alpha_img, texel, float4(0.0f));
    imageStore(emission_img, texel, float4(0.0f));
    return;
  }

  float density_scale = max(optical_params.x, 0.0f);
  float flame_int = max(optical_params.y, 0.0f);
  float temp_scale = max(optical_params.z, 0.0f);
  float scatter_glow = max(optical_params.w, 0.0f);
  float3 soot_col = max(smoke_color.rgb, float3(0.0f));

  int ray_diag = int(bounds_min_pad.w + 0.5f);
  bool legacy_emiss = (bounds_size_pad.w > 0.5f);
  float ds_user = (t_far - t_near) / float(steps);
  /* Crisp hardware trilinear + fine sub-voxel step <= 0.24/vres + full-step IGN dither. */
  float ds = clamp(min(ds_user, 0.24f * inv_vres), 1.5e-4f, 0.025f);
  /* At most one voxel per step. The user can request finer integration.
   * The same extinction integral and full-resolution fields are used. */
  if (ray_diag == 9) {
    ds = clamp(min(ds_user, inv_vres), 1.5e-4f, 0.025f);
  }
  else if (ray_diag == 1) {
    ds = clamp(ds_user, 1.5e-4f, 0.05f);
  }
  else if (ray_diag == 6 || ray_diag == 7 || ray_diag == 8) {
    ds = clamp(0.05f * inv_vres, 5e-5f, 0.025f);
  }
  float jitter = (ray_diag == 2) ? 0.0f : (ray_ign(texel) - 0.5f);
  float t_base = t_near + ds * (0.5f + jitter);
  if (ray_diag == 3) {
    t_base = floor(t_near / ds) * ds + ds * (0.5f + jitter);
  }

  float3 dens_sz = float3(textureSize(density_tx, 0));
  float3 dens_inv_sz = 1.0f / max(dens_sz, float3(1.0f));
  float3 scat_sz = float3(textureSize(scatter_tx, 0));
  float3 scat_inv_sz = 1.0f / max(scat_sz, float3(1.0f));
  float3 shad_sz = float3(textureSize(shadow_tx, 0));
  float3 shad_inv_sz = 1.0f / max(shad_sz, float3(1.0f));

  /* 3D Brick DDA empty-space skipping over tight active AABB [bmin, bmax]. */
  int3 brick_sz = max(textureSize(brick_tx, 0), int3(1));
  float3 inv_rd = 1.0f / ray_dir;
  float3 p_start = clamp(
      (cam_pos + ray_dir * (t_near + 1e-5f) - bmin) * inv_bsize, float3(1e-6f), float3(1.0f - 1e-6f));
  int3 cell = clamp(int3(floor(p_start * float3(brick_sz))), int3(0), brick_sz - 1);
  int3 step_dir = int3((ray_dir.x >= 0.0f) ? 1 : -1,
                       (ray_dir.y >= 0.0f) ? 1 : -1,
                       (ray_dir.z >= 0.0f) ? 1 : -1);
  float3 t_delta = abs(bsize * inv_rd) / float3(brick_sz);
  float3 next_bound = bmin + bsize * ((float3(cell) +
                                       float3((step_dir.x > 0) ? 1.0f : 0.0f,
                                              (step_dir.y > 0) ? 1.0f : 0.0f,
                                              (step_dir.z > 0) ? 1.0f : 0.0f)) /
                                      float3(brick_sz));
  float3 t_max = (next_bound - cam_pos) * inv_rd;

  float3 accum_scatter = float3(0.0f);
  float3 accum_emiss = float3(0.0f);
  float3 accum_emiss_legacy = float3(0.0f);
  float T = 1.0f;
  float t_curr = t_near;
  int k_next = 0;
  const int k_max = 8192;
  int max_dda = brick_sz.x + brick_sz.y + brick_sz.z + 6;

  for (int b = 0; b < max_dda; b++) {
    if (any(lessThan(cell, int3(0))) || any(greaterThanEqual(cell, brick_sz)) ||
        t_curr >= t_far || k_next >= k_max || T < 0.01f)
    {
      break;
    }

    float t_exit = (ray_diag == 4) ? t_far : min(min(t_max.x, t_max.y), min(t_max.z, t_far));
    float occ = (ray_diag == 4) ? 1.0f : texelFetch(brick_tx, cell, 0).x;

    if (occ > 1e-4f && t_exit > t_curr) {
      int k_start = max(k_next, max(0, int(ceil((t_curr - t_base) / ds))));
      for (int k = k_start; k < k_max; k++) {
        float t = t_base + float(k) * ds;
        if (t > t_exit) {
          k_next = k;
          break;
        }
        if (k == k_max - 1) {
          k_next = k_max;
        }

        float3 p_world = cam_pos + ray_dir * t;
        float3 p = (p_world - bmin) * inv_bsize;
        float dens_fast = (ray_diag == 8) ?
                              max(sample_3d_tricubic_r(density_tx, p, dens_sz, dens_inv_sz), 0.0f) :
                              max(texture(density_tx, p).x, 0.0f);
        float temp_fast = (ray_diag == 8) ?
                              max(sample_3d_tricubic_r(temperature_tx, p, dens_sz, dens_inv_sz), 0.0f) :
                              max(texture(temperature_tx, p).x, 0.0f);
        float flm_fast = (flame_int > 1e-5f) ?
                             ((ray_diag == 8) ?
                                  max(sample_3d_tricubic_r(flame_tx, p, dens_sz, dens_inv_sz), 0.0f) :
                                  max(texture(flame_tx, p).x, 0.0f)) :
                             0.0f;

        if (dens_fast < 1e-4f && temp_fast < 0.01f && flm_fast < 1e-4f) {
          continue;
        }

        /* Hardware trilinear on full-res volume keeps crisp tendril edges without 8-tap
         * density overhead; half-res shadow and scatter retain full C2 tricubic filtering. */
        float dens = dens_fast;
        float temp = temp_fast;
        float flm = flm_fast;

        if (dens < 4e-4f && temp < 0.05f && flm < 1e-4f) {
          continue;
        }

        /* Preserve razor-sharp wispy stem & lacy edge tendrils while trimming sub-1e-3 dust. */
        float dens_feathered = dens * smoothstep(0.0005f, 0.008f, dens);
        float sigma = dens_feathered * density_scale;
        float alpha_step = 1.0f - exp(-sigma * ds);
        float slice_att = (sigma > 1e-5f) ? (alpha_step / sigma) : ds;

        float ao_val = 1.0f;
        float sun_luma = 1.0f;
        if (alpha_step > 2e-4f) {
          float4 shad_opt = float4(0.0f);
          float3 scat = float3(0.0f);
          if (ray_diag == 9) {
            shad_opt = max(texture(shadow_tx, p), float4(0.0f));
            if (scatter_glow > 1e-4f) {
              scat = max(texture(scatter_tx, p).rgb, float3(0.0f));
            }
          }
          else if (scatter_glow > 1e-4f && shad_sz.x == scat_sz.x && shad_sz.y == scat_sz.y &&
              shad_sz.z == scat_sz.z)
          {
            /* Half-res shadow and scatter share identical volume dimensions: compute C2 tricubic
             * B-spline taps once for both textures. */
            float3 coord = p * shad_sz - 0.5f;
            float3 f = fract(coord);
            float3 coord0 = coord - f;
            float3 f2 = f * f;
            float3 f3 = f2 * f;
            float3 w0 = (1.0f / 6.0f) * (-f3 + 3.0f * f2 - 3.0f * f + 1.0f);
            float3 w1 = (1.0f / 6.0f) * (3.0f * f3 - 6.0f * f2 + 4.0f);
            float3 w2 = (1.0f / 6.0f) * (-3.0f * f3 + 3.0f * f2 + 3.0f * f + 1.0f);
            float3 w3 = (1.0f / 6.0f) * f3;
            float3 g0 = w0 + w1;
            float3 g1 = w2 + w3;
            float3 t0 = ((w1 / g0) - 0.5f + coord0) * shad_inv_sz;
            float3 t1 = ((w3 / g1) + 1.5f + coord0) * shad_inv_sz;

            float3 p000 = float3(t0.x, t0.y, t0.z);
            float3 p100 = float3(t1.x, t0.y, t0.z);
            float3 p010 = float3(t0.x, t1.y, t0.z);
            float3 p110 = float3(t1.x, t1.y, t0.z);
            float3 p001 = float3(t0.x, t0.y, t1.z);
            float3 p101 = float3(t1.x, t0.y, t1.z);
            float3 p011 = float3(t0.x, t1.y, t1.z);
            float3 p111 = float3(t1.x, t1.y, t1.z);

            float4 sx00 = mix(texture(shadow_tx, p100), texture(shadow_tx, p000), g0.x);
            float4 sx10 = mix(texture(shadow_tx, p110), texture(shadow_tx, p010), g0.x);
            float4 sx01 = mix(texture(shadow_tx, p101), texture(shadow_tx, p001), g0.x);
            float4 sx11 = mix(texture(shadow_tx, p111), texture(shadow_tx, p011), g0.x);
            shad_opt = max(mix(mix(sx11, sx01, g0.y), mix(sx10, sx00, g0.y), g0.z), float4(0.0f));

            float3 cx00 = mix(texture(scatter_tx, p100).rgb, texture(scatter_tx, p000).rgb, g0.x);
            float3 cx10 = mix(texture(scatter_tx, p110).rgb, texture(scatter_tx, p010).rgb, g0.x);
            float3 cx01 = mix(texture(scatter_tx, p101).rgb, texture(scatter_tx, p001).rgb, g0.x);
            float3 cx11 = mix(texture(scatter_tx, p111).rgb, texture(scatter_tx, p011).rgb, g0.x);
            scat = max(mix(mix(cx11, cx01, g0.y), mix(cx10, cx00, g0.y), g0.z), float3(0.0f));
          }
          else {
            shad_opt = max(sample_3d_tricubic_rgba(shadow_tx, p, shad_sz, shad_inv_sz),
                           float4(0.0f));
            scat = (scatter_glow > 1e-4f) ?
                       max(sample_3d_tricubic_rgb(scatter_tx, p, scat_sz, scat_inv_sz),
                           float3(0.0f)) :
                       float3(0.0f);
          }
          float sun_vis = exp(-shad_opt.r);
          float raw_ao = exp(-shad_opt.g);
          ao_val = max(mix(1.0f, raw_ao, clamp(smoke_color.w, 0.0f, 1.5f)), 0.03f);
          float3 shad_rgb = sun_col_int.rgb * (sun_col_int.w * sun_vis) +
                            amb_col_int.rgb * (amb_col_int.w * ao_val);

          /* Thin wispy trails stay semi-translucent charcoal-grey while thick anvil lobes are
           * deep velvety charcoal soot. */
          float soot_crust = smoothstep(0.18f, 1.80f, dens);
          float3 local_soot = mix(soot_col * 1.12f, soot_col * 0.45f, soot_crust);
          float3 smoke_lit = local_soot * shad_rgb;

          float crevice_boost = 0.08f + 2.20f * pow(1.0f - ao_val, 1.40f);
          sun_luma = clamp(dot(shad_rgb, float3(0.33f)), 0.0f, 1.0f);
          /* Allow internal core firelight (scatter_tx) to illuminate dark lower/mid anvil folds
           * even after their outer density crust cools, while sunlit outer crown stays dark soot. */
          float outer_cool_mask = (1.0f - 0.85f * smoothstep(0.15f, 0.52f, sun_luma)) *
                                  (1.0f - 0.78f * smoothstep(0.28f, 0.66f, ao_val)) *
                                  (0.45f + 0.55f * smoothstep(0.08f, 0.45f, temp));
          float3 scat_albedo = clamp(
              local_soot * 5.6f + float3(0.14f, 0.065f, 0.015f), float3(0.22f), float3(0.78f));
          float3 fire_scatter = scat * scat_albedo * float3(1.12f, 0.58f, 0.14f) *
                                (scatter_glow * crevice_boost * outer_cool_mask);
          accum_scatter += T * (smoke_lit + fire_scatter) * alpha_step;
        }

        /* Physically decoupled self-emission channel: mapped strictly from reaction rate (flm)
         * and temperature (temp) with existing transmittance T and slice_att; ZERO dependence on
         * AO, sun visibility, or light direction. */
        if (flame_int > 1e-5f) {
          float temp_gate_phys = smoothstep(0.62f, 1.55f, temp);
          float fire_phys_raw = max(flm * 1.50f, max(temp - 0.62f, 0.0f) * 0.82f * temp_gate_phys);
          float fire_phys = fire_phys_raw / (1.0f + 0.28f * fire_phys_raw);
          if (fire_phys > 1e-4f) {
            float3 bb_phys = ray_blackbody(temp * temp_scale) * (fire_phys * flame_int);
            accum_emiss += T * bb_phys * slice_att;
          }
        }

        /* Optional legacy stylized emission where AO & key sunlight chill outer thermal shell. */
        if (legacy_emiss && flame_int > 1e-5f) {
          float ao_outer = (ray_diag == 5 || ray_diag == 7 || ray_diag == 8) ?
                               0.0f :
                               smoothstep(0.16f, 0.52f, ao_val);
          float sun_outer = (ray_diag == 5 || ray_diag == 7 || ray_diag == 8) ?
                                0.0f :
                                smoothstep(0.12f, 0.46f, sun_luma);
          float flame_active = smoothstep(0.65f, 1.45f, flm) * (1.0f - 0.94f * ao_outer);
          float hot_core = smoothstep(2.60f, 4.60f, temp) * (1.0f - 0.96f * ao_outer);
          float exposed_outer = max(ao_outer, sun_outer * 0.90f);
          float chill_factor = exposed_outer * (1.0f - flame_active) * (1.0f - 0.28f * hot_core);
          float t_eff = temp * mix(1.0f, 0.10f, chill_factor);
          float temp_gate = smoothstep(0.62f, 1.55f, t_eff);
          float inner_crevice = (1.0f - chill_factor) * smoothstep(0.22f, 1.00f, dens_feathered);
          float late_cool = 1.0f - smoothstep(0.85f, 1.38f, temp);
          float ember_mask = smoothstep(0.22f, 0.68f, temp) * inner_crevice * late_cool;
          float ember_glow = ember_mask * 0.72f;
          float fire_raw = max(max(flm * 1.50f, max(t_eff - 0.62f, 0.0f) * 0.82f * temp_gate),
                               ember_glow);
          float fire = fire_raw / (1.0f + 0.28f * fire_raw);
          if (fire > 1e-4f) {
            float shell_cool = mix(
                1.0f, 0.10f, chill_factor * smoothstep(0.015f, 0.26f, dens_feathered));
            float outer_chilled = max(dens_feathered - 0.30f, 0.0f) * chill_factor *
                                  (1.0f - smoothstep(1.90f, 3.60f, t_eff));
            float cool_shield = shell_cool / (1.0f + 0.70f * outer_chilled);
            float bb_t = max(t_eff * temp_scale, 1.28f * ember_mask);
            float3 bb = ray_blackbody(bb_t) * (fire * flame_int * cool_shield);
            accum_emiss_legacy += T * bb * slice_att;
          }
        }

        T *= (1.0f - alpha_step);
        if (T < 0.01f) {
          T = 0.0f;
          break;
        }
      }
    }

    t_curr = max(t_curr, t_exit);
    if (t_max.x <= t_max.y && t_max.x <= t_max.z) {
      cell.x += step_dir.x;
      t_max.x += t_delta.x;
    }
    else if (t_max.y <= t_max.z) {
      cell.y += step_dir.y;
      t_max.y += t_delta.y;
    }
    else {
      cell.z += step_dir.z;
      t_max.z += t_delta.z;
    }
  }

  float alpha = clamp(1.0f - T, 0.0f, 1.0f);
  float3 out_rgb = accum_scatter + (legacy_emiss ? accum_emiss_legacy : accum_emiss);
  imageStore(color_img, texel, float4(out_rgb, alpha));
  imageStore(alpha_img, texel, float4(alpha, 0.0f, 0.0f, 1.0f));
  imageStore(emission_img, texel, float4(accum_emiss, alpha));
}
