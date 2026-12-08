/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro_light_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro_light)

#include "gpu_shader_compositor_texture_utilities.glsl"

float bilerp_uv_scalar(sampler2D sam, float2 uv)
{
  if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f) {
    return 0.0f;
  }
  int2 sz = texture_size(sam);
  float2 pos = clamp(uv * float2(sz) - 0.5f, float2(0.0f), float2(sz - int2(1)));
  int2 i0 = int2(floor(pos));
  int2 i1 = min(i0 + int2(1), sz - int2(1));
  float2 f = pos - float2(i0);
  float a = texture_load(sam, i0).x;
  float b = texture_load(sam, int2(i1.x, i0.y)).x;
  float c = texture_load(sam, int2(i0.x, i1.y)).x;
  float d = texture_load(sam, i1).x;
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

/* Physically inspired Houdini Pyro blackbody ramp: deep ember -> vivid pyro orange ->
 * incandescent golden-white core without premature pastel desaturation. */
float3 blackbody_color(float t)
{
  float k = max(t, 0.0f);
  if (k > 3.0f) {
    k = 3.0f + log(1.0f + (k - 3.0f)) * 0.90f;
  }
  float3 c0 = float3(0.0f, 0.0f, 0.0f);
  float3 c1 = float3(0.45f, 0.015f, 0.001f);
  float3 c2 = float3(1.25f, 0.140f, 0.004f);
  float3 c3 = float3(2.40f, 0.560f, 0.032f);
  float3 c4 = float3(4.20f, 1.850f, 0.240f);
  float3 c5 = float3(7.50f, 5.400f, 2.350f);

  if (k < 0.35f) {
    return mix(c0, c1, k / 0.35f);
  }
  if (k < 0.85f) {
    return mix(c1, c2, (k - 0.35f) / 0.50f);
  }
  if (k < 1.45f) {
    return mix(c2, c3, (k - 0.85f) / 0.60f);
  }
  if (k < 2.25f) {
    return mix(c3, c4, (k - 1.45f) / 0.80f);
  }
  if (k < 3.40f) {
    return mix(c4, c5, (k - 2.25f) / 1.15f);
  }
  return c5 + float3(0.85f, 0.72f, 0.45f) * min(k - 3.40f, 2.0f);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 c_sz = imageSize(color_img);
  int2 a_sz = imageSize(alpha_img);
  int2 max_sz = max(c_sz, a_sz);
  if (any(greaterThanEqual(texel, max_sz))) {
    return;
  }

  float2 uv = (float2(texel) + 0.5f) / float2(max(max_sz, int2(1)));
  float dens = max(texture_load(density_tx, texel).x, 0.0f);
  float temp = max(texture_load(temperature_tx, texel).x, 0.0f);
  float flm = max(texture_load(flame_tx, texel).x, 0.0f);

  float dir_len = length(light_direction);
  float2 ldir = (dir_len > 1e-6f) ? (light_direction / dir_len) : float2(0.7071f, 0.7071f);
  float2 inv_sz = 1.0f / float2(max(max_sz, int2(1)));
  float2 iso_scale = float2(float(max_sz.y) / float(max(max_sz.x, 1)), 1.0f);

  /* 1. Directional self-shadowing (quadratic-step raymarch + multi-scatter Beer-Powder). */
  int num_steps = clamp(steps, 1, 64);
  float march_uv = 0.30f;
  float optical_dir = 0.0f;
  float prev_t = 0.0f;
  for (int i = 1; i <= num_steps; i++) {
    float u = float(i) / float(num_steps);
    float cur_t = u * u * march_uv;
    float mid_t = 0.5f * (prev_t + cur_t);
    float seg_w = (cur_t - prev_t) / march_uv;
    float2 p_uv = uv + ldir * mid_t * iso_scale;
    optical_dir += max(bilerp_uv_scalar(density_tx, p_uv), 0.0f) * seg_w;
    prev_t = cur_t;
  }

  float sd = max(shadow_density, 0.0f);
  float t_direct = exp(-sd * optical_dir * 5.6f);
  float t_multi = exp(-sd * optical_dir * 1.35f);
  float direct_light = 0.72f * t_direct + 0.28f * t_multi;

  /* Multi-scale 2.5D volumetric normal + cauliflower lobe relief from density & temperature. */
  float2 g_fine = float2(
      bilerp_uv_scalar(density_tx, uv - float2(inv_sz.x * 1.5f, 0.0f)) -
          bilerp_uv_scalar(density_tx, uv + float2(inv_sz.x * 1.5f, 0.0f)),
      bilerp_uv_scalar(density_tx, uv - float2(0.0f, inv_sz.y * 1.5f)) -
          bilerp_uv_scalar(density_tx, uv + float2(0.0f, inv_sz.y * 1.5f)));
  float d_med_l = bilerp_uv_scalar(density_tx, uv - float2(inv_sz.x * 5.5f, 0.0f));
  float d_med_r = bilerp_uv_scalar(density_tx, uv + float2(inv_sz.x * 5.5f, 0.0f));
  float d_med_b = bilerp_uv_scalar(density_tx, uv - float2(0.0f, inv_sz.y * 5.5f));
  float d_med_t = bilerp_uv_scalar(density_tx, uv + float2(0.0f, inv_sz.y * 5.5f));
  float2 g_med = float2(d_med_l - d_med_r, d_med_b - d_med_t);
  float d_med_avg = 0.25f * (d_med_l + d_med_r + d_med_b + d_med_t);

  float d_mac_l = bilerp_uv_scalar(density_tx, uv - float2(inv_sz.x * 15.0f, 0.0f));
  float d_mac_r = bilerp_uv_scalar(density_tx, uv + float2(inv_sz.x * 15.0f, 0.0f));
  float d_mac_b = bilerp_uv_scalar(density_tx, uv - float2(0.0f, inv_sz.y * 15.0f));
  float d_mac_t = bilerp_uv_scalar(density_tx, uv + float2(0.0f, inv_sz.y * 15.0f));
  float2 g_macro = float2(d_mac_l - d_mac_r, d_mac_b - d_mac_t);
  float d_mac_avg = 0.25f * (d_mac_l + d_mac_r + d_mac_b + d_mac_t);

  float2 g_temp = float2(
      bilerp_uv_scalar(temperature_tx, uv - float2(inv_sz.x * 5.0f, 0.0f)) -
          bilerp_uv_scalar(temperature_tx, uv + float2(inv_sz.x * 5.0f, 0.0f)),
      bilerp_uv_scalar(temperature_tx, uv - float2(0.0f, inv_sz.y * 5.0f)) -
          bilerp_uv_scalar(temperature_tx, uv + float2(0.0f, inv_sz.y * 5.0f)));

  float2 grad_d = 0.34f * g_fine + 0.40f * g_med + 0.26f * g_macro;
  float lobe_contrast = (dens - d_med_avg) * 0.58f + (d_med_avg - d_mac_avg) * 0.42f;
  float edge_soft = smoothstep(0.15f, 1.15f, dens);
  float crease = clamp(0.86f + lobe_contrast * 1.15f * edge_soft, 0.36f, 1.14f);
  float3 vol_nrm = normalize(float3((grad_d * 3.4f + g_temp * 1.05f) * mix(0.45f, 1.15f, edge_soft),
                                    0.36f + 0.16f * clamp(dens, 0.0f, 1.5f)));
  float3 light_3d = normalize(float3(ldir * 0.85f, 0.52f));
  float ndotl = clamp(dot(vol_nrm, light_3d) * 0.5f + 0.5f, 0.0f, 1.0f);
  float ridge = (0.30f + 0.84f * pow(ndotl, 1.30f)) * crease;

  /* 2. 12-direction staggered multi-scale volumetric AO + internal fire-to-smoke scatter. */
  float ao_sum = 0.0f;
  float3 scatter_sum = float3(0.0f);
  float scatter_uv = 0.26f;
  bool do_ao_scatter = (dens > 1e-4f) && (ao_strength > 1e-4f || scatter_glow > 1e-4f);
  if (do_ao_scatter) {
    for (int k = 0; k < 12; k++) {
      float ray_od = 0.0f;
      float r_prev = 0.0f;
      for (int j = 1; j <= 5; j++) {
        float ang = (float(k) + 0.5f * float(j & 1)) * 0.52359877559f;
        float2 rdir = float2(cos(ang), sin(ang)) * iso_scale;
        float u = float(j) * 0.20f;
        float r_cur = u * u * scatter_uv;
        float r_mid = 0.5f * (r_prev + r_cur);
        float w = (r_cur - r_prev) / scatter_uv;
        float2 p_uv = uv + rdir * r_mid;
        float s_dens = max(bilerp_uv_scalar(density_tx, p_uv), 0.0f);
        ray_od += s_dens * w;

        if (scatter_glow > 1e-4f && flame_intensity > 1e-4f) {
          float s_flm = max(bilerp_uv_scalar(flame_tx, p_uv), 0.0f);
          float s_tmp = max(bilerp_uv_scalar(temperature_tx, p_uv), 0.0f);
          float s_gas = 1.0f - exp(-s_dens * 3.0f);
          float s_tfire = smoothstep(0.65f, 2.50f, s_tmp) * s_gas;
          float s_fire = max(s_flm * s_gas * 0.90f, s_tfire * pow(max(s_tfire, 0.0f), 0.70f));
          if (s_fire > 1e-4f) {
            float atten = exp(-sd * ray_od * 0.90f) / (1.0f + 1.80f * u);
            scatter_sum += blackbody_color(max(s_tmp * 0.85f, s_flm * 1.15f)) *
                           (s_fire * atten * w);
          }
        }
        r_prev = r_cur;
      }
      ao_sum += exp(-sd * ray_od * 3.2f);
    }
  }
  float ao = do_ao_scatter ? (ao_sum * (1.0f / 12.0f)) : 1.0f;
  float ao_crevice = clamp(ao * mix(0.68f, 1.12f, clamp((crease - 0.42f) / 0.76f, 0.0f, 1.0f)),
                           0.0f,
                           1.0f);
  float3 scatter_rgb = do_ao_scatter ? (scatter_sum * ((1.0f / 12.0f) * max(scatter_glow, 0.0f) *
                                                       max(flame_intensity, 0.0f) * 1.45f)) :
                                       float3(0.0f);

  /* 3. Dense opaque billowing charcoal smoke + shadowed crevices + internal fire scatter. */
  float extinction = max(sd, 0.4f) * 2.1f;
  float smoke_alpha = 1.0f - exp(-dens * extinction);
  float ao_shaped = 0.10f + 0.90f * pow(ao_crevice, 1.35f);
  float soot_albedo = mix(0.90f, 0.58f, smoothstep(0.90f, 2.80f, dens));
  float3 shadow_tint = smoke_color.rgb * float3(0.05f, 0.046f, 0.044f);
  float3 sky_tint = smoke_color.rgb * (float3(0.45f, 0.48f, 0.53f) * soot_albedo);
  float3 key_tint = smoke_color.rgb * (float3(1.38f, 1.28f, 1.14f) * soot_albedo);
  float3 amb_light = mix(shadow_tint, sky_tint, mix(1.0f, ao_shaped, clamp(ao_strength, 0.0f, 1.0f)));
  float3 scatter_albedo = mix(max(smoke_color.rgb, float3(0.24f, 0.16f, 0.10f)),
                              float3(0.75f, 0.42f, 0.18f),
                              0.45f);
  float3 smoke_rgb = (amb_light + key_tint * (direct_light * ridge) +
                      scatter_rgb * scatter_albedo) *
                     smoke_alpha;

  /* 4. Incandescent volumetric blackbody emission: hot dense core glows outward while cooled
   *    exposed outer lobes turn into opaque charcoal soot (no outer-edge halo). */
  float local_opt = 1.0f - exp(-dens * 2.4f);
  float t_fire = smoothstep(0.42f, 2.35f, temp) * local_opt;
  float fire_emit = max(flm * local_opt * 0.90f, t_fire * pow(max(t_fire, 0.0f), 0.70f));
  float core_luma = clamp((temp - 1.25f) * 0.65f, 0.0f, 1.0f);
  float cool_factor = smoothstep(1.90f, 0.45f, temp);
  float emit_vis = mix(1.0f, 0.36f, cool_factor * clamp(0.40f + 0.60f * ao_crevice, 0.0f, 1.0f));
  float inner_mask = clamp(1.0f - exp(-dens * 1.25f), 0.0f, 1.0f);
  float vol_depth = mix(0.28f + 0.72f * inner_mask, 1.0f, core_luma);
  float heat = max(temp * 0.85f, flm * 1.15f);
  float3 flame_rgb = blackbody_color(heat) *
                     (fire_emit * vol_depth * emit_vis * max(flame_intensity, 0.0f));

  float out_alpha = clamp(smoke_alpha + clamp(fire_emit * 0.90f, 0.0f, 1.0f) * (1.0f - smoke_alpha),
                          0.0f,
                          1.0f);
  float fire_cover = clamp(fire_emit * emit_vis * 0.85f, 0.0f, 1.0f);
  float3 out_rgb = smoke_rgb * (1.0f - fire_cover * 0.72f) + flame_rgb;

  if (all(lessThan(texel, c_sz))) {
    imageStore(color_img, texel, float4(out_rgb, out_alpha));
  }
  if (all(lessThan(texel, a_sz))) {
    imageStore(alpha_img, texel, float4(out_alpha, 0.0f, 0.0f, 1.0f));
  }
}
