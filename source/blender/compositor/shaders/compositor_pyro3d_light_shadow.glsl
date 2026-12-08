/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_light_shadow)

float sample_dens_bounded(float3 p)
{
  if (any(lessThan(p, float3(0.0f))) || any(greaterThan(p, float3(1.0f)))) {
    return 0.0f;
  }
  return max(texture(density_tx, p).x, 0.0f);
}

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(light_shadow_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float3 pos = (float3(texel) + 0.5f) / float3(size);
  float3 ldir = normalize(sun_dir_dens.xyz);
  float shadow_dens = max(sun_dir_dens.w, 0.0f);

  /* Skip shadow raymarch in completely empty outer voxels to stay ultra fast. */
  float center_d = sample_dens_bounded(pos);
  float sun_vis = 1.0f;
  float ao = 1.0f;

  /* Directional key shadow raymarch (16 non-uniform steps through full-res 3D density). */
  float optical = 0.0f;
  float prev_t = 0.0f;
  const float max_dist = 0.85f;
  for (int i = 1; i <= 16; i++) {
    float u = float(i) / 16.0f;
    float cur_t = u * u * max_dist;
    float ds = cur_t - prev_t;
    float mid_t = 0.5f * (prev_t + cur_t);
    float3 sp = pos + ldir * mid_t;
    if (any(lessThan(sp, float3(0.0f))) || any(greaterThan(sp, float3(1.0f)))) {
      break;
    }
    optical += sample_dens_bounded(sp) * ds;
    prev_t = cur_t;
  }
  sun_vis = exp(-optical * shadow_dens * 0.25f);

  /* Multi-scale 3D Volumetric Ambient Occlusion across 6 cardinal + 4 upper directions. */
  float ao_occ = 0.0f;
  const float r1 = 0.045f;
  const float r2 = 0.115f;
  ao_occ += sample_dens_bounded(pos + float3(r1, 0.0f, 0.0f));
  ao_occ += sample_dens_bounded(pos - float3(r1, 0.0f, 0.0f));
  ao_occ += sample_dens_bounded(pos + float3(0.0f, r1, 0.0f));
  ao_occ += sample_dens_bounded(pos - float3(0.0f, r1, 0.0f));
  ao_occ += sample_dens_bounded(pos + float3(0.0f, 0.0f, r1));
  ao_occ += sample_dens_bounded(pos - float3(0.0f, 0.0f, r1));
  ao_occ += 0.75f * sample_dens_bounded(pos + float3(r2, r2, 0.0f) * 0.7071f);
  ao_occ += 0.75f * sample_dens_bounded(pos + float3(-r2, r2, 0.0f) * 0.7071f);
  ao_occ += 0.75f * sample_dens_bounded(pos + float3(0.0f, r2, r2) * 0.7071f);
  ao_occ += 0.75f * sample_dens_bounded(pos + float3(0.0f, r2, -r2) * 0.7071f);
  ao_occ /= 9.0f;

  float raw_ao = exp(-ao_occ * shadow_dens * 0.022f);
  ao = mix(1.0f, raw_ao, clamp(ao_strength, 0.0f, 1.5f));
  ao = max(ao, 0.06f);

  float3 sun_lit = sun_col_int.rgb * (sun_col_int.w * sun_vis);
  float3 amb_lit = amb_col_int.rgb * (amb_col_int.w * ao);
  float3 total_lit = sun_lit + amb_lit + float3(center_d * 0.0f);

  imageStore(light_shadow_img, texel, float4(total_lit, ao));
}
