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

/* Tetrahedral 4-tap prefilter spanning the 2x2x2 half-res cell prevents sub-Nyquist surface
 * aliasing against sharp full-res density cliffs. */
float sample_dens_prefiltered(float3 p, float3 dens_inv_sz)
{
  if (any(lessThan(p, float3(0.0f))) || any(greaterThan(p, float3(1.0f)))) {
    return 0.0f;
  }
  float3 e = 0.5f * dens_inv_sz;
  float d = 0.0f;
  d += sample_dens_bounded(p + float3(-e.x, -e.y, -e.z));
  d += sample_dens_bounded(p + float3( e.x,  e.y, -e.z));
  d += sample_dens_bounded(p + float3( e.x, -e.y,  e.z));
  d += sample_dens_bounded(p + float3(-e.x,  e.y,  e.z));
  return 0.25f * d;
}

float shadow_ign(int3 p)
{
  float2 q = float2(p.xy) + float2(float(p.z) * 5.588238f, float(p.z) * 3.17821f);
  return fract(52.9829189f * fract(dot(q, float2(0.06711056f, 0.00583715f))));
}

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  if (pyro_blocks[0] != 0xffffffffu) {
    /* Each 128-lane group covers two half-resolution bricks. */
    int3 lane = int3(gl_LocalInvocationID.xyz);
    uint brick = gl_WorkGroupID.y * 32u + gl_WorkGroupID.x * 2u + uint(lane.x >> 2);
    if (brick >= pyro_blocks[0]) {
      return;
    }
    uint word = pyro_blocks[4u + brick];
    int3 tile = int3(int(word & 1023u), int((word >> 10u) & 1023u), int(word >> 20u));
    texel = tile * 4 + int3(lane.x & 3, lane.y, lane.z);
  }
  int3 size = imageSize(light_shadow_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float3 uvw = (float3(texel) + 0.5f) / float3(size);
  float3 ldir = normalize(sun_dir_dens.xyz);
  float shadow_dens = max(sun_dir_dens.w, 0.0f);
  int3 dens_sz_i = max(textureSize(density_tx, 0), int3(1));
  float3 dens_inv_sz = 1.0f / float3(dens_sz_i);
  bool is_full_res = (size.x == dens_sz_i.x && size.y == dens_sz_i.y && size.z == dens_sz_i.z);

  float inv_vres = max(bounds_min_inv_vres.w, 1e-5f);
  float3 bsize = max(bounds_size_ao.xyz, float3(1e-5f));
  float3 inv_bsize = 1.0f / bsize;
  float3 ldir_local = ldir * inv_bsize;

  float center_d = is_full_res ? sample_dens_bounded(uvw) :
                                 sample_dens_prefiltered(uvw, dens_inv_sz);

  /* Directional key shadow raymarch: store smooth linear optical depth so raymarch applies
   * Beer-Lambert exp() AFTER C2 tricubic interpolation (eliminates Jensen / half-res rings). */
  float optical = 0.0f;
  float prev_t = 0.0f;
  const float max_dist = 0.85f;
  float jit = is_full_res ? 0.0f : (shadow_ign(texel) - 0.5f) * 0.25f;
  const int n_shad = 48;
  for (int i = 1; i <= n_shad; i++) {
    float u = clamp((float(i) + jit) / float(n_shad), 0.0f, 1.0f);
    float cur_t = u * u * max_dist;
    float ds = max(cur_t - prev_t, 0.0f);
    float mid_t = 0.5f * (prev_t + cur_t);
    float3 sp = uvw + ldir_local * mid_t;
    if (any(lessThan(sp, float3(0.0f))) || any(greaterThan(sp, float3(1.0f)))) {
      break;
    }
    float d_sp = sample_dens_bounded(sp);
    optical += d_sp * ds;
    prev_t = cur_t;
  }
  float sun_opt = optical * shadow_dens * 0.52f;

  /* World-space 3D Volumetric Crevice AO (using full-res virtual voxel spacing inv_vres). */
  float3 r0 = (2.0f * inv_vres) * inv_bsize;
  float3 r1 = (4.2f * inv_vres) * inv_bsize;
  float3 r2 = (8.8f * inv_vres) * inv_bsize;

  float ao_fine = 0.0f;
  ao_fine += sample_dens_bounded(uvw + float3(r0.x, 0.0f, 0.0f));
  ao_fine += sample_dens_bounded(uvw - float3(r0.x, 0.0f, 0.0f));
  ao_fine += sample_dens_bounded(uvw + float3(0.0f, r0.y, 0.0f));
  ao_fine += sample_dens_bounded(uvw - float3(0.0f, r0.y, 0.0f));
  ao_fine += sample_dens_bounded(uvw + float3(0.0f, 0.0f, r0.z));
  ao_fine += sample_dens_bounded(uvw - float3(0.0f, 0.0f, r0.z));
  ao_fine /= 6.0f;

  float ao_mid = 0.0f;
  ao_mid += sample_dens_bounded(uvw + float3(r1.x, 0.0f, 0.0f));
  ao_mid += sample_dens_bounded(uvw - float3(r1.x, 0.0f, 0.0f));
  ao_mid += sample_dens_bounded(uvw + float3(0.0f, r1.y, 0.0f));
  ao_mid += sample_dens_bounded(uvw - float3(0.0f, r1.y, 0.0f));
  ao_mid += sample_dens_bounded(uvw + float3(0.0f, 0.0f, r1.z));
  ao_mid += sample_dens_bounded(uvw - float3(0.0f, 0.0f, r1.z));
  ao_mid += 0.75f * sample_dens_bounded(uvw + float3(r2.x, r2.y, 0.0f) * 0.7071f);
  ao_mid += 0.75f * sample_dens_bounded(uvw + float3(-r2.x, r2.y, 0.0f) * 0.7071f);
  ao_mid += 0.75f * sample_dens_bounded(uvw + float3(0.0f, r2.y, r2.z) * 0.7071f);
  ao_mid += 0.75f * sample_dens_bounded(uvw + float3(0.0f, r2.y, -r2.z) * 0.7071f);
  ao_mid /= 9.0f;

  float crevice = max(ao_fine - center_d * 0.55f, 0.0f);
  float ao_occ = 0.55f * ao_mid + 0.75f * crevice;
  float ao_opt = ao_occ * shadow_dens * 0.018f;

  imageStore(light_shadow_img, texel, float4(sun_opt, ao_opt, 0.0f, 1.0f));
}
