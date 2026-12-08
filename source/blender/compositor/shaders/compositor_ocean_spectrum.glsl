/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_ocean_spectrum_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_ocean_spectrum)

float2 hash_gauss(int2 coord, int s)
{
  uint h1 = uint(coord.x) * 374761393u + uint(coord.y) * 668265263u + uint(s) * 2246822519u + 1u;
  h1 = (h1 ^ (h1 >> 13u)) * 1274126177u;
  h1 = h1 ^ (h1 >> 16u);

  uint h2 = uint(coord.x) * 668265263u + uint(coord.y) * 2147483647u + uint(s) * 3266489917u + 7u;
  h2 = (h2 ^ (h2 >> 13u)) * 1274126177u;
  h2 = h2 ^ (h2 >> 16u);

  float u1 = max(float(h1 & 0x00FFFFFFu) / 16777216.0f, 1e-6f);
  float u2 = float(h2 & 0x00FFFFFFu) / 16777216.0f;
  float r = sqrt(-2.0f * log(u1));
  float theta = 6.28318530718f * u2;
  return float2(r * cos(theta), r * sin(theta));
}

float spectrum_amplitude(float2 k_vec, float L, float V, float2 wind_dir, float d, int spec_model)
{
  float k = length(k_vec);
  if (k < 1e-5f) {
    return 0.0f;
  }
  const float g = 9.81f;
  float2 k_hat = k_vec / k;
  float kw = dot(k_hat, wind_dir);
  float kw2 = kw * kw;
  /* Suppress waves moving against the wind slightly. */
  float dir_factor = (kw < 0.0f) ? (kw2 * 0.25f) : kw2;

  float k2 = k * k;
  float k4 = k2 * k2;
  float L_wind = (V * V) / g;

  /* Phillips base spectrum. */
  float phillips = exp(-1.0f / max(k2 * L_wind * L_wind, 1e-6f)) / max(k4, 1e-8f);
  /* Small-wave capillary damping. */
  float l_small = L * 0.001f;
  phillips *= exp(-k2 * l_small * l_small);

  float energy = phillips * dir_factor;
  if (spec_model == 0) {
    /* JONSWAP peak enhancement around peak frequency omega_p. */
    float omega = sqrt(g * k * tanh(min(k * max(d, 0.5f), 20.0f)));
    float omega_p = 0.877f * g / max(V, 0.1f);
    float sigma = (omega <= omega_p) ? 0.07f : 0.09f;
    float r_exp = (omega - omega_p) / max(sigma * omega_p, 1e-4f);
    float peak_gamma = pow(3.3f, exp(-0.5f * r_exp * r_exp));
    energy *= peak_gamma;
  }

  float dk = (6.28318530718f / max(L, 1.0f));
  return sqrt(max(energy, 0.0f) * dk * dk * 0.5f);
}

float2 cmul(float2 a, float2 b)
{
  return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 size = imageSize(spectrum_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  /* Unshifted FFT frequency coordinates: [0..N/2-1, -N/2..-1]. */
  int2 n_pos = texel;
  if (n_pos.x >= size.x / 2) {
    n_pos.x -= size.x;
  }
  if (n_pos.y >= size.y / 2) {
    n_pos.y -= size.y;
  }

  float L = max(patch_size, 1.0f);
  float2 k_vec = float2(n_pos) * (6.28318530718f / L);
  float2 wind_dir = float2(cos(wind_direction), sin(wind_direction));

  float amp_pos = spectrum_amplitude(k_vec, L, max(wind_speed, 0.1f), wind_dir, depth, model);
  float amp_neg = spectrum_amplitude(-k_vec, L, max(wind_speed, 0.1f), wind_dir, depth, model);

  float scale_factor = max(chop, 0.0f) * float(size.x) * 0.25f;
  float2 h0_pos = hash_gauss(n_pos, seed) * (amp_pos * scale_factor);
  float2 h0_neg = hash_gauss(-n_pos, seed) * (amp_neg * scale_factor);
  float2 h0_neg_conj = float2(h0_neg.x, -h0_neg.y);

  const float g = 9.81f;
  float k = length(k_vec);
  float omega = sqrt(g * k * tanh(min(k * max(depth, 0.5f), 20.0f)));
  float phase = omega * time_val;
  float2 exp_pos = float2(cos(phase), sin(phase));
  float2 exp_neg = float2(exp_pos.x, -exp_pos.y);

  /* Hermitian-symmetric time-evolved spectrum H(k, t). */
  float2 ht = cmul(h0_pos, exp_pos) + cmul(h0_neg_conj, exp_neg);
  imageStore(spectrum_img, texel, float4(ht.x, ht.y, h0_pos.x, h0_pos.y));
}
