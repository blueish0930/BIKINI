/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_non_divergent_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_mac_vorticity)

#include "gpu_shader_compositor_texture_utilities.glsl"

float load_curl_clamped(int x, int y, int2 c_sz)
{
  int2 p = clamp(int2(x, y), int2(0), max(c_sz - int2(1), int2(0)));
  return texture_load(curl_tx, p).x;
}

float load_abs_curl(int x, int y, int2 c_sz)
{
  return abs(load_curl_clamped(x, y, c_sz));
}

float load_obs_clamped(int x, int y, int2 c_sz)
{
  int2 p = clamp(int2(x, y), int2(0), max(c_sz - int2(1), int2(0)));
  return clamp(texture_load(obstacle_tx, p).x, 0.0f, 1.0f);
}

void main()
{
  int2 texel = int2(gl_GlobalInvocationID.xy);
  int2 out_sz = imageSize(out_face_img);
  if (any(greaterThanEqual(texel, out_sz))) {
    return;
  }

  int2 c_sz = texture_size(curl_tx);
  bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  bool open_y = (boundary_mode == 0);
  if (axis == 0 && !open_x && (texel.x == 0 || texel.x == out_sz.x - 1)) {
    imageStore(out_face_img, texel, float4(0.0f));
    return;
  }
  if (axis != 0 && !open_y && (texel.y == 0 || texel.y == out_sz.y - 1)) {
    imageStore(out_face_img, texel, float4(0.0f));
    return;
  }

  float force = 0.0f;
  float s_face = 0.0f;
  /* Since curl scales as O(1/H), its finite-difference gradient scales as O(1/H^2); keep
   * regularization proportional to 1/H^2 so vortex confinement stays crisp across Sim Scales. */
  float h_scale = max(float(c_sz.y), 32.0f);
  float eps_g = 0.25f / (h_scale * h_scale);

  if (axis == 0) {
    int i = texel.x;
    int j = texel.y;
    float gx = load_abs_curl(i, j, c_sz) - load_abs_curl(i - 1, j, c_sz);
    float gy = 0.25f * ((load_abs_curl(i - 1, j + 1, c_sz) + load_abs_curl(i, j + 1, c_sz)) -
                        (load_abs_curl(i - 1, j - 1, c_sz) + load_abs_curl(i, j - 1, c_sz)));
    float g_len = length(float2(gx, gy));
    float ny = (g_len > 1e-7f) ? (gy / (g_len + eps_g)) : 0.0f;
    float omega_f = 0.5f * (load_curl_clamped(i - 1, j, c_sz) + load_curl_clamped(i, j, c_sz));
    force = curl_strength * ny * omega_f;
    s_face = max(load_obs_clamped(i - 1, j, c_sz), load_obs_clamped(i, j, c_sz));
  }
  else {
    int i = texel.x;
    int j = texel.y;
    float gy = load_abs_curl(i, j, c_sz) - load_abs_curl(i, j - 1, c_sz);
    float gx = 0.25f * ((load_abs_curl(i + 1, j - 1, c_sz) + load_abs_curl(i + 1, j, c_sz)) -
                        (load_abs_curl(i - 1, j - 1, c_sz) + load_abs_curl(i - 1, j, c_sz)));
    float g_len = length(float2(gx, gy));
    float nx = (g_len > 1e-7f) ? (gx / (g_len + eps_g)) : 0.0f;
    float omega_f = 0.5f * (load_curl_clamped(i, j - 1, c_sz) + load_curl_clamped(i, j, c_sz));
    force = -curl_strength * nx * omega_f;
    s_face = max(load_obs_clamped(i, j - 1, c_sz), load_obs_clamped(i, j, c_sz));
  }

  force *= (1.0f - smoothstep(0.55f, 0.90f, s_face));
  float edge_dist = float(
      min(min(texel.x, out_sz.x - 1 - texel.x), min(texel.y, out_sz.y - 1 - texel.y)));
  force *= smoothstep(0.0f, 3.0f, edge_dist);

  float dv = clamp(force * timestep, -2.5f, 2.5f);
  float val = clamp(texture_load(face_tx, texel).x + dv, -80.0f, 80.0f);
  imageStore(out_face_img, texel, float4(val, 0.0f, 0.0f, 1.0f));
}
