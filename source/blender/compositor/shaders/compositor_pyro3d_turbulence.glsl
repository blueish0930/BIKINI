/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

#ifdef PYRO_VEL_F32
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_turbulence_f32)
#else
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_turbulence)
#endif

float3 turb_hash_grad(int3 p, float seed_off)
{
  uint n = uint(p.x) * 374761393u + uint(p.y) * 668265263u + uint(p.z) * 2147483647u +
           uint(int(round(seed_off * 131.0f))) * 1597334677u;
  n = (n ^ (n >> 13u)) * 1274126177u;
  n = n ^ (n >> 16u);
  uint h = n & 15u;
  float s0 = ((h & 1u) == 0u) ? 1.0f : -1.0f;
  float s1 = ((h & 2u) == 0u) ? 1.0f : -1.0f;
  if (h < 4u) {
    return float3(s0, s1, 0.0f);
  }
  if (h < 8u) {
    return float3(s0, 0.0f, s1);
  }
  if (h < 12u) {
    return float3(0.0f, s0, s1);
  }
  return float3((h == 12u) ? 1.0f : -1.0f, (h < 14u) ? 1.0f : -1.0f, 0.0f);
}

/* Analytical C2 quintic Perlin gradient (dx, dy, dz) in a single lattice pass. */
float3 turb_noise_grad(float3 p, float seed_off)
{
  int3 i = int3(floor(p));
  float3 f = fract(p);
  float3 f2 = f * f;
  float3 u = f2 * f * (f * (f * 6.0f - 15.0f) + 10.0f);
  float3 du = 30.0f * f2 * (f * (f - 2.0f) + 1.0f);

  float3 g000 = turb_hash_grad(i + int3(0, 0, 0), seed_off);
  float3 g100 = turb_hash_grad(i + int3(1, 0, 0), seed_off);
  float3 g010 = turb_hash_grad(i + int3(0, 1, 0), seed_off);
  float3 g110 = turb_hash_grad(i + int3(1, 1, 0), seed_off);
  float3 g001 = turb_hash_grad(i + int3(0, 0, 1), seed_off);
  float3 g101 = turb_hash_grad(i + int3(1, 0, 1), seed_off);
  float3 g011 = turb_hash_grad(i + int3(0, 1, 1), seed_off);
  float3 g111 = turb_hash_grad(i + int3(1, 1, 1), seed_off);

  float v000 = dot(g000, f - float3(0.0f, 0.0f, 0.0f));
  float v100 = dot(g100, f - float3(1.0f, 0.0f, 0.0f));
  float v010 = dot(g010, f - float3(0.0f, 1.0f, 0.0f));
  float v110 = dot(g110, f - float3(1.0f, 1.0f, 0.0f));
  float v001 = dot(g001, f - float3(0.0f, 0.0f, 1.0f));
  float v101 = dot(g101, f - float3(1.0f, 0.0f, 1.0f));
  float v011 = dot(g011, f - float3(0.0f, 1.0f, 1.0f));
  float v111 = dot(g111, f - float3(1.0f, 1.0f, 1.0f));

  float3 gx00 = mix(g000, g100, u.x);
  float3 gx10 = mix(g010, g110, u.x);
  float3 gx01 = mix(g001, g101, u.x);
  float3 gx11 = mix(g011, g111, u.x);
  float3 grad_g = mix(mix(gx00, gx10, u.y), mix(gx01, gx11, u.y), u.z);

  float k0 = v100 - v000;
  float k1 = v010 - v000;
  float k2 = v001 - v000;
  float k3 = v000 - v100 - v010 + v110;
  float k4 = v000 - v010 - v001 + v011;
  float k5 = v000 - v100 - v001 + v101;
  float k6 = -v000 + v100 + v010 - v110 + v001 - v101 - v011 + v111;

  float dfdx = (k0 + u.y * k3 + u.z * k5 + u.y * u.z * k6) * du.x;
  float dfdy = (k1 + u.x * k3 + u.z * k4 + u.x * u.z * k6) * du.y;
  float dfdz = (k2 + u.y * k4 + u.x * k5 + u.x * u.y * k6) * du.z;
  return grad_g + float3(dfdx, dfdy, dfdz);
}

float3 turb_curl(float3 p, float seed_off)
{
  float3 dPx = turb_noise_grad(p + float3(17.3f, 0.0f, 0.0f), seed_off + 1.0f);
  float3 dPy = turb_noise_grad(p + float3(0.0f, 43.1f, 0.0f), seed_off + 13.0f);
  float3 dPz = turb_noise_grad(p + float3(0.0f, 0.0f, 71.7f), seed_off + 29.0f);
  return float3(dPz.y - dPy.z, dPx.z - dPz.x, dPy.x - dPx.y);
}

float3 turb_rot_oct(float3 p)
{
  /* Exact orthonormal SO(3) rotation (quaternion (2, 5, -2, 4)/7) to avoid axis alignment. */
  const float inv49 = 1.0f / 49.0f;
  return float3(dot(float3(9.0f, -36.0f, 32.0f), p),
                dot(float3(-4.0f, -33.0f, -36.0f), p),
                dot(float3(48.0f, 4.0f, -9.0f), p)) *
         inv49;
}

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = imageSize(velocity_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float3 v = texelFetch(velocity_tx, texel, 0).xyz;
  float strength_dt = turb_params.x;
  float scale = max(turb_params.y, 0.05f);
  float roughness = clamp(turb_params.z, 0.0f, 1.0f);
  float time_val = turb_params.w;

  /* Houdini Control Field behavior: binary/threshold gate (~0.01) so outer thin wispy
   * tendrils receive full swirling detail instead of being damped down to 2%. */
  float ctrl = 1.0f;
  if (control_mode != 0) {
    float cval = texelFetch(control_tx, texel, 0).x;
    ctrl = smoothstep(0.004f, 0.16f, cval) * (0.85f + 0.25f * smoothstep(0.16f, 2.0f, cval));
  }
  if (ctrl <= 1e-4f || abs(strength_dt) <= 1e-7f) {
    imageStore(velocity_img, texel, float4(v, 0.0f));
    return;
  }

  float inv_vres = max(origin_inv_vres.w, 1e-5f);
  float vres = 1.0f / inv_vres;
  float3 pos = origin_inv_vres.xyz + (float3(texel) + 0.5f) * inv_vres;
  float3 flow = float3(0.0f, -time_val * 0.55f, time_val * 0.31f);
  float3 p_base = pos * scale + flow;
  float3 shift = float3(0.0f);

  /* Cumulative SO(3) frame so curl(psi(R*x)) transformed back by R^T stays strictly div-free. */
  const float inv49 = 1.0f / 49.0f;
  const float3 s0 = float3(9.0f, -36.0f, 32.0f) * inv49;
  const float3 s1 = float3(-4.0f, -33.0f, -36.0f) * inv49;
  const float3 s2 = float3(48.0f, 4.0f, -9.0f) * inv49;
  float3 r0 = float3(1.0f, 0.0f, 0.0f);
  float3 r1 = float3(0.0f, 1.0f, 0.0f);
  float3 r2 = float3(0.0f, 0.0f, 1.0f);

  float f_nyq = 0.42f / inv_vres;
  float freq = scale;

  float3 curl_acc = float3(0.0f);
  float amp = 1.0f;
  float norm2_sum = 0.0f;
  int max_oct = (vres >= 192.0f) ? min(clamp(octaves, 1, 6) + 1, 7) : clamp(octaves, 1, 6);
  for (int i = 0; i < max_oct; i++) {
    float nyq_fade = 1.0f - smoothstep(f_nyq * 0.78f, f_nyq, freq);
    if (nyq_fade <= 1e-4f) {
      break;
    }
    float w = amp * nyq_fade;
    float3 p_oct = float3(dot(r0, p_base), dot(r1, p_base), dot(r2, p_base)) + shift;
    float3 c_raw = turb_curl(p_oct, float(i) * 7.0f);
    float3 c_world = r0 * c_raw.x + r1 * c_raw.y + r2 * c_raw.z;
    curl_acc += c_world * w;
    norm2_sum += w * w;
    p_base *= 1.90f;
    shift = turb_rot_oct(shift) * 1.90f + float3(11.3f, 23.7f, 37.9f);
    float3 nr0 = s0.x * r0 + s0.y * r1 + s0.z * r2;
    float3 nr1 = s1.x * r0 + s1.y * r1 + s1.z * r2;
    float3 nr2 = s2.x * r0 + s2.y * r1 + s2.z * r2;
    r0 = nr0;
    r1 = nr1;
    r2 = nr2;
    freq *= 1.90f;
    amp *= clamp(roughness, 0.0f, 0.85f);
  }
  if (norm2_sum > 1e-6f) {
    curl_acc *= inversesqrt(norm2_sum);
  }

  v += curl_acc * (strength_dt * ctrl * 0.65f);
  imageStore(velocity_img, texel, float4(v, 0.0f));
}
