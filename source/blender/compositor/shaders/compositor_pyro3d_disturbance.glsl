/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"
#include "gpu_shader_pyro_blocks_lib.glsl"

#if defined(PYRO_MAKE_TILE)
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_hat_tile)
#elif defined(PYRO_USE_TILE)
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_disturbance_tile)
#elif defined(PYRO_VEL_F32)
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_disturbance_f32)
#else
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_disturbance)
#endif

float dist_to_hat(float u)
{
  u = clamp(u, 0.0f, 1.0f);
  return (u <= 0.5f) ? (sqrt(2.0f * u) - 1.0f) : (1.0f - sqrt(2.0f - 2.0f * u));
}

float3 dist_rand3(int3 g, uint s)
{
  uint n = uint(g.x) * 374761393u + uint(g.y) * 668265263u + uint(g.z) * 2147483647u +
           s * 1597334677u;
  n = (n ^ (n >> 13u)) * 1274126177u;
  n = n ^ (n >> 16u);
  uint n2 = n * 2246822519u + 3266489917u;
  n2 = (n2 ^ (n2 >> 13u)) * 1274126177u;
  n2 = n2 ^ (n2 >> 16u);
  uint n3 = n2 * 668265263u + 374761393u;
  n3 = (n3 ^ (n3 >> 13u)) * 1274126177u;
  n3 = n3 ^ (n3 >> 16u);
  return float3(float(n & 0x00FFFFFFu), float(n2 & 0x00FFFFFFu), float(n3 & 0x00FFFFFFu)) /
         16777215.0f;
}

float3 dist_hat3(int3 g, uint s)
{
  float3 r = dist_rand3(g, s);
  return float3(dist_to_hat(r.x), dist_to_hat(r.y), dist_to_hat(r.z));
}

#ifdef PYRO_MAKE_TILE
void main()
{
  int3 id = int3(gl_GlobalInvocationID.xyz);
  imageStore(tile_img, id, float4(dist_hat3(id, 4096u), 0.0f));
}
#else
float3 dist_hash_grad(int3 p, float seed_off)
{
  uint n = uint(p.x) * 374761393u + uint(p.y) * 668265263u + uint(p.z) * 2147483647u +
           uint(int(round(seed_off * 131.0f))) * 1597334677u;
  n = (n ^ (n >> 13u)) * 1274126177u;
  n = n ^ (n >> 16u);
  uint h = n & 15u;
  /* Signed components of the original 16 gradients, encoded as two bit planes. */
  uint bit_h = 1u << h;
  float gx = ((0x1055u & bit_h) != 0u ? 1.0f : 0.0f) -
             ((0xe0aau & bit_h) != 0u ? 1.0f : 0.0f);
  float gy = ((0x3503u & bit_h) != 0u ? 1.0f : 0.0f) -
             ((0xca0cu & bit_h) != 0u ? 1.0f : 0.0f);
  float gz = ((0x0330u & bit_h) != 0u ? 1.0f : 0.0f) -
             ((0x0cc0u & bit_h) != 0u ? 1.0f : 0.0f);
  return float3(gx, gy, gz);
}

float3 dist_noise_grad(float3 p, float seed_off)
{
  int3 i = int3(floor(p));
  float3 f = fract(p);
  float3 f2 = f * f;
  float3 u = f2 * f * (f * (f * 6.0f - 15.0f) + 10.0f);
  float3 du = 30.0f * f2 * (f * (f - 2.0f) + 1.0f);

  float3 g000 = dist_hash_grad(i + int3(0, 0, 0), seed_off);
  float3 g100 = dist_hash_grad(i + int3(1, 0, 0), seed_off);
  float3 g010 = dist_hash_grad(i + int3(0, 1, 0), seed_off);
  float3 g110 = dist_hash_grad(i + int3(1, 1, 0), seed_off);
  float3 g001 = dist_hash_grad(i + int3(0, 0, 1), seed_off);
  float3 g101 = dist_hash_grad(i + int3(1, 0, 1), seed_off);
  float3 g011 = dist_hash_grad(i + int3(0, 1, 1), seed_off);
  float3 g111 = dist_hash_grad(i + int3(1, 1, 1), seed_off);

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

float3 dist_rot_oct(float3 p)
{
  const float inv49 = 1.0f / 49.0f;
  return float3(dot(float3(9.0f, -36.0f, 32.0f), p),
                dot(float3(-4.0f, -33.0f, -36.0f), p),
                dot(float3(48.0f, 4.0f, -9.0f), p)) *
         inv49;
}

float3 dist_rot_oct_inv(float3 c)
{
  const float inv49 = 1.0f / 49.0f;
  return float3(dot(float3(9.0f, -4.0f, 48.0f), c),
                dot(float3(-36.0f, -33.0f, 4.0f), c),
                dot(float3(32.0f, -36.0f, -9.0f), c)) *
         inv49;
}

float3 dist_curl(float3 p, float seed)
{
#ifdef PYRO_USE_TILE
  float3 offset = floor(dist_rand3(int3(int(seed), 1, 7), 3911u) * 32.0f);
  return texture(curl_tile_tx, (p + offset) / 32.0f).xyz * 1.10f;
#else
  float3 dPx = dist_noise_grad(p + float3(17.3f, 0.0f, 0.0f), seed + 1.0f);
  float3 dPy = dist_noise_grad(p + float3(0.0f, 43.1f, 0.0f), seed + 7.0f);
  float3 dPz = dist_noise_grad(p + float3(0.0f, 0.0f, 71.7f), seed + 13.0f);
  return float3(dPz.y - dPy.z, dPx.z - dPz.x, dPy.x - dPx.y);
#endif
}

float3 dist_rotate_to(float3 v, float3 d, float strength)
{
  float L = length(v);
  if (L < 1e-5f) {
    return v;
  }
  float3 vn = v / L;
  /* Pure tangential streamline deflection (never flips v backward 180 deg into colliding flow). */
  float3 d_perp = d - vn * dot(d, vn);
  float plen = length(d_perp);
  if (plen < 1e-5f) {
    return v;
  }
  float3 tn = d_perp / plen;
  float theta = clamp(strength * min(plen, 1.15f), 0.0f, 0.45f);
  return normalize(vn * cos(theta) + tn * sin(theta)) * L;
}

float3 dist_smooth_hat3(float3 p, uint s0, uint s1, float tb)
{
  int3 i = int3(floor(p));
  float3 f = fract(p);
  float3 u = f * f * (3.0f - 2.0f * f);

#ifdef PYRO_USE_TILE
  float3 p0 = float3(i) + u + 0.5f;
  float3 a = floor(dist_rand3(int3(3, 11, 5), s0) * 32.0f);
  float3 b = floor(dist_rand3(int3(3, 11, 5), s1) * 32.0f);
  return 1.45f * mix(texture(hat_tile_tx, (p0 + a) / 32.0f).xyz,
                     texture(hat_tile_tx, (p0 + b) / 32.0f).xyz,
                     tb);
#else
  float3 c000 = mix(dist_hat3(i + int3(0, 0, 0), s0), dist_hat3(i + int3(0, 0, 0), s1), tb);
  float3 c100 = mix(dist_hat3(i + int3(1, 0, 0), s0), dist_hat3(i + int3(1, 0, 0), s1), tb);
  float3 c010 = mix(dist_hat3(i + int3(0, 1, 0), s0), dist_hat3(i + int3(0, 1, 0), s1), tb);
  float3 c110 = mix(dist_hat3(i + int3(1, 1, 0), s0), dist_hat3(i + int3(1, 1, 0), s1), tb);
  float3 c001 = mix(dist_hat3(i + int3(0, 0, 1), s0), dist_hat3(i + int3(0, 0, 1), s1), tb);
  float3 c101 = mix(dist_hat3(i + int3(1, 0, 1), s0), dist_hat3(i + int3(1, 0, 1), s1), tb);
  float3 c011 = mix(dist_hat3(i + int3(0, 1, 1), s0), dist_hat3(i + int3(0, 1, 1), s1), tb);
  float3 c111 = mix(dist_hat3(i + int3(1, 1, 1), s0), dist_hat3(i + int3(1, 1, 1), s1), tb);

  float3 cx00 = mix(c000, c100, u.x);
  float3 cx10 = mix(c010, c110, u.x);
  float3 cx01 = mix(c001, c101, u.x);
  float3 cx11 = mix(c011, c111, u.x);
  return mix(mix(cx00, cx10, u.y), mix(cx01, cx11, u.y), u.z) * 1.45f;
#endif
}

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  if (pyro_blocks[0] != 0xffffffffu) {
    uint brick = gl_WorkGroupID.y * 32u + gl_WorkGroupID.x / 4u;
    if (brick >= pyro_blocks[0]) {
      return;
    }
    texel = pyro_brick_coord(0, pyro_blocks[4u + brick]);
  }
  int3 size = imageSize(velocity_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  float3 v = texelFetch(velocity_tx, texel, 0).xyz;
  float strength = disturb_params.x;
  float scale = max(disturb_params.y, 0.1f);
  float seed = disturb_params.z;
  float dt = disturb_params.w;

  float ctrl = 1.0f;
  float3 edge_normal = float3(0.0f);
  if (control_mode != 0) {
    float cC = texelFetch(control_tx, texel, 0).x;
    /* Smooth density/temperature gate: outer thin wisps receive full tearing power. */
    ctrl = smoothstep(0.003f, 0.14f, cC) * (0.90f + 0.20f * smoothstep(0.14f, 2.0f, cC));
  }
  if (control_mode == 3 && ctrl > 1e-4f) {
    /* Normalized density gradient captures the thin exterior and folds
     * without injecting grid noise into the bulk or empty air. */
    float3 delta = float3(0.0f);
    for (int k = 0; k < 3; k++) {
      int3 step_axis = int3(0);
      step_axis[k] = 1;
      delta[k] = texelFetch(control_tx, min(texel + step_axis, size - 1), 0).x -
                 texelFetch(control_tx, max(texel - step_axis, int3(0)), 0).x;
    }
    float density = max(texelFetch(control_tx, texel, 0).x, 0.0f);
    float edge = smoothstep(0.06f, 0.85f, length(delta) / (density + 0.035f));
    edge_normal = delta * inversesqrt(dot(delta, delta) + 1e-7f);
    float speed_gate = smoothstep(0.015f, 0.32f, length(v));
    ctrl = smoothstep(0.003f, 0.027f, density) * (0.16f + 0.84f * edge) *
           (0.54f + 0.76f * speed_gate);
  }
  if (ctrl <= 1e-4f || abs(strength) <= 1e-7f || dt <= 0.0f) {
    imageStore(velocity_img, texel, float4(v, 0.0f));
    return;
  }

  float inv_vres = max(origin_inv_vres.w, 1e-5f);
  float vres = 1.0f / inv_vres;
  float3 pos = origin_inv_vres.xyz + (float3(texel) + 0.5f) * inv_vres;

  float s0f = floor(seed);
  uint s0 = uint(int(s0f) + 4096);
  uint s1 = s0 + 1u;
  float tb = smoothstep(0.0f, 1.0f, fract(seed));

  /* Physical Houdini gasDisturb2.cl blocksize scale (4-8 voxel coherent blocks + curl,
   * zero 1-voxel white-noise injection so MG-PCG turns kicks into rolling coherent vortices). */
  float f_blk0 = min(scale * 0.65f, vres * 0.14f);
  float f_blk1 = min(scale * 1.35f, vres * 0.24f);
  float3 blk0_p = dist_rot_oct(pos) * f_blk0 + float3(17.3f, 31.7f, 47.1f);
  float3 blk1_p = dist_rot_oct(dist_rot_oct(pos)) * f_blk1 + float3(61.1f, 19.7f, 83.3f);
  float3 block0 = dist_smooth_hat3(blk0_p, s0 + 17u, s1 + 17u, tb);
  float3 block1 = dist_smooth_hat3(blk1_p, s0 + 53u, s1 + 53u, tb);

  float3 p0 = pos * min(scale * 0.75f, vres * 0.16f);
  float3 p1 = dist_rot_oct(pos) * min(scale * 1.55f, vres * 0.28f) + float3(29.1f, 53.3f, 71.7f);
  float3 curl_a = 0.52f * dist_curl(p0, s0f) + 0.48f * dist_rot_oct_inv(dist_curl(p1, s0f + 19.0f));
  float3 curl_b = 0.52f * dist_curl(p0, s0f + 1.0f) +
                  0.48f * dist_rot_oct_inv(dist_curl(p1, s0f + 20.0f));
  float3 curl_divfree = mix(curl_a, curl_b, tb);
  float3 curl_j = curl_divfree * inversesqrt(dot(curl_divfree, curl_divfree) + 0.35f);

  float3 jitter = 0.24f * block0 + 0.16f * block1 + 0.60f * curl_j;
  float eff_strength = strength / (1.0f + 0.025f * abs(strength));
  float amp = eff_strength * ctrl * dt;

  if (control_mode == 3) {
    /* Bend the interface at two scales. The cross product spins around
     * the local gradient. The curl component also moves it normally.
     * Scale the displacement in voxels to keep the forcing bounded. */
    float3 roll = cross(edge_normal, block0);
    float3 detail = 0.58f * curl_j + 0.22f * block1 + 0.48f * roll;
    float kick = min(amp * 0.46f, 2.35f * inv_vres / max(dt, 1e-5f));
    if (rotate_only != 0) {
      v = dist_rotate_to(v, detail, min(amp, 0.55f));
    }
    else {
      v += detail * kick;
    }
  }
  else if (rotate_only != 0) {
    v = dist_rotate_to(v, jitter, amp * 0.72f);
    v += curl_divfree * (amp * 0.14f);
  }
  else {
    float spd_gate = 0.22f + 0.78f * smoothstep(0.015f, 0.18f, length(v));
    float3 curl_only = 0.75f * curl_j + 0.25f * block0;
    v += curl_only * (amp * 0.36f * spd_gate);
  }

  imageStore(velocity_img, texel, float4(v, 0.0f));
}
#endif
