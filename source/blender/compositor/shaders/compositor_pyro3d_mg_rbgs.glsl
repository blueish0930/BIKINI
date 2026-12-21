/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"
#include "gpu_shader_pyro_blocks_lib.glsl"

#ifdef PYRO_COARSE_SHARED
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_mg_coarse_solve)
shared float s_p[512];
shared float s_rhs[512];
#else
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_mg_rbgs)
#endif

bool is_open_buf(int3 c, int3 size, int obmask)
{
  return obmask != 0 &&
         (((obmask & 1) != 0 && c.x == size.x - 1) || ((obmask & 2) != 0 && c.y == size.y - 1) ||
          ((obmask & 4) != 0 && c.z == size.z - 1) || ((obmask & 8) != 0 && c.x == 0) ||
          ((obmask & 16) != 0 && c.y == 0) || ((obmask & 32) != 0 && c.z == 0));
}

#ifdef PYRO_COARSE_SHARED
float2 eval_nbr_s(int3 nbr, int3 size)
{
  if (ground_voxels > 0 && nbr.y < ground_voxels) {
    return float2(0.0f, 0.0f);
  }
  if (nbr.x < 0 || nbr.x >= size.x || nbr.y < 0 || nbr.y >= size.y || nbr.z < 0 ||
      nbr.z >= size.z)
  {
    if (boundary_mode != 0) {
      if ((nbr.x < 0 && (wall_mask & 1) != 0) || (nbr.x >= size.x && (wall_mask & 2) != 0) ||
          (nbr.y < 0 && (wall_mask & 4) != 0) || (nbr.y >= size.y && (wall_mask & 8) != 0) ||
          (nbr.z < 0 && (wall_mask & 16) != 0) || (nbr.z >= size.z && (wall_mask & 32) != 0))
      {
        return float2(0.0f, 0.0f);
      }
    }
    return float2(0.0f, 1.0f);
  }
  if (is_open_buf(nbr, size, open_buf_mask)) {
    return float2(0.0f, 1.0f);
  }
  int idx = (nbr.z * 8 + nbr.y) * 8 + nbr.x;
  return float2(s_p[idx], 1.0f);
}

void main()
{
  int3 lid = int3(gl_LocalInvocationID.xyz);
  int3 size = imageSize(pressure_img);
  int sweeps = max(rb_phase, 1);

  for (int dz = 0; dz < 2; dz++) {
    int z = lid.z + dz * 4;
    int idx = (z * 8 + lid.y) * 8 + lid.x;
    s_p[idx] = 0.0f;
    if (lid.x < size.x && lid.y < size.y && z < size.z) {
      s_rhs[idx] = texelFetch(rhs_tx, int3(lid.x, lid.y, z), 0).x;
    }
    else {
      s_rhs[idx] = 0.0f;
    }
  }
  memoryBarrierShared();
  barrier();

  /* Symmetric 16 forward (red->black) + 16 reverse (black->red) RBGS sweeps in shared memory. */
  for (int dir = 0; dir < 2; dir++) {
    int p0 = (dir == 0) ? 0 : 1;
    int p1 = 1 - p0;
    for (int s = 0; s < sweeps; s++) {
      for (int ph = 0; ph < 2; ph++) {
        int parity_target = (ph == 0) ? p0 : p1;
        for (int dz = 0; dz < 2; dz++) {
          int z = lid.z + dz * 4;
          if (lid.x < size.x && lid.y < size.y && z < size.z) {
            int3 c = int3(lid.x, lid.y, z);
            if (((c.x + c.y + c.z) & 1) == parity_target) {
              int idx = (z * 8 + lid.y) * 8 + lid.x;
              if ((ground_voxels > 0 && c.y < ground_voxels) ||
                  is_open_buf(c, size, open_buf_mask))
              {
                s_p[idx] = 0.0f;
              }
              else {
                float2 acc = eval_nbr_s(c - int3(1, 0, 0), size) +
                             eval_nbr_s(c + int3(1, 0, 0), size) +
                             eval_nbr_s(c - int3(0, 1, 0), size) +
                             eval_nbr_s(c + int3(0, 1, 0), size) +
                             eval_nbr_s(c - int3(0, 0, 1), size) +
                             eval_nbr_s(c + int3(0, 0, 1), size);
                float p_jac = (acc.y > 0.5f) ? ((acc.x + s_rhs[idx]) / acc.y) : 0.0f;
                s_p[idx] = mix(s_p[idx], p_jac, omega);
              }
            }
          }
        }
        memoryBarrierShared();
        barrier();
      }
    }
  }

  for (int dz = 0; dz < 2; dz++) {
    int z = lid.z + dz * 4;
    if (lid.x < size.x && lid.y < size.y && z < size.z) {
      int idx = (z * 8 + lid.y) * 8 + lid.x;
      imageStore(pressure_img, int3(lid.x, lid.y, z), float4(s_p[idx], 0.0f, 0.0f, 1.0f));
    }
  }
}
#else

float2 eval_nbr(int3 nbr, int3 size)
{
  if (ground_voxels > 0 && nbr.y < ground_voxels) {
    return float2(0.0f, 0.0f);
  }
  if (nbr.x < 0 || nbr.x >= size.x || nbr.y < 0 || nbr.y >= size.y || nbr.z < 0 ||
      nbr.z >= size.z)
  {
    if (boundary_mode != 0) {
      if ((nbr.x < 0 && (wall_mask & 1) != 0) || (nbr.x >= size.x && (wall_mask & 2) != 0) ||
          (nbr.y < 0 && (wall_mask & 4) != 0) || (nbr.y >= size.y && (wall_mask & 8) != 0) ||
          (nbr.z < 0 && (wall_mask & 16) != 0) || (nbr.z >= size.z && (wall_mask & 32) != 0))
      {
        return float2(0.0f, 0.0f);
      }
    }
    return float2(0.0f, 1.0f);
  }
  if (is_open_buf(nbr, size, open_buf_mask)) {
    return float2(0.0f, 1.0f);
  }
  return float2(imageLoad(pressure_img, nbr).x, 1.0f);
}

void main()
{
  int3 gid = int3(gl_GlobalInvocationID.xyz);
  if (pyro_blocks[0] != 0xffffffffu) {
    int mode_brick = 1;
    uint slot = pyro_mg_slot(brick_level, mode_brick);
    if (slot >= pyro_blocks[0]) {
      return;
    }
    gid = pyro_mg_coord(brick_level, mode_brick, pyro_blocks[4u + slot]);
  }
  int3 size = imageSize(pressure_img);
  bool zero_init = (rb_phase == 3);
  int eff_phase = zero_init ? 1 : rb_phase;
  int3 texel = (eff_phase != 0) ?
                   int3(gid.x * 2 + ((gid.y + gid.z + (eff_phase - 1)) & 1), gid.y, gid.z) :
                   gid;
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  if ((ground_voxels > 0 && texel.y < ground_voxels) || is_open_buf(texel, size, open_buf_mask)) {
    imageStore(pressure_img, texel, float4(0.0f));
    return;
  }

  int min_int_y = max(1, ground_voxels + 1);
  float2 acc = float2(0.0f);
  if (zero_init) {
    if (all(greaterThan(texel, int3(1, min_int_y, 1))) && all(lessThan(texel, size - 2))) {
      acc.y = 6.0f;
    }
    else {
      bool cnx = (boundary_mode != 0) && ((wall_mask & 1) != 0);
      bool cpx = (boundary_mode != 0) && ((wall_mask & 2) != 0);
      bool cny = (boundary_mode != 0) && ((wall_mask & 4) != 0);
      bool cpy = (boundary_mode != 0) && ((wall_mask & 8) != 0);
      bool cnz = (boundary_mode != 0) && ((wall_mask & 16) != 0);
      bool cpz = (boundary_mode != 0) && ((wall_mask & 32) != 0);
      float diag = 6.0f;
      if (texel.x == 0 && cnx) {
        diag -= 1.0f;
      }
      if (texel.x == size.x - 1 && cpx) {
        diag -= 1.0f;
      }
      if ((ground_voxels > 0 && texel.y == ground_voxels) || (texel.y == 0 && cny)) {
        diag -= 1.0f;
      }
      if (texel.y == size.y - 1 && cpy) {
        diag -= 1.0f;
      }
      if (texel.z == 0 && cnz) {
        diag -= 1.0f;
      }
      if (texel.z == size.z - 1 && cpz) {
        diag -= 1.0f;
      }
      acc.y = diag;
    }
  }
  else if (all(greaterThan(texel, int3(1, min_int_y, 1))) && all(lessThan(texel, size - 2))) {
    acc.x = imageLoad(pressure_img, texel - int3(1, 0, 0)).x +
            imageLoad(pressure_img, texel + int3(1, 0, 0)).x +
            imageLoad(pressure_img, texel - int3(0, 1, 0)).x +
            imageLoad(pressure_img, texel + int3(0, 1, 0)).x +
            imageLoad(pressure_img, texel - int3(0, 0, 1)).x +
            imageLoad(pressure_img, texel + int3(0, 0, 1)).x;
    acc.y = 6.0f;
  }
  else {
    acc += eval_nbr(texel - int3(1, 0, 0), size);
    acc += eval_nbr(texel + int3(1, 0, 0), size);
    acc += eval_nbr(texel - int3(0, 1, 0), size);
    acc += eval_nbr(texel + int3(0, 1, 0), size);
    acc += eval_nbr(texel - int3(0, 0, 1), size);
    acc += eval_nbr(texel + int3(0, 0, 1), size);
  }

  float rhs = texelFetch(rhs_tx, texel, 0).x;
  /* Solve SPD (-L) p = rhs  <=>  acc.y * p_C - acc.x = rhs. */
  float p_jac = (acc.y > 0.5f) ? ((acc.x + rhs) / acc.y) : 0.0f;
  float p_next;
  if (zero_init) {
    p_next = p_jac * omega;
  }
  else if (abs(omega - 1.0f) < 1e-6f) {
    p_next = p_jac;
  }
  else {
    float pC = imageLoad(pressure_img, texel).x;
    p_next = mix(pC, p_jac, omega);
  }

  if ((floatBitsToUint(p_next) & 0x7f800000u) == 0x7f800000u) {
    p_next = 0.0f;
  }
  imageStore(pressure_img, texel, float4(p_next, 0.0f, 0.0f, 1.0f));
}
#endif
