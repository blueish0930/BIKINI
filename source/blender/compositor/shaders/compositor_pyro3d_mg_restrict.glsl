/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"
#include "gpu_shader_pyro_blocks_lib.glsl"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_mg_restrict)

bool is_open_buf(int3 c, int3 size, int obmask)
{
  return obmask != 0 &&
         (((obmask & 1) != 0 && c.x == size.x - 1) || ((obmask & 2) != 0 && c.y == size.y - 1) ||
          ((obmask & 4) != 0 && c.z == size.z - 1) || ((obmask & 8) != 0 && c.x == 0) ||
          ((obmask & 16) != 0 && c.y == 0) || ((obmask & 32) != 0 && c.z == 0));
}

/* Pair the four taps on one axis. XY are normalized sampling coordinates,
 * ZW carry the two weight sums. Keep the open-buffer and wall masks separate:
 * an open buffer removes its tap, the adjacent fluid tap gets half weight. */
float4 mg_axis(int c, int n, int nc, int floor_f, int floor_c,
               bool buf_lo, bool buf_hi, bool open_lo, bool open_hi)
{
  int lo = buf_lo ? 1 : 0;
  int hi = n - (buf_hi ? 2 : 1);
  int start = c * 2 - 1;
  float4 w = float4(0.25f, c == floor_c ? 1.0f : 0.75f,
                    c == nc - 1 ? 1.0f : 0.75f, 0.25f);
  for (int j = 0; j < 4; ++j) {
    int x = start + j;
    if (x < max(lo, floor_f) || x > hi) {
      w[j] = 0.0f;
    }
    if (x == lo && open_lo) {
      w[j] *= 0.5f;
    }
    if (x == hi && open_hi) {
      w[j] *= 0.5f;
    }
  }
  float2 sums = w.xz + w.yw;
  float2 pos = (float2(float(start) + 0.5f, float(start) + 2.5f) +
                w.yw / max(sums, float2(0.125f))) / float(n);
  return float4(pos, sums);
}

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  if (pyro_blocks[0] != 0xffffffffu) {
    int mode_brick = 0;
    uint slot = pyro_mg_slot(brick_level, mode_brick);
    if (slot >= pyro_blocks[0]) {
      return;
    }
    texel = pyro_mg_coord(brick_level, mode_brick, pyro_blocks[4u + slot]);
  }
  int3 coarse_sz = imageSize(coarse_img);
  if (any(greaterThanEqual(texel, coarse_sz))) {
    return;
  }

  if (coarse_gv > 0 && texel.y < coarse_gv) {
    imageStore(coarse_img, texel, float4(0.0f));
    return;
  }

  int3 fine_sz = textureSize(fine_tx, 0);
  /* Exact transpose R = P^T of Dirichlet-aware clamped cell-centered trilinear prolongation
   * (handles even/odd dimensions, solid ground floor, open-buffer cells, and 0.5 scaling). */
  bool open_neg_x = (boundary_mode == 0 || (wall_mask & 1) == 0);
  bool open_pos_x = (boundary_mode == 0 || (wall_mask & 2) == 0);
  bool open_neg_y = (ground_voxels <= 0) && (boundary_mode == 0 || (wall_mask & 4) == 0);
  bool open_pos_y = (boundary_mode == 0 || (wall_mask & 8) == 0);
  bool open_neg_z = (boundary_mode == 0 || (wall_mask & 16) == 0);
  bool open_pos_z = (boundary_mode == 0 || (wall_mask & 32) == 0);

  if (filter_transfer != 0) {
    float4 ax = mg_axis(texel.x, fine_sz.x, coarse_sz.x, 0, 0,
                        (open_buf_mask & 8) != 0, (open_buf_mask & 1) != 0,
                        open_neg_x, open_pos_x);
    float4 ay = mg_axis(texel.y, fine_sz.y, coarse_sz.y, max(ground_voxels, 0), coarse_gv,
                        (open_buf_mask & 16) != 0, (open_buf_mask & 2) != 0,
                        open_neg_y, open_pos_y);
    float4 az = mg_axis(texel.z, fine_sz.z, coarse_sz.z, 0, 0,
                        (open_buf_mask & 32) != 0, (open_buf_mask & 4) != 0,
                        open_neg_z, open_pos_z);
    float v = 0.0f;
    for (int k = 0; k < 2; k++) {
      for (int j = 0; j < 2; j++) {
        float left = textureLod(fine_tx, float3(ax.x, ay[j], az[k]), 0.0f).x;
        float right = textureLod(fine_tx, float3(ax.y, ay[j], az[k]), 0.0f).x;
        v += (left * ax.z + right * ax.w) * ay[j + 2] * az[k + 2];
      }
    }
    imageStore(coarse_img, texel, float4(v * rhs_scale, 0.0f, 0.0f, 1.0f));
    return;
  }

  int nx_b = ((open_buf_mask & 8) != 0) ? 1 : 0;
  int px_b = ((open_buf_mask & 1) != 0) ? (fine_sz.x - 2) : (fine_sz.x - 1);
  int ny_b = ((open_buf_mask & 16) != 0) ? 1 : 0;
  int py_b = ((open_buf_mask & 2) != 0) ? (fine_sz.y - 2) : (fine_sz.y - 1);
  int nz_b = ((open_buf_mask & 32) != 0) ? 1 : 0;
  int pz_b = ((open_buf_mask & 4) != 0) ? (fine_sz.z - 2) : (fine_sz.z - 1);
  int fy_min = max(ground_voxels, 0);

  float w1d[4];
  w1d[0] = 0.25f;
  w1d[1] = 0.75f;
  w1d[2] = 0.75f;
  w1d[3] = 0.25f;

  float sum_v = 0.0f;
  for (int dk = 0; dk < 4; dk++) {
    int dz = dk - 1;
    int fz = texel.z * 2 + dz;
    if (fz < 0 || fz >= fine_sz.z ||
        ((open_buf_mask & 4) != 0 && fz == fine_sz.z - 1) ||
        ((open_buf_mask & 32) != 0 && fz == 0))
    {
      continue;
    }
    float wz = w1d[dk];
    if (dz == 0 && texel.z == 0) {
      wz = 1.0f;
    }
    else if (dz == 1 && texel.z == coarse_sz.z - 1) {
      wz = 1.0f;
    }
    if (fz == nz_b && open_neg_z) {
      wz *= 0.5f;
    }
    if (fz == pz_b && open_pos_z) {
      wz *= 0.5f;
    }
    for (int dj = 0; dj < 4; dj++) {
      int dy = dj - 1;
      int fy = texel.y * 2 + dy;
      if (fy < fy_min || fy >= fine_sz.y ||
          ((open_buf_mask & 2) != 0 && fy == fine_sz.y - 1) ||
          ((open_buf_mask & 16) != 0 && fy == 0))
      {
        continue;
      }
      float wy = w1d[dj];
      if (dy == 0 && texel.y == coarse_gv) {
        wy = 1.0f;
      }
      else if (dy == 1 && texel.y == coarse_sz.y - 1) {
        wy = 1.0f;
      }
      if (fy == ny_b && open_neg_y) {
        wy *= 0.5f;
      }
      if (fy == py_b && open_pos_y) {
        wy *= 0.5f;
      }
      for (int di = 0; di < 4; di++) {
        int dx = di - 1;
        int fx = texel.x * 2 + dx;
        if (fx < 0 || fx >= fine_sz.x ||
            ((open_buf_mask & 1) != 0 && fx == fine_sz.x - 1) ||
            ((open_buf_mask & 8) != 0 && fx == 0))
        {
          continue;
        }
        float wx = w1d[di];
        if (dx == 0 && texel.x == 0) {
          wx = 1.0f;
        }
        else if (dx == 1 && texel.x == coarse_sz.x - 1) {
          wx = 1.0f;
        }
        if (fx == nx_b && open_neg_x) {
          wx *= 0.5f;
        }
        if (fx == px_b && open_pos_x) {
          wx *= 0.5f;
        }
        sum_v += (wx * wy * wz) * texelFetch(fine_tx, int3(fx, fy, fz), 0).x;
      }
    }
  }

  imageStore(coarse_img, texel, float4(sum_v * rhs_scale, 0.0f, 0.0f, 1.0f));
}
