/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"
#include "gpu_shader_pyro_blocks_lib.glsl"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_mg_prolong)

bool is_open_buf(int3 c, int3 size, int obmask)
{
  return obmask != 0 &&
         (((obmask & 1) != 0 && c.x == size.x - 1) || ((obmask & 2) != 0 && c.y == size.y - 1) ||
          ((obmask & 4) != 0 && c.z == size.z - 1) || ((obmask & 8) != 0 && c.x == 0) ||
          ((obmask & 16) != 0 && c.y == 0) || ((obmask & 32) != 0 && c.z == 0));
}

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  if (pyro_blocks[0] != 0xffffffffu) {
    int mode_brick = (red_only != 0 ? 1 : 0);
    uint slot = pyro_mg_slot(brick_level, mode_brick);
    if (slot >= pyro_blocks[0]) {
      return;
    }
    texel = pyro_mg_coord(brick_level, mode_brick, pyro_blocks[4u + slot]);
  }
  if (red_only != 0) {
    texel.x = 2 * texel.x + ((texel.y + texel.z) & 1);
  }
  int3 size = imageSize(out_fine_img);
  if (any(greaterThanEqual(texel, size))) {
    return;
  }

  if ((ground_voxels > 0 && texel.y < ground_voxels) || is_open_buf(texel, size, open_buf_mask)) {
    imageStore(out_fine_img, texel, float4(0.0f));
    return;
  }

  int3 size_c = max(textureSize(coarse_tx, 0), int3(1));
  int gv_c = (coarse_gv > 0) ? min(coarse_gv, size_c.y - 1) : 0;
  /* Clamped cell-centered trilinear prolongation (exact transpose of 4x4x4 restriction). */
  float3 pos_c = 0.5f * float3(texel) - 0.25f;
  float coarse_v;
  if (filter_transfer != 0) {
    float3 uv = (clamp(pos_c, float3(0.0f, float(gv_c), 0.0f), float3(size_c - 1)) +
                 0.5f) / float3(size_c);
    coarse_v = textureLod(coarse_tx, uv, 0.0f).x;
  }
  else {
    int3 i0 = int3(floor(pos_c));
    float3 f = pos_c - float3(i0);
    int3 i0c = clamp(i0, int3(0, gv_c, 0), size_c - 1);
    int3 i1c = clamp(i0 + 1, int3(0, gv_c, 0), size_c - 1);

    float c000 = texelFetch(coarse_tx, int3(i0c.x, i0c.y, i0c.z), 0).x;
    float c100 = texelFetch(coarse_tx, int3(i1c.x, i0c.y, i0c.z), 0).x;
    float c010 = texelFetch(coarse_tx, int3(i0c.x, i1c.y, i0c.z), 0).x;
    float c110 = texelFetch(coarse_tx, int3(i1c.x, i1c.y, i0c.z), 0).x;
    float c001 = texelFetch(coarse_tx, int3(i0c.x, i0c.y, i1c.z), 0).x;
    float c101 = texelFetch(coarse_tx, int3(i1c.x, i0c.y, i1c.z), 0).x;
    float c011 = texelFetch(coarse_tx, int3(i0c.x, i1c.y, i1c.z), 0).x;
    float c111 = texelFetch(coarse_tx, int3(i1c.x, i1c.y, i1c.z), 0).x;

    float cx00 = mix(c000, c100, f.x);
    float cx10 = mix(c010, c110, f.x);
    float cx01 = mix(c001, c101, f.x);
    float cx11 = mix(c011, c111, f.x);
    float cxy0 = mix(cx00, cx10, f.y);
    float cxy1 = mix(cx01, cx11, f.y);
    coarse_v = mix(cxy0, cxy1, f.z);
  }

  /* Dirichlet-aware 0.5 open-boundary prolongation matching compositor_pyro3d_mg_restrict P^T. */
  int nx_b = ((open_buf_mask & 8) != 0) ? 1 : 0;
  int px_b = ((open_buf_mask & 1) != 0) ? (size.x - 2) : (size.x - 1);
  int ny_b = ((open_buf_mask & 16) != 0) ? 1 : 0;
  int py_b = ((open_buf_mask & 2) != 0) ? (size.y - 2) : (size.y - 1);
  int nz_b = ((open_buf_mask & 32) != 0) ? 1 : 0;
  int pz_b = ((open_buf_mask & 4) != 0) ? (size.z - 2) : (size.z - 1);

  if (texel.x == nx_b && (boundary_mode == 0 || (wall_mask & 1) == 0)) {
    coarse_v *= 0.5f;
  }
  if (texel.x == px_b && (boundary_mode == 0 || (wall_mask & 2) == 0)) {
    coarse_v *= 0.5f;
  }
  if (texel.y == ny_b && ground_voxels <= 0 && (boundary_mode == 0 || (wall_mask & 4) == 0)) {
    coarse_v *= 0.5f;
  }
  if (texel.y == py_b && (boundary_mode == 0 || (wall_mask & 8) == 0)) {
    coarse_v *= 0.5f;
  }
  if (texel.z == nz_b && (boundary_mode == 0 || (wall_mask & 16) == 0)) {
    coarse_v *= 0.5f;
  }
  if (texel.z == pz_b && (boundary_mode == 0 || (wall_mask & 32) == 0)) {
    coarse_v *= 0.5f;
  }

  float fine_v = imageLoad(out_fine_img, texel).x;
  imageStore(out_fine_img, texel, float4(fine_v + alpha * coarse_v, 0.0f, 0.0f, 1.0f));
}
