/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once
/* One row covers 32 packed 8^3 bricks. Checkerboard updates map the
 * 128 lanes to 4 x 8 x 4 cells, with the parity unpacked by the caller.
 * The mask and address list are generated on the GPU in this same step. */
int3 pyro_brick_coord(int mode, uint word)
{
  uint gx = gl_WorkGroupID.x;
  int3 origin = int3(int(word & 1023u), int((word >> 10u) & 1023u), int(word >> 20u));
  int3 lane = int3(gl_LocalInvocationID.xyz);
  if (mode == 1) {
    return origin * int3(4, 8, 8) + int3(lane.x & 3, lane.y + (lane.x & 4),
                                          lane.z + int(gx & 1u) * 4);
  }
  return origin * 8 + lane + int3(0, int(gx & 1u) * 4, int((gx >> 1u) & 1u) * 4);
}

/* A single occupancy hierarchy, no dense coarse corrections across cuts.
 * Halving the lattice maps each fine brick to 4^3 and then 2^3 cells. */
uint pyro_mg_slot(int level, int parity_mode)
{
  uint gx = gl_WorkGroupID.x;
  uint base = gl_WorkGroupID.y * 32u;
  if (level == 0) {
    return base + gx / (parity_mode == 1 ? 2u : 4u);
  }
  return level == 1 ? base + gx * 2u + gl_LocalInvocationID.x / 4u :
                      base + gx * 16u + (gl_LocalInvocationID.x + 8u * gl_LocalInvocationID.y + 32u * gl_LocalInvocationID.z) / 8u;
}

int3 pyro_mg_coord(int level, int parity_mode, uint word)
{
  if (level == 0) {
    return pyro_brick_coord(parity_mode, word);
  }
  int3 tile = int3(int(word & 1023u), int((word >> 10u) & 1023u), int(word >> 20u));
  int3 lane = int3(gl_LocalInvocationID.xyz);
  int k = int((gl_LocalInvocationID.x + 8u * gl_LocalInvocationID.y + 32u * gl_LocalInvocationID.z)) & 7;
  int3 p = level == 1 ? tile * 4 + int3(lane.x & 3, lane.y, lane.z) :
                        tile * 2 + int3(k & 1, (k >> 1) & 1, k >> 2);
  if (parity_mode == 1) {
    p.x = (p.x & 1) != 0 ? 0x1fffffff : p.x / 2;
  }
  return p;
}
