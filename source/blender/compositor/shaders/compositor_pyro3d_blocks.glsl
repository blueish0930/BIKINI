/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_blocks)

int3 unpack_index(int linear_id, int3 dims)
{
  return int3(linear_id % dims.x, (linear_id / dims.x) % dims.y, linear_id / (dims.x * dims.y));
}

void main()
{
  int idx = int(gl_GlobalInvocationID.x + gl_WorkGroupID.y * 128u * 1024u);
  if (offset_mode.w == 0) {
    if (idx >= old_shape.w || brick_seed[idx] == 0u) {
      return;
    }
    /* Input groups are 4^3. Shift into the new local grid after a bounds
     * change. Two ghost cells cover the MAC stencil and interpolation. */
    int3 base = unpack_index(idx, old_shape.xyz) * 4 + offset_mode.xyz;
    int halo = 2 + int(ceil(min(32.0f, uintBitsToFloat(brick_seed[idx]) * dt_voxels)));
    int3 lo = max(base - halo, int3(0)) / 8;
    int3 hi = min(base + 3 + halo, new_shape.xyz * 8 - 1) / 8;
    for (int z = lo.z; z <= hi.z; z++) {
      for (int y = lo.y; y <= hi.y; y++) {
        for (int x = lo.x; x <= hi.x; x++) {
          atomicOr(brick_flags[(z * new_shape.y + y) * new_shape.x + x], 1u);
        }
      }
    }
    return;
  }
  if (idx >= new_shape.w || brick_flags[idx] == 0u) {
    return;
  }
  int3 c = unpack_index(idx, new_shape.xyz);
  uint slot = atomicAdd(block_list[0], 1u);
  block_list[4u + slot] = uint(c.x) | (uint(c.y) << 10u) | (uint(c.z) << 20u);
  if ((slot & 31u) == 0u) {
    atomicAdd(full_args[1], 1u);
    atomicAdd(half_args[1], 1u);
    atomicAdd(small_args[1], 1u);
    atomicAdd(coarse_args[1], 1u);
    atomicAdd(reduce_args[1], 1u);
  }
}
