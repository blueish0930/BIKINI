/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_bounds_reduce)

shared uint s_min_x;
shared uint s_min_y;
shared uint s_min_z;
shared uint s_max_x;
shared uint s_max_y;
shared uint s_max_z;
shared uint s_max_spd;
shared uint s_count;

void main()
{
  uint lid = gl_LocalInvocationID.z * 16u + gl_LocalInvocationID.y * 4u + gl_LocalInvocationID.x;
  if (lid == 0u) {
    s_min_x = 0xFFFFFFFFu;
    s_min_y = 0xFFFFFFFFu;
    s_min_z = 0xFFFFFFFFu;
    s_max_x = 0u;
    s_max_y = 0u;
    s_max_z = 0u;
    s_max_spd = 0u;
    s_count = 0u;
  }
  memoryBarrierShared();
  barrier();

  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 size = textureSize(density_tx, 0);
  if (all(lessThan(texel, size))) {
    float d = texelFetch(density_tx, texel, 0).x;
    float t = texelFetch(temperature_tx, texel, 0).x;
    float f = texelFetch(fuel_tx, texel, 0).x;
    float fl = texelFetch(flame_tx, texel, 0).x;
    float dv = texelFetch(div_tx, texel, 0).x;
    if (d > 6.0e-4f || t > 0.04f || f > 4.0e-4f || fl > 4.0e-4f || abs(dv) > 4.0e-3f) {
      float3 v = texelFetch(velocity_tx, texel, 0).xyz;
      float spd = length(v);
      uint spd_bits = (spd >= 0.0f && spd < 1e6f) ? floatBitsToUint(spd) : 0u;
      atomicMin(s_min_x, uint(texel.x));
      atomicMin(s_min_y, uint(texel.y));
      atomicMin(s_min_z, uint(texel.z));
      atomicMax(s_max_x, uint(texel.x));
      atomicMax(s_max_y, uint(texel.y));
      atomicMax(s_max_z, uint(texel.z));
      atomicMax(s_max_spd, spd_bits);
      atomicAdd(s_count, 1u);
    }
  }
  memoryBarrierShared();
  barrier();

  if (lid == 0u && s_count > 0u) {
    atomicMin(bounds_buf[0], s_min_x);
    atomicMin(bounds_buf[1], s_min_y);
    atomicMin(bounds_buf[2], s_min_z);
    atomicMax(bounds_buf[3], s_max_x);
    atomicMax(bounds_buf[4], s_max_y);
    atomicMax(bounds_buf[5], s_max_z);
    atomicMax(bounds_buf[6], s_max_spd);
    atomicAdd(bounds_buf[7], s_count);
  }
}
