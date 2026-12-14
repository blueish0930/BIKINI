/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_pyro3d_infos.hh"

#ifdef PYRO_VEL_F32
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_resize_copy_vec4_f32)
#else
COMPUTE_SHADER_CREATE_INFO(compositor_pyro3d_resize_copy_vec4)
#endif

void main()
{
  int3 texel = int3(gl_GlobalInvocationID.xyz);
  int3 dst_size = imageSize(dst_img);
  if (any(greaterThanEqual(texel, dst_size))) {
    return;
  }

  int3 src_size = textureSize(src_tx, 0);
  int3 src_c = texel + int3(delta_x, delta_y, delta_z);
  float4 val = float4(0.0f);
  if (all(greaterThanEqual(src_c, int3(0))) && all(lessThan(src_c, src_size))) {
    val = texelFetch(src_tx, src_c, 0);
  }
  else {
    /* Smoothly taper boundary velocity into newly expanded AABB slabs so no vortex sheet forms
     * along old bounding-box faces before the next Poisson projection restores 1/r^3 potential. */
    int3 clamped_c = clamp(src_c, int3(0), src_size - 1);
    float d = length(float3(src_c - clamped_c));
    float t = clamp(d / 26.0f, 0.0f, 1.0f);
    float falloff = 1.0f - t * t * (3.0f - 2.0f * t);
    val = texelFetch(src_tx, clamped_c, 0) * falloff;
  }
  imageStore(dst_img, texel, val);
}
