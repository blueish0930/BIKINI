/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_rasterize_geometry_infos.hh"

FRAGMENT_SHADER_CREATE_INFO(compositor_rasterize_geometry_attr_pass)

void main()
{
  if (v_clip_plane_dist < 0.0f) {
    discard;
  }
  out_attr0 = v_attr0;
  out_attr1 = v_attr1;
  out_attr2 = v_attr2;
  out_attr3 = v_attr3;
}
