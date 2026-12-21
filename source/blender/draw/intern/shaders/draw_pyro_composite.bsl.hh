/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_fullscreen.bsl.hh"

namespace draw::pyro {

[[vertex]]
void vert([[vertex_id]] const int vert_id, [[position]] float4 &position)
{
  fullscreen_vertex(vert_id, position);
}

struct Composite {
  [[sampler(0)]] sampler2D pyro_tx;
  [[push_constant]] float4 uv_scale;
};

struct DepthCopy {
  [[sampler(0)]] const sampler2DDepth depth_tx;
  [[image(0, write, SFLOAT_32)]] image2D out_depth;
  [[push_constant]] float4 uv_scale;
};

struct FragColorOut {
  [[frag_color(0)]] float4 color;
};

[[fragment]]
void composite_frag([[resource_table]] const Composite &srt,
                    [[frag_coord]] const float4 frag_co,
                    [[out]] FragColorOut &frag_out)
{
  float2 p = clamp(frag_co.xy * srt.uv_scale.xy, float2(0.5f), srt.uv_scale.zw - float2(0.5f));
  float2 tsz = float2(textureSize(srt.pyro_tx, 0));
  frag_out.color = texture(srt.pyro_tx, p / max(tsz, float2(1.0f)));
}

[[compute]] [[local_size(16, 8)]]
void depth_copy_comp([[global_invocation_id]] const uint3 global_id,
                     [[resource_table]] DepthCopy &srt)
{
  int2 px = int2(global_id.xy);
  int2 rw_rh = int2(srt.uv_scale.zw + float2(0.5f));
  int2 osz = imageSize(srt.out_depth);
  if (px.x >= rw_rh.x || px.y >= rw_rh.y || px.x >= osz.x || px.y >= osz.y) {
    return;
  }
  int2 dsz = textureSize(srt.depth_tx, 0);
  int2 src_px = clamp(int2((float2(px) + float2(0.5f)) * srt.uv_scale.xy), int2(0), dsz - int2(1));
  float d = texelFetch(srt.depth_tx, src_px, 0).r;
  imageStore(srt.out_depth, px, float4(d, 0.0f, 0.0f, 0.0f));
}

}  // namespace draw::pyro

PipelineGraphic draw_pyro_composite(draw::pyro::vert, draw::pyro::composite_frag);
PipelineCompute draw_pyro_depth_copy(draw::pyro::depth_copy_comp);
