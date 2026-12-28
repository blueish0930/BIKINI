/* SPDX-FileCopyrightText: 2022 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "draw_curves.bsl.hh"
#include "draw_pointcloud.bsl.hh"
#include "draw_view.bsl.hh"
#include "overlay_common.bsl.hh"

#if defined(GPU_NVIDIA) && defined(GPU_OPENGL)
/* WORKAROUND: Fix legacy driver compiler issue (see #148472). */
#  define const
#endif

namespace overlay::viewer_attribute {

struct VertIn {
  [[attribute(0)]] float3 pos;
  [[attribute(1)]] float4 attribute_value;
};

enum GeometryType : int {
  MESH = 0,
  CURVES = 1,
  POINTCLOUD = 2,
};

struct Resources {
  [[compilation_constant]] const int object_type;

  [[push_constant]] float opacity;
  [[push_constant]] bool use_shading;

  [[sampler(2), condition(object_type == CURVES)]] samplerBuffer color_tx;
  [[push_constant, condition(object_type == CURVES)]] bool is_point_domain;

  [[sampler(3), condition(object_type == POINTCLOUD)]] samplerBuffer attribute_tx;
};

struct VertOut {
  [[smooth]] float4 final_color;
  [[smooth]] float3 view_pos;
};

[[vertex]]
void vert_main([[resource_table]] const Resources &srt,
               [[resource_table]] const Uniform &uni,
               [[resource_table, condition(!selectable)]] draw::Resource &resources,
               [[resource_table, condition(selectable)]] draw::ResourceCustomID &resources_with_id,
               [[resource_table, condition(selectable)]] const draw::Select &sel,
               [[resource_table]] const draw::Model &models,
               [[resource_table]] const draw::Infos &infos,
               [[resource_table]] const draw::View &views,
               [[in, condition(object_type == MESH)]] const VertIn &v_in,
               [[resource_table, condition(object_type == CURVES)]] draw::Curves &curves,
               [[resource_table, condition(object_type == POINTCLOUD)]] draw::PointCloud &pt_cloud,
               [[resource_table]] const Clipping &clip,
               [[instance_index]] const int inst_index,
               [[vertex_id]] const int vert_id,
               [[clip_distance, condition(use_clipping)]] float (&clip_distances)[6],
               [[out, condition(selectable)]] draw::SelectOut &sel_out,
               [[out]] VertOut &v_out,
               [[position]] float4 &out_pos)
{
  uint resource_id;
  if (sel.consts.selectable) [[static_branch]] {
    sel_out.select_id = resources_with_id.get_custom_id(inst_index);
    resource_id = resources_with_id.get(inst_index).resource_id<1>();
  }
  else {
    resource_id = resources.get(inst_index).resource_id<1>();
  }

  const ObjectMatrices obj = models.get(resource_id);
  const ObjectInfos info = infos.get(resource_id);
  const ViewMatrices view = views.get(0);

  float3 world_pos;
  float4 color;
  if (srt.object_type == MESH) [[static_branch]] {
    world_pos = obj.point_object_to_world(v_in.pos);
    color = v_in.attribute_value;
  }
  else if (srt.object_type == CURVES) [[static_branch]] {
    const draw::curves::Point ls_pt = curves.point_get(uint(vert_id));
    draw::curves::Point ws_pt = curves.object_to_world(ls_pt, obj.model);

    const draw::curves::ShapePoint pt = curves.shape_point_get(
        ws_pt, view.world_incident_vector(ws_pt.P));
    world_pos = pt.P;
    color = texelFetch(srt.color_tx, srt.is_point_domain ? ws_pt.point_id : ws_pt.curve_id);
  }
  else if (srt.object_type == POINTCLOUD) [[static_branch]] {
    const draw::pointcloud::Point ls_pt = pt_cloud.point_get(uint(vert_id));
    const draw::pointcloud::Point ws_pt = draw::pointcloud::object_to_world(ls_pt, obj.model);
    const draw::pointcloud::ShapePoint pt = draw::pointcloud::shape_point_get(
        ws_pt, view.world_incident_vector(ws_pt.P), view.up(), info.flag);

    world_pos = pt.P;
    color = texelFetch(srt.attribute_tx, ws_pt.point_id);
  }

  color.a *= srt.opacity;

  v_out.final_color = color;
  v_out.view_pos = view.point_world_to_view(world_pos);

  out_pos = view.point_world_to_homogenous(world_pos);

  if (clip.constants.use_clipping) [[static_branch]] {
    clip.set_clipping_distances(world_pos,
                                clip_distances[0],
                                clip_distances[1],
                                clip_distances[2],
                                clip_distances[3],
                                clip_distances[4],
                                clip_distances[5]);
  }
}

[[fragment]]
void frag_main([[resource_table]] const Resources &srt,
               [[resource_table, condition(selectable)]] draw::Select &sel,
               [[frag_coord]] const float4 frag_co,
               [[front_facing]] const bool front_face,
               [[in]] const VertOut &v_out,
               [[in, condition(selectable)]] const draw::SelectOut &sel_out,
               [[out]] FragOut &frag_out)
{
  frag_out.line_output = float4(0.0f);
  float4 color = v_out.final_color;
  if (srt.object_type == MESH) [[static_branch]] {
    if (srt.use_shading) {
      float3 N = cross(gpu_dfdx(v_out.view_pos), gpu_dfdy(v_out.view_pos));
      float n_len = length(N);
      if (n_len > 1e-12f) {
        N /= n_len;
        if (!front_face) {
          N = -N;
        }
        /* Clean studio 3-point view-space shading so geometry folds and depth remain legible. */
        float3 L_key = normalize(float3(-0.35f, 0.55f, 0.75f));
        float3 L_fill = normalize(float3(0.65f, -0.20f, 0.50f));
        float3 V = float3(0.0f, 0.0f, 1.0f);
        float ndl_key = max(dot(N, L_key), 0.0f);
        float ndl_fill = max(dot(N, L_fill), 0.0f);
        float hemi = 0.5f + 0.5f * N.y;
        float3 H = normalize(L_key + V);
        float spec = pow(max(dot(N, H), 0.0f), 28.0f) * 0.14f;
        float shade = mix(0.22f, 0.38f, hemi) + 0.62f * ndl_key + 0.20f * ndl_fill;
        color.rgb = color.rgb * shade + float3(spec);
      }
    }
  }
  frag_out.color = color;
  if (sel.consts.selectable) [[static_branch]] {
    sel.select_id_output(sel_out.select_id, frag_co);
  }
}

/* clang-format off */
PipelineGraphic mesh(        vert_main, frag_main, Resources{.object_type = MESH}, ClippingConstant{.use_clipping = false}, draw::SelectConstant{.selectable = false});
PipelineGraphic mesh_clipped(vert_main, frag_main, Resources{.object_type = MESH}, ClippingConstant{.use_clipping = true }, draw::SelectConstant{.selectable = false});

PipelineGraphic pointcloud(        vert_main, frag_main, Resources{.object_type = POINTCLOUD}, ClippingConstant{.use_clipping = false}, draw::SelectConstant{.selectable = false});
PipelineGraphic pointcloud_clipped(vert_main, frag_main, Resources{.object_type = POINTCLOUD}, ClippingConstant{.use_clipping = true }, draw::SelectConstant{.selectable = false});

PipelineGraphic curves(        vert_main, frag_main, Resources{.object_type = CURVES}, ClippingConstant{.use_clipping = false}, draw::SelectConstant{.selectable = false});
PipelineGraphic curves_clipped(vert_main, frag_main, Resources{.object_type = CURVES}, ClippingConstant{.use_clipping = true }, draw::SelectConstant{.selectable = false});
/* clang-format on */

}  // namespace overlay::viewer_attribute
