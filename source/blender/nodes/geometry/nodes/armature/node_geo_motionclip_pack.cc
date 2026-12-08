/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "GEO_armature_motionclip.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_motionclip_pack_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("MotionClip"_ustr)
      .description("Optional existing MotionClip to append into (e.g. from a Simulation Zone)");
  b.add_output<decl::Geometry>("MotionClip"_ustr)
      .align_with_previous()
      .description("MotionClip containing the reference armature and sorted per-frame samples");
  b.add_input<decl::Geometry>("Armature"_ustr)
      .supported_type(GeometryComponent::Type::Armature)
      .description("Current frame posed armature whose bone world transforms will be recorded");
  b.add_input<decl::Float>("Frame"_ustr)
      .default_value(0.0f)
      .description("Sample frame number to record (replaces existing sample at the same frame)");
  b.add_input<decl::Float>("FPS"_ustr)
      .default_value(24.0f)
      .min(0.001f)
      .description("Frames-per-second metadata stored on the MotionClip");
  b.add_input<decl::Bool>("Reset"_ustr)
      .default_value(false)
      .description("Discard any incoming MotionClip frames and start a fresh clip");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet existing_clip = params.extract_input<GeometrySet>("MotionClip"_ustr);
  const GeometrySet armature_geo = params.extract_input<GeometrySet>("Armature"_ustr);
  const float frame = params.extract_input<float>("Frame"_ustr);
  const float fps = params.extract_input<float>("FPS"_ustr);
  const bool reset = params.extract_input<bool>("Reset"_ustr);

  GeometrySet result = geometry::motionclip::pack_motionclip_frame(
      existing_clip, armature_geo, frame, fps, reset);
  params.set_output("MotionClip"_ustr, std::move(result));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeMotionClipPack"_ustr);
  ntype.ui_name = "MotionClip Pack";
  ntype.ui_description = "Pack an armature pose frame into a MotionClip GeometrySet";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_motionclip_pack_cc
