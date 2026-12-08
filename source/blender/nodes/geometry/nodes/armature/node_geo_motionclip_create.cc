/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "DNA_object_types.h"

#include "GEO_armature_motionclip.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_motionclip_create_cc {

namespace mc = blender::geometry::motionclip;

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Object>("Object"_ustr)
      .optional_label()
      .description("Animated Armature object whose Action/Pose will be baked into a MotionClip");
  b.add_input<decl::Float>("Start Frame"_ustr)
      .default_value(1.0f)
      .description("First frame to sample from the Armature Action");
  b.add_input<decl::Float>("End Frame"_ustr)
      .default_value(24.0f)
      .description("Last frame to sample from the Armature Action");
  b.add_input<decl::Float>("Frame Step"_ustr)
      .default_value(1.0f)
      .min(0.05f)
      .description("Step size in frames between consecutive samples");
  b.add_input<decl::Float>("FPS"_ustr)
      .default_value(24.0f)
      .min(0.001f)
      .description("Frames-per-second metadata stored on the MotionClip");

  b.add_output<decl::Geometry>("MotionClip"_ustr)
      .description("MotionClip geometry (Armature + per-bone motion trail Curves)");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const Object *object = params.extract_input<Object *>("Object"_ustr);
  const float start_frame = params.extract_input<float>("Start Frame"_ustr);
  const float end_frame = params.extract_input<float>("End Frame"_ustr);
  const float frame_step = params.extract_input<float>("Frame Step"_ustr);
  const float fps = params.extract_input<float>("FPS"_ustr);

  if (object == nullptr || object->type != OB_ARMATURE) {
    params.set_output("MotionClip"_ustr, GeometrySet{});
    return;
  }

  GeometrySet result = mc::create_motionclip_from_object(
      *object, start_frame, end_frame, frame_step, fps);
  params.set_output("MotionClip"_ustr, std::move(result));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeMotionClipCreate"_ustr);
  ntype.ui_name = "MotionClip Create";
  ntype.ui_description = "Bake an entire frame range from an Armature object's Action into a "
                         "MotionClip (Armature + per-bone trail Curves)";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_motionclip_create_cc
