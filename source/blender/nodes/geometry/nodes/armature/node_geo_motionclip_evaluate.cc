/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLT_translation.hh"

#include "RNA_types.hh"

#include "GEO_armature_motionclip.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_motionclip_evaluate_cc {

namespace mc = blender::geometry::motionclip;

static const EnumPropertyItem cycle_mode_items[] = {
    {int(mc::MotionClipCycleMode::Clamp),
     "CLAMP",
     0,
     N_("Clamp"),
     N_("Hold the first and last frame outside the clip range")},
    {int(mc::MotionClipCycleMode::Loop),
     "LOOP",
     0,
     N_("Loop"),
     N_("Wrap frame evaluation periodically across the clip range")},
    {int(mc::MotionClipCycleMode::PingPong),
     "PING_PONG",
     0,
     N_("Ping Pong"),
     N_("Alternate forward and backward playback across the clip range")},
    {int(mc::MotionClipCycleMode::LoopOffset),
     "LOOP_OFFSET",
     0,
     N_("Loop Offset"),
     N_("Loop the clip while accumulating root locomotion across each cycle")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("MotionClip"_ustr)
      .description("MotionClip geometry containing a reference armature and sampled keyframes");
  b.add_input<decl::Float>("Frame"_ustr)
      .default_value(0.0f)
      .description("Target evaluation frame (fractional frames interpolate smoothly)");
  b.add_input<decl::Float>("Speed"_ustr)
      .default_value(1.0f)
      .description("Playback speed multiplier applied to Frame");
  b.add_input<decl::Float>("Offset"_ustr)
      .default_value(0.0f)
      .description("Frame offset added after Speed scaling");
  b.add_input<decl::Menu>("Cycle Mode"_ustr)
      .static_items(cycle_mode_items)
      .default_value(MenuValue(int(mc::MotionClipCycleMode::Clamp)))
      .description("Behavior when evaluating outside the MotionClip frame range");
  b.add_input<decl::String>("Root Bone"_ustr)
      .default_value("")
      .optional_label()
      .description("Root bone for Loop Offset accumulation (empty uses primary root)");

  b.add_output<decl::Geometry>("Armature"_ustr)
      .description("Clean posed Armature geometry evaluated at the requested frame");
}

static void node_update(bNodeTree *ntree, bNode *node)
{
  const bNodeSocket *cycle_sock = node->input_by_identifier("Cycle Mode"_ustr);
  const bool show_root = (cycle_sock == nullptr) || (cycle_sock->link != nullptr) ||
                         (static_cast<const bNodeSocketValueMenu *>(cycle_sock->default_value)
                              ->value == int(mc::MotionClipCycleMode::LoopOffset));
  if (bNodeSocket *root_sock = node->input_by_identifier("Root Bone"_ustr)) {
    bke::node_set_socket_availability(*ntree, *root_sock, show_root);
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet clip_geo = params.extract_input<GeometrySet>("MotionClip"_ustr);
  const float frame = params.extract_input<float>("Frame"_ustr);
  const float speed = params.extract_input<float>("Speed"_ustr);
  const float offset = params.extract_input<float>("Offset"_ustr);
  const auto cycle_mode = mc::MotionClipCycleMode(
      params.extract_input<MenuValue>("Cycle Mode"_ustr).value);
  const std::string root_bone = (cycle_mode == mc::MotionClipCycleMode::LoopOffset) ?
                                    params.extract_input<std::string>("Root Bone"_ustr) :
                                    std::string();

  GeometrySet result = mc::evaluate_motionclip(
      clip_geo, frame, speed, offset, cycle_mode, root_bone);
  params.set_output("Armature"_ustr, std::move(result));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeMotionClipEvaluate"_ustr);
  ntype.ui_name = "MotionClip Evaluate";
  ntype.ui_description = "Evaluate a MotionClip at a target frame with smooth TRS/SLERP "
                         "interpolation and cycling";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.updatefunc = node_update;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_motionclip_evaluate_cc
