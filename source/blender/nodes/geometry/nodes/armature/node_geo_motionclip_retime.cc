/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLT_translation.hh"

#include "RNA_types.hh"

#include "GEO_armature_motionclip.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_motionclip_retime_cc {

namespace mc = blender::geometry::motionclip;

static const EnumPropertyItem cycle_mode_items[] = {
    {int(mc::MotionClipCycleMode::Clamp),
     "CLAMP",
     0,
     N_("Clamp"),
     N_("Hold boundary poses")},
    {int(mc::MotionClipCycleMode::Loop),
     "LOOP",
     0,
     N_("Loop"),
     N_("Repeat the clip periodically")},
    {int(mc::MotionClipCycleMode::PingPong),
     "PING_PONG",
     0,
     N_("Ping Pong"),
     N_("Alternate forward and backward cycles")},
    {int(mc::MotionClipCycleMode::LoopOffset),
     "LOOP_OFFSET",
     0,
     N_("Loop Offset"),
     N_("Repeat while accumulating root locomotion across each cycle")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("MotionClip"_ustr)
      .description("Input MotionClip geometry");
  b.add_output<decl::Geometry>("MotionClip"_ustr)
      .align_with_previous()
      .description("Retimed, trimmed, resampled, or cycled MotionClip geometry");

  b.add_input<decl::Bool>("Use Range"_ustr)
      .default_value(false)
      .description("Trim/crop the MotionClip to [Start Frame, End Frame]");
  b.add_input<decl::Float>("Start Frame"_ustr)
      .default_value(0.0f)
      .description("Start frame when Use Range is enabled");
  b.add_input<decl::Float>("End Frame"_ustr)
      .default_value(24.0f)
      .description("End frame when Use Range is enabled");

  b.add_input<decl::Float>("Speed"_ustr)
      .default_value(1.0f)
      .min(0.001f)
      .description("Playback speed multiplier (>1 speeds up / shortens duration)");
  b.add_input<decl::Float>("Offset"_ustr)
      .default_value(0.0f)
      .description("Frame shift added to all output keyframes");
  b.add_input<decl::Bool>("Reverse"_ustr)
      .default_value(false)
      .description("Reverse the clip playback order");

  b.add_input<decl::Bool>("Resample"_ustr)
      .default_value(false)
      .description("Resample the clip uniformly at Frame Step intervals");
  b.add_input<decl::Float>("Frame Step"_ustr)
      .default_value(1.0f)
      .min(0.05f)
      .description("Frame spacing when Resample is enabled");

  b.add_input<decl::Int>("Cycles"_ustr)
      .default_value(1)
      .min(1)
      .max(200)
      .description("Number of cycles to bake into the output MotionClip");
  b.add_input<decl::Menu>("Cycle Mode"_ustr)
      .static_items(cycle_mode_items)
      .default_value(MenuValue(int(mc::MotionClipCycleMode::Loop)))
      .description("How repeated cycles are generated when Cycles > 1");
  b.add_input<decl::String>("Root Bone"_ustr)
      .default_value("")
      .optional_label()
      .description("Root bone for Loop Offset accumulation (empty uses primary root)");
}

static void node_update(bNodeTree *ntree, bNode *node)
{
  auto is_bool_active = [&](const UString id) {
    const bNodeSocket *s = node->input_by_identifier(id);
    return (s == nullptr) || (s->link != nullptr) ||
           (static_cast<const bNodeSocketValueBoolean *>(s->default_value)->value != 0);
  };

  const bool show_range = is_bool_active("Use Range"_ustr);
  if (bNodeSocket *s = node->input_by_identifier("Start Frame"_ustr)) {
    bke::node_set_socket_availability(*ntree, *s, show_range);
  }
  if (bNodeSocket *s = node->input_by_identifier("End Frame"_ustr)) {
    bke::node_set_socket_availability(*ntree, *s, show_range);
  }

  const bool show_resample = is_bool_active("Resample"_ustr);
  if (bNodeSocket *s = node->input_by_identifier("Frame Step"_ustr)) {
    bke::node_set_socket_availability(*ntree, *s, show_resample);
  }

  const bNodeSocket *mode_sock = node->input_by_identifier("Cycle Mode"_ustr);
  const bool is_loop_offset = (mode_sock == nullptr) || (mode_sock->link != nullptr) ||
                              (static_cast<const bNodeSocketValueMenu *>(mode_sock->default_value)
                                   ->value == int(mc::MotionClipCycleMode::LoopOffset));
  if (bNodeSocket *s = node->input_by_identifier("Root Bone"_ustr)) {
    bke::node_set_socket_availability(*ntree, *s, is_loop_offset);
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet clip_geo = params.extract_input<GeometrySet>("MotionClip"_ustr);
  const bool use_range = params.extract_input<bool>("Use Range"_ustr);
  const float start_frame = use_range ? params.extract_input<float>("Start Frame"_ustr) : 0.0f;
  const float end_frame = use_range ? params.extract_input<float>("End Frame"_ustr) : 0.0f;
  const float speed = params.extract_input<float>("Speed"_ustr);
  const float offset = params.extract_input<float>("Offset"_ustr);
  const bool reverse = params.extract_input<bool>("Reverse"_ustr);
  const bool resample = params.extract_input<bool>("Resample"_ustr);
  const float frame_step = resample ? params.extract_input<float>("Frame Step"_ustr) : 1.0f;
  const int cycles = params.extract_input<int>("Cycles"_ustr);
  const auto cycle_mode = mc::MotionClipCycleMode(
      params.extract_input<MenuValue>("Cycle Mode"_ustr).value);
  const std::string root_bone = (cycle_mode == mc::MotionClipCycleMode::LoopOffset) ?
                                    params.extract_input<std::string>("Root Bone"_ustr) :
                                    std::string();

  GeometrySet result = mc::retime_motionclip(clip_geo,
                                             use_range,
                                             start_frame,
                                             end_frame,
                                             speed,
                                             offset,
                                             reverse,
                                             resample,
                                             frame_step,
                                             cycles,
                                             cycle_mode,
                                             root_bone);
  params.set_output("MotionClip"_ustr, std::move(result));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeMotionClipRetime"_ustr);
  ntype.ui_name = "MotionClip Retime";
  ntype.ui_description = "Trim, time-scale, offset, reverse, resample, and cycle a MotionClip";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.updatefunc = node_update;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_motionclip_retime_cc
