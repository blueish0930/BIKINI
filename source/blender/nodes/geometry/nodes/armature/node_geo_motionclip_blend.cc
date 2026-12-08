/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_array.hh"

#include "BKE_armature_geometry.hh"
#include "BKE_geometry_fields.hh"

#include "FN_field.hh"
#include "FN_field_evaluation.hh"

#include "BLT_translation.hh"

#include "RNA_types.hh"

#include "GEO_armature_motionclip.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_motionclip_blend_cc {

namespace mc = blender::geometry::motionclip;

static const EnumPropertyItem blend_mode_items[] = {
    {int(mc::MotionClipBlendMode::Blend),
     "BLEND",
     0,
     N_("Blend"),
     N_("Crossfade or layer-blend MotionClip B onto MotionClip A using Factor")},
    {int(mc::MotionClipBlendMode::Additive),
     "ADDITIVE",
     0,
     N_("Additive"),
     N_("Add MotionClip B's pose delta (relative to its rest pose) onto MotionClip A")},
    {int(mc::MotionClipBlendMode::Sequence),
     "SEQUENCE",
     0,
     N_("Sequence"),
     N_("Concatenate MotionClip B after MotionClip A with a smooth crossfade transition")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  auto &clip_a_in =
      b.add_input<decl::Geometry>("MotionClip A"_ustr)
          .description("Primary MotionClip geometry (defines output skeleton hierarchy)");
  b.add_input<decl::Geometry>("MotionClip B"_ustr)
      .description("Secondary MotionClip geometry matched to MotionClip A by bone name");
  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(blend_mode_items)
      .default_value(MenuValue(int(mc::MotionClipBlendMode::Blend)))
      .description("Non-linear clip combination mode");
  b.add_input<decl::Float>("Factor"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Blend or additive weight for Blend and Additive modes");
  b.add_input<decl::Float>("Transition Frames"_ustr)
      .default_value(8.0f)
      .min(0.0f)
      .description("Overlap crossfade length in frames for Sequence mode");
  b.add_input<decl::Bool>("Align Root"_ustr)
      .default_value(true)
      .description("Align MotionClip B's starting root XY position and Z yaw to MotionClip "
                   "A's ending root in Sequence mode");
  b.add_input<decl::String>("Root Bone"_ustr)
      .default_value("")
      .optional_label()
      .description("Root bone used for Sequence root alignment (empty uses primary root)");
  b.add_input<decl::Bool>("Bone Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field({clip_a_in.index()})
      .description("Mask of bones on MotionClip A affected by the blend (for partial-body "
                   "blending)");

  b.add_output<decl::Geometry>("MotionClip"_ustr)
      .description("Combined MotionClip geometry");
}

static void node_update(bNodeTree *ntree, bNode *node)
{
  const bNodeSocket *mode_sock = node->input_by_identifier("Mode"_ustr);
  const bool mode_linked = (mode_sock == nullptr) || (mode_sock->link != nullptr);
  const int mode_val = mode_linked ?
                           int(mc::MotionClipBlendMode::Blend) :
                           static_cast<const bNodeSocketValueMenu *>(mode_sock->default_value)
                               ->value;
  const bool is_seq = mode_linked || (mode_val == int(mc::MotionClipBlendMode::Sequence));
  const bool is_blend_or_add = mode_linked ||
                               (mode_val != int(mc::MotionClipBlendMode::Sequence));

  if (bNodeSocket *s = node->input_by_identifier("Factor"_ustr)) {
    bke::node_set_socket_availability(*ntree, *s, is_blend_or_add);
  }
  if (bNodeSocket *s = node->input_by_identifier("Transition Frames"_ustr)) {
    bke::node_set_socket_availability(*ntree, *s, is_seq);
  }
  if (bNodeSocket *s = node->input_by_identifier("Align Root"_ustr)) {
    bke::node_set_socket_availability(*ntree, *s, is_seq);
  }

  const bNodeSocket *align_sock = node->input_by_identifier("Align Root"_ustr);
  const bool show_root = is_seq &&
                         ((align_sock == nullptr) || (align_sock->link != nullptr) ||
                          (static_cast<const bNodeSocketValueBoolean *>(align_sock->default_value)
                               ->value != 0));
  if (bNodeSocket *s = node->input_by_identifier("Root Bone"_ustr)) {
    bke::node_set_socket_availability(*ntree, *s, show_root);
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet clip_a = params.extract_input<GeometrySet>("MotionClip A"_ustr);
  const GeometrySet clip_b = params.extract_input<GeometrySet>("MotionClip B"_ustr);
  const auto mode = mc::MotionClipBlendMode(params.extract_input<MenuValue>("Mode"_ustr).value);
  const bool is_seq = (mode == mc::MotionClipBlendMode::Sequence);
  const float factor = is_seq ? 0.5f : params.extract_input<float>("Factor"_ustr);
  const float transition_frames = is_seq ? params.extract_input<float>("Transition Frames"_ustr) :
                                           0.0f;
  const bool align_root = is_seq ? params.extract_input<bool>("Align Root"_ustr) : false;
  const std::string root_bone = (is_seq && align_root) ?
                                    params.extract_input<std::string>("Root Bone"_ustr) :
                                    std::string();
  const Field<bool> bone_selection_field = params.extract_input<Field<bool>>("Bone Selection"_ustr);

  Array<bool> bone_selection;
  if (const bke::ArmatureGeometry *arm_a = clip_a.get_armature();
      arm_a != nullptr && arm_a->bones_num() > 0)
  {
    bone_selection.reinitialize(arm_a->bones_num());
    const bke::ArmatureFieldContext bone_ctx(*arm_a);
    fn::FieldEvaluator evaluator(bone_ctx, arm_a->bones_num());
    evaluator.add_with_destination(bone_selection_field, bone_selection.as_mutable_span());
    evaluator.evaluate();
  }

  GeometrySet result = mc::blend_motionclips(clip_a,
                                             clip_b,
                                             mode,
                                             factor,
                                             transition_frames,
                                             bone_selection.as_span(),
                                             align_root,
                                             root_bone);
  params.set_output("MotionClip"_ustr, std::move(result));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeMotionClipBlend"_ustr);
  ntype.ui_name = "MotionClip Blend";
  ntype.ui_description = "Blend, additively layer, or sequence two MotionClips with name-based "
                         "bone matching and partial-body masking";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.updatefunc = node_update;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_motionclip_blend_cc
