/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_array.hh"

#include "BKE_armature_geometry.hh"
#include "BKE_geometry_fields.hh"

#include "FN_field.hh"
#include "FN_field_evaluation.hh"

#include "GEO_armature_motionclip.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_motionclip_extract_cc {

namespace mc = blender::geometry::motionclip;

static void node_declare(NodeDeclarationBuilder &b)
{
  auto &clip_in = b.add_input<decl::Geometry>("MotionClip"_ustr)
                      .description("Input MotionClip geometry");
  b.add_input<decl::Bool>("Bone Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field({clip_in.index()})
      .description("Bones whose motion trails to extract");
  b.add_input<decl::Bool>("Use Range"_ustr)
      .default_value(false)
      .description("Restrict extracted curve points to [Start Frame, End Frame]");
  b.add_input<decl::Float>("Start Frame"_ustr)
      .default_value(0.0f)
      .description("First frame to include in extracted curves when Use Range is enabled");
  b.add_input<decl::Float>("End Frame"_ustr)
      .default_value(24.0f)
      .description("Last frame to include in extracted curves when Use Range is enabled");

  b.add_output<decl::Geometry>("Curves"_ustr)
      .description("Extracted per-bone motion trail curves with clip_frame and clip_transform "
                   "attributes for procedural editing");
}

static void node_update(bNodeTree *ntree, bNode *node)
{
  const bNodeSocket *range_sock = node->input_by_identifier("Use Range"_ustr);
  const bool show_range = (range_sock == nullptr) || (range_sock->link != nullptr) ||
                          (static_cast<const bNodeSocketValueBoolean *>(range_sock->default_value)
                               ->value != 0);
  if (bNodeSocket *s = node->input_by_identifier("Start Frame"_ustr)) {
    bke::node_set_socket_availability(*ntree, *s, show_range);
  }
  if (bNodeSocket *s = node->input_by_identifier("End Frame"_ustr)) {
    bke::node_set_socket_availability(*ntree, *s, show_range);
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet clip_geo = params.extract_input<GeometrySet>("MotionClip"_ustr);
  const Field<bool> bone_sel_field = params.extract_input<Field<bool>>("Bone Selection"_ustr);
  const bool use_range = params.extract_input<bool>("Use Range"_ustr);
  const float start_frame = use_range ? params.extract_input<float>("Start Frame"_ustr) : 0.0f;
  const float end_frame = use_range ? params.extract_input<float>("End Frame"_ustr) : 0.0f;

  Array<bool> bone_selection;
  if (const bke::ArmatureGeometry *arm = clip_geo.get_armature();
      arm != nullptr && arm->bones_num() > 0)
  {
    bone_selection.reinitialize(arm->bones_num());
    const bke::ArmatureFieldContext bone_ctx(*arm);
    fn::FieldEvaluator evaluator(bone_ctx, arm->bones_num());
    evaluator.add_with_destination(bone_sel_field, bone_selection.as_mutable_span());
    evaluator.evaluate();
  }

  GeometrySet result = mc::extract_motionclip_curves(
      clip_geo, bone_selection.as_span(), use_range, start_frame, end_frame);
  params.set_output("Curves"_ustr, std::move(result));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeMotionClipExtract"_ustr);
  ntype.ui_name = "MotionClip Extract";
  ntype.ui_description = "Extract per-bone motion trail curves from a MotionClip for procedural "
                         "editing";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.updatefunc = node_update;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_motionclip_extract_cc
