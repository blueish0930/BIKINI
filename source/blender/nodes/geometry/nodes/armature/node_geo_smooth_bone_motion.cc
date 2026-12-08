/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_armature_geometry.hh"
#include "BKE_geometry_fields.hh"

#include "FN_field_evaluation.hh"

#include "GEO_armature_tools.hh"

#include "RNA_types.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_smooth_bone_motion_cc {

namespace at = blender::geometry::armature_tools;

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Armature"_ustr)
      .supported_type(GeometryComponent::Type::Armature)
      .description("Armature geometry (typically inside a Simulation Zone)");
  b.add_output<decl::Geometry>("Armature"_ustr)
      .propagate_all_geometry()
      .align_with_previous()
      .description("Armature geometry to process");
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field()
      .description("Bones whose motion will be temporally smoothed");
  b.add_input<decl::Float>("Smooth Factor"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Temporal smoothing weight (0 = raw current pose, higher = smoother)");
  b.add_input<decl::Bool>("Smooth Position"_ustr)
      .default_value(true)
      .description("Smooth bone head positions linearly");
  b.add_input<decl::Bool>("Smooth Rotation"_ustr)
      .default_value(true)
      .description("Smooth bone orientations via shortest-arc quaternion SLERP");
  b.add_input<decl::Bool>("Smooth Scale"_ustr)
      .default_value(false)
      .description("Smooth bone axis scales");
  b.add_input<decl::Bool>("Reset"_ustr)
      .default_value(false)
      .description("Clear stored previous-frame transforms and reset to the current pose");
  b.add_input<decl::Float>("Influence"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Blend weight of the smoothed pose");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);

  at::SmoothBoneMotionParams smooth_params;
  smooth_params.smooth_factor = params.extract_input<float>("Smooth Factor"_ustr);
  smooth_params.smooth_position = params.extract_input<bool>("Smooth Position"_ustr);
  smooth_params.smooth_rotation = params.extract_input<bool>("Smooth Rotation"_ustr);
  smooth_params.smooth_scale = params.extract_input<bool>("Smooth Scale"_ustr);
  smooth_params.reset = params.extract_input<bool>("Reset"_ustr);
  smooth_params.influence = params.extract_input<float>("Influence"_ustr);

  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write()) {
    const int n = armature->bones_num();
    if (n > 0) {
      const bke::ArmatureFieldContext context(*armature);
      fn::FieldEvaluator evaluator(context, n);
      evaluator.set_selection(selection_field);
      evaluator.evaluate();
      const IndexMask selection = evaluator.get_evaluated_selection_as_mask();
      at::smooth_bone_motion(*armature, selection, smooth_params);
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeSmoothBoneMotion"_ustr);
  ntype.ui_name = "Smooth Bone Motion";
  ntype.ui_description =
      "Temporally smooth bone transforms in a Simulation Zone using linear translation and "
      "shortest-arc quaternion SLERP";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_smooth_bone_motion_cc
