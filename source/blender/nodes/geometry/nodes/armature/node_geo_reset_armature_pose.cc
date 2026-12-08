/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_armature_geometry.hh"
#include "BKE_geometry_fields.hh"

#include "FN_field_evaluation.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_reset_armature_pose_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Armature"_ustr)
      .supported_type(GeometryComponent::Type::Armature)
      .description("Armature geometry to reset to its rest pose");
  b.add_output<decl::Geometry>("Armature"_ustr)
      .propagate_all_geometry()
      .align_with_previous()
      .description("Armature geometry to process");
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field()
      .description("Boolean selection mask of bones to affect");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);

  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write()) {
    const int n = armature->bones_num();
    if (n > 0) {
      Array<bool> selection(n);
      {
        const bke::ArmatureFieldContext context(*armature);
        fn::FieldEvaluator evaluator(context, n);
        evaluator.add_with_destination(selection_field, selection.as_mutable_span());
        evaluator.evaluate();
      }
      const Span<float4x4> rests = armature->rest_transforms();
      MutableSpan<float4x4> worlds = armature->world_transforms_for_write();
      for (int i = 0; i < n; i++) {
        if (selection[i]) {
          worlds[i] = rests[i];
        }
      }
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeResetArmaturePose"_ustr);
  ntype.ui_name = "Reset Armature Pose";
  ntype.ui_description = "Reset selected bones' world transforms to their rest transforms";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_reset_armature_pose_cc
