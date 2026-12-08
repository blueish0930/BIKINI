/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>

#include "BLI_index_mask.hh"

#include "DNA_mesh_types.h"

#include "BKE_geometry_fields.hh"
#include "BKE_geometry_set.hh"
#include "BKE_mesh.hh"
#include "BKE_wrangle_array.hh"

#include "FN_field.hh"
#include "FN_field_evaluation.hh"

#include "GEO_armature_skinning.hh"
#include "RNA_types.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_bone_capture_correct_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  auto &mesh_in = b.add_input<decl::Geometry>("Mesh"_ustr)
                      .supported_type(bke::GeometryComponent::Type::Mesh)
                      .description("Mesh carrying per-point bone capture attributes");
  b.add_output<decl::Geometry>("Mesh"_ustr)
      .propagate_all({mesh_in.index()})
      .align_with_previous()
      .description("Mesh with smoothed, pruned, capped, and normalized bone weights");
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field({mesh_in.index()})
      .description("Selection of vertices whose skinning weights are corrected");
  b.add_input<decl::String>("Bone Names Attribute"_ustr)
      .default_value("bone_names")
      .optional_label()
      .description("Name of the point attribute containing a string array of bone names");
  b.add_input<decl::String>("Bone Weights Attribute"_ustr)
      .default_value("bone_weights")
      .optional_label()
      .description("Name of the point attribute containing a matching float array of weights");
  b.add_input<decl::Int>("Smooth Iterations"_ustr)
      .default_value(0)
      .min(0)
      .max(500)
      .description("Number of topological Laplacian weight smoothing iterations across mesh edges");
  b.add_input<decl::Float>("Smooth Factor"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Blend factor per smoothing step between vertex weights and neighbor average");
  b.add_input<decl::Float>("Prune Threshold"_ustr)
      .default_value(0.001f)
      .min(0.0f)
      .max(1.0f)
      .description("Minimum weight threshold; bone influences below this value are removed");
  b.add_input<decl::Int>("Max Influences"_ustr)
      .default_value(4)
      .min(1)
      .max(bke::WrangleArrayValue::max_values)
      .description("Maximum number of strongest bone influences kept per vertex");
  b.add_input<decl::Bool>("Normalize"_ustr)
      .default_value(true)
      .description("Normalize remaining per-vertex bone weights to sum to 1.0");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet mesh_geometry = params.extract_input<GeometrySet>("Mesh"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const auto names_attribute = params.extract_input<std::string>("Bone Names Attribute"_ustr);
  const auto weights_attribute = params.extract_input<std::string>("Bone Weights Attribute"_ustr);

  geometry::SkinWeightCorrectParams correct_params;
  correct_params.smooth_iterations = std::max(params.extract_input<int>("Smooth Iterations"_ustr),
                                              0);
  correct_params.smooth_factor = std::clamp(
      params.extract_input<float>("Smooth Factor"_ustr), 0.0f, 1.0f);
  correct_params.prune_threshold = std::max(params.extract_input<float>("Prune Threshold"_ustr),
                                            0.0f);
  correct_params.max_influences = std::clamp(
      params.extract_input<int>("Max Influences"_ustr), 1, bke::WrangleArrayValue::max_values);
  correct_params.normalize = params.extract_input<bool>("Normalize"_ustr);

  Mesh *mesh = mesh_geometry.get_mesh_for_write();
  if (mesh == nullptr || mesh->verts_num == 0) {
    params.set_output("Mesh"_ustr, std::move(mesh_geometry));
    return;
  }

  const bke::MeshFieldContext sel_ctx(*mesh, bke::AttrDomain::Point);
  fn::FieldEvaluator sel_eval(sel_ctx, mesh->verts_num);
  sel_eval.set_selection(selection_field);
  sel_eval.evaluate();
  const IndexMask vert_selection = sel_eval.get_evaluated_selection_as_mask();
  if (vert_selection.is_empty()) {
    params.set_output("Mesh"_ustr, std::move(mesh_geometry));
    return;
  }

  if (!geometry::correct_skin_weights_on_mesh(
          *mesh, vert_selection, names_attribute, weights_attribute, correct_params))
  {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("Expected valid bone name and weight array attributes on mesh points"));
  }

  params.set_output("Mesh"_ustr, std::move(mesh_geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneCaptureCorrect"_ustr);
  ntype.ui_name = "Bone Capture Correct";
  ntype.ui_description =
      "Smooth, prune, cap influences, and normalize per-vertex bone skinning weight arrays";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_capture_correct_cc
