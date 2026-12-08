/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>

#include "BLI_index_mask.hh"

#include "DNA_mesh_types.h"

#include "BKE_geometry_fields.hh"
#include "BKE_geometry_set.hh"
#include "BKE_mesh.hh"

#include "FN_field.hh"
#include "FN_field_evaluation.hh"

#include "GEO_armature_skinning.hh"
#include "RNA_types.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_bone_capture_mirror_cc {

static const EnumPropertyItem axis_items[] = {
    {0, "X", 0, N_("X"), N_("Mirror across the YZ symmetry plane (X axis)")},
    {1, "Y", 0, N_("Y"), N_("Mirror across the XZ symmetry plane (Y axis)")},
    {2, "Z", 0, N_("Z"), N_("Mirror across the XY symmetry plane (Z axis)")},
    {0, nullptr, 0, nullptr, nullptr}};

static const EnumPropertyItem direction_items[] = {
    {0,
     "POSITIVE_TO_NEGATIVE",
     0,
     N_("Positive to Negative"),
     N_("Copy and mirror weights from the +Axis side onto the -Axis side")},
    {1,
     "NEGATIVE_TO_POSITIVE",
     0,
     N_("Negative to Positive"),
     N_("Copy and mirror weights from the -Axis side onto the +Axis side")},
    {0, nullptr, 0, nullptr, nullptr}};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  auto &mesh_in = b.add_input<decl::Geometry>("Mesh"_ustr)
                      .supported_type(bke::GeometryComponent::Type::Mesh)
                      .description("Symmetric mesh carrying per-point bone capture attributes");
  b.add_output<decl::Geometry>("Mesh"_ustr)
      .propagate_all({mesh_in.index()})
      .align_with_previous()
      .description("Mesh with mirrored bone name and weight array attributes");
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field({mesh_in.index()})
      .description("Selection of target vertices to receive mirrored bone weights");
  b.add_input<decl::Menu>("Axis"_ustr)
      .static_items(axis_items)
      .default_value(MenuValue(0))
      .description("Symmetry axis across which vertex positions and weights are mirrored");
  b.add_input<decl::Menu>("Direction"_ustr)
      .static_items(direction_items)
      .default_value(MenuValue(0))
      .description("Direction of weight mirroring across the symmetry plane");
  b.add_input<decl::Float>("Search Tolerance"_ustr)
      .default_value(0.01f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .description("Maximum distance for KDTree matching between mirrored vertex positions");
  b.add_input<decl::Bool>("Flip Bone Names"_ustr)
      .default_value(true)
      .description(
          "Swap left/right bone naming conventions (.L/.R, _L/_R, .l/.r, Left/Right) on mirrored "
          "influences");
  b.add_input<decl::String>("Bone Names Attribute"_ustr)
      .default_value("bone_names")
      .optional_label()
      .description("Name of the point attribute containing a string array of bone names");
  b.add_input<decl::String>("Bone Weights Attribute"_ustr)
      .default_value("bone_weights")
      .optional_label()
      .description("Name of the point attribute containing a matching float array of weights");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet mesh_geometry = params.extract_input<GeometrySet>("Mesh"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const int axis = std::clamp(params.extract_input<MenuValue>("Axis"_ustr).value, 0, 2);
  const bool positive_to_negative =
      (params.extract_input<MenuValue>("Direction"_ustr).value == 0);
  const float search_tolerance = std::max(params.extract_input<float>("Search Tolerance"_ustr),
                                          0.0f);
  const bool flip_bone_names = params.extract_input<bool>("Flip Bone Names"_ustr);
  const auto names_attribute = params.extract_input<std::string>("Bone Names Attribute"_ustr);
  const auto weights_attribute = params.extract_input<std::string>("Bone Weights Attribute"_ustr);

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

  if (!geometry::mirror_skin_weights_on_mesh(*mesh,
                                             vert_selection,
                                             axis,
                                             positive_to_negative,
                                             search_tolerance,
                                             flip_bone_names,
                                             names_attribute,
                                             weights_attribute))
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
  geo_node_type_base(&ntype, "GeometryNodeBoneCaptureMirror"_ustr);
  ntype.ui_name = "Bone Capture Mirror";
  ntype.ui_description =
      "Mirror per-vertex bone skinning weights across a symmetry plane with automatic left/right "
      "bone name flipping";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_capture_mirror_cc
