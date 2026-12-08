/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_armature_geometry.hh"
#include "BKE_geometry_fields.hh"

#include "FN_field_evaluation.hh"

#include "GEO_armature_tools.hh"

#include "BLT_translation.hh"
#include "RNA_types.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_orient_bones_cc {

namespace at = blender::geometry::armature_tools;

static const EnumPropertyItem aim_mode_items[] = {
    {int(at::OrientAimMode::ToChild),
     "TO_CHILD",
     0,
     N_("To Child"),
     N_("Aim +Y toward the first child bone's head")},
    {int(at::OrientAimMode::ToVector),
     "TO_VECTOR",
     0,
     N_("To Vector"),
     N_("Keep bone +Y direction and align Z/X to Up Vector")},
    {int(at::OrientAimMode::AlignParent),
     "ALIGN_PARENT",
     0,
     N_("Align Parent"),
     N_("Align roll orientation to match the parent bone frame")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Armature"_ustr)
      .supported_type(GeometryComponent::Type::Armature)
      .description("Armature geometry whose bone frames will be oriented");
  b.add_output<decl::Geometry>("Armature"_ustr)
      .propagate_all_geometry()
      .align_with_previous()
      .description("Armature geometry to process");
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field()
      .description("Bones to orient");
  b.add_input<decl::Menu>("Aim Mode"_ustr)
      .static_items(aim_mode_items)
      .default_value(MenuValue(int(at::OrientAimMode::ToChild)))
      .description("How to compute each bone's +Y aim direction and roll frame");
  b.add_input<decl::Vector>("Up Vector"_ustr)
      .default_value(float3(0.0f, 0.0f, 1.0f))
      .description("Reference up vector for aligning the bone Z/X plane");
  b.add_input<decl::Bool>("Update Rest"_ustr)
      .default_value(true)
      .description("Update rest transforms");
  b.add_input<decl::Bool>("Update World"_ustr)
      .default_value(true)
      .description("Update world pose transforms");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);

  at::OrientBonesParams orient_params;
  orient_params.aim_mode = at::OrientAimMode(params.extract_input<MenuValue>("Aim Mode"_ustr).value);
  orient_params.up_vector = params.extract_input<float3>("Up Vector"_ustr);
  orient_params.update_rest = params.extract_input<bool>("Update Rest"_ustr);
  orient_params.update_world = params.extract_input<bool>("Update World"_ustr);

  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write()) {
    const int n = armature->bones_num();
    if (n > 0) {
      const bke::ArmatureFieldContext context(*armature);
      fn::FieldEvaluator evaluator(context, n);
      evaluator.set_selection(selection_field);
      evaluator.evaluate();
      const IndexMask selection = evaluator.get_evaluated_selection_as_mask();
      at::orient_bones(*armature, selection, orient_params);
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeOrientBones"_ustr);
  ntype.ui_name = "Orient Bones";
  ntype.ui_description =
      "Recompute orthonormal right-handed bone frames with +Y along the bone axis";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_orient_bones_cc
