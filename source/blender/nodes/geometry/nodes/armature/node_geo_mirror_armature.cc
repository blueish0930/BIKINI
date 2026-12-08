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

namespace blender::nodes::node_geo_mirror_armature_cc {

namespace at = blender::geometry::armature_tools;

static const EnumPropertyItem mirror_mode_items[] = {
    {int(at::MirrorMode::Skeleton),
     "SKELETON",
     0,
     N_("Skeleton"),
     N_("Mirror skeleton topology and create mirrored bones")},
    {int(at::MirrorMode::Pose),
     "POSE",
     0,
     N_("Pose"),
     N_("Mirror current world pose transforms across matching L/R bones")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem mirror_axis_items[] = {
    {int(at::MirrorAxis::X), "X", 0, N_("X"), N_("Mirror across the YZ plane (flip X)")},
    {int(at::MirrorAxis::Y), "Y", 0, N_("Y"), N_("Mirror across the XZ plane (flip Y)")},
    {int(at::MirrorAxis::Z), "Z", 0, N_("Z"), N_("Mirror across the XY plane (flip Z)")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Armature"_ustr)
      .supported_type(GeometryComponent::Type::Armature)
      .description("Armature geometry to mirror");
  b.add_output<decl::Geometry>("Armature"_ustr)
      .propagate_all_geometry()
      .align_with_previous()
      .description("Armature geometry to process");
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field()
      .description("Bones to mirror");
  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(mirror_mode_items)
      .default_value(MenuValue(int(at::MirrorMode::Skeleton)))
      .description("Mirror skeleton topology or mirror current pose across matching bones");
  b.add_input<decl::Menu>("Axis"_ustr)
      .static_items(mirror_axis_items)
      .default_value(MenuValue(int(at::MirrorAxis::X)))
      .description("Axis across which to mirror");
  b.add_input<decl::Bool>("Flip Bone Names"_ustr)
      .default_value(true)
      .description("Swap left/right naming conventions (.L/.R, _L/_R, Left/Right)");
  b.add_input<decl::Bool>("Keep Original"_ustr)
      .default_value(true)
      .description("Keep original bones when mirroring in Skeleton mode");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);

  at::MirrorArmatureParams mirror_params;
  mirror_params.mode = at::MirrorMode(params.extract_input<MenuValue>("Mode"_ustr).value);
  mirror_params.axis = at::MirrorAxis(params.extract_input<MenuValue>("Axis"_ustr).value);
  mirror_params.flip_bone_names = params.extract_input<bool>("Flip Bone Names"_ustr);
  mirror_params.keep_original = params.extract_input<bool>("Keep Original"_ustr);

  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write()) {
    const int n = armature->bones_num();
    if (n > 0) {
      const bke::ArmatureFieldContext context(*armature);
      fn::FieldEvaluator evaluator(context, n);
      evaluator.set_selection(selection_field);
      evaluator.evaluate();
      const IndexMask selection = evaluator.get_evaluated_selection_as_mask();
      at::mirror_armature(*armature, selection, mirror_params);
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeMirrorArmature"_ustr);
  ntype.ui_name = "Mirror Armature";
  ntype.ui_description =
      "Mirror an armature skeleton or pose across an axis without negative-determinant inversion";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_mirror_armature_cc
