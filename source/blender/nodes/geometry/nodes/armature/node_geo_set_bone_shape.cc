/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_armature_util.hh"

#include "GEO_realize_instances.hh"

namespace blender::nodes::node_geo_set_bone_shape_cc {

using bke::BoneShapeType;

static const EnumPropertyItem shape_items[] = {
    {int(BoneShapeType::Octahedral),
     "OCTAHEDRAL",
     0,
     N_("Octahedral"),
     N_("Default octahedral bone display shape")},
    {int(BoneShapeType::Stick),
     "STICK",
     0,
     N_("Stick"),
     N_("Thin stick bone display shape")},
    {int(BoneShapeType::Box),
     "BOX",
     0,
     N_("Box"),
     N_("Box (B-Bone) display shape")},
    {int(BoneShapeType::Sphere),
     "SPHERE",
     0,
     N_("Sphere"),
     N_("Envelope sphere display shape")},
    {int(BoneShapeType::Wire),
     "WIRE",
     0,
     N_("Wire"),
     N_("Wireframe line display shape")},
    {int(BoneShapeType::Custom),
     "CUSTOM",
     0,
     N_("Custom"),
     N_("Use a custom mesh or curve geometry as the bone display shape")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b) {
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Armature"_ustr)
      .supported_type(GeometryComponent::Type::Armature)
      .description("Armature geometry to process");
  b.add_output<decl::Geometry>("Armature"_ustr)
      .propagate_all_geometry()
      .align_with_previous()
      .description("Armature geometry to process");
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field()
      .description("Boolean selection mask of bones to affect");
  b.add_input<decl::Menu>("Shape"_ustr)
      .static_items(shape_items)
      .default_value(MenuValue(int(BoneShapeType::Octahedral)))
      .description("Viewport display shape style for selected bones");
  b.add_input<decl::Geometry>("Custom Shape"_ustr)
      .supported_type({GeometryComponent::Type::Mesh,
                       GeometryComponent::Type::Curve,
                       GeometryComponent::Type::Instance})
      .usage_by_single_menu(int(BoneShapeType::Custom))
      .description("Mesh or curve to draw in bone-local coordinates");
  b.add_input<decl::Vector>("Offset"_ustr)
      .evaluated_geometry_field()
      .description("Translation in bone-local coordinates");
  b.add_input<decl::Rotation>("Rotation"_ustr).evaluated_geometry_field()
      .description("Local rotation offset applied to the bone display shape");
  b.add_input<decl::Vector>("Scale"_ustr)
      .default_value(float3(1.0f))
      .evaluated_geometry_field()
      .description("Local scale multiplier applied to the bone display shape");
  b.add_input<decl::Bool>("Wireframe"_ustr).evaluated_geometry_field()
      .description("Draw the bone display shape in wireframe mode");
  b.add_input<decl::Color>("Color"_ustr)
      .default_value(ColorGeometry4f(0.0f, 0.0f, 0.0f, 0.0f))
      .evaluated_geometry_field()
      .description("Shape color, with alpha controlling the blend with the "
                   "viewport theme");
}

static void node_geo_exec(GeoNodeExecParams params) {
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  bke::ArmatureGeometry *armature = geometry.get_armature_for_write();
  if (!armature || armature->is_empty()) {
    params.set_output("Armature"_ustr, std::move(geometry));
    return;
  }

  const auto type =
      BoneShapeType(params.extract_input<MenuValue>("Shape"_ustr).value);
  const bke::ArmatureFieldContext context(*armature);
  fn::FieldEvaluator evaluator(context, armature->bones_num());
  evaluator.set_selection(params.extract_input<Field<bool>>("Selection"_ustr));
  evaluator.add(params.extract_input<Field<float3>>("Offset"_ustr));
  evaluator.add(params.extract_input<Field<math::Quaternion>>("Rotation"_ustr));
  evaluator.add(params.extract_input<Field<float3>>("Scale"_ustr));
  evaluator.add(params.extract_input<Field<bool>>("Wireframe"_ustr));
  evaluator.add(params.extract_input<Field<ColorGeometry4f>>("Color"_ustr));
  evaluator.evaluate();

  const IndexMask &selection = evaluator.get_evaluated_selection_as_mask();
  if (!selection.is_empty()) {
    int custom_index = -1;
    if (type == BoneShapeType::Custom) {
      GeometrySet shape =
          params.extract_input<GeometrySet>("Custom Shape"_ustr);
      if (shape.has_instances()) {
        shape = geometry::realize_instances(std::move(shape), {}).geometry;
      }
      shape.keep_only(
          {GeometryComponent::Type::Mesh, GeometryComponent::Type::Curve});
      if (!shape.is_empty()) {
        custom_index = armature->add_custom_shape_geometry(std::move(shape));
      } else {
        params.error_message_add(NodeWarningType::Warning,
                                 TIP_("Custom Shape needs a mesh or curve"));
      }
    }

    MutableSpan<int8_t> types = armature->bone_shape_types_for_write();
    MutableSpan<float3> offsets = armature->bone_shape_offsets_for_write();
    MutableSpan<math::Quaternion> rotations =
        armature->bone_shape_rotations_for_write();
    MutableSpan<float3> scales = armature->bone_shape_scales_for_write();
    MutableSpan<bool> wireframes = armature->bone_shape_wireframes_for_write();
    MutableSpan<ColorGeometry4f> colors =
        armature->bone_shape_colors_for_write();
    MutableSpan<int> custom_indices =
        armature->bone_shape_geometry_indices_for_write();
    const auto offset = evaluator.get_evaluated<float3>(0);
    const auto rotation = evaluator.get_evaluated<math::Quaternion>(1);
    const auto scale = evaluator.get_evaluated<float3>(2);
    const auto wireframe = evaluator.get_evaluated<bool>(3);
    const auto color = evaluator.get_evaluated<ColorGeometry4f>(4);
    selection.foreach_index([&](const int i) {
      types[i] = int8_t(type == BoneShapeType::Custom && custom_index < 0
                            ? BoneShapeType::Octahedral
                            : type);
      offsets[i] = offset[i];
      rotations[i] = rotation[i];
      scales[i] = scale[i];
      wireframes[i] = wireframe[i];
      colors[i] = color[i];
      custom_indices[i] = custom_index;
    });
  }
  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register() {
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeSetBoneShape"_ustr);
  ntype.ui_name = "Set Bone Shape";
  ntype.ui_description = "Set the viewport display shape of selected bones";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

} // namespace blender::nodes::node_geo_set_bone_shape_cc
