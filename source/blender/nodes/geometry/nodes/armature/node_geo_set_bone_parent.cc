/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_armature_geometry.hh"
#include "BKE_attribute.hh"
#include "BKE_geometry_fields.hh"

#include "DNA_armature_types.h"

#include "FN_field_evaluation.hh"

#include "RNA_types.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_set_bone_parent_cc {

static const EnumPropertyItem inherit_scale_items[] = {
    {BONE_INHERIT_SCALE_FULL,
     "FULL",
     0,
     N_("Full"),
     N_("Inherit full parent scale and shear")},
    {BONE_INHERIT_SCALE_FIX_SHEAR,
     "FIX_SHEAR",
     0,
     N_("Fix Shear"),
     N_("Inherit parent scale without shear by orthogonalizing the transform")},
    {BONE_INHERIT_SCALE_AVERAGE,
     "AVERAGE",
     0,
     N_("Average"),
     N_("Inherit uniform scaling based on the parent's average volume scale")},
    {BONE_INHERIT_SCALE_NONE,
     "NONE",
     0,
     N_("None"),
     N_("Ignore parent scale while keeping parent rotation and location")},
    {BONE_INHERIT_SCALE_ALIGNED,
     "ALIGNED",
     0,
     N_("Aligned"),
     N_("Align parent scale axes to the child bone's local axes")},
    {BONE_INHERIT_SCALE_NONE_LEGACY,
     "NONE_LEGACY",
     0,
     N_("None (Legacy)"),
     N_("Ignore parent scale using the legacy compatibility behavior")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b) {
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Armature"_ustr)
      .supported_type(GeometryComponent::Type::Armature)
      .description("Armature geometry whose bone hierarchy will be modified");
  b.add_output<decl::Geometry>("Armature"_ustr)
      .propagate_all_geometry()
      .align_with_previous()
      .description("Armature geometry to process");
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field()
      .description("Boolean selection mask of bones to affect");
  b.add_input<decl::Int>("Parent Index"_ustr)
      .default_value(-1)
      .min(-1)
      .evaluated_geometry_field()
      .description("New parent bone index to assign (-1 makes the bone a root)");
  b.add_input<decl::Bool>("Connected"_ustr)
      .evaluated_geometry_field()
      .description("Attach the selected child's head to the parent tail");
  b.add_input<decl::Bool>("Inherit Rotation"_ustr)
      .default_value(true)
      .evaluated_geometry_field()
      .description("Whether child bones inherit rotation from their parent bone");
  b.add_input<decl::Menu>("Inherit Scale"_ustr)
      .static_items(inherit_scale_items)
      .default_value(MenuValue(BONE_INHERIT_SCALE_FULL))
      .description("How child bones inherit scale from their parent bone");
}

static void node_geo_exec(GeoNodeExecParams params) {
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const Field<bool> selection_field =
      params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<int> parent_field =
      params.extract_input<Field<int>>("Parent Index"_ustr);
  const Field<bool> connected_field =
      params.extract_input<Field<bool>>("Connected"_ustr);
  const Field<bool> inherit_rotation_field =
      params.extract_input<Field<bool>>("Inherit Rotation"_ustr);
  const int inherit_scale =
      params.extract_input<MenuValue>("Inherit Scale"_ustr).value;

  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write()) {
    const int n = armature->bones_num();
    if (n > 0) {
      Array<bool> selection(n);
      Array<int> new_parents(n);
      Array<bool> connect(n);
      Array<bool> inherit_rotation(n);
      {
        const bke::ArmatureFieldContext context(*armature);
        fn::FieldEvaluator evaluator(context, n);
        evaluator.add_with_destination(selection_field,
                                       selection.as_mutable_span());
        evaluator.add_with_destination(parent_field,
                                       new_parents.as_mutable_span());
        evaluator.add_with_destination(connected_field,
                                       connect.as_mutable_span());
        evaluator.add_with_destination(inherit_rotation_field,
                                       inherit_rotation.as_mutable_span());
        evaluator.evaluate();
      }
      MutableSpan<int> parents = armature->parent_indices_for_write();
      for (int i = 0; i < n; i++) {
        if (selection[i]) {
          const int p = new_parents[i];
          /* Guard against self-parenting or out-of-range indices. */
          parents[i] = (p >= 0 && p < n && p != i) ? p : -1;
        }
      }
      Array<int> visit(n, -1);
      bool cycle = false;
      for (const int i : IndexRange(n)) {
        for (int child = i; child >= 0 && child < n && visit[child] == -1;
             child = parents[child]) {
          visit[child] = i;
          const int parent = parents[child];
          if (parent >= 0 && parent < n && visit[parent] == i) {
            parents[child] = -1;
            cycle = true;
          }
        }
      }
      if (cycle) {
        params.error_message_add(
            NodeWarningType::Warning,
            TIP_("A parent link was removed to prevent a bone cycle"));
      }
      armature->tag_topology_changed();

      auto attributes = armature->attributes_for_write();
      auto connected = attributes.lookup_or_add_for_write_span<bool>(
          "connected", bke::AttrDomain::Bone,
          bke::AttributeInitVArray(VArray<bool>::from_single(false, n)));
      auto rotation = attributes.lookup_or_add_for_write_span<bool>(
          "inherit_rotation", bke::AttrDomain::Bone,
          bke::AttributeInitVArray(VArray<bool>::from_single(true, n)));
      auto scale = attributes.lookup_or_add_for_write_span<int>(
          "inherit_scale", bke::AttrDomain::Bone,
          bke::AttributeInitVArray(
              VArray<int>::from_single(BONE_INHERIT_SCALE_FULL, n)));
      MutableSpan<float4x4> world = armature->world_transforms_for_write();
      MutableSpan<float4x4> rest = armature->rest_transforms_for_write();
      for (const int i : armature->topological_order()) {
        if (!selection[i]) {
          continue;
        }
        const int parent = parents[i];
        connected.span[i] = parent >= 0 && connect[i];
        rotation.span[i] = inherit_rotation[i];
        scale.span[i] = inherit_scale;
        if (connected.span[i]) {
          world[i].location() =
              world[parent].location() + world[parent].y_axis();
          rest[i].location() = rest[parent].location() + rest[parent].y_axis();
        }
      }
      connected.finish();
      rotation.finish();
      scale.finish();
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register() {
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeSetBoneParent"_ustr);
  ntype.ui_name = "Set Bone Parent";
  ntype.ui_description = "Set the parent bone index of selected bones";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

} // namespace blender::nodes::node_geo_set_bone_parent_cc
