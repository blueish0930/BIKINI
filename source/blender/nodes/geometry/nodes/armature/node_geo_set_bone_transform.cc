/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_armature_util.hh"

namespace blender::nodes::node_geo_set_bone_transform_cc {

enum class SetTransformSpace : int {
  World = 0,
  Local = 1,
  Rest = 2,
};

enum class SetTransformMode : int {
  Replace = 0,
  Multiply = 1,
};

static const EnumPropertyItem space_items[] = {
    {int(SetTransformSpace::World), "WORLD", 0, N_("World"), N_("Modify world_transform directly")},
    {int(SetTransformSpace::Local),
     "LOCAL",
     0,
     N_("Local"),
     N_("Modify bone transform relative to parent world transform")},
    {int(SetTransformSpace::Rest), "REST", 0, N_("Rest"), N_("Modify rest_transform directly")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem mode_items[] = {
    {int(SetTransformMode::Replace), "REPLACE", 0, N_("Replace"), N_("Replace existing transform")},
    {int(SetTransformMode::Multiply),
     "MULTIPLY",
     0,
     N_("Multiply"),
     N_("Multiply existing transform by input transform")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Armature"_ustr)
      .supported_type(GeometryComponent::Type::Armature)
      .description("Armature geometry whose bone transforms will be modified");
  b.add_output<decl::Geometry>("Armature"_ustr)
      .propagate_all_geometry()
      .align_with_previous()
      .description("Armature geometry to process");
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field()
      .description("Boolean selection mask of bones to affect");
  b.add_input<decl::Matrix>("Transform"_ustr).evaluated_geometry_field()
      .description("4x4 transform matrix to apply to selected bones");
  b.add_input<decl::Menu>("Space"_ustr)
      .static_items(space_items)
      .default_value(MenuValue(int(SetTransformSpace::World)))
      .description("Coordinate space in which the transform is applied (World, Local, or Rest)");
  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(mode_items)
      .default_value(MenuValue(int(SetTransformMode::Replace)))
      .description("Whether to replace the existing transform or multiply it");
  armature_node_util::add_constraint_propagate_socket(b);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<float4x4> transform_field = params.extract_input<Field<float4x4>>("Transform"_ustr);
  const auto space = SetTransformSpace(params.extract_input<MenuValue>("Space"_ustr).value);
  const auto mode = SetTransformMode(params.extract_input<MenuValue>("Mode"_ustr).value);
  const bool propagate = params.extract_input<bool>("Propagate to Children"_ustr);

  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write()) {
    const int n = armature->bones_num();
    if (n > 0) {
      Array<bool> selection(n);
      Array<float4x4> transforms(n);
      {
        const bke::ArmatureFieldContext context(*armature);
        fn::FieldEvaluator evaluator(context, n);
        evaluator.add_with_destination(selection_field, selection.as_mutable_span());
        evaluator.add_with_destination(transform_field, transforms.as_mutable_span());
        evaluator.evaluate();
      }

      const Span<int> topo = armature->topological_order();
      for (const int bone_i : topo) {
        if (!selection[bone_i]) {
          continue;
        }
        if (space == SetTransformSpace::Rest) {
          MutableSpan<float4x4> rests = armature->rest_transforms_for_write();
          rests[bone_i] = (mode == SetTransformMode::Replace) ? transforms[bone_i] :
                                                                (rests[bone_i] * transforms[bone_i]);
          continue;
        }

        const float4x4 old_world = armature->world_transforms()[bone_i];
        float4x4 new_world = old_world;

        if (space == SetTransformSpace::World) {
          new_world = (mode == SetTransformMode::Replace) ? transforms[bone_i] :
                                                            (transforms[bone_i] * old_world);
        }
        else {
          /* Local space relative to parent world transform. */
          const int parent_idx = armature->parent_indices()[bone_i];
          const float4x4 parent_world = (parent_idx >= 0 && parent_idx < n && parent_idx != bone_i) ?
                                            armature->world_transforms()[parent_idx] :
                                            float4x4::identity();
          if (mode == SetTransformMode::Replace) {
            new_world = parent_world * transforms[bone_i];
          }
          else {
            const float4x4 cur_local = armature_node_util::safe_invert(parent_world) * old_world;
            new_world = parent_world * (cur_local * transforms[bone_i]);
          }
        }

        armature->world_transforms_for_write()[bone_i] = new_world;
        if (propagate) {
          const float4x4 delta = new_world * armature_node_util::safe_invert(old_world);
          armature->propagate_world_delta_to_children(bone_i, delta);
        }
      }
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeSetBoneTransform"_ustr);
  ntype.ui_name = "Set Bone Transform";
  ntype.ui_description = "Set or multiply the transform of selected bones";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_set_bone_transform_cc
