/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_unique_hash.hh"

#include "node_geo_armature_util.hh"

namespace blender::nodes::node_geo_bone_length_cc {

class BoneLengthFieldInput final : public bke::ArmatureFieldInput {
  bool rest_;

public:
  explicit BoneLengthFieldInput(const bool rest)
      : bke::ArmatureFieldInput(CPPType::get<float>(),
                                rest ? "Rest Length" : "Length"),
        rest_(rest) {}

  GVArray get_varray_for_context(const bke::ArmatureGeometry &armature,
                                 const IndexMask & /*mask*/) const final {
    const Span<float4x4> transforms =
        rest_ ? armature.rest_transforms() : armature.world_transforms();
    return VArray<float>::from_func(
        transforms.size(), [transforms](const int64_t i) {
          return bke::bone_length_from_transform(transforms[i]);
        });
  }

  void hash_unique(UniqueHashBytes &hash,
                   fn::FieldHashDeep & /*cache*/) const override {
    hash.add(uint64_t(0xb1938495ca767de7));
    hash.add(rest_);
  }
};

static void length_declare(NodeDeclarationBuilder &b) {
  b.add_output<decl::Float>("Length"_ustr).structure_type(StructureType::Field)
      .description("Current posed length of each bone along its +Y axis");
  b.add_output<decl::Float>("Rest Length"_ustr)
      .structure_type(StructureType::Field)
      .description("Rest-pose length of each bone along its +Y axis");
}

static void length_execute(GeoNodeExecParams params) {
  params.set_output(
      "Length"_ustr,
      fn::GField::from_input<BoneLengthFieldInput>(false).typed<float>());
  params.set_output(
      "Rest Length"_ustr,
      fn::GField::from_input<BoneLengthFieldInput>(true).typed<float>());
}

static void length_register() {
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeInputBoneLength"_ustr);
  ntype.ui_name = "Bone Length";
  ntype.ui_description =
      "Read the head-to-tail length of the posed and rest transforms";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = length_declare;
  ntype.geometry_node_execute = length_execute;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(length_register)

enum class TransformMode : int { Pose, Rest, Both };

static const EnumPropertyItem mode_items[] = {
    {int(TransformMode::Pose), "POSE", 0, N_("Pose"), N_("Modify only the posed world transforms")},
    {int(TransformMode::Rest), "REST", 0, N_("Rest"), N_("Modify only the rest transforms")},
    {int(TransformMode::Both),
     "BOTH",
     0,
     N_("Pose and Rest"),
     N_("Modify both the posed and rest transforms")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void set_length_declare(NodeDeclarationBuilder &b) {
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
  b.add_input<decl::Float>("Length"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .evaluated_geometry_field()
      .description("Current posed length of each bone along its +Y axis");
  b.add_input<decl::Menu>("Space"_ustr)
      .static_items(mode_items)
      .default_value(MenuValue(int(TransformMode::Pose)))
      .description("Coordinate space in which bone length is evaluated or modified");
  b.add_input<decl::Bool>("Move Connected Children"_ustr)
      .default_value(true)
      .description("Move descendants whose head shared the old parent tail in "
                   "this transform");
}

static void resize_bones(const bke::ArmatureGeometry &armature,
                         const IndexMask &selection,
                         const VArray<float> &lengths,
                         const bool move_connected_children,
                         const MutableSpan<float4x4> transforms) {
  const Array<float4x4> original(transforms.as_span());
  selection.foreach_index([&](const int i) {
    const float length = std::max(lengths[i], 1e-6f);
    const float3 axis = original[i].y_axis();
    transforms[i].y_axis() = length * (math::length_squared(axis) > 1e-12f
                                           ? math::normalize(axis)
                                           : float3(0.0f, 1.0f, 0.0f));
  });
  if (!move_connected_children) {
    return;
  }

  const Span<int> parents = armature.parent_indices();
  const auto connected =
      *armature.attributes().lookup<bool>("connected", bke::AttrDomain::Bone);
  for (const int i : armature.topological_order()) {
    const int parent = parents[i];
    if (parent < 0 || parent >= transforms.size() || parent == i) {
      continue;
    }
    const float3 old_tail =
        original[parent].location() + original[parent].y_axis();
    if (connected ? connected[i]
                  : math::distance_squared(original[i].location(), old_tail) <=
                        1e-10f) {
      transforms[i].location() =
          transforms[parent].location() + transforms[parent].y_axis();
    }
  }
}

static void set_length_execute(GeoNodeExecParams params) {
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write()) {
    const auto space =
        TransformMode(params.extract_input<MenuValue>("Space"_ustr).value);
    const bool move_children =
        params.extract_input<bool>("Move Connected Children"_ustr);
    const bke::ArmatureFieldContext context(*armature);
    fn::FieldEvaluator evaluator(context, armature->bones_num());
    evaluator.set_selection(
        params.extract_input<Field<bool>>("Selection"_ustr));
    Array<float> lengths(armature->bones_num());
    evaluator.add_with_destination(
        params.extract_input<Field<float>>("Length"_ustr),
        lengths.as_mutable_span());
    evaluator.evaluate();
    const IndexMask &selection = evaluator.get_evaluated_selection_as_mask();
    if (space != TransformMode::Rest) {
      resize_bones(*armature, selection, VArray<float>::from_span(lengths),
                   move_children, armature->world_transforms_for_write());
    }
    if (space != TransformMode::Pose) {
      resize_bones(*armature, selection, VArray<float>::from_span(lengths),
                   move_children, armature->rest_transforms_for_write());
    }
  }
  params.set_output("Armature"_ustr, std::move(geometry));
}

static void set_length_register() {
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeSetBoneLength"_ustr);
  ntype.ui_name = "Set Bone Length";
  ntype.ui_description = "Set the head-to-tail length of selected bones";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = set_length_declare;
  ntype.geometry_node_execute = set_length_execute;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(set_length_register)

} // namespace blender::nodes::node_geo_bone_length_cc
