/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_unique_hash.hh"

#include "BKE_armature_geometry.hh"
#include "BKE_geometry_fields.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_input_bone_local_transform_cc {

class BoneLocalTransformFieldInput final : public bke::ArmatureFieldInput {
 public:
  BoneLocalTransformFieldInput()
      : bke::ArmatureFieldInput(CPPType::get<float4x4>(), "Bone Local Transform")
  {
  }

  fn::FieldInputValues get_values_for_context(const bke::ArmatureGeometry &armature,
                                              const IndexMask & /*mask*/) const final
  {
    const int n = armature.bones_num();
    Array<float4x4> locals(n);
    for (int i = 0; i < n; i++) {
      locals[i] = armature.compute_local_transform(i);
    }
    return VArray<float4x4>::from_container(std::move(locals));
  }

  void hash_unique(UniqueHashBytes &hash, fn::FieldHashDeep & /*cache*/) const override
  {
    hash.add(uint64_t(71823645911ULL));
  }
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_output<decl::Matrix>("Local Transform"_ustr).structure_type(StructureType::Field)
      .description("Transform of each bone relative to its parent bone (world transform for root bones)");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  auto field = fn::GField::from_input<BoneLocalTransformFieldInput>().typed<float4x4>();
  params.set_output("Local Transform"_ustr, std::move(field));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeInputBoneLocalTransform"_ustr);
  ntype.ui_name = "Bone Local Transform";
  ntype.ui_description = "Retrieve the transform of each bone relative to its parent bone";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_input_bone_local_transform_cc
