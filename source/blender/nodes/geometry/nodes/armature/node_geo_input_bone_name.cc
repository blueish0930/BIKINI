/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_unique_hash.hh"

#include "BKE_armature_geometry.hh"
#include "BKE_geometry_fields.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_input_bone_name_cc {

class BoneNameFieldInput final : public bke::ArmatureFieldInput {
 public:
  BoneNameFieldInput() : bke::ArmatureFieldInput(CPPType::get<std::string>(), "Bone Name") {}

  fn::FieldInputValues get_values_for_context(const bke::ArmatureGeometry &armature,
                                              const IndexMask & /*mask*/) const final
  {
    return VArray<std::string>::from_span(armature.names());
  }

  void hash_unique(UniqueHashBytes &hash, fn::FieldHashDeep & /*cache*/) const override
  {
    hash.add(uint64_t(98237461523ULL));
  }
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_output<decl::String>("Name"_ustr).structure_type(StructureType::Field)
      .description("Name string of each bone in the armature");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  auto field = fn::GField::from_input<BoneNameFieldInput>().typed<std::string>();
  params.set_output("Name"_ustr, std::move(field));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeInputBoneName"_ustr);
  ntype.ui_name = "Bone Name";
  ntype.ui_description = "Retrieve the name of each bone in the armature";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_input_bone_name_cc
