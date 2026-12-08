/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_armature_geometry.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_find_bone_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Armature"_ustr)
      .supported_type(GeometryComponent::Type::Armature)
      .description("Armature geometry to search");
  b.add_input<decl::String>("Name"_ustr).description("Name of the bone to find");
  b.add_output<decl::Int>("Index"_ustr).description("Index of the bone, or -1 if not found");
  b.add_output<decl::Bool>("Exists"_ustr).description("True if a bone with the given name exists");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const std::string name = params.extract_input<std::string>("Name"_ustr);

  int index = -1;
  if (const bke::ArmatureGeometry *armature = geometry.get_armature()) {
    index = armature->find_bone_index(name);
  }
  params.set_output("Index"_ustr, index);
  params.set_output("Exists"_ustr, index >= 0);
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeFindBone"_ustr);
  ntype.ui_name = "Find Bone";
  ntype.ui_description = "Find a bone's index in an armature by its name";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_find_bone_cc
