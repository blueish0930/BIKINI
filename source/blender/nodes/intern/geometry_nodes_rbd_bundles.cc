/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 */

#include "NOD_geometry_nodes_rbd_bundles.hh"
#include "NOD_socket_declarations.hh"
#include "NOD_socket_declarations_geometry.hh"

namespace blender::nodes::rbd_bundles {

template<typename DeclT>
static void add_decl(Vector<std::unique_ptr<SocketDeclaration>> &decls,
                     const StringRefNull name,
                     const StructureType structure_type = StructureType::Single)
{
  auto decl = std::make_unique<DeclT>();
  decl->name = UString(name);
  decl->identifier = UString(name);
  decl->socket_type = DeclT::static_socket_type;
  decl->structure_type = structure_type;
  decls.append(std::move(decl));
}

const FlatBundleTypePtr &rbd_bodies_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::String>(decls, "Body Key");
    add_decl<decl::Geometry>(decls, "Geometry");
    add_decl<decl::String>(decls, "Engine");
    return std::make_shared<const FlatBundleType>("RbdBodies", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &rbd_constraints_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::String>(decls, "Constraint Key");
    add_decl<decl::Geometry>(decls, "Constraints");
    add_decl<decl::String>(decls, "Engine");
    return std::make_shared<const FlatBundleType>("RbdConstraints", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &rbd_state_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::Int>(decls, "Step Index");
    add_decl<decl::Float>(decls, "Sim Time");
    add_decl<decl::Float>(decls, "Last Scene Time");
    add_decl<decl::Int>(decls, "Total Substeps");
    add_decl<decl::Int>(decls, "Active Bodies");
    add_decl<decl::Int>(decls, "Sleeping Bodies");
    add_decl<decl::String>(decls, "Engine");
    add_decl<decl::String>(decls, "World Token");
    return std::make_shared<const FlatBundleType>("RbdState", std::move(decls));
  }();
  return type;
}

const NestedBundleTypePtr &rbd_world_bundle_type()
{
  static const NestedBundleTypePtr type = std::make_shared<const NestedBundleType>(
      "RbdWorld",
      Vector<FlatBundleTypePtr>{
          rbd_bodies_bundle_type(),
          rbd_constraints_bundle_type(),
          rbd_state_bundle_type(),
      });
  return type;
}

void register_rbd_bundle_types()
{
  BundleTypeRegistry::register_type(rbd_bodies_bundle_type());
  BundleTypeRegistry::register_type(rbd_constraints_bundle_type());
  BundleTypeRegistry::register_type(rbd_state_bundle_type());
  BundleTypeRegistry::register_type(rbd_world_bundle_type());
}

}  // namespace blender::nodes::rbd_bundles
