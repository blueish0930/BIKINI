/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 */

#include "NOD_geometry_nodes_flip_bundles.hh"
#include "NOD_geometry_nodes_multi_physics_bundles.hh"
#include "NOD_geometry_nodes_physics_bundles.hh"
#include "NOD_geometry_nodes_pyro_bundles.hh"
#include "NOD_geometry_nodes_rbd_bundles.hh"
#include "NOD_geometry_nodes_vellum_bundles.hh"
#include "NOD_socket_declarations.hh"
#include "NOD_socket_declarations_geometry.hh"

namespace blender::nodes::multi_physics_bundles {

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

const FlatBundleTypePtr &multi_physics_state_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::Int>(decls, "step_index");
    add_decl<decl::Float>(decls, "sim_time");
    add_decl<decl::Int>(decls, "last_macro_steps");
    add_decl<decl::Int>(decls, "coupling_iterations");
    add_decl<decl::Int>(decls, "active_domains_mask");
    add_decl<decl::Float>(decls, "total_step_ms");
    add_decl<decl::Float>(decls, "rbd_step_ms");
    add_decl<decl::Float>(decls, "vellum_step_ms");
    add_decl<decl::Float>(decls, "xpbd_step_ms");
    add_decl<decl::Float>(decls, "flip_step_ms");
    add_decl<decl::Float>(decls, "pyro_step_ms");
    add_decl<decl::String>(decls, "world_token");
    return std::make_shared<const FlatBundleType>("MultiPhysicsState", std::move(decls));
  }();
  return type;
}

const NestedBundleTypePtr &multi_physics_world_bundle_type()
{
  static const NestedBundleTypePtr type = []() {
    Vector<FlatBundleTypePtr> types;
    types.append(multi_physics_state_bundle_type());

    /* RBD domain flat bundles. */
    types.append(rbd_bundles::rbd_bodies_bundle_type());
    types.append(rbd_bundles::rbd_constraints_bundle_type());
    types.append(rbd_bundles::rbd_state_bundle_type());

    /* Vellum domain flat bundles. */
    types.append(vellum_bundles::vellum_body_bundle_type());
    types.append(vellum_bundles::vellum_constraint_bundle_type());
    types.append(vellum_bundles::vellum_collider_bundle_type());
    types.append(vellum_bundles::vellum_force_bundle_type());
    types.append(vellum_bundles::vellum_property_bundle_type());
    types.append(vellum_bundles::vellum_state_bundle_type());

    /* FLIP domain flat bundles. */
    types.append(flip_bundles::flip_domain_bundle_type());
    types.append(flip_bundles::flip_source_bundle_type());
    types.append(flip_bundles::flip_boundary_bundle_type());
    types.append(flip_bundles::flip_collider_bundle_type());
    types.append(flip_bundles::flip_force_bundle_type());
    types.append(flip_bundles::flip_viscosity_bundle_type());
    types.append(flip_bundles::flip_surface_tension_bundle_type());
    types.append(flip_bundles::flip_particle_control_bundle_type());
    types.append(flip_bundles::flip_state_bundle_type());

    /* Pyro domain flat bundles (excluding FlipCollider already added above). */
    types.append(pyro_bundles::pyro_domain_bundle_type());
    types.append(pyro_bundles::pyro_source_bundle_type());
    types.append(pyro_bundles::pyro_combustion_bundle_type());
    types.append(pyro_bundles::pyro_shaping_bundle_type());
    types.append(pyro_bundles::pyro_collider_bundle_type());
    types.append(pyro_bundles::pyro_state_bundle_type());

    /* Official Blender XPBD / Dynamics flat bundles. */
    types.append(physics_bundles::MeshColliderBundle::get_bundle_type());
    types.append(physics_bundles::CollisionContactsBundle::get_bundle_type());
    types.append(physics_bundles::DampingBundle::get_bundle_type());
    types.append(physics_bundles::PinPositionBundle::get_bundle_type());
    types.append(physics_bundles::PinRotationBundle::get_bundle_type());
    types.append(physics_bundles::RodStretchShearBundle::get_bundle_type());
    types.append(physics_bundles::RodBendTwistBundle::get_bundle_type());
    types.append(physics_bundles::EdgeLengthConstraintBundle::get_bundle_type());
    types.append(physics_bundles::CrossEdgeLengthConstraintBundle::get_bundle_type());

    return std::make_shared<const NestedBundleType>("Blender.MultiPhysicsWorld", std::move(types));
  }();
  return type;
}

void register_multi_physics_bundle_types()
{
  BundleTypeRegistry::register_type(multi_physics_state_bundle_type());
  BundleTypeRegistry::register_type(multi_physics_world_bundle_type());
}

}  // namespace blender::nodes::multi_physics_bundles
