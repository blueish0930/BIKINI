/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 */

#include "NOD_geometry_nodes_flip_bundles.hh"
#include "NOD_socket_declarations.hh"
#include "NOD_socket_declarations_geometry.hh"

namespace blender::nodes::flip_bundles {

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

const FlatBundleTypePtr &flip_domain_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::Int>(decls, "Bounds Mode");
    add_decl<decl::Vector>(decls, "Domain Min");
    add_decl<decl::Vector>(decls, "Domain Max");
    add_decl<decl::Geometry>(decls, "Geometry");
    add_decl<decl::Int>(decls, "Closed Walls");
    add_decl<decl::Float>(decls, "Particle Separation");
    add_decl<decl::Float>(decls, "Grid Scale");
    add_decl<decl::Bool>(decls, "Kill Outside");
    return std::make_shared<const FlatBundleType>("FlipDomain", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &flip_source_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::String>(decls, "Source Key");
    add_decl<decl::Geometry>(decls, "Geometry");
    add_decl<decl::Int>(decls, "Emit Mode");
    add_decl<decl::Int>(decls, "Boundary Type");
    add_decl<decl::Vector>(decls, "Velocity");
    add_decl<decl::Float>(decls, "Particle Separation");
    add_decl<decl::Float>(decls, "Jitter");
    add_decl<decl::Float>(decls, "Water Level");
    add_decl<decl::Int>(decls, "Fill Method");
    add_decl<decl::Bool>(decls, "Enable Narrow Band");
    add_decl<decl::Float>(decls, "Narrow Band Width");
    add_decl<decl::Bool>(decls, "Override Viscosity");
    add_decl<decl::Float>(decls, "Viscosity");
    add_decl<decl::Int>(decls, "Packing");
    add_decl<decl::Int>(decls, "Seed");
    add_decl<decl::Vector>(decls, "Domain Min");
    add_decl<decl::Vector>(decls, "Domain Max");
    return std::make_shared<const FlatBundleType>("FlipSource", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &flip_boundary_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::String>(decls, "Boundary Key");
    add_decl<decl::Geometry>(decls, "Geometry");
    return std::make_shared<const FlatBundleType>("FlipBoundary", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &flip_collider_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::String>(decls, "Collider Key");
    add_decl<decl::Geometry>(decls, "Geometry");
    add_decl<decl::Geometry>(decls, "Previous Geometry");
    add_decl<decl::Bool>(decls, "Enable");
    add_decl<decl::Int>(decls, "Motion Mode");
    add_decl<decl::Float>(decls, "Friction");
    add_decl<decl::Float>(decls, "Bounce");
    add_decl<decl::Float>(decls, "Stick");
    add_decl<decl::Bool>(decls, "Kill Particles");
    add_decl<decl::Float>(decls, "Solid Offset");
    add_decl<decl::Bool>(decls, "Volume Collide");
    add_decl<decl::Float>(decls, "Voxel Size");
    return std::make_shared<const FlatBundleType>("FlipCollider", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &flip_force_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::Bool>(decls, "Enable");
    add_decl<decl::Int>(decls, "Mode");
    add_decl<decl::Vector>(decls, "Gravity");
    add_decl<decl::Float>(decls, "Drag");
    add_decl<decl::Float>(decls, "Vorticity Confinement");
    add_decl<decl::Vector>(decls, "Custom Force", StructureType::Dynamic);
    add_decl<decl::Geometry>(decls, "Volume Force");
    add_decl<decl::Float>(decls, "Strength");
    return std::make_shared<const FlatBundleType>("FlipForce", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &flip_viscosity_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::Bool>(decls, "Enable");
    add_decl<decl::Float>(decls, "Viscosity", StructureType::Dynamic);
    add_decl<decl::Float>(decls, "Wall Slip");
    add_decl<decl::Int>(decls, "Max Iterations");
    add_decl<decl::Float>(decls, "Tolerance");
    add_decl<decl::Bool>(decls, "PreProject");
    return std::make_shared<const FlatBundleType>("FlipViscosity", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &flip_surface_tension_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::Bool>(decls, "Enable");
    add_decl<decl::Float>(decls, "Surface Tension");
    add_decl<decl::Float>(decls, "Curvature Blur");
    add_decl<decl::Float>(decls, "Blur Radius");
    return std::make_shared<const FlatBundleType>("FlipSurfaceTension", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &flip_particle_control_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::Bool>(decls, "Enable Reseeding");
    add_decl<decl::Int>(decls, "Min Particles Per Cell");
    add_decl<decl::Int>(decls, "Target Particles Per Cell");
    add_decl<decl::Int>(decls, "Max Particles Per Cell");
    add_decl<decl::Bool>(decls, "Enable Separation");
    add_decl<decl::Float>(decls, "Separation Strength");
    add_decl<decl::Bool>(decls, "Detect Droplets");
    add_decl<decl::Bool>(decls, "Enable Narrow Band");
    add_decl<decl::Float>(decls, "Narrow Band Width");
    return std::make_shared<const FlatBundleType>("FlipParticleControl", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &flip_state_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::Int>(decls, "Step Index");
    add_decl<decl::Float>(decls, "Last Time");
    add_decl<decl::Int>(decls, "Total Substeps");
    add_decl<decl::Int>(decls, "Last Pressure Iterations");
    add_decl<decl::String>(decls, "Seeded Sources");
    return std::make_shared<const FlatBundleType>("FlipState", std::move(decls));
  }();
  return type;
}

const NestedBundleTypePtr &flip_world_bundle_type()
{
  static const NestedBundleTypePtr type = std::make_shared<const NestedBundleType>(
      "FlipWorld",
      Vector<FlatBundleTypePtr>{
          flip_domain_bundle_type(),
          flip_source_bundle_type(),
          flip_boundary_bundle_type(),
          flip_collider_bundle_type(),
          flip_force_bundle_type(),
          flip_viscosity_bundle_type(),
          flip_surface_tension_bundle_type(),
          flip_particle_control_bundle_type(),
          flip_state_bundle_type(),
      });
  return type;
}

void register_flip_bundle_types()
{
  BundleTypeRegistry::register_type(flip_domain_bundle_type());
  BundleTypeRegistry::register_type(flip_source_bundle_type());
  BundleTypeRegistry::register_type(flip_boundary_bundle_type());
  BundleTypeRegistry::register_type(flip_collider_bundle_type());
  BundleTypeRegistry::register_type(flip_force_bundle_type());
  BundleTypeRegistry::register_type(flip_viscosity_bundle_type());
  BundleTypeRegistry::register_type(flip_surface_tension_bundle_type());
  BundleTypeRegistry::register_type(flip_particle_control_bundle_type());
  BundleTypeRegistry::register_type(flip_state_bundle_type());
  BundleTypeRegistry::register_type(flip_world_bundle_type());
}

}  // namespace blender::nodes::flip_bundles
