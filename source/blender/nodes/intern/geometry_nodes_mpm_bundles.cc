/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 */

#include "NOD_geometry_nodes_mpm_bundles.hh"
#include "NOD_socket_declarations.hh"
#include "NOD_socket_declarations_geometry.hh"

namespace blender::nodes::mpm_bundles {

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

const FlatBundleTypePtr &mpm_container_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::Int>(decls, "Bounds Mode");
    add_decl<decl::Vector>(decls, "Domain Min");
    add_decl<decl::Vector>(decls, "Domain Max");
    add_decl<decl::Geometry>(decls, "Geometry");
    add_decl<decl::Float>(decls, "Particle Separation");
    add_decl<decl::Float>(decls, "Grid Scale");
    add_decl<decl::Bool>(decls, "Kill Outside");
    add_decl<decl::Int>(decls, "Closed Walls");
    add_decl<decl::Float>(decls, "Boundary Friction");
    add_decl<decl::Float>(decls, "Boundary Padding");
    return std::make_shared<const FlatBundleType>("MpmContainer", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &mpm_material_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::String>(decls, "Material Key");
    add_decl<decl::Int>(decls, "Material ID");
    add_decl<decl::String>(decls, "Tag");
    add_decl<decl::Int>(decls, "Preset");
    add_decl<decl::Int>(decls, "Elasticity Model");
    add_decl<decl::Float>(decls, "Density");
    add_decl<decl::Float>(decls, "Youngs Modulus");
    add_decl<decl::Float>(decls, "Poissons Ratio");
    add_decl<decl::Float>(decls, "Bulk Modulus");
    add_decl<decl::Float>(decls, "Dynamic Viscosity");
    add_decl<decl::Float>(decls, "Tensile Clamp");
    add_decl<decl::Float>(decls, "Friction Angle");
    add_decl<decl::Float>(decls, "Cohesion");
    add_decl<decl::Bool>(decls, "Breakable Cohesion");
    add_decl<decl::Float>(decls, "Cohesion Break Strain");
    add_decl<decl::Float>(decls, "Volume Correction");
    add_decl<decl::Float>(decls, "Critical Compression");
    add_decl<decl::Float>(decls, "Critical Stretch");
    add_decl<decl::Float>(decls, "Hardening");
    add_decl<decl::Float>(decls, "Yield Stress");
    add_decl<decl::Bool>(decls, "Enable Sleeping");
    add_decl<decl::Float>(decls, "Sleep Velocity");
    add_decl<decl::Int>(decls, "Sleep Frames");
    return std::make_shared<const FlatBundleType>("MpmMaterial", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &mpm_source_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::String>(decls, "Source Key");
    add_decl<decl::Geometry>(decls, "Geometry");
    add_decl<decl::Bool>(decls, "Has Explicit Material");
    add_decl<decl::Bundle>(decls, "Material");
    add_decl<decl::Int>(decls, "Emit Mode");
    add_decl<decl::Int>(decls, "Fill Method");
    add_decl<decl::Int>(decls, "Packing");
    add_decl<decl::Vector>(decls, "Velocity");
    add_decl<decl::Float>(decls, "Particle Separation");
    add_decl<decl::Float>(decls, "Jitter");
    add_decl<decl::Float>(decls, "Surface Thickness");
    add_decl<decl::Int>(decls, "Seed");
    add_decl<decl::Int>(decls, "Max Particles");
    return std::make_shared<const FlatBundleType>("MpmSource", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &mpm_collider_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::String>(decls, "Collider Key");
    add_decl<decl::Geometry>(decls, "Geometry");
    add_decl<decl::Geometry>(decls, "Previous Geometry");
    add_decl<decl::Bool>(decls, "Enable");
    add_decl<decl::Int>(decls, "Motion Mode");
    add_decl<decl::Int>(decls, "Collision Type");
    add_decl<decl::Float>(decls, "Friction");
    add_decl<decl::Float>(decls, "Bounce");
    add_decl<decl::Float>(decls, "Adhesion");
    add_decl<decl::Bool>(decls, "Kill Particles");
    add_decl<decl::Float>(decls, "Thickness Margin");
    add_decl<decl::Float>(decls, "Voxel Size");
    return std::make_shared<const FlatBundleType>("MpmCollider", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &mpm_force_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::Int>(decls, "Force Type");
    add_decl<decl::Bool>(decls, "Enable");
    add_decl<decl::String>(decls, "Material Tag");
    add_decl<decl::Vector>(decls, "Vector");
    add_decl<decl::Vector>(decls, "Center");
    add_decl<decl::Vector>(decls, "Axis");
    add_decl<decl::Float>(decls, "Strength");
    add_decl<decl::Float>(decls, "Frequency");
    add_decl<decl::Float>(decls, "Speed");
    add_decl<decl::Bool>(decls, "Enable Falloff");
    add_decl<decl::Float>(decls, "Falloff Radius");
    add_decl<decl::Float>(decls, "Falloff Power");
    return std::make_shared<const FlatBundleType>("MpmForce", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &mpm_state_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::Int>(decls, "Step Index");
    add_decl<decl::Float>(decls, "Sim Time");
    add_decl<decl::String>(decls, "World Token");
    add_decl<decl::Int>(decls, "Particle Count");
    add_decl<decl::Int>(decls, "Solid Count");
    add_decl<decl::Int>(decls, "Active Bricks");
    add_decl<decl::Int>(decls, "Internal Substeps");
    add_decl<decl::Float>(decls, "Step MS");
    add_decl<decl::Bool>(decls, "Used GPU");
    add_decl<decl::Int>(decls, "Next ID");
    add_decl<decl::Int>(decls, "Sim Frame");
    add_decl<decl::Bool>(decls, "Initialized");
    add_decl<decl::String>(decls, "Seeded Sources");
    return std::make_shared<const FlatBundleType>("MpmState", std::move(decls));
  }();
  return type;
}

const NestedBundleTypePtr &mpm_world_bundle_type()
{
  static const NestedBundleTypePtr type = std::make_shared<const NestedBundleType>(
      "MpmWorld",
      Vector<FlatBundleTypePtr>{
          mpm_container_bundle_type(),
          mpm_material_bundle_type(),
          mpm_source_bundle_type(),
          mpm_collider_bundle_type(),
          mpm_force_bundle_type(),
          mpm_state_bundle_type(),
      });
  return type;
}

void register_mpm_bundle_types()
{
  BundleTypeRegistry::register_type(mpm_container_bundle_type());
  BundleTypeRegistry::register_type(mpm_material_bundle_type());
  BundleTypeRegistry::register_type(mpm_source_bundle_type());
  BundleTypeRegistry::register_type(mpm_collider_bundle_type());
  BundleTypeRegistry::register_type(mpm_force_bundle_type());
  BundleTypeRegistry::register_type(mpm_state_bundle_type());
  BundleTypeRegistry::register_type(mpm_world_bundle_type());
}

}  // namespace blender::nodes::mpm_bundles
