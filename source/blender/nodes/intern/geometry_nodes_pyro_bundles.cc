/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 */

#include "NOD_geometry_nodes_flip_bundles.hh"
#include "NOD_geometry_nodes_pyro_bundles.hh"
#include "NOD_socket_declarations.hh"
#include "NOD_socket_declarations_geometry.hh"

namespace blender::nodes::pyro_bundles {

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

const FlatBundleTypePtr &pyro_domain_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::Int>(decls, "Bounds Mode");
    add_decl<decl::Vector>(decls, "Domain Min");
    add_decl<decl::Vector>(decls, "Domain Max");
    add_decl<decl::Geometry>(decls, "Geometry");
    add_decl<decl::Int>(decls, "Closed Walls");
    add_decl<decl::Float>(decls, "Voxel Size");
    add_decl<decl::Bool>(decls, "Ground Collision");
    add_decl<decl::Float>(decls, "Ground Height");
    add_decl<decl::Bool>(decls, "Clip to Domain");
    add_decl<decl::Int>(decls, "Tile Padding");
    return std::make_shared<const FlatBundleType>("PyroDomain", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &pyro_source_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::String>(decls, "Source Key");
    add_decl<decl::Geometry>(decls, "Geometry");
    add_decl<decl::Bool>(decls, "Enable");
    add_decl<decl::Int>(decls, "Shape");
    add_decl<decl::Int>(decls, "Emission Mode");
    add_decl<decl::Bool>(decls, "Continuous");
    add_decl<decl::Vector>(decls, "Center");
    add_decl<decl::Vector>(decls, "Radius");
    add_decl<decl::Float>(decls, "Density");
    add_decl<decl::Float>(decls, "Temperature");
    add_decl<decl::Float>(decls, "Fuel");
    add_decl<decl::Float>(decls, "Flame");
    add_decl<decl::Float>(decls, "Divergence");
    add_decl<decl::Vector>(decls, "Velocity");
    add_decl<decl::Float>(decls, "Radial Speed");
    add_decl<decl::Float>(decls, "Noise Amount");
    add_decl<decl::Float>(decls, "Noise Scale");
    add_decl<decl::Float>(decls, "Noise Speed");
    add_decl<decl::Float>(decls, "Seed");
    add_decl<decl::Float>(decls, "Falloff");
    add_decl<decl::Float>(decls, "Shell Thickness");
    return std::make_shared<const FlatBundleType>("PyroSource", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &pyro_combustion_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::Bool>(decls, "Enable");
    add_decl<decl::Float>(decls, "Ignition Temp");
    add_decl<decl::Float>(decls, "Burn Rate");
    add_decl<decl::Float>(decls, "Burn Efficiency");
    add_decl<decl::Float>(decls, "Fuel Inefficiency");
    add_decl<decl::Float>(decls, "Heat Emit");
    add_decl<decl::Float>(decls, "Smoke Emit");
    add_decl<decl::Float>(decls, "Expansion Rate");
    add_decl<decl::Float>(decls, "Flame Emit");
    add_decl<decl::Float>(decls, "Flame Decay");
    add_decl<decl::Float>(decls, "Cooling Rate");
    add_decl<decl::Float>(decls, "Ambient Temp");
    return std::make_shared<const FlatBundleType>("PyroCombustion", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &pyro_shaping_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::Bool>(decls, "Enable Buoyancy");
    add_decl<decl::Float>(decls, "Buoyancy Lift");
    add_decl<decl::Float>(decls, "Density Weight");
    add_decl<decl::Vector>(decls, "Up Axis");
    add_decl<decl::Bool>(decls, "Enable Vorticity");
    add_decl<decl::Float>(decls, "Vorticity");
    add_decl<decl::Bool>(decls, "Enable Turbulence");
    add_decl<decl::Float>(decls, "Turbulence Strength");
    add_decl<decl::Float>(decls, "Turbulence Scale");
    add_decl<decl::Int>(decls, "Turbulence Octaves");
    add_decl<decl::Float>(decls, "Turbulence Roughness");
    add_decl<decl::Float>(decls, "Turbulence Speed");
    add_decl<decl::Float>(decls, "Temp Influence");
    add_decl<decl::Float>(decls, "Density Influence");
    add_decl<decl::Bool>(decls, "Enable Disturbance");
    add_decl<decl::Float>(decls, "Disturbance Strength");
    add_decl<decl::Float>(decls, "Disturbance Scale");
    add_decl<decl::Float>(decls, "Disturbance Threshold");
    add_decl<decl::Int>(decls, "Disturbance Octaves");
    add_decl<decl::Bool>(decls, "Rotate Only");
    add_decl<decl::Bool>(decls, "Enable Dissipation");
    add_decl<decl::Float>(decls, "Density Dissipation");
    add_decl<decl::Float>(decls, "Temperature Dissipation");
    add_decl<decl::Float>(decls, "Fuel Dissipation");
    add_decl<decl::Float>(decls, "Flame Dissipation");
    add_decl<decl::Float>(decls, "Velocity Dissipation");
    return std::make_shared<const FlatBundleType>("PyroShaping", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &pyro_collider_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::String>(decls, "Collider Key");
    add_decl<decl::Geometry>(decls, "Geometry");
    add_decl<decl::Geometry>(decls, "Previous Geometry");
    add_decl<decl::Bool>(decls, "Enable");
    add_decl<decl::Int>(decls, "Motion Mode");
    add_decl<decl::Float>(decls, "Friction");
    add_decl<decl::Float>(decls, "Solid Offset");
    add_decl<decl::Bool>(decls, "Volume Collide");
    add_decl<decl::Float>(decls, "Voxel Size");
    return std::make_shared<const FlatBundleType>("PyroCollider", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &pyro_state_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::Int>(decls, "Step Index");
    add_decl<decl::Float>(decls, "Last Time");
    add_decl<decl::Int>(decls, "Total Substeps");
    add_decl<decl::Int>(decls, "Last Pressure Iterations");
    add_decl<decl::Int>(decls, "Cache Salt");
    return std::make_shared<const FlatBundleType>("PyroState", std::move(decls));
  }();
  return type;
}

const NestedBundleTypePtr &pyro_world_bundle_type()
{
  static const NestedBundleTypePtr type = std::make_shared<const NestedBundleType>(
      "PyroWorld",
      Vector<FlatBundleTypePtr>{
          pyro_domain_bundle_type(),
          pyro_source_bundle_type(),
          pyro_combustion_bundle_type(),
          pyro_shaping_bundle_type(),
          pyro_collider_bundle_type(),
          flip_bundles::flip_collider_bundle_type(),
          pyro_state_bundle_type(),
      });
  return type;
}

void register_pyro_bundle_types()
{
  BundleTypeRegistry::register_type(pyro_domain_bundle_type());
  BundleTypeRegistry::register_type(pyro_source_bundle_type());
  BundleTypeRegistry::register_type(pyro_combustion_bundle_type());
  BundleTypeRegistry::register_type(pyro_shaping_bundle_type());
  BundleTypeRegistry::register_type(pyro_collider_bundle_type());
  BundleTypeRegistry::register_type(pyro_state_bundle_type());
  BundleTypeRegistry::register_type(pyro_world_bundle_type());
}

}  // namespace blender::nodes::pyro_bundles
