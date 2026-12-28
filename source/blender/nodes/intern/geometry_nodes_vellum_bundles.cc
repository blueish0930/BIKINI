/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 */

#include "NOD_geometry_nodes_vellum_bundles.hh"
#include "NOD_socket_declarations.hh"
#include "NOD_socket_declarations_geometry.hh"

namespace blender::nodes::vellum_bundles {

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

const FlatBundleTypePtr &vellum_body_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::String>(decls, "Body Key");
    add_decl<decl::String>(decls, "Tag");
    add_decl<decl::Int>(decls, "Kind");
    add_decl<decl::Geometry>(decls, "Geometry");
    add_decl<decl::Float>(decls, "Density");
    add_decl<decl::Float>(decls, "Thickness");
    add_decl<decl::Float>(decls, "Damping");
    add_decl<decl::Float>(decls, "Friction Static");
    add_decl<decl::Float>(decls, "Friction Dynamic");
    add_decl<decl::Int>(decls, "Collision Group");
    add_decl<decl::Bool>(decls, "Self Collision");
    add_decl<decl::Vector>(decls, "Initial Velocity");
    add_decl<decl::Float>(decls, "Stretch Stiffness");
    add_decl<decl::Float>(decls, "Compress Stiffness");
    add_decl<decl::Float>(decls, "Stretch Damping");
    add_decl<decl::Float>(decls, "Shear Stiffness");
    add_decl<decl::Float>(decls, "Bend Stiffness");
    add_decl<decl::Float>(decls, "Bend Damping");
    add_decl<decl::Float>(decls, "Poisson Ratio");
    add_decl<decl::Float>(decls, "Rest Length Scale");
    add_decl<decl::Int>(decls, "Softbody Mode");
    add_decl<decl::Float>(decls, "Softbody Stiffness");
    add_decl<decl::Bool>(decls, "Preserve Volume");
    add_decl<decl::Float>(decls, "Youngs Modulus");
    add_decl<decl::Float>(decls, "Tet Voxel Size");
    add_decl<decl::Float>(decls, "Volume Preservation");
    add_decl<decl::Float>(decls, "Fiber Contraction");
    add_decl<decl::Float>(decls, "Shape Match Stiffness");
    add_decl<decl::Float>(decls, "Overpressure");
    add_decl<decl::Float>(decls, "Pressure Stiffness");
    add_decl<decl::Float>(decls, "Hair Bend Stiffness");
    add_decl<decl::Float>(decls, "Hair Twist Stiffness");
    add_decl<decl::Bool>(decls, "Hair Pin Roots");
    add_decl<decl::Bool>(decls, "Grains Fill Volume");
    add_decl<decl::Float>(decls, "Grain Radius");
    add_decl<decl::Float>(decls, "Grain Jitter");
    add_decl<decl::Float>(decls, "Grain Cohesion");
    add_decl<decl::Float>(decls, "Grain Attraction Stiffness");
    add_decl<decl::Float>(decls, "Grain Repulsion Stiffness");
    add_decl<decl::Float>(decls, "Grain Repulsion Weight");
    add_decl<decl::Bool>(decls, "Grain Mass Shock");
    add_decl<decl::Float>(decls, "Grain Mass Shock Power");
    add_decl<decl::Float>(decls, "Grain Clump Stiffness");
    add_decl<decl::Int>(decls, "Grain Seed");
    add_decl<decl::Bool>(decls, "Enable Plasticity");
    add_decl<decl::Float>(decls, "Plastic Yield");
    add_decl<decl::Float>(decls, "Plastic Rate");
    add_decl<decl::Float>(decls, "Plastic Hardening");
    add_decl<decl::Bool>(decls, "Enable Tearing");
    add_decl<decl::Float>(decls, "Tear Threshold");
    return std::make_shared<const FlatBundleType>("VellumBody", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &vellum_constraint_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::String>(decls, "Constraint Key");
    add_decl<decl::Int>(decls, "Kind");
    add_decl<decl::Bool>(decls, "Enable");
    add_decl<decl::String>(decls, "Body Tag");
    add_decl<decl::Geometry>(decls, "Target Geometry");
    add_decl<decl::Geometry>(decls, "Previous Target Geometry");
    add_decl<decl::String>(decls, "Selection Attribute");
    add_decl<decl::Float>(decls, "Stiffness");
    add_decl<decl::Float>(decls, "Damping");
    add_decl<decl::Float>(decls, "Search Radius");
    add_decl<decl::Float>(decls, "Rest Length Scale");
    add_decl<decl::Int>(decls, "Max Neighbors");
    add_decl<decl::Bool>(decls, "Slide On Surface");
    add_decl<decl::Bool>(decls, "Breakable");
    add_decl<decl::Float>(decls, "Break Threshold");
    return std::make_shared<const FlatBundleType>("VellumConstraint", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &vellum_collider_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::String>(decls, "Collider Key");
    add_decl<decl::Bool>(decls, "Enable");
    add_decl<decl::Geometry>(decls, "Geometry");
    add_decl<decl::Geometry>(decls, "Previous Geometry");
    add_decl<decl::Int>(decls, "Motion Mode");
    add_decl<decl::Float>(decls, "Thickness");
    add_decl<decl::Float>(decls, "Friction Static");
    add_decl<decl::Float>(decls, "Friction Dynamic");
    add_decl<decl::Float>(decls, "Bounce");
    add_decl<decl::Float>(decls, "Sticky");
    add_decl<decl::Bool>(decls, "Double Sided");
    return std::make_shared<const FlatBundleType>("VellumCollider", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &vellum_force_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::Bool>(decls, "Enable");
    add_decl<decl::Int>(decls, "Kind");
    add_decl<decl::String>(decls, "Body Tag");
    add_decl<decl::Vector>(decls, "Gravity");
    add_decl<decl::Vector>(decls, "Wind Velocity");
    add_decl<decl::Float>(decls, "Air Drag");
    add_decl<decl::Float>(decls, "Air Lift");
    add_decl<decl::Float>(decls, "Turbulence Strength");
    add_decl<decl::Float>(decls, "Turbulence Scale");
    add_decl<decl::Float>(decls, "Turbulence Speed");
    add_decl<decl::Vector>(decls, "Center");
    add_decl<decl::Vector>(decls, "Axis");
    add_decl<decl::Float>(decls, "Strength");
    add_decl<decl::Float>(decls, "Pull Strength");
    add_decl<decl::Float>(decls, "Falloff Radius");
    add_decl<decl::Vector>(decls, "Custom Force");
    return std::make_shared<const FlatBundleType>("VellumForce", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &vellum_property_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::Bool>(decls, "Enable");
    add_decl<decl::String>(decls, "Body Tag");
    add_decl<decl::Bool>(decls, "Set Rest Length Scale");
    add_decl<decl::Float>(decls, "Rest Length Scale");
    add_decl<decl::Bool>(decls, "Set Overpressure");
    add_decl<decl::Float>(decls, "Overpressure");
    add_decl<decl::Bool>(decls, "Set Stretch Stiffness");
    add_decl<decl::Float>(decls, "Stretch Stiffness");
    add_decl<decl::Bool>(decls, "Set Compress Stiffness");
    add_decl<decl::Float>(decls, "Compress Stiffness");
    add_decl<decl::Bool>(decls, "Set Bend Stiffness");
    add_decl<decl::Float>(decls, "Bend Stiffness");
    add_decl<decl::Bool>(decls, "Set Damping");
    add_decl<decl::Float>(decls, "Damping");
    add_decl<decl::Bool>(decls, "Set Friction");
    add_decl<decl::Float>(decls, "Friction Static");
    add_decl<decl::Float>(decls, "Friction Dynamic");
    add_decl<decl::Bool>(decls, "Set Grain Cohesion");
    add_decl<decl::Float>(decls, "Grain Cohesion");
    add_decl<decl::Bool>(decls, "Set Tear Threshold");
    add_decl<decl::Float>(decls, "Tear Threshold");
    add_decl<decl::Bool>(decls, "Remove Constraints");
    add_decl<decl::Bool>(decls, "Set Rest Blend");
    add_decl<decl::Geometry>(decls, "Rest Blend Geometry");
    add_decl<decl::Float>(decls, "Rest Blend Weight");
    add_decl<decl::Bool>(decls, "Rest Blend Edges");
    add_decl<decl::Bool>(decls, "Rest Blend Bends");
    add_decl<decl::Bool>(decls, "Rest Blend Positions");
    return std::make_shared<const FlatBundleType>("VellumProperty", std::move(decls));
  }();
  return type;
}

const FlatBundleTypePtr &vellum_state_bundle_type()
{
  static const FlatBundleTypePtr type = []() {
    Vector<std::unique_ptr<SocketDeclaration>> decls;
    add_decl<decl::Int>(decls, "Step Index");
    add_decl<decl::Float>(decls, "Sim Time");
    add_decl<decl::String>(decls, "World Token");
    add_decl<decl::Int>(decls, "Total Particles");
    add_decl<decl::Int>(decls, "Active Contacts");
    add_decl<decl::Int>(decls, "Torn Elements");
    add_decl<decl::Float>(decls, "Step MS");
    add_decl<decl::Bool>(decls, "Used CUDA");
    add_decl<decl::Bool>(decls, "Used IPC");
    return std::make_shared<const FlatBundleType>("VellumState", std::move(decls));
  }();
  return type;
}

const NestedBundleTypePtr &vellum_world_bundle_type()
{
  static const NestedBundleTypePtr type = []() {
    Vector<FlatBundleTypePtr> types;
    types.append(vellum_body_bundle_type());
    types.append(vellum_constraint_bundle_type());
    types.append(vellum_collider_bundle_type());
    types.append(vellum_force_bundle_type());
    types.append(vellum_property_bundle_type());
    types.append(vellum_state_bundle_type());
    return std::make_shared<const NestedBundleType>("VellumWorld", std::move(types));
  }();
  return type;
}

void register_vellum_bundle_types()
{
  BundleTypeRegistry::register_type(vellum_body_bundle_type());
  BundleTypeRegistry::register_type(vellum_constraint_bundle_type());
  BundleTypeRegistry::register_type(vellum_collider_bundle_type());
  BundleTypeRegistry::register_type(vellum_force_bundle_type());
  BundleTypeRegistry::register_type(vellum_property_bundle_type());
  BundleTypeRegistry::register_type(vellum_state_bundle_type());
  BundleTypeRegistry::register_type(vellum_world_bundle_type());
}

}  // namespace blender::nodes::vellum_bundles
