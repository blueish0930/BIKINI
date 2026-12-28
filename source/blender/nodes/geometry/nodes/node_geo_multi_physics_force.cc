/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_enum_types.hh"

#include "NOD_geometry_nodes_bundle.hh"

#include "node_geo_multi_physics_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_multi_physics_force_cc {

enum class PhysicsForceMode : int {
  Gravity = 0,
  Wind = 1,
  Drag = 2,
  Turbulence = 3,
  Vortex = 4,
  Radial = 5,
  CustomField = 6,
};

static const EnumPropertyItem force_mode_items[] = {
    {int(PhysicsForceMode::Gravity),
     "GRAVITY",
     0,
     N_("Gravity"),
     N_("Apply uniform directional gravity acceleration across active physics domains")},
    {int(PhysicsForceMode::Wind),
     "WIND",
     0,
     N_("Wind"),
     N_("Apply directional aerodynamic wind force to fluids, smoke, cloth, and rigid bodies")},
    {int(PhysicsForceMode::Drag),
     "DRAG",
     0,
     N_("Drag"),
     N_("Apply linear velocity damping to resist motion across active physics domains")},
    {int(PhysicsForceMode::Turbulence),
     "TURBULENCE",
     0,
     N_("Turbulence"),
     N_("Apply 3D curl-noise turbulence perturbations to animate organic motion")},
    {int(PhysicsForceMode::Vortex),
     "VORTEX",
     0,
     N_("Vortex"),
     N_("Swirl simulated elements around a spin axis within an optional spherical radius")},
    {int(PhysicsForceMode::Radial),
     "RADIAL",
     0,
     N_("Radial"),
     N_("Push elements outward (positive strength) or pull inward (negative strength) from "
        "Position")},
    {int(PhysicsForceMode::CustomField),
     "CUSTOM_FIELD",
     0,
     N_("Custom Field"),
     N_("Evaluate a per-element Vector Field and Boolean Selection across matching simulation "
        "elements")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem apply_mode_items[] = {
    {0,
     "ACCELERATION",
     0,
     N_("Acceleration"),
     N_("Add Field * Strength directly as acceleration (m/s^2)")},
    {1,
     "FORCE",
     0,
     N_("Force"),
     N_("Add Field * Strength as force divided by element mass")},
    {2,
     "VELOCITY_OVERRIDE",
     0,
     N_("Velocity Override"),
     N_("Overwrite element velocity directly with Field * Strength")},
    {3,
     "VELOCITY_BLEND",
     0,
     N_("Velocity Blend"),
     N_("Blend element velocity toward Field * Strength using Blend Factor")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem target_domain_items[] = {
    {int(multi_physics_world::PhysicsTargetDomain::All),
     "ALL",
     0,
     N_("All"),
     N_("Apply force across all active physics domains")},
    {int(multi_physics_world::PhysicsTargetDomain::FLIP),
     "FLIP",
     0,
     N_("FLIP"),
     N_("Apply force only to FLIP liquid simulations")},
    {int(multi_physics_world::PhysicsTargetDomain::Pyro),
     "PYRO",
     0,
     N_("Pyro"),
     N_("Apply force only to Pyro smoke and fire simulations")},
    {int(multi_physics_world::PhysicsTargetDomain::Vellum),
     "VELLUM",
     0,
     N_("Vellum"),
     N_("Apply force only to Vellum cloth, softbody, hair, and grain simulations")},
    {int(multi_physics_world::PhysicsTargetDomain::RBD),
     "RBD",
     0,
     N_("RBD"),
     N_("Apply force only to Jolt Rigid Body simulations")},
    {int(multi_physics_world::PhysicsTargetDomain::MPM),
     "MPM",
     0,
     N_("MPM"),
     N_("Apply force only to MPM continuum/granular simulations")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  /* Single output "Force" does not match first input "Mode": keep output above all inputs. */
  b.add_output<decl::Bundle>("Force"_ustr)
      .description(
          "Universal Physics Force bundle for FLIP, Pyro, Vellum, RBD, MPM, and Multi-Physics "
          "Solvers");

  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(force_mode_items)
      .default_value(MenuValue(PhysicsForceMode::Gravity))
      .optional_label()
      .description("Force field behavior applied across matching simulation domains");

  b.add_input<decl::Float>("Strength"_ustr)
      .default_value(1.0f)
      .description("Overall force multiplier (or damping rate in Drag mode)");

  b.add_input<decl::Vector>("Direction"_ustr)
      .default_value(float3(0.0f, 0.0f, -9.81f))
      .subtype(PROP_XYZ)
      .usage_by_menu("Mode"_ustr,
                     {int(PhysicsForceMode::Gravity),
                      int(PhysicsForceMode::Wind),
                      int(PhysicsForceMode::Vortex)})
      .description(
          "Direction vector for Gravity acceleration, Wind velocity, or Vortex spin axis");

  b.add_input<decl::Vector>("Position"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .subtype(PROP_TRANSLATION)
      .usage_by_menu("Mode"_ustr,
                     {int(PhysicsForceMode::Vortex), int(PhysicsForceMode::Radial)})
      .description("World-space center origin for Vortex or Radial force fields");

  b.add_input<decl::Float>("Radius"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .usage_by_menu("Mode"_ustr,
                     {int(PhysicsForceMode::Vortex), int(PhysicsForceMode::Radial)})
      .description(
          "Spherical influence radius around Position (0 applies uniformly everywhere)");

  b.add_input<decl::Float>("Frequency"_ustr)
      .default_value(1.0f)
      .min(0.001f)
      .usage_by_menu("Mode"_ustr, int(PhysicsForceMode::Turbulence))
      .description("Spatial noise frequency for 3D curl-noise Turbulence");

  b.add_input<decl::Int>("Seed"_ustr)
      .default_value(0)
      .usage_by_menu("Mode"_ustr, int(PhysicsForceMode::Turbulence))
      .description("Random seed offsetting the Turbulence noise pattern");

  b.add_input<decl::Vector>("Field"_ustr)
      .default_value(float3(0.0f))
      .structure_type(StructureType::Field)
      .usage_by_menu("Mode"_ustr, int(PhysicsForceMode::CustomField))
      .description("Custom per-element vector field evaluated on matching geometry elements");

  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .structure_type(StructureType::Field)
      .usage_by_menu("Mode"_ustr, int(PhysicsForceMode::CustomField))
      .description("Boolean selection field restricting which elements receive the Custom Field");

  b.add_input<decl::Menu>("Apply Mode"_ustr)
      .static_items(apply_mode_items)
      .default_value(MenuValue(0))
      .optional_label()
      .usage_by_menu("Mode"_ustr, int(PhysicsForceMode::CustomField))
      .description("How the evaluated Custom Field vector modifies element velocity");

  b.add_input<decl::Float>("Blend Factor"_ustr)
      .default_value(0.25f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .usage_by_menu("Mode"_ustr, int(PhysicsForceMode::CustomField))
      .description("Interpolation weight when Apply Mode is set to Velocity Blend");

  {
    auto &target = b.add_panel("Target"_ustr)
                       .default_closed(true)
                       .description("Domain and tag filtering for this force");
    target.add_input<decl::Menu>("Target Domain"_ustr)
        .static_items(target_domain_items)
        .default_value(MenuValue(multi_physics_world::PhysicsTargetDomain::All))
        .optional_label()
        .description("Restrict this force to a specific physics domain or apply to All");
    target.add_input<decl::String>("Filter"_ustr)
        .default_value("")
        .description("Optional tag filter expression restricting which bodies receive this force");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Force"_ustr)) {
    return;
  }

  const int mode = int(params.extract_input<MenuValue>("Mode"_ustr).value);
  const float strength = params.extract_input<float>("Strength"_ustr);
  const float3 vector = params.extract_input<float3>("Direction"_ustr);
  const float3 position = params.extract_input<float3>("Position"_ustr);
  const float radius = std::max(0.0f, params.extract_input<float>("Radius"_ustr));
  const float frequency = std::max(0.001f, params.extract_input<float>("Frequency"_ustr));
  const int seed = params.extract_input<int>("Seed"_ustr);
  const int apply_mode = int(params.extract_input<MenuValue>("Apply Mode"_ustr).value);
  const float blend_factor = std::clamp(
      params.extract_input<float>("Blend Factor"_ustr), 0.0f, 1.0f);
  const int target_domain = int(params.extract_input<MenuValue>("Target Domain"_ustr).value);
  const std::string filter = params.extract_input<std::string>("Filter"_ustr);

  bke::SocketValueVariant field_var = params.extract_input<bke::SocketValueVariant>("Field"_ustr);
  bke::SocketValueVariant sel_var = params.extract_input<bke::SocketValueVariant>(
      "Selection"_ustr);

  BundlePtr force_ptr = Bundle::create();
  Bundle &fb = force_ptr.ensure_mutable_inplace();
  multi_physics_world::bundle_set_type(fb, multi_physics_world::force_bundle_type_name);
  multi_physics_world::bundle_set_val<bool>(fb, "enable", SOCK_BOOLEAN, true);
  multi_physics_world::bundle_set_val<int>(fb, "mode", SOCK_INT, mode);
  multi_physics_world::bundle_set_val<float>(fb, "strength", SOCK_FLOAT, strength);
  multi_physics_world::bundle_set_val<float3>(fb, "vector", SOCK_VECTOR, vector);
  multi_physics_world::bundle_set_val<float3>(fb, "position", SOCK_VECTOR, position);
  multi_physics_world::bundle_set_val<float>(fb, "radius", SOCK_FLOAT, radius);
  multi_physics_world::bundle_set_val<float>(fb, "frequency", SOCK_FLOAT, frequency);
  multi_physics_world::bundle_set_val<int>(fb, "seed", SOCK_INT, seed);
  multi_physics_world::bundle_set_val<int>(fb, "apply_mode", SOCK_INT, apply_mode);
  multi_physics_world::bundle_set_val<float>(fb, "blend_factor", SOCK_FLOAT, blend_factor);
  multi_physics_world::bundle_set_val<int>(fb, "target_domain", SOCK_INT, target_domain);
  multi_physics_world::bundle_set_val<std::string>(fb, "filter", SOCK_STRING, filter);
  multi_physics_world::bundle_set_variant(fb, "custom_field", SOCK_VECTOR, std::move(field_var));
  multi_physics_world::bundle_set_variant(fb, "selection_field", SOCK_BOOLEAN, std::move(sel_var));
  fb.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  multi_physics_world::bundle_set_nested(
      outer,
      multi_physics_world::make_unique_multi_key("physics_force_", params),
      std::move(force_ptr));
  outer.ensure_owns_direct_data();

  params.set_output("Force"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeMultiPhysicsForce"_ustr);
  ntype.ui_name = "Physics Force";
  ntype.ui_description =
      "Create a universal physics force bundle (Gravity, Wind, Drag, Turbulence, Vortex, Radial, "
      "or Custom Field) targeted at one or all physics domains";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.default_width = 190;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_multi_physics_force_cc
