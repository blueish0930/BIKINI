/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_enum_types.hh"

#include "NOD_geometry_nodes_bundle.hh"

#include "node_geo_multi_physics_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_physics_property_cc {

static const EnumPropertyItem property_domain_items[] = {
    {int(multi_physics_world::PhysicsTargetDomain::All),
     "COMMON",
     0,
     N_("Common"),
     N_("Override shared physical properties across all matching simulation domains")},
    {int(multi_physics_world::PhysicsTargetDomain::RBD),
     "RBD",
     0,
     N_("RBD"),
     N_("Override Jolt Rigid Body motion type and apply linear/angular impulses")},
    {int(multi_physics_world::PhysicsTargetDomain::Vellum),
     "VELLUM",
     0,
     N_("Vellum"),
     N_("Override Vellum cloth, softbody, balloon, and tearing parameters")},
    {int(multi_physics_world::PhysicsTargetDomain::FLIP),
     "FLIP",
     0,
     N_("FLIP"),
     N_("Override FLIP fluid viscosity, surface tension, and density")},
    {int(multi_physics_world::PhysicsTargetDomain::Pyro),
     "PYRO",
     0,
     N_("Pyro"),
     N_("Override Pyro buoyancy, turbulence, vorticity, dissipation, and burn rate")},
    {int(multi_physics_world::PhysicsTargetDomain::MPM),
     "MPM",
     0,
     N_("MPM"),
     N_("Override MPM elastoplastic stiffness, cohesion, friction angle, and yield stress")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem rbd_body_type_items[] = {
    {0, "STATIC", 0, N_("Static"), N_("Immovable static rigid body collider")},
    {1, "KINEMATIC", 0, N_("Kinematic"), N_("Animated kinematic rigid body")},
    {2, "DYNAMIC", 0, N_("Dynamic"), N_("Free simulated dynamic rigid body")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  /* Single output "Property" does not match first input "Enable": keep output above inputs. */
  b.add_output<decl::Bundle>("Property"_ustr)
      .description(
          "Zero-readback GPU property override bundle applied per frame to matching simulated "
          "bodies without re-spawning");

  b.add_input<decl::Bool>("Enable"_ustr)
      .default_value(true)
      .description("Enable or disable this property override");
  b.add_input<decl::Menu>("Target Domain"_ustr)
      .static_items(property_domain_items)
      .default_value(MenuValue(multi_physics_world::PhysicsTargetDomain::All))
      .optional_label()
      .description("Select which physics domain's live properties to override");
  b.add_input<decl::String>("Filter"_ustr)
      .default_value("")
      .description(
          "Optional tag/name filter restricting which bodies or constraints receive these "
          "overrides (empty matches all)");

  /* Common properties */
  {
    auto &p = b.add_panel("Velocity Damping"_ustr)
                  .default_closed(true)
                  .description("Override linear velocity damping across matching domains");
    p.add_input<decl::Bool>("Set Velocity Damping"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::All))
        .description("Enable overriding velocity damping");
    p.add_input<decl::Float>("Velocity Damping"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_panel_toggle()
        .description("Per-frame linear velocity damping factor");
  }
  {
    auto &p = b.add_panel("Friction"_ustr)
                  .default_closed(true)
                  .description("Override surface friction across matching domains");
    p.add_input<decl::Bool>("Set Friction"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::All))
        .description("Enable overriding friction");
    p.add_input<decl::Float>("Friction"_ustr)
        .default_value(0.35f)
        .min(0.0f)
        .max(2.0f)
        .usage_by_panel_toggle()
        .description("Surface friction coefficient");
  }
  {
    auto &p = b.add_panel("Gravity Scale"_ustr)
                  .default_closed(true)
                  .description("Scale gravitational acceleration on matching elements");
    p.add_input<decl::Bool>("Set Gravity Scale"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::All))
        .description("Enable overriding gravity scale");
    p.add_input<decl::Float>("Gravity Scale"_ustr)
        .default_value(1.0f)
        .usage_by_panel_toggle()
        .description("Multiplier applied to domain gravity");
  }
  {
    auto &p = b.add_panel("Freeze"_ustr)
                  .default_closed(true)
                  .description("Freeze or unfreeze motion of matching elements");
    p.add_input<decl::Bool>("Set Freeze"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::All))
        .description("Enable overriding freeze state");
    p.add_input<decl::Bool>("Freeze"_ustr)
        .default_value(false)
        .usage_by_panel_toggle()
        .description("When enabled, lock matching elements in place");
  }

  /* RBD properties */
  {
    auto &p = b.add_panel("Body Type"_ustr)
                  .default_closed(true)
                  .description("Switch RBD body motion type at runtime");
    p.add_input<decl::Bool>("Set Body Type"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::RBD))
        .description("Enable overriding RBD body type");
    p.add_input<decl::Menu>("Body Type"_ustr)
        .static_items(rbd_body_type_items)
        .default_value(MenuValue(2))
        .optional_label()
        .usage_by_panel_toggle()
        .description("Target Jolt rigid body motion type");
  }
  {
    auto &p = b.add_panel("Linear Impulse"_ustr)
                  .default_closed(true)
                  .description("Apply instantaneous linear impulse to matching rigid bodies");
    p.add_input<decl::Bool>("Set Linear Impulse"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::RBD))
        .description("Enable applying linear impulse");
    p.add_input<decl::Vector>("Linear Impulse"_ustr)
        .default_value(float3(0.0f))
        .usage_by_panel_toggle()
        .description("Linear impulse vector applied to matching rigid bodies");
  }
  {
    auto &p = b.add_panel("Angular Impulse"_ustr)
                  .default_closed(true)
                  .description("Apply instantaneous angular impulse to matching rigid bodies");
    p.add_input<decl::Bool>("Set Angular Impulse"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::RBD))
        .description("Enable applying angular impulse");
    p.add_input<decl::Vector>("Angular Impulse"_ustr)
        .default_value(float3(0.0f))
        .usage_by_panel_toggle()
        .description("Angular impulse vector applied to matching rigid bodies");
  }

  /* Vellum properties */
  {
    auto &p = b.add_panel("Rest Length Scale"_ustr)
                  .default_closed(true)
                  .description("Scale constraint rest lengths dynamically (shrink/grow cloth)");
    p.add_input<decl::Bool>("Set Rest Length Scale"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::Vellum))
        .description("Enable overriding constraint rest length scale");
    p.add_input<decl::Float>("Rest Length Scale"_ustr)
        .default_value(1.0f)
        .min(0.01f)
        .usage_by_panel_toggle()
        .description("Multiplier on original rest lengths");
  }
  {
    auto &p = b.add_panel("Stretch Stiffness"_ustr)
                  .default_closed(true)
                  .description("Override Vellum stretch stiffness at runtime");
    p.add_input<decl::Bool>("Set Stretch Stiffness"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::Vellum))
        .description("Enable overriding stretch stiffness");
    p.add_input<decl::Float>("Stretch Stiffness"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .usage_by_panel_toggle()
        .description("Target stretch stiffness value");
  }
  {
    auto &p = b.add_panel("Bend Stiffness"_ustr)
                  .default_closed(true)
                  .description("Override Vellum bending stiffness at runtime");
    p.add_input<decl::Bool>("Set Bend Stiffness"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::Vellum))
        .description("Enable overriding bend stiffness");
    p.add_input<decl::Float>("Bend Stiffness"_ustr)
        .default_value(0.1f)
        .min(0.0f)
        .usage_by_panel_toggle()
        .description("Target bend stiffness value");
  }
  {
    auto &p = b.add_panel("Overpressure"_ustr)
                  .default_closed(true)
                  .description("Override Vellum balloon internal overpressure");
    p.add_input<decl::Bool>("Set Overpressure"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::Vellum))
        .description("Enable overriding balloon overpressure");
    p.add_input<decl::Float>("Overpressure"_ustr)
        .default_value(0.0f)
        .usage_by_panel_toggle()
        .description("Internal pressure difference driving balloon inflation/deflation");
  }
  {
    auto &p = b.add_panel("Vellum Damping"_ustr)
                  .default_closed(true)
                  .description("Override Vellum particle velocity damping");
    p.add_input<decl::Bool>("Set Vellum Damping"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::Vellum))
        .description("Enable overriding Vellum damping");
    p.add_input<decl::Float>("Vellum Damping"_ustr)
        .default_value(0.01f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_panel_toggle()
        .description("Vellum damping factor");
  }
  {
    auto &p = b.add_panel("Tear Threshold"_ustr)
                  .default_closed(true)
                  .description("Override Vellum cloth tearing strain threshold");
    p.add_input<decl::Bool>("Set Tear Threshold"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::Vellum))
        .description("Enable overriding tear threshold");
    p.add_input<decl::Float>("Tear Threshold"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .usage_by_panel_toggle()
        .description("Strain threshold above which constraints tear (0 disables tearing)");
  }

  /* FLIP properties */
  {
    auto &p = b.add_panel("Viscosity"_ustr)
                  .default_closed(true)
                  .description("Override FLIP fluid dynamic viscosity");
    p.add_input<decl::Bool>("Set Viscosity"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::FLIP))
        .description("Enable overriding FLIP viscosity");
    p.add_input<decl::Float>("Viscosity"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .usage_by_panel_toggle()
        .description("FLIP kinematic viscosity coefficient");
  }
  {
    auto &p = b.add_panel("Surface Tension"_ustr)
                  .default_closed(true)
                  .description("Override FLIP fluid surface tension");
    p.add_input<decl::Bool>("Set Surface Tension"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::FLIP))
        .description("Enable overriding FLIP surface tension");
    p.add_input<decl::Float>("Surface Tension"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .usage_by_panel_toggle()
        .description("FLIP surface tension coefficient");
  }
  {
    auto &p = b.add_panel("Density"_ustr)
                  .default_closed(true)
                  .description("Override FLIP fluid density in kg/m^3");
    p.add_input<decl::Bool>("Set Density"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::FLIP))
        .description("Enable overriding FLIP density");
    p.add_input<decl::Float>("Density"_ustr)
        .default_value(1000.0f)
        .min(1.0f)
        .usage_by_panel_toggle()
        .description("Fluid mass density in kg/m^3");
  }

  /* Pyro properties */
  {
    auto &p = b.add_panel("Buoyancy"_ustr)
                  .default_closed(true)
                  .description("Override Pyro thermal buoyancy strength");
    p.add_input<decl::Bool>("Set Buoyancy"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::Pyro))
        .description("Enable overriding Pyro buoyancy");
    p.add_input<decl::Float>("Buoyancy"_ustr)
        .default_value(1.0f)
        .usage_by_panel_toggle()
        .description("Thermal buoyancy multiplier");
  }
  {
    auto &p = b.add_panel("Turbulence"_ustr)
                  .default_closed(true)
                  .description("Override Pyro curl-noise turbulence strength");
    p.add_input<decl::Bool>("Set Turbulence"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::Pyro))
        .description("Enable overriding Pyro turbulence");
    p.add_input<decl::Float>("Turbulence"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .usage_by_panel_toggle()
        .description("Pyro turbulence amplitude");
  }
  {
    auto &p = b.add_panel("Vorticity"_ustr)
                  .default_closed(true)
                  .description("Override Pyro vorticity confinement strength");
    p.add_input<decl::Bool>("Set Vorticity"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::Pyro))
        .description("Enable overriding Pyro vorticity");
    p.add_input<decl::Float>("Vorticity"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .usage_by_panel_toggle()
        .description("Pyro vorticity confinement strength");
  }
  {
    auto &p = b.add_panel("Dissipation"_ustr)
                  .default_closed(true)
                  .description("Override Pyro smoke/temperature dissipation rate");
    p.add_input<decl::Bool>("Set Dissipation"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::Pyro))
        .description("Enable overriding Pyro dissipation");
    p.add_input<decl::Float>("Dissipation"_ustr)
        .default_value(0.01f)
        .min(0.0f)
        .usage_by_panel_toggle()
        .description("Pyro dissipation rate");
  }
  {
    auto &p = b.add_panel("Burn Rate"_ustr)
                  .default_closed(true)
                  .description("Override Pyro combustion burn rate");
    p.add_input<decl::Bool>("Set Burn Rate"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::Pyro))
        .description("Enable overriding Pyro burn rate");
    p.add_input<decl::Float>("Burn Rate"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .usage_by_panel_toggle()
        .description("Fuel combustion rate");
  }

  /* MPM properties */
  {
    auto &p = b.add_panel("Youngs Modulus"_ustr)
                  .default_closed(true)
                  .description("Override MPM Young's modulus stiffness in Pa");
    p.add_input<decl::Bool>("Set Youngs Modulus"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::MPM))
        .description("Enable overriding MPM Young's modulus");
    p.add_input<decl::Float>("Youngs Modulus"_ustr)
        .default_value(1.0e5f)
        .min(1.0f)
        .usage_by_panel_toggle()
        .description("Elastic Young's modulus in Pascals");
  }
  {
    auto &p = b.add_panel("Cohesion"_ustr)
                  .default_closed(true)
                  .description("Override MPM granular/snow cohesion");
    p.add_input<decl::Bool>("Set Cohesion"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::MPM))
        .description("Enable overriding MPM cohesion");
    p.add_input<decl::Float>("Cohesion"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .usage_by_panel_toggle()
        .description("Cohesive strength in Pascals");
  }
  {
    auto &p = b.add_panel("Friction Angle"_ustr)
                  .default_closed(true)
                  .description("Override MPM Drucker-Prager internal friction angle in degrees");
    p.add_input<decl::Bool>("Set Friction Angle"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::MPM))
        .description("Enable overriding MPM friction angle");
    p.add_input<decl::Float>("Friction Angle"_ustr)
        .default_value(30.0f)
        .min(0.0f)
        .max(89.0f)
        .usage_by_panel_toggle()
        .description("Internal friction angle in degrees");
  }
  {
    auto &p = b.add_panel("Yield Stress"_ustr)
                  .default_closed(true)
                  .description("Override MPM von Mises yield stress in Pascals");
    p.add_input<decl::Bool>("Set Yield Stress"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Target Domain"_ustr,
                                 int(multi_physics_world::PhysicsTargetDomain::MPM))
        .description("Enable overriding MPM yield stress");
    p.add_input<decl::Float>("Yield Stress"_ustr)
        .default_value(1.0e4f)
        .min(1.0f)
        .usage_by_panel_toggle()
        .description("Plastic yield stress in Pascals");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Property"_ustr)) {
    return;
  }

  BundlePtr out_ptr = Bundle::create();
  Bundle &pb = out_ptr.ensure_mutable_inplace();
  multi_physics_world::bundle_set_type(pb, multi_physics_world::property_bundle_type_name);
  multi_physics_world::bundle_set_val<bool>(
      pb, "enable", SOCK_BOOLEAN, params.extract_input<bool>("Enable"_ustr));
  multi_physics_world::bundle_set_val<int>(
      pb, "target_domain", SOCK_INT, int(params.extract_input<MenuValue>("Target Domain"_ustr).value));
  multi_physics_world::bundle_set_val<std::string>(
      pb, "filter", SOCK_STRING, params.extract_input<std::string>("Filter"_ustr));

  multi_physics_world::bundle_set_val<bool>(
      pb, "set_velocity_damping", SOCK_BOOLEAN, params.extract_input<bool>("Set Velocity Damping"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "velocity_damping", SOCK_FLOAT, params.extract_input<float>("Velocity Damping"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_friction", SOCK_BOOLEAN, params.extract_input<bool>("Set Friction"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "friction", SOCK_FLOAT, params.extract_input<float>("Friction"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_gravity_scale", SOCK_BOOLEAN, params.extract_input<bool>("Set Gravity Scale"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "gravity_scale", SOCK_FLOAT, params.extract_input<float>("Gravity Scale"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_freeze", SOCK_BOOLEAN, params.extract_input<bool>("Set Freeze"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "freeze", SOCK_BOOLEAN, params.extract_input<bool>("Freeze"_ustr));

  multi_physics_world::bundle_set_val<bool>(
      pb, "set_body_type", SOCK_BOOLEAN, params.extract_input<bool>("Set Body Type"_ustr));
  multi_physics_world::bundle_set_val<int>(
      pb, "body_type", SOCK_INT, int(params.extract_input<MenuValue>("Body Type"_ustr).value));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_linear_impulse", SOCK_BOOLEAN, params.extract_input<bool>("Set Linear Impulse"_ustr));
  multi_physics_world::bundle_set_val<float3>(
      pb, "linear_impulse", SOCK_VECTOR, params.extract_input<float3>("Linear Impulse"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_angular_impulse", SOCK_BOOLEAN, params.extract_input<bool>("Set Angular Impulse"_ustr));
  multi_physics_world::bundle_set_val<float3>(
      pb, "angular_impulse", SOCK_VECTOR, params.extract_input<float3>("Angular Impulse"_ustr));

  multi_physics_world::bundle_set_val<bool>(
      pb, "set_rest_length_scale", SOCK_BOOLEAN, params.extract_input<bool>("Set Rest Length Scale"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "rest_length_scale", SOCK_FLOAT, params.extract_input<float>("Rest Length Scale"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_stretch_stiffness", SOCK_BOOLEAN, params.extract_input<bool>("Set Stretch Stiffness"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "stretch_stiffness", SOCK_FLOAT, params.extract_input<float>("Stretch Stiffness"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_bend_stiffness", SOCK_BOOLEAN, params.extract_input<bool>("Set Bend Stiffness"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "bend_stiffness", SOCK_FLOAT, params.extract_input<float>("Bend Stiffness"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_overpressure", SOCK_BOOLEAN, params.extract_input<bool>("Set Overpressure"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "overpressure", SOCK_FLOAT, params.extract_input<float>("Overpressure"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_vellum_damping", SOCK_BOOLEAN, params.extract_input<bool>("Set Vellum Damping"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "vellum_damping", SOCK_FLOAT, params.extract_input<float>("Vellum Damping"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_tear_threshold", SOCK_BOOLEAN, params.extract_input<bool>("Set Tear Threshold"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "tear_threshold", SOCK_FLOAT, params.extract_input<float>("Tear Threshold"_ustr));

  multi_physics_world::bundle_set_val<bool>(
      pb, "set_viscosity", SOCK_BOOLEAN, params.extract_input<bool>("Set Viscosity"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "viscosity", SOCK_FLOAT, params.extract_input<float>("Viscosity"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_surface_tension", SOCK_BOOLEAN, params.extract_input<bool>("Set Surface Tension"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "surface_tension", SOCK_FLOAT, params.extract_input<float>("Surface Tension"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_density", SOCK_BOOLEAN, params.extract_input<bool>("Set Density"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "density", SOCK_FLOAT, params.extract_input<float>("Density"_ustr));

  multi_physics_world::bundle_set_val<bool>(
      pb, "set_buoyancy", SOCK_BOOLEAN, params.extract_input<bool>("Set Buoyancy"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "buoyancy", SOCK_FLOAT, params.extract_input<float>("Buoyancy"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_turbulence", SOCK_BOOLEAN, params.extract_input<bool>("Set Turbulence"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "turbulence", SOCK_FLOAT, params.extract_input<float>("Turbulence"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_vorticity", SOCK_BOOLEAN, params.extract_input<bool>("Set Vorticity"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "vorticity", SOCK_FLOAT, params.extract_input<float>("Vorticity"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_dissipation", SOCK_BOOLEAN, params.extract_input<bool>("Set Dissipation"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "dissipation", SOCK_FLOAT, params.extract_input<float>("Dissipation"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_burn_rate", SOCK_BOOLEAN, params.extract_input<bool>("Set Burn Rate"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "burn_rate", SOCK_FLOAT, params.extract_input<float>("Burn Rate"_ustr));

  multi_physics_world::bundle_set_val<bool>(
      pb, "set_youngs_modulus", SOCK_BOOLEAN, params.extract_input<bool>("Set Youngs Modulus"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "youngs_modulus", SOCK_FLOAT, params.extract_input<float>("Youngs Modulus"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_cohesion", SOCK_BOOLEAN, params.extract_input<bool>("Set Cohesion"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "cohesion", SOCK_FLOAT, params.extract_input<float>("Cohesion"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_friction_angle", SOCK_BOOLEAN, params.extract_input<bool>("Set Friction Angle"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "friction_angle", SOCK_FLOAT, params.extract_input<float>("Friction Angle"_ustr));
  multi_physics_world::bundle_set_val<bool>(
      pb, "set_yield_stress", SOCK_BOOLEAN, params.extract_input<bool>("Set Yield Stress"_ustr));
  multi_physics_world::bundle_set_val<float>(
      pb, "yield_stress", SOCK_FLOAT, params.extract_input<float>("Yield Stress"_ustr));

  pb.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  multi_physics_world::bundle_set_nested(
      outer,
      multi_physics_world::make_unique_multi_key("physics_property_", params),
      std::move(out_ptr));
  outer.ensure_owns_direct_data();

  params.set_output("Property"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodePhysicsProperty"_ustr);
  ntype.ui_name = "Physics Property";
  ntype.ui_description =
      "Create a zero-readback GPU property override bundle to dynamically modify parameters of "
      "existing simulated bodies without re-spawning";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.default_width = 210;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_physics_property_cc
