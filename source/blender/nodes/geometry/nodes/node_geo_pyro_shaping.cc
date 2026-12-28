/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_pyro_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_pyro_shaping_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();

  b.add_output<decl::Bundle>("Shaping"_ustr)
      .description("Shaping settings bundle to join into the Pyro World");

  {
    auto &buoy = b.add_panel("Buoyancy"_ustr)
                     .default_closed(true)
                     .description("Thermal lift and smoke weight forces along Up Axis");
    buoy.add_input<decl::Bool>("Enable Buoyancy"_ustr)
        .default_value(true)
        .panel_toggle()
        .description("Enable buoyancy acceleration based on temperature and smoke density");
    buoy.add_input<decl::Float>("Buoyancy Lift"_ustr)
        .default_value(3.5f)
        .min(-50.0f)
        .max(100.0f)
        .description("Upward acceleration per unit temperature above Ambient Temp")
        .usage_by_panel_toggle();
    buoy.add_input<decl::Float>("Density Weight"_ustr)
        .default_value(0.4f)
        .min(-20.0f)
        .max(50.0f)
        .description("Downward weight per unit smoke density opposing buoyancy lift")
        .usage_by_panel_toggle();
    buoy.add_input<decl::Vector>("Up Axis"_ustr)
        .default_value(float3(0.0f, 0.0f, 1.0f))
        .description("Direction vector along which thermal buoyancy forces act")
        .usage_by_panel_toggle();
  }

  {
    auto &vort = b.add_panel("Vorticity"_ustr)
                     .default_closed(true)
                     .description("Vorticity confinement to preserve and amplify swirling curls");
    vort.add_input<decl::Bool>("Enable Vorticity"_ustr)
        .default_value(true)
        .panel_toggle()
        .description("Enable vorticity confinement to restore small-scale rotational detail");
    vort.add_input<decl::Float>("Vorticity"_ustr)
        .default_value(0.35f)
        .min(0.0f)
        .max(50.0f)
        .description("Strength of the vorticity confinement force")
        .usage_by_panel_toggle();
  }

  {
    auto &turb = b.add_panel("Turbulence"_ustr)
                     .default_closed(true)
                     .description("Multi-octave curl noise velocity turbulence masked by active fields");
    turb.add_input<decl::Bool>("Enable Turbulence"_ustr)
        .default_value(false)
        .panel_toggle()
        .description("Enable divergence-free multi-octave curl noise velocity turbulence");
    turb.add_input<decl::Float>("Turbulence Strength"_ustr)
        .default_value(0.2f)
        .min(0.0f)
        .max(100.0f)
        .description("Amplitude of the curl turbulence acceleration")
        .usage_by_panel_toggle();
    turb.add_input<decl::Float>("Turbulence Scale"_ustr)
        .default_value(1.2f)
        .min(0.01f)
        .max(100.0f)
        .description("Spatial scale of the curl turbulence noise in meters")
        .usage_by_panel_toggle();
    turb.add_input<decl::Int>("Turbulence Octaves"_ustr)
        .default_value(3)
        .min(1)
        .max(6)
        .description("Number of fractal noise octaves in the curl turbulence")
        .usage_by_panel_toggle();
    turb.add_input<decl::Float>("Turbulence Roughness"_ustr)
        .default_value(0.5f)
        .min(0.1f)
        .max(0.95f)
        .subtype(PROP_FACTOR)
        .description("Amplitude falloff factor between successive turbulence octaves")
        .usage_by_panel_toggle();
    turb.add_input<decl::Float>("Turbulence Speed"_ustr)
        .default_value(1.0f)
        .description("Animation speed of the turbulence noise field over simulation time")
        .usage_by_panel_toggle();
    turb.add_input<decl::Float>("Temp Influence"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(10.0f)
        .description("Temperature threshold above which turbulence reaches full strength (0 = ignore temperature)")
        .usage_by_panel_toggle();
    turb.add_input<decl::Float>("Density Influence"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(10.0f)
        .description("Density threshold above which turbulence reaches full strength (0 = ignore density)")
        .usage_by_panel_toggle();
  }

  {
    auto &dist = b.add_panel("Disturbance"_ustr)
                     .default_closed(true)
                     .description("Fine-scale wispy velocity disturbance");
    dist.add_input<decl::Bool>("Enable Disturbance"_ustr)
        .default_value(false)
        .panel_toggle()
        .description("Enable fine-scale curl disturbance for wispy plume breakup");
    dist.add_input<decl::Float>("Disturbance Strength"_ustr)
        .default_value(0.25f)
        .min(0.0f)
        .max(100.0f)
        .description("Intensity of the disturbance velocity rotation or force")
        .usage_by_panel_toggle();
    dist.add_input<decl::Float>("Disturbance Scale"_ustr)
        .default_value(2.0f)
        .min(0.01f)
        .max(100.0f)
        .description("Spatial feature scale of the disturbance noise in meters")
        .usage_by_panel_toggle();
    dist.add_input<decl::Float>("Disturbance Threshold"_ustr)
        .default_value(0.02f)
        .min(0.0f)
        .max(5.0f)
        .description("Minimum field activity required before disturbance is applied")
        .usage_by_panel_toggle();
    dist.add_input<decl::Int>("Disturbance Octaves"_ustr)
        .default_value(2)
        .min(1)
        .max(5)
        .description("Number of fractal noise octaves used for disturbance")
        .usage_by_panel_toggle();
    dist.add_input<decl::Bool>("Rotate Only"_ustr)
        .default_value(true)
        .description("Use Houdini toHat rotation without adding net kinetic energy")
        .usage_by_panel_toggle();
    dist.add_input<decl::Bool>("Density Edge"_ustr)
        .default_value(true)
        .description("Concentrate disturbance and rolling curls along smoke surface boundaries")
        .usage_by_panel_toggle();
  }

  {
    auto &shred = b.add_panel("Shredding & Detail"_ustr)
                      .default_closed(true)
                      .description("Flame-driven tangential tearing and procedural micro-detail");
    shred.add_input<decl::Bool>("Enable Shredding"_ustr)
        .default_value(true)
        .panel_toggle()
        .description("Enable flame-driven tangential shredding and procedural micro-detail");
    shred.add_input<decl::Float>("Shredding"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(25.0f)
        .description("Flame-driven tangential tearing along smoke density gradients")
        .usage_by_panel_toggle();
    shred.add_input<decl::Float>("Micro Detail"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(4.0f)
        .description("High-frequency procedural detail multiplier for wispy surface curls")
        .usage_by_panel_toggle();
  }

  {
    auto &diss = b.add_panel("Dissipation"_ustr)
                     .default_closed(true)
                     .description("Exponential decay rates for simulated fields");
    diss.add_input<decl::Bool>("Enable Dissipation"_ustr)
        .default_value(true)
        .panel_toggle()
        .description("Enable exponential per-second dissipation of fields and velocity");
    diss.add_input<decl::Float>("Density Dissipation"_ustr)
        .default_value(0.15f)
        .min(0.0f)
        .max(50.0f)
        .description("Exponential decay rate of smoke density per second")
        .usage_by_panel_toggle();
    diss.add_input<decl::Float>("Temperature Dissipation"_ustr)
        .default_value(0.35f)
        .min(0.0f)
        .max(50.0f)
        .description("Exponential decay rate of temperature toward ambient per second")
        .usage_by_panel_toggle();
    diss.add_input<decl::Float>("Fuel Dissipation"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(50.0f)
        .description("Exponential decay rate of fuel per second")
        .usage_by_panel_toggle();
    diss.add_input<decl::Float>("Flame Dissipation"_ustr)
        .default_value(1.5f)
        .min(0.0f)
        .max(50.0f)
        .description("Exponential decay rate of flame intensity per second")
        .usage_by_panel_toggle();
    diss.add_input<decl::Float>("Velocity Dissipation"_ustr)
        .default_value(0.02f)
        .min(0.0f)
        .max(50.0f)
        .description("Exponential damping rate of fluid velocity per second")
        .usage_by_panel_toggle();
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Shaping"_ustr)) {
    return;
  }
  const std::string shape_key = pyro_world::make_unique_pyro_key(
      pyro_world::prefix_shaping, params);
  BundlePtr inner_ptr = Bundle::create();
  Bundle &inner = inner_ptr.ensure_mutable_inplace();
  pyro_world::bundle_set_type(inner, "PyroShaping");

  pyro_world::bundle_set_val<bool>(
      inner, "Enable Buoyancy", SOCK_BOOLEAN, params.extract_input<bool>("Enable Buoyancy"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Buoyancy Lift", SOCK_FLOAT, params.extract_input<float>("Buoyancy Lift"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Density Weight", SOCK_FLOAT, params.extract_input<float>("Density Weight"_ustr));
  pyro_world::bundle_set_val<float3>(
      inner, "Up Axis", SOCK_VECTOR, params.extract_input<float3>("Up Axis"_ustr));

  pyro_world::bundle_set_val<bool>(
      inner, "Enable Vorticity", SOCK_BOOLEAN, params.extract_input<bool>("Enable Vorticity"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Vorticity", SOCK_FLOAT, params.extract_input<float>("Vorticity"_ustr));

  pyro_world::bundle_set_val<bool>(
      inner,
      "Enable Turbulence",
      SOCK_BOOLEAN,
      params.extract_input<bool>("Enable Turbulence"_ustr));
  pyro_world::bundle_set_val<float>(
      inner,
      "Turbulence Strength",
      SOCK_FLOAT,
      params.extract_input<float>("Turbulence Strength"_ustr));
  pyro_world::bundle_set_val<float>(
      inner,
      "Turbulence Scale",
      SOCK_FLOAT,
      params.extract_input<float>("Turbulence Scale"_ustr));
  pyro_world::bundle_set_val<int>(
      inner,
      "Turbulence Octaves",
      SOCK_INT,
      params.extract_input<int>("Turbulence Octaves"_ustr));
  pyro_world::bundle_set_val<float>(
      inner,
      "Turbulence Roughness",
      SOCK_FLOAT,
      params.extract_input<float>("Turbulence Roughness"_ustr));
  pyro_world::bundle_set_val<float>(
      inner,
      "Turbulence Speed",
      SOCK_FLOAT,
      params.extract_input<float>("Turbulence Speed"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Temp Influence", SOCK_FLOAT, params.extract_input<float>("Temp Influence"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Density Influence", SOCK_FLOAT, params.extract_input<float>("Density Influence"_ustr));

  pyro_world::bundle_set_val<bool>(
      inner,
      "Enable Disturbance",
      SOCK_BOOLEAN,
      params.extract_input<bool>("Enable Disturbance"_ustr));
  pyro_world::bundle_set_val<float>(
      inner,
      "Disturbance Strength",
      SOCK_FLOAT,
      params.extract_input<float>("Disturbance Strength"_ustr));
  pyro_world::bundle_set_val<float>(
      inner,
      "Disturbance Scale",
      SOCK_FLOAT,
      params.extract_input<float>("Disturbance Scale"_ustr));
  pyro_world::bundle_set_val<float>(
      inner,
      "Disturbance Threshold",
      SOCK_FLOAT,
      params.extract_input<float>("Disturbance Threshold"_ustr));
  pyro_world::bundle_set_val<int>(
      inner,
      "Disturbance Octaves",
      SOCK_INT,
      params.extract_input<int>("Disturbance Octaves"_ustr));
  pyro_world::bundle_set_val<bool>(
      inner, "Rotate Only", SOCK_BOOLEAN, params.extract_input<bool>("Rotate Only"_ustr));
  pyro_world::bundle_set_val<bool>(
      inner, "Density Edge", SOCK_BOOLEAN, params.extract_input<bool>("Density Edge"_ustr));
  const bool enable_shredding = params.extract_input<bool>("Enable Shredding"_ustr);
  pyro_world::bundle_set_val<float>(
      inner,
      "Shredding",
      SOCK_FLOAT,
      enable_shredding ? params.extract_input<float>("Shredding"_ustr) : 0.0f);
  pyro_world::bundle_set_val<float>(
      inner,
      "Micro Detail",
      SOCK_FLOAT,
      enable_shredding ? params.extract_input<float>("Micro Detail"_ustr) : 0.0f);

  pyro_world::bundle_set_val<bool>(
      inner,
      "Enable Dissipation",
      SOCK_BOOLEAN,
      params.extract_input<bool>("Enable Dissipation"_ustr));
  pyro_world::bundle_set_val<float>(
      inner,
      "Density Dissipation",
      SOCK_FLOAT,
      params.extract_input<float>("Density Dissipation"_ustr));
  pyro_world::bundle_set_val<float>(
      inner,
      "Temperature Dissipation",
      SOCK_FLOAT,
      params.extract_input<float>("Temperature Dissipation"_ustr));
  pyro_world::bundle_set_val<float>(
      inner,
      "Fuel Dissipation",
      SOCK_FLOAT,
      params.extract_input<float>("Fuel Dissipation"_ustr));
  pyro_world::bundle_set_val<float>(
      inner,
      "Flame Dissipation",
      SOCK_FLOAT,
      params.extract_input<float>("Flame Dissipation"_ustr));
  pyro_world::bundle_set_val<float>(
      inner,
      "Velocity Dissipation",
      SOCK_FLOAT,
      params.extract_input<float>("Velocity Dissipation"_ustr));

  inner.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  pyro_world::bundle_set_nested(outer, shape_key, std::move(inner_ptr));
  outer.ensure_owns_direct_data();
  params.set_output("Shaping"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodePyroShaping"_ustr, GEO_NODE_PYRO_SHAPING);
  ntype.ui_name = "Pyro Shaping";
  ntype.ui_description =
      "Stackable Pyro velocity shaping (buoyancy, vorticity, curl turbulence, Houdini toHat "
      "disturbance, and field dissipation)";
  ntype.enum_name_legacy = "PYRO_SHAPING";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_pyro_shaping_cc
