/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_pyro_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_pyro_combustion_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();

  b.add_output<decl::Bundle>("Combustion"_ustr)
      .description("Combustion settings bundle to join into the Pyro World");

  b.add_input<decl::Bool>("Enable"_ustr)
      .default_value(true)
      .description("Enable combustion and thermal cooling in the Pyro solver");
  b.add_input<decl::Float>("Burn Rate"_ustr)
      .default_value(3.5f)
      .min(0.0f)
      .max(100.0f)
      .description("Exponential rate at which ignited fuel burns per second")
      .usage_by_bool("Enable"_ustr, true);
  b.add_input<decl::Float>("Heat Emit"_ustr)
      .default_value(4.5f)
      .min(0.0f)
      .max(100.0f)
      .description("Temperature added per unit of burned fuel")
      .usage_by_bool("Enable"_ustr, true);
  b.add_input<decl::Float>("Smoke Emit"_ustr)
      .default_value(1.5f)
      .min(0.0f)
      .max(100.0f)
      .description("Smoke density added per unit of burned fuel")
      .usage_by_bool("Enable"_ustr, true);
  b.add_input<decl::Float>("Expansion Rate"_ustr)
      .default_value(1.8f)
      .min(-20.0f)
      .max(50.0f)
      .description("Velocity divergence added by burning fuel to drive thermal expansion")
      .usage_by_bool("Enable"_ustr, true);

  {
    auto &flame = b.add_panel("Flame & Ignition"_ustr)
                      .default_closed(true)
                      .description("Ignition threshold, flame emission/decay, and fuel burn efficiency");
    flame.add_input<decl::Float>("Ignition Temp"_ustr)
        .default_value(0.8f)
        .min(0.0f)
        .max(20.0f)
        .description("Minimum temperature required for fuel to ignite and burn")
        .usage_by_bool("Enable"_ustr, true);
    flame.add_input<decl::Float>("Flame Emit"_ustr)
        .default_value(1.5f)
        .min(0.0f)
        .max(100.0f)
        .description("Flame intensity added per unit of burned fuel")
        .usage_by_bool("Enable"_ustr, true);
    flame.add_input<decl::Float>("Flame Decay"_ustr)
        .default_value(4.0f)
        .min(0.0f)
        .max(100.0f)
        .description("Exponential decay rate of the flame field per second")
        .usage_by_bool("Enable"_ustr, true);
    flame.add_input<decl::Float>("Burn Efficiency"_ustr)
        .default_value(0.9f)
        .min(0.0f)
        .max(5.0f)
        .description("Multiplier scaling how much available fuel is converted into combustion products")
        .usage_by_bool("Enable"_ustr, true);
    flame.add_input<decl::Float>("Fuel Inefficiency"_ustr)
        .default_value(0.05f)
        .min(0.0f)
        .max(2.0f)
        .description("Extra fraction of unburned fuel wasted per unit of burned fuel")
        .usage_by_bool("Enable"_ustr, true);
  }

  {
    auto &cool = b.add_panel("Cooling"_ustr)
                     .default_closed(true)
                     .description("Thermal cooling rate and equilibrium background temperature");
    cool.add_input<decl::Float>("Cooling Rate"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(100.0f)
        .description("Exponential rate at which temperature cools toward Ambient Temp per second")
        .usage_by_bool("Enable"_ustr, true);
    cool.add_input<decl::Float>("Ambient Temp"_ustr)
        .default_value(0.0f)
        .min(-10.0f)
        .max(10.0f)
        .description("Equilibrium background temperature used for thermal cooling and buoyancy")
        .usage_by_bool("Enable"_ustr, true);
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Combustion"_ustr)) {
    return;
  }
  BundlePtr inner_ptr = Bundle::create();
  Bundle &inner = inner_ptr.ensure_mutable_inplace();
  pyro_world::bundle_set_type(inner, "PyroCombustion");
  pyro_world::bundle_set_val<bool>(
      inner, "Enable", SOCK_BOOLEAN, params.extract_input<bool>("Enable"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Ignition Temp", SOCK_FLOAT, params.extract_input<float>("Ignition Temp"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Burn Rate", SOCK_FLOAT, params.extract_input<float>("Burn Rate"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Burn Efficiency", SOCK_FLOAT, params.extract_input<float>("Burn Efficiency"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Fuel Inefficiency", SOCK_FLOAT, params.extract_input<float>("Fuel Inefficiency"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Heat Emit", SOCK_FLOAT, params.extract_input<float>("Heat Emit"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Smoke Emit", SOCK_FLOAT, params.extract_input<float>("Smoke Emit"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Expansion Rate", SOCK_FLOAT, params.extract_input<float>("Expansion Rate"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Flame Emit", SOCK_FLOAT, params.extract_input<float>("Flame Emit"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Flame Decay", SOCK_FLOAT, params.extract_input<float>("Flame Decay"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Cooling Rate", SOCK_FLOAT, params.extract_input<float>("Cooling Rate"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Ambient Temp", SOCK_FLOAT, params.extract_input<float>("Ambient Temp"_ustr));
  inner.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  pyro_world::bundle_set_nested(outer, "pyro_combustion", std::move(inner_ptr));
  outer.ensure_owns_direct_data();
  params.set_output("Combustion"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodePyroCombustion"_ustr, GEO_NODE_PYRO_COMBUSTION);
  ntype.ui_name = "Pyro Combustion";
  ntype.ui_description =
      "Configure fuel ignition, burn rate, heat/smoke/flame emission, and thermal expansion";
  ntype.enum_name_legacy = "PYRO_COMBUSTION";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_pyro_combustion_cc
