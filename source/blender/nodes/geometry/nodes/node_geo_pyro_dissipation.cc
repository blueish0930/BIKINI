/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_pyro_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_pyro_dissipation_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();

  b.add_output<decl::Bundle>("Dissipation"_ustr)
      .description("Dissipation and drag damping bundle to join into the Pyro World");

  b.add_input<decl::Float>("Density"_ustr)
      .default_value(0.25f)
      .min(0.0f)
      .max(50.0f)
      .description("Exponential decay rate of smoke density per second");
  b.add_input<decl::Float>("Temperature"_ustr)
      .default_value(0.35f)
      .min(0.0f)
      .max(50.0f)
      .description("Exponential cooling rate of temperature toward ambient per second");
  b.add_input<decl::Float>("Velocity"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(50.0f)
      .description("Exponential velocity drag damping rate per second");

  {
    auto &comb = b.add_panel("Combustion Fields"_ustr)
                     .default_closed(true)
                     .description("Decay rates for fuel and visible flame channels");
    comb.add_input<decl::Float>("Fuel"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(50.0f)
        .description("Exponential decay rate of unburned fuel per second");
    comb.add_input<decl::Float>("Flame"_ustr)
        .default_value(1.25f)
        .min(0.0f)
        .max(50.0f)
        .description("Exponential decay rate of visible flame intensity per second");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Dissipation"_ustr)) {
    return;
  }
  const std::string key = pyro_world::make_unique_pyro_key("pyro_dissipation_", params);
  BundlePtr inner_ptr = Bundle::create();
  Bundle &inner = inner_ptr.ensure_mutable_inplace();
  pyro_world::bundle_set_type(inner, "PyroDissipation");
  pyro_world::bundle_set_val<float>(
      inner, "Density", SOCK_FLOAT, params.extract_input<float>("Density"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Temperature", SOCK_FLOAT, params.extract_input<float>("Temperature"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Velocity", SOCK_FLOAT, params.extract_input<float>("Velocity"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Fuel", SOCK_FLOAT, params.extract_input<float>("Fuel"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Flame", SOCK_FLOAT, params.extract_input<float>("Flame"_ustr));
  inner.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  pyro_world::bundle_set_nested(outer, key, std::move(inner_ptr));
  outer.ensure_owns_direct_data();
  params.set_output("Dissipation"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodePyroDissipation"_ustr, GEO_NODE_PYRO_DISSIPATION);
  ntype.ui_name = "Pyro Dissipation";
  ntype.ui_description = "Fade smoke density, cool temperature, and apply drag damping in Pyro";
  ntype.enum_name_legacy = "PYRO_DISSIPATION";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_pyro_dissipation_cc
