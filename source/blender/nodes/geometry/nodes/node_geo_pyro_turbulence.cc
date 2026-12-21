/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_pyro_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_pyro_turbulence_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();

  b.add_output<decl::Bundle>("Turbulence"_ustr)
      .description("Curl turbulence bundle to join into the Pyro World");

  b.add_input<decl::Float>("Strength"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(100.0f)
      .description("Amplitude of the divergence-free curl turbulence force");
  b.add_input<decl::Float>("Scale"_ustr)
      .default_value(12.0f)
      .min(0.01f)
      .max(100.0f)
      .description("Spatial frequency of the curl turbulence noise");
  b.add_input<decl::Float>("Speed"_ustr)
      .default_value(1.0f)
      .description("Animation speed of the turbulence noise field over simulation time");

  {
    auto &det = b.add_panel("Detail"_ustr)
                    .default_closed(true)
                    .description("Fractal octaves, roughness, and field masking for turbulence");
    det.add_input<decl::Int>("Octaves"_ustr)
        .default_value(3)
        .min(1)
        .max(6)
        .description("Number of fractal noise octaves in the curl turbulence");
    det.add_input<decl::Float>("Roughness"_ustr)
        .default_value(0.65f)
        .min(0.1f)
        .max(0.95f)
        .subtype(PROP_FACTOR)
        .description("Amplitude falloff factor between successive turbulence octaves");
    det.add_input<decl::Float>("Temp Influence"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(10.0f)
        .description("Temperature threshold above which turbulence reaches full strength (0 = ignore)");
    det.add_input<decl::Float>("Density Influence"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(10.0f)
        .description("Density threshold above which turbulence reaches full strength (0 = ignore)");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Turbulence"_ustr)) {
    return;
  }
  const std::string key = pyro_world::make_unique_pyro_key("pyro_turbulence_", params);
  BundlePtr inner_ptr = Bundle::create();
  Bundle &inner = inner_ptr.ensure_mutable_inplace();
  pyro_world::bundle_set_type(inner, "PyroTurbulence");
  pyro_world::bundle_set_val<float>(
      inner, "Strength", SOCK_FLOAT, params.extract_input<float>("Strength"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Scale", SOCK_FLOAT, params.extract_input<float>("Scale"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Speed", SOCK_FLOAT, params.extract_input<float>("Speed"_ustr));
  pyro_world::bundle_set_val<int>(
      inner, "Octaves", SOCK_INT, params.extract_input<int>("Octaves"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Roughness", SOCK_FLOAT, params.extract_input<float>("Roughness"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Temp Influence", SOCK_FLOAT, params.extract_input<float>("Temp Influence"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Density Influence", SOCK_FLOAT, params.extract_input<float>("Density Influence"_ustr));
  inner.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  pyro_world::bundle_set_nested(outer, key, std::move(inner_ptr));
  outer.ensure_owns_direct_data();
  params.set_output("Turbulence"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodePyroTurbulence"_ustr, GEO_NODE_PYRO_TURBULENCE);
  ntype.ui_name = "Pyro Turbulence";
  ntype.ui_description = "Add multi-octave divergence-free curl noise turbulence to Pyro velocity";
  ntype.enum_name_legacy = "PYRO_TURBULENCE";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_pyro_turbulence_cc
