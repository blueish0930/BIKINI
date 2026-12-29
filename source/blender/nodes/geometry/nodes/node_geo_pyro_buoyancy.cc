/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_pyro_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_pyro_buoyancy_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Float>("Buoyancy Lift"_ustr)
      .default_value(3.5f)
      .min(-50.0f)
      .max(100.0f)
      .description("Upward acceleration per unit temperature above ambient");
  b.add_input<decl::Float>("Density Weight"_ustr)
      .default_value(0.4f)
      .min(-20.0f)
      .max(50.0f)
      .description("Downward weight per unit smoke density opposing thermal lift");
  b.add_input<decl::Vector>("Up Axis"_ustr)
      .default_value(float3(0.0f, 0.0f, 1.0f))
      .description("Direction vector along which thermal buoyancy forces act");

  b.add_input<decl::Float>("Thermal Roll"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Fraction of lift redirected into overturning hot plumes. Zero keeps local lift. "
                   "Requires CUDA bricks, combustion, positive lift, pressure projection, at least "
                   "12 bricks across and no mesh colliders");
  b.add_input<decl::Float>("Thermal Radius"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(100.0f)
      .subtype(PROP_DISTANCE)
      .description("Smoothing radius in meters for Thermal Roll. Larger radii merge neighboring "
                   "plumes. Zero uses one fifteenth of the shortest domain side. Limited to one to "
                   "five brick widths on that side");

  b.add_output<decl::Bundle>("Buoyancy"_ustr)
      .description("Buoyancy force bundle to join into the Pyro World");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Buoyancy"_ustr)) {
    return;
  }
  const std::string key = pyro_world::make_unique_pyro_key("pyro_buoyancy_", params);
  BundlePtr inner_ptr = Bundle::create();
  Bundle &inner = inner_ptr.ensure_mutable_inplace();
  pyro_world::bundle_set_type(inner, "PyroBuoyancy");
  pyro_world::bundle_set_val<float>(
      inner, "Buoyancy Lift", SOCK_FLOAT, params.extract_input<float>("Buoyancy Lift"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Density Weight", SOCK_FLOAT, params.extract_input<float>("Density Weight"_ustr));
  pyro_world::bundle_set_val<float3>(
      inner, "Up Axis", SOCK_VECTOR, params.extract_input<float3>("Up Axis"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Thermal Roll", SOCK_FLOAT, params.extract_input<float>("Thermal Roll"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Thermal Radius", SOCK_FLOAT, params.extract_input<float>("Thermal Radius"_ustr));
  inner.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  pyro_world::bundle_set_nested(outer, key, std::move(inner_ptr));
  outer.ensure_owns_direct_data();
  params.set_output("Buoyancy"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodePyroBuoyancy"_ustr, GEO_NODE_PYRO_BUOYANCY);
  ntype.ui_name = "Pyro Buoyancy";
  ntype.ui_description =
      "Build a buoyancy bundle for Pyro World from heat, smoke weight and optional plume roll";
  ntype.enum_name_legacy = "PYRO_BUOYANCY";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_pyro_buoyancy_cc
