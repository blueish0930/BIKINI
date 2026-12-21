/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_pyro_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_pyro_vorticity_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Float>("Strength"_ustr)
      .default_value(0.35f)
      .min(0.0f)
      .max(50.0f)
      .description("Strength of vorticity confinement restoring small-scale swirling curls");

  b.add_output<decl::Bundle>("Vorticity"_ustr)
      .description("Vorticity confinement bundle to join into the Pyro World");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Vorticity"_ustr)) {
    return;
  }
  const std::string key = pyro_world::make_unique_pyro_key("pyro_vorticity_", params);
  BundlePtr inner_ptr = Bundle::create();
  Bundle &inner = inner_ptr.ensure_mutable_inplace();
  pyro_world::bundle_set_type(inner, "PyroVorticity");
  pyro_world::bundle_set_val<float>(
      inner, "Strength", SOCK_FLOAT, params.extract_input<float>("Strength"_ustr));
  inner.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  pyro_world::bundle_set_nested(outer, key, std::move(inner_ptr));
  outer.ensure_owns_direct_data();
  params.set_output("Vorticity"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodePyroVorticity"_ustr, GEO_NODE_PYRO_VORTICITY);
  ntype.ui_name = "Pyro Vorticity";
  ntype.ui_description = "Preserve and amplify swirling rotational detail via vorticity confinement";
  ntype.enum_name_legacy = "PYRO_VORTICITY";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_pyro_vorticity_cc
