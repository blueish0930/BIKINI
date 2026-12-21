/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geo_pyro_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_pyro_disturbance_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();

  b.add_output<decl::Bundle>("Disturbance"_ustr)
      .description("Disturbance and shredding bundle to join into the Pyro World");

  b.add_input<decl::Float>("Strength"_ustr)
      .default_value(2.0f)
      .min(0.0f)
      .max(100.0f)
      .description("Intensity of fine-scale velocity disturbance and surface breakup");
  b.add_input<decl::Float>("Scale"_ustr)
      .default_value(24.0f)
      .min(0.01f)
      .max(100.0f)
      .description("Spatial frequency of fine-scale disturbance noise");
  b.add_input<decl::Float>("Shredding"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(25.0f)
      .description("Flame-driven tangential tearing along smoke density gradients");
  b.add_input<decl::Float>("Micro Detail"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(4.0f)
      .description("High-frequency procedural detail multiplier for wispy surface curls");

  {
    auto &opt = b.add_panel("Options"_ustr)
                    .default_closed(true)
                    .description("Edge masking, energy-preserving rotation, octaves, and threshold");
    opt.add_input<decl::Bool>("Density Edge"_ustr)
        .default_value(true)
        .description("Concentrate disturbance and rolling curls along smoke surface boundaries");
    opt.add_input<decl::Bool>("Rotate Only"_ustr)
        .default_value(false)
        .description("Rotate velocity without adding net kinetic energy");
    opt.add_input<decl::Int>("Octaves"_ustr)
        .default_value(2)
        .min(1)
        .max(5)
        .description("Number of fractal noise octaves used for disturbance");
    opt.add_input<decl::Float>("Threshold"_ustr)
        .default_value(0.02f)
        .min(0.0f)
        .max(5.0f)
        .description("Minimum field activity required before disturbance is applied");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Disturbance"_ustr)) {
    return;
  }
  const std::string key = pyro_world::make_unique_pyro_key("pyro_disturbance_", params);
  BundlePtr inner_ptr = Bundle::create();
  Bundle &inner = inner_ptr.ensure_mutable_inplace();
  pyro_world::bundle_set_type(inner, "PyroDisturbance");
  pyro_world::bundle_set_val<float>(
      inner, "Strength", SOCK_FLOAT, params.extract_input<float>("Strength"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Scale", SOCK_FLOAT, params.extract_input<float>("Scale"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Shredding", SOCK_FLOAT, params.extract_input<float>("Shredding"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Micro Detail", SOCK_FLOAT, params.extract_input<float>("Micro Detail"_ustr));
  pyro_world::bundle_set_val<bool>(
      inner, "Density Edge", SOCK_BOOLEAN, params.extract_input<bool>("Density Edge"_ustr));
  pyro_world::bundle_set_val<bool>(
      inner, "Rotate Only", SOCK_BOOLEAN, params.extract_input<bool>("Rotate Only"_ustr));
  pyro_world::bundle_set_val<int>(
      inner, "Octaves", SOCK_INT, params.extract_input<int>("Octaves"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Threshold", SOCK_FLOAT, params.extract_input<float>("Threshold"_ustr));
  inner.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  pyro_world::bundle_set_nested(outer, key, std::move(inner_ptr));
  outer.ensure_owns_direct_data();
  params.set_output("Disturbance"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodePyroDisturbance"_ustr, GEO_NODE_PYRO_DISTURBANCE);
  ntype.ui_name = "Pyro Disturbance";
  ntype.ui_description =
      "Carve fine-scale billowing breakup, density-edge folds, and flame shredding in Pyro";
  ntype.enum_name_legacy = "PYRO_DISTURBANCE";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_pyro_disturbance_cc
