/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geometry_util.hh"
#include "node_geo_flip_world.hh"

namespace blender::nodes::node_geo_flip_viscosity_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();

  b.add_output<decl::Bundle>("Viscosity"_ustr)
      .description("FLIP Viscosity bundle fragment for Join Bundle and FLIP Solver");

  b.add_input<decl::Bool>("Enable"_ustr)
      .default_value(true)
      .description("Enable implicit viscosity solving in the simulation");
  b.add_input<decl::Float>("Viscosity"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(100000.0f)
      .structure_type(StructureType::Dynamic)
      .description("Kinematic viscosity (constant or per-particle Field)")
      .usage_by_bool("Enable"_ustr, true);
  b.add_input<decl::Float>("Wall Slip"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Tangential slip on solid walls (0 = no-slip, 1 = free-slip)")
      .usage_by_bool("Enable"_ustr, true);
  {
    auto &adv = b.add_panel("Solver"_ustr)
                    .default_closed(true)
                    .description("Iterative solver parameters for the implicit viscosity solve");
    adv.add_input<decl::Int>("Max Iterations"_ustr)
        .default_value(150)
        .min(1)
        .max(2000)
        .usage_by_bool("Enable"_ustr, true)
        .description("Maximum linear solver iterations per substep for the viscosity solve");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Viscosity"_ustr)) {
    params.set_default_remaining_outputs();
    return;
  }

  const bool enable = params.extract_input<bool>("Enable"_ustr);
  SocketValueVariant viscosity_var = params.extract_input<SocketValueVariant>("Viscosity"_ustr);
  const float wall_slip = std::clamp(params.extract_input<float>("Wall Slip"_ustr), 0.0f, 1.0f);
  const int max_iters = std::max(params.extract_input<int>("Max Iterations"_ustr), 1);
  const float tol = 1.0e-4f;
  const bool pre_project = false;

  BundlePtr inner_ptr = Bundle::create();
  Bundle &inner = inner_ptr.ensure_mutable_inplace();
  flip_world::bundle_set_type(inner, "FlipViscosity");
  flip_world::bundle_set_val<bool>(inner, "Enable", SOCK_BOOLEAN, enable);
  flip_world::bundle_set_variant(inner, "Viscosity", SOCK_FLOAT, std::move(viscosity_var));
  flip_world::bundle_set_val<float>(inner, "Wall Slip", SOCK_FLOAT, wall_slip);
  flip_world::bundle_set_val<int>(inner, "Max Iterations", SOCK_INT, max_iters);
  flip_world::bundle_set_val<float>(inner, "Tolerance", SOCK_FLOAT, tol);
  flip_world::bundle_set_val<bool>(inner, "PreProject", SOCK_BOOLEAN, pre_project);
  inner.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  flip_world::bundle_set_nested(outer, flip_world::key_viscosity, std::move(inner_ptr));
  outer.ensure_owns_direct_data();

  params.set_output("Viscosity"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeFlipViscosity"_ustr, GEO_NODE_FLIP_VISCOSITY);
  ntype.ui_name = "FLIP Viscosity";
  ntype.ui_description =
      "Enable implicit variational viscosity and wall slip for FLIP liquid (zero cost when unplugged)";
  ntype.enum_name_legacy = "FLIP_VISCOSITY";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_viscosity_cc
