/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_enum_types.hh"

#include "NOD_geometry_nodes_bundle.hh"
#include "NOD_geometry_nodes_closure.hh"

#include "node_geo_multi_physics_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_physics_custom_effector_cc {

static const EnumPropertyItem effector_type_items[] = {
    {0,
     "GEOMETRY",
     0,
     N_("Geometry"),
     N_("Evaluate closure with (Geometry, Constraints, Time, Delta Time) -> (Geometry, "
        "Constraints)")},
    {1,
     "WORLD",
     0,
     N_("World"),
     N_("Evaluate closure with (World, Time, Delta Time) -> (World)")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem effector_stage_items[] = {
    {0,
     "PRE_SOLVE",
     0,
     N_("Pre-Solve"),
     N_("Run closure immediately before the solver advances this simulation step")},
    {1,
     "POST_SOLVE",
     0,
     N_("Post-Solve"),
     N_("Run closure immediately after the solver advances this simulation step")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem target_domain_items[] = {
    {int(multi_physics_world::PhysicsTargetDomain::All),
     "ALL",
     0,
     N_("All"),
     N_("Execute this custom effector on all active physics domains")},
    {int(multi_physics_world::PhysicsTargetDomain::FLIP),
     "FLIP",
     0,
     N_("FLIP"),
     N_("Execute this custom effector only on FLIP liquid simulations")},
    {int(multi_physics_world::PhysicsTargetDomain::Pyro),
     "PYRO",
     0,
     N_("Pyro"),
     N_("Execute this custom effector only on Pyro smoke and fire simulations")},
    {int(multi_physics_world::PhysicsTargetDomain::Vellum),
     "VELLUM",
     0,
     N_("Vellum"),
     N_("Execute this custom effector only on Vellum cloth, softbody, hair, and grain "
        "simulations")},
    {int(multi_physics_world::PhysicsTargetDomain::RBD),
     "RBD",
     0,
     N_("RBD"),
     N_("Execute this custom effector only on Jolt Rigid Body simulations")},
    {int(multi_physics_world::PhysicsTargetDomain::MPM),
     "MPM",
     0,
     N_("MPM"),
     N_("Execute this custom effector only on MPM continuum/granular simulations")},
    {0, nullptr, 0, nullptr, nullptr},
};

static ClosureSignature build_effector_closure_signature(const bNode &node)
{
  int type_val = 0;
  if (const bNodeSocket *type_sock = node.input_by_identifier("Type"_ustr)) {
    if (const auto *sv = type_sock->default_value_typed<bNodeSocketValueMenu>()) {
      type_val = sv->value;
    }
  }

  const bke::bNodeSocketType *geo_t = bke::node_socket_type_find_static(SOCK_GEOMETRY);
  const bke::bNodeSocketType *bundle_t = bke::node_socket_type_find_static(SOCK_BUNDLE);
  const bke::bNodeSocketType *float_t = bke::node_socket_type_find_static(SOCK_FLOAT);

  ClosureSignature sig;
  if (type_val == 1) {
    sig.inputs.add_new({"World", bundle_t, NodeSocketInterfaceStructureType::Single});
    sig.inputs.add_new({"Time", float_t, NodeSocketInterfaceStructureType::Single});
    sig.inputs.add_new({"Delta Time", float_t, NodeSocketInterfaceStructureType::Single});
    sig.outputs.add_new({"World", bundle_t, NodeSocketInterfaceStructureType::Single});
  }
  else {
    sig.inputs.add_new({"Geometry", geo_t, NodeSocketInterfaceStructureType::Dynamic});
    sig.inputs.add_new({"Constraints", geo_t, NodeSocketInterfaceStructureType::Dynamic});
    sig.inputs.add_new({"Time", float_t, NodeSocketInterfaceStructureType::Single});
    sig.inputs.add_new({"Delta Time", float_t, NodeSocketInterfaceStructureType::Single});
    sig.outputs.add_new({"Geometry", geo_t, NodeSocketInterfaceStructureType::Dynamic});
    sig.outputs.add_new({"Constraints", geo_t, NodeSocketInterfaceStructureType::Dynamic});
  }
  return sig;
}

static void node_declare(NodeDeclarationBuilder &b)
{
  /* Single output "Effector" does not match first input "Enable": keep output above inputs. */
  b.add_output<decl::Bundle>("Effector"_ustr)
      .description(
          "Declarative custom closure effector bundle executed at Pre-Solve or Post-Solve in "
          "matching physics solvers");

  b.add_input<decl::Bool>("Enable"_ustr)
      .default_value(true)
      .description("Enable or disable this custom effector");
  b.add_input<decl::Menu>("Type"_ustr)
      .static_items(effector_type_items)
      .default_value(MenuValue(0))
      .optional_label()
      .description("Whether the closure operates on (Geometry, Constraints) or the World bundle");
  b.add_input<decl::Menu>("Stage"_ustr)
      .static_items(effector_stage_items)
      .default_value(MenuValue(0))
      .optional_label()
      .description("Simulation stage at which the closure is evaluated");
  b.add_input<decl::Menu>("Target Domain"_ustr)
      .static_items(target_domain_items)
      .default_value(MenuValue(multi_physics_world::PhysicsTargetDomain::All))
      .optional_label()
      .description("Restrict custom effector execution to a specific physics domain or All");
  b.add_input<decl::String>("Filter"_ustr)
      .default_value("")
      .description("Optional tag filter expression restricting affected elements");
  auto &closure_decl = b.add_input<decl::Closure>("Closure"_ustr);
  closure_decl.description(
      "Closure graph editing simulation Geometry/Constraints or World bundle at the chosen "
      "Stage");
  closure_decl.create_signature(build_effector_closure_signature);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Effector"_ustr)) {
    return;
  }

  const bool enable = params.extract_input<bool>("Enable"_ustr);
  const int type = int(params.extract_input<MenuValue>("Type"_ustr).value);
  const int stage = int(params.extract_input<MenuValue>("Stage"_ustr).value);
  const int target_domain = int(params.extract_input<MenuValue>("Target Domain"_ustr).value);
  const std::string filter = params.extract_input<std::string>("Filter"_ustr);
  ClosurePtr closure = params.extract_input<ClosurePtr>("Closure"_ustr);

  BundlePtr out_ptr = Bundle::create();
  Bundle &eb = out_ptr.ensure_mutable_inplace();
  multi_physics_world::bundle_set_type(eb, multi_physics_world::custom_effector_bundle_type_name);
  multi_physics_world::bundle_set_val<bool>(eb, "enable", SOCK_BOOLEAN, enable);
  multi_physics_world::bundle_set_val<int>(eb, "type", SOCK_INT, type);
  multi_physics_world::bundle_set_val<int>(eb, "stage", SOCK_INT, stage);
  multi_physics_world::bundle_set_val<int>(eb, "target_domain", SOCK_INT, target_domain);
  multi_physics_world::bundle_set_val<std::string>(eb, "filter", SOCK_STRING, filter);
  multi_physics_world::bundle_set_variant(
      eb, "closure", SOCK_CLOSURE, bke::SocketValueVariant::from(std::move(closure)));
  eb.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  multi_physics_world::bundle_set_nested(
      outer,
      multi_physics_world::make_unique_multi_key("physics_custom_effector_", params),
      std::move(out_ptr));
  outer.ensure_owns_direct_data();

  params.set_output("Effector"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodePhysicsCustomEffector"_ustr);
  ntype.ui_name = "Physics Custom Effector";
  ntype.ui_description =
      "Run a custom Geometry Nodes Closure at Pre-Solve or Post-Solve to freely edit physics "
      "attributes, constraints, or World bundles";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.default_width = 210;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_physics_custom_effector_cc
