/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_enum_types.hh"

#include "NOD_geometry_nodes_bundle.hh"

#include "node_geo_multi_physics_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_physics_collider_cc {

static const EnumPropertyItem target_domain_items[] = {
    {int(multi_physics_world::PhysicsTargetDomain::All),
     "ALL",
     0,
     N_("All"),
     N_("Apply this collider across all active physics domains")},
    {int(multi_physics_world::PhysicsTargetDomain::FLIP),
     "FLIP",
     0,
     N_("FLIP"),
     N_("Apply this collider only to FLIP liquid simulations")},
    {int(multi_physics_world::PhysicsTargetDomain::Pyro),
     "PYRO",
     0,
     N_("Pyro"),
     N_("Apply this collider only to Pyro smoke and fire simulations")},
    {int(multi_physics_world::PhysicsTargetDomain::Vellum),
     "VELLUM",
     0,
     N_("Vellum"),
     N_("Apply this collider only to Vellum cloth, softbody, hair, and grain simulations")},
    {int(multi_physics_world::PhysicsTargetDomain::RBD),
     "RBD",
     0,
     N_("RBD"),
     N_("Apply this collider only to Jolt Rigid Body simulations")},
    {int(multi_physics_world::PhysicsTargetDomain::MPM),
     "MPM",
     0,
     N_("MPM"),
     N_("Apply this collider only to MPM continuum/granular simulations")},
};

static const EnumPropertyItem mpm_contact_items[] = {
    {0,
     "SEPARATING",
     0,
     N_("Separating"),
     N_("Allow material to slide and separate freely from the collider surface")},
    {1,
     "STICKY",
     0,
     N_("Sticky"),
     N_("Bind contacting MPM material to the collider velocity without slip or separation")},
    {2,
     "SLIP",
     0,
     N_("Slip"),
     N_("Enforce non-penetration along the surface normal with frictionless tangential slip")},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  using Domain = multi_physics_world::PhysicsTargetDomain;

  /* Single output "Collider" does not match first input "Geometry": keep output above inputs. */
  b.add_output<decl::Bundle>("Collider"_ustr)
      .description(
          "Universal Physics Collider bundle for Effectors inputs of FLIP, Pyro, Vellum, RBD, "
          "MPM, and Multi-Physics Solvers");

  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::Volume})
      .description(
          "Collider mesh or volume geometry (surface velocity is tracked automatically across "
          "frames)");
  b.add_input<decl::Bool>("Enable"_ustr)
      .default_value(true)
      .description("Enable or disable this collider");
  b.add_input<decl::Menu>("Target Domain"_ustr)
      .static_items(target_domain_items)
      .default_value(MenuValue(Domain::All))
      .optional_label()
      .description("Restrict this collider to a specific physics domain or apply to All");
  b.add_input<decl::String>("Filter"_ustr)
      .default_value("")
      .description(
          "Optional tag filter expression restricting which simulated bodies collide with this "
          "collider (empty matches all)")
      .usage_by_menu("Target Domain"_ustr,
                     Array<int>{int(Domain::All),
                                int(Domain::Vellum),
                                int(Domain::RBD),
                                int(Domain::MPM)});
  b.add_input<decl::Bool>("Animated"_ustr)
      .default_value(true)
      .description(
          "Track collider motion and surface velocity across frames (disable for strictly static "
          "colliders to cache collision structures)")
      .usage_by_menu("Target Domain"_ustr,
                     Array<int>{int(Domain::All),
                                int(Domain::FLIP),
                                int(Domain::Pyro),
                                int(Domain::Vellum),
                                int(Domain::MPM)});
  b.add_input<decl::Float>("Friction"_ustr)
      .default_value(0.35f)
      .min(0.0f)
      .max(2.0f)
      .description(
          "Surface sliding friction or tangential airflow drag during contact (0 = free slip)");
  b.add_input<decl::Float>("Bounce"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Restitution coefficient controlling bounce off the collider surface")
      .usage_by_menu("Target Domain"_ustr,
                     Array<int>{int(Domain::All),
                                int(Domain::FLIP),
                                int(Domain::Vellum),
                                int(Domain::RBD),
                                int(Domain::MPM)});

  {
    auto &resp = b.add_panel("Surface Response"_ustr)
                     .default_closed(true)
                     .description("Domain-specific surface offset, adhesion, and boundary options");
    resp.add_input<decl::Float>("Sticky"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("Adhesion damping resisting separation along the collider normal")
        .usage_by_menu("Target Domain"_ustr,
                       Array<int>{int(Domain::All),
                                  int(Domain::FLIP),
                                  int(Domain::Vellum),
                                  int(Domain::MPM)});
    resp.add_input<decl::Float>("Thickness"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .description("Collision offset margin around the collider surface");
    resp.add_input<decl::Bool>("Double Sided"_ustr)
        .default_value(true)
        .description("Collide against both front and back faces of open shell meshes")
        .usage_by_menu("Target Domain"_ustr,
                       Array<int>{int(Domain::All), int(Domain::Vellum), int(Domain::RBD)});
    resp.add_input<decl::Bool>("Kill Particles"_ustr)
        .default_value(false)
        .description("Delete FLIP or MPM particles that enter the interior of this collider")
        .usage_by_menu("Target Domain"_ustr,
                       Array<int>{int(Domain::All), int(Domain::FLIP), int(Domain::MPM)});
    resp.add_input<decl::Menu>("MPM Contact"_ustr)
        .static_items(mpm_contact_items)
        .default_value(MenuValue(0))
        .optional_label()
        .description("Boundary condition applied to MPM grid nodes contacting this collider")
        .usage_by_menu("Target Domain"_ustr, Array<int>{int(Domain::All), int(Domain::MPM)});
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Collider"_ustr)) {
    return;
  }

  GeometrySet geo = params.extract_input<GeometrySet>("Geometry"_ustr);
  const bool enable = params.extract_input<bool>("Enable"_ustr);
  const int target_domain = int(params.extract_input<MenuValue>("Target Domain"_ustr).value);
  const std::string filter = params.extract_input<std::string>("Filter"_ustr);
  const bool animated = params.extract_input<bool>("Animated"_ustr);
  const int motion_mode = animated ? 0 : 1;
  const float friction = std::max(0.0f, params.extract_input<float>("Friction"_ustr));
  const float bounce = std::clamp(params.extract_input<float>("Bounce"_ustr), 0.0f, 1.0f);
  const float sticky = std::clamp(params.extract_input<float>("Sticky"_ustr), 0.0f, 1.0f);
  const float thickness = std::max(0.0f, params.extract_input<float>("Thickness"_ustr));
  const bool double_sided = params.extract_input<bool>("Double Sided"_ustr);
  const bool kill_particles = params.extract_input<bool>("Kill Particles"_ustr);
  const int mpm_contact = int(params.extract_input<MenuValue>("MPM Contact"_ustr).value);

  const std::string collider_key = multi_physics_world::make_unique_multi_key("phys_col_", params);

  BundlePtr out_ptr = Bundle::create();
  Bundle &cb = out_ptr.ensure_mutable_inplace();
  multi_physics_world::bundle_set_type(cb, multi_physics_world::collider_bundle_type_name);
  multi_physics_world::bundle_set_val<std::string>(cb, "collider_key", SOCK_STRING, collider_key);
  multi_physics_world::bundle_set_val<GeometrySet>(cb, "geometry", SOCK_GEOMETRY, std::move(geo));
  multi_physics_world::bundle_set_val<bool>(cb, "enable", SOCK_BOOLEAN, enable);
  multi_physics_world::bundle_set_val<int>(cb, "target_domain", SOCK_INT, target_domain);
  multi_physics_world::bundle_set_val<std::string>(cb, "filter", SOCK_STRING, filter);
  multi_physics_world::bundle_set_val<int>(cb, "motion_mode", SOCK_INT, motion_mode);
  multi_physics_world::bundle_set_val<float>(cb, "friction", SOCK_FLOAT, friction);
  multi_physics_world::bundle_set_val<float>(cb, "bounce", SOCK_FLOAT, bounce);
  multi_physics_world::bundle_set_val<float>(cb, "sticky", SOCK_FLOAT, sticky);
  multi_physics_world::bundle_set_val<float>(cb, "thickness", SOCK_FLOAT, thickness);
  multi_physics_world::bundle_set_val<bool>(cb, "double_sided", SOCK_BOOLEAN, double_sided);
  multi_physics_world::bundle_set_val<bool>(cb, "kill_particles", SOCK_BOOLEAN, kill_particles);
  multi_physics_world::bundle_set_val<int>(cb, "mpm_collision_type", SOCK_INT, mpm_contact);
  cb.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  multi_physics_world::bundle_set_nested(
      outer,
      multi_physics_world::make_unique_multi_key("physics_collider_", params),
      std::move(out_ptr));
  outer.ensure_owns_direct_data();

  params.set_output("Collider"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodePhysicsCollider"_ustr);
  ntype.ui_name = "Physics Collider";
  ntype.ui_description =
      "Create a universal physics collider bundle for FLIP, Pyro, Vellum, RBD, MPM, and "
      "Multi-Physics Solvers with automatic motion tracking";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.default_width = 190;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_physics_collider_cc
