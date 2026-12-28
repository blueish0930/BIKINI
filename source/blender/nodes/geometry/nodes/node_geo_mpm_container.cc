/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_enum_types.hh"

#include "node_geo_mpm_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_mpm_container_cc {

static const EnumPropertyItem bounds_mode_items[] = {
    {int(geometry::MpmBoundsMode::Box),
     "BOX",
     0,
     N_("Box"),
     N_("Define sparse simulation domain bounds using explicit Domain Min and Domain Max coordinates")},
    {int(geometry::MpmBoundsMode::FromGeometry),
     "FROM_GEOMETRY",
     0,
     N_("From Geometry"),
     N_("Derive simulation domain bounds from the bounding box of input Geometry")},
    {int(geometry::MpmBoundsMode::DynamicUnbounded),
     "DYNAMIC_UNBOUNDED",
     0,
     N_("Dynamic Unbounded"),
     N_("Expand the sparse 4x4x4 brick grid dynamically around active particles without a fixed box")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_output<decl::Bundle>("Container"_ustr)
      .bundle_type(mpm_bundles::mpm_container_bundle_type())
      .description("MPM Container configuration bundle for Join Bundle and MPM Solver");

  b.add_input<decl::Menu>("Bounds Mode"_ustr)
      .static_items(bounds_mode_items)
      .default_value(MenuValue(geometry::MpmBoundsMode::Box))
      .optional_label()
      .description("How the sparse MPM simulation domain bounds are defined");
  b.add_input<decl::Vector>("Domain Min"_ustr)
      .default_value(float3(-1.0f, -1.0f, 0.0f))
      .subtype(PROP_TRANSLATION)
      .usage_by_menu("Bounds Mode"_ustr, int(geometry::MpmBoundsMode::Box))
      .description("Minimum corner coordinates of the simulation domain box");
  b.add_input<decl::Vector>("Domain Max"_ustr)
      .default_value(float3(1.0f, 1.0f, 2.0f))
      .subtype(PROP_TRANSLATION)
      .usage_by_menu("Bounds Mode"_ustr, int(geometry::MpmBoundsMode::Box))
      .description("Maximum corner coordinates of the simulation domain box");
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .usage_by_menu("Bounds Mode"_ustr, int(geometry::MpmBoundsMode::FromGeometry))
      .description("Geometry whose bounding box defines the simulation domain extents");
  b.add_input<decl::Float>("Particle Separation"_ustr)
      .default_value(0.02f)
      .min(0.001f)
      .max(10.0f)
      .step(0.005f)
      .subtype(PROP_DISTANCE)
      .description(
          "Default particle spacing in meters; background grid spacing dx = Particle Separation * Grid Scale");
  b.add_input<decl::Float>("Grid Scale"_ustr)
      .default_value(2.0f)
      .min(0.5f)
      .max(8.0f)
      .description("Sparse background grid cell size multiplier relative to Particle Separation");
  b.add_input<decl::Bool>("Kill Outside"_ustr)
      .default_value(true)
      .usage_by_menu("Bounds Mode"_ustr,
                     {int(geometry::MpmBoundsMode::Box), int(geometry::MpmBoundsMode::FromGeometry)})
      .description("Delete particles that leave the active simulation domain bounds");

  {
    auto &walls = b.add_panel("Walls"_ustr)
                      .default_closed(true)
                      .description("Configure which faces of the domain box act as solid boundary walls");
    walls.add_input<decl::Bool>("Wall -X"_ustr)
        .default_value(true)
        .description("Close the negative X domain boundary as a solid wall");
    walls.add_input<decl::Bool>("Wall +X"_ustr)
        .default_value(true)
        .description("Close the positive X domain boundary as a solid wall");
    walls.add_input<decl::Bool>("Wall -Y"_ustr)
        .default_value(true)
        .description("Close the negative Y domain boundary as a solid wall");
    walls.add_input<decl::Bool>("Wall +Y"_ustr)
        .default_value(true)
        .description("Close the positive Y domain boundary as a solid wall");
    walls.add_input<decl::Bool>("Wall -Z"_ustr)
        .default_value(true)
        .description("Close the negative Z domain boundary (floor) as a solid wall");
    walls.add_input<decl::Bool>("Wall +Z"_ustr)
        .default_value(true)
        .description("Close the positive Z domain boundary (ceiling) as a solid wall");
  }

  {
    auto &adv = b.add_panel("Advanced"_ustr)
                    .default_closed(true)
                    .description("Domain wall friction and bounding box padding");
    adv.add_input<decl::Float>("Boundary Friction"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(5.0f)
        .description("Coulomb friction coefficient applied along closed container walls");
    adv.add_input<decl::Float>("Padding"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(2.0f)
        .subtype(PROP_DISTANCE)
        .description("Extra spatial margin added around resolved domain bounds");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Container"_ustr)) {
    params.set_default_remaining_outputs();
    return;
  }

  const int bounds_mode = params.extract_input<MenuValue>("Bounds Mode"_ustr).value;
  const float3 domain_min = params.extract_input<float3>("Domain Min"_ustr);
  const float3 domain_max = params.extract_input<float3>("Domain Max"_ustr);
  GeometrySet bounds_geo = mpm_world::realize_geometry_for_mpm(
      params.extract_input<GeometrySet>("Geometry"_ustr));
  const float particle_sep = std::max(params.extract_input<float>("Particle Separation"_ustr), 1.0e-4f);
  const float grid_scale = std::max(params.extract_input<float>("Grid Scale"_ustr), 0.25f);
  const bool kill_outside = params.extract_input<bool>("Kill Outside"_ustr);
  const float boundary_friction = std::max(params.extract_input<float>("Boundary Friction"_ustr), 0.0f);
  const float boundary_padding = std::max(params.extract_input<float>("Padding"_ustr), 0.0f);

  uint8_t walls = 0;
  if (params.extract_input<bool>("Wall -X"_ustr)) {
    walls |= geometry::MPM_BOUND_X_NEG;
  }
  if (params.extract_input<bool>("Wall +X"_ustr)) {
    walls |= geometry::MPM_BOUND_X_POS;
  }
  if (params.extract_input<bool>("Wall -Y"_ustr)) {
    walls |= geometry::MPM_BOUND_Y_NEG;
  }
  if (params.extract_input<bool>("Wall +Y"_ustr)) {
    walls |= geometry::MPM_BOUND_Y_POS;
  }
  if (params.extract_input<bool>("Wall -Z"_ustr)) {
    walls |= geometry::MPM_BOUND_Z_NEG;
  }
  if (params.extract_input<bool>("Wall +Z"_ustr)) {
    walls |= geometry::MPM_BOUND_Z_POS;
  }

  BundlePtr inner_ptr = Bundle::create();
  Bundle &inner = inner_ptr.ensure_mutable_inplace();
  mpm_world::bundle_set_type(inner, "MpmContainer");
  mpm_world::bundle_set_val<int>(inner, "Bounds Mode", SOCK_INT, bounds_mode);
  mpm_world::bundle_set_val<float3>(inner, "Domain Min", SOCK_VECTOR, domain_min);
  mpm_world::bundle_set_val<float3>(inner, "Domain Max", SOCK_VECTOR, domain_max);
  mpm_world::bundle_set_val<GeometrySet>(inner, "Geometry", SOCK_GEOMETRY, bounds_geo);
  mpm_world::bundle_set_val<float>(inner, "Particle Separation", SOCK_FLOAT, particle_sep);
  mpm_world::bundle_set_val<float>(inner, "Grid Scale", SOCK_FLOAT, grid_scale);
  mpm_world::bundle_set_val<bool>(inner, "Kill Outside", SOCK_BOOLEAN, kill_outside);
  mpm_world::bundle_set_val<int>(inner, "Closed Walls", SOCK_INT, int(walls));
  mpm_world::bundle_set_val<float>(inner, "Boundary Friction", SOCK_FLOAT, boundary_friction);
  mpm_world::bundle_set_val<float>(inner, "Boundary Padding", SOCK_FLOAT, boundary_padding);
  inner.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  mpm_world::bundle_set_nested(outer, mpm_world::key_container, std::move(inner_ptr));
  outer.ensure_owns_direct_data();

  params.set_output("Container"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeMpmContainer"_ustr);
  ntype.ui_name = "MPM Container";
  ntype.ui_description =
      "Define the sparse MPM simulation grid spacing, domain bounds, closed walls, and boundary friction";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_mpm_container_cc
