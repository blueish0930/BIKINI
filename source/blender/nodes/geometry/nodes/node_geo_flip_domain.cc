/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_enum_types.hh"

#include "node_geometry_util.hh"
#include "node_geo_flip_world.hh"

namespace blender::nodes::node_geo_flip_domain_cc {

static const EnumPropertyItem domain_bounds_mode_items[] = {
    {0, "BOX", 0, "Box", "Define domain extents using explicit Domain Min / Max coordinates"},
    {1, "GEOMETRY", 0, "From Geometry", "Derive domain extents from the input geometry bounding box"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();

  b.add_output<decl::Bundle>("Domain"_ustr)
      .description("FLIP Domain bundle fragment for Join Bundle and FLIP Solver");

  b.add_input<decl::Menu>("Bounds Mode"_ustr)
      .static_items(domain_bounds_mode_items)
      .default_value(MenuValue(0))
      .description("How the simulation domain bounding box is defined");
  b.add_input<decl::Vector>("Domain Min"_ustr)
      .default_value(float3(-1.0f, -1.0f, 0.0f))
      .usage_by_menu("Bounds Mode"_ustr, 0)
      .description("Minimum corner coordinates of the simulation domain");
  b.add_input<decl::Vector>("Domain Max"_ustr)
      .default_value(float3(1.0f, 1.0f, 2.0f))
      .usage_by_menu("Bounds Mode"_ustr, 0)
      .description("Maximum corner coordinates of the simulation domain");
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .usage_by_menu("Bounds Mode"_ustr, 1)
      .description("Optional domain bounds geometry or custom domain SDF Volume");
  b.add_input<decl::Float>("Particle Separation"_ustr)
      .default_value(0.03f)
      .min(0.001f)
      .max(10.0f)
      .step(0.005f)
      .description("Target fluid particle spacing; grid cell size is Particle Separation * Grid Scale");
  b.add_input<decl::Float>("Grid Scale"_ustr)
      .default_value(2.0f)
      .min(0.5f)
      .max(8.0f)
      .description("Pressure/velocity grid voxel multiplier relative to Particle Separation");
  b.add_input<decl::Bool>("Kill Outside"_ustr)
      .default_value(true)
      .description("Delete particles that leave the domain bounds");

  {
    auto &panel = b.add_panel("Walls"_ustr)
                      .default_closed(true)
                      .description("Configure which faces of the domain box act as closed solid walls");
    panel.add_input<decl::Bool>("Wall -X"_ustr)
        .default_value(true)
        .description("Close the negative X domain boundary as a solid wall");
    panel.add_input<decl::Bool>("Wall +X"_ustr)
        .default_value(true)
        .description("Close the positive X domain boundary as a solid wall");
    panel.add_input<decl::Bool>("Wall -Y"_ustr)
        .default_value(true)
        .description("Close the negative Y domain boundary as a solid wall");
    panel.add_input<decl::Bool>("Wall +Y"_ustr)
        .default_value(true)
        .description("Close the positive Y domain boundary as a solid wall");
    panel.add_input<decl::Bool>("Wall -Z"_ustr)
        .default_value(true)
        .description("Close the negative Z domain boundary (floor) as a solid wall");
    panel.add_input<decl::Bool>("Wall +Z"_ustr)
        .default_value(true)
        .description("Close the positive Z domain boundary (ceiling) as a solid wall");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Domain"_ustr)) {
    params.set_default_remaining_outputs();
    return;
  }

  const int bounds_mode = params.extract_input<MenuValue>("Bounds Mode"_ustr).value;
  const float3 domain_min = params.extract_input<float3>("Domain Min"_ustr);
  const float3 domain_max = params.extract_input<float3>("Domain Max"_ustr);
  GeometrySet domain_geo = params.extract_input<GeometrySet>("Geometry"_ustr);
  const float particle_sep = std::max(params.extract_input<float>("Particle Separation"_ustr), 1.0e-4f);
  const float grid_scale = std::max(params.extract_input<float>("Grid Scale"_ustr), 0.25f);
  const bool kill_outside = params.extract_input<bool>("Kill Outside"_ustr);

  uint8_t walls = 0;
  if (params.extract_input<bool>("Wall -X"_ustr)) {
    walls |= geometry::FLIP_BOUND_X_NEG;
  }
  if (params.extract_input<bool>("Wall +X"_ustr)) {
    walls |= geometry::FLIP_BOUND_X_POS;
  }
  if (params.extract_input<bool>("Wall -Y"_ustr)) {
    walls |= geometry::FLIP_BOUND_Y_NEG;
  }
  if (params.extract_input<bool>("Wall +Y"_ustr)) {
    walls |= geometry::FLIP_BOUND_Y_POS;
  }
  if (params.extract_input<bool>("Wall -Z"_ustr)) {
    walls |= geometry::FLIP_BOUND_Z_NEG;
  }
  if (params.extract_input<bool>("Wall +Z"_ustr)) {
    walls |= geometry::FLIP_BOUND_Z_POS;
  }

  BundlePtr inner_ptr = Bundle::create();
  Bundle &inner = inner_ptr.ensure_mutable_inplace();
  flip_world::bundle_set_type(inner, "FlipDomain");
  flip_world::bundle_set_val<int>(inner, "Bounds Mode", SOCK_INT, bounds_mode);
  flip_world::bundle_set_val<float3>(inner, "Domain Min", SOCK_VECTOR, domain_min);
  flip_world::bundle_set_val<float3>(inner, "Domain Max", SOCK_VECTOR, domain_max);
  flip_world::bundle_set_val<GeometrySet>(inner, "Geometry", SOCK_GEOMETRY, domain_geo);
  flip_world::bundle_set_val<int>(inner, "Closed Walls", SOCK_INT, int(walls));
  flip_world::bundle_set_val<float>(inner, "Particle Separation", SOCK_FLOAT, particle_sep);
  flip_world::bundle_set_val<float>(inner, "Grid Scale", SOCK_FLOAT, grid_scale);
  flip_world::bundle_set_val<bool>(inner, "Kill Outside", SOCK_BOOLEAN, kill_outside);
  inner.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  flip_world::bundle_set_nested(outer, flip_world::key_domain, std::move(inner_ptr));
  outer.ensure_owns_direct_data();

  params.set_output("Domain"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeFlipDomain"_ustr, GEO_NODE_FLIP_DOMAIN);
  ntype.ui_name = "FLIP Domain";
  ntype.ui_description = "Define FLIP simulation domain bounds, resolution, and closed boundary walls";
  ntype.enum_name_legacy = "FLIP_DOMAIN";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_domain_cc
