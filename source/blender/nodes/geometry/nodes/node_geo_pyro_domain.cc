/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_mesh.h"
#include "BKE_mesh.hh"

#include "RNA_enum_types.hh"

#include "GEO_pyro_solver.hh"

#include "node_geo_pyro_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_pyro_domain_cc {

static const EnumPropertyItem bounds_mode_items[] = {
    {0, "BOX", 0, N_("Size & Center"), N_("Define the domain box using Size and Center")},
    {1, "GEOMETRY", 0, N_("Geometry Bounds"), N_("Fit domain bounds tightly to input Geometry")},
    {2, "MIN_MAX", 0, N_("Min / Max"), N_("Define the domain box using explicit Min and Max")},
    {0, nullptr, 0, nullptr, nullptr},
};

static Mesh *create_box_wireframe(const float3 &bmin, const float3 &bmax)
{
  Mesh *mesh = BKE_mesh_new_nomain(8, 12, 0, 0);
  MutableSpan<float3> verts = mesh->vert_positions_for_write();
  verts[0] = float3(bmin.x, bmin.y, bmin.z);
  verts[1] = float3(bmax.x, bmin.y, bmin.z);
  verts[2] = float3(bmax.x, bmax.y, bmin.z);
  verts[3] = float3(bmin.x, bmax.y, bmin.z);
  verts[4] = float3(bmin.x, bmin.y, bmax.z);
  verts[5] = float3(bmax.x, bmin.y, bmax.z);
  verts[6] = float3(bmax.x, bmax.y, bmax.z);
  verts[7] = float3(bmin.x, bmax.y, bmax.z);

  MutableSpan<int2> edges = mesh->edges_for_write();
  edges[0] = int2(0, 1);
  edges[1] = int2(1, 2);
  edges[2] = int2(2, 3);
  edges[3] = int2(3, 0);
  edges[4] = int2(4, 5);
  edges[5] = int2(5, 6);
  edges[6] = int2(6, 7);
  edges[7] = int2(7, 4);
  edges[8] = int2(0, 4);
  edges[9] = int2(1, 5);
  edges[10] = int2(2, 6);
  edges[11] = int2(3, 7);
  return mesh;
}

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();

  b.add_output<decl::Bundle>("Domain"_ustr)
      .description("Domain configuration bundle to join into the Pyro World");
  b.add_output<decl::Geometry>("Bounds"_ustr)
      .description("Wireframe bounding box mesh visualizing the resolved domain bounds");

  b.add_input<decl::Menu>("Bounds Mode"_ustr)
      .static_items(bounds_mode_items)
      .default_value(MenuValue(0))
      .optional_label()
      .description("Method used to determine the 3D simulation domain bounding box");
  b.add_input<decl::Vector>("Size"_ustr)
      .default_value(float3(4.0f, 4.0f, 4.0f))
      .min(0.05f)
      .subtype(PROP_XYZ)
      .description("Dimensions of the domain bounding box in meters")
      .usage_by_menu("Bounds Mode"_ustr, 0);
  b.add_input<decl::Vector>("Center"_ustr)
      .default_value(float3(0.0f, 0.0f, 2.0f))
      .subtype(PROP_XYZ)
      .description("Center position of the domain bounding box in world space")
      .usage_by_menu("Bounds Mode"_ustr, 0);
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::Volume})
      .description("Optional bounds geometry when Bounds Mode is Geometry Bounds")
      .usage_by_menu("Bounds Mode"_ustr, 1);
  b.add_input<decl::Vector>("Min"_ustr)
      .default_value(float3(-2.0f, -2.0f, 0.0f))
      .description("Minimum corner of the domain bounding box in world space")
      .usage_by_menu("Bounds Mode"_ustr, 2);
  b.add_input<decl::Vector>("Max"_ustr)
      .default_value(float3(2.0f, 2.0f, 4.0f))
      .description("Maximum corner of the domain bounding box in world space")
      .usage_by_menu("Bounds Mode"_ustr, 2);
  b.add_input<decl::Float>("Voxel Size"_ustr)
      .default_value(0.05f)
      .min(0.002f)
      .max(2.0f)
      .subtype(PROP_DISTANCE)
      .description("Simulation grid cell size in meters (smaller values increase detail and memory usage)");

  {
    auto &ground = b.add_panel("Ground"_ustr)
                       .default_closed(true)
                       .description("Horizontal ground plane collision settings at Z = Ground Height");
    ground.add_input<decl::Bool>("Ground Collision"_ustr)
        .default_value(true)
        .panel_toggle()
        .description("Treat the floor plane at Ground Height as a solid no-penetration collider");
    ground.add_input<decl::Float>("Ground Height"_ustr)
        .default_value(0.0f)
        .subtype(PROP_DISTANCE)
        .description("World Z elevation of the solid ground collision plane")
        .usage_by_panel_toggle();
  }

  {
    auto &walls = b.add_panel("Boundary Walls"_ustr)
                      .default_closed(true)
                      .description("Closed domain wall boundaries, domain clipping, and sparse tile padding");
    walls.add_input<decl::Bool>("Closed -X"_ustr)
        .default_value(false)
        .description("Treat the -X domain boundary as a solid closed wall");
    walls.add_input<decl::Bool>("Closed +X"_ustr)
        .default_value(false)
        .description("Treat the +X domain boundary as a solid closed wall");
    walls.add_input<decl::Bool>("Closed -Y"_ustr)
        .default_value(false)
        .description("Treat the -Y domain boundary as a solid closed wall");
    walls.add_input<decl::Bool>("Closed +Y"_ustr)
        .default_value(false)
        .description("Treat the +Y domain boundary as a solid closed wall");
    walls.add_input<decl::Bool>("Closed -Z"_ustr)
        .default_value(false)
        .description("Treat the -Z domain boundary as a solid closed wall");
    walls.add_input<decl::Bool>("Closed +Z"_ustr)
        .default_value(false)
        .description("Treat the +Z domain boundary as a solid closed wall");
    walls.add_input<decl::Bool>("Clip to Domain"_ustr)
        .default_value(true)
        .description("Restrict simulation cells and boundaries strictly inside the domain bounding box");
    walls.add_input<decl::Int>("Tile Padding"_ustr)
        .default_value(1)
        .min(0)
        .max(3)
        .description("Number of surrounding 8x8x8 sparse tile layers to keep active around fluid and sources");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const int bounds_mode = params.extract_input<MenuValue>("Bounds Mode"_ustr).value;
  const float3 size = math::max(params.extract_input<float3>("Size"_ustr), float3(0.05f));
  const float3 center = params.extract_input<float3>("Center"_ustr);
  const GeometrySet raw_geo = params.extract_input<GeometrySet>("Geometry"_ustr);
  const float3 min_in = params.extract_input<float3>("Min"_ustr);
  const float3 max_in = params.extract_input<float3>("Max"_ustr);
  const float voxel_size = std::max(params.extract_input<float>("Voxel Size"_ustr), 0.002f);

  const bool ground_col = params.extract_input<bool>("Ground Collision"_ustr);
  const float ground_h = params.extract_input<float>("Ground Height"_ustr);

  int closed_mask = 0;
  if (params.extract_input<bool>("Closed -X"_ustr)) closed_mask |= geometry::PYRO_BOUND_NEG_X;
  if (params.extract_input<bool>("Closed +X"_ustr)) closed_mask |= geometry::PYRO_BOUND_POS_X;
  if (params.extract_input<bool>("Closed -Y"_ustr)) closed_mask |= geometry::PYRO_BOUND_NEG_Y;
  if (params.extract_input<bool>("Closed +Y"_ustr)) closed_mask |= geometry::PYRO_BOUND_POS_Y;
  if (params.extract_input<bool>("Closed -Z"_ustr)) closed_mask |= geometry::PYRO_BOUND_NEG_Z;
  if (params.extract_input<bool>("Closed +Z"_ustr)) closed_mask |= geometry::PYRO_BOUND_POS_Z;
  const bool clip_to_dom = params.extract_input<bool>("Clip to Domain"_ustr);
  const int tile_pad = std::clamp(params.extract_input<int>("Tile Padding"_ustr), 0, 3);

  float3 dmin, dmax;
  if (bounds_mode == 2) {
    dmin = math::min(min_in, max_in);
    dmax = math::max(min_in, max_in);
  }
  else {
    dmin = center - 0.5f * size;
    dmax = center + 0.5f * size;
  }

  GeometrySet geo = pyro_world::realize_geometry_for_pyro(raw_geo);
  pyro_world::PyroDomainData dom;
  dom.present = true;
  dom.bounds_mode = bounds_mode;
  dom.domain_min = dmin;
  dom.domain_max = dmax;
  dom.geometry = geo;
  dom.voxel_size = voxel_size;
  pyro_world::resolve_domain_bounds(dom, dmin, dmax);

  if (params.output_is_required("Domain"_ustr)) {
    BundlePtr inner_ptr = Bundle::create();
    Bundle &inner = inner_ptr.ensure_mutable_inplace();
    pyro_world::bundle_set_type(inner, "PyroDomain");
    pyro_world::bundle_set_val<int>(inner, "Bounds Mode", SOCK_INT, bounds_mode);
    pyro_world::bundle_set_val<float3>(inner, "Domain Min", SOCK_VECTOR, dmin);
    pyro_world::bundle_set_val<float3>(inner, "Domain Max", SOCK_VECTOR, dmax);
    pyro_world::bundle_set_val<GeometrySet>(inner, "Geometry", SOCK_GEOMETRY, geo);
    pyro_world::bundle_set_val<int>(inner, "Closed Walls", SOCK_INT, closed_mask);
    pyro_world::bundle_set_val<float>(inner, "Voxel Size", SOCK_FLOAT, voxel_size);
    pyro_world::bundle_set_val<bool>(inner, "Ground Collision", SOCK_BOOLEAN, ground_col);
    pyro_world::bundle_set_val<float>(inner, "Ground Height", SOCK_FLOAT, ground_h);
    pyro_world::bundle_set_val<bool>(inner, "Clip to Domain", SOCK_BOOLEAN, clip_to_dom);
    pyro_world::bundle_set_val<int>(inner, "Tile Padding", SOCK_INT, tile_pad);
    inner.ensure_owns_direct_data();

    BundlePtr outer_ptr = Bundle::create();
    Bundle &outer = outer_ptr.ensure_mutable_inplace();
    pyro_world::bundle_set_nested(outer, "pyro_domain", std::move(inner_ptr));
    outer.ensure_owns_direct_data();
    params.set_output("Domain"_ustr, std::move(outer_ptr));
  }

  if (params.output_is_required("Bounds"_ustr)) {
    params.set_output("Bounds"_ustr, GeometrySet::from_mesh(create_box_wireframe(dmin, dmax)));
  }
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodePyroDomain"_ustr, GEO_NODE_PYRO_DOMAIN);
  ntype.ui_name = "Pyro Domain";
  ntype.ui_description = "Configure 3D sparse Pyro simulation domain bounds, voxel size, and walls";
  ntype.enum_name_legacy = "PYRO_DOMAIN";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_pyro_domain_cc
