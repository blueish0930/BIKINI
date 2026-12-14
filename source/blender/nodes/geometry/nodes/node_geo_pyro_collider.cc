/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_enum_types.hh"

#include "node_geo_pyro_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_pyro_collider_cc {

static const EnumPropertyItem motion_mode_items[] = {
    {0, "AUTO", 0, N_("Auto"), N_("Automatically compute collider velocity across frames")},
    {1, "STATIC", 0, N_("Static"), N_("Treat collider as stationary (caches BVH)")},
    {2, "ANIMATED", 0, N_("Animated"), N_("Compute collider velocity every frame")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::Volume})
      .description("Solid collider mesh or SDF volume");
  b.add_input<decl::Bool>("Enable"_ustr).default_value(true);
  b.add_input<decl::Menu>("Motion Mode"_ustr)
      .static_items(motion_mode_items)
      .default_value(MenuValue(0))
      .optional_label();
  b.add_input<decl::Float>("Friction"_ustr).default_value(0.0f).min(0.0f).max(1.0f).subtype(
      PROP_FACTOR);

  {
    auto &adv = b.add_panel("Advanced"_ustr).default_closed(true);
    adv.add_input<decl::Geometry>("Previous Geometry"_ustr)
        .supported_type(GeometryComponent::Type::Mesh);
    adv.add_input<decl::Float>("Solid Offset"_ustr).default_value(0.0f).min(-0.5f).max(0.5f);
    adv.add_input<decl::Bool>("Volume Collide"_ustr).default_value(false);
    adv.add_input<decl::Float>("Voxel Size"_ustr).default_value(0.05f).min(0.001f);
  }

  b.add_output<decl::Bundle>("Collider"_ustr);
  b.add_output<decl::Geometry>("Geometry"_ustr);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet col_geo = pyro_world::realize_geometry_for_pyro(
      params.extract_input<GeometrySet>("Geometry"_ustr));
  const GeometrySet prev_geo = pyro_world::realize_geometry_for_pyro(
      params.extract_input<GeometrySet>("Previous Geometry"_ustr));
  const bool enable = params.extract_input<bool>("Enable"_ustr);
  const int motion_mode = params.extract_input<MenuValue>("Motion Mode"_ustr).value;
  const float friction = std::clamp(params.extract_input<float>("Friction"_ustr), 0.0f, 1.0f);
  const float solid_offset = params.extract_input<float>("Solid Offset"_ustr);
  const bool volume_collide = params.extract_input<bool>("Volume Collide"_ustr);
  const float voxel_size = std::max(params.extract_input<float>("Voxel Size"_ustr), 1.0e-4f);
  const std::string col_key = pyro_world::make_unique_pyro_key(
      pyro_world::prefix_collider, params);

  if (params.output_is_required("Collider"_ustr)) {
    BundlePtr inner_ptr = Bundle::create();
    Bundle &inner = inner_ptr.ensure_mutable_inplace();
    pyro_world::bundle_set_type(inner, "PyroCollider");
    pyro_world::bundle_set_val<std::string>(inner, "Collider Key", SOCK_STRING, col_key);
    pyro_world::bundle_set_val<GeometrySet>(inner, "Geometry", SOCK_GEOMETRY, col_geo);
    pyro_world::bundle_set_val<GeometrySet>(inner, "Previous Geometry", SOCK_GEOMETRY, prev_geo);
    pyro_world::bundle_set_val<bool>(inner, "Enable", SOCK_BOOLEAN, enable);
    pyro_world::bundle_set_val<int>(inner, "Motion Mode", SOCK_INT, motion_mode);
    pyro_world::bundle_set_val<float>(inner, "Friction", SOCK_FLOAT, friction);
    pyro_world::bundle_set_val<float>(inner, "Solid Offset", SOCK_FLOAT, solid_offset);
    pyro_world::bundle_set_val<bool>(inner, "Volume Collide", SOCK_BOOLEAN, volume_collide);
    pyro_world::bundle_set_val<float>(inner, "Voxel Size", SOCK_FLOAT, voxel_size);
    inner.ensure_owns_direct_data();

    BundlePtr outer_ptr = Bundle::create();
    Bundle &outer = outer_ptr.ensure_mutable_inplace();
    pyro_world::bundle_set_nested(outer, col_key, std::move(inner_ptr));
    outer.ensure_owns_direct_data();
    params.set_output("Collider"_ustr, std::move(outer_ptr));
  }

  if (params.output_is_required("Geometry"_ustr)) {
    if (!enable || col_geo.is_empty()) {
      params.set_output("Geometry"_ustr, GeometrySet());
      return;
    }
    params.set_output("Geometry"_ustr, col_geo);
  }
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodePyroCollider"_ustr, GEO_NODE_PYRO_COLLIDER);
  ntype.ui_name = "Pyro Collider";
  ntype.ui_description = "Define solid 3D collision obstacles for the Pyro solver";
  ntype.enum_name_legacy = "PYRO_COLLIDER";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_pyro_collider_cc
