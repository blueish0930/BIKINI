/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "DNA_node_types.h"
#include "DNA_object_types.h"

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
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_output<decl::Bundle>("Collider"_ustr)
      .description("Collider configuration bundle to join into the Pyro World");
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::Volume})
      .description("Solid collider mesh or SDF volume");
  b.add_output<decl::Geometry>("Geometry"_ustr)
      .align_with_previous()
      .description("Realized collider geometry (empty when disabled)");
  b.add_input<decl::Bool>("Enable"_ustr)
      .default_value(true)
      .description("Enable this collider in the simulation");
  b.add_input<decl::Menu>("Motion Mode"_ustr)
      .static_items(motion_mode_items)
      .default_value(MenuValue(0))
      .optional_label()
      .description("How collider surface velocity is computed across frames")
      .usage_by_bool("Enable"_ustr, true);
  b.add_input<decl::Float>("Friction"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Tangential surface friction applied to gas moving along the collider")
      .usage_by_bool("Enable"_ustr, true);

  {
    auto &vol = b.add_panel("Volume Collide"_ustr)
                    .default_closed(true)
                    .description("Optional OpenVDB volume SDF collision sampling");
    vol.add_input<decl::Bool>("Volume Collide"_ustr)
        .default_value(false)
        .panel_toggle()
        .description("Use volume SDF collision sampling for this collider");
    vol.add_input<decl::Float>("Voxel Size"_ustr)
        .default_value(0.05f)
        .min(0.001f)
        .description("Target voxel size used for volume collision sampling")
        .usage_by_panel_toggle();
  }

  {
    auto &adv = b.add_panel("Advanced"_ustr)
                    .default_closed(true)
                    .description("Explicit previous-frame mesh override and collision surface offset");
    adv.add_input<decl::Geometry>("Previous Geometry"_ustr)
        .supported_type(GeometryComponent::Type::Mesh)
        .description("Previous-frame mesh used to compute vertex velocity in Animated mode")
        .usage_by_menu("Motion Mode"_ustr, 2);
    adv.add_input<decl::Float>("Solid Offset"_ustr)
        .default_value(0.0f)
        .min(-0.5f)
        .max(0.5f)
        .description("Offset the collision SDF surface outward (positive) or inward (negative) in meters")
        .usage_by_bool("Enable"_ustr, true);
  }
}

static void find_upstream_object_info(const bNode &node,
                                      std::string &r_obj_name,
                                      bool &r_relative)
{
  const bNodeSocket *cur = node.input_by_identifier("Geometry"_ustr);
  for (int depth = 0; cur != nullptr && depth < 8; ++depth) {
    if (!cur->is_directly_linked()) {
      return;
    }
    const bNodeLink *link = cur->directly_linked_links().first();
    if (!link || !link->fromnode) {
      return;
    }
    const bNode *from = link->fromnode;
    if (from->is_reroute()) {
      cur = &from->input_socket(0);
      continue;
    }
    if (from->type_legacy == GEO_NODE_OBJECT_INFO) {
      const auto *storage = static_cast<const NodeGeometryObjectInfo *>(from->storage);
      r_relative = (storage != nullptr &&
                    storage->transform_space == GEO_NODE_TRANSFORM_SPACE_RELATIVE);
      if (const bNodeSocket *obj_sock = from->input_by_identifier("Object"_ustr)) {
        if (const auto *val = static_cast<const bNodeSocketValueObject *>(obj_sock->default_value))
        {
          if (val->value != nullptr) {
            r_obj_name = std::string(val->value->id.name + 2);
          }
        }
      }
      return;
    }
    return;
  }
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
  std::string source_obj_name;
  bool source_transform_relative = true;
  find_upstream_object_info(params.node(), source_obj_name, source_transform_relative);

  if (params.output_is_required("Collider"_ustr)) {
    BundlePtr inner_ptr = Bundle::create();
    Bundle &inner = inner_ptr.ensure_mutable_inplace();
    pyro_world::bundle_set_type(inner, "PyroCollider");
    pyro_world::bundle_set_val<std::string>(inner, "Collider Key", SOCK_STRING, col_key);
    pyro_world::bundle_set_val<std::string>(
        inner, "Source Object Name", SOCK_STRING, source_obj_name);
    pyro_world::bundle_set_val<bool>(
        inner, "Source Transform Relative", SOCK_BOOLEAN, source_transform_relative);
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
