/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_enum_types.hh"

#include "GEO_flip_surface.hh"

#include "node_geometry_util.hh"
#include "node_geo_flip_common.hh"
#include "node_geo_flip_world.hh"

namespace blender::nodes::node_geo_flip_collide_cc {

static const EnumPropertyItem flip_collide_motion_items[] = {
    {0, "AUTO", 0, "Auto", "Automatically compute collider velocity across frames when mesh moves"},
    {1, "STATIC", 0, "Static", "Treat collider as stationary (caches GPU BVH across frames)"},
    {2, "ANIMATED", 0, "Animated", "Compute collider velocity every frame from motion/attributes"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_output<decl::Bundle>("Collider"_ustr)
      .description("FLIP Collider bundle fragment for Join Bundle and FLIP Solver");
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::Volume})
      .description("Collider mesh or SDF volume");
  b.add_output<decl::Geometry>("Geometry"_ustr)
      .align_with_previous()
      .description("Collider geometry tagged with collision attributes or rasterized to SDF volume");
  b.add_input<decl::Bool>("Enable"_ustr)
      .default_value(true)
      .description("Enable collision handling for this collider");
  b.add_input<decl::Menu>("Motion Mode"_ustr)
      .static_items(flip_collide_motion_items)
      .default_value(MenuValue(0))
      .optional_label()
      .usage_by_bool("Enable"_ustr, true)
      .description("How collider motion and surface velocity are determined");
  b.add_input<decl::Float>("Friction"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(10.0f)
      .usage_by_bool("Enable"_ustr, true)
      .description("Tangential velocity damping applied when particles contact the collider");

  {
    auto &resp = b.add_panel("Surface Response"_ustr)
                     .default_closed(true)
                     .description("Bounce restitution, surface adhesion, and particle culling on contact");
    resp.add_input<decl::Float>("Bounce"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(2.0f)
        .usage_by_bool("Enable"_ustr, true)
        .description("Normal restitution coefficient for particle collisions");
    resp.add_input<decl::Float>("Stick"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_bool("Enable"_ustr, true)
        .description("Adhesion factor pulling nearby particles toward the collider surface");
    resp.add_input<decl::Bool>("Kill Particles"_ustr)
        .default_value(false)
        .usage_by_bool("Enable"_ustr, true)
        .description("Delete liquid particles that enter or collide with this geometry");
  }

  {
    auto &vol = b.add_panel("Volume Collide"_ustr)
                    .default_closed(true)
                    .description("Optional SDF volume rasterization for collider meshes");
    vol.add_input<decl::Bool>("Volume Collide"_ustr)
        .default_value(false)
        .panel_toggle()
        .description("Rasterize the mesh into a collision SDF volume in addition to surface collision");
    vol.add_input<decl::Float>("Voxel Size"_ustr)
        .default_value(0.05f)
        .min(0.001f)
        .usage_by_panel_toggle()
        .description("Voxel size used when Volume Collide rasterizes the collider mesh");
  }

  {
    auto &panel = b.add_panel("Advanced"_ustr)
                      .default_closed(true)
                      .description("Explicit previous-frame mesh override and collision surface offset");
    panel.add_input<decl::Geometry>("Previous Geometry"_ustr)
        .supported_type(GeometryComponent::Type::Mesh)
        .usage_by_menu("Motion Mode"_ustr, 2)
        .description("Previous-frame collider mesh used to compute surface velocity in Animated mode");
    panel.add_input<decl::Float>("Solid Offset"_ustr)
        .default_value(0.0f)
        .min(-0.5f)
        .max(0.5f)
        .usage_by_bool("Enable"_ustr, true)
        .description("Surface thickness offset applied to the collider");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet raw_col = params.extract_input<GeometrySet>("Geometry"_ustr);
  const GeometrySet raw_prev = params.extract_input<GeometrySet>("Previous Geometry"_ustr);
  const bool enable = params.extract_input<bool>("Enable"_ustr);
  const int motion_mode = params.extract_input<MenuValue>("Motion Mode"_ustr).value;
  const float friction = std::max(params.extract_input<float>("Friction"_ustr), 0.0f);
  const float bounce = std::max(params.extract_input<float>("Bounce"_ustr), 0.0f);
  const float stick = std::clamp(params.extract_input<float>("Stick"_ustr), 0.0f, 1.0f);
  const bool kill_particles = params.extract_input<bool>("Kill Particles"_ustr);
  const float solid_offset = params.extract_input<float>("Solid Offset"_ustr);
  const bool volume_collide = params.extract_input<bool>("Volume Collide"_ustr);
  const float voxel_size = std::max(params.extract_input<float>("Voxel Size"_ustr), 1.0e-4f);

  const GeometrySet col_geo = flip_node_common::realize_geometry_for_flip(raw_col);
  const GeometrySet prev_geo = flip_node_common::realize_geometry_for_flip(raw_prev);
  const std::string collider_key = flip_world::make_unique_flip_key(
      flip_world::prefix_collider, params);

  if (params.output_is_required("Collider"_ustr)) {
    BundlePtr inner_ptr = Bundle::create();
    Bundle &inner = inner_ptr.ensure_mutable_inplace();
    flip_world::bundle_set_type(inner, "FlipCollider");
    flip_world::bundle_set_val<std::string>(inner, "Collider Key", SOCK_STRING, collider_key);
    flip_world::bundle_set_val<GeometrySet>(inner, "Geometry", SOCK_GEOMETRY, col_geo);
    flip_world::bundle_set_val<GeometrySet>(inner, "Previous Geometry", SOCK_GEOMETRY, prev_geo);
    flip_world::bundle_set_val<bool>(inner, "Enable", SOCK_BOOLEAN, enable);
    flip_world::bundle_set_val<int>(inner, "Motion Mode", SOCK_INT, motion_mode);
    flip_world::bundle_set_val<float>(inner, "Friction", SOCK_FLOAT, friction);
    flip_world::bundle_set_val<float>(inner, "Bounce", SOCK_FLOAT, bounce);
    flip_world::bundle_set_val<float>(inner, "Stick", SOCK_FLOAT, stick);
    flip_world::bundle_set_val<bool>(inner, "Kill Particles", SOCK_BOOLEAN, kill_particles);
    flip_world::bundle_set_val<float>(inner, "Solid Offset", SOCK_FLOAT, solid_offset);
    flip_world::bundle_set_val<bool>(inner, "Volume Collide", SOCK_BOOLEAN, volume_collide);
    flip_world::bundle_set_val<float>(inner, "Voxel Size", SOCK_FLOAT, voxel_size);
    inner.ensure_owns_direct_data();

    BundlePtr outer_ptr = Bundle::create();
    Bundle &outer = outer_ptr.ensure_mutable_inplace();
    flip_world::bundle_set_nested(outer, collider_key, std::move(inner_ptr));
    outer.ensure_owns_direct_data();
    params.set_output("Collider"_ustr, std::move(outer_ptr));
  }

  if (params.output_is_required("Geometry"_ustr)) {
    if (!enable || col_geo.is_empty()) {
      params.set_output("Geometry"_ustr, GeometrySet());
      return;
    }
    geometry::FlipCollideParams cp;
    cp.enable = true;
    cp.motion_mode = (motion_mode == 1) ? geometry::FlipCollisionMode::Static :
                                          geometry::FlipCollisionMode::Animated;
    cp.motion_source = geometry::FlipColliderMotionSource::PreviousGeometry;
    cp.volume_collide = volume_collide;
    cp.voxel_size = voxel_size;
    cp.surface_collide = true;
    cp.thickness = solid_offset;
    cp.friction = friction;
    cp.bounce = bounce;
    cp.stick = stick;
    cp.kill_particles = kill_particles;
    cp.collider_id = int(params.node().identifier);

    GeometrySet out;
    std::string err;
    if (!geometry::flip_append_collider(
            cp, col_geo, prev_geo.is_empty() ? nullptr : &prev_geo, out, err))
    {
      if (!err.empty()) {
        params.error_message_add(NodeWarningType::Warning, err.c_str());
      }
      params.set_output("Geometry"_ustr, GeometrySet());
    }
    else {
      params.set_output("Geometry"_ustr, std::move(out));
    }
  }
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeFlipCollide"_ustr, GEO_NODE_FLIP_COLLIDE);
  ntype.ui_name = "FLIP Collider";
  ntype.ui_description =
      "Configure solid collision geometry, surface friction, bounce, stickiness, and motion mode";
  ntype.enum_name_legacy = "FLIP_COLLIDE";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_collide_cc
