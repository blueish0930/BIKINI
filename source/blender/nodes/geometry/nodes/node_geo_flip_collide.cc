/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>
#include <string>

#include "GEO_flip_solver.hh"
#include "GEO_flip_surface.hh"

#include "node_geo_flip_common.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_flip_collide_cc {

static const EnumPropertyItem motion_mode_items[] = {
    {int(geometry::FlipCollisionMode::Static),
     "STATIC",
     0,
     N_("Static"),
     N_("Stationary collider with zero velocity")},
    {int(geometry::FlipCollisionMode::Animated),
     "ANIMATED",
     0,
     N_("Animated"),
     N_("Moving or deforming collider carrying solid velocity")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem motion_source_items[] = {
    {int(geometry::FlipColliderMotionSource::PreviousGeometry),
     "PREVIOUS_GEOMETRY",
     0,
     N_("Previous Geometry"),
     N_("Compute vertex velocity from Previous Collider divided by Delta Time")},
    {int(geometry::FlipColliderMotionSource::VelocityAttribute),
     "VELOCITY_ATTRIBUTE",
     0,
     N_("Velocity Attribute"),
     N_("Read point-domain velocity attribute from Collider")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Geometry>("Particles"_ustr)
      .description("Upstream FLIP particles/volume stream (Stream 0)");
  b.add_output<decl::Geometry>("Particles"_ustr).align_with_previous();

  b.add_input<decl::Geometry>("Container"_ustr)
      .description("FLIP Container stream (Stream 1)");
  b.add_output<decl::Geometry>("Container"_ustr).align_with_previous();

  b.add_input<decl::Geometry>("Collisions"_ustr)
      .description("Upstream FLIP Collisions stream (Stream 2)");
  b.add_output<decl::Geometry>("Collisions"_ustr).align_with_previous();

  b.add_input<decl::Geometry>("Collider"_ustr)
      .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::Volume})
      .description("Solid mesh or SDF volume collider geometry");
  b.add_input<decl::Geometry>("Previous Collider"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Optional previous-frame mesh matching Collider topology for velocity estimation");

  {
    auto &panel = b.add_panel("Collider"_ustr).default_closed(false);
    panel.add_input<decl::Bool>("Enable"_ustr).default_value(true);
    panel.add_input<decl::Menu>("Motion Mode"_ustr)
        .static_items(motion_mode_items)
        .default_value(MenuValue(geometry::FlipCollisionMode::Animated))
        .optional_label();
    panel.add_input<decl::Menu>("Motion Source"_ustr)
        .static_items(motion_source_items)
        .default_value(MenuValue(geometry::FlipColliderMotionSource::PreviousGeometry))
        .usage_by_menu("Motion Mode"_ustr, int(geometry::FlipCollisionMode::Animated))
        .optional_label();
    panel.add_input<decl::String>("Velocity Attribute"_ustr)
        .default_value("velocity")
        .usage_by_menu("Motion Source"_ustr,
                       int(geometry::FlipColliderMotionSource::VelocityAttribute));
    panel.add_input<decl::Float>("Delta Time"_ustr)
        .default_value(1.0f / 24.0f)
        .min(1.0e-6f)
        .subtype(PROP_TIME_ABSOLUTE)
        .usage_by_menu("Motion Source"_ustr,
                       int(geometry::FlipColliderMotionSource::PreviousGeometry));
    panel.add_input<decl::Float>("Velocity Scale"_ustr).default_value(1.0f);
  }
  {
    auto &panel = b.add_panel("Representation"_ustr).default_closed(true);
    panel.add_input<decl::Bool>("Volume Collide"_ustr)
        .default_value(true)
        .description("Rasterize/merge solid SDF and velocity VDB for variational cut-cell projection");
    panel.add_input<decl::Float>("Voxel Scale"_ustr)
        .default_value(1.0f)
        .min(0.25f)
        .max(4.0f)
        .usage_by_bool("Volume Collide"_ustr, true);
    panel.add_input<decl::Float>("Exterior Band"_ustr)
        .default_value(4.0f)
        .min(1.0f)
        .max(16.0f)
        .usage_by_bool("Volume Collide"_ustr, true);
    panel.add_input<decl::Bool>("Surface Collide"_ustr)
        .default_value(true)
        .description("Include triangulated mesh for exact thin-shell / swept BVH particle contact");
    panel.add_input<decl::Float>("Collider Thickness"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .subtype(PROP_DISTANCE);
  }
  {
    auto &panel = b.add_panel("Surface Interaction"_ustr).default_closed(true);
    panel.add_input<decl::Float>("Friction"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR);
    panel.add_input<decl::Float>("Bounce"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR);
    panel.add_input<decl::Float>("Stick Scale"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR);
    panel.add_input<decl::Bool>("Kill Particles"_ustr).default_value(false);
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  bke::GeometrySet particles_stream = params.extract_input<bke::GeometrySet>("Particles"_ustr);
  bke::GeometrySet container_stream = params.extract_input<bke::GeometrySet>("Container"_ustr);
  bke::GeometrySet collisions_stream = params.extract_input<bke::GeometrySet>("Collisions"_ustr);
  const bke::GeometrySet collider_geo = params.extract_input<bke::GeometrySet>("Collider"_ustr);
  const bke::GeometrySet prev_collider_geo = params.extract_input<bke::GeometrySet>(
      "Previous Collider"_ustr);

  geometry::FlipCollideParams col_params;
  col_params.enable = params.extract_input<bool>("Enable"_ustr);
  col_params.motion_mode = params.extract_input<geometry::FlipCollisionMode>("Motion Mode"_ustr);
  col_params.motion_source = params.extract_input<geometry::FlipColliderMotionSource>(
      "Motion Source"_ustr);
  col_params.velocity_attribute = params.extract_input<std::string>("Velocity Attribute"_ustr);
  col_params.delta_time = std::max(1.0e-6f, params.extract_input<float>("Delta Time"_ustr));
  col_params.velocity_scale = params.extract_input<float>("Velocity Scale"_ustr);

  geometry::FlipContainerDescriptor container_desc;
  if (flip_node_common::read_container_bundle(container_stream, container_desc)) {
    col_params.voxel_size = std::max(1.0e-4f, container_desc.voxel_size());
  }
  else {
    col_params.voxel_size = 0.1f;
  }

  col_params.volume_collide = params.extract_input<bool>("Volume Collide"_ustr);
  col_params.voxel_scale = std::clamp(params.extract_input<float>("Voxel Scale"_ustr), 0.25f, 4.0f);
  col_params.exterior_band = std::clamp(
      params.extract_input<float>("Exterior Band"_ustr), 1.0f, 16.0f);
  col_params.surface_collide = params.extract_input<bool>("Surface Collide"_ustr);
  col_params.thickness = std::max(0.0f, params.extract_input<float>("Collider Thickness"_ustr));

  col_params.friction = std::clamp(params.extract_input<float>("Friction"_ustr), 0.0f, 1.0f);
  col_params.bounce = std::clamp(params.extract_input<float>("Bounce"_ustr), 0.0f, 1.0f);
  col_params.stick = std::clamp(params.extract_input<float>("Stick Scale"_ustr), 0.0f, 1.0f);
  col_params.kill_particles = params.extract_input<bool>("Kill Particles"_ustr);

  if (col_params.enable && !collider_geo.is_empty()) {
    std::string error;
    if (!geometry::flip_append_collider(col_params,
                                        collider_geo,
                                        prev_collider_geo.is_empty() ? nullptr : &prev_collider_geo,
                                        collisions_stream,
                                        error))
    {
      if (!error.empty()) {
        params.error_message_add(NodeWarningType::Warning, error.c_str());
      }
    }
  }

  params.set_output("Particles"_ustr, std::move(particles_stream));
  params.set_output("Container"_ustr, std::move(container_stream));
  params.set_output("Collisions"_ustr, std::move(collisions_stream));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeFlipCollide"_ustr, GEO_NODE_FLIP_COLLIDE);
  ntype.ui_name = "FLIP Collide";
  ntype.ui_description =
      "Rasterize and merge solid volume SDF and surface collider meshes into the FLIP Collisions "
      "stream";
  ntype.enum_name_legacy = "FLIP_COLLIDE";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_collide_cc
