/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>
#include <string>

#include "BKE_lib_id.hh"
#include "BKE_volume.hh"

#include "DNA_volume_types.h"

#include "GEO_flip_solver.hh"
#include "GEO_flip_surface.hh"

#include "node_geo_flip_common.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_flip_boundary_cc {

static const EnumPropertyItem boundary_role_items[] = {
    {int(geometry::FlipBoundaryRole::Source),
     "SOURCE",
     0,
     N_("Source"),
     N_("Emit liquid particles and enforce velocity or pressure conditions")},
    {int(geometry::FlipBoundaryRole::Sink),
     "SINK",
     0,
     N_("Sink"),
     N_("Delete liquid particles and carve the surface SDF inside the boundary region")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem boundary_type_items[] = {
    {int(geometry::FlipBoundaryConditionType::None),
     "NONE",
     0,
     N_("None"),
     N_("Emit liquid only into unsubmerged air regions without forcing velocity or pressure")},
    {int(geometry::FlipBoundaryConditionType::Velocity),
     "VELOCITY",
     0,
     N_("Velocity"),
     N_("Continuously emit liquid and enforce target velocity inside the boundary region")},
    {int(geometry::FlipBoundaryConditionType::Pressure),
     "PRESSURE",
     0,
     N_("Pressure"),
     N_("Apply Dirichlet uniform or hydrostatic pressure inside the boundary region")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem pressure_mode_items[] = {
    {int(geometry::FlipPressureBoundaryMode::Uniform),
     "UNIFORM",
     0,
     N_("Uniform"),
     N_("Apply a constant target pressure in Pascals")},
    {int(geometry::FlipPressureBoundaryMode::Hydrostatic),
     "HYDROSTATIC",
     0,
     N_("Hydrostatic"),
     N_("Apply hydrostatic pressure rho * g * depth below the waterline")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Geometry>("Particles"_ustr)
      .description("Upstream FLIP boundary/particles stream (Stream 0)");
  b.add_output<decl::Geometry>("Particles"_ustr).align_with_previous();

  b.add_input<decl::Geometry>("Container"_ustr)
      .description("FLIP Container stream (Stream 1)");
  b.add_output<decl::Geometry>("Container"_ustr).align_with_previous();

  b.add_input<decl::Geometry>("Collisions"_ustr)
      .description("FLIP Collisions stream (Stream 2)");
  b.add_output<decl::Geometry>("Collisions"_ustr).align_with_previous();

  b.add_input<decl::Geometry>("Boundary Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::Volume})
      .description("Mesh or SDF volume defining the emitter, sink, or pressure boundary");

  {
    auto &panel = b.add_panel("Boundary"_ustr).default_closed(false);
    panel.add_input<decl::Bool>("Enable"_ustr).default_value(true);
    panel.add_input<decl::Menu>("Role"_ustr)
        .static_items(boundary_role_items)
        .default_value(MenuValue(geometry::FlipBoundaryRole::Source))
        .optional_label();
    panel.add_input<decl::Menu>("Boundary Type"_ustr)
        .static_items(boundary_type_items)
        .default_value(MenuValue(geometry::FlipBoundaryConditionType::Velocity))
        .usage_by_menu("Role"_ustr, int(geometry::FlipBoundaryRole::Source))
        .optional_label();
    panel.add_input<decl::Float>("Voxel Size"_ustr)
        .default_value(0.1f)
        .min(1.0e-4f)
        .subtype(PROP_DISTANCE)
        .description("Fallback voxel size if Container is unlinked");
  }
  {
    auto &panel = b.add_panel("Velocity"_ustr).default_closed(false);
    panel.add_input<decl::Vector>("Velocity"_ustr)
        .default_value(float3(0.0f))
        .usage_by_menu("Role"_ustr, int(geometry::FlipBoundaryRole::Source));
    panel.add_input<decl::Bool>("Inherit Geometry Velocity"_ustr)
        .default_value(true)
        .usage_by_menu("Role"_ustr, int(geometry::FlipBoundaryRole::Source));
    panel.add_input<decl::Float>("Geometry Velocity Scale"_ustr)
        .default_value(1.0f)
        .usage_by_bool("Inherit Geometry Velocity"_ustr, true);
    panel.add_input<decl::Float>("Normal Velocity"_ustr)
        .default_value(0.0f)
        .description("Outward speed along grad(SDF) of Boundary Geometry")
        .usage_by_menu("Role"_ustr, int(geometry::FlipBoundaryRole::Source));
  }
  {
    auto &panel = b.add_panel("Pressure"_ustr).default_closed(true);
    panel.add_input<decl::Menu>("Pressure Mode"_ustr)
        .static_items(pressure_mode_items)
        .default_value(MenuValue(geometry::FlipPressureBoundaryMode::Uniform))
        .usage_by_menu("Boundary Type"_ustr, int(geometry::FlipBoundaryConditionType::Pressure))
        .optional_label();
    panel.add_input<decl::Float>("Pressure"_ustr)
        .default_value(1000.0f)
        .description("Target Dirichlet pressure in Pa")
        .usage_by_menu("Pressure Mode"_ustr, int(geometry::FlipPressureBoundaryMode::Uniform));
    panel.add_input<decl::Vector>("Waterline Origin"_ustr)
        .default_value(float3(0.0f))
        .usage_by_menu("Pressure Mode"_ustr, int(geometry::FlipPressureBoundaryMode::Hydrostatic));
    panel.add_input<decl::Float>("Waterline Offset"_ustr)
        .default_value(0.0f)
        .subtype(PROP_DISTANCE)
        .usage_by_menu("Pressure Mode"_ustr, int(geometry::FlipPressureBoundaryMode::Hydrostatic));
    panel.add_input<decl::Float>("Pressure Band"_ustr)
        .default_value(2.0f)
        .min(0.5f)
        .max(8.0f)
        .description("Erosion band in voxels for pressuresurface stability")
        .usage_by_menu("Boundary Type"_ustr, int(geometry::FlipBoundaryConditionType::Pressure));
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  bke::GeometrySet particles_stream = params.extract_input<bke::GeometrySet>("Particles"_ustr);
  bke::GeometrySet container_stream = params.extract_input<bke::GeometrySet>("Container"_ustr);
  bke::GeometrySet collisions_stream = params.extract_input<bke::GeometrySet>("Collisions"_ustr);
  const bke::GeometrySet boundary_geo = params.extract_input<bke::GeometrySet>(
      "Boundary Geometry"_ustr);

  geometry::FlipBoundaryParams bnd_params;
  bnd_params.enable = params.extract_input<bool>("Enable"_ustr);
  bnd_params.role = params.extract_input<geometry::FlipBoundaryRole>("Role"_ustr);
  bnd_params.boundary_type = params.extract_input<geometry::FlipBoundaryConditionType>(
      "Boundary Type"_ustr);

  const float fallback_voxel_size = std::max(1.0e-4f,
                                             params.extract_input<float>("Voxel Size"_ustr));
  geometry::FlipContainerDescriptor container_desc;
  if (flip_node_common::read_container_bundle(container_stream, container_desc)) {
    bnd_params.voxel_size = std::max(1.0e-4f, container_desc.voxel_size());
    bnd_params.density = container_desc.density;
    bnd_params.gravity = container_desc.gravity;
  }
  else {
    bnd_params.voxel_size = fallback_voxel_size;
  }

  bnd_params.velocity = params.extract_input<float3>("Velocity"_ustr);
  bnd_params.inherit_geometry_velocity = params.extract_input<bool>(
      "Inherit Geometry Velocity"_ustr);
  bnd_params.geometry_velocity_scale = params.extract_input<float>("Geometry Velocity Scale"_ustr);
  bnd_params.normal_velocity = params.extract_input<float>("Normal Velocity"_ustr);

  bnd_params.pressure_mode = params.extract_input<geometry::FlipPressureBoundaryMode>(
      "Pressure Mode"_ustr);
  bnd_params.pressure = params.extract_input<float>("Pressure"_ustr);
  bnd_params.waterline_origin = params.extract_input<float3>("Waterline Origin"_ustr);
  bnd_params.waterline_offset = params.extract_input<float>("Waterline Offset"_ustr);
  bnd_params.pressure_band = std::clamp(
      params.extract_input<float>("Pressure Band"_ustr), 0.5f, 8.0f);

  if (bnd_params.enable && !boundary_geo.is_empty()) {
    Volume *vol = particles_stream.get_volume_for_write();
    if (vol == nullptr) {
      vol = BKE_id_new_nomain<Volume>("FLIP Boundary Volume");
      particles_stream.replace_volume(vol);
    }
    std::string error;
    if (!geometry::flip_merge_boundary_volumes(bnd_params, boundary_geo, *vol, error)) {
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
  geo_node_type_base(&ntype, "GeometryNodeFlipBoundary"_ustr, GEO_NODE_FLIP_BOUNDARY);
  ntype.ui_name = "FLIP Boundary";
  ntype.ui_description =
      "Author continuous FLIP source, sink, velocity, or pressure boundary volumes";
  ntype.enum_name_legacy = "FLIP_BOUNDARY";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_boundary_cc
