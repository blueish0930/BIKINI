/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>
#include <string>

#include "DNA_pointcloud_types.h"

#include "GEO_flip_solver.hh"
#include "GEO_flip_surface.hh"

#include "node_geo_flip_common.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_flip_source_cc {

static const EnumPropertyItem source_mode_items[] = {
    {int(geometry::FlipSourceMode::Geometry),
     "GEOMETRY",
     0,
     N_("Geometry"),
     N_("Seed initial liquid particles and SDF from Source Geometry")},
    {int(geometry::FlipSourceMode::WaterTank),
     "WATER_TANK",
     0,
     N_("Water Tank"),
     N_("Fill the FLIP Container up to Water Level")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem packing_mode_items[] = {
    {int(geometry::FlipPackingMode::JitteredGrid),
     "JITTERED_GRID",
     0,
     N_("Jittered Grid"),
     N_("Uniform cubic lattice with deterministic jitter")},
    {int(geometry::FlipPackingMode::Tetrahedral),
     "TETRAHEDRAL",
     0,
     N_("Tetrahedral"),
     N_("Close-packed tetrahedral lattice for isotropic spacing")},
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
      .description("FLIP Collisions stream (Stream 2)");
  b.add_output<decl::Geometry>("Collisions"_ustr).align_with_previous();

  b.add_input<decl::Geometry>("Source Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::Volume})
      .description("Closed mesh or SDF volume to seed initial liquid from");

  {
    auto &panel = b.add_panel("Source"_ustr).default_closed(false);
    panel.add_input<decl::Menu>("Source Mode"_ustr)
        .static_items(source_mode_items)
        .default_value(MenuValue(geometry::FlipSourceMode::Geometry))
        .optional_label();
    panel.add_input<decl::Float>("Water Level"_ustr)
        .default_value(1.0f)
        .subtype(PROP_DISTANCE)
        .usage_by_menu("Source Mode"_ustr, int(geometry::FlipSourceMode::WaterTank));
    panel.add_input<decl::Float>("Tank Padding"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .usage_by_menu("Source Mode"_ustr, int(geometry::FlipSourceMode::WaterTank));
    panel.add_input<decl::Float>("Particle Separation"_ustr)
        .default_value(0.05f)
        .min(1.0e-4f)
        .subtype(PROP_DISTANCE)
        .description("Used when Container is unlinked");
    panel.add_input<decl::Bool>("Subtract Collisions"_ustr)
        .default_value(true)
        .description("Carve active Collisions out of initial seeded particles and surface SDF");
  }
  {
    auto &panel = b.add_panel("Sampling & Narrow Band"_ustr).default_closed(true);
    panel.add_input<decl::Menu>("Packing"_ustr)
        .static_items(packing_mode_items)
        .default_value(MenuValue(geometry::FlipPackingMode::JitteredGrid))
        .optional_label();
    panel.add_input<decl::Float>("Jitter"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR);
    panel.add_input<decl::Float>("Oversampling"_ustr).default_value(1.0f).min(0.25f).max(4.0f);
    panel.add_input<decl::Float>("Surface Oversampling"_ustr)
        .default_value(1.5f)
        .min(1.0f)
        .max(4.0f);
    panel.add_input<decl::Float>("Oversampling Band"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(8.0f);
    panel.add_input<decl::Bool>("Narrow Band Shell"_ustr)
        .default_value(true)
        .description(
            "Seed particles only inside the narrow-band shell while storing the full interior in "
            "the surface SDF VDB");
    panel.add_input<decl::Float>("Narrow Band Width"_ustr)
        .default_value(3.0f)
        .min(1.0f)
        .max(16.0f)
        .usage_by_bool("Narrow Band Shell"_ustr, true);
    panel.add_input<decl::Int>("Seed"_ustr).default_value(0);
  }
  {
    auto &panel = b.add_panel("Initial Attributes"_ustr).default_closed(true);
    panel.add_input<decl::Vector>("Velocity"_ustr).default_value(float3(0.0f));
    panel.add_input<decl::Bool>("Override Viscosity"_ustr).default_value(false);
    panel.add_input<decl::Float>("Viscosity"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .usage_by_bool("Override Viscosity"_ustr, true);
    panel.add_input<decl::Bool>("Override Density"_ustr).default_value(false);
    panel.add_input<decl::Float>("Density"_ustr)
        .default_value(1000.0f)
        .min(1.0e-3f)
        .usage_by_bool("Override Density"_ustr, true);
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  bke::GeometrySet particles_stream = params.extract_input<bke::GeometrySet>("Particles"_ustr);
  bke::GeometrySet container_stream = params.extract_input<bke::GeometrySet>("Container"_ustr);
  bke::GeometrySet collisions_stream = params.extract_input<bke::GeometrySet>("Collisions"_ustr);
  const bke::GeometrySet source_geo = params.extract_input<bke::GeometrySet>(
      "Source Geometry"_ustr);

  geometry::FlipContainerDescriptor container_desc;
  const bool has_container = flip_node_common::read_container_bundle(container_stream,
                                                                     container_desc);

  geometry::FlipSourceParams src_params;
  src_params.mode = params.extract_input<geometry::FlipSourceMode>("Source Mode"_ustr);
  src_params.packing = params.extract_input<geometry::FlipPackingMode>("Packing"_ustr);
  src_params.water_level = params.extract_input<float>("Water Level"_ustr);
  src_params.tank_padding = std::max(0.0f, params.extract_input<float>("Tank Padding"_ustr));
  src_params.subtract_collisions = params.extract_input<bool>("Subtract Collisions"_ustr);

  const float fallback_sep = std::max(1.0e-4f,
                                      params.extract_input<float>("Particle Separation"_ustr));
  if (has_container) {
    src_params.particle_separation = std::max(1.0e-4f, container_desc.particle_separation);
    src_params.grid_scale = container_desc.grid_scale;
    src_params.radius_scale = container_desc.radius_scale;
    src_params.domain_min = container_desc.domain_min;
    src_params.domain_max = container_desc.domain_max;
    src_params.closed_bounds_mask = container_desc.closed_bounds_mask;
    src_params.enable_id = container_desc.enable_id;
    src_params.enable_age = container_desc.enable_age;
    src_params.enable_rest = container_desc.enable_rest;
    src_params.dual_rest = container_desc.dual_rest;
  }
  else {
    src_params.particle_separation = fallback_sep;
    src_params.closed_bounds_mask = geometry::FLIP_BOUND_TANK_OPEN_TOP;
  }

  src_params.jitter = std::clamp(params.extract_input<float>("Jitter"_ustr), 0.0f, 1.0f);
  src_params.oversampling = std::clamp(
      params.extract_input<float>("Oversampling"_ustr), 0.25f, 4.0f);
  src_params.surface_oversampling = std::clamp(
      params.extract_input<float>("Surface Oversampling"_ustr), 1.0f, 4.0f);
  src_params.oversampling_band = std::clamp(
      params.extract_input<float>("Oversampling Band"_ustr), 0.0f, 8.0f);
  src_params.narrow_band_shell = params.extract_input<bool>("Narrow Band Shell"_ustr);
  src_params.narrow_band_width = std::clamp(
      params.extract_input<float>("Narrow Band Width"_ustr), 1.0f, 16.0f);
  src_params.seed = uint32_t(params.extract_input<int>("Seed"_ustr));

  src_params.initial_velocity = params.extract_input<float3>("Velocity"_ustr);
  src_params.override_viscosity = params.extract_input<bool>("Override Viscosity"_ustr);
  src_params.viscosity = std::max(0.0f, params.extract_input<float>("Viscosity"_ustr));
  src_params.override_density = params.extract_input<bool>("Override Density"_ustr);
  src_params.density = std::max(1.0e-3f, params.extract_input<float>("Density"_ustr));

  flip_node_common::FlipStateMetadata state;
  flip_node_common::read_state_bundle(particles_stream, state);
  if (const PointCloud *existing_pc = particles_stream.get_pointcloud()) {
    state.next_id = std::max<int64_t>(state.next_id, existing_pc->totpoint);
  }

  const Volume *domain_vol = container_stream.get_volume();
  const Volume *collision_vol = collisions_stream.get_volume();

  bke::GeometrySet out_particles;
  std::string error;
  if (!geometry::flip_build_source_geometry(src_params,
                                            &particles_stream,
                                            source_geo.is_empty() ? nullptr : &source_geo,
                                            domain_vol,
                                            collision_vol,
                                            state.next_id,
                                            out_particles,
                                            error))
  {
    if (!error.empty()) {
      params.error_message_add(NodeWarningType::Warning, error.c_str());
    }
    out_particles = std::move(particles_stream);
  }
  else {
    flip_node_common::write_state_bundle(out_particles, state);
  }

  params.set_output("Particles"_ustr, std::move(out_particles));
  params.set_output("Container"_ustr, std::move(container_stream));
  params.set_output("Collisions"_ustr, std::move(collisions_stream));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeFlipSource"_ustr, GEO_NODE_FLIP_SOURCE);
  ntype.ui_name = "FLIP Source";
  ntype.ui_description =
      "Seed initial FLIP liquid particles and narrow-band surface SDF from geometry or water tank";
  ntype.enum_name_legacy = "FLIP_SOURCE";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_source_cc
