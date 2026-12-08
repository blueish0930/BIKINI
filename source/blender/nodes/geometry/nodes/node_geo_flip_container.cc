/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>
#include <string>

#include "BLI_math_vector.hh"

#include "GEO_flip_solver.hh"
#include "GEO_flip_surface.hh"

#include "node_geo_flip_common.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_flip_container_cc {

static const EnumPropertyItem domain_shape_items[] = {
    {int(geometry::FlipDomainShape::ImplicitBox),
     "BOX",
     0,
     N_("Box"),
     N_("Axis-aligned implicit box domain defined by Center and Size")},
    {int(geometry::FlipDomainShape::CustomGeometry),
     "CUSTOM_GEOMETRY",
     0,
     N_("Custom Geometry"),
     N_("Use a custom closed mesh or SDF volume as the container boundary")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_output<decl::Geometry>("Particles"_ustr)
      .description("Initial empty FLIP particle/volume stream (Stream 0)");
  b.add_output<decl::Geometry>("Container"_ustr)
      .description("FLIP Container hull geometry, optional domain SDF, and metadata bundle (Stream 1)");
  b.add_output<decl::Geometry>("Collisions"_ustr)
      .description("Initial empty FLIP collisions stream (Stream 2)");

  {
    auto &panel = b.add_panel("Resolution"_ustr).default_closed(false);
    panel.add_input<decl::Float>("Particle Separation"_ustr)
        .default_value(0.05f)
        .min(1.0e-4f)
        .max(10.0f)
        .subtype(PROP_DISTANCE)
        .description("Nominal spacing between FLIP particles");
    panel.add_input<decl::Float>("Grid Scale"_ustr)
        .default_value(2.0f)
        .min(1.0f)
        .max(8.0f)
        .description("Simulation grid voxel size multiplier relative to Particle Separation");
    panel.add_input<decl::Float>("Particle Radius Scale"_ustr)
        .default_value(1.2f)
        .min(0.25f)
        .max(4.0f)
        .description("Particle radius multiplier (r = 0.5 * separation * radius_scale)");
  }
  {
    auto &panel = b.add_panel("Domain"_ustr).default_closed(false);
    panel.add_input<decl::Menu>("Domain Shape"_ustr)
        .static_items(domain_shape_items)
        .default_value(MenuValue(geometry::FlipDomainShape::ImplicitBox))
        .optional_label();
    panel.add_input<decl::Vector>("Center"_ustr)
        .default_value(float3(0.0f, 0.0f, 2.0f))
        .subtype(PROP_TRANSLATION)
        .usage_by_menu("Domain Shape"_ustr, int(geometry::FlipDomainShape::ImplicitBox));
    panel.add_input<decl::Vector>("Size"_ustr)
        .default_value(float3(4.0f, 4.0f, 4.0f))
        .min(1.0e-3f)
        .subtype(PROP_XYZ)
        .usage_by_menu("Domain Shape"_ustr, int(geometry::FlipDomainShape::ImplicitBox));
    panel.add_input<decl::Geometry>("Domain Geometry"_ustr)
        .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::Volume})
        .usage_by_menu("Domain Shape"_ustr, int(geometry::FlipDomainShape::CustomGeometry));
    panel.add_input<decl::Bool>("Closed -X"_ustr).default_value(true);
    panel.add_input<decl::Bool>("Closed +X"_ustr).default_value(true);
    panel.add_input<decl::Bool>("Closed -Y"_ustr).default_value(true);
    panel.add_input<decl::Bool>("Closed +Y"_ustr).default_value(true);
    panel.add_input<decl::Bool>("Closed -Z"_ustr).default_value(true);
    panel.add_input<decl::Bool>("Closed +Z"_ustr).default_value(false);
  }
  {
    auto &panel = b.add_panel("Physical Properties"_ustr).default_closed(true);
    panel.add_input<decl::Float>("Density"_ustr)
        .default_value(1000.0f)
        .min(1.0e-3f)
        .description("Reference liquid mass density (kg/m^3)");
    panel.add_input<decl::Bool>("Varying Density"_ustr).default_value(false);
    panel.add_input<decl::Vector>("Gravity"_ustr)
        .default_value(float3(0.0f, 0.0f, -9.80665f))
        .description("Gravitational acceleration (m/s^2)");
    panel.add_input<decl::Float>("Viscosity"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description("Dynamic viscosity mu in Pa*s");
    panel.add_input<decl::Bool>("Varying Viscosity"_ustr).default_value(false);
    panel.add_input<decl::Bool>("Enable Slip"_ustr).default_value(false);
    panel.add_input<decl::Float>("Slip Scale"_ustr)
        .default_value(0.1f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_bool("Enable Slip"_ustr, true);
    panel.add_input<decl::Float>("Surface Tension"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description("Surface tension coefficient sigma (N/m)");
    panel.add_input<decl::Bool>("Curvature Blur"_ustr).default_value(true);
    panel.add_input<decl::Float>("Curvature Blur Radius"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(8.0f)
        .usage_by_bool("Curvature Blur"_ustr, true);
  }
  {
    auto &panel = b.add_panel("Attributes"_ustr).default_closed(true);
    panel.add_input<decl::Bool>("Enable ID"_ustr).default_value(true);
    panel.add_input<decl::Bool>("Enable Age"_ustr).default_value(false);
    panel.add_input<decl::Bool>("Enable Vorticity"_ustr).default_value(true);
    panel.add_input<decl::Bool>("Enable Rest"_ustr).default_value(false);
    panel.add_input<decl::Bool>("Dual Rest"_ustr)
        .default_value(true)
        .usage_by_bool("Enable Rest"_ustr, true);
    panel.add_input<decl::Float>("Rest Frame Delay"_ustr)
        .default_value(50.0f)
        .min(1.0f)
        .usage_by_bool("Enable Rest"_ustr, true);
    panel.add_input<decl::String>("Paired Attributes"_ustr)
        .default_value("")
        .description("Custom point attributes to pair with Narrow-Band grids");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  geometry::FlipContainerDescriptor desc;
  desc.particle_separation = std::max(1.0e-4f,
                                      params.extract_input<float>("Particle Separation"_ustr));
  desc.grid_scale = std::clamp(params.extract_input<float>("Grid Scale"_ustr), 1.0f, 8.0f);
  desc.radius_scale = std::clamp(
      params.extract_input<float>("Particle Radius Scale"_ustr), 0.25f, 4.0f);

  desc.domain_shape = params.extract_input<geometry::FlipDomainShape>("Domain Shape"_ustr);
  const float3 center = params.extract_input<float3>("Center"_ustr);
  const float3 size = math::max(params.extract_input<float3>("Size"_ustr), float3(1.0e-3f));
  const bke::GeometrySet domain_geo = params.extract_input<bke::GeometrySet>(
      "Domain Geometry"_ustr);

  desc.domain_min = center - 0.5f * size;
  desc.domain_max = center + 0.5f * size;

  if (desc.domain_shape == geometry::FlipDomainShape::CustomGeometry && !domain_geo.is_empty()) {
    if (const std::optional<Bounds<float3>> bounds =
            domain_geo.compute_boundbox_without_instances())
    {
      desc.domain_min = bounds->min;
      desc.domain_max = bounds->max;
    }
  }

  uint8_t mask = 0;
  if (params.extract_input<bool>("Closed -X"_ustr)) {
    mask |= geometry::FLIP_BOUND_X_NEG;
  }
  if (params.extract_input<bool>("Closed +X"_ustr)) {
    mask |= geometry::FLIP_BOUND_X_POS;
  }
  if (params.extract_input<bool>("Closed -Y"_ustr)) {
    mask |= geometry::FLIP_BOUND_Y_NEG;
  }
  if (params.extract_input<bool>("Closed +Y"_ustr)) {
    mask |= geometry::FLIP_BOUND_Y_POS;
  }
  if (params.extract_input<bool>("Closed -Z"_ustr)) {
    mask |= geometry::FLIP_BOUND_Z_NEG;
  }
  if (params.extract_input<bool>("Closed +Z"_ustr)) {
    mask |= geometry::FLIP_BOUND_Z_POS;
  }
  desc.closed_bounds_mask = mask;

  desc.density = std::max(1.0e-3f, params.extract_input<float>("Density"_ustr));
  desc.varying_density = params.extract_input<bool>("Varying Density"_ustr);
  desc.gravity = params.extract_input<float3>("Gravity"_ustr);
  desc.viscosity = std::max(0.0f, params.extract_input<float>("Viscosity"_ustr));
  desc.varying_viscosity = params.extract_input<bool>("Varying Viscosity"_ustr);
  desc.enable_slip = params.extract_input<bool>("Enable Slip"_ustr);
  desc.slip_scale = std::clamp(params.extract_input<float>("Slip Scale"_ustr), 0.0f, 1.0f);
  desc.surface_tension = std::max(0.0f, params.extract_input<float>("Surface Tension"_ustr));
  desc.curvature_blur = params.extract_input<bool>("Curvature Blur"_ustr);
  desc.curvature_blur_radius = std::clamp(
      params.extract_input<float>("Curvature Blur Radius"_ustr), 0.0f, 8.0f);

  desc.enable_id = params.extract_input<bool>("Enable ID"_ustr);
  desc.enable_age = params.extract_input<bool>("Enable Age"_ustr);
  desc.enable_vorticity = params.extract_input<bool>("Enable Vorticity"_ustr);
  desc.enable_rest = params.extract_input<bool>("Enable Rest"_ustr);
  desc.dual_rest = params.extract_input<bool>("Dual Rest"_ustr);
  desc.rest_frame_delay = std::max(1.0f, params.extract_input<float>("Rest Frame Delay"_ustr));
  desc.paired_attributes = params.extract_input<std::string>("Paired Attributes"_ustr);

  bke::GeometrySet particles_stream;
  flip_node_common::FlipStateMetadata state;
  flip_node_common::write_state_bundle(particles_stream, state);

  bke::GeometrySet container_stream;
  std::string error;
  const bke::GeometrySet *custom_ptr =
      (desc.domain_shape == geometry::FlipDomainShape::CustomGeometry && !domain_geo.is_empty()) ?
          &domain_geo :
          nullptr;
  if (!geometry::flip_build_container_geometry(desc, custom_ptr, container_stream, error)) {
    if (!error.empty()) {
      params.error_message_add(NodeWarningType::Warning, error.c_str());
    }
  }
  flip_node_common::write_container_bundle(container_stream, desc);

  bke::GeometrySet collisions_stream;

  params.set_output("Particles"_ustr, std::move(particles_stream));
  params.set_output("Container"_ustr, std::move(container_stream));
  params.set_output("Collisions"_ustr, std::move(collisions_stream));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeFlipContainer"_ustr, GEO_NODE_FLIP_CONTAINER);
  ntype.ui_name = "FLIP Container";
  ntype.ui_description =
      "Define the simulation domain, resolution, and physical properties for a SOP FLIP graph";
  ntype.enum_name_legacy = "FLIP_CONTAINER";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_container_cc
