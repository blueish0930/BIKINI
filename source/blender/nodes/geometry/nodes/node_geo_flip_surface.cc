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

namespace blender::nodes::node_geo_flip_surface_cc {

static const EnumPropertyItem surface_method_items[] = {
    {int(geometry::FlipSurfaceMethod::AveragePosition),
     "AVERAGE_POSITION",
     0,
     N_("Average Position"),
     N_("Zhu-Bridson weighted average particle positions for smooth liquid sheets")},
    {int(geometry::FlipSurfaceMethod::Spherical),
     "SPHERICAL",
     0,
     N_("Spherical"),
     N_("Union of particle spheres rasterized directly into a level set")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem surface_output_mode_items[] = {
    {int(geometry::FlipSurfaceOutputMode::SurfaceMesh),
     "SURFACE_MESH",
     0,
     N_("Surface Mesh"),
     N_("Output polygonized liquid surface mesh")},
    {int(geometry::FlipSurfaceOutputMode::SurfaceVDB),
     "SURFACE_VDB",
     0,
     N_("Surface VDB"),
     N_("Output filtered OpenVDB surface level-set volume")},
    {int(geometry::FlipSurfaceOutputMode::MeshAndVDB),
     "MESH_AND_VDB",
     0,
     N_("Mesh and VDB"),
     N_("Output both polygonized mesh and OpenVDB volume")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Geometry>("Particles"_ustr)
      .supported_type({GeometryComponent::Type::PointCloud, GeometryComponent::Type::Volume})
      .description("FLIP particles and optional narrow-band surface/vel VDBs (Stream 0)");
  b.add_output<decl::Geometry>("Surface"_ustr).align_with_previous();

  b.add_input<decl::Geometry>("Container"_ustr)
      .description("Optional FLIP Container stream (Stream 1)");
  b.add_input<decl::Geometry>("Collisions"_ustr)
      .description("Optional FLIP Collisions stream for CSG subtraction (Stream 2)");

  {
    auto &panel = b.add_panel("Reconstruction"_ustr).default_closed(false);
    panel.add_input<decl::Menu>("Method"_ustr)
        .static_items(surface_method_items)
        .default_value(MenuValue(geometry::FlipSurfaceMethod::AveragePosition))
        .optional_label();
    panel.add_input<decl::Float>("Particle Separation"_ustr)
        .default_value(0.05f)
        .min(1.0e-4f)
        .subtype(PROP_DISTANCE)
        .description("Fallback when Container is unlinked");
    panel.add_input<decl::Float>("Voxel Scale"_ustr)
        .default_value(0.75f)
        .min(0.1f)
        .max(4.0f)
        .description("Mesh SDF voxel size = Particle Separation * Voxel Scale");
    panel.add_input<decl::Float>("Influence Radius"_ustr)
        .default_value(3.0f)
        .min(1.0f)
        .max(8.0f)
        .usage_by_menu("Method"_ustr, int(geometry::FlipSurfaceMethod::AveragePosition));
    panel.add_input<decl::Float>("Surface Distance"_ustr)
        .default_value(1.0f)
        .min(0.25f)
        .max(4.0f)
        .usage_by_menu("Method"_ustr, int(geometry::FlipSurfaceMethod::AveragePosition));
    panel.add_input<decl::Float>("Droplet Scale"_ustr)
        .default_value(0.85f)
        .min(0.1f)
        .max(2.0f)
        .description("Radius multiplier for isolated droplets");
    panel.add_input<decl::Float>("Min Voxel Radius"_ustr)
        .default_value(1.5f)
        .min(0.5f)
        .max(6.0f)
        .usage_by_menu("Method"_ustr, int(geometry::FlipSurfaceMethod::Spherical));
    panel.add_input<decl::Bool>("Union Narrow-Band Surface"_ustr)
        .default_value(true)
        .description("CSG-union eroded simulation surface VDB to fill narrow-band interior");
    panel.add_input<decl::Float>("Surface Erosion"_ustr)
        .default_value(0.8f)
        .min(0.0f)
        .max(4.0f)
        .usage_by_bool("Union Narrow-Band Surface"_ustr, true);
    panel.add_input<decl::Bool>("Preserve Bubbles"_ustr).default_value(false);
  }
  {
    auto &panel = b.add_panel("Filtering"_ustr).default_closed(false);
    panel.add_input<decl::Bool>("Enable Filtering"_ustr).default_value(true);
    panel.add_input<decl::Float>("Dilate"_ustr)
        .default_value(2.0f)
        .min(0.0f)
        .max(8.0f)
        .description("Dilation in mesh SDF voxels")
        .usage_by_bool("Enable Filtering"_ustr, true);
    panel.add_input<decl::Int>("Mean Curvature Iterations"_ustr)
        .default_value(2)
        .min(0)
        .max(32)
        .usage_by_bool("Enable Filtering"_ustr, true);
    panel.add_input<decl::Float>("Erode"_ustr)
        .default_value(2.0f)
        .min(0.0f)
        .max(8.0f)
        .description("Erosion in mesh SDF voxels")
        .usage_by_bool("Enable Filtering"_ustr, true);
    panel.add_input<decl::Int>("Final Smooth Iterations"_ustr)
        .default_value(2)
        .min(0)
        .max(32)
        .description("Mean-value smoothing passes")
        .usage_by_bool("Enable Filtering"_ustr, true);
  }
  {
    auto &panel = b.add_panel("Collisions & Clipping"_ustr).default_closed(true);
    panel.add_input<decl::Bool>("Subtract Collisions"_ustr).default_value(true);
    panel.add_input<decl::Float>("Collision Offset"_ustr)
        .default_value(0.001f)
        .subtype(PROP_DISTANCE)
        .usage_by_bool("Subtract Collisions"_ustr, true);
    panel.add_input<decl::Bool>("Clip to Domain"_ustr).default_value(false);
    panel.add_input<decl::Bool>("Clip to Bounding Box"_ustr).default_value(false);
    panel.add_input<decl::Vector>("BBox Min"_ustr)
        .default_value(float3(-10.0f))
        .usage_by_bool("Clip to Bounding Box"_ustr, true);
    panel.add_input<decl::Vector>("BBox Max"_ustr)
        .default_value(float3(10.0f))
        .usage_by_bool("Clip to Bounding Box"_ustr, true);
  }
  {
    auto &panel = b.add_panel("Conversion & Attributes"_ustr).default_closed(true);
    panel.add_input<decl::Menu>("Output Mode"_ustr)
        .static_items(surface_output_mode_items)
        .default_value(MenuValue(geometry::FlipSurfaceOutputMode::SurfaceMesh))
        .optional_label();
    panel.add_input<decl::Float>("Iso Value"_ustr).default_value(0.0f);
    panel.add_input<decl::Float>("Adaptivity"_ustr)
        .default_value(0.005f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR);
    panel.add_input<decl::Bool>("Transfer Attributes"_ustr).default_value(true);
    panel.add_input<decl::String>("Attributes"_ustr)
        .default_value("velocity vorticity age viscosity rest rest2")
        .usage_by_bool("Transfer Attributes"_ustr, true);
    panel.add_input<decl::Float>("Transfer Radius Scale"_ustr)
        .default_value(2.0f)
        .min(0.5f)
        .max(8.0f)
        .description("Search radius = scale * Particle Separation")
        .usage_by_bool("Transfer Attributes"_ustr, true);
    panel.add_input<decl::Int>("Max Samples"_ustr)
        .default_value(10)
        .min(1)
        .max(64)
        .usage_by_bool("Transfer Attributes"_ustr, true);
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const bke::GeometrySet fluid_input = params.extract_input<bke::GeometrySet>("Particles"_ustr);
  const bke::GeometrySet container_stream = params.extract_input<bke::GeometrySet>(
      "Container"_ustr);
  const bke::GeometrySet collisions_stream = params.extract_input<bke::GeometrySet>(
      "Collisions"_ustr);

  geometry::FlipSurfaceMeshParams surf_params;
  surf_params.method = params.extract_input<geometry::FlipSurfaceMethod>("Method"_ustr);

  const float fallback_sep = std::max(1.0e-4f,
                                      params.extract_input<float>("Particle Separation"_ustr));
  geometry::FlipContainerDescriptor container_desc;
  if (flip_node_common::read_container_bundle(container_stream, container_desc)) {
    surf_params.particle_separation = std::max(1.0e-4f, container_desc.particle_separation);
    surf_params.grid_scale = container_desc.grid_scale;
    surf_params.radius_scale = container_desc.radius_scale;
    surf_params.implicit_box_domain = (container_desc.domain_shape ==
                                       geometry::FlipDomainShape::ImplicitBox);
    surf_params.domain_min = container_desc.domain_min;
    surf_params.domain_max = container_desc.domain_max;
  }
  else {
    surf_params.particle_separation = fallback_sep;
  }

  surf_params.voxel_scale = std::clamp(
      params.extract_input<float>("Voxel Scale"_ustr), 0.1f, 4.0f);
  surf_params.influence_radius = std::clamp(
      params.extract_input<float>("Influence Radius"_ustr), 1.0f, 8.0f);
  surf_params.surface_distance = std::clamp(
      params.extract_input<float>("Surface Distance"_ustr), 0.25f, 4.0f);
  surf_params.droplet_scale = std::clamp(
      params.extract_input<float>("Droplet Scale"_ustr), 0.1f, 2.0f);
  surf_params.min_voxel_radius = std::clamp(
      params.extract_input<float>("Min Voxel Radius"_ustr), 0.5f, 6.0f);
  surf_params.union_narrow_band_surface = params.extract_input<bool>(
      "Union Narrow-Band Surface"_ustr);
  surf_params.surface_erosion = std::clamp(
      params.extract_input<float>("Surface Erosion"_ustr), 0.0f, 4.0f);
  surf_params.preserve_bubbles = params.extract_input<bool>("Preserve Bubbles"_ustr);

  surf_params.enable_filtering = params.extract_input<bool>("Enable Filtering"_ustr);
  surf_params.dilate = std::clamp(params.extract_input<float>("Dilate"_ustr), 0.0f, 8.0f);
  surf_params.mean_curvature_iterations = std::clamp(
      params.extract_input<int>("Mean Curvature Iterations"_ustr), 0, 32);
  surf_params.erode = std::clamp(params.extract_input<float>("Erode"_ustr), 0.0f, 8.0f);
  surf_params.final_smooth_iterations = std::clamp(
      params.extract_input<int>("Final Smooth Iterations"_ustr), 0, 32);

  surf_params.subtract_collisions = params.extract_input<bool>("Subtract Collisions"_ustr);
  surf_params.collision_offset = params.extract_input<float>("Collision Offset"_ustr);
  surf_params.clip_to_domain = params.extract_input<bool>("Clip to Domain"_ustr);
  surf_params.clip_to_bbox = params.extract_input<bool>("Clip to Bounding Box"_ustr);
  surf_params.bbox_min = params.extract_input<float3>("BBox Min"_ustr);
  surf_params.bbox_max = params.extract_input<float3>("BBox Max"_ustr);

  surf_params.output_mode = params.extract_input<geometry::FlipSurfaceOutputMode>(
      "Output Mode"_ustr);
  surf_params.iso_value = params.extract_input<float>("Iso Value"_ustr);
  surf_params.adaptivity = std::clamp(params.extract_input<float>("Adaptivity"_ustr), 0.0f, 1.0f);
  surf_params.transfer_attributes = params.extract_input<bool>("Transfer Attributes"_ustr);
  surf_params.attribute_names = params.extract_input<std::string>("Attributes"_ustr);
  surf_params.transfer_radius_scale = std::clamp(
      params.extract_input<float>("Transfer Radius Scale"_ustr), 0.5f, 8.0f);
  surf_params.max_samples = std::clamp(params.extract_input<int>("Max Samples"_ustr), 1, 64);

  bke::GeometrySet surface_output;
  std::string error;
  if (!geometry::flip_reconstruct_particle_surface(surf_params,
                                                   fluid_input,
                                                   container_stream.get_volume(),
                                                   collisions_stream.get_volume(),
                                                   surface_output,
                                                   error))
  {
    if (!error.empty()) {
      params.error_message_add(NodeWarningType::Warning, error.c_str());
    }
  }

  params.set_output("Surface"_ustr, std::move(surface_output));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeFlipSurface"_ustr, GEO_NODE_FLIP_SURFACE);
  ntype.ui_name = "Particle Fluid Surface";
  ntype.ui_description =
      "Reconstruct a smoothed liquid surface mesh or OpenVDB level set from FLIP particles and "
      "narrow-band volumes";
  ntype.enum_name_legacy = "FLIP_SURFACE";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_surface_cc
