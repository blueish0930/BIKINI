/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_pointcloud.hh"

#include "DNA_pointcloud_types.h"

#include "GEO_flip_surface.hh"

#include "node_geo_flip_common.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_flip_surface_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_output<decl::Geometry>("Mesh"_ustr)
      .description("Reconstructed triangle surface mesh of the fluid particles");

  b.add_input<decl::Geometry>("Points"_ustr)
      .supported_type({GeometryComponent::Type::PointCloud})
      .description("Fluid particle point cloud (e.g. from Extract Physics Geometry or FLIP Extract Fluid)");
  b.add_input<decl::Float>("Voxel Size"_ustr)
      .default_value(0.03f)
      .min(0.002f)
      .max(2.0f)
      .subtype(PROP_DISTANCE)
      .description("Grid voxel size used for liquid surface reconstruction");
  b.add_input<decl::Float>("Particle Radius"_ustr)
      .default_value(0.025f)
      .min(0.001f)
      .max(2.0f)
      .subtype(PROP_DISTANCE)
      .description("Base radius of each fluid particle when rasterizing the liquid surface");

  {
    auto &smooth = b.add_panel("Smoothing"_ustr)
                       .default_closed(true)
                       .description("Surface smoothing and mesh simplification controls");
    smooth.add_input<decl::Int>("Smoothing Iterations"_ustr)
        .default_value(2)
        .min(0)
        .max(10)
        .description("Number of surface smoothing iterations applied to the reconstructed mesh");
    smooth.add_input<decl::Float>("Adaptivity"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .description("Mesh simplification tolerance during surface conversion");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Mesh"_ustr)) {
    params.set_default_remaining_outputs();
    return;
  }

  GeometrySet points_geo = params.extract_input<GeometrySet>("Points"_ustr);
  const float voxel_size = std::max(params.extract_input<float>("Voxel Size"_ustr), 0.002f);
  const float particle_radius = std::max(params.extract_input<float>("Particle Radius"_ustr), 0.001f);
  const int smooth_iters = std::clamp(params.extract_input<int>("Smoothing Iterations"_ustr), 0, 10);
  const float adaptivity = std::clamp(params.extract_input<float>("Adaptivity"_ustr), 0.0f, 1.0f);

  const std::shared_ptr<const geometry::FlipResidentFluidHandle> resident_handle =
      flip_node_common::read_resident_fluid_bundle(points_geo);
  const bool can_use_resident_gpu = (resident_handle != nullptr && adaptivity <= 1.0e-5f);

  if (!can_use_resident_gpu) {
    if (const PointCloud *src_pc = points_geo.get_pointcloud();
        src_pc != nullptr && src_pc->totpoint == 0 && src_pc->runtime != nullptr &&
        src_pc->runtime->gpu_display_source != nullptr)
    {
      const std::shared_ptr<const bke::PointCloudGpuDisplaySource> display_src =
          src_pc->runtime->gpu_display_source;
      if (PointCloud *pc_mut = points_geo.get_pointcloud_for_write()) {
        if (display_src->materialize_into_pointcloud(*pc_mut) && pc_mut->runtime != nullptr) {
          pc_mut->runtime->gpu_display_source.reset();
        }
      }
    }
    else if (points_geo.get_pointcloud() == nullptr) {
      points_geo = flip_node_common::realize_geometry_for_flip(points_geo);
    }
  }

  const PointCloud *pc = points_geo.get_pointcloud();
  if ((pc == nullptr || pc->totpoint <= 0) && !can_use_resident_gpu) {
    params.set_output("Mesh"_ustr, GeometrySet());
    return;
  }

  geometry::FlipSurfaceMeshParams sp;
  sp.resident_handle = resident_handle;
  sp.method = geometry::FlipSurfaceMethod::AveragePosition;
  sp.voxel_scale = 0.75f;
  sp.particle_separation = std::max(0.002f, voxel_size / sp.voxel_scale);
  sp.grid_scale = 2.0f;
  sp.radius_scale = std::clamp((2.0f * particle_radius) / sp.particle_separation, 0.25f, 8.0f);
  sp.influence_radius = 3.0f;
  sp.surface_distance = 1.0f;
  sp.droplet_scale = 0.85f;
  sp.min_voxel_radius = 1.5f;
  sp.union_narrow_band_surface = false;
  sp.enable_filtering = false;
  sp.mean_curvature_iterations = std::max(1, smooth_iters);
  sp.final_smooth_iterations = smooth_iters;
  sp.subtract_collisions = false;
  sp.clip_to_domain = false;
  sp.output_mode = geometry::FlipSurfaceOutputMode::SurfaceMesh;
  sp.iso_value = 0.0f;
  sp.adaptivity = adaptivity;
  sp.transfer_attributes = true;
  sp.attribute_names = "velocity vorticity age viscosity";
  sp.transfer_radius_scale = 2.0f;
  sp.max_samples = 10;
  sp.use_gpu = true;
  sp.smooth_shading = true;
  sp.gpu_surface_smooth = smooth_iters;

  GeometrySet surface_out;
  std::string error;
  if (!geometry::flip_reconstruct_particle_surface(
          sp, points_geo, nullptr, nullptr, surface_out, error, nullptr))
  {
    if (!error.empty()) {
      params.error_message_add(NodeWarningType::Warning, error.c_str());
    }
    params.set_output("Mesh"_ustr, GeometrySet());
    return;
  }

  params.set_output("Mesh"_ustr, std::move(surface_out));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeFlipSurface"_ustr, GEO_NODE_FLIP_SURFACE);
  ntype.ui_name = "FLIP Surface";
  ntype.ui_description = "Reconstruct a polygon surface mesh from fluid particle points";
  ntype.enum_name_legacy = "FLIP_SURFACE";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_surface_cc
