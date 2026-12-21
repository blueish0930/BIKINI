/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"
#include "BKE_volume.hh"

#include "DNA_pointcloud_types.h"
#include "DNA_volume_types.h"

#include "GEO_flip_surface.hh"
#include "GEO_join_geometries.hh"

#include "NOD_geometry_nodes_flip_bundles.hh"

#include "RNA_enum_types.hh"

#include "node_geo_flip_common.hh"
#include "node_geo_flip_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_flip_surface_cc {

static const EnumPropertyItem surface_method_items[] = {
    {int(geometry::FlipSurfaceMethod::AveragePosition),
     "AVERAGE_POSITION",
     0,
     "Average Position",
     "Weighted average position smoothing (smooth fluid sheets and droplets)"},
    {int(geometry::FlipSurfaceMethod::Spherical),
     "SPHERICAL",
     0,
     "Particle Spheres",
     "Union of particle spheres (sharpest droplets and spray)"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem surface_output_mode_items[] = {
    {int(geometry::FlipSurfaceOutputMode::SurfaceMesh),
     "MESH",
     0,
     "Surface Mesh",
     "Extract a smooth watertight polygon mesh surface"},
    {int(geometry::FlipSurfaceOutputMode::SurfaceVDB),
     "VDB",
     0,
     "Surface VDB",
     "Output a sparse OpenVDB level-set volume"},
    {int(geometry::FlipSurfaceOutputMode::MeshAndVDB),
     "BOTH",
     0,
     "Mesh & Surface VDB",
     "Output both polygon mesh and OpenVDB level-set volume"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();

  b.add_output<decl::Geometry>("Surface"_ustr)
      .description("Reconstructed liquid surface mesh and/or OpenVDB level-set volume");

  b.add_input<decl::Bundle>("World"_ustr)
      .bundle_type(flip_bundles::flip_world_bundle_type())
      .description("FLIP World bundle providing fluid particles, domain, and colliders");
  b.add_input<decl::Menu>("Method"_ustr)
      .static_items(surface_method_items)
      .default_value(MenuValue(int(geometry::FlipSurfaceMethod::AveragePosition)))
      .optional_label()
      .description("Algorithm used to convert fluid particles into a signed distance field");
  b.add_input<decl::Float>("Voxel Scale"_ustr)
      .default_value(0.75f)
      .min(0.2f)
      .max(4.0f)
      .description("Surface grid voxel size relative to Particle Separation (smaller = sharper)");
  b.add_input<decl::Float>("Radius Scale"_ustr)
      .default_value(1.2f)
      .min(0.25f)
      .max(4.0f)
      .description("Particle kernel radius multiplier");
  b.add_input<decl::Bool>("Smooth Shading"_ustr)
      .default_value(true)
      .description("Enable smooth shading on the reconstructed surface mesh faces");

  {
    auto &filt = b.add_panel("Filtering"_ustr)
                     .default_closed(true)
                     .description("Morphological surface filtering, smoothing iterations, and mesh adaptivity");
    filt.add_input<decl::Bool>("Filtering"_ustr)
        .default_value(false)
        .panel_toggle()
        .description("Apply CPU OpenVDB morphological dilate/smooth/erode filtering");
    filt.add_input<decl::Int>("Smooth Iterations"_ustr)
        .default_value(1)
        .min(0)
        .max(16)
        .usage_by_panel_toggle()
        .description("Number of surface smoothing iterations applied to the reconstructed surface");
    filt.add_input<decl::Float>("Adaptivity"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .description("Mesh simplification tolerance during OpenVDB Volume-to-Mesh conversion");
  }

  {
    auto &col = b.add_panel("Colliders"_ustr)
                    .default_closed(true)
                    .description("Trim liquid surface penetration against solid colliders");
    col.add_input<decl::Bool>("Subtract Colliders"_ustr)
        .default_value(true)
        .panel_toggle()
        .description("Trim liquid surface penetration against solid colliders");
    col.add_input<decl::Float>("Collision Offset"_ustr)
        .default_value(0.0f)
        .min(-0.5f)
        .max(0.5f)
        .usage_by_panel_toggle()
        .description("Distance offset expanding the subtracted collider SDF to prevent surface Z-fighting");
    col.add_input<decl::Geometry>("Colliders"_ustr)
        .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::Volume})
        .usage_by_panel_toggle()
        .description("Optional direct collider override for subtraction (if empty, read from World)");
  }

  {
    auto &attr = b.add_panel("Attributes"_ustr)
                     .default_closed(true)
                     .description("Interpolate particle attributes onto the reconstructed surface mesh");
    attr.add_input<decl::Bool>("Transfer Attributes"_ustr)
        .default_value(true)
        .panel_toggle()
        .description("Interpolate particle attributes onto the reconstructed surface mesh vertices");
    attr.add_input<decl::String>("Attributes"_ustr)
        .default_value("velocity vorticity age viscosity")
        .usage_by_panel_toggle()
        .description("Space-separated list of particle attribute names to transfer onto the surface");
  }

  {
    auto &panel = b.add_panel("Overrides & Output"_ustr)
                      .default_closed(true)
                      .description("Direct particle override, resolution overrides, domain clipping, and output format");
    panel.add_input<decl::Geometry>("Particles"_ustr)
        .supported_type({GeometryComponent::Type::PointCloud, GeometryComponent::Type::Volume})
        .description("Optional direct particle override (if empty, read from World)");
    panel.add_input<decl::Float>("Particle Separation"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(10.0f)
        .step(0.005f)
        .description("0 = inherit Particle Separation from World Domain or estimate from particles");
    panel.add_input<decl::Float>("Grid Scale"_ustr)
        .default_value(2.0f)
        .min(0.5f)
        .max(8.0f)
        .description("Simulation grid cell multiplier used when estimating narrow-band surface scale");
    panel.add_input<decl::Menu>("Output Mode"_ustr)
        .static_items(surface_output_mode_items)
        .default_value(MenuValue(int(geometry::FlipSurfaceOutputMode::SurfaceMesh)))
        .description("Whether to output a polygon mesh, an OpenVDB level-set volume, or both");
    panel.add_input<decl::Bool>("Clip to Domain"_ustr)
        .default_value(false)
        .description("Clip the reconstructed surface to the simulation domain boundaries");
    panel.add_input<decl::Bool>("Union Narrow Band"_ustr)
        .default_value(false)
        .description("Combine the solver narrow-band surface volume with particle reconstruction");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Surface"_ustr)) {
    params.set_default_remaining_outputs();
    return;
  }

  BundlePtr world = params.extract_input<BundlePtr>("World"_ustr);
  GeometrySet direct_particles = params.extract_input<GeometrySet>("Particles"_ustr);
  GeometrySet direct_colliders = params.extract_input<GeometrySet>("Colliders"_ustr);

  const int method_val = params.extract_input<MenuValue>("Method"_ustr).value;
  const float voxel_scale = std::clamp(params.extract_input<float>("Voxel Scale"_ustr), 0.1f, 4.0f);
  const float radius_scale = std::clamp(params.extract_input<float>("Radius Scale"_ustr), 0.2f, 4.0f);
  const bool smooth_shading = params.extract_input<bool>("Smooth Shading"_ustr);
  const bool filtering = params.extract_input<bool>("Filtering"_ustr);
  const bool subtract_colliders = params.extract_input<bool>("Subtract Colliders"_ustr);
  const bool use_gpu = true;

  const float sep_input = std::max(params.extract_input<float>("Particle Separation"_ustr), 0.0f);
  const float grid_scale_in = std::max(params.extract_input<float>("Grid Scale"_ustr), 0.5f);
  const int out_mode_val = params.extract_input<MenuValue>("Output Mode"_ustr).value;
  const int smooth_iters = std::clamp(params.extract_input<int>("Smooth Iterations"_ustr), 0, 16);
  const float adaptivity = std::clamp(params.extract_input<float>("Adaptivity"_ustr), 0.0f, 1.0f);
  const float col_offset = params.extract_input<float>("Collision Offset"_ustr);
  const bool clip_domain = params.extract_input<bool>("Clip to Domain"_ustr);
  const bool union_nb = params.extract_input<bool>("Union Narrow Band"_ustr);
  const bool transfer_attrs = params.extract_input<bool>("Transfer Attributes"_ustr);
  const std::string attr_names = params.extract_input<std::string>("Attributes"_ustr);

  flip_world::FlipWorldExtracted world_ext = flip_world::extract_flip_world(world.get());

  std::shared_ptr<const geometry::FlipResidentFluidHandle> direct_res =
      flip_node_common::read_resident_fluid_bundle(direct_particles);
  std::shared_ptr<const geometry::FlipResidentFluidHandle> world_res =
      flip_node_common::read_resident_fluid_bundle(world_ext.fluid);
  const bool use_direct = !direct_particles.is_empty() || (direct_res != nullptr);
  GeometrySet fluid_input = use_direct ? std::move(direct_particles) : std::move(world_ext.fluid);
  std::shared_ptr<const geometry::FlipResidentFluidHandle> resident_handle =
      use_direct ? std::move(direct_res) : std::move(world_res);
  if (fluid_input.is_empty() && resident_handle == nullptr) {
    params.set_output("Surface"_ustr, GeometrySet());
    return;
  }

  float effective_sep = sep_input;
  float effective_grid_scale = grid_scale_in;
  if (effective_sep <= 1.0e-5f) {
    if (world_ext.domain.present) {
      effective_sep = world_ext.domain.particle_separation;
      effective_grid_scale = world_ext.domain.grid_scale;
    }
    else if (const PointCloud *pc = fluid_input.get_pointcloud();
             pc != nullptr && pc->totpoint > 0)
    {
      effective_sep = flip_world::estimate_mean_nn_separation(*pc);
    }
    else if (resident_handle != nullptr) {
      const geometry::FlipResidentFluidInfo rinfo = geometry::flip_resident_fluid_get_info(
          *resident_handle);
      effective_sep = std::max(1.0e-4f, rinfo.dx / std::max(0.5f, effective_grid_scale));
    }
    else {
      effective_sep = 0.03f;
    }
  }

  GeometrySet colliders_geo;
  if (subtract_colliders) {
    if (!direct_colliders.is_empty()) {
      colliders_geo = flip_node_common::realize_geometry_for_flip(direct_colliders);
    }
    else if (!world_ext.colliders.is_empty()) {
      Vector<GeometrySet> enabled_cols;
      for (const flip_world::FlipColliderData &c : world_ext.colliders) {
        if (c.enable && !c.geometry.is_empty()) {
          enabled_cols.append(c.geometry);
        }
      }
      if (enabled_cols.size() == 1) {
        colliders_geo = std::move(enabled_cols[0]);
      }
      else if (enabled_cols.size() > 1) {
        colliders_geo = geometry::join_geometries(enabled_cols, {});
      }
    }
  }

  const Volume *domain_vol = world_ext.domain.present ? world_ext.domain.geometry.get_volume() :
                                                        nullptr;
  const Volume *col_vol = colliders_geo.get_volume();
  GeometrySet tmp_col_vdb_holder;

  geometry::FlipSurfaceMeshParams sp;
  sp.method = geometry::FlipSurfaceMethod(method_val);
  sp.particle_separation = effective_sep;
  sp.grid_scale = effective_grid_scale;
  sp.radius_scale = radius_scale;
  sp.voxel_scale = voxel_scale;
  sp.influence_radius = 3.0f;
  sp.surface_distance = 1.0f;
  sp.droplet_scale = 0.85f;
  sp.min_voxel_radius = 1.5f;
  sp.union_narrow_band_surface = union_nb;
  sp.surface_erosion = 0.8f;
  sp.preserve_bubbles = false;
  sp.enable_filtering = filtering;
  sp.dilate = 2.0f;
  sp.mean_curvature_iterations = std::max(1, smooth_iters);
  sp.erode = 2.0f;
  sp.final_smooth_iterations = smooth_iters;
  sp.subtract_collisions = subtract_colliders && !colliders_geo.is_empty();
  sp.collision_offset = col_offset;
  sp.clip_to_domain = clip_domain && world_ext.domain.present;
  if (sp.clip_to_domain) {
    flip_world::resolve_domain_bounds(world_ext.domain, sp.domain_min, sp.domain_max);
  }
  sp.output_mode = geometry::FlipSurfaceOutputMode(out_mode_val);
  sp.iso_value = 0.0f;
  sp.adaptivity = adaptivity;
  sp.transfer_attributes = transfer_attrs;
  sp.attribute_names = attr_names;
  sp.transfer_radius_scale = 2.0f;
  sp.max_samples = 10;
  sp.use_gpu = use_gpu;
  sp.smooth_shading = smooth_shading;
  sp.gpu_surface_smooth = smooth_iters;
  sp.resident_handle = std::move(resident_handle);

  /* Only rasterize mesh colliders to a CPU OpenVDB collision Volume if we actually need the CPU
   * OpenVDB path (filtering / VDB output / GPU disabled / adaptivity > 0 / custom domain volume).
   * In the GPU Surface Nets path (including GPU Narrow Band Union), colliders are subtracted
   * directly on the GPU without touching CPU OpenVDB. */
  const bool need_cpu_col_vdb = sp.subtract_collisions && col_vol == nullptr &&
                                colliders_geo.get_mesh() != nullptr &&
                                (!sp.use_gpu || sp.enable_filtering ||
                                 sp.output_mode != geometry::FlipSurfaceOutputMode::SurfaceMesh ||
                                 sp.adaptivity > 1.0e-5f || domain_vol != nullptr);
  if (need_cpu_col_vdb) {
    geometry::FlipCollideParams cp;
    cp.enable = true;
    cp.motion_mode = geometry::FlipCollisionMode::Static;
    cp.volume_collide = true;
    cp.voxel_size = std::max(1.0e-4f, effective_sep * voxel_scale);
    cp.surface_collide = false;
    std::string col_err;
    if (geometry::flip_append_collider(cp, colliders_geo, nullptr, tmp_col_vdb_holder, col_err)) {
      col_vol = tmp_col_vdb_holder.get_volume();
    }
  }

  GeometrySet surface_out;
  std::string error;
  if (!geometry::flip_reconstruct_particle_surface(
          sp,
          fluid_input,
          domain_vol,
          col_vol,
          surface_out,
          error,
          sp.subtract_collisions ? &colliders_geo : nullptr))
  {
    if (!error.empty()) {
      params.error_message_add(NodeWarningType::Warning, error.c_str());
    }
    params.set_output("Surface"_ustr, GeometrySet());
    return;
  }

  params.set_output("Surface"_ustr, std::move(surface_out));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeFlipSurface"_ustr, GEO_NODE_FLIP_SURFACE);
  ntype.ui_name = "FLIP Surface";
  ntype.ui_description = "Reconstruct a smooth polygon liquid surface or SDF VDB from FLIP particles";
  ntype.enum_name_legacy = "FLIP_SURFACE";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_surface_cc
