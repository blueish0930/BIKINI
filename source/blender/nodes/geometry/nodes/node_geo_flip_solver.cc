/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>

#include "BKE_attribute.hh"
#include "BKE_attribute_filters.hh"
#include "BKE_lib_id.hh"
#include "BKE_pointcloud.hh"
#include "BKE_volume.hh"

#include "BLI_math_vector.hh"
#include "BLI_timeit.hh"

#include "DNA_pointcloud_types.h"
#include "DNA_volume_types.h"

#include "GEO_flip_solver.hh"
#include "GEO_flip_surface.hh"

#include "node_geo_flip_common.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_flip_solver_cc {

static const EnumPropertyItem resolution_mode_items[] = {
    {int(geometry::FlipResolutionMode::Manual),
     "MANUAL",
     0,
     N_("Manual"),
     N_("Set the grid cell size directly")},
    {int(geometry::FlipResolutionMode::ParticleRelative),
     "PARTICLE_RELATIVE",
     0,
     N_("Particle Relative"),
     N_("Derive cell size from particle spacing and grid scale")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem velocity_transfer_items[] = {
    {int(geometry::FlipVelocityTransfer::FLIP),
     "FLIP",
     0,
     N_("FLIP"),
     N_("Classic FLIP/PIC velocity transfer")},
    {int(geometry::FlipVelocityTransfer::APIC),
     "APIC",
     0,
     N_("APIC"),
     N_("Affine Particle-In-Cell velocity transfer preserving angular momentum")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem transfer_kernel_items[] = {
    {int(geometry::FlipTransferKernel::QuadraticBSpline),
     "QUADRATIC_BSPLINE",
     0,
     N_("Quadratic B-Spline"),
     N_("Smooth 3-point quadratic B-spline MAC kernel")},
    {int(geometry::FlipTransferKernel::Trilinear),
     "TRILINEAR",
     0,
     N_("Trilinear"),
     N_("Linear 2-point tent MAC kernel")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem droplet_behavior_items[] = {
    {int(geometry::FlipDropletBehavior::BlendWithFluid),
     "BLEND",
     0,
     N_("Blend With Fluid"),
     N_("Advect isolated droplets ballistically and blend back on re-entry")},
    {int(geometry::FlipDropletBehavior::KillOnDetection),
     "KILL_ON_DETECTION",
     0,
     N_("Kill On Detection"),
     N_("Delete isolated droplet particles immediately when detected")},
    {int(geometry::FlipDropletBehavior::KillAtFluid),
     "KILL_AT_FLUID",
     0,
     N_("Kill At Fluid"),
     N_("Delete droplets when they re-enter the main liquid body")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem waterline_mode_items[] = {
    {int(geometry::FlipWaterlineMode::Velocity),
     "VELOCITY",
     0,
     N_("Velocity Driven"),
     N_("Enforce open-ocean waterline velocity boundary")},
    {int(geometry::FlipWaterlineMode::HydrostaticPressure),
     "PRESSURE",
     0,
     N_("Hydrostatic Pressure"),
     N_("Apply hydrostatic pressure boundary below the waterline height")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem particle_collision_mode_items[] = {
    {int(geometry::FlipParticleCollisionMode::MoveOutsideSDF),
     "MOVE_OUTSIDE_SDF",
     0,
     N_("Move Outside SDF"),
     N_("Project particles outside the volume collision SDF")},
    {int(geometry::FlipParticleCollisionMode::SweptMeshAndSDF),
     "SWEPT_MESH_AND_SDF",
     0,
     N_("Swept Mesh + SDF"),
     N_("Resolve swept thin-shell mesh BVH contacts followed by SDF push-out")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem collision_mode_items[] = {
    {int(geometry::FlipCollisionMode::Disabled),
     "DISABLED",
     0,
     N_("Disabled"),
     N_("Do not use inline mesh colliders")},
    {int(geometry::FlipCollisionMode::Static),
     "STATIC",
     0,
     N_("Static"),
     N_("Use a stationary closed mesh collider")},
    {int(geometry::FlipCollisionMode::Animated),
     "ANIMATED",
     0,
     N_("Animated"),
     N_("Interpolate an animated or deforming closed mesh collider")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem collider_motion_source_items[] = {
    {int(geometry::FlipColliderMotionSource::PreviousGeometry),
     "PREVIOUS_GEOMETRY",
     0,
     N_("Previous Geometry"),
     N_("Derive per-vertex motion from matching previous-frame geometry")},
    {int(geometry::FlipColliderMotionSource::VelocityAttribute),
     "VELOCITY_ATTRIBUTE",
     0,
     N_("Velocity Attribute"),
     N_("Read per-vertex collider velocity from a vector attribute")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  /* Primary 3-stream SOP FLIP bus (backward-compatible primary "Particles" socket first). */
  b.add_input<decl::Geometry>("Particles"_ustr)
      .supported_type({GeometryComponent::Type::PointCloud, GeometryComponent::Type::Volume})
      .description("FLIP particle cloud and narrow-band state volume (Stream 0)");
  b.add_output<decl::Geometry>("Particles"_ustr).propagate_all_geometry().align_with_previous();

  b.add_input<decl::Geometry>("Container"_ustr)
      .description("Optional FLIP Container stream overriding Domain and Resolution (Stream 1)");
  b.add_output<decl::Geometry>("Container"_ustr).align_with_previous();

  b.add_input<decl::Geometry>("Collisions"_ustr)
      .description("Optional FLIP Collisions stream from FLIP Collide (Stream 2)");
  b.add_output<decl::Geometry>("Collisions"_ustr).align_with_previous();

  b.add_input<decl::Geometry>("Boundary Flow"_ustr)
      .supported_type(GeometryComponent::Type::Volume)
      .description("Optional live FLIP Boundary source/sink/velocity/pressure volumes");
  b.add_input<decl::Geometry>("Volume Force"_ustr)
      .supported_type(GeometryComponent::Type::Volume)
      .description("Optional external force or velocity vector VDB volume");

  /* Time Stepping (default open). */
  {
    auto &panel = b.add_panel("Time Stepping"_ustr).default_closed(false);
    panel.add_input<decl::Float>("Delta Time"_ustr).default_value(1.0f / 24.0f).min(0.0f);
    panel.add_input<decl::Float>("Time Scale"_ustr).default_value(1.0f).min(0.0f);
    panel.add_input<decl::Bool>("Use Adaptive Substeps"_ustr).default_value(true);
    panel.add_input<decl::Float>("CFL Number"_ustr).default_value(1.0f).min(0.01f).max(10.0f);
    panel.add_input<decl::Float>("Particle CFL"_ustr).default_value(0.75f).min(0.05f).max(5.0f);
    panel.add_input<decl::Int>("Substeps"_ustr)
        .default_value(2)
        .min(1)
        .max(128)
        .description("Fixed substeps when adaptive stepping is disabled")
        .usage_by_bool("Use Adaptive Substeps"_ustr, false);
    panel.add_input<decl::Int>("Min Substeps"_ustr)
        .default_value(1)
        .min(1)
        .max(128)
        .usage_by_bool("Use Adaptive Substeps"_ustr, true);
    panel.add_input<decl::Int>("Max Substeps"_ustr)
        .default_value(16)
        .min(1)
        .max(128)
        .usage_by_bool("Use Adaptive Substeps"_ustr, true);
  }

  /* Transfer & Narrow Band (default open). */
  {
    auto &panel = b.add_panel("Transfer & Narrow Band"_ustr).default_closed(false);
    panel.add_input<decl::Menu>("Velocity Transfer"_ustr)
        .static_items(velocity_transfer_items)
        .default_value(MenuValue(geometry::FlipVelocityTransfer::APIC))
        .optional_label();
    panel.add_input<decl::Menu>("Transfer Kernel"_ustr)
        .static_items(transfer_kernel_items)
        .default_value(MenuValue(geometry::FlipTransferKernel::QuadraticBSpline))
        .optional_label();
    panel.add_input<decl::Float>("FLIP Ratio"_ustr)
        .default_value(0.95f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_menu("Velocity Transfer"_ustr, int(geometry::FlipVelocityTransfer::FLIP));
    panel.add_input<decl::Float>("Velocity Smoothing"_ustr)
        .default_value(0.1f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description(
            "Houdini dt-normalized PIC smoothing clamp(smoothing * dt * 24, 0, 1); overrides FLIP "
            "Ratio when Use Houdini Smoothing is enabled")
        .usage_by_menu("Velocity Transfer"_ustr, int(geometry::FlipVelocityTransfer::FLIP));
    panel.add_input<decl::Bool>("Use Houdini Smoothing"_ustr)
        .default_value(false)
        .usage_by_menu("Velocity Transfer"_ustr, int(geometry::FlipVelocityTransfer::FLIP));
    panel.add_input<decl::Bool>("Enable Narrow Band"_ustr).default_value(true);
    panel.add_input<decl::Float>("Narrow Band Width"_ustr)
        .default_value(3.0f)
        .min(1.5f)
        .max(16.0f)
        .usage_by_bool("Enable Narrow Band"_ustr, true);
    panel.add_input<decl::Bool>("Dynamic Resize"_ustr)
        .default_value(true)
        .description("Sparse tile activation around fluid and extrapolated motion");
  }

  /* Particles, Reseeding & Separation. */
  {
    auto &panel = b.add_panel("Particles"_ustr).default_closed(true);
    panel.add_input<decl::Bool>("Enable Reseeding"_ustr).default_value(true);
    panel.add_input<decl::Int>("Target Particles / Cell"_ustr).default_value(8).min(1).max(128);
    panel.add_input<decl::Int>("Min Particles / Cell"_ustr).default_value(4).min(1).max(128);
    panel.add_input<decl::Int>("Max Particles / Cell"_ustr).default_value(12).min(1).max(256);
    panel.add_input<decl::Float>("Surface Oversampling"_ustr)
        .default_value(1.5f)
        .min(1.0f)
        .max(4.0f);
    panel.add_input<decl::Float>("Oversampling Band"_ustr).default_value(1.0f).min(0.0f).max(8.0f);
    panel.add_input<decl::Bool>("Enable Particle Separation"_ustr).default_value(false);
    panel.add_input<decl::Int>("Separation Iterations"_ustr)
        .default_value(1)
        .min(1)
        .max(10)
        .usage_by_bool("Enable Particle Separation"_ustr, true);
    panel.add_input<decl::Float>("Separation Amount"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_bool("Enable Particle Separation"_ustr, true);
    panel.add_input<decl::Float>("Separation Scale"_ustr)
        .default_value(1.0985f)
        .min(0.5f)
        .max(2.0f)
        .usage_by_bool("Enable Particle Separation"_ustr, true);
    panel.add_input<decl::Bool>("Detect Droplets"_ustr).default_value(false);
    panel.add_input<decl::Float>("Droplet Min Density"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(4.0f)
        .usage_by_bool("Detect Droplets"_ustr, true);
    panel.add_input<decl::Float>("Droplet Max Density"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(4.0f)
        .usage_by_bool("Detect Droplets"_ustr, true);
    panel.add_input<decl::Menu>("Droplet Behavior"_ustr)
        .static_items(droplet_behavior_items)
        .default_value(MenuValue(geometry::FlipDropletBehavior::BlendWithFluid))
        .usage_by_bool("Detect Droplets"_ustr, true)
        .optional_label();
    panel.add_input<decl::Bool>("Kill Outside Domain"_ustr).default_value(true);
    panel.add_input<decl::Bool>("Reap Expired Particles"_ustr)
        .default_value(false)
        .description("Delete particles where age >= life");
  }

  /* Pressure & Waterline. */
  {
    auto &panel = b.add_panel("Pressure"_ustr).default_closed(true);
    panel.add_input<decl::Float>("Density"_ustr).default_value(1000.0f).min(1.0e-6f);
    panel.add_input<decl::Int>("Max Pressure Iterations"_ustr)
        .default_value(500)
        .min(1)
        .max(10000);
    panel.add_input<decl::Float>("Pressure Tolerance"_ustr).default_value(1.0e-5f).min(1.0e-9f);
    panel.add_input<decl::Bool>("Use Multigrid Preconditioner"_ustr).default_value(true);
    panel.add_input<decl::Bool>("Warm Start Pressure"_ustr).default_value(true);
    panel.add_input<decl::Bool>("Wall Separation"_ustr)
        .default_value(true)
        .description("Allow negative-pressure fluid cells to detach cleanly from walls");
    panel.add_input<decl::Float>("Surface Extrapolation"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(2.0f)
        .description("Extend surface SDF into solids to prevent sloped-wall air leaks");
    panel.add_input<decl::Bool>("Enable Waterline"_ustr).default_value(false);
    panel.add_input<decl::Float>("Waterline Height"_ustr)
        .default_value(0.0f)
        .subtype(PROP_DISTANCE)
        .usage_by_bool("Enable Waterline"_ustr, true);
    panel.add_input<decl::Menu>("Waterline Boundary Mode"_ustr)
        .static_items(waterline_mode_items)
        .default_value(MenuValue(geometry::FlipWaterlineMode::HydrostaticPressure))
        .usage_by_bool("Enable Waterline"_ustr, true)
        .optional_label();
    panel.add_input<decl::Float>("Waterline Band"_ustr)
        .default_value(2.0f)
        .min(0.5f)
        .max(8.0f)
        .usage_by_bool("Enable Waterline"_ustr, true);
  }

  /* Viscosity & Surface Tension. */
  {
    auto &panel = b.add_panel("Viscosity & Surface Tension"_ustr).default_closed(true);
    panel.add_input<decl::Float>("Viscosity"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description("Dynamic viscosity mu in Pa*s");
    panel.add_input<decl::Bool>("Pre-Project Viscosity"_ustr)
        .default_value(true)
        .description("Run divergence projection before viscosity solve");
    panel.add_input<decl::Int>("Max Viscosity Iterations"_ustr)
        .default_value(200)
        .min(1)
        .max(10000);
    panel.add_input<decl::Float>("Viscosity Tolerance"_ustr).default_value(1.0e-4f).min(1.0e-9f);
    panel.add_input<decl::Float>("Surface Tension"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description("Surface tension coefficient sigma (N/m)");
  }

  /* Forces. */
  {
    auto &panel = b.add_panel("Forces"_ustr).default_closed(true);
    panel.add_input<decl::Vector>("Gravity"_ustr).default_value(float3(0.0f, 0.0f, -9.81f));
    panel.add_input<decl::Float>("Drag"_ustr).default_value(0.0f).min(0.0f);
    panel.add_input<decl::Float>("Vorticity Confinement"_ustr).default_value(0.0f).min(0.0f);
  }

  /* Collision & Stick (preserving inline legacy collider sockets). */
  {
    auto &panel = b.add_panel("Collision"_ustr).default_closed(true);
    panel.add_input<decl::Menu>("Particle Collision Mode"_ustr)
        .static_items(particle_collision_mode_items)
        .default_value(MenuValue(geometry::FlipParticleCollisionMode::SweptMeshAndSDF))
        .optional_label();
    panel.add_input<decl::Bool>("Enable Stick on Collision"_ustr).default_value(false);
    panel.add_input<decl::Float>("Stick Scale"_ustr)
        .default_value(0.1f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_bool("Enable Stick on Collision"_ustr, true);
    panel.add_input<decl::Float>("Stick Cells"_ustr)
        .default_value(1.0f)
        .min(0.1f)
        .max(8.0f)
        .usage_by_bool("Enable Stick on Collision"_ustr, true);
    panel.add_input<decl::Float>("Stick Bias"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_bool("Enable Stick on Collision"_ustr, true);

    /* Legacy inline collider fallback sockets. */
    panel.add_input<decl::Menu>("Collision Mode"_ustr)
        .static_items(collision_mode_items)
        .default_value(MenuValue(geometry::FlipCollisionMode::Disabled))
        .optional_label();
    panel.add_input<decl::Geometry>("Colliders"_ustr)
        .only_realized_data()
        .supported_type(GeometryComponent::Type::Mesh)
        .usage_by_menu("Collision Mode"_ustr,
                       {int(geometry::FlipCollisionMode::Static),
                        int(geometry::FlipCollisionMode::Animated)});
    panel.add_input<decl::Menu>("Motion Source"_ustr)
        .static_items(collider_motion_source_items)
        .default_value(MenuValue(geometry::FlipColliderMotionSource::PreviousGeometry))
        .usage_by_menu("Collision Mode"_ustr, int(geometry::FlipCollisionMode::Animated))
        .optional_label();
    panel.add_input<decl::Geometry>("Previous Colliders"_ustr)
        .only_realized_data()
        .supported_type(GeometryComponent::Type::Mesh)
        .usage_by_menu("Motion Source"_ustr,
                       int(geometry::FlipColliderMotionSource::PreviousGeometry));
    panel.add_input<decl::String>("Velocity Attribute"_ustr)
        .default_value("velocity")
        .usage_by_menu("Motion Source"_ustr,
                       int(geometry::FlipColliderMotionSource::VelocityAttribute));
    panel.add_input<decl::Float>("Collider Thickness"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .usage_by_menu("Collision Mode"_ustr,
                       {int(geometry::FlipCollisionMode::Static),
                        int(geometry::FlipCollisionMode::Animated)});
    panel.add_input<decl::Float>("Collider Friction"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_menu("Collision Mode"_ustr,
                       {int(geometry::FlipCollisionMode::Static),
                        int(geometry::FlipCollisionMode::Animated)});
  }

  /* Domain & Resolution Fallback (when Container is unlinked). */
  {
    auto &panel = b.add_panel("Domain & Resolution"_ustr).default_closed(true);
    panel.add_input<decl::Vector>("Domain Min"_ustr).default_value(float3(-1.0f));
    panel.add_input<decl::Vector>("Domain Max"_ustr).default_value(float3(1.0f));
    panel.add_input<decl::Float>("Boundary Padding"_ustr).default_value(0.01f).min(0.0f);
    panel.add_input<decl::Bool>("Open Top (+Z)"_ustr).default_value(false);
    panel.add_input<decl::Menu>("Resolution Mode"_ustr)
        .static_items(resolution_mode_items)
        .default_value(MenuValue(geometry::FlipResolutionMode::Manual))
        .optional_label();
    panel.add_input<decl::Float>("Cell Size"_ustr)
        .default_value(0.1f)
        .min(1.0e-4f)
        .subtype(PROP_DISTANCE)
        .usage_by_menu("Resolution Mode"_ustr, int(geometry::FlipResolutionMode::Manual));
    panel.add_input<decl::Float>("Particle Spacing"_ustr)
        .default_value(0.05f)
        .min(1.0e-5f)
        .subtype(PROP_DISTANCE)
        .usage_by_menu("Resolution Mode"_ustr, int(geometry::FlipResolutionMode::ParticleRelative));
    panel.add_input<decl::Float>("Grid Scale"_ustr)
        .default_value(2.0f)
        .min(0.1f)
        .max(16.0f)
        .usage_by_menu("Resolution Mode"_ustr, int(geometry::FlipResolutionMode::ParticleRelative));
    panel.add_input<decl::Float>("Classification Radius Scale"_ustr)
        .default_value(0.75f)
        .min(0.0f)
        .max(1.0f);
  }

  /* Grid, Output & Compute. */
  {
    auto &panel = b.add_panel("Grid, Output & Compute"_ustr).default_closed(true);
    panel.add_input<decl::Int>("Extrapolation Layers"_ustr).default_value(4).min(0).max(32);
    panel.add_input<decl::Bool>("Auto Extrapolate CFL"_ustr).default_value(true);
    panel.add_input<decl::Bool>("Output Surface VDB"_ustr)
        .default_value(false)
        .description("Write OpenVDB surface SDF onto output Volume (always on in Narrow Band)");
    panel.add_input<decl::Bool>("Output Velocity VDB"_ustr)
        .default_value(false)
        .description("Write OpenVDB vel grid onto output Volume (always on in Narrow Band)");
    panel.add_input<decl::Bool>("Output Pressure VDB"_ustr).default_value(false);
    panel.add_input<decl::Bool>("Use GPU"_ustr)
        .default_value(true)
        .description("Run on CUDA GPU when available with deterministic CPU fallback");
  }
}

static bool settings_are_valid(const geometry::FlipSolverSettings &settings,
                               const float delta_time)
{
  const float effective_cell_size = settings.effective_cell_size();
  return flip_node_common::finite_float3(settings.domain_min) &&
         flip_node_common::finite_float3(settings.domain_max) &&
         flip_node_common::finite_float3(settings.gravity) && std::isfinite(delta_time) &&
         delta_time >= 0.0f && std::isfinite(effective_cell_size) &&
         effective_cell_size > 0.0f && std::isfinite(settings.density) &&
         settings.density > 0.0f && std::isfinite(settings.cfl_number) &&
         settings.cfl_number > 0.0f && std::isfinite(settings.pressure_tolerance) &&
         settings.pressure_tolerance > 0.0f && std::isfinite(settings.viscosity) &&
         settings.viscosity >= 0.0f && std::isfinite(settings.viscosity_tolerance) &&
         settings.viscosity_tolerance > 0.0f && std::isfinite(settings.boundary_padding) &&
         settings.domain_max.x > settings.domain_min.x &&
         settings.domain_max.y > settings.domain_min.y &&
         settings.domain_max.z > settings.domain_min.z;
}

static geometry::FlipSolverSettings extract_settings(
    GeoNodeExecParams &params,
    const geometry::FlipContainerDescriptor *container_desc,
    const bool allow_narrow_band,
    float &r_delta_time)
{
  geometry::FlipSolverSettings s;

  /* Domain & Resolution fallback sockets. */
  s.domain_min = params.extract_input<float3>("Domain Min"_ustr);
  s.domain_max = params.extract_input<float3>("Domain Max"_ustr);
  s.boundary_padding = std::max(params.extract_input<float>("Boundary Padding"_ustr), 0.0f);
  const bool open_top_fallback = params.extract_input<bool>("Open Top (+Z)"_ustr);
  s.closed_bounds_mask = open_top_fallback ? geometry::FLIP_BOUND_TANK_OPEN_TOP :
                                             geometry::FLIP_BOUND_ALL_CLOSED;
  s.resolution_mode = params.extract_input<geometry::FlipResolutionMode>("Resolution Mode"_ustr);
  s.target_cell_size = params.extract_input<float>("Cell Size"_ustr);
  s.particle_spacing = params.extract_input<float>("Particle Spacing"_ustr);
  s.grid_scale = params.extract_input<float>("Grid Scale"_ustr);
  s.classification_radius_scale = std::clamp(
      params.extract_input<float>("Classification Radius Scale"_ustr), 0.0f, 1.0f);

  /* Time Stepping. */
  r_delta_time = params.extract_input<float>("Delta Time"_ustr);
  s.time_scale = std::max(0.0f, params.extract_input<float>("Time Scale"_ustr));
  s.adaptive_substeps = params.extract_input<bool>("Use Adaptive Substeps"_ustr);
  s.cfl_number = params.extract_input<float>("CFL Number"_ustr);
  s.particle_cfl = std::clamp(params.extract_input<float>("Particle CFL"_ustr), 0.05f, 5.0f);
  const int fixed_substeps = std::clamp(params.extract_input<int>("Substeps"_ustr), 1, 128);
  s.min_substeps = std::clamp(params.extract_input<int>("Min Substeps"_ustr), 1, 128);
  s.max_substeps = std::clamp(params.extract_input<int>("Max Substeps"_ustr), s.min_substeps, 128);
  if (!s.adaptive_substeps) {
    s.min_substeps = fixed_substeps;
    s.max_substeps = fixed_substeps;
  }

  /* Transfer & Narrow Band. */
  s.velocity_transfer = params.extract_input<geometry::FlipVelocityTransfer>(
      "Velocity Transfer"_ustr);
  s.transfer_kernel = params.extract_input<geometry::FlipTransferKernel>("Transfer Kernel"_ustr);
  s.flip_ratio = std::clamp(params.extract_input<float>("FLIP Ratio"_ustr), 0.0f, 1.0f);
  s.velocity_smoothing = std::clamp(
      params.extract_input<float>("Velocity Smoothing"_ustr), 0.0f, 1.0f);
  s.use_houdini_smoothing = params.extract_input<bool>("Use Houdini Smoothing"_ustr);
  s.enable_narrow_band = params.extract_input<bool>("Enable Narrow Band"_ustr) && allow_narrow_band;
  s.narrow_band_width = std::clamp(
      params.extract_input<float>("Narrow Band Width"_ustr), 1.5f, 16.0f);
  s.dynamic_resize = params.extract_input<bool>("Dynamic Resize"_ustr);

  /* Particles, Reseeding & Separation. */
  s.reseeding = params.extract_input<bool>("Enable Reseeding"_ustr);
  s.target_particles_per_cell = std::clamp(
      params.extract_input<int>("Target Particles / Cell"_ustr), 1, 128);
  s.min_particles_per_cell = std::clamp(
      params.extract_input<int>("Min Particles / Cell"_ustr), 1, s.target_particles_per_cell);
  s.max_particles_per_cell = std::clamp(
      params.extract_input<int>("Max Particles / Cell"_ustr), s.target_particles_per_cell, 256);
  s.surface_oversampling = std::clamp(
      params.extract_input<float>("Surface Oversampling"_ustr), 1.0f, 4.0f);
  s.oversampling_band = std::clamp(
      params.extract_input<float>("Oversampling Band"_ustr), 0.0f, 8.0f);
  s.enable_particle_separation = params.extract_input<bool>("Enable Particle Separation"_ustr);
  s.separation_iterations = std::clamp(
      params.extract_input<int>("Separation Iterations"_ustr), 1, 10);
  s.separation_amount = std::clamp(
      params.extract_input<float>("Separation Amount"_ustr), 0.0f, 1.0f);
  s.separation_scale = std::clamp(
      params.extract_input<float>("Separation Scale"_ustr), 0.5f, 2.0f);
  s.detect_droplets = params.extract_input<bool>("Detect Droplets"_ustr);
  s.droplet_min_density = std::max(0.0f, params.extract_input<float>("Droplet Min Density"_ustr));
  s.droplet_max_density = std::max(s.droplet_min_density,
                                   params.extract_input<float>("Droplet Max Density"_ustr));
  s.droplet_behavior = params.extract_input<geometry::FlipDropletBehavior>(
      "Droplet Behavior"_ustr);
  s.kill_outside_domain = params.extract_input<bool>("Kill Outside Domain"_ustr);
  s.reap_expired_particles = params.extract_input<bool>("Reap Expired Particles"_ustr);

  /* Pressure & Waterline. */
  const float solver_density = params.extract_input<float>("Density"_ustr);
  s.density = solver_density;
  s.pressure_max_iterations = std::clamp(
      params.extract_input<int>("Max Pressure Iterations"_ustr), 1, 10000);
  s.pressure_tolerance = params.extract_input<float>("Pressure Tolerance"_ustr);
  s.use_multigrid_preconditioner = params.extract_input<bool>("Use Multigrid Preconditioner"_ustr);
  s.warm_start_pressure = params.extract_input<bool>("Warm Start Pressure"_ustr);
  s.wall_separation = params.extract_input<bool>("Wall Separation"_ustr);
  s.surface_extrapolation = std::clamp(
      params.extract_input<float>("Surface Extrapolation"_ustr), 0.0f, 2.0f);
  s.enable_waterline = params.extract_input<bool>("Enable Waterline"_ustr);
  s.waterline_height = params.extract_input<float>("Waterline Height"_ustr);
  s.waterline_mode = params.extract_input<geometry::FlipWaterlineMode>(
      "Waterline Boundary Mode"_ustr);
  s.waterline_band = std::clamp(params.extract_input<float>("Waterline Band"_ustr), 0.5f, 8.0f);

  /* Viscosity & Surface Tension. */
  const float solver_viscosity = std::max(0.0f, params.extract_input<float>("Viscosity"_ustr));
  s.viscosity = solver_viscosity;
  s.pre_project_viscosity = params.extract_input<bool>("Pre-Project Viscosity"_ustr);
  s.viscosity_max_iterations = std::clamp(
      params.extract_input<int>("Max Viscosity Iterations"_ustr), 1, 10000);
  s.viscosity_tolerance = params.extract_input<float>("Viscosity Tolerance"_ustr);
  const float solver_surface_tension = std::max(
      0.0f, params.extract_input<float>("Surface Tension"_ustr));
  s.surface_tension = solver_surface_tension;

  /* Forces. */
  const float3 solver_gravity = params.extract_input<float3>("Gravity"_ustr);
  s.gravity = solver_gravity;
  s.drag = std::max(0.0f, params.extract_input<float>("Drag"_ustr));
  s.vorticity_confinement = std::max(0.0f,
                                     params.extract_input<float>("Vorticity Confinement"_ustr));

  /* Collision & Stick. */
  s.particle_collision_mode = params.extract_input<geometry::FlipParticleCollisionMode>(
      "Particle Collision Mode"_ustr);
  s.enable_stick = params.extract_input<bool>("Enable Stick on Collision"_ustr);
  s.stick_scale = std::clamp(params.extract_input<float>("Stick Scale"_ustr), 0.0f, 1.0f);
  s.stick_cells = std::clamp(params.extract_input<float>("Stick Cells"_ustr), 0.1f, 8.0f);
  s.stick_bias = std::clamp(params.extract_input<float>("Stick Bias"_ustr), 0.0f, 1.0f);

  /* Grid, Output & Compute. */
  s.extrapolation_layers = std::clamp(
      params.extract_input<int>("Extrapolation Layers"_ustr), 0, 32);
  s.auto_extrapolate_cfl = params.extract_input<bool>("Auto Extrapolate CFL"_ustr);
  s.output_surface_vdb = params.extract_input<bool>("Output Surface VDB"_ustr) ||
                         s.enable_narrow_band;
  s.output_velocity_vdb = params.extract_input<bool>("Output Velocity VDB"_ustr) ||
                          s.enable_narrow_band;
  s.output_pressure_vdb = params.extract_input<bool>("Output Pressure VDB"_ustr);
  s.use_gpu = params.extract_input<bool>("Use GPU"_ustr);

  /* Container bundle overrides domain, resolution, and container-level physics/attributes. */
  if (container_desc != nullptr) {
    s.domain_min = container_desc->domain_min;
    s.domain_max = container_desc->domain_max;
    s.closed_bounds_mask = container_desc->closed_bounds_mask;
    s.implicit_box_domain = (container_desc->domain_shape ==
                             geometry::FlipDomainShape::ImplicitBox);
    s.resolution_mode = geometry::FlipResolutionMode::ParticleRelative;
    s.particle_spacing = std::max(1.0e-4f, container_desc->particle_separation);
    s.grid_scale = std::clamp(container_desc->grid_scale, 1.0f, 8.0f);
    s.particle_radius_scale = std::clamp(container_desc->radius_scale, 0.25f, 4.0f);

    if (std::abs(solver_density - 1000.0f) < 1.0e-4f) {
      s.density = container_desc->density;
    }
    s.varying_density = container_desc->varying_density;

    if (math::distance_squared(solver_gravity, float3(0.0f, 0.0f, -9.81f)) < 1.0e-6f) {
      s.gravity = container_desc->gravity;
    }
    if (solver_viscosity <= 0.0f) {
      s.viscosity = container_desc->viscosity;
    }
    s.varying_viscosity = container_desc->varying_viscosity;
    s.enable_slip = container_desc->enable_slip;
    s.slip_scale = container_desc->slip_scale;
    if (solver_surface_tension <= 0.0f) {
      s.surface_tension = container_desc->surface_tension;
    }
    s.curvature_blur = container_desc->curvature_blur;
    s.curvature_blur_radius = container_desc->curvature_blur_radius;

    s.enable_id = container_desc->enable_id;
    s.enable_age = container_desc->enable_age;
    s.enable_vorticity = container_desc->enable_vorticity;
    s.enable_rest = container_desc->enable_rest;
    s.dual_rest = container_desc->dual_rest;
    s.rest_frame_delay = container_desc->rest_frame_delay;
  }

  return s;
}

static geometry::FlipParticleData extract_particles(
    const PointCloud *pointcloud,
    const geometry::FlipSolverSettings &settings,
    const flip_node_common::FlipStateMetadata &state,
    const StringRef paired_attr_names)
{
  geometry::FlipParticleData p;
  p.next_id = state.next_id;
  p.sim_frame = state.sim_frame;
  p.rest_ratio = state.rest_ratio;
  p.rest2_ratio = state.rest2_ratio;
  p.initialized = state.initialized;

  if (pointcloud == nullptr || pointcloud->totpoint == 0) {
    return p;
  }

  const int n = pointcloud->totpoint;
  p.positions.extend(pointcloud->positions());
  p.velocities.resize(n, float3(0.0f));
  p.ids.resize(n);
  p.source_indices.resize(n);

  const bke::AttributeAccessor attrs = pointcloud->attributes();

  if (auto r = flip_node_common::lookup_point_attr_dual<float3>(
          attrs, geometry::flip_names::attr_velocity, geometry::flip_names::attr_velocity_houdini))
  {
    r.varray.materialize(p.velocities.as_mutable_span());
  }

  const auto id_r = attrs.lookup<int>(geometry::flip_names::attr_id, bke::AttrDomain::Point);
  int64_t max_seen_id = p.next_id;
  for (int i = 0; i < n; ++i) {
    const int64_t pid = id_r ? int64_t(id_r.varray[i]) : int64_t(i);
    p.ids[i] = pid;
    max_seen_id = std::max(max_seen_id, pid + 1);
    p.source_indices[i] = i;
  }
  p.next_id = max_seen_id;

  /* APIC C rows (`apic_cx/cy/cz` or Houdini `Lx/Ly/Lz`). */
  if (settings.velocity_transfer == geometry::FlipVelocityTransfer::APIC ||
      attrs.contains(geometry::flip_names::attr_apic_cx) ||
      attrs.contains(geometry::flip_names::attr_apic_lx_houdini))
  {
    p.apic_cx.resize(n, float3(0.0f));
    p.apic_cy.resize(n, float3(0.0f));
    p.apic_cz.resize(n, float3(0.0f));
    if (auto r = flip_node_common::lookup_point_attr_dual<float3>(
            attrs,
            geometry::flip_names::attr_apic_cx,
            geometry::flip_names::attr_apic_lx_houdini))
    {
      r.varray.materialize(p.apic_cx.as_mutable_span());
    }
    if (auto r = flip_node_common::lookup_point_attr_dual<float3>(
            attrs,
            geometry::flip_names::attr_apic_cy,
            geometry::flip_names::attr_apic_ly_houdini))
    {
      r.varray.materialize(p.apic_cy.as_mutable_span());
    }
    if (auto r = flip_node_common::lookup_point_attr_dual<float3>(
            attrs,
            geometry::flip_names::attr_apic_cz,
            geometry::flip_names::attr_apic_lz_houdini))
    {
      r.varray.materialize(p.apic_cz.as_mutable_span());
    }
  }

  const float default_rp = 0.5f * settings.effective_particle_spacing() *
                           settings.particle_radius_scale;
  if (auto r = flip_node_common::lookup_point_attr_dual<float>(
          attrs, geometry::flip_names::attr_radius, geometry::flip_names::attr_pscale_houdini))
  {
    p.radii.resize(n, default_rp);
    r.varray.materialize(p.radii.as_mutable_span());
  }

  if (settings.enable_age || settings.reap_expired_particles ||
      attrs.contains(geometry::flip_names::attr_age))
  {
    p.ages.resize(n, 0.0f);
    if (auto r = attrs.lookup<float>(geometry::flip_names::attr_age, bke::AttrDomain::Point)) {
      r.varray.materialize(p.ages.as_mutable_span());
    }
  }
  if (settings.reap_expired_particles || attrs.contains(geometry::flip_names::attr_life)) {
    p.lives.resize(n, 100.0f);
    if (auto r = attrs.lookup<float>(geometry::flip_names::attr_life, bke::AttrDomain::Point)) {
      r.varray.materialize(p.lives.as_mutable_span());
    }
  }
  if (settings.enable_vorticity || attrs.contains(geometry::flip_names::attr_vorticity)) {
    p.vorticities.resize(n, 0.0f);
    if (auto r = attrs.lookup<float>(geometry::flip_names::attr_vorticity, bke::AttrDomain::Point))
    {
      r.varray.materialize(p.vorticities.as_mutable_span());
    }
  }
  if (settings.varying_viscosity || attrs.contains(geometry::flip_names::attr_viscosity)) {
    p.viscosities.resize(n, settings.viscosity);
    if (auto r = attrs.lookup<float>(geometry::flip_names::attr_viscosity, bke::AttrDomain::Point))
    {
      r.varray.materialize(p.viscosities.as_mutable_span());
    }
  }
  if (settings.varying_density || attrs.contains(geometry::flip_names::attr_density) ||
      attrs.contains(geometry::flip_names::attr_massdensity_houdini))
  {
    p.densities.resize(n, settings.density);
    if (auto r = flip_node_common::lookup_point_attr_dual<float>(
            attrs,
            geometry::flip_names::attr_density,
            geometry::flip_names::attr_massdensity_houdini))
    {
      r.varray.materialize(p.densities.as_mutable_span());
    }
  }
  if (auto r = attrs.lookup<float>(geometry::flip_names::attr_divergence, bke::AttrDomain::Point))
  {
    p.divergences.resize(n, 0.0f);
    r.varray.materialize(p.divergences.as_mutable_span());
  }
  if (settings.detect_droplets || attrs.contains(geometry::flip_names::attr_droplet)) {
    p.droplets.resize(n, 0.0f);
    if (auto r = attrs.lookup<float>(geometry::flip_names::attr_droplet, bke::AttrDomain::Point)) {
      r.varray.materialize(p.droplets.as_mutable_span());
    }
  }
  if (auto r = attrs.lookup<float>(geometry::flip_names::attr_ballistic, bke::AttrDomain::Point)) {
    p.ballistics.resize(n, 0.0f);
    r.varray.materialize(p.ballistics.as_mutable_span());
  }
  if (settings.enable_rest || attrs.contains(geometry::flip_names::attr_rest)) {
    p.rest.resize(n);
    if (auto r = attrs.lookup<float3>(geometry::flip_names::attr_rest, bke::AttrDomain::Point)) {
      r.varray.materialize(p.rest.as_mutable_span());
    }
    else {
      p.rest.as_mutable_span().copy_from(p.positions.as_span());
    }
    if (settings.dual_rest || attrs.contains(geometry::flip_names::attr_rest2)) {
      p.rest2.resize(n);
      if (auto r = attrs.lookup<float3>(geometry::flip_names::attr_rest2, bke::AttrDomain::Point))
      {
        r.varray.materialize(p.rest2.as_mutable_span());
      }
      else {
        p.rest2.as_mutable_span().copy_from(p.positions.as_span());
      }
    }
  }

  /* Extract user-declared Narrow-Band paired attributes. */
  if (!paired_attr_names.is_empty()) {
    for (const std::string &name : flip_node_common::split_delimited_names(paired_attr_names)) {
      const std::optional<bke::AttributeMetaData> meta = attrs.lookup_meta_data(name);
      if (!meta || meta->domain != bke::AttrDomain::Point) {
        continue;
      }
      if (meta->data_type == bke::AttrType::Float) {
        if (auto r = attrs.lookup<float>(name, bke::AttrDomain::Point)) {
          geometry::FlipCustomFloatChannel ch;
          ch.name = name;
          ch.values.resize(n, 0.0f);
          r.varray.materialize(ch.values.as_mutable_span());
          p.paired_float_channels.append(std::move(ch));
        }
      }
      else if (meta->data_type == bke::AttrType::Float3) {
        if (auto r = attrs.lookup<float3>(name, bke::AttrDomain::Point)) {
          geometry::FlipCustomVec3Channel ch;
          ch.name = name;
          ch.values.resize(n, float3(0.0f));
          r.varray.materialize(ch.values.as_mutable_span());
          p.paired_vec3_channels.append(std::move(ch));
        }
      }
    }
  }

  return p;
}

template<typename T>
static void write_optional_channel(bke::MutableAttributeAccessor &attrs,
                                   const StringRef name,
                                   const Span<T> values)
{
  if (values.is_empty()) {
    return;
  }
  if (auto w = attrs.lookup_or_add_for_write_span<T>(name, bke::AttrDomain::Point)) {
    if (w.span.size() == values.size()) {
      w.span.copy_from(values);
    }
    w.finish();
  }
}

static PointCloud *build_output_pointcloud(const PointCloud *source,
                                           const geometry::FlipParticleData &particles,
                                           const geometry::FlipSolverSettings &settings)
{
  const int out_count = int(particles.positions.size());
  const PointCloudType pc_type = (source != nullptr) ? source->type : PointCloudType::Points;
  PointCloud *output = BKE_pointcloud_new_nomain(pc_type, out_count);
  if (out_count == 0) {
    return output;
  }

  if (source != nullptr && source->totpoint > 0 && particles.source_indices.size() == out_count) {
    Vector<int> safe_indices(out_count);
    for (int i = 0; i < out_count; ++i) {
      const int si = particles.source_indices[i];
      safe_indices[i] = (si >= 0 && si < source->totpoint) ? si : 0;
    }
    bke::gather_attributes(
        source->attributes(),
        bke::AttrDomain::Point,
        bke::AttrDomain::Point,
        bke::attribute_filter_from_skip_ref({geometry::flip_names::attr_position,
                                             geometry::flip_names::attr_velocity,
                                             geometry::flip_names::attr_id,
                                             geometry::flip_names::attr_apic_cx,
                                             geometry::flip_names::attr_apic_cy,
                                             geometry::flip_names::attr_apic_cz,
                                             geometry::flip_names::attr_radius,
                                             geometry::flip_names::attr_age,
                                             geometry::flip_names::attr_life,
                                             geometry::flip_names::attr_vorticity,
                                             geometry::flip_names::attr_viscosity,
                                             geometry::flip_names::attr_density,
                                             geometry::flip_names::attr_droplet,
                                             geometry::flip_names::attr_underresolved,
                                             geometry::flip_names::attr_rest,
                                             geometry::flip_names::attr_rest2}),
        safe_indices.as_span(),
        output->attributes_for_write());
  }

  output->positions_for_write().copy_from(particles.positions.as_span());
  output->tag_positions_changed();

  bke::MutableAttributeAccessor dst = output->attributes_for_write();

  write_optional_channel<float3>(
      dst, geometry::flip_names::attr_velocity, particles.velocities.as_span());

  if (settings.enable_id || !particles.ids.is_empty()) {
    if (auto id_w = dst.lookup_or_add_for_write_span<int>(geometry::flip_names::attr_id,
                                                          bke::AttrDomain::Point))
    {
      for (int i = 0; i < out_count; ++i) {
        const int64_t val = (i < particles.ids.size()) ? particles.ids[i] : int64_t(i);
        id_w.span[i] = int(std::clamp<int64_t>(
            val, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
      }
      id_w.finish();
    }
  }

  if (particles.radii.size() == out_count) {
    write_optional_channel<float>(
        dst, geometry::flip_names::attr_radius, particles.radii.as_span());
  }
  else {
    if (auto rad_w = dst.lookup_or_add_for_write_span<float>(geometry::flip_names::attr_radius,
                                                             bke::AttrDomain::Point))
    {
      rad_w.span.fill(0.5f * settings.effective_particle_spacing() *
                      settings.particle_radius_scale);
      rad_w.finish();
    }
  }

  if (particles.apic_cx.size() == out_count && particles.apic_cy.size() == out_count &&
      particles.apic_cz.size() == out_count)
  {
    write_optional_channel<float3>(
        dst, geometry::flip_names::attr_apic_cx, particles.apic_cx.as_span());
    write_optional_channel<float3>(
        dst, geometry::flip_names::attr_apic_cy, particles.apic_cy.as_span());
    write_optional_channel<float3>(
        dst, geometry::flip_names::attr_apic_cz, particles.apic_cz.as_span());
  }

  if (particles.ages.size() == out_count) {
    write_optional_channel<float>(dst, geometry::flip_names::attr_age, particles.ages.as_span());
  }
  if (particles.lives.size() == out_count) {
    write_optional_channel<float>(dst, geometry::flip_names::attr_life, particles.lives.as_span());
  }
  if (particles.vorticities.size() == out_count) {
    write_optional_channel<float>(
        dst, geometry::flip_names::attr_vorticity, particles.vorticities.as_span());
  }
  if (particles.viscosities.size() == out_count) {
    write_optional_channel<float>(
        dst, geometry::flip_names::attr_viscosity, particles.viscosities.as_span());
  }
  if (particles.densities.size() == out_count) {
    write_optional_channel<float>(
        dst, geometry::flip_names::attr_density, particles.densities.as_span());
  }
  if (particles.droplets.size() == out_count) {
    write_optional_channel<float>(
        dst, geometry::flip_names::attr_droplet, particles.droplets.as_span());
  }
  if (particles.underresolved.size() == out_count) {
    write_optional_channel<float>(
        dst, geometry::flip_names::attr_underresolved, particles.underresolved.as_span());
  }
  if (particles.rest.size() == out_count) {
    write_optional_channel<float3>(dst, geometry::flip_names::attr_rest, particles.rest.as_span());
  }
  if (particles.rest2.size() == out_count) {
    write_optional_channel<float3>(
        dst, geometry::flip_names::attr_rest2, particles.rest2.as_span());
  }

  for (const geometry::FlipCustomFloatChannel &ch : particles.paired_float_channels) {
    if (ch.values.size() == out_count) {
      write_optional_channel<float>(dst, ch.name, ch.values.as_span());
    }
  }
  for (const geometry::FlipCustomVec3Channel &ch : particles.paired_vec3_channels) {
    if (ch.values.size() == out_count) {
      write_optional_channel<float3>(dst, ch.name, ch.values.as_span());
    }
  }

  return output;
}

static void report_warnings(GeoNodeExecParams &params, const geometry::FlipSolverStats &stats)
{
  if (stats.particle_undersampled) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("FLIP grid is undersampled. Increase particle density or increase the cell size"));
  }
  if (stats.cfl_clamped) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("Maximum FLIP substeps reached before satisfying the CFL condition"));
  }
  if (stats.collider_cfl_clamped) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("Maximum FLIP substeps reached before satisfying the collider CFL condition"));
  }
  if (stats.collider_missing) {
    params.error_message_add(NodeWarningType::Warning,
                             TIP_("Collision is enabled but no collider mesh was provided"));
  }
  if (stats.collider_previous_missing) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("Previous collider geometry is missing; using a static collider for this step"));
  }
  if (stats.collider_topology_mismatch) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("Collider topology does not match the previous geometry; using a static collider"));
  }
  if (stats.collider_velocity_missing) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("Collider velocity attribute is missing; using a static collider"));
  }
  if (stats.collider_velocity_invalid_type) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_(
            "Collider velocity must be a point-domain vector attribute; using a static collider"));
  }
  if (stats.collider_thickness_large) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("Collider thickness is large compared with the FLIP grid cell size"));
  }
  if (!stats.pressure_converged) {
    params.error_message_add(NodeWarningType::Warning,
                             TIP_("Pressure solve did not converge. Increase the maximum "
                                  "iterations or reduce the time step"));
  }
  if (!stats.viscosity_converged) {
    params.error_message_add(NodeWarningType::Warning, TIP_("Viscosity solve did not converge"));
  }
}

static void report_profile_if_requested(const geometry::FlipSolverStats &stats)
{
  if (std::getenv("BLENDER_FLIP_PROFILE") == nullptr) {
    return;
  }
  const geometry::FlipPerformanceStats &time = stats.performance;
  std::fprintf(stderr,
               "FLIP_PROFILE particles=%d tiles=%d grid=%dx%dx%d fluid_cells=%d nb_cells=%d "
               "substeps=%d pressure_iterations=%d pressure_residual=%.6g "
               "viscosity_iterations=%d viscosity_residual=%.6g "
               "seeded=%d culled=%d killed_sink=%d killed_domain=%d "
               "total_ms=%.3f bin_ms=%.3f sep_ms=%.3f nb_ms=%.3f reseed_ms=%.3f collider_ms=%.3f "
               "p2g_ms=%.3f extrap_ms=%.3f gravity_ms=%.3f surf_t_ms=%.3f viscosity_ms=%.3f "
               "pressure_build_ms=%.3f pressure_solve_ms=%.3f pressure_project_ms=%.3f "
               "g2p_ms=%.3f advection_ms=%.3f grid_adv_ms=%.3f vdb_io_ms=%.3f output_ms=%.3f "
               "gpu=%d gpu_fallback=%d gpu_ms=%.3f\n",
               stats.particle_count,
               stats.active_tiles,
               stats.grid_x,
               stats.grid_y,
               stats.grid_z,
               stats.fluid_cells,
               stats.narrow_band_cells,
               stats.internal_substeps,
               stats.pressure_iterations,
               stats.pressure_relative_residual,
               stats.viscosity_iterations,
               stats.viscosity_relative_residual,
               stats.particles_seeded,
               stats.particles_culled,
               stats.particles_killed_sink,
               stats.particles_killed_domain,
               time.total_ms,
               time.particle_binning_ms,
               time.separation_ms,
               time.narrow_band_ms,
               time.reseeding_ms,
               time.collider_ms,
               time.p2g_ms,
               time.extrapolation_ms,
               time.gravity_ms,
               time.surface_tension_ms,
               time.viscosity_ms,
               time.pressure_build_ms,
               time.pressure_solve_ms,
               time.pressure_project_ms,
               time.g2p_ms,
               time.advection_ms,
               time.grid_advection_ms,
               time.vdb_io_ms,
               time.output_geometry_ms,
               int(stats.gpu_used),
               int(stats.gpu_fallback),
               time.gpu_ms);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  bke::GeometrySet particles_stream = params.extract_input<bke::GeometrySet>("Particles"_ustr);
  bke::GeometrySet container_stream = params.extract_input<bke::GeometrySet>("Container"_ustr);
  bke::GeometrySet collisions_stream = params.extract_input<bke::GeometrySet>("Collisions"_ustr);
  const bke::GeometrySet boundary_flow = params.extract_input<bke::GeometrySet>(
      "Boundary Flow"_ustr);
  const bke::GeometrySet volume_force = params.extract_input<bke::GeometrySet>(
      "Volume Force"_ustr);

  /* Inline legacy collider inputs. */
  const bke::GeometrySet inline_collider_geo = params.extract_input<bke::GeometrySet>(
      "Colliders"_ustr);
  const bke::GeometrySet inline_prev_collider_geo = params.extract_input<bke::GeometrySet>(
      "Previous Colliders"_ustr);
  const geometry::FlipCollisionMode inline_col_mode =
      params.extract_input<geometry::FlipCollisionMode>("Collision Mode"_ustr);
  const geometry::FlipColliderMotionSource inline_motion_src =
      params.extract_input<geometry::FlipColliderMotionSource>("Motion Source"_ustr);
  const float inline_thickness = std::max(
      params.extract_input<float>("Collider Thickness"_ustr), 0.0f);
  const float inline_friction = std::clamp(
      params.extract_input<float>("Collider Friction"_ustr), 0.0f, 1.0f);
  const std::string inline_vel_attr = params.extract_input<std::string>("Velocity Attribute"_ustr);

  const PointCloud *source_pc = particles_stream.get_pointcloud();
  const Volume *state_vol = particles_stream.get_volume();
  const Volume *boundary_vol = boundary_flow.get_volume();
  const bool has_points = (source_pc != nullptr && source_pc->totpoint > 0);
  const bool has_state_vol = (state_vol != nullptr && BKE_volume_num_grids(state_vol) > 0);
  const bool has_boundary_vol = (boundary_vol != nullptr &&
                                 BKE_volume_num_grids(boundary_vol) > 0);

  geometry::FlipContainerDescriptor container_desc;
  const bool has_container = flip_node_common::read_container_bundle(container_stream,
                                                                     container_desc);

  /* Preserve legacy standalone PointCloud -> FLIP Solver graphs (no Container & no state Volume)
   * in Full-Volume mode so interior particles are never culled into an unexpected Volume. */
  const bool allow_narrow_band = (has_container || has_state_vol);

  float delta_time = 0.0f;
  geometry::FlipSolverSettings settings = extract_settings(
      params, has_container ? &container_desc : nullptr, allow_narrow_band, delta_time);

  auto set_outputs = [&]() {
    params.set_output("Particles"_ustr, std::move(particles_stream));
    params.set_output("Container"_ustr, std::move(container_stream));
    params.set_output("Collisions"_ustr, std::move(collisions_stream));
  };

  if (!has_points && !has_state_vol && !has_boundary_vol && !settings.enable_waterline) {
    if (!particles_stream.is_empty() && !particles_stream.has_pointcloud() &&
        !particles_stream.has_volume())
    {
      params.error_message_add(NodeWarningType::Warning,
                               TIP_("FLIP Solver requires a point cloud, narrow-band volume, or "
                                    "active boundary source"));
    }
    set_outputs();
    return;
  }

  if (!settings_are_valid(settings, delta_time)) {
    params.error_message_add(NodeWarningType::Warning,
                             TIP_("FLIP Solver has an invalid numeric parameter or domain"));
    set_outputs();
    return;
  }

  /* Assemble collider input (preferring Stream 2 `Collisions`, falling back to inline panel). */
  geometry::FlipColliderInput collider_input;
  const bool has_stream_collisions = (collisions_stream.has_volume() ||
                                      collisions_stream.has_mesh());
  bool use_collider = false;
  if (has_stream_collisions) {
    collider_input.collision_volume = collisions_stream.get_volume();
    collider_input.current_mesh = collisions_stream.get_mesh();
    collider_input.previous_mesh = nullptr;
    collider_input.velocity_attribute = std::string(geometry::flip_names::attr_velocity);
    collider_input.settings.mode = geometry::FlipCollisionMode::Animated;
    collider_input.settings.motion_source = geometry::FlipColliderMotionSource::VelocityAttribute;
    collider_input.settings.use_volume_collide = (collider_input.collision_volume != nullptr);
    collider_input.settings.use_surface_collide = (collider_input.current_mesh != nullptr);
    collider_input.settings.thickness = inline_thickness;
    collider_input.settings.friction = inline_friction;
    use_collider = true;
  }
  else if (inline_col_mode != geometry::FlipCollisionMode::Disabled) {
    collider_input.current_mesh = inline_collider_geo.get_mesh();
    collider_input.previous_mesh = inline_prev_collider_geo.get_mesh();
    collider_input.velocity_attribute = inline_vel_attr;
    collider_input.settings.mode = inline_col_mode;
    collider_input.settings.motion_source = inline_motion_src;
    collider_input.settings.thickness = inline_thickness;
    collider_input.settings.friction = inline_friction;
    collider_input.settings.use_volume_collide = false;
    collider_input.settings.use_surface_collide = true;
    use_collider = true;
  }

  flip_node_common::FlipStateMetadata state_meta;
  flip_node_common::read_state_bundle(particles_stream, state_meta);

  geometry::FlipParticleData particles = extract_particles(
      source_pc,
      settings,
      state_meta,
      has_container ? StringRef(container_desc.paired_attributes) : StringRef(""));

  geometry::FlipVolumeInputs volumes_in;
  volumes_in.state_volume = state_vol;
  volumes_in.domain_volume = container_stream.get_volume();
  volumes_in.boundary_volume = has_boundary_vol ? boundary_vol : state_vol;
  volumes_in.force_volume = volume_force.get_volume();

  const bool want_output_volume = settings.enable_narrow_band || settings.output_surface_vdb ||
                                  settings.output_velocity_vdb || settings.output_pressure_vdb;
  Volume *out_vol = want_output_volume ? BKE_id_new_nomain<Volume>("FLIP Solver Volume") : nullptr;
  geometry::FlipVolumeOutputs volumes_out;
  volumes_out.output_volume = out_vol;

  geometry::FlipSolverStats stats;
  std::string error;
  const float effective_dt = delta_time * settings.time_scale;
  const bool ok = geometry::flip_solver_step(settings,
                                             particles,
                                             effective_dt,
                                             use_collider ? &collider_input : nullptr,
                                             &volumes_in,
                                             want_output_volume ? &volumes_out : nullptr,
                                             &stats,
                                             error);
  if (!ok) {
    if (out_vol != nullptr) {
      BKE_id_free(nullptr, out_vol);
    }
    if (std::getenv("BLENDER_FLIP_PROFILE") != nullptr) {
      std::fprintf(
          stderr, "FLIP_PROFILE_FAILED gpu=%d reason=%s\n", int(settings.use_gpu), error.c_str());
    }
    params.error_message_add(NodeWarningType::Warning,
                             error.empty() ? TIP_("FLIP solve failed") : error.c_str());
    set_outputs();
    return;
  }

  const timeit::TimePoint output_start = timeit::Clock::now();
  PointCloud *output_pc = build_output_pointcloud(source_pc, particles, settings);
  stats.performance.output_geometry_ms =
      std::chrono::duration<double, std::milli>(timeit::Clock::now() - output_start).count();
  stats.performance.total_ms += stats.performance.output_geometry_ms;

  particles_stream.replace_pointcloud(output_pc);
  if (out_vol != nullptr) {
    if (BKE_volume_num_grids(out_vol) > 0) {
      particles_stream.replace_volume(out_vol);
    }
    else {
      BKE_id_free(nullptr, out_vol);
    }
  }

  state_meta.next_id = particles.next_id;
  state_meta.initialized = true;
  state_meta.sim_frame = particles.sim_frame;
  state_meta.rest_ratio = particles.rest_ratio;
  state_meta.rest2_ratio = particles.rest2_ratio;
  flip_node_common::write_state_bundle(particles_stream, state_meta);

  report_profile_if_requested(stats);
  report_warnings(params, stats);
  if (stats.gpu_fallback && !error.empty()) {
    params.error_message_add(NodeWarningType::Warning, error.c_str());
  }

  set_outputs();
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeFlipSolver"_ustr, GEO_NODE_FLIP_SOLVER);
  ntype.ui_name = "FLIP Solver";
  ntype.ui_description =
      "Advance FLIP/APIC liquid particles and narrow-band OpenVDB fields on CPU or CUDA GPU";
  ntype.enum_name_legacy = "FLIP_SOLVER";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_solver_cc
