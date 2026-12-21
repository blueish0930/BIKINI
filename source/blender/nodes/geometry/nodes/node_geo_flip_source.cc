/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_lib_id.hh"
#include "BKE_mesh.h"
#include "BKE_mesh.hh"
#include "BKE_volume.hh"

#include "RNA_enum_types.hh"

#include "GEO_flip_surface.hh"

#include "node_geometry_util.hh"
#include "node_geo_flip_common.hh"
#include "node_geo_flip_world.hh"

namespace blender::nodes::node_geo_flip_source_cc {

static const EnumPropertyItem flip_emit_mode_items[] = {
    {0, "INITIAL_FILL", 0, "Initial Fill", "Seed particles once on frame 1 inside the source geometry"},
    {1, "CONTINUOUS", 0, "Continuous Emitter", "Emit particles and/or apply velocity/pressure inflow every frame"},
    {2, "DRAIN", 0, "Drain (Sink)", "Remove fluid particles entering the sink geometry every frame"},
    {3, "WATER_TANK", 0, "Water Tank", "Fill domain bounds below Water Level once on frame 1"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem flip_boundary_type_items[] = {
    {0, "NONE", 0, "None", "Seed particle geometry without stamping grid boundary VDB"},
    {1, "VELOCITY", 0, "Velocity", "Enforce inflow/boundary velocity inside the source volume"},
    {2, "PRESSURE", 0, "Pressure", "Dirichlet pressure boundary condition inside the source volume"},
    {3, "WATERLINE", 0, "Waterline", "Hydrostatic pressure boundary condition anchored at Water Level"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem flip_fill_method_items[] = {
    {0, "VOLUME", 0, "Volume", "Fill the interior volume uniformly with particles"},
    {1, "SURFACE", 0, "Surface", "Seed a thin shell of particles along the surface"},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem flip_packing_items[] = {
    {int(geometry::FlipPackingMode::JitteredGrid), "JITTERED_GRID", 0, "Jittered Grid", "BCC/jittered grid packing"},
    {int(geometry::FlipPackingMode::Tetrahedral), "TETRAHEDRAL", 0, "Tetrahedral", "Dense tetrahedral lattice packing"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_output<decl::Bundle>("Source"_ustr)
      .description("FLIP Source bundle fragment for Join Bundle and FLIP Solver");
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh,
                       GeometryComponent::Type::PointCloud,
                       GeometryComponent::Type::Volume})
      .description("Mesh, point cloud, or SDF volume defining the fluid source or drain")
      .usage_by_menu("Emit Mode"_ustr, Array<int>({0, 1, 2}));
  b.add_output<decl::Geometry>("Geometry"_ustr)
      .align_with_previous()
      .description("Preview point cloud of seeded particles or drain sink volume");
  b.add_input<decl::Menu>("Emit Mode"_ustr)
      .static_items(flip_emit_mode_items)
      .default_value(MenuValue(0))
      .optional_label()
      .description("When and how fluid particles or drains are applied to the simulation");
  b.add_input<decl::Menu>("Boundary Type"_ustr)
      .static_items(flip_boundary_type_items)
      .default_value(MenuValue(0))
      .optional_label()
      .usage_by_menu("Emit Mode"_ustr, Array<int>({0, 1, 3}))
      .description("Grid velocity or pressure boundary condition stamped by this source");
  b.add_input<decl::Vector>("Velocity"_ustr)
      .default_value(float3(0.0f))
      .usage_by_menu("Emit Mode"_ustr, Array<int>({0, 1, 3}))
      .description("Initial velocity assigned to newly emitted particles and velocity boundaries");
  b.add_input<decl::Float>("Particle Separation"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(10.0f)
      .step(0.005f)
      .description("Particle spacing override (0 = inherit Particle Separation from FLIP Domain)")
      .usage_by_menu("Emit Mode"_ustr, Array<int>({0, 1, 3}));
  b.add_input<decl::Float>("Water Level"_ustr)
      .default_value(1.0f)
      .usage_by_menu("Emit Mode"_ustr, 3)
      .description("Surface Z height used for Water Tank fill and Waterline pressure boundaries");

  {
    auto &nb = b.add_panel("Narrow Band"_ustr)
                   .default_closed(true)
                   .description("Seed particles only within a narrow band near the source surface");
    nb.add_input<decl::Bool>("Enable Narrow Band"_ustr)
        .default_value(false)
        .panel_toggle()
        .description("Seed particles only within a narrow band around the source surface");
    nb.add_input<decl::Float>("Narrow Band Width"_ustr)
        .default_value(3.0f)
        .min(0.5f)
        .max(16.0f)
        .usage_by_panel_toggle()
        .description("Thickness in grid cells of the seeded narrow-band particle shell");
  }

  {
    auto &visc = b.add_panel("Viscosity"_ustr)
                     .default_closed(true)
                     .description("Per-particle kinematic viscosity override for emitted fluid");
    visc.add_input<decl::Bool>("Override Viscosity"_ustr)
        .default_value(false)
        .panel_toggle()
        .description("Assign a custom per-particle viscosity attribute to emitted particles");
    visc.add_input<decl::Float>("Viscosity"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .usage_by_panel_toggle()
        .description("Kinematic viscosity value assigned to particles emitted by this source");
  }

  {
    auto &panel = b.add_panel("Seeding"_ustr)
                      .default_closed(true)
                      .description("Particle lattice packing, jitter, seed, and water tank fallback bounds");
    panel.add_input<decl::Float>("Jitter"_ustr)
        .default_value(0.25f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_menu("Emit Mode"_ustr, Array<int>({0, 1, 3}))
        .description("Random positional perturbation applied to seeded particles relative to spacing");
    panel.add_input<decl::Menu>("Fill Method"_ustr)
        .static_items(flip_fill_method_items)
        .default_value(MenuValue(0))
        .description("Fill the entire source interior or seed only a shell near the surface");
    panel.add_input<decl::Menu>("Packing"_ustr)
        .static_items(flip_packing_items)
        .default_value(MenuValue(int(geometry::FlipPackingMode::JitteredGrid)))
        .description("Lattice pattern used to arrange seeded fluid particles");
    panel.add_input<decl::Int>("Seed"_ustr)
        .default_value(0)
        .description("Random seed controlling particle jitter offset");
    panel.add_input<decl::Vector>("Domain Min"_ustr)
        .default_value(float3(-1.0f, -1.0f, 0.0f))
        .usage_by_menu("Emit Mode"_ustr, 3)
        .description("Fallback minimum domain bounds used for previewing Water Tank geometry");
    panel.add_input<decl::Vector>("Domain Max"_ustr)
        .default_value(float3(1.0f, 1.0f, 2.0f))
        .usage_by_menu("Emit Mode"_ustr, 3)
        .description("Fallback maximum domain bounds used for previewing Water Tank geometry");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet source_raw = params.extract_input<GeometrySet>("Geometry"_ustr);
  const int emit_mode = params.extract_input<MenuValue>("Emit Mode"_ustr).value;
  const int boundary_type = params.extract_input<MenuValue>("Boundary Type"_ustr).value;
  const float3 velocity = params.extract_input<float3>("Velocity"_ustr);
  const float sep_input = std::max(params.extract_input<float>("Particle Separation"_ustr), 0.0f);
  const float jitter = std::clamp(params.extract_input<float>("Jitter"_ustr), 0.0f, 1.0f);
  const float water_level = params.extract_input<float>("Water Level"_ustr);
  const int fill_method = params.extract_input<MenuValue>("Fill Method"_ustr).value;
  const bool enable_nb = params.extract_input<bool>("Enable Narrow Band"_ustr);
  const float nb_width = std::max(params.extract_input<float>("Narrow Band Width"_ustr), 0.5f);
  const bool override_visc = params.extract_input<bool>("Override Viscosity"_ustr);
  const float viscosity = std::max(params.extract_input<float>("Viscosity"_ustr), 0.0f);
  const int packing = params.extract_input<MenuValue>("Packing"_ustr).value;
  const int seed = params.extract_input<int>("Seed"_ustr);
  const float3 dmin = params.extract_input<float3>("Domain Min"_ustr);
  const float3 dmax = params.extract_input<float3>("Domain Max"_ustr);

  const GeometrySet source_geo = flip_node_common::realize_geometry_for_flip(source_raw);
  const std::string source_key = flip_world::make_unique_flip_key(flip_world::prefix_source, params);

  if (params.output_is_required("Source"_ustr)) {
    BundlePtr inner_ptr = Bundle::create();
    Bundle &inner = inner_ptr.ensure_mutable_inplace();
    flip_world::bundle_set_type(inner, "FlipSource");
    flip_world::bundle_set_val<std::string>(inner, "Source Key", SOCK_STRING, source_key);
    flip_world::bundle_set_val<GeometrySet>(inner, "Geometry", SOCK_GEOMETRY, source_geo);
    flip_world::bundle_set_val<int>(inner, "Emit Mode", SOCK_INT, emit_mode);
    flip_world::bundle_set_val<int>(inner, "Boundary Type", SOCK_INT, boundary_type);
    flip_world::bundle_set_val<float3>(inner, "Velocity", SOCK_VECTOR, velocity);
    flip_world::bundle_set_val<float>(inner, "Particle Separation", SOCK_FLOAT, sep_input);
    flip_world::bundle_set_val<float>(inner, "Jitter", SOCK_FLOAT, jitter);
    flip_world::bundle_set_val<float>(inner, "Water Level", SOCK_FLOAT, water_level);
    flip_world::bundle_set_val<int>(inner, "Fill Method", SOCK_INT, fill_method);
    flip_world::bundle_set_val<bool>(inner, "Enable Narrow Band", SOCK_BOOLEAN, enable_nb);
    flip_world::bundle_set_val<float>(inner, "Narrow Band Width", SOCK_FLOAT, nb_width);
    flip_world::bundle_set_val<bool>(inner, "Override Viscosity", SOCK_BOOLEAN, override_visc);
    flip_world::bundle_set_val<float>(inner, "Viscosity", SOCK_FLOAT, viscosity);
    flip_world::bundle_set_val<int>(inner, "Packing", SOCK_INT, packing);
    flip_world::bundle_set_val<int>(inner, "Seed", SOCK_INT, seed);
    flip_world::bundle_set_val<float3>(inner, "Domain Min", SOCK_VECTOR, dmin);
    flip_world::bundle_set_val<float3>(inner, "Domain Max", SOCK_VECTOR, dmax);
    inner.ensure_owns_direct_data();

    BundlePtr outer_ptr = Bundle::create();
    Bundle &outer = outer_ptr.ensure_mutable_inplace();
    flip_world::bundle_set_nested(outer, source_key, std::move(inner_ptr));
    outer.ensure_owns_direct_data();
    params.set_output("Source"_ustr, std::move(outer_ptr));
  }

  if (params.output_is_required("Geometry"_ustr)) {
    const float effective_sep = (sep_input > 1.0e-5f) ? sep_input : 0.03f;
    if (emit_mode == 2) {
      /* Drain (Sink): output a boundary sink volume or mesh. */
      if (source_geo.is_empty()) {
        params.set_output("Geometry"_ustr, GeometrySet());
      }
      else {
        geometry::FlipBoundaryParams bp;
        bp.enable = true;
        bp.role = geometry::FlipBoundaryRole::Sink;
        bp.voxel_size = effective_sep * 2.0f;
        Volume *vol = BKE_id_new_nomain<Volume>("FLIP Sink Volume");
        std::string err;
        if (!geometry::flip_merge_boundary_volumes(bp, source_geo, *vol, err)) {
          BKE_id_free(nullptr, vol);
          if (!err.empty()) {
            params.error_message_add(NodeWarningType::Warning, err.c_str());
          }
          params.set_output("Geometry"_ustr, GeometrySet());
        }
        else {
          GeometrySet out;
          out.replace_volume(vol);
          params.set_output("Geometry"_ustr, std::move(out));
        }
      }
    }
    else {
      geometry::FlipSourceParams sp;
      sp.mode = (emit_mode == 3) ? geometry::FlipSourceMode::WaterTank :
                                   geometry::FlipSourceMode::Geometry;
      sp.packing = geometry::FlipPackingMode(packing);
      sp.particle_separation = effective_sep;
      sp.grid_scale = 2.0f;
      sp.radius_scale = 1.2f;
      sp.domain_min = dmin;
      sp.domain_max = dmax;
      sp.water_level = water_level;
      sp.subtract_collisions = true;
      sp.jitter = jitter;
      sp.narrow_band_shell = enable_nb || (fill_method == 1);
      sp.narrow_band_width = (fill_method == 1 && !enable_nb) ? 1.5f : nb_width;
      sp.seed = uint32_t(seed);
      sp.initial_velocity = velocity;
      sp.override_viscosity = override_visc;
      sp.viscosity = viscosity;
      sp.enable_id = true;

      GeometrySet out;
      int64_t next_id = 1;
      std::string err;
      if (!geometry::flip_build_source_geometry(
              sp, nullptr, &source_geo, nullptr, nullptr, next_id, out, err))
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
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeFlipSource"_ustr, GEO_NODE_FLIP_SOURCE);
  ntype.ui_name = "FLIP Source";
  ntype.ui_description =
      "Seed initial FLIP fluid particles, continuous emitters, or drains into a World bundle or point cloud";
  ntype.enum_name_legacy = "FLIP_SOURCE";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_source_cc
