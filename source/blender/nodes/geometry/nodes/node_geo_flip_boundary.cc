/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

#include "BKE_attribute.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_volume.hh"

#include "DNA_mesh_types.h"
#include "DNA_volume_types.h"

#include "GEO_flip_solver.hh"
#include "GEO_flip_surface.hh"

#include "node_geo_flip_common.hh"
#include "node_geo_flip_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_flip_boundary_cc {

static const EnumPropertyItem boundary_role_items[] = {
    {int(geometry::FlipBoundaryRole::Source),
     "SOURCE",
     0,
     N_("Emitter (Source)"),
     N_("Emit liquid particles and enforce velocity or pressure conditions")},
    {int(geometry::FlipBoundaryRole::Sink),
     "SINK",
     0,
     N_("Drain (Sink)"),
     N_("Delete liquid particles inside the region")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem boundary_type_items[] = {
    {int(geometry::FlipBoundaryConditionType::None),
     "NONE",
     0,
     N_("Passive Fill"),
     N_("Emit liquid into unsubmerged air without forcing velocity or pressure")},
    {int(geometry::FlipBoundaryConditionType::Velocity),
     "VELOCITY",
     0,
     N_("Velocity"),
     N_("Continuously emit liquid and enforce target velocity inside the region")},
    {int(geometry::FlipBoundaryConditionType::Pressure),
     "PRESSURE",
     0,
     N_("Pressure"),
     N_("Apply Dirichlet uniform or hydrostatic pressure inside the region")},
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

  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::Volume})
      .description("Mesh or SDF volume defining the emitter, sink, or boundary region");
  b.add_output<decl::Geometry>("Geometry"_ustr)
      .align_with_previous()
      .description("Boundary mesh tagged with boundary attributes or rasterized OpenVDB volume");
  b.add_output<decl::Bundle>("Boundary"_ustr)
      .description("FLIP Boundary bundle fragment for Join Bundle and FLIP Solver");

  b.add_input<decl::Bool>("Enable"_ustr)
      .default_value(true)
      .description("Enable this boundary region");
  b.add_input<decl::Menu>("Role"_ustr)
      .static_items(boundary_role_items)
      .default_value(MenuValue(geometry::FlipBoundaryRole::Source))
      .optional_label()
      .description("Whether the region acts as a fluid emitter or a drain sink");
  b.add_input<decl::Menu>("Boundary Type"_ustr)
      .static_items(boundary_type_items)
      .default_value(MenuValue(geometry::FlipBoundaryConditionType::Velocity))
      .usage_by_menu("Role"_ustr, int(geometry::FlipBoundaryRole::Source))
      .optional_label()
      .description("Grid boundary condition enforced inside the emitter region");

  {
    auto &panel = b.add_panel("Velocity"_ustr)
                      .default_closed(true)
                      .description("Target velocity and surface inflow settings for emitter boundaries");
    panel.add_input<decl::Vector>("Velocity"_ustr)
        .default_value(float3(0.0f))
        .usage_by_menu("Role"_ustr, int(geometry::FlipBoundaryRole::Source))
        .description("Constant velocity vector applied inside the emitter region");
    panel.add_input<decl::Bool>("Inherit Geometry Velocity"_ustr)
        .default_value(true)
        .usage_by_menu("Role"_ustr, int(geometry::FlipBoundaryRole::Source))
        .description("Inherit velocity from moving emitter geometry or its velocity attribute");
    panel.add_input<decl::Float>("Geometry Velocity Scale"_ustr)
        .default_value(1.0f)
        .usage_by_bool("Inherit Geometry Velocity"_ustr, true)
        .description("Multiplier applied to inherited geometry velocity");
    panel.add_input<decl::Float>("Normal Velocity"_ustr)
        .default_value(0.0f)
        .description("Outward speed along grad(SDF) of emitter geometry")
        .usage_by_menu("Role"_ustr, int(geometry::FlipBoundaryRole::Source));
  }
  {
    auto &panel = b.add_panel("Pressure"_ustr)
                      .default_closed(true)
                      .description("Dirichlet pressure boundary settings");
    panel.add_input<decl::Menu>("Pressure Mode"_ustr)
        .static_items(pressure_mode_items)
        .default_value(MenuValue(geometry::FlipPressureBoundaryMode::Uniform))
        .usage_by_menu("Boundary Type"_ustr, int(geometry::FlipBoundaryConditionType::Pressure))
        .optional_label()
        .description("Method used to compute target pressure inside the boundary");
    panel.add_input<decl::Float>("Pressure"_ustr)
        .default_value(1000.0f)
        .description("Target Dirichlet pressure in Pa")
        .usage_by_menu("Pressure Mode"_ustr, int(geometry::FlipPressureBoundaryMode::Uniform));
    panel.add_input<decl::Vector>("Waterline Origin"_ustr)
        .default_value(float3(0.0f))
        .usage_by_menu("Pressure Mode"_ustr, int(geometry::FlipPressureBoundaryMode::Hydrostatic))
        .description("Reference point on the free water surface for hydrostatic depth");
    panel.add_input<decl::Float>("Waterline Offset"_ustr)
        .default_value(0.0f)
        .subtype(PROP_DISTANCE)
        .usage_by_menu("Pressure Mode"_ustr, int(geometry::FlipPressureBoundaryMode::Hydrostatic))
        .description("Signed height offset added to the waterline reference level");
    panel.add_input<decl::Float>("Density"_ustr)
        .default_value(1000.0f)
        .min(1.0e-3f)
        .usage_by_menu("Pressure Mode"_ustr, int(geometry::FlipPressureBoundaryMode::Hydrostatic))
        .description("Fluid mass density used to compute hydrostatic pressure");
    panel.add_input<decl::Vector>("Gravity"_ustr)
        .default_value(float3(0.0f, 0.0f, -9.81f))
        .usage_by_menu("Pressure Mode"_ustr, int(geometry::FlipPressureBoundaryMode::Hydrostatic))
        .description("Gravity vector used to compute hydrostatic pressure depth");
    panel.add_input<decl::Float>("Pressure Band"_ustr)
        .default_value(2.0f)
        .min(0.5f)
        .max(8.0f)
        .description("Erosion band in voxels for pressure surface stability")
        .usage_by_menu("Boundary Type"_ustr, int(geometry::FlipBoundaryConditionType::Pressure));
  }
  {
    auto &panel = b.add_panel("Volume Bake"_ustr)
                      .default_closed(true)
                      .description("Immediate OpenVDB rasterization options");
    panel.add_input<decl::Bool>("Bake to Volume"_ustr)
        .default_value(false)
        .panel_toggle()
        .description(
            "Immediately rasterize to OpenVDB (when off, tags Mesh attributes so Join Geometry "
            "can combine multiple emitters/sinks and FLIP Solver rasterizes at simulation cell "
            "size)");
    panel.add_input<decl::Float>("Voxel Size"_ustr)
        .default_value(0.05f)
        .min(1.0e-4f)
        .subtype(PROP_DISTANCE)
        .usage_by_panel_toggle()
        .description("Voxel size used when baking the boundary directly to an OpenVDB volume");
  }
}

static int compute_boundary_group_id(const geometry::FlipBoundaryParams &p)
{
  uint64_t h = 14695981039346656037ULL;
  auto mix_bytes = [&](const void *ptr, const size_t n) {
    const auto *b = static_cast<const unsigned char *>(ptr);
    for (size_t i = 0; i < n; ++i) {
      h = (h ^ uint64_t(b[i])) * 1099511628211ULL;
    }
  };
  const int role_i = int(p.role);
  const int type_i = int(p.boundary_type);
  const int pmode_i = int(p.pressure_mode);
  const int inh_i = int(p.inherit_geometry_velocity);
  mix_bytes(&role_i, sizeof(role_i));
  mix_bytes(&type_i, sizeof(type_i));
  mix_bytes(&pmode_i, sizeof(pmode_i));
  mix_bytes(&inh_i, sizeof(inh_i));
  mix_bytes(&p.velocity, sizeof(p.velocity));
  mix_bytes(&p.geometry_velocity_scale, sizeof(p.geometry_velocity_scale));
  mix_bytes(&p.normal_velocity, sizeof(p.normal_velocity));
  mix_bytes(&p.pressure, sizeof(p.pressure));
  mix_bytes(&p.waterline_origin, sizeof(p.waterline_origin));
  mix_bytes(&p.waterline_offset, sizeof(p.waterline_offset));
  mix_bytes(&p.density, sizeof(p.density));
  mix_bytes(&p.gravity, sizeof(p.gravity));
  mix_bytes(&p.pressure_band, sizeof(p.pressure_band));
  const int gid = int(h & 0x7FFFFFFFULL);
  return gid == 0 ? 1 : gid;
}

template<typename T>
static void write_face_constant(bke::MutableAttributeAccessor &attrs,
                                const StringRef name,
                                const T &val)
{
  if (auto w = attrs.lookup_or_add_for_write_span<T>(name, bke::AttrDomain::Face)) {
    w.span.fill(val);
    w.finish();
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const bke::GeometrySet raw_geo = params.extract_input<bke::GeometrySet>("Geometry"_ustr);
  bke::GeometrySet boundary_geo = flip_node_common::realize_geometry_for_flip(raw_geo);

  geometry::FlipBoundaryParams bnd_params;
  bnd_params.enable = params.extract_input<bool>("Enable"_ustr);
  bnd_params.role = params.extract_input<geometry::FlipBoundaryRole>("Role"_ustr);
  bnd_params.boundary_type = params.extract_input<geometry::FlipBoundaryConditionType>(
      "Boundary Type"_ustr);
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
  bnd_params.density = std::max(1.0e-3f, params.extract_input<float>("Density"_ustr));
  bnd_params.gravity = params.extract_input<float3>("Gravity"_ustr);
  bnd_params.pressure_band = std::clamp(
      params.extract_input<float>("Pressure Band"_ustr), 0.5f, 8.0f);
  const bool bake_to_volume = params.extract_input<bool>("Bake to Volume"_ustr);
  bnd_params.voxel_size = std::max(1.0e-4f, params.extract_input<float>("Voxel Size"_ustr));

  auto emit_outputs = [&](bke::GeometrySet out_geo) {
    if (params.output_is_required("Boundary"_ustr)) {
      BundlePtr inner_ptr = Bundle::create();
      Bundle &inner = inner_ptr.ensure_mutable_inplace();
      flip_world::bundle_set_type(inner, "FlipBoundary");
      const std::string key = flip_world::make_unique_flip_key(
          flip_world::prefix_boundary, params);
      flip_world::bundle_set_val<std::string>(inner, "Boundary Key", SOCK_STRING, key);
      flip_world::bundle_set_val<bke::GeometrySet>(inner, "Geometry", SOCK_GEOMETRY, out_geo);
      inner.ensure_owns_direct_data();
      BundlePtr outer_ptr = Bundle::create();
      Bundle &outer = outer_ptr.ensure_mutable_inplace();
      flip_world::bundle_set_nested(outer, key, std::move(inner_ptr));
      outer.ensure_owns_direct_data();
      params.set_output("Boundary"_ustr, std::move(outer_ptr));
    }
    if (params.output_is_required("Geometry"_ustr)) {
      params.set_output("Geometry"_ustr, std::move(out_geo));
    }
  };

  if (!bnd_params.enable || boundary_geo.is_empty()) {
    emit_outputs(bke::GeometrySet{});
    return;
  }

  /* Tag Mesh attributes by default so Blender's Join Geometry can combine arbitrary Emitters &
   * Sinks cleanly without dropping overlapping Volume grids; FLIP Solver builds SDFs at dx_sim. */
  if (boundary_geo.has_mesh() && !bake_to_volume && !boundary_geo.has_volume()) {
    Mesh *mesh = boundary_geo.get_mesh_for_write();
    if (mesh != nullptr && mesh->faces_num > 0) {
      bke::MutableAttributeAccessor attrs = mesh->attributes_for_write();
      write_face_constant<int>(attrs, ".flip_bnd_group", compute_boundary_group_id(bnd_params));
      write_face_constant<int>(attrs, ".flip_bnd_role", int(bnd_params.role));
      write_face_constant<int>(attrs, ".flip_bnd_type", int(bnd_params.boundary_type));
      write_face_constant<float3>(attrs, ".flip_bnd_vel", bnd_params.velocity);
      write_face_constant<bool>(
          attrs, ".flip_bnd_inherit_vel", bnd_params.inherit_geometry_velocity);
      write_face_constant<float>(
          attrs, ".flip_bnd_vel_scale", bnd_params.geometry_velocity_scale);
      write_face_constant<float>(attrs, ".flip_bnd_normal_vel", bnd_params.normal_velocity);
      write_face_constant<int>(attrs, ".flip_bnd_p_mode", int(bnd_params.pressure_mode));
      write_face_constant<float>(attrs, ".flip_bnd_pressure", bnd_params.pressure);
      write_face_constant<float3>(attrs, ".flip_bnd_wl_origin", bnd_params.waterline_origin);
      write_face_constant<float>(attrs, ".flip_bnd_wl_offset", bnd_params.waterline_offset);
      write_face_constant<float>(attrs, ".flip_bnd_density", bnd_params.density);
      write_face_constant<float3>(attrs, ".flip_bnd_gravity", bnd_params.gravity);
      write_face_constant<float>(attrs, ".flip_bnd_p_band", bnd_params.pressure_band);
    }
    emit_outputs(std::move(boundary_geo));
    return;
  }

  Volume *vol = BKE_id_new_nomain<Volume>("FLIP Boundary Volume");
  std::string error;
  if (!geometry::flip_merge_boundary_volumes(bnd_params, boundary_geo, *vol, error)) {
    BKE_id_free(nullptr, vol);
    if (!error.empty()) {
      params.error_message_add(NodeWarningType::Warning, error.c_str());
    }
    emit_outputs(bke::GeometrySet{});
    return;
  }
  bke::GeometrySet out;
  out.replace_volume(vol);
  emit_outputs(std::move(out));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeFlipBoundary"_ustr, GEO_NODE_FLIP_BOUNDARY);
  ntype.ui_name = "FLIP Emit / Sink";
  ntype.ui_description =
      "Configure a mesh or volume as a FLIP emitter, drain sink, velocity, or pressure boundary";
  ntype.enum_name_legacy = "FLIP_BOUNDARY";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_boundary_cc
