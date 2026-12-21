/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_enum_types.hh"

#include "node_geo_pyro_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_pyro_source_cc {

static const EnumPropertyItem source_shape_items[] = {
    {0, "AUTO", 0, N_("Geometry"), N_("Emit from input PointCloud, Mesh, or Volume")},
    {1, "SPHERE", 0, N_("Sphere"), N_("Parametric ellipsoid emitter")},
    {2, "BOX", 0, N_("Box"), N_("Parametric box emitter")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem source_mode_items[] = {
    {0, "ADD", 0, N_("Add"), N_("Accumulate emitted smoke, heat, fuel, and velocity")},
    {1, "MAXIMUM", 0, N_("Maximum"), N_("Take the maximum of existing field and source")},
    {2, "SET", 0, N_("Set"), N_("Blend/overwrite fields toward source targets")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_output<decl::Bundle>("Source"_ustr)
      .description("Emitter configuration bundle to join into the Pyro World");
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh,
                       GeometryComponent::Type::PointCloud,
                       GeometryComponent::Type::Volume})
      .description("Emitter PointCloud, Mesh, or OpenVDB Volume")
      .usage_by_menu("Shape"_ustr, 0);
  b.add_output<decl::Geometry>("Geometry"_ustr)
      .align_with_previous()
      .description("Realized emitter geometry passed through for visualization or chaining");
  b.add_input<decl::Bool>("Enable"_ustr)
      .default_value(true)
      .description("Enable this emitter in the simulation");
  b.add_input<decl::Menu>("Shape"_ustr)
      .static_items(source_shape_items)
      .default_value(MenuValue(0))
      .optional_label()
      .description("Emitter shape type: input Geometry, parametric Sphere, or parametric Box")
      .usage_by_bool("Enable"_ustr, true);
  b.add_input<decl::Vector>("Center"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.4f))
      .subtype(PROP_XYZ)
      .description("Center position of the parametric Sphere or Box emitter in world space")
      .usage_by_menu("Shape"_ustr, Array<int>({1, 2}));
  b.add_input<decl::Vector>("Radius"_ustr)
      .default_value(float3(0.35f, 0.35f, 0.35f))
      .min(0.01f)
      .subtype(PROP_XYZ)
      .description("Half-extents (semi-axes) of the parametric Sphere or Box emitter along each axis")
      .usage_by_menu("Shape"_ustr, Array<int>({1, 2}));
  b.add_input<decl::Bool>("Continuous"_ustr)
      .default_value(true)
      .description("Emit every step when enabled, or only initialize on frame 1/reset")
      .usage_by_bool("Enable"_ustr, true);

  {
    auto &fields = b.add_panel("Fields"_ustr)
                       .default_closed(true)
                       .description("Scalar field quantities and blend mode injected by this emitter");
    fields.add_input<decl::Menu>("Emission Mode"_ustr)
        .static_items(source_mode_items)
        .default_value(MenuValue(0))
        .optional_label()
        .description("How emitted values combine with existing simulation fields")
        .usage_by_bool("Enable"_ustr, true);
    fields.add_input<decl::Float>("Density"_ustr)
        .default_value(1.5f)
        .min(0.0f)
        .max(100.0f)
        .description("Amount of smoke density emitted")
        .usage_by_bool("Enable"_ustr, true);
    fields.add_input<decl::Float>("Temperature"_ustr)
        .default_value(2.5f)
        .min(0.0f)
        .max(100.0f)
        .description("Amount of thermal heat emitted")
        .usage_by_bool("Enable"_ustr, true);
    fields.add_input<decl::Float>("Fuel"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(100.0f)
        .description("Amount of combustible fuel emitted")
        .usage_by_bool("Enable"_ustr, true);
    fields.add_input<decl::Float>("Flame"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(100.0f)
        .description("Amount of visible flame intensity emitted")
        .usage_by_bool("Enable"_ustr, true);
    fields.add_input<decl::Float>("Divergence"_ustr)
        .default_value(0.0f)
        .min(-50.0f)
        .max(50.0f)
        .description("Velocity divergence injected to create volumetric expansion or suction")
        .usage_by_bool("Enable"_ustr, true);
  }

  {
    auto &vel = b.add_panel("Velocity"_ustr)
                    .default_closed(true)
                    .description("Directional and outward radial velocity imparted by this emitter");
    vel.add_input<decl::Vector>("Velocity"_ustr)
        .default_value(float3(0.0f, 0.0f, 0.5f))
        .description("Constant velocity vector imparted to emitted fluid")
        .usage_by_bool("Enable"_ustr, true);
    vel.add_input<decl::Float>("Radial Speed"_ustr)
        .default_value(0.0f)
        .min(-50.0f)
        .max(100.0f)
        .description("Outward radial speed from the emitter center (negative pulls inward)")
        .usage_by_bool("Enable"_ustr, true);
  }

  {
    auto &adv = b.add_panel("Shape Options"_ustr)
                    .default_closed(true)
                    .description("Edge falloff and surface shell emission controls");
    adv.add_input<decl::Float>("Falloff"_ustr)
        .default_value(0.35f)
        .min(0.01f)
        .max(0.99f)
        .subtype(PROP_FACTOR)
        .description("Normalized edge feathering width controlling smooth fade near the emitter boundary")
        .usage_by_menu("Shape"_ustr, Array<int>({1, 2}));
    adv.add_input<decl::Float>("Shell Thickness"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .description("Thickness of the hollow surface shell for emitters (0 fills the entire interior)")
        .usage_by_menu("Shape"_ustr, Array<int>({1, 2}));
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet raw_geo = params.extract_input<GeometrySet>("Geometry"_ustr);
  const GeometrySet geo = pyro_world::realize_geometry_for_pyro(raw_geo);
  const std::string src_key = pyro_world::make_unique_pyro_key(pyro_world::prefix_source, params);

  if (params.output_is_required("Source"_ustr)) {
    BundlePtr inner_ptr = Bundle::create();
    Bundle &inner = inner_ptr.ensure_mutable_inplace();
    pyro_world::bundle_set_type(inner, "PyroSource");
    pyro_world::bundle_set_val<std::string>(inner, "Source Key", SOCK_STRING, src_key);
    pyro_world::bundle_set_val<GeometrySet>(inner, "Geometry", SOCK_GEOMETRY, geo);
    pyro_world::bundle_set_val<bool>(
        inner, "Enable", SOCK_BOOLEAN, params.extract_input<bool>("Enable"_ustr));
    pyro_world::bundle_set_val<int>(
        inner, "Shape", SOCK_INT, params.extract_input<MenuValue>("Shape"_ustr).value);
    pyro_world::bundle_set_val<int>(
        inner, "Emission Mode", SOCK_INT, params.extract_input<MenuValue>("Emission Mode"_ustr).value);
    pyro_world::bundle_set_val<bool>(
        inner, "Continuous", SOCK_BOOLEAN, params.extract_input<bool>("Continuous"_ustr));
    pyro_world::bundle_set_val<float3>(
        inner, "Center", SOCK_VECTOR, params.extract_input<float3>("Center"_ustr));
    pyro_world::bundle_set_val<float3>(
        inner,
        "Radius",
        SOCK_VECTOR,
        math::max(params.extract_input<float3>("Radius"_ustr), float3(0.01f)));
    pyro_world::bundle_set_val<float>(
        inner, "Density", SOCK_FLOAT, params.extract_input<float>("Density"_ustr));
    pyro_world::bundle_set_val<float>(
        inner, "Temperature", SOCK_FLOAT, params.extract_input<float>("Temperature"_ustr));
    pyro_world::bundle_set_val<float>(
        inner, "Fuel", SOCK_FLOAT, params.extract_input<float>("Fuel"_ustr));
    pyro_world::bundle_set_val<float>(
        inner, "Flame", SOCK_FLOAT, params.extract_input<float>("Flame"_ustr));
    pyro_world::bundle_set_val<float>(
        inner, "Divergence", SOCK_FLOAT, params.extract_input<float>("Divergence"_ustr));
    pyro_world::bundle_set_val<float3>(
        inner, "Velocity", SOCK_VECTOR, params.extract_input<float3>("Velocity"_ustr));
    pyro_world::bundle_set_val<float>(
        inner, "Radial Speed", SOCK_FLOAT, params.extract_input<float>("Radial Speed"_ustr));
    pyro_world::bundle_set_val<float>(inner, "Noise Amount", SOCK_FLOAT, 0.0f);
    pyro_world::bundle_set_val<float>(inner, "Noise Scale", SOCK_FLOAT, 1.0f);
    pyro_world::bundle_set_val<float>(inner, "Noise Speed", SOCK_FLOAT, 0.0f);
    pyro_world::bundle_set_val<float>(inner, "Seed", SOCK_FLOAT, 0.0f);
    pyro_world::bundle_set_val<float>(
        inner, "Falloff", SOCK_FLOAT, params.extract_input<float>("Falloff"_ustr));
    pyro_world::bundle_set_val<float>(
        inner, "Shell Thickness", SOCK_FLOAT, params.extract_input<float>("Shell Thickness"_ustr));
    inner.ensure_owns_direct_data();

    BundlePtr outer_ptr = Bundle::create();
    Bundle &outer = outer_ptr.ensure_mutable_inplace();
    pyro_world::bundle_set_nested(outer, src_key, std::move(inner_ptr));
    outer.ensure_owns_direct_data();
    params.set_output("Source"_ustr, std::move(outer_ptr));
  }

  if (params.output_is_required("Geometry"_ustr)) {
    params.set_output("Geometry"_ustr, geo);
  }
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodePyroSource"_ustr, GEO_NODE_PYRO_SOURCE);
  ntype.ui_name = "Pyro Source";
  ntype.ui_description =
      "Emit smoke, heat, fuel, flame, divergence, and velocity from 3D geometry or parametric shapes";
  ntype.enum_name_legacy = "PYRO_SOURCE";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_pyro_source_cc
