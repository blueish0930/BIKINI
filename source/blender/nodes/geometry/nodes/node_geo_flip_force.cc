/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_enum_types.hh"

#include "node_geometry_util.hh"
#include "node_geo_flip_world.hh"

namespace blender::nodes::node_geo_flip_force_cc {

static const EnumPropertyItem flip_force_mode_items[] = {
    {0, "GRAVITY", 0, "Gravity & Drag", "Uniform gravity vector, velocity drag, and vorticity confinement"},
    {1, "CUSTOM_FIELD", 0, "Custom Field", "Evaluate a procedural vector field force per fluid particle"},
    {2, "VOLUME_FORCE", 0, "Volume Force", "Sample an external force/velocity Volume VDB field"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Bool>("Enable"_ustr)
      .default_value(true)
      .description("Enable this force contribution");
  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(flip_force_mode_items)
      .default_value(MenuValue(0))
      .description("Type of force applied to the fluid simulation");
  b.add_input<decl::Vector>("Gravity"_ustr)
      .default_value(float3(0.0f, 0.0f, -9.81f))
      .usage_by_menu("Mode"_ustr, 0)
      .description("Uniform gravitational acceleration vector");
  b.add_input<decl::Float>("Drag"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(50.0f)
      .usage_by_menu("Mode"_ustr, 0)
      .description("Linear velocity damping coefficient applied during the step");
  b.add_input<decl::Float>("Vorticity Confinement"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(20.0f)
      .usage_by_menu("Mode"_ustr, 0)
      .description("Strength of vorticity confinement restoring swirling detail lost to numerical dissipation");
  b.add_input<decl::Vector>("Custom Force"_ustr)
      .default_value(float3(0.0f))
      .structure_type(StructureType::Dynamic)
      .usage_by_menu("Mode"_ustr, 1)
      .description("Procedural acceleration vector field evaluated on each particle");
  b.add_input<decl::Geometry>("Volume Force"_ustr)
      .supported_type(GeometryComponent::Type::Volume)
      .usage_by_menu("Mode"_ustr, 2)
      .description("Volume containing an external force or velocity vector grid");
  b.add_input<decl::Float>("Strength"_ustr)
      .default_value(1.0f)
      .min(-1000.0f)
      .max(1000.0f)
      .description("Scale multiplier for Custom Field or Volume Force");

  b.add_output<decl::Bundle>("Force"_ustr)
      .description("FLIP Force bundle fragment for Join Bundle and FLIP Solver");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Force"_ustr)) {
    params.set_default_remaining_outputs();
    return;
  }

  const bool enable = params.extract_input<bool>("Enable"_ustr);
  const int mode = params.extract_input<MenuValue>("Mode"_ustr).value;
  const float3 gravity = params.extract_input<float3>("Gravity"_ustr);
  const float drag = std::max(params.extract_input<float>("Drag"_ustr), 0.0f);
  const float vorticity = std::max(params.extract_input<float>("Vorticity Confinement"_ustr), 0.0f);
  SocketValueVariant custom_force = params.extract_input<SocketValueVariant>("Custom Force"_ustr);
  GeometrySet volume_force = params.extract_input<GeometrySet>("Volume Force"_ustr);
  const float strength = params.extract_input<float>("Strength"_ustr);

  BundlePtr inner_ptr = Bundle::create();
  Bundle &inner = inner_ptr.ensure_mutable_inplace();
  flip_world::bundle_set_type(inner, "FlipForce");
  flip_world::bundle_set_val<bool>(inner, "Enable", SOCK_BOOLEAN, enable);
  flip_world::bundle_set_val<int>(inner, "Mode", SOCK_INT, mode);
  flip_world::bundle_set_val<float3>(inner, "Gravity", SOCK_VECTOR, gravity);
  flip_world::bundle_set_val<float>(inner, "Drag", SOCK_FLOAT, drag);
  flip_world::bundle_set_val<float>(inner, "Vorticity Confinement", SOCK_FLOAT, vorticity);
  flip_world::bundle_set_variant(inner, "Custom Force", SOCK_VECTOR, std::move(custom_force));
  flip_world::bundle_set_val<GeometrySet>(inner, "Volume Force", SOCK_GEOMETRY, volume_force);
  flip_world::bundle_set_val<float>(inner, "Strength", SOCK_FLOAT, strength);
  inner.ensure_owns_direct_data();

  const std::string key = flip_world::make_unique_flip_key(flip_world::prefix_force, params);
  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  flip_world::bundle_set_nested(outer, key, std::move(inner_ptr));
  outer.ensure_owns_direct_data();

  params.set_output("Force"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeFlipForce"_ustr, GEO_NODE_FLIP_FORCE);
  ntype.ui_name = "FLIP Force";
  ntype.ui_description =
      "Add gravity, drag, vorticity confinement, custom field forces, or volume forces (stackable via Join Bundle)";
  ntype.enum_name_legacy = "FLIP_FORCE";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_force_cc
