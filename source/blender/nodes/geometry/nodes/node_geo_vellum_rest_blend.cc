/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_enum_types.hh"

#include "node_geo_vellum_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_vellum_rest_blend_cc {

static const EnumPropertyItem rest_blend_sample_mode_items[] = {
    {0,
     "VERTEX_INDEX",
     0,
     N_("Vertex Index"),
     N_("Match target positions 1-to-1 by vertex index (fast, requires matching topology)")},
    {1,
     "CLOSEST_SURFACE",
     0,
     N_("Closest Surface"),
     N_("Sample the closest point on Target Geometry triangles via BVH (works across different "
        "topologies)")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();

  /* Output above all inputs (World != first input Enable). */
  b.add_output<decl::Bundle>("World"_ustr)
      .bundle_type(vellum_bundles::vellum_world_bundle_type())
      .description(
          "Vellum Rest Blend effector bundle for Vellum Solver Effectors input inside a Simulation "
          "Zone");

  b.add_input<decl::Bool>("Enable"_ustr)
      .default_value(true)
      .description("Enable or disable rest-shape blending on this frame");
  b.add_input<decl::Geometry>("Target Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::Curve})
      .description(
          "Target mesh or curves whose vertex positions define the new rest lengths and bend "
          "angles");
  b.add_input<decl::String>("Body Tag"_ustr)
      .default_value("")
      .description("Target Vellum body tag to blend (empty applies to matching bodies)");
  b.add_input<decl::Menu>("Sample Mode"_ustr)
      .static_items(rest_blend_sample_mode_items)
      .default_value(MenuValue(0))
      .optional_label()
      .usage_by_bool("Enable"_ustr, true)
      .description(
          "How target positions are sampled from Target Geometry: 1-to-1 Vertex Index or BVH "
          "Closest Surface");
  b.add_input<decl::Float>("Blend"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .usage_by_bool("Enable"_ustr, true)
      .description(
          "Blend factor per frame moving constraint rest lengths and angles toward Target "
          "Geometry");

  {
    auto &opts = b.add_panel("Options"_ustr)
                     .default_closed(true)
                     .description("Select which rest-state properties are blended toward target");
    opts.add_input<decl::Bool>("Update Edge Lengths"_ustr)
        .default_value(true)
        .usage_by_bool("Enable"_ustr, true)
        .description("Update stretch edge rest lengths from the blended rest positions");
    opts.add_input<decl::Bool>("Update Bend Angles"_ustr)
        .default_value(true)
        .usage_by_bool("Enable"_ustr, true)
        .description("Update dihedral bending rest angles from the blended rest positions");
    opts.add_input<decl::Bool>("Blend Positions"_ustr)
        .default_value(false)
        .usage_by_bool("Enable"_ustr, true)
        .description(
            "Also gently pull live simulated positions toward Target Geometry for direct shape "
            "morphing");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("World"_ustr)) {
    return;
  }

  const std::string key = vellum_world::make_unique_vellum_key(
      vellum_world::prefix_property, params);
  const GeometrySet target_geo = vellum_world::realize_geometry_for_vellum(
      params.extract_input<GeometrySet>("Target Geometry"_ustr));

  BundlePtr inner_ptr = Bundle::create();
  Bundle &in = inner_ptr.ensure_mutable_inplace();
  vellum_world::bundle_set_type(in, "VellumProperty");
  vellum_world::bundle_set_val<bool>(
      in, "Enable", SOCK_BOOLEAN, params.extract_input<bool>("Enable"_ustr));
  vellum_world::bundle_set_val<std::string>(
      in, "Body Tag", SOCK_STRING, params.extract_input<std::string>("Body Tag"_ustr));
  vellum_world::bundle_set_val<bool>(in, "Set Rest Blend", SOCK_BOOLEAN, true);
  vellum_world::bundle_set_val<GeometrySet>(
      in, "Rest Blend Geometry", SOCK_GEOMETRY, target_geo);
  vellum_world::bundle_set_val<float>(
      in,
      "Rest Blend Weight",
      SOCK_FLOAT,
      std::clamp(params.extract_input<float>("Blend"_ustr), 0.0f, 1.0f));
  vellum_world::bundle_set_val<int>(
      in,
      "Rest Blend Sample Mode",
      SOCK_INT,
      params.extract_input<MenuValue>("Sample Mode"_ustr).value);
  vellum_world::bundle_set_val<bool>(in,
                                     "Rest Blend Edges",
                                     SOCK_BOOLEAN,
                                     params.extract_input<bool>("Update Edge Lengths"_ustr));
  vellum_world::bundle_set_val<bool>(in,
                                     "Rest Blend Bends",
                                     SOCK_BOOLEAN,
                                     params.extract_input<bool>("Update Bend Angles"_ustr));
  vellum_world::bundle_set_val<bool>(in,
                                     "Rest Blend Positions",
                                     SOCK_BOOLEAN,
                                     params.extract_input<bool>("Blend Positions"_ustr));
  in.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  vellum_world::bundle_set_nested(outer, key, std::move(inner_ptr));
  outer.ensure_owns_direct_data();
  params.set_output("World"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeVellumRestBlend"_ustr);
  ntype.ui_name = "Vellum Rest Blend";
  ntype.ui_description =
      "Smoothly morph Vellum constraint rest lengths and dihedral bend angles toward an animated "
      "Target Geometry per frame inside a Simulation Zone";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.default_width = 210;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_rest_blend_cc
