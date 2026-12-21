/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geometry_util.hh"
#include "node_geo_flip_world.hh"

namespace blender::nodes::node_geo_flip_surface_tension_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();

  b.add_output<decl::Bundle>("Surface Tension"_ustr)
      .description("FLIP Surface Tension bundle fragment for Join Bundle and FLIP Solver");

  b.add_input<decl::Bool>("Enable"_ustr)
      .default_value(true)
      .description("Enable surface tension forces in the simulation");
  b.add_input<decl::Float>("Surface Tension"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(100.0f)
      .description("Surface tension coefficient driving mean-curvature capillary forces")
      .usage_by_bool("Enable"_ustr, true);

  {
    auto &blur = b.add_panel("Curvature Smoothing"_ustr)
                     .default_closed(true)
                     .description("Optional smoothing of surface curvature prior to applying capillary forces");
    blur.add_input<decl::Float>("Curvature Blur"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_bool("Enable"_ustr, true)
        .description("Enable curvature smoothing before computing capillary forces (values above 0 enable blur)");
    blur.add_input<decl::Float>("Blur Radius"_ustr)
        .default_value(1.0f)
        .min(0.5f)
        .max(8.0f)
        .usage_by_bool("Enable"_ustr, true)
        .description("Kernel radius in grid cells used to smooth surface curvature");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Surface Tension"_ustr)) {
    params.set_default_remaining_outputs();
    return;
  }

  const bool enable = params.extract_input<bool>("Enable"_ustr);
  const float tension = std::max(params.extract_input<float>("Surface Tension"_ustr), 0.0f);
  const float blur = std::clamp(params.extract_input<float>("Curvature Blur"_ustr), 0.0f, 1.0f);
  const float radius = std::max(params.extract_input<float>("Blur Radius"_ustr), 0.5f);

  BundlePtr inner_ptr = Bundle::create();
  Bundle &inner = inner_ptr.ensure_mutable_inplace();
  flip_world::bundle_set_type(inner, "FlipSurfaceTension");
  flip_world::bundle_set_val<bool>(inner, "Enable", SOCK_BOOLEAN, enable);
  flip_world::bundle_set_val<float>(inner, "Surface Tension", SOCK_FLOAT, tension);
  flip_world::bundle_set_val<float>(inner, "Curvature Blur", SOCK_FLOAT, blur);
  flip_world::bundle_set_val<float>(inner, "Blur Radius", SOCK_FLOAT, radius);
  inner.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  flip_world::bundle_set_nested(outer, flip_world::key_surface_tension, std::move(inner_ptr));
  outer.ensure_owns_direct_data();

  params.set_output("Surface Tension"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeFlipSurfaceTension"_ustr, GEO_NODE_FLIP_SURFACE_TENSION);
  ntype.ui_name = "FLIP Surface Tension";
  ntype.ui_description = "Add surface tension forces to FLIP fluid (zero cost when unplugged)";
  ntype.enum_name_legacy = "FLIP_SURFACE_TENSION";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_surface_tension_cc
