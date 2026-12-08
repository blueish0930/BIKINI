/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLT_translation.hh"

#include "RNA_types.hh"

#include "GEO_armature_motionclip.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_motionclip_update_cc {

namespace mc = blender::geometry::motionclip;

static const EnumPropertyItem update_mode_items[] = {
    {int(mc::MotionClipUpdateMode::PositionOnly),
     "POSITION",
     0,
     N_("Position"),
     N_("Update bone head positions from the edited curve positions while preserving rotation "
        "and scale")},
    {int(mc::MotionClipUpdateMode::Transform),
     "TRANSFORM",
     0,
     N_("Transform"),
     N_("Update full bone transforms from the edited curve's clip_transform attribute")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("MotionClip"_ustr)
      .description("Base MotionClip to update");
  b.add_output<decl::Geometry>("MotionClip"_ustr)
      .align_with_previous()
      .description("Updated MotionClip geometry");
  b.add_input<decl::Geometry>("Curves"_ustr)
      .description("Edited per-bone motion trail curves (from MotionClip Extract)");
  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(update_mode_items)
      .default_value(MenuValue(int(mc::MotionClipUpdateMode::PositionOnly)))
      .description("Whether to apply edited curve positions or full clip_transform matrices");
  b.add_input<decl::Float>("Factor"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Blend weight of the curve edits onto the MotionClip");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet clip_geo = params.extract_input<GeometrySet>("MotionClip"_ustr);
  const GeometrySet curves_geo = params.extract_input<GeometrySet>("Curves"_ustr);
  const auto mode = mc::MotionClipUpdateMode(params.extract_input<MenuValue>("Mode"_ustr).value);
  const float factor = params.extract_input<float>("Factor"_ustr);

  GeometrySet result = mc::update_motionclip_from_curves(clip_geo, curves_geo, mode, factor);
  params.set_output("MotionClip"_ustr, std::move(result));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeMotionClipUpdate"_ustr);
  ntype.ui_name = "MotionClip Update";
  ntype.ui_description = "Write edited motion trail curves back into a MotionClip";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_motionclip_update_cc
