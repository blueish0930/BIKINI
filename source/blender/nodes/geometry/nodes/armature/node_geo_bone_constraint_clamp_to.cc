/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_curves.hh"

#include "node_geo_armature_util.hh"

namespace blender::nodes::node_geo_bone_constraint_clamp_to_cc {

namespace ac = blender::geometry::armature_constraints;
namespace anu = blender::nodes::armature_node_util;

static const EnumPropertyItem main_axis_items[] = {
    {int(ac::ClampToAxis::Auto),
     "AUTO",
     0,
     N_("Auto"),
     N_("Automatically choose the main axis based on the curve's longest dimension")},
    {int(ac::ClampToAxis::X), "X", 0, N_("X"), N_("Map the bone's X position along the curve")},
    {int(ac::ClampToAxis::Y), "Y", 0, N_("Y"), N_("Map the bone's Y position along the curve")},
    {int(ac::ClampToAxis::Z), "Z", 0, N_("Z"), N_("Map the bone's Z position along the curve")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  anu::add_constraint_base_sockets(b);
  b.add_input<decl::Geometry>("Curve"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Target curve geometry to clamp bone positions onto");
  b.add_input<decl::Int>("Curve Index"_ustr).default_value(0).min(0)
      .description("Index of the spline in the target Curves geometry to follow");
  b.add_input<decl::Menu>("Main Axis"_ustr)
      .static_items(main_axis_items)
      .default_value(MenuValue(int(ac::ClampToAxis::Auto)))
      .description("Primary axis along which the bone position is projected onto the curve");
  b.add_input<decl::Bool>("Cyclic"_ustr).default_value(false)
      .description("Treat the target curve as a closed loop when clamping");
  anu::add_constraint_propagate_socket(b);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const GeometrySet curve_geo = params.extract_input<GeometrySet>("Curve"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<float> influence_field = params.extract_input<Field<float>>("Influence"_ustr);
  const int curve_index = params.extract_input<int>("Curve Index"_ustr);

  ac::ClampToParams p;
  p.main_axis = ac::ClampToAxis(params.extract_input<MenuValue>("Main Axis"_ustr).value);
  p.cyclic = params.extract_input<bool>("Cyclic"_ustr);
  const bool propagate = params.extract_input<bool>("Propagate to Children"_ustr);

  const Curves *curves_id = curve_geo.get_curves();
  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write();
      armature != nullptr && curves_id != nullptr)
  {
    const bke::CurvesGeometry &curves = curves_id->geometry.wrap();
    anu::apply_per_bone_constraint(
        *armature,
        selection_field,
        influence_field,
        nullptr,
        propagate,
        [&](const int /*bone_i*/, const ac::BoneEvalContext &owner, const float inf) {
          ac::ClampToParams bp = p;
          bp.influence = inf;
          return ac::eval_clamp_to(owner, curves, curve_index, bp);
        });
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneConstraintClampTo"_ustr);
  ntype.ui_name = "Clamp To Constraint";
  ntype.ui_description = "Clamp bone positions onto a target curve";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_constraint_clamp_to_cc
