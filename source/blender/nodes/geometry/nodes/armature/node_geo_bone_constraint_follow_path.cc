/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_curves.hh"

#include "node_geo_armature_util.hh"

namespace blender::nodes::node_geo_bone_constraint_follow_path_cc {

namespace ac = blender::geometry::armature_constraints;
namespace anu = blender::nodes::armature_node_util;

static void node_declare(NodeDeclarationBuilder &b)
{
  anu::add_constraint_base_sockets(b);
  b.add_input<decl::Geometry>("Curve"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Target curve geometry to follow");
  b.add_input<decl::Int>("Curve Index"_ustr).default_value(0).min(0)
      .description("Index of the spline in the target Curves geometry to follow");
  b.add_input<decl::Float>("Offset Factor"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .evaluated_geometry_field()
      .description("Normalized position along the curve (0 = start, 1 = end)");
  b.add_input<decl::Bool>("Follow Curve"_ustr).default_value(true)
      .description("Align bone orientation with the curve tangent and normal");
  b.add_input<decl::Menu>("Forward Axis"_ustr)
      .static_items(anu::constraint_axis_items)
      .default_value(MenuValue(int(ac::ConstraintAxis::PosY)))
      .description("Local bone axis aligned with the curve tangent");
  b.add_input<decl::Menu>("Up Axis"_ustr)
      .static_items(anu::constraint_axis3_items)
      .default_value(MenuValue(int(ac::ConstraintAxis3::Z)))
      .description("Local bone axis aligned with the world or target up direction");
  b.add_input<decl::Bool>("Curve Radius"_ustr).default_value(false)
      .description("Scale bone thickness/size by the sampled curve radius");
  anu::add_constraint_propagate_socket(b);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const GeometrySet curve_geo = params.extract_input<GeometrySet>("Curve"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<float> influence_field = params.extract_input<Field<float>>("Influence"_ustr);
  const Field<float> offset_field = params.extract_input<Field<float>>("Offset Factor"_ustr);
  const int curve_index = params.extract_input<int>("Curve Index"_ustr);

  ac::FollowPathParams p;
  p.follow_curve = params.extract_input<bool>("Follow Curve"_ustr);
  p.forward_axis = ac::ConstraintAxis(params.extract_input<MenuValue>("Forward Axis"_ustr).value);
  p.up_axis = ac::ConstraintAxis3(params.extract_input<MenuValue>("Up Axis"_ustr).value);
  p.use_curve_radius = params.extract_input<bool>("Curve Radius"_ustr);
  const bool propagate = params.extract_input<bool>("Propagate to Children"_ustr);

  const Curves *curves_id = curve_geo.get_curves();
  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write();
      armature != nullptr && curves_id != nullptr)
  {
    const bke::CurvesGeometry &curves = curves_id->geometry.wrap();
    const int n = armature->bones_num();
    if (n > 0) {
      Array<float> offsets(n);
      {
        const bke::ArmatureFieldContext ctx(*armature);
        fn::FieldEvaluator ev(ctx, n);
        ev.add_with_destination(offset_field, offsets.as_mutable_span());
        ev.evaluate();
      }
      anu::apply_per_bone_constraint(
          *armature,
          selection_field,
          influence_field,
          nullptr,
          propagate,
          [&](const int bone_i, const ac::BoneEvalContext &owner, const float inf) {
            ac::FollowPathParams bp = p;
            bp.offset_factor = offsets[bone_i];
            bp.influence = inf;
            return ac::eval_follow_path(owner, curves, curve_index, bp);
          });
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneConstraintFollowPath"_ustr);
  ntype.ui_name = "Follow Path Constraint";
  ntype.ui_description = "Place and orient bones along a target curve";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_constraint_follow_path_cc
