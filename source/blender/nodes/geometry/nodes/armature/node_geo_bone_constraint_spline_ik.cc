/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_curves.hh"

#include "node_geo_armature_util.hh"

namespace blender::nodes::node_geo_bone_constraint_spline_ik_cc {

namespace ac = blender::geometry::armature_constraints;
namespace anu = blender::nodes::armature_node_util;

static const EnumPropertyItem y_scale_items[] = {
    {int(ac::SplineIKYScaleMode::FitCurve),
     "FIT_CURVE",
     0,
     N_("Fit Curve"),
     N_("Scale the bones to fit the entire length of the curve")},
    {int(ac::SplineIKYScaleMode::BoneOriginal),
     "BONE_ORIGINAL",
     0,
     N_("Bone Original"),
     N_("Use the original Y scale of the bone")},
    {int(ac::SplineIKYScaleMode::None),
     "NONE",
     0,
     N_("None"),
     N_("Do not scale bones along the Y axis")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem xz_scale_items[] = {
    {int(ac::SplineIKXZScaleMode::None),
     "NONE",
     0,
     N_("None"),
     N_("Do not scale bones along the X and Z axes")},
    {int(ac::SplineIKXZScaleMode::BoneOriginal),
     "BONE_ORIGINAL",
     0,
     N_("Bone Original"),
     N_("Use the original X and Z scale of the bone")},
    {int(ac::SplineIKXZScaleMode::InverseScale),
     "INVERSE_SCALE",
     0,
     N_("Inverse Scale"),
     N_("Scale X and Z inversely proportional to the Y axis scale")},
    {int(ac::SplineIKXZScaleMode::VolumePreserve),
     "VOLUME_PRESERVE",
     0,
     N_("Volume Preservation"),
     N_("Adjust X and Z axis scale to preserve bone volume with bulge limits")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  anu::add_constraint_base_sockets(b);
  b.add_input<decl::Geometry>("Curve"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Target curve geometry that the bone chain conforms to");
  b.add_input<decl::Int>("Curve Index"_ustr).default_value(0).min(0)
      .description("Index of the spline in the target Curves geometry to follow");
  b.add_input<decl::Int>("Chain Length"_ustr)
      .default_value(0)
      .min(0)
      .description("Number of bones in the Spline IK chain (0 = full chain to root)");
  b.add_input<decl::Bool>("Even Divisions"_ustr).default_value(false)
      .description("Distribute chain bones evenly along the curve regardless of rest lengths");
  b.add_input<decl::Bool>("Chain Offset"_ustr).default_value(false)
      .description("Preserve the bone chain's initial offset from the curve start");
  b.add_input<decl::Menu>("Y Scale Mode"_ustr)
      .static_items(y_scale_items)
      .default_value(MenuValue(int(ac::SplineIKYScaleMode::FitCurve)))
      .description("How bone lengths along +Y adapt to the curve length");
  b.add_input<decl::Menu>("XZ Scale Mode"_ustr)
      .static_items(xz_scale_items)
      .default_value(MenuValue(int(ac::SplineIKXZScaleMode::None)))
      .description("How bone cross-section scale (X/Z) compensates for stretching");
  b.add_input<decl::Float>("Bulge"_ustr).default_value(1.0f).min(0.0f)
      .description("Volume-preservation bulge factor when bones stretch or squash");
  b.add_input<decl::Bool>("Use Bulge Min"_ustr).default_value(false)
      .description("Clamp minimum bulge scale factor");
  b.add_input<decl::Float>("Bulge Min"_ustr).default_value(0.0f).min(0.0f)
      .description("Minimum allowed bulge scale multiplier");
  b.add_input<decl::Bool>("Use Bulge Max"_ustr).default_value(false)
      .description("Clamp maximum bulge scale factor");
  b.add_input<decl::Float>("Bulge Max"_ustr).default_value(100.0f).min(0.0f)
      .description("Maximum allowed bulge scale multiplier");
  anu::add_constraint_propagate_socket(b);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const GeometrySet curve_geo = params.extract_input<GeometrySet>("Curve"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<float> influence_field = params.extract_input<Field<float>>("Influence"_ustr);
  const int curve_index = params.extract_input<int>("Curve Index"_ustr);

  ac::SplineIKParams p;
  p.chain_length = params.extract_input<int>("Chain Length"_ustr);
  p.even_divisions = params.extract_input<bool>("Even Divisions"_ustr);
  p.chain_offset = params.extract_input<bool>("Chain Offset"_ustr);
  p.y_scale_mode = ac::SplineIKYScaleMode(
      params.extract_input<MenuValue>("Y Scale Mode"_ustr).value);
  p.xz_scale_mode = ac::SplineIKXZScaleMode(
      params.extract_input<MenuValue>("XZ Scale Mode"_ustr).value);
  p.bulge = params.extract_input<float>("Bulge"_ustr);
  p.use_bulge_min = params.extract_input<bool>("Use Bulge Min"_ustr);
  p.bulge_min = params.extract_input<float>("Bulge Min"_ustr);
  p.use_bulge_max = params.extract_input<bool>("Use Bulge Max"_ustr);
  p.bulge_max = params.extract_input<float>("Bulge Max"_ustr);
  const bool propagate = params.extract_input<bool>("Propagate to Children"_ustr);

  const Curves *curves_id = curve_geo.get_curves();
  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write();
      armature != nullptr && curves_id != nullptr)
  {
    const bke::CurvesGeometry &curves = curves_id->geometry.wrap();
    const int n = armature->bones_num();
    if (n > 0) {
      Array<bool> selection(n);
      Array<float> influence(n);
      {
        const bke::ArmatureFieldContext ctx(*armature);
        fn::FieldEvaluator ev(ctx, n);
        ev.add_with_destination(selection_field, selection.as_mutable_span());
        ev.add_with_destination(influence_field, influence.as_mutable_span());
        ev.evaluate();
      }

      const Span<int> topo = armature->topological_order();
      for (const int tip_i : topo) {
        if (!selection[tip_i] || influence[tip_i] <= 0.0f) {
          continue;
        }
        const Vector<int> chain = anu::collect_bone_chain(*armature, tip_i, p.chain_length);
        if (chain.is_empty()) {
          continue;
        }

        const int cn = int(chain.size());
        Array<float4x4> old_world(cn);
        Array<float4x4> cur_world(cn);
        Array<float4x4> cur_rest(cn);
        const Span<float4x4> worlds = armature->world_transforms();
        const Span<float4x4> rests = armature->rest_transforms();
        for (int i = 0; i < cn; i++) {
          old_world[i] = worlds[chain[i]];
          cur_world[i] = worlds[chain[i]];
          cur_rest[i] = rests[chain[i]];
        }

        ac::SplineIKParams bp = p;
        bp.influence = influence[tip_i];
        ac::eval_spline_ik_chain(
            cur_world.as_mutable_span(), cur_rest.as_span(), curves, curve_index, bp);

        anu::apply_solved_chain_to_armature(
            *armature, chain.as_span(), old_world.as_span(), cur_world.as_span(), propagate);
      }
    }
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneConstraintSplineIK"_ustr);
  ntype.ui_name = "Spline IK Constraint";
  ntype.ui_description = "Align a chain of bones along a target curve";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_constraint_spline_ik_cc
