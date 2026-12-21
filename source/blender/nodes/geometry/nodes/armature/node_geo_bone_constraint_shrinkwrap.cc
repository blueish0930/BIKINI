/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_mesh.hh"

#include "node_geo_armature_util.hh"

namespace blender::nodes::node_geo_bone_constraint_shrinkwrap_cc {

namespace ac = blender::geometry::armature_constraints;
namespace anu = blender::nodes::armature_node_util;

static const EnumPropertyItem shrinkwrap_type_items[] = {
    {int(ac::ShrinkwrapType::NearestSurface),
     "NEAREST_SURFACE",
     0,
     N_("Nearest Surface Point"),
     N_("Shrink the bone to the nearest surface point of the target mesh")},
    {int(ac::ShrinkwrapType::Project),
     "PROJECT",
     0,
     N_("Project"),
     N_("Project the bone along a specified axis onto the target mesh")},
    {int(ac::ShrinkwrapType::NearestVertex),
     "NEAREST_VERTEX",
     0,
     N_("Nearest Vertex"),
     N_("Shrink the bone to the nearest vertex of the target mesh")},
    {int(ac::ShrinkwrapType::TargetNormalProject),
     "TARGET_PROJECT",
     0,
     N_("Target Normal Project"),
     N_("Project to the nearest surface point along the interpolated surface normal")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem wrap_mode_items[] = {
    {int(ac::ShrinkwrapMode::OnSurface),
     "ON_SURFACE",
     0,
     N_("On Surface"),
     N_("Allow movement freely along the target surface with the offset distance")},
    {int(ac::ShrinkwrapMode::Inside),
     "INSIDE",
     0,
     N_("Inside"),
     N_("Keep the bone inside the target mesh volume")},
    {int(ac::ShrinkwrapMode::Outside),
     "OUTSIDE",
     0,
     N_("Outside"),
     N_("Keep the bone outside the target mesh volume")},
    {int(ac::ShrinkwrapMode::OutsideSurface),
     "OUTSIDE_SURFACE",
     0,
     N_("Outside Surface"),
     N_("Keep the bone outside the target mesh plus the offset distance")},
    {int(ac::ShrinkwrapMode::AboveSurface),
     "ABOVE_SURFACE",
     0,
     N_("Above Surface"),
     N_("Offset the bone along the smooth surface normal above the target mesh")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem align_axis_items[] = {
    {int(ac::ShrinkwrapAlignAxis::None),
     "NONE",
     0,
     N_("None"),
     N_("Do not align any bone axis to the surface normal")},
    {int(ac::ShrinkwrapAlignAxis::PosX),
     "POS_X",
     0,
     N_("+X"),
     N_("Align the bone's +X axis to the sampled surface normal")},
    {int(ac::ShrinkwrapAlignAxis::PosY),
     "POS_Y",
     0,
     N_("+Y"),
     N_("Align the bone's +Y axis to the sampled surface normal")},
    {int(ac::ShrinkwrapAlignAxis::PosZ),
     "POS_Z",
     0,
     N_("+Z"),
     N_("Align the bone's +Z axis to the sampled surface normal")},
    {int(ac::ShrinkwrapAlignAxis::NegX),
     "NEG_X",
     0,
     N_("-X"),
     N_("Align the bone's -X axis to the sampled surface normal")},
    {int(ac::ShrinkwrapAlignAxis::NegY),
     "NEG_Y",
     0,
     N_("-Y"),
     N_("Align the bone's -Y axis to the sampled surface normal")},
    {int(ac::ShrinkwrapAlignAxis::NegZ),
     "NEG_Z",
     0,
     N_("-Z"),
     N_("Align the bone's -Z axis to the sampled surface normal")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  anu::add_constraint_base_sockets(b);
  b.add_input<decl::Geometry>("Target Mesh"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Target mesh surface to shrinkwrap bone positions onto");
  b.add_input<decl::Menu>("Shrinkwrap Type"_ustr)
      .static_items(shrinkwrap_type_items)
      .default_value(MenuValue(int(ac::ShrinkwrapType::NearestSurface)))
      .description("Projection or nearest-surface method used to snap onto the target mesh");
  b.add_input<decl::Menu>("Snap Mode"_ustr)
      .static_items(wrap_mode_items)
      .default_value(MenuValue(int(ac::ShrinkwrapMode::OnSurface)))
      .description("How the snapped point is placed relative to the target surface (On, Inside, Outside)");
  b.add_input<decl::Float>("Distance"_ustr).default_value(0.0f).subtype(PROP_DISTANCE)
      .description("Target distance limit or surface offset");
  b.add_input<decl::Menu>("Project Axis"_ustr)
      .static_items(anu::constraint_axis_items)
      .default_value(MenuValue(int(ac::ConstraintAxis::NegZ)))
      .description("Axis direction used in Project shrinkwrap mode");
  b.add_input<decl::Menu>("Project Axis Space"_ustr)
      .static_items(anu::constraint_space_items)
      .default_value(MenuValue(int(ac::ConstraintSpace::World)))
      .description("Coordinate space of the projection axis");
  b.add_input<decl::Float>("Project Limit"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .description("Maximum projection search distance (0 = unlimited)");
  b.add_input<decl::Menu>("Align Axis to Normal"_ustr)
      .static_items(align_axis_items)
      .default_value(MenuValue(int(ac::ShrinkwrapAlignAxis::None)))
      .description("Align a bone axis to the sampled surface normal");
  anu::add_constraint_propagate_socket(b);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const GeometrySet mesh_geo = params.extract_input<GeometrySet>("Target Mesh"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<float> influence_field = params.extract_input<Field<float>>("Influence"_ustr);

  ac::ShrinkwrapParams p;
  p.shrinkwrap_type = ac::ShrinkwrapType(
      params.extract_input<MenuValue>("Shrinkwrap Type"_ustr).value);
  p.wrap_mode = ac::ShrinkwrapMode(params.extract_input<MenuValue>("Snap Mode"_ustr).value);
  p.distance = params.extract_input<float>("Distance"_ustr);
  p.project_axis = ac::ConstraintAxis(params.extract_input<MenuValue>("Project Axis"_ustr).value);
  p.project_axis_space = ac::ConstraintSpace(
      params.extract_input<MenuValue>("Project Axis Space"_ustr).value);
  p.project_limit = params.extract_input<float>("Project Limit"_ustr);
  p.align_axis = ac::ShrinkwrapAlignAxis(
      params.extract_input<MenuValue>("Align Axis to Normal"_ustr).value);
  const bool propagate = params.extract_input<bool>("Propagate to Children"_ustr);

  const Mesh *target_mesh = mesh_geo.get_mesh();
  if (bke::ArmatureGeometry *armature = geometry.get_armature_for_write();
      armature != nullptr && target_mesh != nullptr)
  {
    anu::apply_per_bone_constraint(
        *armature,
        selection_field,
        influence_field,
        nullptr,
        propagate,
        [&](const int /*bone_i*/, const ac::BoneEvalContext &owner, const float inf) {
          ac::ShrinkwrapParams bp = p;
          bp.influence = inf;
          return ac::eval_shrinkwrap(owner, *target_mesh, bp);
        });
  }

  params.set_output("Armature"_ustr, std::move(geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneConstraintShrinkwrap"_ustr);
  ntype.ui_name = "Shrinkwrap Constraint";
  ntype.ui_description = "Snap or project bone positions onto a target mesh surface";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_constraint_shrinkwrap_cc
