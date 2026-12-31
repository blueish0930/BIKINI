/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_attribute.hh"
#include "BKE_curves.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"
#include "DNA_meshdata_types.h"
#include "FN_field_evaluation.hh"
#include "RNA_enum_types.hh"

#include "node_geo_vellum_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_vellum_constraints_cc {

/* Evaluate a scalar float Field on Mesh/Curves/PointCloud Point domain.
 * - If the field varies per element, evaluates & writes `attr_name` onto the geometry.
 * - If the field is constant, returns the constant value and preserves any existing `attr_name`
 *   written upstream via Store Named Attribute / Wrangle. */
static float eval_vellum_float_field(GeometrySet &geo,
                                     const Field<float> &field,
                                     const char *attr_name,
                                     const float scale,
                                     const float min_val,
                                     const float max_val,
                                     const float fallback)
{
  const bool varying = field.depends_on_input();
  if (!varying) {
    const float v = std::clamp(
        fn::evaluate_constant_field(field), min_val, max_val);
    return v * scale;
  }

  auto eval_on_component = [&](const fn::FieldContext &ctx,
                               bke::MutableAttributeAccessor attrs,
                               const int num) -> float {
    if (num <= 0) {
      return fallback * scale;
    }
    fn::FieldEvaluator evaluator(ctx, num);
    evaluator.add(field);
    evaluator.evaluate();
    const VArray<float> vals = evaluator.get_evaluated<float>(0);
    double sum = 0.0;
    if (attr_name && attr_name[0] != '\0') {
      bke::SpanAttributeWriter<float> dst = attrs.lookup_or_add_for_write_span<float>(
          attr_name, bke::AttrDomain::Point);
      if (dst) {
        for (const int i : IndexRange(num)) {
          const float v = std::clamp(vals[i], min_val, max_val) * scale;
          dst.span[i] = v;
          sum += double(v);
        }
        dst.finish();
        return float(sum / double(num));
      }
    }
    for (const int i : IndexRange(num)) {
      sum += double(std::clamp(vals[i], min_val, max_val) * scale);
    }
    return float(sum / double(num));
  };

  if (Mesh *mesh = geo.get_mesh_for_write()) {
    const bke::MeshFieldContext ctx(*mesh, bke::AttrDomain::Point);
    return eval_on_component(ctx, mesh->attributes_for_write(), mesh->verts_num);
  }
  if (Curves *curves_id = geo.get_curves_for_write()) {
    bke::CurvesGeometry &curves = curves_id->geometry.wrap();
    const bke::CurvesFieldContext ctx(curves, bke::AttrDomain::Point);
    return eval_on_component(ctx, curves.attributes_for_write(), curves.points_num());
  }
  if (PointCloud *pc = geo.get_pointcloud_for_write()) {
    const bke::PointCloudFieldContext ctx(*pc);
    return eval_on_component(ctx, pc->attributes_for_write(), pc->totpoint);
  }
  return fallback * scale;
}

static float3 eval_vellum_vec3_field(GeometrySet &geo,
                                     const Field<float3> &field,
                                     const char *attr_name,
                                     const float3 fallback)
{
  const bool varying = field.depends_on_input();
  if (!varying) {
    return fn::evaluate_constant_field(field);
  }

  auto eval_on_component = [&](const fn::FieldContext &ctx,
                               bke::MutableAttributeAccessor attrs,
                               const int num) -> float3 {
    if (num <= 0) {
      return fallback;
    }
    fn::FieldEvaluator evaluator(ctx, num);
    evaluator.add(field);
    evaluator.evaluate();
    const VArray<float3> vals = evaluator.get_evaluated<float3>(0);
    double3 sum(0.0);
    if (attr_name && attr_name[0] != '\0') {
      bke::SpanAttributeWriter<float3> dst = attrs.lookup_or_add_for_write_span<float3>(
          attr_name, bke::AttrDomain::Point);
      if (dst) {
        for (const int i : IndexRange(num)) {
          dst.span[i] = vals[i];
          sum += double3(vals[i]);
        }
        dst.finish();
        return float3(sum / double(num));
      }
    }
    for (const int i : IndexRange(num)) {
      sum += double3(vals[i]);
    }
    return float3(sum / double(num));
  };

  if (Mesh *mesh = geo.get_mesh_for_write()) {
    const bke::MeshFieldContext ctx(*mesh, bke::AttrDomain::Point);
    return eval_on_component(ctx, mesh->attributes_for_write(), mesh->verts_num);
  }
  if (Curves *curves_id = geo.get_curves_for_write()) {
    bke::CurvesGeometry &curves = curves_id->geometry.wrap();
    const bke::CurvesFieldContext ctx(curves, bke::AttrDomain::Point);
    return eval_on_component(ctx, curves.attributes_for_write(), curves.points_num());
  }
  if (PointCloud *pc = geo.get_pointcloud_for_write()) {
    const bke::PointCloudFieldContext ctx(*pc);
    return eval_on_component(ctx, pc->attributes_for_write(), pc->totpoint);
  }
  return fallback;
}

/** Unified Houdini 22 Vellum Constraints menu values.
 *  Values 0..6 preserve 100% compatibility with DeformableConstraintKind;
 *  Values 10..22 provide full Houdini vellumconstraints body/material configurations. */
enum class VellumConstraintMenu : int {
  Pin = int(geometry::DeformableConstraintKind::Pin),
  Attach = int(geometry::DeformableConstraintKind::Attach),
  Stitch = int(geometry::DeformableConstraintKind::Stitch),
  Distance = int(geometry::DeformableConstraintKind::Distance),
  Tether = int(geometry::DeformableConstraintKind::Tether),
  Glue = int(geometry::DeformableConstraintKind::Glue),
  Weld = int(geometry::DeformableConstraintKind::Weld),

  Cloth = 10,
  Hair = 11,
  String = 12,
  Grains = 13,
  SoftbodyStruts = 14,
  TetStretch = 15,
  TetVolume = 16,
  TetFiber = 17,
  Pressure = 18,
  TriStretch = 19,
  DistanceEdges = 20,
  BendTriangles = 21,
  ShapeMatch = 22,
};

static const EnumPropertyItem constraint_kind_items[] = {
    {int(VellumConstraintMenu::Cloth),
     "CLOTH",
     0,
     N_("Cloth"),
     N_("Configure a surface mesh as Vellum cloth with stretch, compression, and dihedral bend "
        "constraints")},
    {int(VellumConstraintMenu::Hair),
     "HAIR",
     0,
     N_("Hair"),
     N_("Configure curves as Vellum hair strands with stretch, bend, twist, and root pinning")},
    {int(VellumConstraintMenu::String),
     "STRING",
     0,
     N_("String (Rope)"),
     N_("Configure curves as flexible 1D Vellum strings or ropes with stretch and soft bend")},
    {int(VellumConstraintMenu::Grains),
     "GRAINS",
     0,
     N_("Grains"),
     N_("Configure a point cloud or closed mesh as granular sand or snow particles")},
    {int(VellumConstraintMenu::SoftbodyStruts),
     "SOFTBODY_STRUTS",
     0,
     N_("Softbody (Struts)"),
     N_("Configure a closed mesh as a strut-reinforced Vellum softbody with interior raycast "
        "struts")},
    {int(VellumConstraintMenu::TetStretch),
     "TET_STRETCH",
     0,
     N_("Tetrahedral Stretch"),
     N_("Configure a closed mesh or tet cage with volumetric Tetrahedral ARAP elasticity")},
    {int(VellumConstraintMenu::TetVolume),
     "TET_VOLUME",
     0,
     N_("Tetrahedral Volume"),
     N_("Configure a volumetric tetrahedral softbody focused on strict volume conservation")},
    {int(VellumConstraintMenu::TetFiber),
     "TET_FIBER",
     0,
     N_("Tetrahedral Fiber"),
     N_("Configure a tetrahedral softbody with directional anisotropic fiber contraction")},
    {int(VellumConstraintMenu::Pressure),
     "PRESSURE",
     0,
     N_("Pressure (Balloon)"),
     N_("Configure a closed mesh with internal gas overpressure and membrane elasticity")},
    {int(VellumConstraintMenu::TriStretch),
     "TRI_STRETCH",
     0,
     N_("Triangle Stretch"),
     N_("Configure a membrane mesh with stretch constraints only (zero bending stiffness)")},
    {int(VellumConstraintMenu::DistanceEdges),
     "DISTANCE_EDGES",
     0,
     N_("Distance Along Edges"),
     N_("Configure edge distance constraints along mesh edges or curve segments")},
    {int(VellumConstraintMenu::BendTriangles),
     "BEND_TRIANGLES",
     0,
     N_("Bend Across Triangles"),
     N_("Configure dihedral bending constraints across shared mesh edges with optional "
        "plasticity")},
    {int(VellumConstraintMenu::ShapeMatch),
     "SHAPE_MATCH",
     0,
     N_("Shape Match"),
     N_("Configure a stiff co-rotational shape-matching softbody preserving rest silhouette")},
    {0, "", 0, nullptr, nullptr},
    {int(VellumConstraintMenu::Pin),
     "PIN",
     0,
     N_("Pin to Target"),
     N_("Pin selected vertices to their rest pose or animated target mesh positions")},
    {int(VellumConstraintMenu::Attach),
     "ATTACH",
     0,
     N_("Attach to Geometry"),
     N_("Attach nearby vertices to the closest surface point of a target mesh")},
    {int(VellumConstraintMenu::Stitch),
     "STITCH",
     0,
     N_("Stitch Points"),
     N_("Stitch nearby seam vertices across different Vellum bodies with optional break "
        "threshold")},
    {int(VellumConstraintMenu::Weld),
     "WELD",
     0,
     N_("Weld Points"),
     N_("Zero-length ultra-stiff breakable vertex welds across nearby islands or seams")},
    {int(VellumConstraintMenu::Distance),
     "DISTANCE",
     0,
     N_("Distance / Struts"),
     N_("Create proximity rest-length distance springs between nearby vertices")},
    {int(VellumConstraintMenu::Tether),
     "TETHER",
     0,
     N_("Tether (Max Distance)"),
     N_("One-sided inextensible leash preventing over-stretch while allowing slack folds")},
    {int(VellumConstraintMenu::Glue),
     "GLUE",
     0,
     N_("Glue (Cluster)"),
     N_("Create breakable multi-neighbor rest-length welds between nearby bodies or islands")},
};

static const Array<int> bilateral_modes()
{
  return {int(VellumConstraintMenu::Pin),
          int(VellumConstraintMenu::Attach),
          int(VellumConstraintMenu::Stitch),
          int(VellumConstraintMenu::Weld),
          int(VellumConstraintMenu::Distance),
          int(VellumConstraintMenu::Tether),
          int(VellumConstraintMenu::Glue)};
}

static const Array<int> body_modes()
{
  return {int(VellumConstraintMenu::Cloth),
          int(VellumConstraintMenu::Hair),
          int(VellumConstraintMenu::String),
          int(VellumConstraintMenu::Grains),
          int(VellumConstraintMenu::SoftbodyStruts),
          int(VellumConstraintMenu::TetStretch),
          int(VellumConstraintMenu::TetVolume),
          int(VellumConstraintMenu::TetFiber),
          int(VellumConstraintMenu::Pressure),
          int(VellumConstraintMenu::TriStretch),
          int(VellumConstraintMenu::DistanceEdges),
          int(VellumConstraintMenu::BendTriangles),
          int(VellumConstraintMenu::ShapeMatch)};
}

static const Array<int> stretch_bend_modes()
{
  return {int(VellumConstraintMenu::Cloth),
          int(VellumConstraintMenu::Pressure),
          int(VellumConstraintMenu::TriStretch),
          int(VellumConstraintMenu::DistanceEdges),
          int(VellumConstraintMenu::BendTriangles),
          int(VellumConstraintMenu::SoftbodyStruts),
          int(VellumConstraintMenu::ShapeMatch)};
}

static const Array<int> softbody_modes()
{
  return {int(VellumConstraintMenu::SoftbodyStruts),
          int(VellumConstraintMenu::TetStretch),
          int(VellumConstraintMenu::TetVolume),
          int(VellumConstraintMenu::TetFiber),
          int(VellumConstraintMenu::ShapeMatch)};
}

static const Array<int> hair_string_modes()
{
  return {int(VellumConstraintMenu::Hair), int(VellumConstraintMenu::String)};
}

static const Array<int> pin_field_modes()
{
  return {int(VellumConstraintMenu::Cloth),
          int(VellumConstraintMenu::Pressure),
          int(VellumConstraintMenu::TriStretch),
          int(VellumConstraintMenu::DistanceEdges),
          int(VellumConstraintMenu::BendTriangles)};
}

static const Array<int> plasticity_tear_modes()
{
  return {int(VellumConstraintMenu::Cloth),
          int(VellumConstraintMenu::Pressure),
          int(VellumConstraintMenu::TriStretch),
          int(VellumConstraintMenu::BendTriangles),
          int(VellumConstraintMenu::TetStretch),
          int(VellumConstraintMenu::TetVolume),
          int(VellumConstraintMenu::TetFiber)};
}

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();

  /* Rule: ALL Outputs MUST appear above ALL Inputs (single World output != first input). */
  b.add_output<decl::Bundle>("World"_ustr)
      .bundle_type(vellum_bundles::vellum_world_bundle_type())
      .description(
          "Vellum World bundle fragment containing the configured Vellum body or bilateral "
          "constraint set");

  b.add_input<decl::Bool>("Enable"_ustr)
      .default_value(true)
      .description("Enable or disable this Vellum constraint configuration");
  b.add_input<decl::Menu>("Constraint Type"_ustr)
      .static_items(constraint_kind_items)
      .default_value(MenuValue(int(VellumConstraintMenu::Cloth)))
      .optional_label()
      .description(
          "Houdini-style Vellum constraint preset: switches full configuration for Cloth, Hair, "
          "String, Grains, Softbody/Tet, Pressure, Shape Match, Pin, Attach, Stitch, Weld, Glue, "
          "or Tether");
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh,
                       GeometryComponent::Type::Curve,
                       GeometryComponent::Type::PointCloud})
      .usage_by_menu("Constraint Type"_ustr, body_modes())
      .description(
          "Input mesh, curves, or point cloud configured by Cloth, Hair, String, Grains, "
          "Softbody, Tet, Pressure, or Shape Match modes");
  b.add_input<decl::Geometry>("Target Geometry"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .usage_by_menu("Constraint Type"_ustr,
                     Array<int>{int(VellumConstraintMenu::Pin),
                                int(VellumConstraintMenu::Attach),
                                int(VellumConstraintMenu::Tether)})
      .description(
          "Optional static or animated target mesh for Pin, Attach, or Tether constraints");
  b.add_input<decl::Bool>("Pin"_ustr)
      .default_value(false)
      .evaluated_geometry_field()
      .usage_by_menu("Constraint Type"_ustr, pin_field_modes())
      .description("Optional boolean field pinning selected vertices to their rest positions");
  b.add_input<decl::String>("Body Tag"_ustr)
      .default_value("")
      .description(
          "Body tag assigned to created Vellum bodies or filter for bilateral constraints "
          "(supports comma-separated tags and * ? wildcards; empty applies to all)");
  b.add_input<decl::String>("Target Body Tag"_ustr)
      .default_value("")
      .usage_by_menu("Constraint Type"_ustr,
                     Array<int>{int(VellumConstraintMenu::Stitch),
                                int(VellumConstraintMenu::Weld),
                                int(VellumConstraintMenu::Distance),
                                int(VellumConstraintMenu::Glue)})
      .description(
          "Optional second body tag filter for cross-cloth Stitch, Weld, Glue, or Distance "
          "(supports commas and * ? wildcards; empty matches any other body)");
  b.add_input<decl::String>("Constraint Name"_ustr)
      .default_value("")
      .usage_by_menu("Constraint Type"_ustr, bilateral_modes())
      .description(
          "Optional name identifying this constraint set for selective wildcard removal in Vellum "
          "Property (e.g. 'seam_left', 'pin_top')");

  /* --- Panel 1: Bilateral Selection & Stiffness (Pin / Attach / Stitch / Weld / Distance / Tether / Glue) --- */
  {
    auto &st = b.add_panel("Selection & Stiffness"_ustr)
                   .default_closed(true)
                   .description(
                       "Vertex selection attribute, constraint stiffness, damping, and proximity "
                       "search radius for Pin, Attach, Stitch, Weld, Distance, Tether, and Glue");
    st.add_input<decl::String>("Selection Attribute"_ustr)
        .default_value("pin")
        .usage_by_menu("Constraint Type"_ustr, bilateral_modes())
        .description(
            "Optional boolean point attribute selecting constrained vertices (empty selects all "
            "matching vertices)");
    st.add_input<decl::Float>("Stiffness"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .usage_by_menu("Constraint Type"_ustr, bilateral_modes())
        .description(
            "Constraint stiffness base value multiplied by Stiffness Scale (default: 1.0 × 1e+8)");
    st.add_input<decl::Menu>("Stiffness Scale"_ustr)
        .static_items(vellum_world::stiffness_scale_items)
        .default_value(MenuValue(8))
        .optional_label()
        .align_with_previous()
        .align_width_factor(0.25f)
        .usage_by_menu("Constraint Type"_ustr, bilateral_modes())
        .description("Power-of-10 exponent multiplier for constraint Stiffness");
    st.add_input<decl::Float>("Damping"_ustr)
        .default_value(0.01f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_menu("Constraint Type"_ustr, bilateral_modes())
        .description("Rayleigh damping ratio suppressing high-frequency constraint oscillation");
    st.add_input<decl::Float>("Search Radius"_ustr)
        .default_value(0.05f)
        .min(0.0001f)
        .subtype(PROP_DISTANCE)
        .usage_by_menu("Constraint Type"_ustr, bilateral_modes())
        .description(
            "Maximum proximity distance used to match Attach, Stitch, Weld, Glue, Tether, or "
            "target vertices");
    st.add_input<decl::Float>("Rest Length Scale"_ustr)
        .default_value(1.0f)
        .min(0.01f)
        .evaluated_geometry_field()
        .usage_by_menu("Constraint Type"_ustr,
                       Array<int>{int(VellumConstraintMenu::Distance),
                                  int(VellumConstraintMenu::Tether),
                                  int(VellumConstraintMenu::Glue),
                                  int(VellumConstraintMenu::Cloth),
                                  int(VellumConstraintMenu::Hair),
                                  int(VellumConstraintMenu::String),
                                  int(VellumConstraintMenu::Pressure),
                                  int(VellumConstraintMenu::TriStretch),
                                  int(VellumConstraintMenu::DistanceEdges)})
        .description(
            "Scale multiplier applied to rest lengths (< 1.0 shrinks tautly, > 1.0 expands slack)");
    st.add_input<decl::Int>("Max Neighbors"_ustr)
        .default_value(4)
        .min(1)
        .max(16)
        .usage_by_menu("Constraint Type"_ustr,
                       Array<int>{int(VellumConstraintMenu::Distance),
                                  int(VellumConstraintMenu::Glue)})
        .description(
            "Maximum neighbor connections created per vertex for Glue and Distance constraints");
    st.add_input<decl::Bool>("Slide On Surface"_ustr)
        .default_value(false)
        .usage_by_menu("Constraint Type"_ustr, int(VellumConstraintMenu::Attach))
        .description("Allow attached points to slide freely along the target mesh surface");
    st.add_input<decl::Bool>("Affect Target"_ustr)
        .default_value(true)
        .usage_by_menu("Constraint Type"_ustr,
                       Array<int>{int(VellumConstraintMenu::Stitch),
                                  int(VellumConstraintMenu::Weld),
                                  int(VellumConstraintMenu::Distance),
                                  int(VellumConstraintMenu::Glue)})
        .description(
            "Apply equal-and-opposite reaction force to Target Body (off = one-way: only Body Tag "
            "moves, Target Body simulates unaffected)");
  }

  /* --- Panel 2: Breaking (Bilateral constraints) --- */
  {
    auto &brk = b.add_panel("Breaking"_ustr)
                    .default_closed(true)
                    .description("Stress-driven permanent breaking of bilateral constraints");
    brk.add_input<decl::Bool>("Breakable"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Constraint Type"_ustr, bilateral_modes())
        .description("Allow constraints to break permanently when force exceeds Break Threshold");
    brk.add_input<decl::Float>("Break Threshold"_ustr)
        .default_value(1.0f)
        .min(0.001f)
        .usage_by_panel_toggle()
        .usage_by_menu("Constraint Type"_ustr, bilateral_modes())
        .description(
            "Constraint tension force (N) above which the constraint breaks permanently (lower = "
            "easier to break, e.g. 0.05–2.0 for light cloth)");
  }

  /* --- Panel 3: Stretch & Bending (Cloth / Pressure / TriStretch / DistanceEdges / Bend / Struts) --- */
  {
    auto &sb = b.add_panel("Stretch & Bending"_ustr)
                   .default_closed(true)
                   .description(
                       "Membrane stretch, compression, and dihedral bending stiffness for Cloth, "
                       "Pressure, Struts, and Shape Match modes");
    sb.add_input<decl::Float>("Stretch Stiffness"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .evaluated_geometry_field()
        .usage_by_menu("Constraint Type"_ustr, stretch_bend_modes())
        .description("Membrane stretch stiffness base value (or per-vertex Field) multiplied by Stretch Scale");
    sb.add_input<decl::Menu>("Stretch Scale"_ustr)
        .static_items(vellum_world::stiffness_scale_items)
        .default_value(MenuValue(8))
        .optional_label()
        .align_with_previous()
        .align_width_factor(0.25f)
        .usage_by_menu("Constraint Type"_ustr, stretch_bend_modes())
        .description("Power-of-10 exponent multiplier for Stretch Stiffness");
    sb.add_input<decl::Float>("Compression Stiffness"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .evaluated_geometry_field()
        .usage_by_menu("Constraint Type"_ustr, stretch_bend_modes())
        .description(
            "Separate compression band stiffness (or per-vertex Field) when edges compress shorter "
            "than rest length");
    sb.add_input<decl::Menu>("Compression Scale"_ustr)
        .static_items(vellum_world::stiffness_scale_items)
        .default_value(MenuValue(2))
        .optional_label()
        .align_with_previous()
        .align_width_factor(0.25f)
        .usage_by_menu("Constraint Type"_ustr, stretch_bend_modes())
        .description("Power-of-10 exponent multiplier for Compression Stiffness");
    sb.add_input<decl::Float>("Stretch Damping"_ustr)
        .default_value(0.001f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_menu("Constraint Type"_ustr, stretch_bend_modes())
        .description("XPBD Rayleigh damping ratio applied to stretch constraints");
    sb.add_input<decl::Float>("Bend Stiffness"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .evaluated_geometry_field()
        .usage_by_menu("Constraint Type"_ustr, stretch_bend_modes())
        .description("Dihedral bending stiffness base value (or per-vertex Field) multiplied by Bend Scale");
    sb.add_input<decl::Menu>("Bend Scale"_ustr)
        .static_items(vellum_world::stiffness_scale_items)
        .default_value(MenuValue(-6))
        .optional_label()
        .align_with_previous()
        .align_width_factor(0.25f)
        .usage_by_menu("Constraint Type"_ustr, stretch_bend_modes())
        .description("Power-of-10 exponent multiplier for Bend Stiffness");
    sb.add_input<decl::Float>("Bend Damping"_ustr)
        .default_value(0.01f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_menu("Constraint Type"_ustr, stretch_bend_modes())
        .description("XPBD Rayleigh damping ratio applied to dihedral bending hinges");
  }

  /* --- Panel 4: Softbody & Tetrahedra --- */
  {
    auto &tet = b.add_panel("Softbody & Tetrahedra"_ustr)
                    .default_closed(true)
                    .description(
                        "Volumetric tetrahedral elasticity, volume preservation, voxel size, "
                        "fiber contraction, and shape matching");
    tet.add_input<decl::Float>("Softbody Stiffness"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .usage_by_menu("Constraint Type"_ustr, softbody_modes())
        .description("Scale-invariant Tetrahedral ARAP / Strut stiffness base value");
    tet.add_input<decl::Menu>("Softbody Scale"_ustr)
        .static_items(vellum_world::stiffness_scale_items)
        .default_value(MenuValue(3))
        .optional_label()
        .align_with_previous()
        .align_width_factor(0.25f)
        .usage_by_menu("Constraint Type"_ustr, softbody_modes())
        .description("Power-of-10 exponent multiplier for Softbody Stiffness");
    tet.add_input<decl::Bool>("Preserve Volume"_ustr)
        .default_value(true)
        .usage_by_menu("Constraint Type"_ustr, softbody_modes())
        .description("Enforce exact coupled tetrahedral volume conservation (TETARAPNORMVOL)");
    tet.add_input<decl::Float>("Tet Voxel Size"_ustr)
        .default_value(0.1f)
        .min(0.005f)
        .subtype(PROP_DISTANCE)
        .usage_by_menu("Constraint Type"_ustr,
                       Array<int>{int(VellumConstraintMenu::TetStretch),
                                  int(VellumConstraintMenu::TetVolume),
                                  int(VellumConstraintMenu::TetFiber)})
        .description("Lattice voxel size used when auto-tetrahedralizing closed surface meshes");
    tet.add_input<decl::Float>("Fiber Contraction"_ustr)
        .default_value(0.75f)
        .min(0.25f)
        .max(2.5f)
        .usage_by_menu("Constraint Type"_ustr, int(VellumConstraintMenu::TetFiber))
        .description(
            "Anisotropic muscle/fiber contraction factor along the fiber axis (< 1.0 contracts "
            "and bulges laterally)");
    tet.add_input<decl::Float>("Shape Match Stiffness"_ustr)
        .default_value(0.85f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_menu("Constraint Type"_ustr, int(VellumConstraintMenu::ShapeMatch))
        .description("Rigidity factor controlling shape-matching rest silhouette recovery");
  }

  /* --- Panel 5: Pressure (Balloon) --- */
  {
    auto &pr = b.add_panel("Pressure"_ustr)
                   .default_closed(true)
                   .description("Internal gas overpressure and pressure stiffness for balloons");
    pr.add_input<decl::Float>("Overpressure"_ustr)
        .default_value(1.2f)
        .min(0.1f)
        .max(10.0f)
        .usage_by_menu("Constraint Type"_ustr, int(VellumConstraintMenu::Pressure))
        .description("Target internal volume multiplier relative to rest volume");
    pr.add_input<decl::Float>("Pressure Stiffness"_ustr)
        .default_value(6.0f)
        .min(0.0f)
        .usage_by_menu("Constraint Type"_ustr, int(VellumConstraintMenu::Pressure))
        .description("XPBD global gas pressure stiffness base value multiplied by Pressure Scale");
    pr.add_input<decl::Menu>("Pressure Scale"_ustr)
        .static_items(vellum_world::stiffness_scale_items)
        .default_value(MenuValue(2))
        .optional_label()
        .align_with_previous()
        .align_width_factor(0.25f)
        .usage_by_menu("Constraint Type"_ustr, int(VellumConstraintMenu::Pressure))
        .description("Power-of-10 exponent multiplier for Pressure Stiffness");
  }

  /* --- Panel 6: Hair & String --- */
  {
    auto &hs = b.add_panel("Hair & String"_ustr)
                   .default_closed(true)
                   .description("Curve strand stiffness, bending, twisting, and root pinning");
    hs.add_input<decl::Bool>("Pin Roots"_ustr)
        .default_value(true)
        .usage_by_menu("Constraint Type"_ustr, hair_string_modes())
        .description("Automatically pin the first control point of each curve strand");
    hs.add_input<decl::Float>("Strand Stretch"_ustr)
        .default_value(5.0f)
        .min(0.0f)
        .usage_by_menu("Constraint Type"_ustr, hair_string_modes())
        .description("Longitudinal stretch stiffness base value along curve segments");
    hs.add_input<decl::Menu>("Strand Stretch Scale"_ustr)
        .static_items(vellum_world::stiffness_scale_items)
        .default_value(MenuValue(3))
        .optional_label()
        .align_with_previous()
        .align_width_factor(0.25f)
        .usage_by_menu("Constraint Type"_ustr, hair_string_modes())
        .description("Power-of-10 exponent multiplier for Strand Stretch");
    hs.add_input<decl::Float>("Strand Bend"_ustr)
        .default_value(5.0f)
        .min(0.0f)
        .usage_by_menu("Constraint Type"_ustr, hair_string_modes())
        .description("Angular bend resistance base value across consecutive curve segments");
    hs.add_input<decl::Menu>("Strand Bend Scale"_ustr)
        .static_items(vellum_world::stiffness_scale_items)
        .default_value(MenuValue(1))
        .optional_label()
        .align_with_previous()
        .align_width_factor(0.25f)
        .usage_by_menu("Constraint Type"_ustr, hair_string_modes())
        .description("Power-of-10 exponent multiplier for Strand Bend");
    hs.add_input<decl::Float>("Twist Stiffness"_ustr)
        .default_value(20.0f)
        .min(0.0f)
        .usage_by_menu("Constraint Type"_ustr, int(VellumConstraintMenu::Hair))
        .description("Torsional twist resistance along each hair strand");
  }

  /* --- Panel 7: Grains --- */
  {
    auto &gr = b.add_panel("Grains"_ustr)
                   .default_closed(true)
                   .description("Granular particle packing, radius, cohesion, and mass shock");
    gr.add_input<decl::Bool>("Fill Mesh Volume"_ustr)
        .default_value(true)
        .usage_by_menu("Constraint Type"_ustr, int(VellumConstraintMenu::Grains))
        .description("Pack granular particles throughout the interior of a closed mesh volume");
    gr.add_input<decl::Float>("Particle Radius"_ustr)
        .default_value(0.025f)
        .min(0.002f)
        .subtype(PROP_DISTANCE)
        .usage_by_menu("Constraint Type"_ustr, int(VellumConstraintMenu::Grains))
        .description("Collision sphere radius of each granular particle");
    gr.add_input<decl::Float>("Attraction Weight"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .evaluated_geometry_field()
        .usage_by_menu("Constraint Type"_ustr, int(VellumConstraintMenu::Grains))
        .description("Wet sand or snow inter-particle cohesion weight (or per-point Field)");
    gr.add_input<decl::Float>("Repulsion Stiffness"_ustr)
        .default_value(10000.0f)
        .min(1.0f)
        .usage_by_menu("Constraint Type"_ustr, int(VellumConstraintMenu::Grains))
        .description("Granular contact repulsion stiffness kr (Houdini pbd_sand default: 10000)");
    gr.add_input<decl::Float>("Attraction Stiffness"_ustr)
        .default_value(10.0f)
        .min(0.0f)
        .usage_by_menu("Constraint Type"_ustr, int(VellumConstraintMenu::Grains))
        .description("Granular clumping attraction stiffness ka");
    gr.add_input<decl::Bool>("Mass Shock"_ustr)
        .default_value(true)
        .usage_by_menu("Constraint Type"_ustr, int(VellumConstraintMenu::Grains))
        .description("Enable vertical mass shock propagation for deep granular pile stability");
    gr.add_input<decl::Float>("Mass Shock Power"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(5.0f)
        .usage_by_menu("Constraint Type"_ustr, int(VellumConstraintMenu::Grains))
        .description("Vertical mass shock weighting scale along gravity axis");
    gr.add_input<decl::Float>("Jitter"_ustr)
        .default_value(0.15f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_menu("Constraint Type"_ustr, int(VellumConstraintMenu::Grains))
        .description("Random position jitter applied when packing a mesh volume");
    gr.add_input<decl::Int>("Seed"_ustr)
        .default_value(0)
        .usage_by_menu("Constraint Type"_ustr, int(VellumConstraintMenu::Grains))
        .description("Random seed for granular volume packing jitter");
  }

  /* --- Panel 8: Plasticity & Tearing --- */
  {
    auto &pt = b.add_panel("Plasticity & Tearing"_ustr)
                   .default_closed(true)
                   .description("Permanent plastic creasing and strain-driven seam tearing");
    pt.add_input<decl::Bool>("Enable Plasticity"_ustr)
        .default_value(false)
        .usage_by_menu("Constraint Type"_ustr, plasticity_tear_modes())
        .description("Allow the rest shape to crease or yield permanently beyond the threshold");
    pt.add_input<decl::Float>("Plastic Yield"_ustr)
        .default_value(15.0f)
        .min(0.0f)
        .usage_by_menu("Constraint Type"_ustr, plasticity_tear_modes())
        .description("Bend angle (degrees) or strain threshold for permanent plastic yielding");
    pt.add_input<decl::Float>("Plastic Rate"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(100.0f)
        .usage_by_menu("Constraint Type"_ustr, plasticity_tear_modes())
        .description("Rate per second controlling how quickly the rest shape yields");
    pt.add_input<decl::Float>("Plastic Hardening"_ustr)
        .default_value(1.0f)
        .min(0.01f)
        .max(10.0f)
        .usage_by_menu("Constraint Type"_ustr, plasticity_tear_modes())
        .description("Stiffness multiplier upon plastic yielding (> 1 hardens, < 1 softens)");
    pt.add_input<decl::Bool>("Enable Tearing"_ustr)
        .default_value(false)
        .usage_by_menu("Constraint Type"_ustr, plasticity_tear_modes())
        .description("Tear cloth seams or fracture tetrahedra exceeding the stretch threshold");
    pt.add_input<decl::Float>("Tear Threshold"_ustr)
        .default_value(1.5f)
        .min(1.01f)
        .evaluated_geometry_field()
        .usage_by_menu("Constraint Type"_ustr, plasticity_tear_modes())
        .description("Stretch ratio (or per-vertex Field) above which cloth edges or softbody tetrahedra tear");
  }

  /* --- Panel 9: Physical & Collision (Body modes) --- */
  {
    auto &col = b.add_panel("Physical & Collision"_ustr)
                    .default_closed(true)
                    .description(
                        "Material density (kg/m³), contact thickness, self-collision, friction, "
                        "damping, and initial velocity");
    col.add_input<decl::Float>("Density"_ustr)
        .default_value(500.0f)
        .min(0.0001f)
        .evaluated_geometry_field()
        .usage_by_menu("Constraint Type"_ustr, body_modes())
        .description(
            "Material volumetric mass density in kg/m³ or per-vertex Field "
            "(Softbody/Grains use solid volume, Cloth/Balloon use hollow shell area * thickness, "
            "Hair uses strand cylinder volume; e.g. cloth ≈ 500, water = 1000, rubber ≈ 1100, sand ≈ 1600)");
    col.add_input<decl::Float>("Thickness"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .evaluated_geometry_field()
        .usage_by_menu("Constraint Type"_ustr, body_modes())
        .description("Contact thickness radius or per-vertex Field (0 automatically computes thin radius from mesh)");
    col.add_input<decl::Float>("Body Damping"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .evaluated_geometry_field()
        .usage_by_menu("Constraint Type"_ustr, body_modes())
        .description("Per-body or per-vertex velocity damping factor");
    col.add_input<decl::Bool>("Self Collision"_ustr)
        .default_value(true)
        .usage_by_menu("Constraint Type"_ustr, body_modes())
        .description("Enable self-collision and cross-body particle contacts for this body");
    col.add_input<decl::Float>("Friction Static"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(5.0f)
        .evaluated_geometry_field()
        .usage_by_menu("Constraint Type"_ustr, body_modes())
        .description("Static Coulomb friction coefficient (or per-vertex Field)");
    col.add_input<decl::Float>("Friction Dynamic"_ustr)
        .default_value(0.1f)
        .min(0.0f)
        .max(5.0f)
        .evaluated_geometry_field()
        .usage_by_menu("Constraint Type"_ustr, body_modes())
        .description("Dynamic sliding friction coefficient (or per-vertex Field)");
    col.add_input<decl::Int>("Collision Group"_ustr)
        .default_value(0)
        .usage_by_menu("Constraint Type"_ustr, body_modes())
        .description(
            "Collision filter group (0 = collide all, >0 = collide with 0 and same group, <0 = "
            "ignore same negative group)");
    col.add_input<decl::Vector>("Initial Velocity"_ustr)
        .default_value(float3(0.0f))
        .subtype(PROP_VELOCITY)
        .evaluated_geometry_field()
        .usage_by_menu("Constraint Type"_ustr, body_modes())
        .description("Initial linear velocity (or per-vertex Field) assigned on simulation start");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("World"_ustr)) {
    return;
  }

  const bool enable = params.extract_input<bool>("Enable"_ustr);
  const int raw_mode = params.extract_input<MenuValue>("Constraint Type"_ustr).value;
  const VellumConstraintMenu mode = VellumConstraintMenu(raw_mode);
  const std::string body_tag = params.extract_input<std::string>("Body Tag"_ustr);

  /* Body / Material configuration modes (Houdini unified Vellum Constraints workflow). */
  if (raw_mode >= 10) {
    if (!enable) {
      params.set_output("World"_ustr, Bundle::create());
      return;
    }
    GeometrySet geo = vellum_world::realize_geometry_for_vellum(
        params.extract_input<GeometrySet>("Geometry"_ustr));
    const bool has_geo_elems =
        (geo.get_mesh() != nullptr && geo.get_mesh()->verts_num > 0) ||
        (geo.get_curves() != nullptr && geo.get_curves()->geometry.point_num > 0) ||
        (geo.get_pointcloud() != nullptr && geo.get_pointcloud()->totpoint > 0);
    if (geo.is_empty() || !has_geo_elems) {
      params.set_output("World"_ustr, Bundle::create());
      return;
    }

    /* Evaluate optional Pin field for cloth/membrane modes. */
    if (Mesh *mesh = geo.get_mesh_for_write()) {
      const Field<bool> pin_field = params.extract_input<Field<bool>>("Pin"_ustr);
      if (!pin_field.is_constant(false) && mesh->verts_num > 0) {
        const bke::MeshFieldContext field_ctx(*mesh, bke::AttrDomain::Point);
        fn::FieldEvaluator evaluator(field_ctx, mesh->verts_num);
        evaluator.add(pin_field);
        evaluator.evaluate();
        const VArray<bool> pin_vals = evaluator.get_evaluated<bool>(0);
        bke::MutableAttributeAccessor attrs = mesh->attributes_for_write();
        bke::SpanAttributeWriter<bool> pin_attr = attrs.lookup_or_add_for_write_span<bool>(
            "pin", bke::AttrDomain::Point);
        if (pin_attr) {
          for (const int i : IndexRange(mesh->verts_num)) {
            if (pin_vals[i]) {
              pin_attr.span[i] = true;
            }
          }
          pin_attr.finish();
        }
      }
    }

    geometry::DeformableBodyDesc bd;
    bd.body_key = vellum_world::make_unique_vellum_key(vellum_world::prefix_body, params);
    bd.density = eval_vellum_float_field(
        geo, params.extract_input<Field<float>>("Density"_ustr), "vellum_density", 1.0f, 1e-4f, 1e6f, 500.0f);
    bd.thickness = eval_vellum_float_field(
        geo, params.extract_input<Field<float>>("Thickness"_ustr), "vellum_thickness", 1.0f, 0.0f, 10.0f, 0.0f);
    bd.damping = eval_vellum_float_field(
        geo, params.extract_input<Field<float>>("Body Damping"_ustr), "vellum_damping", 1.0f, 0.0f, 1.0f, 0.0f);
    bd.self_collision = params.extract_input<bool>("Self Collision"_ustr);
    bd.friction_static = eval_vellum_float_field(
        geo, params.extract_input<Field<float>>("Friction Static"_ustr), "vellum_friction_static", 1.0f, 0.0f, 5.0f, 0.5f);
    bd.friction_dynamic = eval_vellum_float_field(
        geo, params.extract_input<Field<float>>("Friction Dynamic"_ustr), "vellum_friction_dynamic", 1.0f, 0.0f, 5.0f, 0.1f);
    bd.collision_group = params.extract_input<int>("Collision Group"_ustr);
    bd.initial_velocity = eval_vellum_vec3_field(
        geo, params.extract_input<Field<float3>>("Initial Velocity"_ustr), "velocity", float3(0.0f));

    const float stretch_mult = vellum_world::stiffness_scale_mult(
        params.extract_input<MenuValue>("Stretch Scale"_ustr).value);
    const float compress_mult = vellum_world::stiffness_scale_mult(
        params.extract_input<MenuValue>("Compression Scale"_ustr).value);
    const float bend_mult = vellum_world::stiffness_scale_mult(
        params.extract_input<MenuValue>("Bend Scale"_ustr).value);
    bd.stretch_stiffness = eval_vellum_float_field(
        geo,
        params.extract_input<Field<float>>("Stretch Stiffness"_ustr),
        "vellum_stretch_stiffness",
        stretch_mult,
        0.0f,
        1e12f,
        1.0f);
    bd.compress_stiffness = eval_vellum_float_field(
        geo,
        params.extract_input<Field<float>>("Compression Stiffness"_ustr),
        "vellum_compress_stiffness",
        compress_mult,
        0.0f,
        1e12f,
        1.0f);
    bd.stretch_damping = std::clamp(params.extract_input<float>("Stretch Damping"_ustr), 0.0f, 1.0f);
    bd.shear_stiffness = std::min(bd.stretch_stiffness * 0.5f, 4000.0f);
    bd.bend_stiffness = eval_vellum_float_field(
        geo,
        params.extract_input<Field<float>>("Bend Stiffness"_ustr),
        "vellum_bend_stiffness",
        bend_mult,
        0.0f,
        1e12f,
        1.0f);
    bd.bend_damping = std::clamp(params.extract_input<float>("Bend Damping"_ustr), 0.0f, 1.0f);
    bd.rest_length_scale = eval_vellum_float_field(
        geo,
        params.extract_input<Field<float>>("Rest Length Scale"_ustr),
        "vellum_rest_scale",
        1.0f,
        0.1f,
        3.0f,
        1.0f);
    bd.enable_plasticity = params.extract_input<bool>("Enable Plasticity"_ustr);
    bd.plastic_yield = std::max(params.extract_input<float>("Plastic Yield"_ustr), 0.0f);
    bd.plastic_rate = std::max(params.extract_input<float>("Plastic Rate"_ustr), 0.0f);
    bd.plastic_hardening = std::max(params.extract_input<float>("Plastic Hardening"_ustr), 0.01f);
    bd.enable_tearing = params.extract_input<bool>("Enable Tearing"_ustr);
    bd.tear_threshold = eval_vellum_float_field(
        geo,
        params.extract_input<Field<float>>("Tear Threshold"_ustr),
        "vellum_tear_threshold",
        1.0f,
        1.01f,
        100.0f,
        1.5f);
    bd.geometry = geo;

    switch (mode) {
      case VellumConstraintMenu::Cloth:
        bd.kind = geometry::DeformableBodyKind::Cloth;
        bd.tag = body_tag.empty() ? "cloth" : body_tag;
        break;
      case VellumConstraintMenu::TriStretch:
        bd.kind = geometry::DeformableBodyKind::Cloth;
        bd.tag = body_tag.empty() ? "cloth" : body_tag;
        bd.bend_stiffness = 0.0f;
        break;
      case VellumConstraintMenu::DistanceEdges:
        bd.kind = geo.has_curves() && !geo.has_mesh() ? geometry::DeformableBodyKind::Hair :
                                                        geometry::DeformableBodyKind::Cloth;
        bd.tag = body_tag.empty() ? "distance" : body_tag;
        bd.bend_stiffness = 0.0f;
        bd.hair_bend_stiffness = 0.0f;
        bd.hair_pin_roots = false;
        break;
      case VellumConstraintMenu::BendTriangles:
        bd.kind = geometry::DeformableBodyKind::Cloth;
        bd.tag = body_tag.empty() ? "bend" : body_tag;
        break;
      case VellumConstraintMenu::Pressure: {
        bd.kind = geometry::DeformableBodyKind::Balloon;
        bd.tag = body_tag.empty() ? "balloon" : body_tag;
        const float pm = vellum_world::stiffness_scale_mult(
            params.extract_input<MenuValue>("Pressure Scale"_ustr).value);
        bd.overpressure = std::max(params.extract_input<float>("Overpressure"_ustr), 0.1f);
        bd.pressure_stiffness = std::max(
            params.extract_input<float>("Pressure Stiffness"_ustr) * pm, 0.1f);
        bd.compress_stiffness = bd.stretch_stiffness;
        break;
      }
      case VellumConstraintMenu::SoftbodyStruts:
      case VellumConstraintMenu::TetStretch:
      case VellumConstraintMenu::TetVolume:
      case VellumConstraintMenu::TetFiber:
      case VellumConstraintMenu::ShapeMatch: {
        bd.kind = geometry::DeformableBodyKind::Softbody;
        bd.tag = body_tag.empty() ? "softbody" : body_tag;
        const float sm = vellum_world::stiffness_scale_mult(
            params.extract_input<MenuValue>("Softbody Scale"_ustr).value);
        bd.softbody_stiffness = std::max(
            params.extract_input<float>("Softbody Stiffness"_ustr) * sm, 0.01f);
        bd.preserve_volume = params.extract_input<bool>("Preserve Volume"_ustr);
        bd.tet_voxel_size = std::max(params.extract_input<float>("Tet Voxel Size"_ustr), 0.005f);
        bd.fiber_contraction = std::clamp(
            params.extract_input<float>("Fiber Contraction"_ustr), 0.25f, 2.5f);
        bd.shape_match_stiffness = std::clamp(
            params.extract_input<float>("Shape Match Stiffness"_ustr), 0.0f, 1.0f);
        if (mode == VellumConstraintMenu::SoftbodyStruts) {
          bd.softbody_mode = geometry::DeformableSoftbodyMode::Struts;
        }
        else if (mode == VellumConstraintMenu::ShapeMatch) {
          bd.softbody_mode = geometry::DeformableSoftbodyMode::ShapeMatch;
          bd.stretch_stiffness = std::max(bd.stretch_stiffness, 1e6f);
          bd.bend_stiffness = std::max(bd.bend_stiffness, 1e-3f);
        }
        else if (mode == VellumConstraintMenu::TetVolume) {
          bd.softbody_mode = geometry::DeformableSoftbodyMode::TetVolume;
          bd.preserve_volume = true;
          bd.softbody_stiffness *= 12.0f;
        }
        else if (mode == VellumConstraintMenu::TetFiber) {
          bd.softbody_mode = geometry::DeformableSoftbodyMode::TetFiber;
          bd.preserve_volume = true;
          bd.softbody_stiffness *= 12.0f;
        }
        else {
          bd.softbody_mode = geometry::DeformableSoftbodyMode::AutoTet;
          bd.softbody_stiffness *= 12.0f;
        }
        bd.youngs_modulus = std::max(bd.softbody_stiffness * 50.0f, 10.0f);
        bd.volume_preservation = bd.preserve_volume ? 1.0f : 0.1f;
        break;
      }
      case VellumConstraintMenu::Hair:
      case VellumConstraintMenu::String: {
        bd.kind = geometry::DeformableBodyKind::Hair;
        bd.tag = body_tag.empty() ? ((mode == VellumConstraintMenu::String) ? "string" : "hair") :
                                    body_tag;
        bd.hair_pin_roots = params.extract_input<bool>("Pin Roots"_ustr);
        const float hsm = vellum_world::stiffness_scale_mult(
            params.extract_input<MenuValue>("Strand Stretch Scale"_ustr).value);
        const float hbm = vellum_world::stiffness_scale_mult(
            params.extract_input<MenuValue>("Strand Bend Scale"_ustr).value);
        bd.stretch_stiffness = std::max(
            params.extract_input<float>("Strand Stretch"_ustr) * hsm, 1.0f);
        bd.hair_bend_stiffness = std::max(
            params.extract_input<float>("Strand Bend"_ustr) * hbm, 0.0f);
        if (mode == VellumConstraintMenu::String) {
          bd.hair_bend_stiffness *= 0.05f;
          bd.hair_twist_stiffness = 0.0f;
        }
        else {
          bd.hair_twist_stiffness = std::max(
              params.extract_input<float>("Twist Stiffness"_ustr), 0.0f);
        }
        if (bd.thickness <= 0.0f) {
          bd.thickness = 0.005f;
        }
        break;
      }
      case VellumConstraintMenu::Grains: {
        bd.kind = geometry::DeformableBodyKind::Grains;
        bd.tag = body_tag.empty() ? "grains" : body_tag;
        bd.grains_fill_volume = params.extract_input<bool>("Fill Mesh Volume"_ustr);
        bd.grain_radius = std::max(params.extract_input<float>("Particle Radius"_ustr), 0.002f);
        bd.thickness = bd.grain_radius;
        bd.grain_cohesion = eval_vellum_float_field(
            geo,
            params.extract_input<Field<float>>("Attraction Weight"_ustr),
            "vellum_cohesion",
            1.0f,
            0.0f,
            1.0f,
            0.0f);
        bd.geometry = geo;
        bd.grain_repulsion_stiffness = std::max(
            params.extract_input<float>("Repulsion Stiffness"_ustr), 1.0f);
        bd.grain_attraction_stiffness = std::max(
            params.extract_input<float>("Attraction Stiffness"_ustr), 0.0f);
        bd.grain_mass_shock = params.extract_input<bool>("Mass Shock"_ustr);
        bd.grain_mass_shock_power = std::max(
            params.extract_input<float>("Mass Shock Power"_ustr), 0.0f);
        bd.grain_jitter = std::clamp(params.extract_input<float>("Jitter"_ustr), 0.0f, 1.0f);
        bd.grain_seed = params.extract_input<int>("Seed"_ustr);
        bd.self_collision = true;
        break;
      }
      default:
        break;
    }

    /* Stamp body_tag as a Point String attribute so Geometry Nodes can filter bodies natively. */
    if (!bd.tag.empty() && !bd.geometry.is_empty()) {
      MStringProperty tag_val{};
      const int tag_len = std::min(int(bd.tag.size()), int(sizeof(tag_val.s) - 1));
      if (tag_len > 0) {
        std::memcpy(tag_val.s, bd.tag.data(), size_t(tag_len));
      }
      tag_val.s[tag_len] = '\0';
      tag_val.s_len = char(tag_len);
      auto stamp_tag = [&](bke::MutableAttributeAccessor attrs) {
        if (auto w = attrs.lookup_or_add_for_write_span<MStringProperty>("body_tag",
                                                                         bke::AttrDomain::Point))
        {
          w.span.fill(tag_val);
          w.finish();
        }
      };
      if (Mesh *m = bd.geometry.get_mesh_for_write()) {
        stamp_tag(m->attributes_for_write());
      }
      if (Curves *c = bd.geometry.get_curves_for_write()) {
        stamp_tag(c->geometry.wrap().attributes_for_write());
      }
      if (PointCloud *pc = bd.geometry.get_pointcloud_for_write()) {
        stamp_tag(pc->attributes_for_write());
      }
    }

    params.set_output("World"_ustr, vellum_world::wrap_body_bundle(bd.body_key, bd));
    return;
  }

  /* Bilateral / Target constraint modes (Pin, Attach, Stitch, Weld, Distance, Tether, Glue). */
  const std::string key = vellum_world::make_unique_vellum_key(
      vellum_world::prefix_constraint, params);
  const GeometrySet target_geo = vellum_world::realize_geometry_for_vellum(
      params.extract_input<GeometrySet>("Target Geometry"_ustr));

  BundlePtr inner_ptr = Bundle::create();
  Bundle &in = inner_ptr.ensure_mutable_inplace();
  vellum_world::bundle_set_type(in, "VellumConstraint");
  vellum_world::bundle_set_val<std::string>(in, "Constraint Key", SOCK_STRING, key);
  vellum_world::bundle_set_val<std::string>(
      in, "Constraint Name", SOCK_STRING, params.extract_input<std::string>("Constraint Name"_ustr));
  vellum_world::bundle_set_val<int>(in, "Kind", SOCK_INT, raw_mode);
  vellum_world::bundle_set_val<bool>(in, "Enable", SOCK_BOOLEAN, enable);
  vellum_world::bundle_set_val<std::string>(in, "Body Tag", SOCK_STRING, body_tag);
  vellum_world::bundle_set_val<std::string>(
      in,
      "Target Body Tag",
      SOCK_STRING,
      params.extract_input<std::string>("Target Body Tag"_ustr));
  vellum_world::bundle_set_val<GeometrySet>(in, "Target Geometry", SOCK_GEOMETRY, target_geo);
  vellum_world::bundle_set_val<GeometrySet>(
      in, "Previous Target Geometry", SOCK_GEOMETRY, GeometrySet());
  vellum_world::bundle_set_val<std::string>(
      in,
      "Selection Attribute",
      SOCK_STRING,
      params.extract_input<std::string>("Selection Attribute"_ustr));
  const float stiff_mult = vellum_world::stiffness_scale_mult(
      params.extract_input<MenuValue>("Stiffness Scale"_ustr).value);
  vellum_world::bundle_set_val<float>(
      in,
      "Stiffness",
      SOCK_FLOAT,
      std::max(params.extract_input<float>("Stiffness"_ustr), 0.0f) * stiff_mult);
  vellum_world::bundle_set_val<float>(
      in,
      "Damping",
      SOCK_FLOAT,
      std::clamp(params.extract_input<float>("Damping"_ustr), 0.0f, 1.0f));
  vellum_world::bundle_set_val<float>(
      in,
      "Search Radius",
      SOCK_FLOAT,
      std::max(params.extract_input<float>("Search Radius"_ustr), 1e-4f));
  const Field<float> rls_field = params.extract_input<Field<float>>("Rest Length Scale"_ustr);
  const float rls_val = rls_field.depends_on_input() ?
                            1.0f :
                            std::max(fn::evaluate_constant_field(rls_field), 0.01f);
  vellum_world::bundle_set_val<float>(in, "Rest Length Scale", SOCK_FLOAT, rls_val);
  vellum_world::bundle_set_val<int>(
      in,
      "Max Neighbors",
      SOCK_INT,
      std::clamp(params.extract_input<int>("Max Neighbors"_ustr), 1, 16));
  vellum_world::bundle_set_val<bool>(
      in, "Slide On Surface", SOCK_BOOLEAN, params.extract_input<bool>("Slide On Surface"_ustr));
  vellum_world::bundle_set_val<bool>(
      in, "Affect Target", SOCK_BOOLEAN, params.extract_input<bool>("Affect Target"_ustr));
  vellum_world::bundle_set_val<bool>(
      in, "Breakable", SOCK_BOOLEAN, params.extract_input<bool>("Breakable"_ustr));
  vellum_world::bundle_set_val<float>(
      in,
      "Break Threshold",
      SOCK_FLOAT,
      std::max(params.extract_input<float>("Break Threshold"_ustr), 0.001f));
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
  geo_node_type_base(&ntype, "GeometryNodeVellumConstraints"_ustr);
  ntype.ui_name = "Vellum Constraints";
  ntype.ui_description =
      "Unified Houdini-style Vellum configuration node supporting Cloth, Hair, String, Grains, "
      "Softbody Struts, Tetrahedral Stretch/Volume/Fiber, Pressure, Shape Match, Pin, Attach, "
      "Stitch, Weld, Distance, Tether, and Glue constraints via a single Constraint Type menu";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.default_width = 230;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_constraints_cc
