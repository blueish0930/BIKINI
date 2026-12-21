/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * 4 Core Surface Morph & Unroll Nodes + 8 Core Surface Analysis Nodes (Bikini-NURBS).
 */

#include "BKE_attribute.hh"
#include "BKE_curves.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"
#include "BKE_surface_geometry.hh"
#include "GEO_nurbs_surface.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_surface_morph_analyze_cc {

using namespace blender::geometry::nurbs;
using bke::AttrDomain;
using bke::SurfaceCurvatureResult;
using bke::SurfaceDisplayMode;
using bke::SurfaceEvalResult;
using bke::SurfaceGeometry;

static GeometrySet geo_from_srf(SurfaceGeometry &&srf)
{
  if (srf.is_empty()) {
    return GeometrySet();
  }
  return GeometrySet::from_surface(std::make_unique<SurfaceGeometry>(std::move(srf)));
}

static void reg_node(const char *idname,
                     const char *ui_name,
                     const char *desc,
                     void (*declare_fn)(NodeDeclarationBuilder &),
                     void (*exec_fn)(GeoNodeExecParams))
{
  static Vector<std::unique_ptr<bke::bNodeType>> storage;
  auto ntype = std::make_unique<bke::bNodeType>();
  geo_node_type_base(ntype.get(), UString(idname));
  ntype->ui_name = ui_name;
  ntype->ui_description = desc;
  ntype->nclass = NODE_CLASS_GEOMETRY;
  ntype->declare = declare_fn;
  ntype->geometry_node_execute = exec_fn;
  bke::node_register_type(*ntype);
  storage.append(std::move(ntype));
}

/* ==================== Morph (4 nodes) ==================== */

/* 67. GeometryNodeSurfaceFlowAlongSurface */
static void dec_flow_srf(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Geometry"_ustr).description("Any geometry (Mesh, Curves, Points, or Surface) to map onto the target surface");
  b.add_output<decl::Geometry>("Geometry"_ustr).description("Morphed geometry flowing along Target Surface").align_with_previous();
  b.add_input<decl::Geometry>("Base Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Reference base NURBS surface defining source UVN coordinates");
  b.add_input<decl::Geometry>("Target Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Target curved NURBS surface to flow onto");
  b.add_input<decl::Bool>("Rigid"_ustr).default_value(false).description("Preserve rigid object shape without stretching");
  b.add_input<decl::Float>("Normal Scale"_ustr).default_value(1.0f).description("Scale multiplier for height along the target surface normal");
}
static void exec_flow_srf(GeoNodeExecParams params)
{
  GeometrySet geo = params.extract_input<GeometrySet>("Geometry"_ustr);
  const GeometrySet gb = params.extract_input<GeometrySet>("Base Surface"_ustr);
  const GeometrySet gt = params.extract_input<GeometrySet>("Target Surface"_ustr);
  if (gb.has_surface() && gt.has_surface()) {
    surface_flow_along_surface(geo,
                               *gb.get_surface(),
                               *gt.get_surface(),
                               params.extract_input<bool>("Rigid"_ustr),
                               params.extract_input<float>("Normal Scale"_ustr));
  }
  params.set_output("Geometry"_ustr, std::move(geo));
}

/* 68. GeometryNodeSurfaceFlowAlongCurve */
static void dec_flow_crv(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("NURBS surface to deform");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Deformed NURBS surface following Target Curve").align_with_previous();
  b.add_input<decl::Geometry>("Base Curve"_ustr).supported_type(GeometryComponent::Type::Curve).description("Reference backbone curve");
  b.add_input<decl::Geometry>("Target Curve"_ustr).supported_type(GeometryComponent::Type::Curve).description("Target 3D curve to flow the surface along");
}
static void exec_flow_crv(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  const GeometrySet gb = params.extract_input<GeometrySet>("Base Curve"_ustr);
  const GeometrySet gt = params.extract_input<GeometrySet>("Target Curve"_ustr);
  if (!gs.has_surface() || !gb.has_curves() || !gt.has_curves()) {
    params.set_output("Surface"_ustr, gs);
    return;
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_flow_along_curve(*gs.get_surface(),
                                                          gb.get_curves()->geometry.wrap(),
                                                          gt.get_curves()->geometry.wrap())));
}

/* 69. GeometryNodeSurfaceCageEdit */
static void dec_cage(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Cage-deformed NURBS surface").align_with_previous();
  b.add_input<decl::Geometry>("Cage Points"_ustr).description("3D deformed lattice control points (Mesh vertices or Point Cloud)");
  b.add_input<decl::Int>("Count U"_ustr).default_value(2).min(2).max(16).description("Cage lattice point count along U");
  b.add_input<decl::Int>("Count V"_ustr).default_value(2).min(2).max(16).description("Cage lattice point count along V");
  b.add_input<decl::Int>("Count W"_ustr).default_value(2).min(2).max(16).description("Cage lattice point count along W");
}
static void exec_cage(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  const GeometrySet gc = params.extract_input<GeometrySet>("Cage Points"_ustr);
  if (!gs.has_surface()) {
    params.set_output("Surface"_ustr, gs);
    return;
  }
  Span<float3> pts;
  if (const PointCloud *pc = gc.get_pointcloud()) {
    pts = pc->positions();
  }
  else if (const Mesh *m = gc.get_mesh()) {
    pts = m->vert_positions();
  }
  params.set_output("Surface"_ustr,
                    geo_from_srf(surface_cage_edit(*gs.get_surface(),
                                                   pts,
                                                   params.extract_input<int>("Count U"_ustr),
                                                   params.extract_input<int>("Count V"_ustr),
                                                   params.extract_input<int>("Count W"_ustr))));
}

/* 70. GeometryNodeSurfaceUnroll */
static void dec_unroll(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Developable NURBS surface (cylinder, cone, ruled strip) to unroll");
  b.add_output<decl::Geometry>("Flat Surface"_ustr).description("Flattened NURBS pattern on the XY plane preserving arc lengths").align_with_previous();
}
static void exec_unroll(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gs.has_surface()) {
    params.set_output("Flat Surface"_ustr, gs);
    return;
  }
  params.set_output("Flat Surface"_ustr, geo_from_srf(surface_unroll_developable(*gs.get_surface())));
}

/* ==================== Analyze ==================== */

/* Multi-function for field-evaluated NURBS surface position, derivatives, trim state, & curvature. */
class EvaluateSurfaceFunction : public mf::MultiFunction {
 private:
  GeometrySet geometry_set_;

 public:
  explicit EvaluateSurfaceFunction(GeometrySet geometry_set)
      : geometry_set_(std::move(geometry_set))
  {
    static const mf::Signature signature = []() {
      mf::Signature sig;
      mf::SignatureBuilder b{"Evaluate NURBS Surface", sig};
      b.single_input<int>("Surface Index");
      b.single_input<float>("U");
      b.single_input<float>("V");
      b.single_output<float3>("Position", mf::ParamFlag::SupportsUnusedOutput);
      b.single_output<float3>("Normal", mf::ParamFlag::SupportsUnusedOutput);
      b.single_output<float3>("Tangent U", mf::ParamFlag::SupportsUnusedOutput);
      b.single_output<float3>("Tangent V", mf::ParamFlag::SupportsUnusedOutput);
      b.single_output<float3>("d2U", mf::ParamFlag::SupportsUnusedOutput);
      b.single_output<float3>("dUV", mf::ParamFlag::SupportsUnusedOutput);
      b.single_output<float3>("d2V", mf::ParamFlag::SupportsUnusedOutput);
      b.single_output<bool>("Is Valid", mf::ParamFlag::SupportsUnusedOutput);
      b.single_output<float>("Gaussian (K)", mf::ParamFlag::SupportsUnusedOutput);
      b.single_output<float>("Mean (H)", mf::ParamFlag::SupportsUnusedOutput);
      b.single_output<float>("Principal K1", mf::ParamFlag::SupportsUnusedOutput);
      b.single_output<float>("Principal K2", mf::ParamFlag::SupportsUnusedOutput);
      b.single_output<float3>("Direction 1", mf::ParamFlag::SupportsUnusedOutput);
      b.single_output<float3>("Direction 2", mf::ParamFlag::SupportsUnusedOutput);
      return sig;
    }();
    this->set_signature(&signature);
  }

  void call(const IndexMask &mask, mf::Params params, mf::Context /*context*/) const override
  {
    const VArray<int> srf_idx = params.readonly_single_input<int>(0, "Surface Index");
    const VArray<float> u_in = params.readonly_single_input<float>(1, "U");
    const VArray<float> v_in = params.readonly_single_input<float>(2, "V");

    MutableSpan<float3> out_pos = params.uninitialized_single_output_if_required<float3>(3, "Position");
    MutableSpan<float3> out_nrm = params.uninitialized_single_output_if_required<float3>(4, "Normal");
    MutableSpan<float3> out_tu = params.uninitialized_single_output_if_required<float3>(5, "Tangent U");
    MutableSpan<float3> out_tv = params.uninitialized_single_output_if_required<float3>(6, "Tangent V");
    MutableSpan<float3> out_d2u = params.uninitialized_single_output_if_required<float3>(7, "d2U");
    MutableSpan<float3> out_duv = params.uninitialized_single_output_if_required<float3>(8, "dUV");
    MutableSpan<float3> out_d2v = params.uninitialized_single_output_if_required<float3>(9, "d2V");
    MutableSpan<bool> out_valid = params.uninitialized_single_output_if_required<bool>(10, "Is Valid");
    MutableSpan<float> out_k = params.uninitialized_single_output_if_required<float>(11, "Gaussian (K)");
    MutableSpan<float> out_h = params.uninitialized_single_output_if_required<float>(12, "Mean (H)");
    MutableSpan<float> out_k1 = params.uninitialized_single_output_if_required<float>(13, "Principal K1");
    MutableSpan<float> out_k2 = params.uninitialized_single_output_if_required<float>(14, "Principal K2");
    MutableSpan<float3> out_d1 = params.uninitialized_single_output_if_required<float3>(15, "Direction 1");
    MutableSpan<float3> out_d2 = params.uninitialized_single_output_if_required<float3>(16, "Direction 2");

    const bool need_curv = !out_k.is_empty() || !out_h.is_empty() || !out_k1.is_empty() ||
                           !out_k2.is_empty() || !out_d1.is_empty() || !out_d2.is_empty();
    const bool need_eval = !out_pos.is_empty() || !out_nrm.is_empty() || !out_tu.is_empty() ||
                           !out_tv.is_empty() || !out_d2u.is_empty() || !out_duv.is_empty() ||
                           !out_d2v.is_empty();

    const SurfaceGeometry *srf = geometry_set_.get_surface();
    if (srf == nullptr || srf->is_empty()) {
      mask.foreach_index([&](const int i) {
        if (!out_pos.is_empty()) out_pos[i] = float3(0.0f);
        if (!out_nrm.is_empty()) out_nrm[i] = float3(0.0f, 0.0f, 1.0f);
        if (!out_tu.is_empty()) out_tu[i] = float3(1.0f, 0.0f, 0.0f);
        if (!out_tv.is_empty()) out_tv[i] = float3(0.0f, 1.0f, 0.0f);
        if (!out_d2u.is_empty()) out_d2u[i] = float3(0.0f);
        if (!out_duv.is_empty()) out_duv[i] = float3(0.0f);
        if (!out_d2v.is_empty()) out_d2v[i] = float3(0.0f);
        if (!out_valid.is_empty()) out_valid[i] = false;
        if (!out_k.is_empty()) out_k[i] = 0.0f;
        if (!out_h.is_empty()) out_h[i] = 0.0f;
        if (!out_k1.is_empty()) out_k1[i] = 0.0f;
        if (!out_k2.is_empty()) out_k2[i] = 0.0f;
        if (!out_d1.is_empty()) out_d1[i] = float3(1.0f, 0.0f, 0.0f);
        if (!out_d2.is_empty()) out_d2[i] = float3(0.0f, 1.0f, 0.0f);
      });
      return;
    }

    const int max_s = srf->surfaces_num() - 1;
    mask.foreach_index([&](const int i) {
      const int f = std::clamp(srf_idx[i], 0, max_s);
      const double2 du = srf->domain_u(f), dv = srf->domain_v(f);
      const double u = du.x + (du.y - du.x) * std::clamp(double(u_in[i]), 0.0, 1.0);
      const double v = dv.x + (dv.y - dv.x) * std::clamp(double(v_in[i]), 0.0, 1.0);
      if (need_eval) {
        const SurfaceEvalResult ev = srf->evaluate(f, u, v);
        if (!out_pos.is_empty()) out_pos[i] = float3(ev.position);
        if (!out_nrm.is_empty()) out_nrm[i] = float3(ev.normal);
        if (!out_tu.is_empty()) out_tu[i] = float3(ev.du);
        if (!out_tv.is_empty()) out_tv[i] = float3(ev.dv);
        if (!out_d2u.is_empty()) out_d2u[i] = float3(ev.duu);
        if (!out_duv.is_empty()) out_duv[i] = float3(ev.duv);
        if (!out_d2v.is_empty()) out_d2v[i] = float3(ev.dvv);
      }
      if (!out_valid.is_empty()) {
        out_valid[i] = srf->is_point_inside_trim(f, u, v);
      }
      if (need_curv) {
        const SurfaceCurvatureResult c = srf->evaluate_curvature(f, u, v);
        if (!out_k.is_empty()) out_k[i] = float(c.gaussian);
        if (!out_h.is_empty()) out_h[i] = float(c.mean);
        if (!out_k1.is_empty()) out_k1[i] = float(c.k1);
        if (!out_k2.is_empty()) out_k2[i] = float(c.k2);
        if (!out_d1.is_empty()) out_d1[i] = float3(c.dir1);
        if (!out_d2.is_empty()) out_d2[i] = float3(c.dir2);
      }
    });
  }
};

/* 71. GeometryNodeSurfaceEvaluate (Merged with Curvature + Full Field Evaluation) */
static void dec_eval(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface");
  auto &srf_idx = b.add_input<decl::Int>("Surface Index"_ustr).default_value(0).min(0).structure_type(StructureType::Dynamic).description("Index of the NURBS surface to evaluate");
  auto &u_in = b.add_input<decl::Float>("U"_ustr).default_value(0.5f).min(0.0f).max(1.0f).structure_type(StructureType::Dynamic).description("Normalized U parameter in [0, 1]");
  auto &v_in = b.add_input<decl::Float>("V"_ustr).default_value(0.5f).min(0.0f).max(1.0f).structure_type(StructureType::Dynamic).description("Normalized V parameter in [0, 1]");

  const std::array<int, 3> dyn = {srf_idx.index(), u_in.index(), v_in.index()};

  b.add_output<decl::Vector>("Position"_ustr).propagate_references(dyn).inferred_structure_type(dyn).description("Exact 3D point on the surface");
  b.add_output<decl::Vector>("Normal"_ustr).propagate_references(dyn).inferred_structure_type(dyn).description("Analytical unit surface normal");
  b.add_output<decl::Vector>("Tangent U"_ustr).propagate_references(dyn).inferred_structure_type(dyn).description("First partial derivative dS/du");
  b.add_output<decl::Vector>("Tangent V"_ustr).propagate_references(dyn).inferred_structure_type(dyn).description("First partial derivative dS/dv");
  b.add_output<decl::Bool>("Is Valid"_ustr).propagate_references(dyn).inferred_structure_type(dyn).description("True if (U, V) lies on the active surface (outside any trimmed hole)");

  auto &ders = b.add_panel("Derivatives"_ustr).default_closed(true).description("Second-order partial derivatives");
  ders.add_output<decl::Vector>("d2U"_ustr).propagate_references(dyn).inferred_structure_type(dyn).description("Second partial derivative d2S/du2");
  ders.add_output<decl::Vector>("dUV"_ustr).propagate_references(dyn).inferred_structure_type(dyn).description("Mixed partial twist derivative d2S/dudv");
  ders.add_output<decl::Vector>("d2V"_ustr).propagate_references(dyn).inferred_structure_type(dyn).description("Second partial derivative d2S/dv2");

  auto &curv = b.add_panel("Curvature"_ustr).default_closed(true).description("Analytical Gaussian, Mean, and Principal curvatures");
  curv.add_output<decl::Float>("Gaussian (K)"_ustr).propagate_references(dyn).inferred_structure_type(dyn).description("Gaussian curvature K = k1 * k2");
  curv.add_output<decl::Float>("Mean (H)"_ustr).propagate_references(dyn).inferred_structure_type(dyn).description("Mean curvature H = (k1 + k2) / 2");
  curv.add_output<decl::Float>("Principal K1"_ustr).propagate_references(dyn).inferred_structure_type(dyn).description("Maximum principal curvature");
  curv.add_output<decl::Float>("Principal K2"_ustr).propagate_references(dyn).inferred_structure_type(dyn).description("Minimum principal curvature");
  curv.add_output<decl::Vector>("Direction 1"_ustr).propagate_references(dyn).inferred_structure_type(dyn).description("Unit tangent direction of Principal K1");
  curv.add_output<decl::Vector>("Direction 2"_ustr).propagate_references(dyn).inferred_structure_type(dyn).description("Unit tangent direction of Principal K2");
}
static void exec_eval(GeoNodeExecParams params)
{
  GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  Field<int> srf_idx = params.extract_input<Field<int>>("Surface Index"_ustr);
  Field<float> u_field = params.extract_input<Field<float>>("U"_ustr);
  Field<float> v_field = params.extract_input<Field<float>>("V"_ustr);

  auto op = FieldOperation::from(std::make_shared<EvaluateSurfaceFunction>(std::move(gs)),
                                 {std::move(srf_idx), std::move(u_field), std::move(v_field)});
  params.set_output("Position"_ustr, Field<float3>(op, 0));
  params.set_output("Normal"_ustr, Field<float3>(op, 1));
  params.set_output("Tangent U"_ustr, Field<float3>(op, 2));
  params.set_output("Tangent V"_ustr, Field<float3>(op, 3));
  params.set_output("d2U"_ustr, Field<float3>(op, 4));
  params.set_output("dUV"_ustr, Field<float3>(op, 5));
  params.set_output("d2V"_ustr, Field<float3>(op, 6));
  params.set_output("Is Valid"_ustr, Field<bool>(op, 7));
  params.set_output("Gaussian (K)"_ustr, Field<float>(op, 8));
  params.set_output("Mean (H)"_ustr, Field<float>(op, 9));
  params.set_output("Principal K1"_ustr, Field<float>(op, 10));
  params.set_output("Principal K2"_ustr, Field<float>(op, 11));
  params.set_output("Direction 1"_ustr, Field<float3>(op, 12));
  params.set_output("Direction 2"_ustr, Field<float3>(op, 13));
}

/* 74. GeometryNodeSurfaceInfo */
static void dec_info(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface or B-Rep");
  b.add_input<decl::Int>("Surface Index"_ustr).default_value(0).min(0).description("Surface index to inspect");
  b.add_output<decl::Int>("Count U"_ustr).description("Control point count along U");
  b.add_output<decl::Int>("Count V"_ustr).description("Control point count along V");
  b.add_output<decl::Int>("Order U"_ustr).description("NURBS order along U (Degree + 1)");
  b.add_output<decl::Int>("Order V"_ustr).description("NURBS order along V (Degree + 1)");
  b.add_output<decl::Bool>("Is Trimmed"_ustr).description("True if the surface has active trimming loops");
  b.add_output<decl::Int>("Loop Count"_ustr).description("Number of outer and inner trim loops");
  b.add_output<decl::Bool>("Is Closed Solid"_ustr).description("True if the B-Rep forms a watertight solid");
}
static void exec_info(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gs.has_surface() || gs.get_surface()->is_empty()) {
    params.set_default_remaining_outputs();
    return;
  }
  const SurfaceGeometry &srf = *gs.get_surface();
  const int f = std::clamp(params.extract_input<int>("Surface Index"_ustr), 0, srf.surfaces_num() - 1);
  bool closed = false;
  for (const bke::BRepShell &sh : srf.shells_) {
    if (sh.is_closed_solid && sh.face_indices.contains(f)) {
      closed = true;
      break;
    }
  }
  params.set_output("Count U"_ustr, srf.count_u_[f]);
  params.set_output("Count V"_ustr, srf.count_v_[f]);
  params.set_output("Order U"_ustr, int(srf.order_u_[f]));
  params.set_output("Order V"_ustr, int(srf.order_v_[f]));
  params.set_output("Is Trimmed"_ustr, srf.is_trimmed(f));
  params.set_output("Loop Count"_ustr, srf.loops_num_for_surface(f));
  params.set_output("Is Closed Solid"_ustr, closed);
}

/* 75. GeometryNodeSurfaceContinuityCheck */
static void dec_cont_check(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Surface A"_ustr).supported_type(GeometryComponent::Type::Surface).description("First adjacent surface");
  b.add_input<decl::Geometry>("Surface B"_ustr).supported_type(GeometryComponent::Type::Surface).description("Second adjacent surface");
  b.add_input<decl::Int>("Samples"_ustr).default_value(32).min(4).max(256).description("Number of sample points along the shared seam");
  b.add_output<decl::Float>("Max Gap (G0)"_ustr).description("Maximum positional gap along the seam");
  b.add_output<decl::Float>("Max Angle Deg (G1)"_ustr).description("Maximum normal angle discrepancy in degrees");
  b.add_output<decl::Float>("Max Curvature Diff (G2)"_ustr).description("Maximum relative curvature discontinuity");
}
static void exec_cont_check(GeoNodeExecParams params)
{
  const GeometrySet ga = params.extract_input<GeometrySet>("Surface A"_ustr);
  const GeometrySet gb = params.extract_input<GeometrySet>("Surface B"_ustr);
  if (!ga.has_surface() || !gb.has_surface()) {
    params.set_default_remaining_outputs();
    return;
  }
  const ContinuityCheckResult r = surface_edge_continuity_check(
      *ga.get_surface(), *gb.get_surface(), params.extract_input<int>("Samples"_ustr));
  params.set_output("Max Gap (G0)"_ustr, r.max_gap);
  params.set_output("Max Angle Deg (G1)"_ustr, r.max_g1_angle_deg);
  params.set_output("Max Curvature Diff (G2)"_ustr, r.max_g2_rel_diff);
}

/* 76. GeometryNodeSurfaceMassProperties */
static void dec_mass(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("NURBS surface or closed B-Rep solid");
  b.add_output<decl::Float>("Area"_ustr).description("Exact surface area via Gauss quadrature");
  b.add_output<decl::Float>("Volume"_ustr).description("Exact enclosed solid volume");
  b.add_output<decl::Vector>("Centroid"_ustr).description("Exact center of mass");
  b.add_output<decl::Vector>("Inertia Diagonal"_ustr).description("Diagonal moments of inertia (Ixx, Iyy, Izz)");
}
static void exec_mass(GeoNodeExecParams params)
{
  const GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  if (!gs.has_surface()) {
    params.set_default_remaining_outputs();
    return;
  }
  const MassPropertiesResult r = surface_mass_properties(*gs.get_surface());
  params.set_output("Area"_ustr, float(r.area));
  params.set_output("Volume"_ustr, float(r.volume));
  params.set_output("Centroid"_ustr, float3(r.centroid));
  params.set_output("Inertia Diagonal"_ustr, float3(r.inertia_diag));
}

/* 77. GeometryNodeSurfacePointInSolid (Field-evaluated Point-in-B-Rep) */
class PointInBRepFunction : public mf::MultiFunction {
 private:
  GeometrySet geometry_set_;

 public:
  explicit PointInBRepFunction(GeometrySet geometry_set)
      : geometry_set_(std::move(geometry_set))
  {
    static const mf::Signature signature = []() {
      mf::Signature sig;
      mf::SignatureBuilder b{"Point in B-Rep", sig};
      b.single_input<float3>("Point");
      b.single_output<bool>("Is Inside", mf::ParamFlag::SupportsUnusedOutput);
      b.single_output<int>("Classification", mf::ParamFlag::SupportsUnusedOutput);
      return sig;
    }();
    this->set_signature(&signature);
  }

  void call(const IndexMask &mask, mf::Params params, mf::Context /*context*/) const override
  {
    const VArray<float3> pts = params.readonly_single_input<float3>(0, "Point");
    MutableSpan<bool> out_in = params.uninitialized_single_output_if_required<bool>(1, "Is Inside");
    MutableSpan<int> out_cls = params.uninitialized_single_output_if_required<int>(2, "Classification");
    const SurfaceGeometry *srf = geometry_set_.get_surface();
    if (srf == nullptr || srf->is_empty()) {
      mask.foreach_index([&](const int i) {
        if (!out_in.is_empty()) out_in[i] = false;
        if (!out_cls.is_empty()) out_cls[i] = -1;
      });
      return;
    }
    mask.foreach_index([&](const int i) {
      const int cls = surface_point_in_solid(*srf, pts[i]);
      if (!out_in.is_empty()) out_in[i] = (cls > 0);
      if (!out_cls.is_empty()) out_cls[i] = cls;
    });
  }
};

static void dec_pis(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("B-Rep"_ustr).supported_type(GeometryComponent::Type::Surface).description("Closed B-Rep solid");
  auto &pt = b.add_input<decl::Vector>("Point"_ustr).structure_type(StructureType::Dynamic).default_input_type(NODE_DEFAULT_INPUT_POSITION_FIELD).description("3D query position field to classify against the B-Rep solid");
  const std::array<int, 1> dyn = {pt.index()};
  b.add_output<decl::Bool>("Is Inside"_ustr).propagate_references(dyn).inferred_structure_type(dyn).description("True if Point lies strictly inside the B-Rep solid");
  b.add_output<decl::Int>("Classification"_ustr).propagate_references(dyn).inferred_structure_type(dyn).description("1: Inside, 0: On Boundary, -1: Outside");
}
static void exec_pis(GeoNodeExecParams params)
{
  GeometrySet gs = params.extract_input<GeometrySet>("B-Rep"_ustr);
  Field<float3> pt_field = params.extract_input<Field<float3>>("Point"_ustr);
  auto op = FieldOperation::from(std::make_shared<PointInBRepFunction>(std::move(gs)),
                                 {std::move(pt_field)});
  params.set_output("Is Inside"_ustr, Field<bool>(op, 0));
  params.set_output("Classification"_ustr, Field<int>(op, 1));
}

/* 78. GeometryNodeSurfaceAnalysisOverlay */
static const EnumPropertyItem disp_items[] = {
    {int(SurfaceDisplayMode::Shaded), "SHADED", 0, N_("Shaded"), "Normal shaded appearance"},
    {int(SurfaceDisplayMode::Zebra), "ZEBRA", 0, N_("Zebra Stripes"), "Reflection zebra stripes for inspecting G1/G2 continuity"},
    {int(SurfaceDisplayMode::EnvMap), "EMAP", 0, N_("Environment Map"), "Normal-mapped reflection environment shading"},
    {int(SurfaceDisplayMode::GaussianCurvature), "GAUSSIAN", 0, N_("Gaussian Curvature"), "False-color map of Gaussian curvature K"},
    {int(SurfaceDisplayMode::MeanCurvature), "MEAN", 0, N_("Mean Curvature"), "False-color map of Mean curvature H"},
    {int(SurfaceDisplayMode::DraftAngle), "DRAFT", 0, N_("Draft Angle"), "Red/green mold undercut diagnostic along Direction"},
    {0, nullptr, 0, nullptr, nullptr},
};
static void dec_overlay(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Surface"_ustr).supported_type(GeometryComponent::Type::Surface).description("Input NURBS surface");
  b.add_output<decl::Geometry>("Surface"_ustr).description("Surface tagged with diagnostic color attribute").align_with_previous();
  b.add_input<decl::Menu>("Mode"_ustr).static_items(disp_items).default_value(SurfaceDisplayMode::Zebra).description("Surface quality diagnostic shader mode (writes SurfaceAnalysisColor)");
  b.add_input<decl::Float>("Scale"_ustr)
      .default_value(12.0f)
      .min(0.1f)
      .description("Zebra stripe density or curvature color sensitivity")
      .usage_by_menu("Mode"_ustr,
                     {int(SurfaceDisplayMode::Zebra),
                      int(SurfaceDisplayMode::GaussianCurvature),
                      int(SurfaceDisplayMode::MeanCurvature)});
  b.add_input<decl::Vector>("Direction"_ustr)
      .default_value(float3(0, 0, 1))
      .description("Zebra stripe axis or mold pull direction")
      .usage_by_menu("Mode"_ustr,
                     {int(SurfaceDisplayMode::Zebra), int(SurfaceDisplayMode::DraftAngle)});
}
static void exec_overlay(GeoNodeExecParams params)
{
  GeometrySet gs = params.extract_input<GeometrySet>("Surface"_ustr);
  const int8_t mode = int8_t(params.extract_input<MenuValue>("Mode"_ustr).value);
  const float scale = params.extract_input<float>("Scale"_ustr);
  const float3 dir = params.extract_input<float3>("Direction"_ustr);
  if (SurfaceGeometry *srf = gs.get_surface_for_write()) {
    bke::MutableAttributeAccessor attrs = srf->attributes_for_write();
    if (bke::SpanAttributeWriter<int8_t> dm = attrs.lookup_or_add_for_write_span<int8_t>(
            "display_mode", AttrDomain::Face))
    {
      dm.span.fill(mode);
      dm.finish();
    }
    if (bke::SpanAttributeWriter<float4> dp = attrs.lookup_or_add_for_write_span<float4>(
            "display_param", AttrDomain::Face))
    {
      dp.span.fill(float4(dir.x, dir.y, dir.z, scale));
      dp.finish();
    }
  }
  params.set_output("Surface"_ustr, gs);
}

static void register_surface_morph_analyze_nodes()
{
  reg_node("GeometryNodeSurfaceFlowAlongSurface", "NURBS Flow Along Surface",
           "Morph arbitrary geometry from a base NURBS surface onto a target surface", dec_flow_srf, exec_flow_srf);
  reg_node("GeometryNodeSurfaceFlowAlongCurve", "NURBS Flow Along Curve",
           "Deform a NURBS surface from a base curve frame onto a target curve", dec_flow_crv, exec_flow_crv);
  reg_node("GeometryNodeSurfaceCageEdit", "NURBS Surface Cage Deform",
           "Deform a NURBS surface using a 3D trivariate NURBS control cage", dec_cage, exec_cage);
  reg_node("GeometryNodeSurfaceUnroll", "NURBS Unroll Surface",
           "Unroll a developable NURBS surface flat onto the XY plane preserving arc lengths", dec_unroll, exec_unroll);

  reg_node("GeometryNodeSurfaceEvaluate", "NURBS Evaluate Surface",
           "Analytically evaluate position, normal, partial derivatives, trim state, and curvature at (u, v)", dec_eval, exec_eval);
  reg_node("GeometryNodeSurfaceInfo", "NURBS Surface Info",
           "Inspect surface UV control point counts, orders, trim loops, and solid state", dec_info, exec_info);
  reg_node("GeometryNodeSurfaceContinuityCheck", "NURBS Surface Difference",
           "Measure G0 gap, G1 normal angle deviation, and G2 curvature deviation between surfaces", dec_cont_check, exec_cont_check);
  reg_node("GeometryNodeSurfaceMassProperties", "NURBS Surface Properties",
           "Compute exact surface area, solid volume, centroid, and inertia via Gauss quadrature", dec_mass, exec_mass);
  reg_node("GeometryNodeSurfacePointInSolid", "NURBS Point in B-Rep",
           "Classify whether a 3D point lies inside, outside, or on a closed B-Rep solid", dec_pis, exec_pis);
  reg_node("GeometryNodeSurfaceAnalysisOverlay", "NURBS Surface Analysis",
           "Tag surfaces with Zebra stripes, Environment Map, Curvature, or Draft Angle display mode", dec_overlay, exec_overlay);
}
NOD_REGISTER_NODE(register_surface_morph_analyze_nodes)

}  // namespace blender::nodes::node_geo_surface_morph_analyze_cc
