/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <Eigen/Dense>
#include <Eigen/SVD>

#include "BKE_curves.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"
#include "RNA_enum_types.hh"

#include "node_geo_vellum_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_vellum_reference_frame_cc {

static const EnumPropertyItem ref_mode_items[] = {
    {0,
     "TO_LOCAL",
     0,
     N_("To Local Frame"),
     N_("Transform animated geometry back into the stable rest reference frame before "
        "simulation")},
    {1,
     "TO_WORLD",
     0,
     N_("To World Frame"),
     N_("Transform simulated geometry from the local reference frame back into animated world "
        "space")},
    {0, nullptr, 0, nullptr, nullptr},
};

static Span<float3> get_positions_span(const GeometrySet &geo)
{
  if (const Mesh *m = geo.get_mesh()) {
    return m->vert_positions();
  }
  if (const Curves *c = geo.get_curves()) {
    return c->geometry.wrap().positions();
  }
  if (const PointCloud *p = geo.get_pointcloud()) {
    return p->positions();
  }
  return {};
}

/** Exact rigid Kabsch/SVD transform (R, c_rest, c_anim) mapping rest -> animated reference. */
static bool compute_rigid_kabsch(const Span<float3> rest_pts,
                                 const Span<float3> anim_pts,
                                 Eigen::Matrix3f &r_R,
                                 float3 &r_c_rest,
                                 float3 &r_c_anim)
{
  const int n = int(std::min(rest_pts.size(), anim_pts.size()));
  if (n == 0) {
    return false;
  }
  double3 cr(0.0), ca(0.0);
  for (int i = 0; i < n; ++i) {
    cr += double3(rest_pts[i]);
    ca += double3(anim_pts[i]);
  }
  const double inv_n = 1.0 / double(n);
  r_c_rest = float3(cr * inv_n);
  r_c_anim = float3(ca * inv_n);

  if (n < 3) {
    r_R = Eigen::Matrix3f::Identity();
    return true;
  }

  Eigen::Matrix3f H = Eigen::Matrix3f::Zero();
  for (int i = 0; i < n; ++i) {
    const float3 pr = rest_pts[i] - r_c_rest;
    const float3 pa = anim_pts[i] - r_c_anim;
    const Eigen::Vector3f vr(pr.x, pr.y, pr.z);
    const Eigen::Vector3f va(pa.x, pa.y, pa.z);
    H += va * vr.transpose();
  }
  Eigen::JacobiSVD<Eigen::Matrix3f> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3f U = svd.matrixU();
  Eigen::Matrix3f V = svd.matrixV();
  Eigen::Matrix3f R = U * V.transpose();
  if (R.determinant() < 0.0f) {
    U.col(2) *= -1.0f;
    R = U * V.transpose();
  }
  r_R = R;
  return true;
}

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  /* Single output matching first input's exact type and name (Geometry -> Geometry). */
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh,
                       GeometryComponent::Type::Curve,
                       GeometryComponent::Type::PointCloud})
      .description("Geometry to transform into or out of the stable local reference frame");
  b.add_output<decl::Geometry>("Geometry"_ustr)
      .align_with_previous()
      .description("Geometry transformed by the computed rigid reference frame");

  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(ref_mode_items)
      .default_value(MenuValue(0))
      .optional_label()
      .description("Direction of the reference frame transformation (To Local or To World)");
  b.add_input<decl::Geometry>("Rest Reference"_ustr)
      .supported_type({GeometryComponent::Type::Mesh,
                       GeometryComponent::Type::Curve,
                       GeometryComponent::Type::PointCloud})
      .description("Static rest-pose reference geometry (e.g. character torso or root points)");
  b.add_input<decl::Geometry>("Animated Reference"_ustr)
      .supported_type({GeometryComponent::Type::Mesh,
                       GeometryComponent::Type::Curve,
                       GeometryComponent::Type::PointCloud})
      .description("Animated reference geometry with matching point order to Rest Reference");

  {
    auto &scale = b.add_panel("Inertial Blending"_ustr)
                      .default_closed(true)
                      .description("Blend translation and rotation compensation strength");
    scale.add_input<decl::Float>("Translation Weight"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("Fraction of rigid reference translation removed or restored");
    scale.add_input<decl::Float>("Rotation Weight"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("Fraction of rigid reference rotation removed or restored");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geo = vellum_world::realize_geometry_for_vellum(
      params.extract_input<GeometrySet>("Geometry"_ustr));
  const GeometrySet rest_ref = vellum_world::realize_geometry_for_vellum(
      params.extract_input<GeometrySet>("Rest Reference"_ustr));
  const GeometrySet anim_ref = vellum_world::realize_geometry_for_vellum(
      params.extract_input<GeometrySet>("Animated Reference"_ustr));
  const int mode = params.extract_input<MenuValue>("Mode"_ustr).value;
  const float w_trans = std::clamp(params.extract_input<float>("Translation Weight"_ustr), 0.0f, 1.0f);
  const float w_rot = std::clamp(params.extract_input<float>("Rotation Weight"_ustr), 0.0f, 1.0f);

  const Span<float3> rest_pts = get_positions_span(rest_ref);
  const Span<float3> anim_pts = get_positions_span(anim_ref);
  Eigen::Matrix3f R_full = Eigen::Matrix3f::Identity();
  float3 c_rest(0.0f), c_anim(0.0f);
  if (!compute_rigid_kabsch(rest_pts, anim_pts, R_full, c_rest, c_anim)) {
    params.set_output("Geometry"_ustr, std::move(geo));
    return;
  }

  /* Blend rotation via quaternion SLERP from identity by w_rot. */
  const Eigen::Quaternionf q_id = Eigen::Quaternionf::Identity();
  const Eigen::Quaternionf q_full(R_full);
  const Eigen::Matrix3f R = q_id.slerp(w_rot, q_full).toRotationMatrix();
  const Eigen::Matrix3f R_inv = R.transpose();
  const float3 c_eff_anim = math::interpolate(c_rest, c_anim, w_trans);

  auto apply_xform = [&](MutableSpan<float3> pts) {
    for (float3 &p : pts) {
      if (mode == 0) {
        /* To Local: p_local = R^T * (p - c_eff_anim) + c_rest. */
        const float3 d = p - c_eff_anim;
        const Eigen::Vector3f v = R_inv * Eigen::Vector3f(d.x, d.y, d.z);
        p = float3(v.x(), v.y(), v.z()) + c_rest;
      }
      else {
        /* To World: p_world = R * (p - c_rest) + c_eff_anim. */
        const float3 d = p - c_rest;
        const Eigen::Vector3f v = R * Eigen::Vector3f(d.x, d.y, d.z);
        p = float3(v.x(), v.y(), v.z()) + c_eff_anim;
      }
    }
  };

  if (Mesh *mesh = geo.get_mesh_for_write()) {
    apply_xform(mesh->vert_positions_for_write());
    mesh->tag_positions_changed();
  }
  if (Curves *curves = geo.get_curves_for_write()) {
    apply_xform(curves->geometry.wrap().positions_for_write());
    curves->geometry.wrap().tag_positions_changed();
  }
  if (PointCloud *pc = geo.get_pointcloud_for_write()) {
    apply_xform(pc->positions_for_write());
    pc->tag_positions_changed();
  }

  params.set_output("Geometry"_ustr, std::move(geo));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeVellumReferenceFrame"_ustr);
  ntype.ui_name = "Vellum Reference Frame";
  ntype.ui_description =
      "Stabilize fast-moving character cloth or hair by transforming geometry into a local rigid "
      "reference frame before simulation and back to world space afterward";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.default_width = 210;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_reference_frame_cc
