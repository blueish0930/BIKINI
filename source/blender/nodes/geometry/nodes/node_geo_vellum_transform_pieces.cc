/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <Eigen/Dense>
#include <Eigen/SVD>

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"

#include "node_geo_vellum_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_vellum_transform_pieces_cc {

struct PieceTransform {
  Eigen::Matrix3f R = Eigen::Matrix3f::Identity();
  float3 c_rest = float3(0.0f);
  float3 c_sim = float3(0.0f);
  bool valid = false;
};

static Vector<int> compute_mesh_islands(const Mesh &mesh)
{
  const int nv = mesh.verts_num;
  Vector<int> island(nv, -1);
  if (nv == 0) {
    return island;
  }
  Vector<int> parent(nv);
  for (int i = 0; i < nv; ++i) {
    parent[i] = i;
  }
  auto find_root = [&](int x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  for (const int2 &e : mesh.edges()) {
    const int ra = find_root(e[0]);
    const int rb = find_root(e[1]);
    if (ra != rb) {
      parent[rb] = ra;
    }
  }
  Map<int, int> root_to_id;
  int next_id = 0;
  for (int i = 0; i < nv; ++i) {
    const int r = find_root(i);
    island[i] = root_to_id.lookup_or_add_cb(r, [&]() { return next_id++; });
  }
  return island;
}

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  /* Single output matching first input's exact type and name (Geometry -> Geometry). */
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("High-resolution render pieces driven by the simulated Vellum proxy");
  b.add_output<decl::Geometry>("Geometry"_ustr)
      .align_with_previous()
      .description("Render pieces rigidly transformed to match the simulated Vellum proxy");

  b.add_input<decl::Geometry>("Rest Proxy"_ustr)
      .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::PointCloud})
      .description("Un-simulated rest-pose proxy mesh or points matching Simulated Proxy");
  b.add_input<decl::Geometry>("Simulated Proxy"_ustr)
      .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::PointCloud})
      .description("Simulated proxy mesh or points emitted by Vellum Solver / Extract");
  b.add_input<decl::String>("Piece Attribute"_ustr)
      .default_value("piece")
      .description(
          "Integer point attribute matching render pieces to proxy pieces (empty uses connected "
          "mesh islands)");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geo = vellum_world::realize_geometry_for_vellum(
      params.extract_input<GeometrySet>("Geometry"_ustr));
  const GeometrySet rest_geo = vellum_world::realize_geometry_for_vellum(
      params.extract_input<GeometrySet>("Rest Proxy"_ustr));
  const GeometrySet sim_geo = vellum_world::realize_geometry_for_vellum(
      params.extract_input<GeometrySet>("Simulated Proxy"_ustr));
  const std::string piece_attr_name = params.extract_input<std::string>("Piece Attribute"_ustr);

  Mesh *render_mesh = geo.get_mesh_for_write();
  if (!render_mesh || render_mesh->verts_num == 0) {
    params.set_output("Geometry"_ustr, std::move(geo));
    return;
  }

  Span<float3> rest_pos;
  Span<float3> sim_pos;
  Vector<int> proxy_piece_ids;

  if (const Mesh *rm = rest_geo.get_mesh()) {
    rest_pos = rm->vert_positions();
    if (!piece_attr_name.empty()) {
      if (const auto attr = rm->attributes().lookup<int>(piece_attr_name, bke::AttrDomain::Point)) {
        const VArraySpan<int> s(attr.varray);
        proxy_piece_ids = Vector<int>(s);
      }
    }
    if (proxy_piece_ids.is_empty()) {
      proxy_piece_ids = compute_mesh_islands(*rm);
    }
  }
  else if (const PointCloud *rp = rest_geo.get_pointcloud()) {
    rest_pos = rp->positions();
    proxy_piece_ids.resize(int(rest_pos.size()), 0);
    if (!piece_attr_name.empty()) {
      if (const auto attr = rp->attributes().lookup<int>(piece_attr_name, bke::AttrDomain::Point)) {
        const VArraySpan<int> s(attr.varray);
        proxy_piece_ids = Vector<int>(s);
      }
    }
  }

  if (const Mesh *sm = sim_geo.get_mesh()) {
    sim_pos = sm->vert_positions();
  }
  else if (const PointCloud *sp = sim_geo.get_pointcloud()) {
    sim_pos = sp->positions();
  }

  const int n_proxy = int(std::min({rest_pos.size(), sim_pos.size(), proxy_piece_ids.size()}));
  if (n_proxy == 0) {
    params.set_output("Geometry"_ustr, std::move(geo));
    return;
  }

  /* Group proxy points by piece ID and solve exact Kabsch rigid (R, t) per piece. */
  Map<int, Vector<int>> piece_verts;
  for (int i = 0; i < n_proxy; ++i) {
    piece_verts.lookup_or_add_default(proxy_piece_ids[i]).append(i);
  }

  Map<int, PieceTransform> piece_xforms;
  for (const auto &item : piece_verts.items()) {
    const Span<int> idxs = item.value;
    if (idxs.is_empty()) {
      continue;
    }
    double3 cr(0.0), cs(0.0);
    for (const int idx : idxs) {
      cr += double3(rest_pos[idx]);
      cs += double3(sim_pos[idx]);
    }
    const double inv_n = 1.0 / double(idxs.size());
    PieceTransform xf;
    xf.c_rest = float3(cr * inv_n);
    xf.c_sim = float3(cs * inv_n);
    xf.valid = true;

    if (idxs.size() >= 3) {
      Eigen::Matrix3f H = Eigen::Matrix3f::Zero();
      for (const int idx : idxs) {
        const float3 pr = rest_pos[idx] - xf.c_rest;
        const float3 ps = sim_pos[idx] - xf.c_sim;
        H += Eigen::Vector3f(ps.x, ps.y, ps.z) * Eigen::Vector3f(pr.x, pr.y, pr.z).transpose();
      }
      Eigen::JacobiSVD<Eigen::Matrix3f> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
      Eigen::Matrix3f U = svd.matrixU();
      Eigen::Matrix3f V = svd.matrixV();
      Eigen::Matrix3f R = U * V.transpose();
      if (R.determinant() < 0.0f) {
        U.col(2) *= -1.0f;
        R = U * V.transpose();
      }
      xf.R = R;
    }
    piece_xforms.add_overwrite(item.key, xf);
  }

  /* Determine render mesh piece IDs. */
  Vector<int> render_piece_ids;
  if (!piece_attr_name.empty()) {
    if (const auto attr = render_mesh->attributes().lookup<int>(piece_attr_name,
                                                                bke::AttrDomain::Point))
    {
      const VArraySpan<int> s(attr.varray);
      render_piece_ids = Vector<int>(s);
    }
  }
  if (render_piece_ids.is_empty()) {
    render_piece_ids = compute_mesh_islands(*render_mesh);
  }

  MutableSpan<float3> rpos = render_mesh->vert_positions_for_write();
  for (const int vi : IndexRange(rpos.size())) {
    const int pid = render_piece_ids[vi];
    if (const PieceTransform *xf = piece_xforms.lookup_ptr(pid)) {
      if (xf->valid) {
        const float3 d = rpos[vi] - xf->c_rest;
        const Eigen::Vector3f v = xf->R * Eigen::Vector3f(d.x, d.y, d.z);
        rpos[vi] = float3(v.x(), v.y(), v.z()) + xf->c_sim;
      }
    }
  }
  render_mesh->tag_positions_changed();

  params.set_output("Geometry"_ustr, std::move(geo));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeVellumTransformPieces"_ustr);
  ntype.ui_name = "Vellum Transform Pieces";
  ntype.ui_description =
      "Transfer rigid per-piece Kabsch/SVD rotation and translation from a simulated Vellum "
      "proxy onto high-resolution render geometry";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.default_width = 210;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_transform_pieces_cc
