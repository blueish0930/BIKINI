/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_mesh.h"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"

#include "DNA_pointcloud_types.h"

#include "GEO_join_geometries.hh"

#include "NOD_geometry_nodes_flip_bundles.hh"

#include "node_geometry_util.hh"
#include "node_geo_flip_world.hh"

namespace blender::nodes::node_geo_flip_extract_fluid_cc {

static Mesh *create_domain_wire_box(const float3 &min_v, const float3 &max_v)
{
  Mesh *mesh = BKE_mesh_new_nomain(8, 12, 0, 0);
  MutableSpan<float3> verts = mesh->vert_positions_for_write();
  verts[0] = float3(min_v.x, min_v.y, min_v.z);
  verts[1] = float3(max_v.x, min_v.y, min_v.z);
  verts[2] = float3(max_v.x, max_v.y, min_v.z);
  verts[3] = float3(min_v.x, max_v.y, min_v.z);
  verts[4] = float3(min_v.x, min_v.y, max_v.z);
  verts[5] = float3(max_v.x, min_v.y, max_v.z);
  verts[6] = float3(max_v.x, max_v.y, max_v.z);
  verts[7] = float3(min_v.x, max_v.y, max_v.z);

  MutableSpan<int2> edges = mesh->edges_for_write();
  edges[0] = int2(0, 1);
  edges[1] = int2(1, 2);
  edges[2] = int2(2, 3);
  edges[3] = int2(3, 0);
  edges[4] = int2(4, 5);
  edges[5] = int2(5, 6);
  edges[6] = int2(6, 7);
  edges[7] = int2(7, 4);
  edges[8] = int2(0, 4);
  edges[9] = int2(1, 5);
  edges[10] = int2(2, 6);
  edges[11] = int2(3, 7);
  return mesh;
}

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Bundle>("World"_ustr)
      .bundle_type(flip_bundles::flip_world_bundle_type())
      .description("FLIP World bundle containing simulation fluid, colliders, and domain data");
  b.add_output<decl::Geometry>("Fluid"_ustr)
      .description("Simulated fluid particles as a real point cloud (GPU-resident particles are "
                   "materialized to CPU points)");
  b.add_output<decl::Geometry>("Colliders"_ustr)
      .description("Combined geometry of enabled colliders from the FLIP World bundle");
  b.add_output<decl::Geometry>("Domain"_ustr)
      .description("Domain geometry or wireframe bounding box representing simulation extents");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  BundlePtr world = params.extract_input<BundlePtr>("World"_ustr);
  if (!world) {
    params.set_default_remaining_outputs();
    return;
  }

  flip_world::FlipWorldExtracted extracted = flip_world::extract_flip_world(world.get());

  if (params.output_is_required("Fluid"_ustr)) {
    /* The solver exposes live playback as a 0-point GPU-resident proxy PointCloud. Materialize it
     * into real CPU points on this extracted copy only (the World bundle's resident GPU handle
     * is untouched) so Spreadsheet, Join Geometry, and Group Output see real particles. */
    if (const PointCloud *src_pc = extracted.fluid.get_pointcloud();
        src_pc != nullptr && src_pc->totpoint == 0 && src_pc->runtime != nullptr &&
        src_pc->runtime->gpu_display_source != nullptr)
    {
      const std::shared_ptr<const bke::PointCloudGpuDisplaySource> display_src =
          src_pc->runtime->gpu_display_source;
      if (PointCloud *pc_mut = extracted.fluid.get_pointcloud_for_write()) {
        if (display_src->materialize_into_pointcloud(*pc_mut) && pc_mut->totpoint > 0) {
          if (pc_mut->runtime != nullptr) {
            pc_mut->runtime->gpu_display_source.reset();
          }
        }
      }
    }
    params.set_output("Fluid"_ustr, std::move(extracted.fluid));
  }

  if (params.output_is_required("Colliders"_ustr)) {
    Vector<GeometrySet> col_geos;
    for (const flip_world::FlipColliderData &c : extracted.colliders) {
      if (c.enable && !c.geometry.is_empty()) {
        col_geos.append(c.geometry);
      }
    }
    if (col_geos.is_empty()) {
      params.set_output("Colliders"_ustr, GeometrySet());
    }
    else if (col_geos.size() == 1) {
      params.set_output("Colliders"_ustr, std::move(col_geos[0]));
    }
    else {
      params.set_output("Colliders"_ustr, geometry::join_geometries(col_geos, {}));
    }
  }

  if (params.output_is_required("Domain"_ustr)) {
    float3 dmin = float3(-1.0f, -1.0f, 0.0f);
    float3 dmax = float3(1.0f, 1.0f, 2.0f);
    if (extracted.domain.present) {
      if (extracted.domain.bounds_mode == 1 && !extracted.domain.geometry.is_empty()) {
        params.set_output("Domain"_ustr, std::move(extracted.domain.geometry));
      }
      else {
        flip_world::resolve_domain_bounds(extracted.domain, dmin, dmax);
        params.set_output("Domain"_ustr, GeometrySet::from_mesh(create_domain_wire_box(dmin, dmax)));
      }
    }
    else {
      params.set_output("Domain"_ustr, GeometrySet());
    }
  }
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeFlipExtractFluid"_ustr, GEO_NODE_FLIP_EXTRACT_FLUID);
  ntype.ui_name = "FLIP Extract Fluid";
  ntype.ui_description = "Extract Fluid particles, Colliders, and Domain geometry from a FLIP World bundle";
  ntype.enum_name_legacy = "FLIP_EXTRACT_FLUID";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_extract_fluid_cc
