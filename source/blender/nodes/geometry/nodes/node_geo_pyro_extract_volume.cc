/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_material.hh"
#include "BKE_mesh.h"
#include "BKE_mesh.hh"
#include "BKE_volume.hh"

#include "DNA_object_types.h"
#include "DNA_volume_types.h"

#include "GEO_join_geometries.hh"

#include "NOD_geometry_nodes_pyro_bundles.hh"

#include "node_geo_pyro_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_pyro_extract_volume_cc {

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
      .bundle_type(pyro_bundles::pyro_world_bundle_type())
      .description("Pyro World bundle output from the Pyro Solver");
  b.add_output<decl::Geometry>("Volume"_ustr)
      .description("Simulated OpenVDB Volume containing density, temperature, fuel, flame, and velocity grids");
  b.add_output<decl::Geometry>("Colliders"_ustr)
      .description("Combined geometry of all enabled colliders stored in the Pyro World");
  b.add_output<decl::Geometry>("Domain"_ustr)
      .description("Domain bounds geometry or wireframe bounding box extracted from the Pyro World");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  BundlePtr world = params.extract_input<BundlePtr>("World"_ustr);
  if (!world) {
    params.set_default_remaining_outputs();
    return;
  }

  pyro_world::PyroWorldExtracted extracted = pyro_world::extract_pyro_world(world.get());

  if (params.output_is_required("Volume"_ustr)) {
    /* Inherit the modifier object's Slot 1 material when the extracted Volume has no material
     * assigned yet, so Shader Editor edits (Principled Volume) work immediately in Cycles,
     * Material Preview, and EEVEE without requiring an explicit Set Material node. */
    if (extracted.volume.has_volume()) {
      const Volume *vol_r = extracted.volume.get_volume();
      if (vol_r != nullptr && vol_r->totcol == 0) {
        if (const Object *self_ob = params.self_object()) {
          if (Material *ob_mat = BKE_object_material_get(const_cast<Object *>(self_ob), 1)) {
            if (Volume *vol_w = extracted.volume.get_volume_for_write()) {
              BKE_id_material_eval_assign(&vol_w->id, 1, ob_mat);
            }
          }
        }
      }
    }
    params.set_output("Volume"_ustr, std::move(extracted.volume));
  }

  if (params.output_is_required("Colliders"_ustr)) {
    Vector<GeometrySet> col_geos;
    for (const pyro_world::PyroColliderData &c : extracted.colliders) {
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
    if (extracted.domain.present) {
      if (extracted.domain.bounds_mode == 1 && !extracted.domain.geometry.is_empty()) {
        params.set_output("Domain"_ustr, std::move(extracted.domain.geometry));
      }
      else {
        float3 dmin, dmax;
        pyro_world::resolve_domain_bounds(extracted.domain, dmin, dmax);
        params.set_output("Domain"_ustr,
                          GeometrySet::from_mesh(create_domain_wire_box(dmin, dmax)));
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
  geo_node_type_base(&ntype, "GeometryNodePyroExtractVolume"_ustr, GEO_NODE_PYRO_EXTRACT_VOLUME);
  ntype.ui_name = "Pyro Extract Volume";
  ntype.ui_description = "Extract simulated OpenVDB Volume, colliders, and domain hull from Pyro World";
  ntype.enum_name_legacy = "PYRO_EXTRACT_VOLUME";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_pyro_extract_volume_cc
