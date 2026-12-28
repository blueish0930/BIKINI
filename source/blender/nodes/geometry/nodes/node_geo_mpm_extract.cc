/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <string>

#include "BKE_pointcloud.hh"

#include "DNA_pointcloud_types.h"

#include "GEO_join_geometries.hh"

#include "node_geo_mpm_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_mpm_extract_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  /* All outputs strictly above input per Blender node authoring guidelines. */
  b.add_output<decl::Geometry>("Particles"_ustr)
      .description(
          "Simulated MPM particles (stays zero-readback on GPU for live viewport playback, and "
          "automatically materializes CPU PointCloud with velocity, material ID, volume ratio, "
          "and plastic strain when needed by downstream nodes or rendering)");
  b.add_output<decl::Geometry>("Colliders"_ustr)
      .description("Combined mesh geometry of all enabled MPM Colliders in the World");
  b.add_output<decl::Geometry>("Container"_ustr)
      .description("Container bounding box wireframe or custom bounds geometry");

  b.add_input<decl::Bundle>("World"_ustr)
      .bundle_type(mpm_bundles::mpm_world_bundle_type())
      .description("MPM World bundle output from MPM Solver");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  BundlePtr world = params.extract_input<BundlePtr>("World"_ustr);
  if (!world) {
    params.set_default_remaining_outputs();
    return;
  }

  const mpm_world::MpmWorldExtracted ext = mpm_world::extract_mpm_world(world.get());

  if (params.output_is_required("Particles"_ustr)) {
    params.set_output("Particles"_ustr, ext.particles_geo);
  }

  if (params.output_is_required("Colliders"_ustr)) {
    Vector<GeometrySet> col_geos;
    for (const mpm_world::MpmColliderEntry &ce : ext.colliders) {
      if (ce.desc.enable && !ce.desc.geometry.is_empty()) {
        col_geos.append(ce.desc.geometry);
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

  if (params.output_is_required("Container"_ustr)) {
    if (ext.container.present) {
      if (ext.container.bounds_mode == geometry::MpmBoundsMode::FromGeometry &&
          !ext.container.bounds_geometry.is_empty())
      {
        params.set_output("Container"_ustr, ext.container.bounds_geometry);
      }
      else {
        float3 bmin, bmax;
        mpm_world::resolve_container_bounds(ext.container, bmin, bmax);
        params.set_output("Container"_ustr,
                          GeometrySet::from_mesh(mpm_world::create_wire_box_mesh(bmin, bmax)));
      }
    }
    else if (ext.resident_handle != nullptr) {
      const geometry::MpmResidentInfo info = geometry::mpm_resident_get_info(*ext.resident_handle);
      if (info.bounds_max.x > info.bounds_min.x && info.bounds_max.y > info.bounds_min.y &&
          info.bounds_max.z > info.bounds_min.z)
      {
        params.set_output(
            "Container"_ustr,
            GeometrySet::from_mesh(
                mpm_world::create_wire_box_mesh(info.bounds_min, info.bounds_max)));
      }
      else {
        params.set_output("Container"_ustr, GeometrySet());
      }
    }
    else {
      params.set_output("Container"_ustr, GeometrySet());
    }
  }
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeMpmExtract"_ustr);
  ntype.ui_name = "MPM Extract";
  ntype.ui_description =
      "Extract simulated MPM Particles, Colliders, and Container bounds from an MPM World bundle";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_mpm_extract_cc
