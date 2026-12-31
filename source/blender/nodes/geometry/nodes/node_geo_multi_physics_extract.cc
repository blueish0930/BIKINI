/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cstdlib>
#include <string>

#include "BKE_bake_geometry_nodes_modifier.hh"
#include "BKE_global.hh"
#include "BKE_material.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_pointcloud.hh"
#include "BKE_volume.hh"

#include "BLI_listbase.hh"
#include "BLI_set.hh"

#include "DEG_depsgraph_query.hh"

#include "DNA_modifier_types.h"
#include "DNA_object_types.h"
#include "DNA_pointcloud_types.h"
#include "DNA_volume_types.h"

#include "GEO_join_geometries.hh"

#include "MOD_nodes.hh"
#include "RNA_enum_types.hh"

#include "NOD_geometry_nodes_bundle.hh"

#include "box_engine_shared.hh"
#include "node_geo_flip_world.hh"
#include "node_geo_mpm_world.hh"
#include "node_geo_multi_physics_world.hh"
#include "node_geo_pyro_world.hh"
#include "node_geo_rbd_world.hh"
#include "node_geo_vellum_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_multi_physics_extract_cc {

static const EnumPropertyItem extract_domain_items[] = {
    {int(multi_physics_world::PhysicsTargetDomain::All),
     "ALL",
     0,
     N_("All"),
     N_("Extract and join renderable geometry from all active physics domains")},
    {int(multi_physics_world::PhysicsTargetDomain::RBD),
     "RBD",
     0,
     N_("RBD"),
     N_("Extract only Rigid Body instances (preserving clean Instances and all attributes)")},
    {int(multi_physics_world::PhysicsTargetDomain::Vellum),
     "VELLUM",
     0,
     N_("Vellum"),
     N_("Extract only Vellum cloth, softbody, hair, and grain geometry")},
    {int(multi_physics_world::PhysicsTargetDomain::FLIP),
     "FLIP",
     0,
     N_("FLIP"),
     N_("Extract only FLIP fluid particle point cloud (materialized to real CPU points)")},
    {int(multi_physics_world::PhysicsTargetDomain::Pyro),
     "PYRO",
     0,
     N_("Pyro"),
     N_("Extract only Pyro Volume while preserving PyroBrickPoolDisplaySource")},
    {int(multi_physics_world::PhysicsTargetDomain::MPM),
     "MPM",
     0,
     N_("MPM"),
     N_("Extract only MPM simulated particle point cloud (materialized to real CPU points)")},
};

static bool has_active_modifier_bake(const GeoNodeExecParams &params)
{
  const Object *self_obj = params.self_object();
  if (self_obj == nullptr) {
    return false;
  }
  for (const ModifierData &md : self_obj->modifiers) {
    if (md.type != eModifierType_Nodes) {
      continue;
    }
    const auto *nmd = reinterpret_cast<const NodesModifierData *>(&md);
    if (nmd->runtime != nullptr && nmd->runtime->cache != nullptr) {
      std::lock_guard lock{nmd->runtime->cache->mutex};
      if (!nmd->runtime->cache->requested_bakes.is_empty()) {
        return true;
      }
    }
  }
  return false;
}

static bool downstream_needs_cpu_pointcloud(const GeoNodeExecParams &params)
{
  if (G.background && std::getenv("BLENDER_ALLOW_BG_GPU_PROXY") == nullptr) {
    return true;
  }
  if (has_active_modifier_bake(params)) {
    return true;
  }
  if (std::getenv("BLENDER_FLIP_USE_GPU_PROXY") == nullptr &&
      std::getenv("BLENDER_MPM_USE_GPU_PROXY") == nullptr)
  {
    return true;
  }
  if ((std::getenv("BLENDER_FLIP_FORCE_CPU_OUTPUT") != nullptr) ||
      (std::getenv("BLENDER_FLIP_DISABLE_DIRECT_VIEWPORT") != nullptr) ||
      (std::getenv("BLENDER_MPM_FORCE_CPU_OUTPUT") != nullptr))
  {
    return true;
  }
  if (const Depsgraph *depsgraph = params.depsgraph()) {
    if (DEG_get_mode(depsgraph) != DAG_EVAL_VIEWPORT) {
      return true;
    }
  }

  const bNode &extract_node = params.node();
  const bNodeTree &ntree = extract_node.owner_tree();
  if (!bke::node_tree_runtime::topology_cache_is_available(ntree)) {
    return true;
  }

  const bNodeSocket *root_out = extract_node.output_by_identifier("Geometry"_ustr);
  if (root_out == nullptr) {
    return false;
  }

  const Span<const bNode *> sim_inputs = ntree.nodes_by_type("GeometryNodeSimulationInput"_ustr);
  Vector<const bNodeSocket *> queue;
  Set<const bNodeSocket *> visited;
  auto enqueue = [&](const bNodeSocket *sock) {
    if (sock != nullptr && visited.add(sock)) {
      queue.append(sock);
    }
  };
  enqueue(root_out);

  while (!queue.is_empty()) {
    const bNodeSocket *cur = queue.pop_last();
    for (const bNodeSocket *in_sock : cur->directly_linked_sockets()) {
      if (in_sock == nullptr || !in_sock->is_available()) {
        continue;
      }
      const bNode &dst = in_sock->owner_node();
      if (&dst == &extract_node) {
        continue;
      }
      if (dst.is_muted()) {
        bool forwarded = false;
        for (const bNodeInternalLink &il : dst.internal_links()) {
          if (il.in == in_sock && il.out != nullptr) {
            enqueue(il.out);
            forwarded = true;
          }
        }
        if (!forwarded) {
          return true;
        }
        continue;
      }
      if (dst.is_reroute()) {
        if (!dst.output_sockets().is_empty()) {
          enqueue(&dst.output_socket(0));
        }
        continue;
      }
      if (ELEM(dst.type_legacy, GEO_NODE_SWITCH, GEO_NODE_MENU_SWITCH)) {
        if (in_sock->index() >= 1 && !dst.output_sockets().is_empty()) {
          enqueue(&dst.output_socket(0));
        }
        continue;
      }
      if (dst.type_legacy == GEO_NODE_JOIN_GEOMETRY) {
        if (!dst.output_sockets().is_empty()) {
          enqueue(&dst.output_socket(0));
        }
        continue;
      }
      if (ELEM(dst.type_legacy, GEO_NODE_SET_MATERIAL, GEO_NODE_TRANSFORM_GEOMETRY) &&
          in_sock->index() == 0)
      {
        if (!dst.output_sockets().is_empty()) {
          enqueue(&dst.output_socket(0));
        }
        continue;
      }
      if (dst.type_legacy == GEO_NODE_SIMULATION_OUTPUT) {
        const int idx = in_sock->index();
        if (idx >= 1) {
          const int out_idx = idx - 1;
          if (out_idx >= 0 && out_idx < dst.output_sockets().size()) {
            enqueue(&dst.output_socket(out_idx));
          }
          for (const bNode *sim_in : sim_inputs) {
            if (sim_in != nullptr && sim_in->storage != nullptr &&
                static_cast<const NodeGeometrySimulationInput *>(sim_in->storage)->output_node_id ==
                    dst.identifier &&
                idx < sim_in->output_sockets().size())
            {
              enqueue(&sim_in->output_socket(idx));
            }
          }
        }
        continue;
      }
      if (dst.is_group_output() || dst.type_legacy == GEO_NODE_VIEWER) {
        continue;
      }
      return true;
    }
  }
  return false;
}

static bool has_gpu_display_pointcloud(const bke::GeometrySet &geo)
{
  const PointCloud *pc = geo.get_pointcloud();
  return pc != nullptr && pc->totpoint == 0 && pc->runtime != nullptr &&
         pc->runtime->gpu_display_source != nullptr;
}

static void materialize_gpu_pointcloud_if_needed(bke::GeometrySet &geo)
{
  if (!has_gpu_display_pointcloud(geo)) {
    return;
  }
  const std::shared_ptr<const bke::PointCloudGpuDisplaySource> display_src =
      geo.get_pointcloud()->runtime->gpu_display_source;
  if (PointCloud *pc_mut = geo.get_pointcloud_for_write()) {
    if (display_src->materialize_into_pointcloud(*pc_mut) && pc_mut->totpoint > 0) {
      if (pc_mut->runtime != nullptr) {
        pc_mut->runtime->gpu_display_source.reset();
      }
    }
  }
}

static void collect_xpbd_geometries_sorted(const Bundle &b, Vector<bke::GeometrySet> &r_parts)
{
  if (const std::optional<StringRef> btype = b.type()) {
    if (*btype != "Blender.XPBDSolverWorld" && *btype != "XPBDSolverWorld") {
      return;
    }
  }

  Vector<std::pair<std::string, const BundleItemValue *>> entries;
  for (const auto &item : b.items()) {
    entries.append({std::string(item.key.ustr().ref()), &item.value});
  }
  std::sort(entries.begin(),
            entries.end(),
            [](const auto &a, const auto &b_item) { return a.first < b_item.first; });

  for (const auto &[key_str, val_ptr] : entries) {
    UNUSED_VARS(key_str);
    if (const std::optional<bke::GeometrySet> geo = val_ptr->as<bke::GeometrySet>()) {
      if (!geo->is_empty()) {
        r_parts.append(*geo);
      }
    }
    else if (const BundlePtr *child = val_ptr->as_pointer<BundlePtr>()) {
      if (*child) {
        collect_xpbd_geometries_sorted(**child, r_parts);
      }
    }
  }
}

static void node_declare(NodeDeclarationBuilder &b)
{
  /* Single output "Geometry" does not match input "World": keep output above all inputs. */
  b.add_output<decl::Geometry>("Geometry"_ustr)
      .description(
          "Combined renderable geometry extracted from selected physics domains in the World");

  b.add_input<decl::Bundle>("World"_ustr)
      .description(
          "Multi-Physics World or single-solver World bundle (RBD, Vellum, FLIP, Pyro, MPM)");
  b.add_input<decl::Menu>("Domain"_ustr)
      .static_items(extract_domain_items)
      .default_value(MenuValue(multi_physics_world::PhysicsTargetDomain::All))
      .optional_label()
      .description("Select which physics domain to extract (All combines all active domains)");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Geometry"_ustr)) {
    return;
  }

  BundlePtr world_in = params.extract_input<BundlePtr>("World"_ustr);
  if (!world_in) {
    params.set_default_remaining_outputs();
    return;
  }

  const int domain_sel = int(params.extract_input<MenuValue>("Domain"_ustr).value);
  const bool want_all = (domain_sel == int(multi_physics_world::PhysicsTargetDomain::All));
  const bool include_rbd = want_all ||
                           (domain_sel == int(multi_physics_world::PhysicsTargetDomain::RBD));
  const bool include_vellum = want_all ||
                              (domain_sel == int(multi_physics_world::PhysicsTargetDomain::Vellum));
  const bool include_xpbd = want_all;
  const bool include_flip = want_all ||
                            (domain_sel == int(multi_physics_world::PhysicsTargetDomain::FLIP));
  const bool include_pyro = want_all ||
                            (domain_sel == int(multi_physics_world::PhysicsTargetDomain::Pyro));
  const bool include_mpm = want_all ||
                           (domain_sel == int(multi_physics_world::PhysicsTargetDomain::MPM));

  const multi_physics_world::MultiPhysicsWorldData world =
      multi_physics_world::extract_multi_physics_world(world_in.get());
  const bool need_cpu_pc = downstream_needs_cpu_pointcloud(params);

  Vector<bke::GeometrySet> parts;

  /* 1. RBD: resolve bodies and keep Instances + Mesh + PointCloud (PointCloud RBD spheres),
   * while stripping internal Compound collision proxy PointClouds/Meshes from render output. */
  if (include_rbd && world.has_rbd()) {
    const rbd_world::RbdWorldExtracted rbd_ext = rbd_world::extract_rbd_world(
        world.rbd_world.get());
    bke::GeometrySet rbd_geo = rbd_world::resolve_world_bodies(rbd_ext, {});
    if (!rbd_geo.is_empty()) {
      rbd_geo.keep_only({bke::GeometryComponent::Type::Mesh,
                         bke::GeometryComponent::Type::Instance,
                         bke::GeometryComponent::Type::PointCloud});
      if (const PointCloud *pc = rbd_geo.get_pointcloud();
          pc != nullptr && box_engine::pointcloud_is_compound_proxy_only(*pc))
      {
        rbd_geo.remove(bke::GeometryComponent::Type::PointCloud);
      }
      if (const Mesh *mesh = rbd_geo.get_mesh();
          mesh != nullptr && box_engine::mesh_is_compound_proxy(*mesh))
      {
        rbd_geo.remove(bke::GeometryComponent::Type::Mesh);
      }
      if (!rbd_geo.is_empty()) {
        parts.append(std::move(rbd_geo));
      }
    }
  }

  /* 2. Vellum: extract vellum_geometry (or initial body geometries if pre-step). */
  if (include_vellum && world.has_vellum()) {
    vellum_world::VellumWorldExtracted vellum_ext = vellum_world::extract_vellum_world(
        world.vellum_world.get());
    if (!vellum_ext.combined_geo.is_empty()) {
      parts.append(std::move(vellum_ext.combined_geo));
    }
    else {
      for (geometry::DeformableBodyDesc &bd : vellum_ext.bodies) {
        if (!bd.geometry.is_empty()) {
          parts.append(std::move(bd.geometry));
        }
      }
    }
  }

  /* 3. XPBD: collect all SOCK_GEOMETRY items from XPBD sub-world / bundle. */
  if (include_xpbd && world.has_xpbd()) {
    collect_xpbd_geometries_sorted(*world.xpbd_world, parts);
  }

  /* 4. FLIP: extract fluid PointCloud, keeping GPU display proxy zero-copy unless CPU needed. */
  if (include_flip && world.has_flip()) {
    flip_world::FlipWorldExtracted flip_ext = flip_world::extract_flip_world(
        world.flip_world.get());
    if (!flip_ext.fluid.is_empty()) {
      if (need_cpu_pc) {
        materialize_gpu_pointcloud_if_needed(flip_ext.fluid);
      }
      if (!flip_ext.fluid.is_empty()) {
        parts.append(std::move(flip_ext.fluid));
      }
    }
  }

  /* 5. Pyro: extract Volume while preserving PyroBrickPoolDisplaySource for Pyro Lighting. */
  bke::GeometrySet pyro_geo;
  if (include_pyro && world.has_pyro()) {
    pyro_world::PyroWorldExtracted pyro_ext = pyro_world::extract_pyro_world(
        world.pyro_world.get());
    if (pyro_ext.volume.has_volume()) {
      const Volume *vol_r = pyro_ext.volume.get_volume();
      if (vol_r != nullptr && vol_r->totcol == 0) {
        if (const Object *self_ob = params.self_object()) {
          if (Material *ob_mat = BKE_object_material_get(const_cast<Object *>(self_ob), 1)) {
            if (Volume *vol_w = pyro_ext.volume.get_volume_for_write()) {
              BKE_id_material_eval_assign(&vol_w->id, 1, ob_mat);
            }
          }
        }
      }
    }
    if (!pyro_ext.volume.is_empty()) {
      pyro_geo = std::move(pyro_ext.volume);
      parts.append(pyro_geo);
    }
  }

  /* 6. MPM: extract particles PointCloud, keeping GPU display proxy zero-copy unless CPU needed. */
  if (include_mpm && world.has_mpm()) {
    mpm_world::MpmWorldExtracted mpm_ext = mpm_world::extract_mpm_world(world.mpm.get());
    bke::GeometrySet mpm_geo = std::move(mpm_ext.particles_geo);
    const bool has_gpu_proxy = has_gpu_display_pointcloud(mpm_geo);
    if (need_cpu_pc && has_gpu_proxy) {
      materialize_gpu_pointcloud_if_needed(mpm_geo);
    }
    if ((mpm_geo.get_pointcloud() == nullptr || mpm_geo.get_pointcloud()->totpoint == 0) &&
        mpm_ext.resident_handle != nullptr && (need_cpu_pc || !has_gpu_proxy))
    {
      geometry::MpmExtractOptions mpm_opts;
      geometry::MpmParticleData mat_pd;
      std::string mat_err;
      if (geometry::mpm_resident_materialize_particles(
              *mpm_ext.resident_handle, mpm_opts, mat_pd, mat_err) &&
          !mat_pd.positions.is_empty())
      {
        const float default_r = mpm_ext.container.present ?
                                    (mpm_ext.container.particle_separation * 0.5f) :
                                    0.01f;
        const geometry::MpmResidentInfo rinfo = geometry::mpm_resident_get_info(
            *mpm_ext.resident_handle);
        const float r = (rinfo.particle_radius > 0.0f) ? rinfo.particle_radius : default_r;
        mpm_geo = GeometrySet::from_pointcloud(
            mpm_world::build_mpm_pointcloud(mat_pd, r, mpm_opts));
      }
    }
    if (!mpm_geo.is_empty()) {
      parts.append(std::move(mpm_geo));
    }
  }

  if (parts.is_empty()) {
    params.set_default_remaining_outputs();
    return;
  }
  if (parts.size() == 1) {
    params.set_output("Geometry"_ustr, std::move(parts[0]));
    return;
  }

  int pointcloud_part_count = 0;
  for (const bke::GeometrySet &p : parts) {
    if (p.has_pointcloud()) {
      pointcloud_part_count++;
    }
  }
  bke::GeometrySet gpu_pc_geo;
  if (pointcloud_part_count > 1) {
    /* Multiple point clouds cannot share a single PointCloud::gpu_display_source slot:
     * materialize GPU proxies so join_geometries merges all domains cleanly. */
    for (bke::GeometrySet &p : parts) {
      materialize_gpu_pointcloud_if_needed(p);
    }
  }
  else {
    for (const bke::GeometrySet &p : parts) {
      if (has_gpu_display_pointcloud(p)) {
        gpu_pc_geo = p;
        break;
      }
    }
  }

  bke::GeometrySet joined = geometry::join_geometries(parts, {});
  /* Ensure Pyro Volume component (and its PyroBrickPoolDisplaySource) is preserved if present. */
  if (pyro_geo.has_volume() && !joined.has_volume()) {
    if (const bke::GeometryComponent *vol_comp = pyro_geo.get_component(
            bke::GeometryComponent::Type::Volume))
    {
      joined.add(*vol_comp);
    }
  }
  /* Ensure single 0-point GPU PointCloud display proxy is preserved across join_geometries. */
  if (gpu_pc_geo.has_pointcloud() && !has_gpu_display_pointcloud(joined)) {
    if (!joined.has_pointcloud()) {
      if (const bke::GeometryComponent *pc_comp = gpu_pc_geo.get_component(
              bke::GeometryComponent::Type::PointCloud))
      {
        joined.add(*pc_comp);
      }
    }
    else if (PointCloud *pc_w = joined.get_pointcloud_for_write()) {
      if (pc_w->totpoint == 0 && pc_w->runtime != nullptr) {
        pc_w->runtime->gpu_display_source =
            gpu_pc_geo.get_pointcloud()->runtime->gpu_display_source;
      }
    }
  }
  params.set_output("Geometry"_ustr, std::move(joined));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeMultiPhysicsExtract"_ustr);
  ntype.ui_name = "Extract Physics Geometry";
  ntype.ui_description =
      "Extract and join renderable geometry from a Multi-Physics World or any individual physics "
      "solver World bundle";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.default_width = 210;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_multi_physics_extract_cc
