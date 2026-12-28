/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Image Process: Pyro From Volume — Bridge node importing an evaluated Scene Object's
 * OpenVDB Volume (e.g. Geometry Nodes `Pyro Solver` / `Pyro Dynamics`) or direct
 * GeometrySet Volume directly into a GTE `PyroVolumeData` Bundle for `Pyro Light`. */

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_task.hh"

#include "DNA_ID.h"
#include "DNA_node_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"
#include "DNA_volume_types.h"

#include "BKE_geometry_set.hh"
#include "BKE_layer.hh"
#include "BKE_lib_id.hh"
#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_socket_value.hh"
#include "BKE_object.hh"
#include "BKE_object_types.hh"
#include "BKE_scene.hh"
#include "BKE_volume.hh"
#include "BKE_volume_grid.hh"
#include "BKE_volume_openvdb.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_query.hh"

#include "NOD_image_geometry_cache.hh"
#include "NOD_image_points.hh"
#include "NOD_image_pyro_volume3d.hh"
#include "NOD_socket_declarations.hh"
#include "NOD_socket_declarations_geometry.hh"

#include "RE_pipeline.h"
#include "render_types.h"

#include "node_image_util.hh"

#ifdef WITH_OPENVDB
#  include <openvdb/openvdb.h>
#  include <openvdb/tools/Interpolation.h>
#endif

namespace blender::nodes::node_image_pyro_from_volume_cc {

using namespace blender::compositor;

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Object>("Object"_ustr)
      .description(
          "Scene Object with a Volume or Geometry Nodes Pyro modifier to import into GTE");
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .description("Optional direct Geometry input (overrides Object if connected)");
  b.add_input<decl::Float>("Density Scale"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(100.0f)
      .description("Multiplier applied to the imported density grid");
  b.add_input<decl::Float>("Temperature Scale"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(100.0f)
      .description("Multiplier applied to the imported temperature grid");
  b.add_input<decl::Float>("Flame Scale"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(100.0f)
      .description("Multiplier applied to the imported flame grid");
  b.add_input<decl::Bool>("Convert Z-Up to Y-Up"_ustr)
      .default_value(true)
      .description("Rotate Blender Z-up OpenVDB coordinates into GTE Y-up Pyro Light space");
  b.add_input<decl::Bool>("Apply Transform"_ustr)
      .default_value(true)
      .description("Apply the Object world transform to the imported volume");
  b.add_input<decl::Int>("Max Resolution"_ustr)
      .default_value(192)
      .min(16)
      .max(512)
      .description("Maximum voxel resolution along the largest axis of the normalized domain");
  b.add_input<decl::Float>("Padding"_ustr)
      .default_value(0.05f)
      .min(0.0f)
      .max(0.35f)
      .subtype(PROP_FACTOR)
      .description("Normalized margin padding around the volume inside the unit domain");

  b.add_output<decl::Bundle>("Volume"_ustr)
      .description("Output 3D Pyro Volume bundle ready for Pyro Light or simulation nodes");
  b.add_output<decl::Vector>("Bounds Min"_ustr)
      .description("Minimum corner of the imported volume world-space bounding box");
  b.add_output<decl::Vector>("Bounds Max"_ustr)
      .description("Maximum corner of the imported volume world-space bounding box");
  b.add_output<decl::Float>("Voxel Size"_ustr)
      .description("Normalized voxel size in the unit [0..1]^3 volume domain");
}

static Depsgraph *get_depsgraph_for_context(const Context &context)
{
  const Scene &scene = context.get_scene();
  Render *render = RE_GetSceneRender(&scene);
  if (render && render->pipeline_depsgraph) {
    return render->pipeline_depsgraph;
  }
  Main &bmain = const_cast<Main &>(context.get_main());
  ViewLayer *vl = BKE_view_layer_default_view(&const_cast<Scene &>(scene));
  if (!vl) {
    return nullptr;
  }
  Depsgraph *dg = BKE_scene_get_depsgraph(&const_cast<Scene &>(scene), vl);
  if (!dg) {
    dg = BKE_scene_ensure_depsgraph(&bmain, &const_cast<Scene &>(scene), vl);
  }
  if (dg) {
    BKE_scene_graph_update_tagged(dg, &bmain);
  }
  return dg;
}

class PyroFromVolumeOperation : public NodeOperation {
 public:
  PyroFromVolumeOperation(Context &context, const bNode &node) : NodeOperation(context, node)
  {
    if (this->has_input("Geometry")) {
      InputDescriptor &desc = this->get_input_descriptor("Geometry"_ustr);
      desc.skip_type_conversion = true;
      desc.expects_single_value = true;
      desc.realization_mode = InputRealizationMode::None;
    }
  }

  Domain compute_domain() override
  {
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    const float dens_scale =
        this->has_input("Density Scale") ?
            std::max(this->get_input("Density Scale"_ustr).get_single_value_default<float>(), 0.0f) :
            1.0f;
    const float temp_scale =
        this->has_input("Temperature Scale") ?
            std::max(this->get_input("Temperature Scale"_ustr).get_single_value_default<float>(),
                     0.0f) :
            1.0f;
    const float flame_scale =
        this->has_input("Flame Scale") ?
            std::max(this->get_input("Flame Scale"_ustr).get_single_value_default<float>(), 0.0f) :
            1.0f;
    const bool convert_z_up =
        this->has_input("Convert Z-Up to Y-Up") ?
            this->get_input("Convert Z-Up to Y-Up"_ustr).get_single_value_default<bool>() :
            true;
    const bool apply_tf =
        this->has_input("Apply Transform") ?
            this->get_input("Apply Transform"_ustr).get_single_value_default<bool>() :
            true;
    const int max_res =
        this->has_input("Max Resolution") ?
            std::clamp(this->get_input("Max Resolution"_ustr).get_single_value_default<int>(), 16, 512) :
            192;
    const float padding =
        this->has_input("Padding") ?
            std::clamp(this->get_input("Padding"_ustr).get_single_value_default<float>(), 0.0f, 0.35f) :
            0.05f;

    const Volume *vdb_vol = nullptr;
    float4x4 ob_to_world = float4x4::identity();
    bke::GeometrySet owned_geo;

    if (this->has_input("Geometry")) {
      const Result &geo_in = this->get_input("Geometry"_ustr);
      if (geo_in.type() == ResultType::Geometry && geo_in.is_allocated()) {
        if (const GeometryPtr gp = geo_in.get_single_value<GeometryPtr>()) {
          if (gp && gp->has_volume()) {
            vdb_vol = gp->get_volume();
          }
        }
      }
    }

    if (vdb_vol == nullptr && this->has_input("Object")) {
      const Object *ob = this->get_input("Object"_ustr).get_single_value_default<Object *>();
      if (ob != nullptr) {
        Depsgraph *depsgraph = get_depsgraph_for_context(this->context());
        const Object *eval_ob = depsgraph ? DEG_get_evaluated(depsgraph, ob) : ob;
        if (!eval_ob) {
          eval_ob = ob;
        }
        if (eval_ob->runtime && eval_ob->runtime->geometry_set_eval) {
          owned_geo = *eval_ob->runtime->geometry_set_eval;
          vdb_vol = owned_geo.get_volume();
        }
        else if (eval_ob->type == OB_VOLUME && eval_ob->data) {
          vdb_vol = id_cast<const Volume *>(eval_ob->data);
        }
        if (apply_tf) {
          ob_to_world = eval_ob->object_to_world();
        }
      }
    }

    float3 out_bmin(0.0f), out_bmax(0.0f);
    float out_voxel = 1.0f / 96.0f;
    pyro3d::PyroVolumeDataPtr out_vol;

#ifdef WITH_OPENVDB
    if (vdb_vol != nullptr && BKE_volume_num_grids(vdb_vol) > 0) {
      const bke::VolumeGridData *dg = BKE_volume_grid_find(vdb_vol, "density");
      const bke::VolumeGridData *tg = BKE_volume_grid_find(vdb_vol, "temperature");
      const bke::VolumeGridData *flg = BKE_volume_grid_find(vdb_vol, "flame");
      const bke::VolumeGridData *fug = BKE_volume_grid_find(vdb_vol, "fuel");
      const bke::VolumeGridData *vg = BKE_volume_grid_find(vdb_vol, "vel");

      const bke::VolumeGridData *ref_g = dg ? dg : (tg ? tg : (flg ? flg : fug));
      if (ref_g != nullptr) {
        /* Zero-copy GPU sparse brick sharing from Geometry Nodes Pyro (bypasses CPU + OpenVDB). */
        uint64_t snap_id = 0;
        if (const auto gsrc = ref_g->gpu_display_source()) {
          bke::volume_grid::VolumeGpuDisplayDesc gdesc{};
          if (gsrc->get_desc(gdesc) && gdesc.snapshot_id != 0) {
            snap_id = gdesc.snapshot_id;
          }
        }
        if (snap_id != 0 && !std::getenv("GN_PYRO_DISABLE_DIRECT_BRICKS")) {
          out_vol = pyro3d::import_sparse_bricks_3d(snap_id,
                                                    ob_to_world,
                                                    convert_z_up,
                                                    max_res,
                                                    padding,
                                                    dens_scale,
                                                    temp_scale,
                                                    flame_scale,
                                                    out_bmin,
                                                    out_bmax,
                                                    out_voxel);
        }
        if (out_vol) {
          /* Direct GPU brick pool handoff succeeded; skip OpenVDB materialization & CPU resampling. */
        }
        else {
        float3 wmin(1.0e30f), wmax(-1.0e30f);
        float min_vdb_dx = 1.0e30f;

        auto accum_bounds = [&](const bke::VolumeGridData *g) {
          if (!g) {
            return;
          }
          bke::VolumeTreeAccessToken tok;
          const openvdb::GridBase &base = g->grid(tok);
          const openvdb::CoordBBox ibox = base.evalActiveVoxelBoundingBox();
          if (ibox.empty()) {
            return;
          }
          const openvdb::math::Transform &xf = base.transform();
          const openvdb::Vec3d vs = xf.voxelSize();
          const float sx = math::length(float3(ob_to_world[0][0], ob_to_world[0][1], ob_to_world[0][2]));
          const float dx_w = float(std::min({vs.x(), vs.y(), vs.z()})) * std::max(sx, 1e-4f);
          min_vdb_dx = std::min(min_vdb_dx, dx_w);

          const openvdb::Vec3d i0(ibox.min().x(), ibox.min().y(), ibox.min().z());
          const openvdb::Vec3d i1(ibox.max().x() + 1, ibox.max().y() + 1, ibox.max().z() + 1);
          for (int cz = 0; cz < 2; ++cz) {
            for (int cy = 0; cy < 2; ++cy) {
              for (int cx = 0; cx < 2; ++cx) {
                const openvdb::Vec3d wc = xf.indexToWorld(
                    openvdb::Vec3d(cx ? i1.x() : i0.x(), cy ? i1.y() : i0.y(), cz ? i1.z() : i0.z()));
                const float3 p_w = math::transform_point(
                    ob_to_world, float3(float(wc.x()), float(wc.y()), float(wc.z())));
                wmin = math::min(wmin, p_w);
                wmax = math::max(wmax, p_w);
              }
            }
          }
        };

        accum_bounds(dg);
        accum_bounds(tg);
        accum_bounds(flg);
        accum_bounds(fug);

        if (wmin.x <= wmax.x && min_vdb_dx < 1.0e20f) {
          out_bmin = wmin;
          out_bmax = wmax;

          const float3 gmin = convert_z_up ? float3(wmin.x, wmin.z, -wmax.y) : wmin;
          const float3 gmax = convert_z_up ? float3(wmax.x, wmax.z, -wmin.y) : wmax;
          const float3 gcent = 0.5f * (gmin + gmax);
          const float3 gspan = math::max(gmax - gmin, float3(min_vdb_dx));
          const float max_span = std::max({gspan.x, gspan.y, gspan.z, 1.0e-4f});
          const float scale_to_gte = (1.0f - 2.0f * padding) / max_span;

          const float norm_dx = std::max(min_vdb_dx * scale_to_gte, 1.0f / float(max_res));
          const int vres = std::clamp(int(std::round(1.0f / norm_dx)), 16, max_res);
          out_voxel = 1.0f / float(vres);

          const float3 nmin = float3(0.5f) + (gmin - gcent) * scale_to_gte;
          const float3 nmax = float3(0.5f) + (gmax - gcent) * scale_to_gte;
          const int3 go(std::clamp(int(std::floor(nmin.x * vres)) - 1, 0, vres - 1),
                        std::clamp(int(std::floor(nmin.y * vres)) - 1, 0, vres - 1),
                        std::clamp(int(std::floor(nmin.z * vres)) - 1, 0, vres - 1));
          const int3 ge(std::clamp(int(std::ceil(nmax.x * vres)) + 1, go.x + 1, vres),
                        std::clamp(int(std::ceil(nmax.y * vres)) + 1, go.y + 1, vres),
                        std::clamp(int(std::ceil(nmax.z * vres)) + 1, go.z + 1, vres));
          const int3 res = math::max(ge - go, int3(1));

          pyro3d::PyroVolumeData *vol = new pyro3d::PyroVolumeData(vres, go, res);
          vol->ground_collision = false;
          vol->boundary_mode = 0;

          const float4x4 world_to_ob = math::invert(ob_to_world);
          const int64_t total_vox = int64_t(res.x) * res.y * res.z;

          auto sample_float_grid = [&](const bke::VolumeGridData *g,
                                       const float val_scale) -> pyro3d::PyroField3DPtr {
            if (!g || val_scale <= 0.0f) {
              return nullptr;
            }
            bke::VolumeTreeAccessToken tok;
            const openvdb::GridBase &base = g->grid(tok);
            if (!base.isType<openvdb::FloatGrid>()) {
              return nullptr;
            }
            const openvdb::FloatGrid &vg_f = static_cast<const openvdb::FloatGrid &>(base);
            const openvdb::math::Transform &xf = vg_f.transform();
            auto fptr = pyro3d::PyroField3D::create_cpu(res, 1, false);
            Vector<float> &buf = const_cast<pyro3d::PyroField3D *>(fptr.get())->cpu_data;
            buf.resize(total_vox);

            threading::parallel_for(IndexRange(res.z), 1, [&](const IndexRange range) {
              const auto acc = vg_f.getConstAccessor();
              const openvdb::tools::GridSampler<openvdb::FloatGrid::ConstAccessor,
                                                openvdb::tools::BoxSampler>
                  sampler(acc, xf);
              for (const int64_t kz : range) {
                const float gte_z = float(go.z + kz + 0.5f) / float(vres);
                for (int y = 0; y < res.y; ++y) {
                  const float gte_y = float(go.y + y + 0.5f) / float(vres);
                  for (int x = 0; x < res.x; ++x) {
                    const float gte_x = float(go.x + x + 0.5f) / float(vres);
                    const float3 p_g = gcent + (float3(gte_x, gte_y, gte_z) - float3(0.5f)) /
                                                   scale_to_gte;
                    const float3 p_w = convert_z_up ? float3(p_g.x, -p_g.z, p_g.y) : p_g;
                    const float3 p_l = math::transform_point(world_to_ob, p_w);
                    const float v = sampler.wsSample(openvdb::Vec3R(p_l.x, p_l.y, p_l.z));
                    const int64_t idx = (kz * res.y + y) * res.x + x;
                    buf[idx] = std::isfinite(v) ? std::max(0.0f, v * val_scale) : 0.0f;
                  }
                }
              }
            });
            return pyro3d::PyroField3DPtr(fptr);
          };

          vol->density = sample_float_grid(dg, dens_scale);
          vol->temperature = sample_float_grid(tg, temp_scale);
          vol->flame = sample_float_grid(flg, flame_scale);
          vol->fuel = sample_float_grid(fug, 1.0f);

          if (vg) {
            bke::VolumeTreeAccessToken tok;
            const openvdb::GridBase &base = vg->grid(tok);
            if (base.isType<openvdb::Vec3SGrid>()) {
              const openvdb::Vec3SGrid &vgrid = static_cast<const openvdb::Vec3SGrid &>(base);
              const openvdb::math::Transform &xf = vgrid.transform();
              const bool is_stag = (vgrid.getGridClass() == openvdb::GRID_STAGGERED);
              auto fptr = pyro3d::PyroField3D::create_cpu(res, 4, false);
              Vector<float> &buf = const_cast<pyro3d::PyroField3D *>(fptr.get())->cpu_data;
              buf.resize(total_vox * 4);

              threading::parallel_for(IndexRange(res.z), 1, [&](const IndexRange range) {
                const auto acc = vgrid.getConstAccessor();
                const openvdb::tools::GridSampler<openvdb::Vec3SGrid::ConstAccessor,
                                                  openvdb::tools::BoxSampler>
                    box_s(acc, xf);
                const openvdb::tools::GridSampler<openvdb::Vec3SGrid::ConstAccessor,
                                                  openvdb::tools::StaggeredBoxSampler>
                    stag_s(acc, xf);
                for (const int64_t kz : range) {
                  const float gte_z = float(go.z + kz + 0.5f) / float(vres);
                  for (int y = 0; y < res.y; ++y) {
                    const float gte_y = float(go.y + y + 0.5f) / float(vres);
                    for (int x = 0; x < res.x; ++x) {
                      const float gte_x = float(go.x + x + 0.5f) / float(vres);
                      const float3 p_g = gcent + (float3(gte_x, gte_y, gte_z) - float3(0.5f)) /
                                                     scale_to_gte;
                      const float3 p_w = convert_z_up ? float3(p_g.x, -p_g.z, p_g.y) : p_g;
                      const float3 p_l = math::transform_point(world_to_ob, p_w);
                      const openvdb::Vec3s vv = is_stag ?
                                                   stag_s.wsSample(openvdb::Vec3R(p_l.x, p_l.y, p_l.z)) :
                                                   box_s.wsSample(openvdb::Vec3R(p_l.x, p_l.y, p_l.z));
                      const float3 vw = math::transform_direction(
                          ob_to_world, float3(vv.x(), vv.y(), vv.z()));
                      const float3 vg_rot = convert_z_up ? float3(vw.x, vw.z, -vw.y) : vw;
                      const float3 v_norm = vg_rot * scale_to_gte;
                      const int64_t idx4 = ((kz * res.y + y) * res.x + x) * 4;
                      buf[idx4 + 0] = std::isfinite(v_norm.x) ? v_norm.x : 0.0f;
                      buf[idx4 + 1] = std::isfinite(v_norm.y) ? v_norm.y : 0.0f;
                      buf[idx4 + 2] = std::isfinite(v_norm.z) ? v_norm.z : 0.0f;
                      buf[idx4 + 3] = 0.0f;
                    }
                  }
                }
              });
              vol->velocity = pyro3d::PyroField3DPtr(fptr);
            }
          }

          out_vol = pyro3d::PyroVolumeDataPtr(vol);
        }
        }
      }
    }
#endif

    if (!out_vol) {
      out_vol = pyro3d::create_volume(int3(64, 64, 64), false, 0.0f, 0);
    }

    if (this->has_result("Volume") && this->is_result_needed("Volume"_ustr)) {
      pyro3d::store_volume(this->context(), this->get_result("Volume"_ustr), out_vol);
    }
    if (this->has_result("Bounds Min") && this->is_result_needed("Bounds Min"_ustr)) {
      Result &r = this->get_result("Bounds Min"_ustr);
      r.allocate_single_value();
      r.set_single_value(out_bmin);
    }
    if (this->has_result("Bounds Max") && this->is_result_needed("Bounds Max"_ustr)) {
      Result &r = this->get_result("Bounds Max"_ustr);
      r.allocate_single_value();
      r.set_single_value(out_bmax);
    }
    if (this->has_result("Voxel Size") && this->is_result_needed("Voxel Size"_ustr)) {
      Result &r = this->get_result("Voxel Size"_ustr);
      r.allocate_single_value();
      r.set_single_value(out_voxel);
    }
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new PyroFromVolumeOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodePyroFromVolume"_ustr, IMG_NODE_PYRO_FROM_VOLUME);
  ntype.ui_name = "Pyro From Volume";
  ntype.ui_description =
      "Import an evaluated OpenVDB Volume from a Scene Object or Geometry input into a 3D Pyro "
      "Volume Bundle for Pyro Light";
  ntype.enum_name_legacy = "PYRO_FROM_VOLUME";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_pyro_from_volume_cc
