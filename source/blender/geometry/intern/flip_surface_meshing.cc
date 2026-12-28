/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * OpenVDB & PointCloud utilities for the Houdini-aligned SOP FLIP Geometry Nodes suite:
 * - FLIP Container (`flip_build_container_geometry`)
 * - FLIP Source (`flip_build_source_geometry`)
 * - FLIP Boundary (`flip_merge_boundary_volumes`)
 * - FLIP Collide (`flip_append_collider`)
 * - Particle Fluid Surface (`flip_reconstruct_particle_surface`)
 */

#include "GEO_flip_surface.hh"
#include "GEO_flip_solver.hh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_kdtree_new.hh"
#include "BLI_math_base.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "BKE_attribute.hh"
#include "BKE_attribute_filters.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.h"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"
#include "BKE_volume.hh"
#include "BKE_volume_grid.hh"
#include "BKE_volume_openvdb.hh"
#include "BKE_volume_to_mesh.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"
#include "DNA_volume_types.h"

#include "GEO_join_geometries.hh"
#include "GEO_mesh_primitive_cuboid.hh"
#include "GEO_mesh_triangulate.hh"
#include "GEO_realize_instances.hh"

#ifdef WITH_FLIP_CUDA
#  include "flip_cuda.hh"
#endif

#ifdef WITH_OPENVDB
#  include <openvdb/openvdb.h>
#  include <openvdb/tools/Composite.h>
#  include <openvdb/tools/GridTransformer.h>
#  include <openvdb/tools/Interpolation.h>
#  include <openvdb/tools/LevelSetFilter.h>
#  include <openvdb/tools/LevelSetRebuild.h>
#  include <openvdb/tools/LevelSetUtil.h>
#  include <openvdb/tools/MeshToVolume.h>
#  include <openvdb/tools/ParticlesToLevelSet.h>
#  include <openvdb/tools/SignedFloodFill.h>
#  include <openvdb/tree/LeafManager.h>
#  include <tbb/parallel_for.h>
#endif

namespace blender::geometry {

namespace {

static bool finite_float3(const float3 v)
{
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

static uint32_t hash_u32(uint32_t x)
{
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

static float hash_unit_float(const int x,
                             const int y,
                             const int z,
                             const uint32_t salt,
                             const uint32_t seed)
{
  uint32_t h = uint32_t(x) * 73856093u ^ uint32_t(y) * 19349663u ^ uint32_t(z) * 83492791u ^
               salt * 2654435761u ^ (seed * 0x9e3779b9u);
  h = hash_u32(h);
  return float(h & 0x00ffffffu) * (1.0f / 16777216.0f);
}

static float3 hash_jitter(const int ix, const int iy, const int iz, const uint32_t seed)
{
  return float3(hash_unit_float(ix, iy, iz, 1u, seed) - 0.5f,
                hash_unit_float(ix, iy, iz, 2u, seed) - 0.5f,
                hash_unit_float(ix, iy, iz, 3u, seed) - 0.5f);
}

static bke::GeometrySet realize_copy(const bke::GeometrySet &src)
{
  if (!src.has_instances()) {
    return src;
  }
  RealizeInstancesOptions opts;
  opts.keep_original_ids = true;
  opts.realize_instance_attributes = true;
  RealizeInstancesResult res = realize_instances(src, opts);
  return std::move(res.geometry);
}

static Vector<std::string> split_attribute_names(const std::string &str)
{
  Vector<std::string> out;
  std::string cur;
  for (const char c : str) {
    if (c == ' ' || c == ',' || c == ';' || c == '\t' || c == '\n' || c == '\r') {
      if (!cur.empty()) {
        out.append(cur);
        cur.clear();
      }
    }
    else {
      cur.push_back(c);
    }
  }
  if (!cur.empty()) {
    out.append(cur);
  }
  return out;
}

static float box_sdf_at(const float3 p, const float3 bmin, const float3 bmax)
{
  const float3 center = 0.5f * (bmin + bmax);
  const float3 half = 0.5f * (bmax - bmin);
  const float3 q = math::abs(p - center) - half;
  const float3 q_pos = math::max(q, float3(0.0f));
  const float outside = math::length(q_pos);
  const float inside = std::min(std::max(q.x, std::max(q.y, q.z)), 0.0f);
  return outside + inside;
}

#ifdef WITH_OPENVDB

static openvdb::FloatGrid::ConstPtr find_float_grid_const(const Volume *volume,
                                                          const Span<StringRef> preferred_names,
                                                          bke::VolumeTreeAccessToken &r_token)
{
  if (volume == nullptr) {
    return nullptr;
  }
  for (const StringRef name : preferred_names) {
    if (const bke::VolumeGridData *vg = BKE_volume_grid_find(volume, name)) {
      if (vg->grid_type() == VOLUME_GRID_FLOAT) {
        return openvdb::gridConstPtrCast<openvdb::FloatGrid>(vg->grid_ptr(r_token));
      }
    }
  }
  const int num = BKE_volume_num_grids(volume);
  for (int i = 0; i < num; i++) {
    const bke::VolumeGridData *vg = BKE_volume_grid_get(volume, i);
    if (vg != nullptr && vg->grid_type() == VOLUME_GRID_FLOAT) {
      return openvdb::gridConstPtrCast<openvdb::FloatGrid>(vg->grid_ptr(r_token));
    }
  }
  return nullptr;
}

static openvdb::FloatGrid::ConstPtr find_exact_float_grid(const Volume *volume,
                                                          const StringRef name,
                                                          bke::VolumeTreeAccessToken &r_token)
{
  if (volume == nullptr) {
    return nullptr;
  }
  const bke::VolumeGridData *vg = BKE_volume_grid_find(volume, name);
  if (vg == nullptr || vg->grid_type() != VOLUME_GRID_FLOAT) {
    return nullptr;
  }
  return openvdb::gridConstPtrCast<openvdb::FloatGrid>(vg->grid_ptr(r_token));
}

static openvdb::Vec3SGrid::ConstPtr find_exact_vec3_grid(const Volume *volume,
                                                         const StringRef name,
                                                         bke::VolumeTreeAccessToken &r_token)
{
  if (volume == nullptr) {
    return nullptr;
  }
  const bke::VolumeGridData *vg = BKE_volume_grid_find(volume, name);
  if (vg == nullptr || vg->grid_type() != VOLUME_GRID_VECTOR_FLOAT) {
    return nullptr;
  }
  return openvdb::gridConstPtrCast<openvdb::Vec3SGrid>(vg->grid_ptr(r_token));
}

static void replace_volume_grid_vdb(Volume &volume,
                                    const StringRef name,
                                    openvdb::GridBase::Ptr vdb_grid)
{
  if (!vdb_grid) {
    return;
  }
  if (const bke::VolumeGridData *existing = BKE_volume_grid_find(&volume, name)) {
    BKE_volume_grid_remove(&volume, existing);
  }
  vdb_grid->setName(std::string(name));
  BKE_volume_grid_add_vdb(volume, name, std::move(vdb_grid));
}

static Volume *ensure_volume_for_write(bke::GeometrySet &geo, const char *name)
{
  Volume *vol = geo.get_volume_for_write();
  if (vol == nullptr) {
    vol = BKE_id_new_nomain<Volume>(name);
    geo.replace_volume(vol);
  }
  return vol;
}

static openvdb::FloatGrid::Ptr resample_float_grid_to_transform(
    const openvdb::FloatGrid &src,
    const openvdb::math::Transform::Ptr &dst_xform,
    const bool convert_fog_to_sdf = false,
    const float half_band_voxels = 4.0f)
{
  const float dx = float(dst_xform->voxelSize()[0]);
  const float bg = std::max(1.0f, half_band_voxels) * dx;

  openvdb::FloatGrid::Ptr out;
  if (src.getGridClass() == openvdb::GRID_FOG_VOLUME && convert_fog_to_sdf) {
    /* Convert fog volume [0..1] to level set centered at iso = 0.5. */
    openvdb::FloatGrid::Ptr temp = openvdb::FloatGrid::create(0.0f);
    temp->setTransform(dst_xform->copy());
    openvdb::tools::resampleToMatch<openvdb::tools::BoxSampler>(src, *temp);
    out = openvdb::tools::levelSetRebuild(*temp, 0.5f, half_band_voxels, half_band_voxels);
    /* Fog volume has >0.5 inside, so levelSetRebuild(iso=0.5) gives positive inside; negate! */
    openvdb::tools::foreach(out->beginValueAll(), [](const openvdb::FloatGrid::ValueAllIter &it) {
      it.setValue(-(*it));
    });
    out->setGridClass(openvdb::GRID_LEVEL_SET);
    return out;
  }

  if (src.constTransform() == *dst_xform) {
    out = src.deepCopy();
    if (out->getGridClass() != openvdb::GRID_LEVEL_SET && convert_fog_to_sdf) {
      out = openvdb::tools::levelSetRebuild(*out, 0.0f, half_band_voxels, half_band_voxels);
    }
    return out;
  }

  out = openvdb::FloatGrid::create(bg);
  out->setTransform(dst_xform->copy());
  out->setGridClass(src.getGridClass());
  if (src.getGridClass() == openvdb::GRID_LEVEL_SET) {
    openvdb::tools::resampleToMatch<openvdb::tools::QuadraticSampler>(src, *out);
    out = openvdb::tools::levelSetRebuild(*out, 0.0f, half_band_voxels, half_band_voxels);
    out->setGridClass(openvdb::GRID_LEVEL_SET);
  }
  else {
    openvdb::tools::resampleToMatch<openvdb::tools::BoxSampler>(src, *out);
  }
  return out;
}

static openvdb::Vec3SGrid::Ptr resample_vec3_grid_to_transform(
    const openvdb::Vec3SGrid &src, const openvdb::math::Transform::Ptr &dst_xform)
{
  if (src.constTransform() == *dst_xform) {
    return src.deepCopy();
  }
  openvdb::Vec3SGrid::Ptr out = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.0f));
  out->setTransform(dst_xform->copy());
  out->setGridClass(src.getGridClass());
  openvdb::tools::resampleToMatch<openvdb::tools::BoxSampler>(src, *out);
  return out;
}

static openvdb::FloatGrid::Ptr mesh_to_levelset_vdb(const Mesh &mesh,
                                                    const float voxel_size,
                                                    const float ext_band_voxels,
                                                    const float int_band_voxels)
{
  if (mesh.verts_num == 0 || !BKE_volume_voxel_size_valid(float3(voxel_size))) {
    return nullptr;
  }
  const Span<float3> positions = mesh.vert_positions();
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<int3> corner_tris = mesh.corner_tris();
  if (corner_tris.is_empty()) {
    return nullptr;
  }

  std::vector<openvdb::Vec3s> vdb_pts(positions.size());
  std::vector<openvdb::Vec3I> vdb_tris(corner_tris.size());

  threading::parallel_for(positions.index_range(), 2048, [&](const IndexRange range) {
    for (const int i : range) {
      const float3 &p = positions[i];
      vdb_pts[i] = openvdb::Vec3s(p.x, p.y, p.z);
    }
  });
  threading::parallel_for(corner_tris.index_range(), 2048, [&](const IndexRange range) {
    for (const int i : range) {
      const int3 &t = corner_tris[i];
      vdb_tris[i] = openvdb::Vec3I(corner_verts[t[0]], corner_verts[t[1]], corner_verts[t[2]]);
    }
  });

  openvdb::math::Transform::Ptr xform = openvdb::math::Transform::createLinearTransform(
      double(voxel_size));
  const float ext_band = std::max(2.0f, ext_band_voxels);
  const float int_band = std::max(2.0f, int_band_voxels);

  openvdb::FloatGrid::Ptr grid = openvdb::tools::meshToLevelSet<openvdb::FloatGrid>(
      *xform, vdb_pts, vdb_tris, ext_band);
  if (!grid) {
    return nullptr;
  }
  if (int_band > ext_band + 0.5f) {
    grid = openvdb::tools::levelSetRebuild(*grid, 0.0f, ext_band, int_band);
  }
  grid->setGridClass(openvdb::GRID_LEVEL_SET);
  return grid;
}

static inline int surface_floor_div8(const int x)
{
  return (x >= 0) ? (x >> 3) : -(((~x) >> 3) + 1);
}

static openvdb::FloatGrid::Ptr create_box_levelset_vdb(const float3 bmin,
                                                       const float3 bmax,
                                                       const float voxel_size,
                                                       const float band_voxels)
{
  if (!BKE_volume_voxel_size_valid(float3(voxel_size))) {
    return nullptr;
  }
  if (bmax.x <= bmin.x || bmax.y <= bmin.y || bmax.z <= bmin.z) {
    return nullptr;
  }
  const float bw = std::max(3.0f, band_voxels);
  const float bg = bw * voxel_size;
  openvdb::math::Transform::Ptr xform = openvdb::math::Transform::createLinearTransform(
      double(voxel_size));
  openvdb::FloatGrid::Ptr grid = openvdb::FloatGrid::create(bg);
  grid->setTransform(xform);
  grid->setGridClass(openvdb::GRID_LEVEL_SET);

  const int pad = int(std::ceil(bw)) + 1;
  const int ix0 = int(std::floor(bmin.x / voxel_size)) - pad;
  const int iy0 = int(std::floor(bmin.y / voxel_size)) - pad;
  const int iz0 = int(std::floor(bmin.z / voxel_size)) - pad;
  const int ix1 = int(std::ceil(bmax.x / voxel_size)) + pad;
  const int iy1 = int(std::ceil(bmax.y / voxel_size)) + pad;
  const int iz1 = int(std::ceil(bmax.z / voxel_size)) + pad;

  const int tx0 = surface_floor_div8(ix0);
  const int ty0 = surface_floor_div8(iy0);
  const int tz0 = surface_floor_div8(iz0);
  const int tx1 = surface_floor_div8(ix1);
  const int ty1 = surface_floor_div8(iy1);
  const int tz1 = surface_floor_div8(iz1);

  const int nx = tx1 - tx0 + 1;
  const int ny = ty1 - ty0 + 1;
  const int nz = tz1 - tz0 + 1;
  const int64_t total_tiles = int64_t(nx) * int64_t(ny) * int64_t(nz);
  if (total_tiles <= 0 || total_tiles > 4000000) {
    return grid;
  }

  /* Gather candidate surface-shell tiles & deep interior constant tiles in O(tiles), skipping the
   * empty interior during per-voxel box SDF evaluation. */
  Vector<int3> shell_tiles;
  Vector<int3> interior_tiles;
  const float3 inner_min = bmin + float3(bg);
  const float3 inner_max = bmax - float3(bg);
  const float3 outer_min = bmin - float3(bg);
  const float3 outer_max = bmax + float3(bg);

  for (int tz = tz0; tz <= tz1; ++tz) {
    const float wz0 = float(tz << 3) * voxel_size;
    const float wz1 = float((tz << 3) + 7) * voxel_size;
    if (wz1 < outer_min.z || wz0 > outer_max.z) {
      continue;
    }
    const bool z_deep_in = (wz0 >= inner_min.z && wz1 <= inner_max.z);
    for (int ty = ty0; ty <= ty1; ++ty) {
      const float wy0 = float(ty << 3) * voxel_size;
      const float wy1 = float((ty << 3) + 7) * voxel_size;
      if (wy1 < outer_min.y || wy0 > outer_max.y) {
        continue;
      }
      const bool yz_deep_in = z_deep_in && (wy0 >= inner_min.y && wy1 <= inner_max.y);
      for (int tx = tx0; tx <= tx1; ++tx) {
        const float wx0 = float(tx << 3) * voxel_size;
        const float wx1 = float((tx << 3) + 7) * voxel_size;
        if (wx1 < outer_min.x || wx0 > outer_max.x) {
          continue;
        }
        if (yz_deep_in && wx0 >= inner_min.x && wx1 <= inner_max.x) {
          interior_tiles.append(int3(tx, ty, tz));
        }
        else {
          shell_tiles.append(int3(tx, ty, tz));
        }
      }
    }
  }

  using LeafT = openvdb::FloatTree::LeafNodeType;
  Array<LeafT *> shell_leaves(shell_tiles.size(), nullptr);
  Array<uint8_t> shell_is_interior(shell_tiles.size(), 0);

  threading::parallel_for(shell_tiles.index_range(), 16, [&](const IndexRange range) {
    for (const int64_t i : range) {
      const int3 tc = shell_tiles[i];
      const int bx = tc.x << 3;
      const int by = tc.y << 3;
      const int bz = tc.z << 3;
      std::unique_ptr<LeafT> leaf = std::make_unique<LeafT>(openvdb::Coord(bx, by, bz), bg);
      float *buf = leaf->buffer().data();
      auto &mask = leaf->getValueMask();
      bool any_active = false;
      bool all_deep_in = true;
      for (int lx = 0; lx < 8; ++lx) {
        const float wx = float(bx + lx) * voxel_size;
        for (int ly = 0; ly < 8; ++ly) {
          const float wy = float(by + ly) * voxel_size;
          for (int lz = 0; lz < 8; ++lz) {
            const float wz = float(bz + lz) * voxel_size;
            const float phi = box_sdf_at(float3(wx, wy, wz), bmin, bmax);
            const int off = (lx << 6) | (ly << 3) | lz;
            if (std::abs(phi) <= bg) {
              buf[off] = phi;
              mask.setOn(off);
              any_active = true;
              all_deep_in = false;
            }
            else if (phi < -bg) {
              buf[off] = -bg;
            }
            else {
              buf[off] = bg;
              all_deep_in = false;
            }
          }
        }
      }
      if (any_active) {
        shell_leaves[i] = leaf.release();
      }
      else if (all_deep_in) {
        shell_is_interior[i] = 1;
      }
    }
  });

  openvdb::FloatTree &tree = grid->tree();
  for (const int3 tc : interior_tiles) {
    tree.addTile(0, openvdb::Coord(tc.x << 3, tc.y << 3, tc.z << 3), -bg, false);
  }
  for (const int64_t i : shell_tiles.index_range()) {
    if (shell_leaves[i] != nullptr) {
      tree.addLeaf(shell_leaves[i]);
    }
    else if (shell_is_interior[i] != 0) {
      const int3 tc = shell_tiles[i];
      tree.addTile(0, openvdb::Coord(tc.x << 3, tc.y << 3, tc.z << 3), -bg, false);
    }
  }
  openvdb::tools::signedFloodFill(tree);
  grid->pruneGrid();
  return grid;
}

static void safe_offset_levelset(openvdb::FloatGrid &grid, const float world_offset)
{
  if (std::abs(world_offset) <= 1.0e-7f) {
    return;
  }
  const float dx = float(grid.voxelSize()[0]);
  const float max_step = std::max(1.0e-5f, 1.5f * dx);
  const int steps = std::max(1, int(std::ceil(std::abs(world_offset) / max_step)));
  const float step_val = world_offset / float(steps);
  openvdb::tools::LevelSetFilter<openvdb::FloatGrid> filter(grid);
  for (int i = 0; i < steps; ++i) {
    filter.offset(step_val);
  }
}

static openvdb::FloatGrid::Ptr extract_sdf_from_geometry(const bke::GeometrySet &geo,
                                                         const float voxel_size,
                                                         const float ext_band,
                                                         const float int_band)
{
  if (const Volume *vol = geo.get_volume()) {
    bke::VolumeTreeAccessToken token;
    openvdb::FloatGrid::ConstPtr fg = find_float_grid_const(
        vol, {flip_names::grid_surface, flip_names::grid_domain, "density"}, token);
    if (fg) {
      openvdb::math::Transform::Ptr xform = openvdb::math::Transform::createLinearTransform(
          double(voxel_size));
      return resample_float_grid_to_transform(*fg, xform, true, std::max(ext_band, int_band));
    }
  }
  if (const Mesh *mesh = geo.get_mesh()) {
    return mesh_to_levelset_vdb(*mesh, voxel_size, ext_band, int_band);
  }
  return nullptr;
}

static void merge_levelset_into_volume(Volume &volume,
                                       const StringRef grid_name,
                                       openvdb::FloatGrid::Ptr incoming,
                                       const float band_voxels)
{
  if (!incoming) {
    return;
  }
  incoming->setGridClass(openvdb::GRID_LEVEL_SET);
  bke::VolumeTreeAccessToken token;
  if (openvdb::FloatGrid::ConstPtr existing = find_exact_float_grid(&volume, grid_name, token)) {
    openvdb::FloatGrid::Ptr merged = existing->deepCopy();
    openvdb::FloatGrid::Ptr aligned = resample_float_grid_to_transform(
        *incoming, merged->transformPtr(), false, band_voxels);
    openvdb::tools::csgUnion(*merged, *aligned);
    merged->setGridClass(openvdb::GRID_LEVEL_SET);
    replace_volume_grid_vdb(volume, grid_name, std::move(merged));
  }
  else {
    replace_volume_grid_vdb(volume, grid_name, std::move(incoming));
  }
}

/* OpenVDB particle list adapter for `ParticlesToLevelSet` (world-space coordinates and radii). */
class FlipVdbParticleList {
 public:
  using PosType = openvdb::Vec3R;

 private:
  Span<float3> positions_;
  Span<float> radii_;
  float min_seed_radius_;

 public:
  FlipVdbParticleList(const Span<float3> positions,
                      const Span<float> radii,
                      const float min_seed_radius = 0.0f)
      : positions_(positions), radii_(radii), min_seed_radius_(min_seed_radius)
  {
  }

  size_t size() const
  {
    return size_t(positions_.size());
  }

  void getPos(const size_t n, openvdb::Vec3R &xyz) const
  {
    const float3 &p = positions_[n];
    xyz = openvdb::Vec3R(p.x, p.y, p.z);
  }

  void getPosRad(const size_t n, openvdb::Vec3R &xyz, openvdb::Real &rad) const
  {
    this->getPos(n, xyz);
    rad = double(std::max(radii_[n], min_seed_radius_));
  }
};

static float3 sample_vdb_vec3_world(const openvdb::Vec3SGrid &grid, const float3 world_pos)
{
  const openvdb::Vec3d ip = grid.worldToIndex(
      openvdb::Vec3d(world_pos.x, world_pos.y, world_pos.z));
  openvdb::Vec3s val(0.0f);
  if (grid.getGridClass() == openvdb::GRID_STAGGERED) {
    openvdb::tools::StaggeredBoxSampler::sample(grid.tree(), ip, val);
  }
  else {
    openvdb::tools::BoxSampler::sample(grid.tree(), ip, val);
  }
  return float3(val.x(), val.y(), val.z());
}

static float sample_vdb_float_world(const openvdb::FloatGrid &grid, const float3 world_pos)
{
  const openvdb::Vec3d ip = grid.worldToIndex(
      openvdb::Vec3d(world_pos.x, world_pos.y, world_pos.z));
  float val = grid.background();
  openvdb::tools::BoxSampler::sample(grid.tree(), ip, val);
  return val;
}

static float3 sample_sdf_gradient_world(const openvdb::FloatGrid &grid,
                                        const float3 world_pos,
                                        const float dx)
{
  const float h = 0.5f * dx;
  const float gx = sample_vdb_float_world(grid, world_pos + float3(h, 0.0f, 0.0f)) -
                   sample_vdb_float_world(grid, world_pos - float3(h, 0.0f, 0.0f));
  const float gy = sample_vdb_float_world(grid, world_pos + float3(0.0f, h, 0.0f)) -
                   sample_vdb_float_world(grid, world_pos - float3(0.0f, h, 0.0f));
  const float gz = sample_vdb_float_world(grid, world_pos + float3(0.0f, 0.0f, h)) -
                   sample_vdb_float_world(grid, world_pos - float3(0.0f, 0.0f, h));
  const float3 g(gx, gy, gz);
  const float len = math::length(g);
  return (len > 1.0e-7f) ? (g / len) : float3(0.0f);
}

#endif /* WITH_OPENVDB */

static Mesh *create_box_hull_mesh(const float3 domain_min, const float3 domain_max)
{
  const float3 size = math::max(domain_max - domain_min, float3(1.0e-4f));
  const float3 center = 0.5f * (domain_min + domain_max);
  Mesh *box = create_cuboid_mesh(size, 2, 2, 2);
  if (box != nullptr) {
    MutableSpan<float3> positions = box->vert_positions_for_write();
    for (float3 &p : positions) {
      p += center;
    }
    box->tag_positions_changed();
  }
  return box;
}

template<typename T>
static void transfer_attr_typed(const VArray<T> &src_attr,
                                const KDTree<float3> &kdtree,
                                const Span<float3> dst_positions,
                                const float radius,
                                const int max_samples,
                                const bool is_velocity_attr,
#ifdef WITH_OPENVDB
                                const openvdb::Vec3SGrid *vel_grid_fallback,
#endif
                                MutableSpan<T> dst_span)
{
  const float r_sq = radius * radius;
  const float inv_r = (radius > 1.0e-8f) ? (1.0f / radius) : 0.0f;

  threading::parallel_for(dst_positions.index_range(), 1024, [&](const IndexRange range) {
    Vector<KDTree<float3>::Nearest, 64> nearest;
    nearest.resize(max_samples);

    for (const int vi : range) {
      const float3 pos = dst_positions[vi];
      const int found = kdtree.find_nearest_n(pos, r_sq, nearest.as_mutable_span());
      if (found <= 0) {
        if constexpr (std::is_same_v<T, float3>) {
#ifdef WITH_OPENVDB
          if (is_velocity_attr && vel_grid_fallback != nullptr) {
            dst_span[vi] = sample_vdb_vec3_world(*vel_grid_fallback, pos);
            continue;
          }
#endif
          dst_span[vi] = float3(0.0f);
        }
        else {
          dst_span[vi] = T{};
        }
        continue;
      }

      if constexpr (std::is_same_v<T, int> || std::is_same_v<T, bool>) {
        dst_span[vi] = src_attr[nearest[0].index];
      }
      else {
        T accum{};
        float w_sum = 0.0f;
        for (int k = 0; k < found; ++k) {
          const float dist = std::sqrt(std::max(0.0f, nearest[k].distance_sq));
          const float t = std::clamp(dist * inv_r, 0.0f, 1.0f);
          const float u = 1.0f - t * t;
          /* Houdini `elendt` smooth falloff kernel: (1 - (r/R)^2)^2. */
          const float w = u * u + (k == 0 ? 1.0e-6f : 0.0f);
          accum += src_attr[nearest[k].index] * w;
          w_sum += w;
        }
        dst_span[vi] = (w_sum > 1.0e-12f) ? (accum * (1.0f / w_sum)) : src_attr[nearest[0].index];
      }
    }
  });
}

}  // namespace

/* -------------------------------------------------------------------- */
/** \name 1. FLIP Container Geometry Builder
 * \{ */

bool flip_build_container_geometry(const FlipContainerDescriptor &desc,
                                   const bke::GeometrySet *custom_domain_geo,
                                   bke::GeometrySet &r_container_geo,
                                   std::string &r_error)
{
  if (!finite_float3(desc.domain_min) || !finite_float3(desc.domain_max) ||
      desc.domain_max.x <= desc.domain_min.x || desc.domain_max.y <= desc.domain_min.y ||
      desc.domain_max.z <= desc.domain_min.z)
  {
    r_error = "FLIP Container has an invalid domain bounding box";
    return false;
  }

  r_container_geo.clear();

  if (desc.domain_shape == FlipDomainShape::ImplicitBox || custom_domain_geo == nullptr ||
      custom_domain_geo->is_empty())
  {
    Mesh *hull = create_box_hull_mesh(desc.domain_min, desc.domain_max);
    if (hull != nullptr) {
      r_container_geo.replace_mesh(hull);
    }
    return true;
  }

#ifndef WITH_OPENVDB
  r_error = "OpenVDB is required for Custom Geometry FLIP Container domains";
  Mesh *hull = create_box_hull_mesh(desc.domain_min, desc.domain_max);
  if (hull != nullptr) {
    r_container_geo.replace_mesh(hull);
  }
  return false;
#else
  const bke::GeometrySet realized = realize_copy(*custom_domain_geo);
  const float dx = std::max(1.0e-4f, desc.voxel_size());
  openvdb::FloatGrid::Ptr domain_sdf = extract_sdf_from_geometry(realized, dx, 4.0f, 4.0f);

  if (const Mesh *src_mesh = realized.get_mesh()) {
    Mesh *hull_copy = BKE_mesh_copy_for_eval(*src_mesh);
    r_container_geo.replace_mesh(hull_copy);
  }
  else if (domain_sdf) {
    Mesh *hull_mesh = bke::volume_grid_to_mesh(*domain_sdf, 0.0f, 0.01f);
    if (hull_mesh != nullptr) {
      r_container_geo.replace_mesh(hull_mesh);
    }
  }
  else {
    Mesh *hull = create_box_hull_mesh(desc.domain_min, desc.domain_max);
    if (hull != nullptr) {
      r_container_geo.replace_mesh(hull);
    }
  }

  if (domain_sdf) {
    Volume *vol = ensure_volume_for_write(r_container_geo, "FLIP Container Domain");
    domain_sdf->setGridClass(openvdb::GRID_LEVEL_SET);
    replace_volume_grid_vdb(*vol, flip_names::grid_domain, std::move(domain_sdf));
  }
  return true;
#endif
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name 2. FLIP Source Geometry Builder
 * \{ */

bool flip_build_source_geometry(const FlipSourceParams &params,
                                const bke::GeometrySet *existing_particles_stream,
                                const bke::GeometrySet *source_geo,
                                const Volume *domain_volume,
                                const Volume *collision_volume,
                                int64_t &io_next_id,
                                bke::GeometrySet &r_output_stream,
                                std::string &r_error)
{
  const float dp = std::max(1.0e-4f, params.particle_separation);
  const float dx = std::max(1.0e-4f, dp * std::max(0.5f, params.grid_scale));
  const float rp = 0.5f * dp * std::max(0.1f, params.radius_scale);

  if (existing_particles_stream != nullptr) {
    r_output_stream = *existing_particles_stream;
  }
  else {
    r_output_stream.clear();
  }

#ifndef WITH_OPENVDB
  r_error = "OpenVDB is required for FLIP Source";
  return false;
#else
  const float nb_width = std::max(1.0f, params.narrow_band_width);
  const float band_voxels = std::max(4.0f, nb_width + 2.0f);
  openvdb::math::Transform::Ptr sim_xform = openvdb::math::Transform::createLinearTransform(
      double(dx));

  openvdb::FloatGrid::Ptr source_sdf;
  bke::GeometrySet realized_src;
  bool has_tank_clamp = false;
  float3 tank_min(0.0f);
  float3 tank_max(0.0f);
  if (params.mode == FlipSourceMode::WaterTank) {
    const float pad = std::max(0.0f, params.tank_padding);
    const float3 tmin(
        params.domain_min.x + pad, params.domain_min.y + pad, params.domain_min.z + pad);
    const float z_top = std::min(params.domain_max.z - pad, params.water_level);
    const float3 tmax(params.domain_max.x - pad, params.domain_max.y - pad, z_top);
    if (tmax.x > tmin.x && tmax.y > tmin.y && tmax.z > tmin.z) {
      has_tank_clamp = true;
      tank_min = tmin;
      tank_max = tmax;
      float3 sdf_min = tmin;
      float3 sdf_max = tmax;
      if (pad <= 1.0e-5f) {
        /* Extend flush closed domain walls outward so closed walls are not treated as open
         * free surfaces by Narrow-Band shell seeding or surface oversampling. */
        const float ext = (band_voxels + 2.0f) * dx;
        if ((params.closed_bounds_mask & FLIP_BOUND_X_NEG) != 0) {
          sdf_min.x -= ext;
        }
        if ((params.closed_bounds_mask & FLIP_BOUND_X_POS) != 0) {
          sdf_max.x += ext;
        }
        if ((params.closed_bounds_mask & FLIP_BOUND_Y_NEG) != 0) {
          sdf_min.y -= ext;
        }
        if ((params.closed_bounds_mask & FLIP_BOUND_Y_POS) != 0) {
          sdf_max.y += ext;
        }
        if ((params.closed_bounds_mask & FLIP_BOUND_Z_NEG) != 0) {
          sdf_min.z -= ext;
        }
        if ((params.closed_bounds_mask & FLIP_BOUND_Z_POS) != 0 &&
            params.water_level >= params.domain_max.z - 1.0e-4f)
        {
          sdf_max.z += ext;
        }
      }
      source_sdf = create_box_levelset_vdb(sdf_min, sdf_max, dx, band_voxels);
    }
  }
  else if (source_geo != nullptr && !source_geo->is_empty()) {
    realized_src = realize_copy(*source_geo);
    source_sdf = extract_sdf_from_geometry(realized_src, dx, band_voxels, band_voxels);
  }

  if (!source_sdf) {
    return true;
  }

  /* Clip to custom container domain SDF if provided. */
  if (domain_volume != nullptr) {
    bke::VolumeTreeAccessToken dom_tok;
    if (openvdb::FloatGrid::ConstPtr dom = find_exact_float_grid(
            domain_volume, flip_names::grid_domain, dom_tok))
    {
      openvdb::FloatGrid::Ptr aligned_dom = resample_float_grid_to_transform(
          *dom, sim_xform, false, band_voxels);
      openvdb::tools::csgIntersection(*source_sdf, *aligned_dom);
    }
  }

  /* Subtract collisions if requested. */
  openvdb::FloatGrid::Ptr aligned_col;
  if (params.subtract_collisions && collision_volume != nullptr) {
    bke::VolumeTreeAccessToken col_tok;
    if (openvdb::FloatGrid::ConstPtr col = find_exact_float_grid(
            collision_volume, flip_names::grid_collision, col_tok))
    {
      aligned_col = resample_float_grid_to_transform(*col, sim_xform, false, band_voxels);
      openvdb::tools::csgDifference(*source_sdf, *aligned_col);
    }
  }

  /* Determine world bounding box of negative interior. */
  const openvdb::CoordBBox ibbox = source_sdf->evalActiveVoxelBoundingBox();
  if (ibbox.empty()) {
    return true;
  }
  const openvdb::Vec3d wmin_v = source_sdf->indexToWorld(ibbox.min());
  const openvdb::Vec3d wmax_v = source_sdf->indexToWorld(ibbox.max());
  float3 wmin(float(wmin_v.x()) - dx, float(wmin_v.y()) - dx, float(wmin_v.z()) - dx);
  float3 wmax(float(wmax_v.x()) + dx, float(wmax_v.y()) + dx, float(wmax_v.z()) + dx);
  if (has_tank_clamp) {
    wmin = tank_min;
    wmax = tank_max;
  }

  /* Optional source mesh velocity KDTree for inheriting velocity from source geometry. */
  const Mesh *src_mesh = realized_src.get_mesh();
  std::unique_ptr<KDTree<float3>> src_vel_kdtree;
  Vector<float3> src_mesh_vels;
  if (src_mesh != nullptr && src_mesh->verts_num > 0) {
    const bke::AttributeAccessor attrs = src_mesh->attributes();
    const bke::AttributeReader<float3> vel_reader =
        attrs.lookup<float3>(flip_names::attr_velocity, bke::AttrDomain::Point) ?
            attrs.lookup<float3>(flip_names::attr_velocity, bke::AttrDomain::Point) :
            attrs.lookup<float3>(flip_names::attr_velocity_houdini, bke::AttrDomain::Point);
    if (vel_reader) {
      src_mesh_vels.resize(src_mesh->verts_num);
      vel_reader.varray.materialize(src_mesh_vels.as_mutable_span());
      src_vel_kdtree = std::make_unique<KDTree<float3>>(src_mesh->vert_positions());
    }
  }

  /* Spatial occupancy check against existing particles so Continuous Emitters and overlapping
   * sources never pile up overlapping particles in already-occupied fluid cells. */
  std::unique_ptr<KDTree<float3>> existing_kdtree;
  const float min_existing_dist = 0.55f * dp;
  const float min_existing_dist_sq = min_existing_dist * min_existing_dist;
  if (existing_particles_stream != nullptr) {
    if (const PointCloud *existing_pc = existing_particles_stream->get_pointcloud();
        existing_pc != nullptr && existing_pc->totpoint > 0)
    {
      const Span<float3> ex_pos = existing_pc->positions();
      Vector<float3> near_pts;
      const float3 qmin = wmin - float3(min_existing_dist);
      const float3 qmax = wmax + float3(min_existing_dist);
      for (const float3 &ep : ex_pos) {
        if (ep.x >= qmin.x && ep.x <= qmax.x && ep.y >= qmin.y && ep.y <= qmax.y &&
            ep.z >= qmin.z && ep.z <= qmax.z)
        {
          near_pts.append(ep);
        }
      }
      if (!near_pts.is_empty()) {
        existing_kdtree = std::make_unique<KDTree<float3>>(near_pts.as_span());
      }
    }
  }

  const float oversample = std::clamp(params.oversampling, 0.25f, 4.0f);
  const float surf_oversample = std::clamp(params.surface_oversampling, 1.0f, 4.0f);
  const float base_step = dp / std::cbrt(oversample);
  const float surf_step = base_step / std::cbrt(surf_oversample);
  const float oversample_depth = std::max(0.0f, params.oversampling_band) * dx;
  const float nb_depth = params.narrow_band_shell ? (nb_width * dx) :
                                                    std::numeric_limits<float>::infinity();
  const float jitter = std::clamp(params.jitter, 0.0f, 1.0f);
  const bool tetrahedral = (params.packing == FlipPackingMode::Tetrahedral);

  auto seed_region = [&](const float step,
                         const float phi_min_accept,
                         const float phi_max_accept,
                         const uint32_t pass_seed,
                         Vector<float3> &out_pts) {
    const float sx = step;
    const float sy = tetrahedral ? (step * 0.86602540378f) : step;
    const float sz = tetrahedral ? (step * 0.81649658093f) : step;

    const int nx = std::max(1, int(std::ceil((wmax.x - wmin.x) / sx)) + 1);
    const int ny = std::max(1, int(std::ceil((wmax.y - wmin.y) / sy)) + 1);
    const int nz = std::max(1, int(std::ceil((wmax.z - wmin.z) / sz)) + 1);

    /* Guard against absurdly huge accidental grids (>25M candidates). */
    const int64_t total_candidates = int64_t(nx) * int64_t(ny) * int64_t(nz);
    if (total_candidates > 25'000'000ll) {
      r_error = "FLIP Source particle count exceeds safety limit (25M); increase Particle Separation";
      return false;
    }

    Vector<Vector<float3>> slice_pts(nz);
    threading::parallel_for(IndexRange(nz), 1, [&](const IndexRange z_range) {
      for (const int iz : z_range) {
        Vector<float3> &local = slice_pts[iz];
        const float z_base = wmin.z + (float(iz) + 0.5f) * sz;
        for (int iy = 0; iy < ny; ++iy) {
          const float y_off = (tetrahedral && ((iz & 1) != 0)) ? (sy / 3.0f) : 0.0f;
          const float y_base = wmin.y + (float(iy) + 0.5f) * sy + y_off;
          for (int ix = 0; ix < nx; ++ix) {
            float x_off = 0.0f;
            if (tetrahedral) {
              if ((iy & 1) != 0) {
                x_off += 0.5f * sx;
              }
              if ((iz & 1) != 0) {
                x_off += 0.5f * sx;
              }
            }
            const float x_base = wmin.x + (float(ix) + 0.5f) * sx + x_off;
            float3 pos(x_base, y_base, z_base);
            if (jitter > 0.0f) {
              const float3 j = hash_jitter(ix, iy, iz, pass_seed);
              pos += float3(j.x * sx, j.y * sy, j.z * sz) * jitter;
            }
            if (has_tank_clamp &&
                (pos.x < tank_min.x || pos.x > tank_max.x || pos.y < tank_min.y ||
                 pos.y > tank_max.y || pos.z < tank_min.z || pos.z > tank_max.z))
            {
              continue;
            }
            const float phi = sample_vdb_float_world(*source_sdf, pos);
            if (phi < phi_max_accept && phi >= phi_min_accept) {
              if (aligned_col) {
                const float col_phi = sample_vdb_float_world(*aligned_col, pos);
                if (col_phi <= 0.02f * dx) {
                  continue;
                }
              }
              if (existing_kdtree) {
                KDTree<float3>::Nearest one_hit;
                if (existing_kdtree->find_nearest_n(
                        pos, min_existing_dist_sq, MutableSpan(&one_hit, 1)) > 0)
                {
                  continue;
                }
              }
              local.append(pos);
            }
          }
        }
      }
    });

    int64_t total_new = 0;
    for (const Vector<float3> &s : slice_pts) {
      total_new += s.size();
    }
    out_pts.reserve(out_pts.size() + total_new);
    for (const Vector<float3> &s : slice_pts) {
      out_pts.extend(s);
    }
    return true;
  };

  Vector<float3> seeded_positions;
  if (surf_oversample > 1.01f && oversample_depth > 1.0e-5f) {
    const float surf_min = std::max(-oversample_depth, -nb_depth);
    if (!seed_region(surf_step, surf_min, 0.0f, params.seed ^ 0x1111u, seeded_positions)) {
      return false;
    }
    if (-nb_depth < -oversample_depth) {
      if (!seed_region(
              base_step, -nb_depth, -oversample_depth, params.seed ^ 0x2222u, seeded_positions))
      {
        return false;
      }
    }
  }
  else {
    if (!seed_region(base_step, -nb_depth, 0.0f, params.seed, seeded_positions)) {
      return false;
    }
  }

  /* Build new PointCloud for seeded particles and optionally join with existing PointCloud. */
  const int new_count = int(seeded_positions.size());
  if (new_count > 0) {
    PointCloud *new_pc = BKE_pointcloud_new_nomain(PointCloudType::Points, new_count);
    new_pc->positions_for_write().copy_from(seeded_positions.as_span());
    new_pc->tag_positions_changed();

    bke::MutableAttributeAccessor dst_attrs = new_pc->attributes_for_write();

    if (auto vel_w = dst_attrs.lookup_or_add_for_write_span<float3>(flip_names::attr_velocity,
                                                                    bke::AttrDomain::Point))
    {
      if (src_vel_kdtree) {
        threading::parallel_for(IndexRange(new_count), 1024, [&](const IndexRange range) {
          for (const int i : range) {
            const int nearest_idx = src_vel_kdtree->find_nearest(seeded_positions[i]);
            const float3 inherited = (nearest_idx >= 0) ? src_mesh_vels[nearest_idx] :
                                                          float3(0.0f);
            vel_w.span[i] = params.initial_velocity + inherited;
          }
        });
      }
      else {
        vel_w.span.fill(params.initial_velocity);
      }
      vel_w.finish();
    }

    if (auto rad_w = dst_attrs.lookup_or_add_for_write_span<float>(flip_names::attr_radius,
                                                                   bke::AttrDomain::Point))
    {
      rad_w.span.fill(rp);
      rad_w.finish();
    }

    if (params.enable_id) {
      if (auto id_w = dst_attrs.lookup_or_add_for_write_span<int>(flip_names::attr_id,
                                                                  bke::AttrDomain::Point))
      {
        for (int i = 0; i < new_count; ++i) {
          const int64_t assigned = io_next_id++;
          id_w.span[i] = int(std::clamp<int64_t>(
              assigned, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
        }
        id_w.finish();
      }
    }

    if (params.enable_age) {
      if (auto age_w = dst_attrs.lookup_or_add_for_write_span<float>(flip_names::attr_age,
                                                                     bke::AttrDomain::Point))
      {
        age_w.span.fill(0.0f);
        age_w.finish();
      }
    }

    if (params.enable_rest) {
      if (auto r_w = dst_attrs.lookup_or_add_for_write_span<float3>(flip_names::attr_rest,
                                                                    bke::AttrDomain::Point))
      {
        r_w.span.copy_from(seeded_positions.as_span());
        r_w.finish();
      }
      if (params.dual_rest) {
        if (auto r2_w = dst_attrs.lookup_or_add_for_write_span<float3>(flip_names::attr_rest2,
                                                                       bke::AttrDomain::Point))
        {
          r2_w.span.copy_from(seeded_positions.as_span());
          r2_w.finish();
        }
      }
    }

    if (params.override_viscosity) {
      if (auto visc_w = dst_attrs.lookup_or_add_for_write_span<float>(flip_names::attr_viscosity,
                                                                      bke::AttrDomain::Point))
      {
        visc_w.span.fill(std::max(0.0f, params.viscosity));
        visc_w.finish();
      }
    }

    if (params.override_density) {
      if (auto dens_w = dst_attrs.lookup_or_add_for_write_span<float>(flip_names::attr_density,
                                                                      bke::AttrDomain::Point))
      {
        dens_w.span.fill(std::max(1.0e-3f, params.density));
        dens_w.finish();
      }
    }

    if (r_output_stream.has_pointcloud() && r_output_stream.get_pointcloud()->totpoint > 0) {
      bke::GeometrySet existing_pc_only;
      existing_pc_only.replace_pointcloud(
          BKE_pointcloud_copy_for_eval(r_output_stream.get_pointcloud()));
      bke::GeometrySet new_pc_only = bke::GeometrySet::from_pointcloud(new_pc);
      bke::GeometrySet joined = join_geometries(
          {existing_pc_only, new_pc_only}, bke::AttributeFilter::default_filter());
      if (PointCloud *merged_pc = joined.get_pointcloud_for_write()) {
        r_output_stream.replace_pointcloud(BKE_pointcloud_copy_for_eval(merged_pc));
      }
    }
    else {
      r_output_stream.replace_pointcloud(new_pc);
    }
  }

  /* CSG-union source SDF into Stream 0 Volume `surface`. */
  Volume *vol = ensure_volume_for_write(r_output_stream, "FLIP Source Volume");
  merge_levelset_into_volume(*vol, flip_names::grid_surface, std::move(source_sdf), band_voxels);
  return true;
#endif
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name 3. FLIP Boundary Volume Merger
 * \{ */

bool flip_merge_boundary_volumes(const FlipBoundaryParams &params,
                                 const bke::GeometrySet &boundary_geo,
                                 Volume &io_stream_volume,
                                 std::string &r_error)
{
  if (!params.enable || boundary_geo.is_empty()) {
    return true;
  }

#ifndef WITH_OPENVDB
  r_error = "OpenVDB is required for FLIP Boundary";
  return false;
#else
  const float dx = std::max(1.0e-4f, params.voxel_size);
  const float band_voxels = std::max(4.0f, params.pressure_band + 2.0f);
  const bke::GeometrySet realized = realize_copy(boundary_geo);
  openvdb::FloatGrid::Ptr region_sdf = extract_sdf_from_geometry(
      realized, dx, band_voxels, band_voxels);
  if (!region_sdf) {
    return true;
  }

  /* Sink role: merge into `sink` SDF and finish. */
  if (params.role == FlipBoundaryRole::Sink) {
    merge_levelset_into_volume(
        io_stream_volume, flip_names::grid_sink, std::move(region_sdf), band_voxels);
    return true;
  }

  /* Source role: merge into `source` SDF. */
  merge_levelset_into_volume(
      io_stream_volume, flip_names::grid_source, region_sdf->deepCopy(), band_voxels);

  /* Build / merge `boundary_vel` over active region voxels (phi <= 2 * dx). */
  const Mesh *bnd_mesh = realized.get_mesh();
  std::unique_ptr<KDTree<float3>> mesh_vel_kdtree;
  Vector<float3> mesh_vels;
  if (params.inherit_geometry_velocity && bnd_mesh != nullptr && bnd_mesh->verts_num > 0) {
    const bke::AttributeAccessor attrs = bnd_mesh->attributes();
    const bke::AttributeReader<float3> vel_reader =
        attrs.lookup<float3>(flip_names::attr_velocity, bke::AttrDomain::Point) ?
            attrs.lookup<float3>(flip_names::attr_velocity, bke::AttrDomain::Point) :
            attrs.lookup<float3>(flip_names::attr_velocity_houdini, bke::AttrDomain::Point);
    if (vel_reader) {
      mesh_vels.resize(bnd_mesh->verts_num);
      vel_reader.varray.materialize(mesh_vels.as_mutable_span());
      mesh_vel_kdtree = std::make_unique<KDTree<float3>>(bnd_mesh->vert_positions());
    }
  }

  openvdb::Vec3SGrid::Ptr vel_grid;
  {
    bke::VolumeTreeAccessToken tok;
    if (openvdb::Vec3SGrid::ConstPtr existing_vel = find_exact_vec3_grid(
            &io_stream_volume, flip_names::grid_boundary_vel, tok))
    {
      vel_grid = resample_vec3_grid_to_transform(*existing_vel, region_sdf->transformPtr());
    }
    else {
      vel_grid = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.0f));
      vel_grid->setTransform(region_sdf->transformPtr()->copy());
    }
  }

  /* Voxelize interior tiles of a temporary copy so we iterate all interior + narrow-band voxels.
   */
  openvdb::FloatGrid::Ptr dense_region = region_sdf->deepCopy();
  dense_region->tree().voxelizeActiveTiles();

  auto vel_acc = vel_grid->getAccessor();
  const openvdb::CoordBBox rbbox = dense_region->evalActiveVoxelBoundingBox();
  if (!rbbox.empty()) {
    const float write_thresh = 2.0f * dx;
    for (int x = rbbox.min().x(); x <= rbbox.max().x(); ++x) {
      for (int y = rbbox.min().y(); y <= rbbox.max().y(); ++y) {
        for (int z = rbbox.min().z(); z <= rbbox.max().z(); ++z) {
          const openvdb::Coord ijk(x, y, z);
          const float phi = region_sdf->tree().getValue(ijk);
          if (phi > write_thresh) {
            continue;
          }
          const openvdb::Vec3d w = region_sdf->indexToWorld(ijk);
          const float3 wp(float(w.x()), float(w.y()), float(w.z()));
          float3 v = params.velocity;
          if (mesh_vel_kdtree) {
            const int ni = mesh_vel_kdtree->find_nearest(wp);
            if (ni >= 0) {
              v += mesh_vels[ni] * params.geometry_velocity_scale;
            }
          }
          if (std::abs(params.normal_velocity) > 1.0e-7f) {
            const float3 n = sample_sdf_gradient_world(*region_sdf, wp, dx);
            v += n * params.normal_velocity;
          }
          vel_acc.setValue(ijk, openvdb::Vec3s(v.x, v.y, v.z));
        }
      }
    }
  }
  replace_volume_grid_vdb(io_stream_volume, flip_names::grid_boundary_vel, std::move(vel_grid));

  /* Boundary Condition Type specifics. */
  if (params.boundary_type == FlipBoundaryConditionType::Velocity) {
    merge_levelset_into_volume(
        io_stream_volume, flip_names::grid_vel_surface, region_sdf->deepCopy(), band_voxels);
    merge_levelset_into_volume(
        io_stream_volume, flip_names::grid_guiding_surface, region_sdf->deepCopy(), band_voxels);
  }
  else if (params.boundary_type == FlipBoundaryConditionType::Pressure) {
    /* Erode pressure surface slightly for stability without extinguishing thin sources. */
    openvdb::FloatGrid::Ptr press_sdf = region_sdf->deepCopy();
    float min_phi = 0.0f;
    for (auto it = dense_region->cbeginValueOn(); it; ++it) {
      min_phi = std::min(min_phi, *it);
    }
    const float max_safe_erode = std::max(0.0f, (-min_phi) * 0.45f);
    const float erode_dist = std::min(std::max(0.0f, params.pressure_band) * dx, max_safe_erode);
    if (erode_dist > 0.25f * dx) {
      safe_offset_levelset(*press_sdf, erode_dist);
    }
    merge_levelset_into_volume(
        io_stream_volume, flip_names::grid_pressure_surface, std::move(press_sdf), band_voxels);

    /* Populate / merge `boundary_pressure` fog grid. */
    openvdb::FloatGrid::Ptr press_grid;
    {
      bke::VolumeTreeAccessToken tok;
      if (openvdb::FloatGrid::ConstPtr existing_p = find_exact_float_grid(
              &io_stream_volume, flip_names::grid_boundary_pressure, tok))
      {
        press_grid = resample_float_grid_to_transform(
            *existing_p, region_sdf->transformPtr(), false, band_voxels);
      }
      else {
        press_grid = openvdb::FloatGrid::create(0.0f);
        press_grid->setTransform(region_sdf->transformPtr()->copy());
        press_grid->setGridClass(openvdb::GRID_FOG_VOLUME);
      }
    }

    const float g_mag = math::length(params.gravity);
    const float3 g_dir = (g_mag > 1.0e-6f) ? (params.gravity / g_mag) : float3(0.0f, 0.0f, -1.0f);
    const float3 waterline_pt = params.waterline_origin - g_dir * params.waterline_offset;
    const float rho_g = std::max(1.0e-3f, params.density) * g_mag;

    auto p_acc = press_grid->getAccessor();
    if (!rbbox.empty()) {
      const float write_thresh = 2.0f * dx;
      for (int x = rbbox.min().x(); x <= rbbox.max().x(); ++x) {
        for (int y = rbbox.min().y(); y <= rbbox.max().y(); ++y) {
          for (int z = rbbox.min().z(); z <= rbbox.max().z(); ++z) {
            const openvdb::Coord ijk(x, y, z);
            const float phi = region_sdf->tree().getValue(ijk);
            if (phi > write_thresh) {
              continue;
            }
            float p_val = params.pressure;
            if (params.pressure_mode == FlipPressureBoundaryMode::Hydrostatic) {
              const openvdb::Vec3d w = region_sdf->indexToWorld(ijk);
              const float3 wp(float(w.x()), float(w.y()), float(w.z()));
              const float depth = math::dot(wp - waterline_pt, g_dir);
              p_val = std::max(0.0f, rho_g * depth);
            }
            p_acc.setValue(ijk, p_val);
          }
        }
      }
    }
    press_grid->setGridClass(openvdb::GRID_FOG_VOLUME);
    replace_volume_grid_vdb(
        io_stream_volume, flip_names::grid_boundary_pressure, std::move(press_grid));
  }

  return true;
#endif
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name 4. FLIP Collide Stream Appender
 * \{ */

bool flip_append_collider(const FlipCollideParams &params,
                          const bke::GeometrySet &current_collider,
                          const bke::GeometrySet *previous_collider,
                          bke::GeometrySet &io_collisions_stream,
                          std::string &r_error)
{
  if (!params.enable || current_collider.is_empty()) {
    return true;
  }

  const bke::GeometrySet cur_real = realize_copy(current_collider);
  bke::GeometrySet prev_real;
  if (previous_collider != nullptr && !previous_collider->is_empty()) {
    prev_real = realize_copy(*previous_collider);
  }

  const Mesh *cur_mesh = cur_real.get_mesh();
  const Mesh *prev_mesh = prev_real.get_mesh();

  /* Compute per-vertex velocity for mesh colliders. */
  Vector<float3> vert_vels;
  bool has_nonzero_vel = false;
  if (cur_mesh != nullptr && cur_mesh->verts_num > 0) {
    vert_vels.resize(cur_mesh->verts_num, float3(0.0f));
    if (params.motion_mode == FlipCollisionMode::Animated) {
      if (params.motion_source == FlipColliderMotionSource::PreviousGeometry &&
          prev_mesh != nullptr && prev_mesh->verts_num == cur_mesh->verts_num &&
          params.delta_time > 1.0e-8f)
      {
        const Span<float3> cur_pos = cur_mesh->vert_positions();
        const Span<float3> prev_pos = prev_mesh->vert_positions();
        const float inv_dt = params.velocity_scale / params.delta_time;
        for (int i = 0; i < cur_mesh->verts_num; ++i) {
          const float3 v = (cur_pos[i] - prev_pos[i]) * inv_dt;
          vert_vels[i] = finite_float3(v) ? v : float3(0.0f);
          if (math::length_squared(vert_vels[i]) > 1.0e-12f) {
            has_nonzero_vel = true;
          }
        }
      }
      else if (params.motion_source == FlipColliderMotionSource::VelocityAttribute) {
        const bke::AttributeAccessor attrs = cur_mesh->attributes();
        const StringRef vel_name = params.velocity_attribute.empty() ?
                                       StringRef(flip_names::attr_velocity) :
                                       StringRef(params.velocity_attribute);
        auto reader = attrs.lookup<float3>(vel_name, bke::AttrDomain::Point);
        if (!reader && vel_name != flip_names::attr_velocity_houdini) {
          reader = attrs.lookup<float3>(flip_names::attr_velocity_houdini, bke::AttrDomain::Point);
        }
        if (reader) {
          reader.varray.materialize(vert_vels.as_mutable_span());
          for (float3 &v : vert_vels) {
            v = finite_float3(v) ? (v * params.velocity_scale) : float3(0.0f);
            if (math::length_squared(v) > 1.0e-12f) {
              has_nonzero_vel = true;
            }
          }
        }
      }
    }
  }

  /* 1. Volume Collide (`collision` SDF + `collisionvel` VDB). */
#ifdef WITH_OPENVDB
  if (params.volume_collide) {
    /* Rasterize at 0.5x simulation voxel size (particle-spacing scale) so curved colliders avoid
     * coarse level-set shrinkage during meshing subtraction and cut-cell sampling. */
    const float dx_col = std::max(
        1.0e-4f, 0.5f * params.voxel_size * std::clamp(params.voxel_scale, 0.1f, 8.0f));
    const float ext_band = std::clamp(params.exterior_band * 2.0f, 3.0f, 16.0f);

    openvdb::FloatGrid::Ptr col_sdf;
    if (const Volume *src_vol = cur_real.get_volume()) {
      bke::VolumeTreeAccessToken tok;
      if (openvdb::FloatGrid::ConstPtr fg = find_float_grid_const(
              src_vol, {flip_names::grid_collision, flip_names::grid_surface}, tok))
      {
        openvdb::math::Transform::Ptr xform = openvdb::math::Transform::createLinearTransform(
            double(dx_col));
        col_sdf = resample_float_grid_to_transform(*fg, xform, true, ext_band);
      }
    }
    if (!col_sdf && cur_mesh != nullptr) {
      col_sdf = mesh_to_levelset_vdb(*cur_mesh, dx_col, ext_band, ext_band);
    }

    if (col_sdf) {
      if (params.thickness > 1.0e-6f) {
        safe_offset_levelset(*col_sdf, -params.thickness);
      }
      col_sdf->setGridClass(openvdb::GRID_LEVEL_SET);

      /* Build velocity VDB for this collider. */
      openvdb::Vec3SGrid::Ptr col_vel;
      if (const Volume *src_vol = cur_real.get_volume()) {
        bke::VolumeTreeAccessToken tok;
        openvdb::Vec3SGrid::ConstPtr vg = find_exact_vec3_grid(
            src_vol, flip_names::grid_collision_vel, tok);
        if (!vg) {
          vg = find_exact_vec3_grid(src_vol, flip_names::grid_vel, tok);
        }
        if (vg) {
          col_vel = resample_vec3_grid_to_transform(*vg, col_sdf->transformPtr());
          if (std::abs(params.velocity_scale - 1.0f) > 1.0e-6f) {
            openvdb::tools::foreach(col_vel->beginValueOn(),
                                    [&](const openvdb::Vec3SGrid::ValueOnIter &it) {
                                      it.setValue((*it) * params.velocity_scale);
                                    });
          }
        }
      }
      if (!col_vel) {
        col_vel = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.0f));
        col_vel->setTransform(col_sdf->transformPtr()->copy());
        if (has_nonzero_vel && cur_mesh != nullptr) {
          KDTree<float3> kdtree(cur_mesh->vert_positions());
          auto vacc = col_vel->getAccessor();
          for (auto it = col_sdf->cbeginValueOn(); it; ++it) {
            const openvdb::Coord ijk = it.getCoord();
            const openvdb::Vec3d w = col_sdf->indexToWorld(ijk);
            const int ni = kdtree.find_nearest(float3(float(w.x()), float(w.y()), float(w.z())));
            if (ni >= 0) {
              const float3 &v = vert_vels[ni];
              vacc.setValue(ijk, openvdb::Vec3s(v.x, v.y, v.z));
            }
          }
        }
      }

      Volume *vol = ensure_volume_for_write(io_collisions_stream, "FLIP Collisions Volume");
      bke::VolumeTreeAccessToken ex_tok;
      openvdb::FloatGrid::ConstPtr existing_sdf = find_exact_float_grid(
          vol, flip_names::grid_collision, ex_tok);
      openvdb::Vec3SGrid::ConstPtr existing_vel = find_exact_vec3_grid(
          vol, flip_names::grid_collision_vel, ex_tok);

      if (existing_sdf) {
        openvdb::FloatGrid::Ptr merged_sdf = existing_sdf->deepCopy();
        openvdb::FloatGrid::Ptr aligned_sdf = resample_float_grid_to_transform(
            *col_sdf, merged_sdf->transformPtr(), false, ext_band);
        openvdb::Vec3SGrid::Ptr merged_vel =
            existing_vel ? existing_vel->deepCopy() :
                           openvdb::Vec3SGrid::create(openvdb::Vec3s(0.0f));
        merged_vel->setTransform(merged_sdf->transformPtr()->copy());
        openvdb::Vec3SGrid::Ptr aligned_vel = resample_vec3_grid_to_transform(
            *col_vel, merged_sdf->transformPtr());

        /* Closest collider surface wins velocity per voxel. */
        auto mv_acc = merged_vel->getAccessor();
        const auto ex_acc = merged_sdf->getConstAccessor();
        for (auto it = aligned_sdf->cbeginValueOn(); it; ++it) {
          const openvdb::Coord ijk = it.getCoord();
          if (*it <= ex_acc.getValue(ijk)) {
            mv_acc.setValue(ijk, aligned_vel->tree().getValue(ijk));
          }
        }

        openvdb::tools::csgUnion(*merged_sdf, *aligned_sdf);
        merged_sdf->setGridClass(openvdb::GRID_LEVEL_SET);
        replace_volume_grid_vdb(*vol, flip_names::grid_collision, std::move(merged_sdf));
        replace_volume_grid_vdb(*vol, flip_names::grid_collision_vel, std::move(merged_vel));
      }
      else {
        replace_volume_grid_vdb(*vol, flip_names::grid_collision, std::move(col_sdf));
        replace_volume_grid_vdb(*vol, flip_names::grid_collision_vel, std::move(col_vel));
      }
    }
  }
#else
  if (params.volume_collide) {
    r_error = "OpenVDB is required for Volume Collide";
    return false;
  }
#endif

  /* 2. Surface Collide (triangulated mesh tagged with per-face collider attributes). */
  if (params.surface_collide && cur_mesh != nullptr && cur_mesh->verts_num > 0 &&
      cur_mesh->faces_num > 0)
  {
    /* Determine automatic collider ID if not explicitly given (> 0) and stream already has faces. */
    int assigned_collider_id = params.collider_id;
    if (const Mesh *existing_mesh = io_collisions_stream.get_mesh()) {
      if (assigned_collider_id == 0 && existing_mesh->faces_num > 0) {
        const bke::AttributeAccessor ex_attrs = existing_mesh->attributes();
        if (auto id_r = ex_attrs.lookup<int>(flip_names::attr_collider_id, bke::AttrDomain::Face))
        {
          int max_id = 0;
          for (int fi = 0; fi < existing_mesh->faces_num; ++fi) {
            max_id = std::max(max_id, id_r.varray[fi]);
          }
          assigned_collider_id = max_id + 1;
        }
        else {
          assigned_collider_id = 1;
        }
      }
    }

    Mesh *tagged_mesh = BKE_mesh_copy_for_eval(*cur_mesh);
    /* Write point-domain `velocity` ONLY for Animated colliders so Static colliders keep VRAM
     * BVH caching enabled under `Auto` detection (`FLIP Solver`). */
    if (params.motion_mode == FlipCollisionMode::Animated) {
      bke::MutableAttributeAccessor mattrs = tagged_mesh->attributes_for_write();
      if (auto vel_w = mattrs.lookup_or_add_for_write_span<float3>(flip_names::attr_velocity,
                                                                   bke::AttrDomain::Point))
      {
        vel_w.span.copy_from(vert_vels.as_span());
        vel_w.finish();
      }
    }

    /* Triangulate polygons only when non-triangle faces exist so solver BVH sees exact triangles. */
    if (tagged_mesh->faces_num * 3 != tagged_mesh->corners_num) {
      const IndexMask all_faces(tagged_mesh->faces_num);
      if (std::optional<Mesh *> tri_mesh = mesh_triangulate(
              *tagged_mesh,
              all_faces,
              TriangulateNGonMode::Beauty,
              TriangulateQuadMode::ShortEdge,
              bke::AttributeFilter::default_filter()))
      {
        BKE_id_free(nullptr, tagged_mesh);
        tagged_mesh = *tri_mesh;
      }
    }

    bke::MutableAttributeAccessor mattrs = tagged_mesh->attributes_for_write();
    if (auto w = mattrs.lookup_or_add_for_write_span<bool>(".flip_collider_animated",
                                                            bke::AttrDomain::Face))
    {
      w.span.fill(params.motion_mode == FlipCollisionMode::Animated);
      w.finish();
    }
    if (auto w = mattrs.lookup_or_add_for_write_span<int>(flip_names::attr_collider_id,
                                                          bke::AttrDomain::Face))
    {
      w.span.fill(assigned_collider_id);
      w.finish();
    }
    if (auto w = mattrs.lookup_or_add_for_write_span<float>(flip_names::attr_collider_friction,
                                                            bke::AttrDomain::Face))
    {
      w.span.fill(std::clamp(params.friction, 0.0f, 10.0f));
      w.finish();
    }
    if (auto w = mattrs.lookup_or_add_for_write_span<float>(flip_names::attr_collider_bounce,
                                                            bke::AttrDomain::Face))
    {
      w.span.fill(std::clamp(params.bounce, 0.0f, 2.0f));
      w.finish();
    }
    if (auto w = mattrs.lookup_or_add_for_write_span<float>(flip_names::attr_collider_stick,
                                                            bke::AttrDomain::Face))
    {
      w.span.fill(std::clamp(params.stick, 0.0f, 1.0f));
      w.finish();
    }
    if (auto w = mattrs.lookup_or_add_for_write_span<float>(flip_names::attr_collider_thickness,
                                                            bke::AttrDomain::Face))
    {
      w.span.fill(std::max(0.0f, params.thickness));
      w.finish();
    }
    if (auto w = mattrs.lookup_or_add_for_write_span<bool>(flip_names::attr_collider_kill,
                                                           bke::AttrDomain::Face))
    {
      w.span.fill(params.kill_particles);
      w.finish();
    }

    if (io_collisions_stream.has_mesh() && io_collisions_stream.get_mesh()->verts_num > 0) {
      bke::GeometrySet ex_mesh_only = bke::GeometrySet::from_mesh(
          BKE_mesh_copy_for_eval(*io_collisions_stream.get_mesh()));
      bke::GeometrySet new_mesh_only = bke::GeometrySet::from_mesh(tagged_mesh);
      bke::GeometrySet joined = join_geometries(
          {ex_mesh_only, new_mesh_only}, bke::AttributeFilter::default_filter());
      if (const Mesh *joined_m = joined.get_mesh()) {
        io_collisions_stream.replace_mesh(BKE_mesh_copy_for_eval(*joined_m));
      }
    }
    else {
      io_collisions_stream.replace_mesh(tagged_mesh);
    }
  }

  return true;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name 5. Particle Fluid Surface Reconstruction & `elendt` Attribute Transfer
 * \{ */

#ifdef WITH_FLIP_CUDA
static bool extract_surface_mesh_collider_io(const Mesh &mesh,
                                             cuda::FlipCudaMeshColliderIO &r_io)
{
  const Span<float3> positions = mesh.vert_positions();
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<int3> corner_tris = mesh.corner_tris();
  if (positions.is_empty() || corner_tris.is_empty()) {
    return false;
  }
  r_io.enabled = true;
  r_io.animated = false;
  r_io.current_positions.resize(positions.size());
  float3 bmin(std::numeric_limits<float>::max());
  float3 bmax(-std::numeric_limits<float>::max());
  for (const int i : positions.index_range()) {
    const float3 &p = positions[i];
    r_io.current_positions[i] = {p.x, p.y, p.z};
    math::min_max(p, bmin, bmax);
  }
  r_io.bounds_min = {bmin.x, bmin.y, bmin.z};
  r_io.bounds_max = {bmax.x, bmax.y, bmax.z};
  r_io.triangles.resize(corner_tris.size());
  for (const int i : corner_tris.index_range()) {
    const int3 &t = corner_tris[i];
    r_io.triangles[i] = {corner_verts[t[0]], corner_verts[t[1]], corner_verts[t[2]]};
  }
  return true;
}
#endif

bool flip_reconstruct_particle_surface(const FlipSurfaceMeshParams &params,
                                       const bke::GeometrySet &fluid_input,
                                       const Volume *domain_volume,
                                       const Volume *collision_volume,
                                       bke::GeometrySet &r_surface_output,
                                       std::string &r_error,
                                       const bke::GeometrySet *collider_meshes)
{
  r_surface_output.clear();

#ifndef WITH_OPENVDB
  r_error = "OpenVDB is required for Particle Fluid Surface reconstruction";
  return false;
#else
  const PointCloud *pc = fluid_input.get_pointcloud();
  const Volume *in_vol = fluid_input.get_volume();

  const std::optional<FlipResidentFluidInfo> res_info =
      params.resident_handle ?
          std::optional<FlipResidentFluidInfo>(flip_resident_fluid_get_info(*params.resident_handle)) :
          std::nullopt;
  const bool has_resident_pt = (res_info.has_value() && res_info->particle_count > 0);
  const bool has_resident_nb = (params.union_narrow_band_surface && res_info.has_value() &&
                                res_info->has_nb_surface && res_info->nb_num_tiles > 0);

  if ((pc == nullptr || pc->totpoint <= 0) && !has_resident_pt && in_vol == nullptr &&
      !has_resident_nb)
  {
    return true;
  }

  const float dp = std::max(1.0e-4f, params.particle_separation);
  const float dx_sim = std::max(1.0e-4f, dp * std::max(0.5f, params.grid_scale));
  const float dx_m = std::max(1.0e-4f, dp * std::clamp(params.voxel_scale, 0.1f, 4.0f));
  const float default_rp = 0.5f * dp * std::max(0.1f, params.radius_scale);
  const float half_band = std::max(3.0f, params.dilate + 2.0f);

#ifdef WITH_FLIP_CUDA
  const bool can_use_gpu_surface_nets =
      params.use_gpu && cuda::flip_solver_cuda_is_available() && !params.enable_filtering &&
      params.output_mode == FlipSurfaceOutputMode::SurfaceMesh && params.adaptivity <= 1.0e-5f &&
      domain_volume == nullptr &&
      (!params.subtract_collisions || collision_volume == nullptr);
  if (can_use_gpu_surface_nets) {
    const bool has_host_particles = (pc != nullptr && pc->totpoint > 0);
    const bool use_res_pt = (!has_host_particles && has_resident_pt);
    const bool has_particles = has_host_particles || use_res_pt;
    const int64_t pt_count = has_host_particles ? int64_t(pc->totpoint) :
                                                  (use_res_pt ? int64_t(res_info->particle_count) : 0);
    bke::VolumeTreeAccessToken gpu_nb_tok;
    openvdb::FloatGrid::ConstPtr gpu_nb_surf;
    if (params.union_narrow_band_surface && in_vol != nullptr) {
      gpu_nb_surf = find_exact_float_grid(in_vol, flip_names::grid_surface, gpu_nb_tok);
    }
    const bool use_res_nb =
        (params.union_narrow_band_surface && !gpu_nb_surf && has_resident_nb);
    if (!has_particles && !gpu_nb_surf && !use_res_nb) {
      return true;
    }

    Span<float3> positions;
    const float min_r_vox = (params.method == FlipSurfaceMethod::Spherical) ?
                                (std::max(0.5f, params.min_voxel_radius) * dx_m) :
                                (0.75f * dx_m);
    float uniform_rp = std::max(default_rp, min_r_vox);
    bool need_per_pt_rad = false;
    bool use_gpu_res_rad = false;
    Vector<float> radii;
    if (has_host_particles) {
      positions = pc->positions();
      const bke::AttributeAccessor src_attrs = pc->attributes();
      const auto rad_reader =
          src_attrs.lookup<float>(flip_names::attr_radius, bke::AttrDomain::Point) ?
              src_attrs.lookup<float>(flip_names::attr_radius, bke::AttrDomain::Point) :
              src_attrs.lookup<float>(flip_names::attr_pscale_houdini, bke::AttrDomain::Point);
      const auto drop_reader =
          src_attrs.lookup<float>(flip_names::attr_droplet, bke::AttrDomain::Point);
      need_per_pt_rad = bool(rad_reader) || bool(drop_reader);
      if (need_per_pt_rad) {
        radii.reinitialize(pc->totpoint);
        const float drop_scale = std::clamp(params.droplet_scale, 0.1f, 2.0f);
        threading::parallel_for(IndexRange(pc->totpoint), 4096, [&](const IndexRange range) {
          for (const int i : range) {
            float r = (rad_reader && rad_reader.varray[i] > 1.0e-6f) ? rad_reader.varray[i] :
                                                                       default_rp;
            if (drop_reader && drop_reader.varray[i] > 0.5f) {
              r *= drop_scale;
            }
            radii[i] = std::max(r, min_r_vox);
          }
        });
      }
    }
    else if (use_res_pt) {
      const float base_rp =
          (res_info->max_particle_radius > 1.0e-6f && !res_info->has_custom_radius) ?
              res_info->max_particle_radius :
              default_rp;
      uniform_rp = std::max(base_rp, min_r_vox);
      if (res_info->has_droplet) {
        Vector<float> drop_vals;
        Vector<float> rad_vals;
        std::string mat_err;
        if (!flip_resident_fluid_materialize_point_attr_float(
                *params.resident_handle, "droplet", drop_vals, mat_err))
        {
          r_error = mat_err;
          return false;
        }
        if (res_info->has_custom_radius) {
          if (!flip_resident_fluid_materialize_point_attr_float(
                  *params.resident_handle, "radius", rad_vals, mat_err))
          {
            r_error = mat_err;
            return false;
          }
        }
        need_per_pt_rad = true;
        radii.reinitialize(pt_count);
        const float drop_scale = std::clamp(params.droplet_scale, 0.1f, 2.0f);
        threading::parallel_for(IndexRange(pt_count), 4096, [&](const IndexRange range) {
          for (const int64_t i : range) {
            float r = (!rad_vals.is_empty() && rad_vals[i] > 1.0e-6f) ? rad_vals[i] : base_rp;
            if (!drop_vals.is_empty() && drop_vals[i] > 0.5f) {
              r *= drop_scale;
            }
            radii[i] = std::max(r, min_r_vox);
          }
        });
      }
      else if (res_info->has_custom_radius) {
        use_gpu_res_rad = true;
      }
    }

    Vector<cuda::FlipCudaInt3> nb_leaf_coords;
    Vector<float> nb_leaf_phi;
    Vector<cuda::FlipSurfaceCudaNbBox> nb_neg_boxes;
    cuda::FlipSurfaceCudaNbInput nb_in{};
    if (gpu_nb_surf) {
      using TreeT = openvdb::FloatTree;
      using LeafT = TreeT::LeafNodeType;
      Vector<const LeafT *> nb_leaves;
      const TreeT &nb_tree = gpu_nb_surf->tree();
      nb_leaves.reserve(nb_tree.leafCount());
      for (auto it = nb_tree.cbeginLeaf(); it; ++it) {
        nb_leaves.append(&(*it));
      }
      const int64_t n_leaves = nb_leaves.size();
      nb_leaf_coords.reinitialize(n_leaves);
      nb_leaf_phi.reinitialize(n_leaves * 512);
      threading::parallel_for(IndexRange(n_leaves), 64, [&](const IndexRange r) {
        for (const int64_t i : r) {
          const LeafT *leaf = nb_leaves[i];
          const openvdb::Coord org = leaf->origin();
          nb_leaf_coords[i] = {org.x() >> 3, org.y() >> 3, org.z() >> 3};
          std::memcpy(&nb_leaf_phi[i * 512], leaf->buffer().data(), 512 * sizeof(float));
        }
      });
      for (auto it = nb_tree.cbeginValueAll(); it; ++it) {
        if (!it.isVoxelValue() && it.getValue() < 0.0f) {
          const openvdb::CoordBBox bbox = it.getBoundingBox();
          nb_neg_boxes.append({{bbox.min().x(), bbox.min().y(), bbox.min().z()},
                               {bbox.max().x(), bbox.max().y(), bbox.max().z()}});
        }
      }
      const openvdb::Vec3d nb_org = gpu_nb_surf->transform().indexToWorld(
          openvdb::Vec3d(0.0, 0.0, 0.0));
      nb_in.enabled = (n_leaves > 0 || !nb_neg_boxes.is_empty());
      nb_in.dx_sim = std::max(1.0e-5f, float(gpu_nb_surf->voxelSize()[0]));
      nb_in.origin = {float(nb_org.x()), float(nb_org.y()), float(nb_org.z())};
      nb_in.nb_bg = std::max(1.0e-5f, gpu_nb_surf->background());
      nb_in.erosion_offset = has_particles ?
                                 (((params.surface_erosion > 1.0e-5f) ?
                                       (params.surface_erosion * dx_sim) :
                                       0.0f) +
                                  (params.preserve_bubbles ? (0.5f * dx_sim) : 0.0f)) :
                                 0.0f;
      nb_in.clip_domain = (params.domain_max.x > params.domain_min.x &&
                           params.domain_max.y > params.domain_min.y &&
                           params.domain_max.z > params.domain_min.z);
      nb_in.domain_min = {params.domain_min.x, params.domain_min.y, params.domain_min.z};
      nb_in.domain_max = {params.domain_max.x, params.domain_max.y, params.domain_max.z};
      nb_in.leaf_coords = nb_leaf_coords.data();
      nb_in.leaf_phi = nb_leaf_phi.data();
      nb_in.num_leaves = size_t(n_leaves);
      nb_in.neg_boxes = nb_neg_boxes.data();
      nb_in.num_neg_boxes = size_t(nb_neg_boxes.size());
    }
    else if (use_res_nb) {
      nb_in.enabled = true;
      nb_in.dx_sim = std::max(1.0e-5f, res_info->dx);
      nb_in.origin = {res_info->origin.x + 0.5f * nb_in.dx_sim,
                      res_info->origin.y + 0.5f * nb_in.dx_sim,
                      res_info->origin.z + 0.5f * nb_in.dx_sim};
      nb_in.nb_bg = std::max(1.0e-5f, res_info->nb_bg);
      nb_in.erosion_offset = has_particles ?
                                 (((params.surface_erosion > 1.0e-5f) ?
                                       (params.surface_erosion * dx_sim) :
                                       0.0f) +
                                  (params.preserve_bubbles ? (0.5f * dx_sim) : 0.0f)) :
                                 0.0f;
      nb_in.clip_domain = (params.domain_max.x > params.domain_min.x &&
                           params.domain_max.y > params.domain_min.y &&
                           params.domain_max.z > params.domain_min.z);
      nb_in.domain_min = {params.domain_min.x, params.domain_min.y, params.domain_min.z};
      nb_in.domain_max = {params.domain_max.x, params.domain_max.y, params.domain_max.z};
    }

    const float bg = half_band * dx_m;
    const float R = std::max(1.0f, params.influence_radius) * dp;
    const float surf_dist = std::clamp(params.surface_distance, 0.25f, 4.0f);
    const float zb_scale = std::max(
        1.0f,
        (35.0f / 128.0f) * std::max(1.0f, params.influence_radius) /
            std::max(0.5f * params.radius_scale, 0.1f));

    cuda::FlipSurfaceCudaParams scfg{};
    scfg.dx = dx_m;
    scfg.particle_radius = uniform_rp;
    scfg.min_particle_radius = min_r_vox;
    scfg.radius_scale = params.radius_scale;
    scfg.influence_radius_world = R;
    scfg.zb_r_scale = surf_dist * zb_scale;
    scfg.iso_offset = params.iso_value;
    scfg.half_band_voxels = half_band;
    scfg.half_band_world = bg;
    scfg.method = (params.method == FlipSurfaceMethod::AveragePosition) ? 1 : 0;
    scfg.use_pscale = need_per_pt_rad || use_gpu_res_rad;

    cuda::FlipCudaMeshColliderIO col_io;
    const bool has_gpu_col = (params.subtract_collisions && collider_meshes != nullptr &&
                              collider_meshes->get_mesh() != nullptr &&
                              extract_surface_mesh_collider_io(*collider_meshes->get_mesh(),
                                                               col_io));

    bool clip_bounds = false;
    float3 clip_min(-1.0e10f), clip_max(1.0e10f);
    if (params.clip_to_domain) {
      clip_bounds = true;
      clip_min = params.domain_min;
      clip_max = params.domain_max;
    }
    if (params.clip_to_bbox) {
      clip_min = clip_bounds ? math::max(clip_min, params.bbox_min) : params.bbox_min;
      clip_max = clip_bounds ? math::min(clip_max, params.bbox_max) : params.bbox_max;
      clip_bounds = true;
    }

    const Vector<std::string> requested = (params.transfer_attributes && has_particles) ?
                                              split_attribute_names(params.attribute_names) :
                                              Vector<std::string>{};
    bool want_gpu_vel = false;
    const cuda::FlipCudaVec3 *in_vel_ptr = nullptr;
    bke::AttributeReader<float3> vel_reader;
    VArraySpan<float3> vel_span;
    if (has_host_particles) {
      const bke::AttributeAccessor src_attrs = pc->attributes();
      for (const std::string &name : requested) {
        if (name == "velocity" || name == "v") {
          vel_reader = src_attrs.lookup<float3>(
              src_attrs.contains(name) ? StringRef(name) :
                                         (name == "velocity" ? flip_names::attr_velocity_houdini :
                                                               flip_names::attr_velocity),
              bke::AttrDomain::Point);
          if (vel_reader) {
            vel_span = VArraySpan<float3>(vel_reader.varray);
            in_vel_ptr = reinterpret_cast<const cuda::FlipCudaVec3 *>(vel_span.data());
            want_gpu_vel = true;
            break;
          }
        }
      }
    }
    else if (use_res_pt && res_info->has_velocity) {
      for (const std::string &name : requested) {
        if (name == "velocity" || name == "v") {
          want_gpu_vel = true;
          scfg.transfer_velocity = true;
          break;
        }
      }
    }

    struct GpuExtraFloatReq {
      std::string dst_name;
      std::string res_name;
      bke::AttributeReader<float> reader;
      VArraySpan<float> span;
    };
    Vector<GpuExtraFloatReq> gpu_extra_reqs;
    Vector<cuda::FlipSurfaceCudaExtraFloatAttr> gpu_extra_descs;
    if (params.transfer_attributes && has_particles) {
      if (has_host_particles) {
        const bke::AttributeAccessor src_attrs = pc->attributes();
        for (const std::string &attr_name : requested) {
          if (attr_name.empty() || attr_name == "position" || attr_name == "velocity" ||
              attr_name == "v")
          {
            continue;
          }
          StringRef read_name = attr_name;
          if (!src_attrs.contains(read_name)) {
            if (attr_name == "radius" && src_attrs.contains(flip_names::attr_pscale_houdini)) {
              read_name = flip_names::attr_pscale_houdini;
            }
            else if (attr_name == "density" &&
                     src_attrs.contains(flip_names::attr_massdensity_houdini))
            {
              read_name = flip_names::attr_massdensity_houdini;
            }
            else {
              continue;
            }
          }
          const auto meta = src_attrs.lookup_meta_data(read_name);
          if (meta && meta->domain == bke::AttrDomain::Point &&
              meta->data_type == bke::AttrType::Float)
          {
            if (auto r = src_attrs.lookup<float>(read_name, bke::AttrDomain::Point)) {
              GpuExtraFloatReq req;
              req.dst_name = attr_name;
              req.reader = std::move(r);
              req.span = VArraySpan<float>(req.reader.varray);
              if (req.span.size() == pc->totpoint) {
                gpu_extra_reqs.append(std::move(req));
              }
            }
          }
        }
        for (const GpuExtraFloatReq &req : gpu_extra_reqs) {
          cuda::FlipSurfaceCudaExtraFloatAttr desc{};
          desc.resident_attr_name = nullptr;
          desc.host_src = req.span.data();
          gpu_extra_descs.append(desc);
        }
      }
      else if (use_res_pt && res_info.has_value()) {
        for (const std::string &attr_name : requested) {
          if (attr_name.empty() || attr_name == "position" || attr_name == "velocity" ||
              attr_name == "v")
          {
            continue;
          }
          const char *res_nm = nullptr;
          if ((attr_name == "radius" || attr_name == "pscale") && res_info->has_custom_radius) {
            res_nm = "radius";
          }
          else if (attr_name == "vorticity" && res_info->has_vorticity) {
            res_nm = "vorticity";
          }
          else if (attr_name == "viscosity" && res_info->has_viscosity) {
            res_nm = "viscosity";
          }
          else if ((attr_name == "density" || attr_name == "massdensity") && res_info->has_density)
          {
            res_nm = "density";
          }
          else if (attr_name == "age" && res_info->has_age_life) {
            res_nm = "age";
          }
          else if (attr_name == "life" && res_info->has_age_life) {
            res_nm = "life";
          }
          else if (attr_name == "droplet" && res_info->has_droplet) {
            res_nm = "droplet";
          }
          else if (attr_name == "divergence" && res_info->has_divergence) {
            res_nm = "divergence";
          }
          else if (attr_name == "underresolved" && res_info->has_underresolved) {
            res_nm = "underresolved";
          }
          else if (attr_name == "ballistic" && res_info->has_ballistic) {
            res_nm = "ballistic";
          }
          if (res_nm != nullptr) {
            GpuExtraFloatReq req;
            req.dst_name = attr_name;
            req.res_name = res_nm;
            gpu_extra_reqs.append(std::move(req));
          }
        }
        for (const GpuExtraFloatReq &req : gpu_extra_reqs) {
          cuda::FlipSurfaceCudaExtraFloatAttr desc{};
          desc.resident_attr_name = req.res_name.c_str();
          desc.host_src = nullptr;
          gpu_extra_descs.append(desc);
        }
      }
    }

    struct DirectMeshTarget {
      Mesh *mesh = nullptr;
      int32_t nv = 0;
      int32_t ne = 0;
      int32_t nq = 0;
      bke::SpanAttributeWriter<float3> vel_writer;
      std::string first_vel_name;
      const Vector<GpuExtraFloatReq> *extra_reqs = nullptr;
      Vector<bke::SpanAttributeWriter<float>> extra_writers;
    } target;
    target.extra_reqs = &gpu_extra_reqs;
    if (want_gpu_vel) {
      for (const std::string &attr_name : requested) {
        if (attr_name == "velocity" || attr_name == "v") {
          target.first_vel_name = attr_name;
          break;
        }
      }
    }
    cuda::FlipSurfaceCudaDirectBuffers direct_cb{};
    direct_cb.user_data = &target;
    direct_cb.extra_float_count = int32_t(gpu_extra_descs.size());
    direct_cb.extra_floats = gpu_extra_descs.is_empty() ? nullptr : gpu_extra_descs.data();
    direct_cb.allocate_extra_float = [](void *user,
                                        const int32_t attr_idx,
                                        const int32_t nv) -> float * {
      DirectMeshTarget *t = static_cast<DirectMeshTarget *>(user);
      if (t->mesh == nullptr || t->extra_reqs == nullptr || attr_idx < 0 ||
          attr_idx >= t->extra_reqs->size() || nv <= 0)
      {
        return nullptr;
      }
      if (t->extra_writers.size() < t->extra_reqs->size()) {
        t->extra_writers.resize(t->extra_reqs->size());
      }
      t->extra_writers[attr_idx] =
          t->mesh->attributes_for_write().lookup_or_add_for_write_span<float>(
              (*t->extra_reqs)[attr_idx].dst_name, bke::AttrDomain::Point);
      if (t->extra_writers[attr_idx]) {
        return t->extra_writers[attr_idx].span.data();
      }
      return nullptr;
    };
    direct_cb.allocate = [](void *user,
                            const int32_t nv,
                            const int32_t ne,
                            const int32_t nq,
                            const bool has_vel,
                            cuda::FlipCudaVec3 **r_verts,
                            cuda::FlipCudaInt2 **r_edges,
                            int32_t **r_corner_verts,
                            int32_t **r_corner_edges,
                            cuda::FlipCudaVec3 **r_vel) -> bool {
      DirectMeshTarget *t = static_cast<DirectMeshTarget *>(user);
      if (nv <= 0 || ne <= 0 || nq <= 0) {
        return false;
      }
      Mesh *m = BKE_mesh_new_nomain(nv, ne, nq, nq * 4);
      t->mesh = m;
      t->nv = nv;
      t->ne = ne;
      t->nq = nq;
      offset_indices::fill_constant_group_size(4, 0, m->face_offsets_for_write());
      m->tag_loose_edges_none();
      *r_verts = reinterpret_cast<cuda::FlipCudaVec3 *>(m->vert_positions_for_write().data());
      *r_edges = reinterpret_cast<cuda::FlipCudaInt2 *>(m->edges_for_write().data());
      *r_corner_verts = m->corner_verts_for_write().data();
      *r_corner_edges = m->corner_edges_for_write().data();
      *r_vel = nullptr;
      if (has_vel && !t->first_vel_name.empty()) {
        t->vel_writer = m->attributes_for_write().lookup_or_add_for_write_span<float3>(
            t->first_vel_name, bke::AttrDomain::Point);
        if (t->vel_writer) {
          *r_vel = reinterpret_cast<cuda::FlipCudaVec3 *>(t->vel_writer.span.data());
        }
      }
      return true;
    };

    cuda::FlipSurfaceCudaMeshOutput mesh_out;
    std::string cuda_err;
    if (cuda::flip_surface_cuda_build_mesh(
            scfg,
            has_host_particles ? reinterpret_cast<const cuda::FlipCudaVec3 *>(positions.data()) :
                                 nullptr,
            need_per_pt_rad ? radii.data() : nullptr,
            in_vel_ptr,
            has_host_particles ? size_t(pc->totpoint) : 0,
            has_gpu_col ? &col_io : nullptr,
            params.collision_offset,
            clip_bounds,
            {clip_min.x, clip_min.y, clip_min.z},
            {clip_max.x, clip_max.y, clip_max.z},
            params.gpu_surface_smooth,
            mesh_out,
            cuda_err,
            &direct_cb,
            nb_in.enabled ? &nb_in : nullptr,
            (use_res_pt || use_res_nb) ? params.resident_handle.get() : nullptr))
    {
      Mesh *out_mesh = target.mesh;
      if (out_mesh == nullptr || target.nv <= 0 || target.nq <= 0) {
        return true;
      }
      const int nv = target.nv;
      const int nq = target.nq;

      const bool prof_detail = (std::getenv("BLENDER_FLIP_PROFILE_DETAIL") != nullptr);
      const auto t_host0 = std::chrono::steady_clock::now();
      bke::mesh_smooth_set(*out_mesh, params.smooth_shading);

      if (params.transfer_attributes && has_particles) {
        bke::MutableAttributeAccessor dst_attrs = out_mesh->attributes_for_write();
        if (want_gpu_vel && target.vel_writer) {
          Vector<float3> vel_copy;
          bool copied_extra_vel = false;
          for (const std::string &attr_name : requested) {
            if ((attr_name == "velocity" || attr_name == "v") &&
                attr_name != target.first_vel_name)
            {
              if (!copied_extra_vel) {
                vel_copy.reinitialize(nv);
                std::memcpy(vel_copy.data(), target.vel_writer.span.data(), size_t(nv) * sizeof(float3));
                copied_extra_vel = true;
              }
              target.vel_writer.finish();
              auto w = dst_attrs.lookup_or_add_for_write_span<float3>(attr_name,
                                                                      bke::AttrDomain::Point);
              if (w) {
                std::memcpy(w.span.data(), vel_copy.data(), size_t(nv) * sizeof(float3));
                w.finish();
              }
            }
          }
          target.vel_writer.finish();
        }
        else if (target.vel_writer) {
          target.vel_writer.finish();
        }
        for (bke::SpanAttributeWriter<float> &ew : target.extra_writers) {
          if (ew) {
            ew.finish();
          }
        }
        auto handled_on_gpu = [&](const StringRef attr_name) -> bool {
          for (const GpuExtraFloatReq &r : gpu_extra_reqs) {
            if (r.dst_name == attr_name) {
              return true;
            }
          }
          return false;
        };

        /* Only build CPU KDTree if extra non-velocity, non-GPU-transferred attributes exist. */
        if (has_host_particles) {
          const bke::AttributeAccessor src_attrs = pc->attributes();
          bool need_cpu_extra = false;
          for (const std::string &attr_name : requested) {
            if (attr_name.empty() || attr_name == "position" || attr_name == "velocity" ||
                attr_name == "v" || handled_on_gpu(attr_name))
            {
              continue;
            }
            StringRef read_name = attr_name;
            if (!src_attrs.contains(read_name)) {
              if (attr_name == "radius" && src_attrs.contains(flip_names::attr_pscale_houdini)) {
                read_name = flip_names::attr_pscale_houdini;
              }
              else if (attr_name == "density" &&
                       src_attrs.contains(flip_names::attr_massdensity_houdini))
              {
                read_name = flip_names::attr_massdensity_houdini;
              }
              else {
                continue;
              }
            }
            const auto meta = src_attrs.lookup_meta_data(read_name);
            if (meta && meta->domain == bke::AttrDomain::Point) {
              need_cpu_extra = true;
              break;
            }
          }
          if (need_cpu_extra) {
            KDTree<float3> kdtree(positions);
            const float xfer_radius = std::max(1.0e-4f, params.transfer_radius_scale * dp);
            const int max_k = std::clamp(params.max_samples, 1, 64);
            const Span<float3> mesh_verts = out_mesh->vert_positions();
            for (const std::string &attr_name : requested) {
              if (attr_name.empty() || attr_name == "position" || attr_name == "velocity" ||
                  attr_name == "v" || handled_on_gpu(attr_name))
              {
                continue;
              }
              StringRef read_name = attr_name;
              if (!src_attrs.contains(read_name)) {
                if (attr_name == "radius" && src_attrs.contains(flip_names::attr_pscale_houdini)) {
                  read_name = flip_names::attr_pscale_houdini;
                }
                else if (attr_name == "density" &&
                         src_attrs.contains(flip_names::attr_massdensity_houdini))
                {
                  read_name = flip_names::attr_massdensity_houdini;
                }
                else {
                  continue;
                }
              }
              const auto meta = src_attrs.lookup_meta_data(read_name);
              if (!meta || meta->domain != bke::AttrDomain::Point) {
                continue;
              }
              if (meta->data_type == bke::AttrType::Float) {
                const auto r = src_attrs.lookup<float>(read_name, bke::AttrDomain::Point);
                auto w = dst_attrs.lookup_or_add_for_write_span<float>(attr_name,
                                                                       bke::AttrDomain::Point);
                if (r && w) {
                  transfer_attr_typed<float>(
                      r.varray, kdtree, mesh_verts, xfer_radius, max_k, false, nullptr, w.span);
                  w.finish();
                }
              }
              else if (meta->data_type == bke::AttrType::Float3) {
                const auto r = src_attrs.lookup<float3>(read_name, bke::AttrDomain::Point);
                auto w = dst_attrs.lookup_or_add_for_write_span<float3>(attr_name,
                                                                        bke::AttrDomain::Point);
                if (r && w) {
                  transfer_attr_typed<float3>(
                      r.varray, kdtree, mesh_verts, xfer_radius, max_k, false, nullptr, w.span);
                  w.finish();
                }
              }
            }
          }
        }
        else if (use_res_pt && params.resident_handle != nullptr) {
          struct ExtraAttrReq {
            std::string dst_name;
            std::string src_name;
            bool is_vec3 = false;
          };
          Vector<ExtraAttrReq> extra_reqs;
          for (const std::string &attr_name : requested) {
            if (attr_name.empty() || attr_name == "position" || attr_name == "velocity" ||
                attr_name == "v" || handled_on_gpu(attr_name))
            {
              continue;
            }
            if ((attr_name == "radius" || attr_name == "pscale") && !res_info->has_custom_radius) {
              /* Uniform constant particle radius: write directly without CPU KDTree! */
              dst_attrs.add_override(attr_name,
                                     bke::AttrDomain::Point,
                                     bke::AttrType::Float,
                                     bke::AttributeInitValue(uniform_rp));
              continue;
            }
            if (attr_name == "radius" || attr_name == "pscale") {
              extra_reqs.append({attr_name, "radius", false});
            }
            else if (attr_name == "vorticity" && res_info->has_vorticity) {
              extra_reqs.append({attr_name, "vorticity", false});
            }
            else if (attr_name == "viscosity" && res_info->has_viscosity) {
              extra_reqs.append({attr_name, "viscosity", false});
            }
            else if ((attr_name == "density" || attr_name == "massdensity") &&
                     res_info->has_density)
            {
              extra_reqs.append({attr_name, "density", false});
            }
            else if (attr_name == "age" && res_info->has_age_life) {
              extra_reqs.append({attr_name, "age", false});
            }
            else if (attr_name == "life" && res_info->has_age_life) {
              extra_reqs.append({attr_name, "life", false});
            }
            else if (attr_name == "droplet" && res_info->has_droplet) {
              extra_reqs.append({attr_name, "droplet", false});
            }
            else if (attr_name == "divergence" && res_info->has_divergence) {
              extra_reqs.append({attr_name, "divergence", false});
            }
            else if (attr_name == "underresolved" && res_info->has_underresolved) {
              extra_reqs.append({attr_name, "underresolved", false});
            }
            else if (attr_name == "ballistic" && res_info->has_ballistic) {
              extra_reqs.append({attr_name, "ballistic", false});
            }
            else if (attr_name == "rest" && res_info->has_rest) {
              extra_reqs.append({attr_name, "rest", true});
            }
            else if (attr_name == "rest2" && res_info->has_rest2) {
              extra_reqs.append({attr_name, "rest2", true});
            }
            else if ((attr_name == "apic_cx" || attr_name == "apic_cy" ||
                      attr_name == "apic_cz") &&
                     res_info->has_apic)
            {
              extra_reqs.append({attr_name, attr_name, true});
            }
          }
          if (!extra_reqs.is_empty()) {
            Vector<float3> mat_pos;
            std::string mat_err;
            if (flip_resident_fluid_materialize_point_attr_vec3(
                    *params.resident_handle, "position", mat_pos, mat_err) &&
                mat_pos.size() == pt_count)
            {
              KDTree<float3> kdtree(mat_pos.as_span());
              const float xfer_radius = std::max(1.0e-4f, params.transfer_radius_scale * dp);
              const int max_k = std::clamp(params.max_samples, 1, 64);
              const Span<float3> mesh_verts = out_mesh->vert_positions();
              for (const ExtraAttrReq &req : extra_reqs) {
                if (req.is_vec3) {
                  Vector<float3> vals;
                  if (flip_resident_fluid_materialize_point_attr_vec3(
                          *params.resident_handle, req.src_name.c_str(), vals, mat_err) &&
                      vals.size() == pt_count)
                  {
                    auto w = dst_attrs.lookup_or_add_for_write_span<float3>(
                        req.dst_name, bke::AttrDomain::Point);
                    if (w) {
                      transfer_attr_typed<float3>(VArray<float3>::from_span(vals.as_span()),
                                                  kdtree,
                                                  mesh_verts,
                                                  xfer_radius,
                                                  max_k,
                                                  false,
                                                  nullptr,
                                                  w.span);
                      w.finish();
                    }
                  }
                }
                else {
                  Vector<float> vals;
                  if (flip_resident_fluid_materialize_point_attr_float(
                          *params.resident_handle, req.src_name.c_str(), vals, mat_err) &&
                      vals.size() == pt_count)
                  {
                    auto w = dst_attrs.lookup_or_add_for_write_span<float>(
                        req.dst_name, bke::AttrDomain::Point);
                    if (w) {
                      transfer_attr_typed<float>(VArray<float>::from_span(vals.as_span()),
                                                 kdtree,
                                                 mesh_verts,
                                                 xfer_radius,
                                                 max_k,
                                                 false,
                                                 nullptr,
                                                 w.span);
                      w.finish();
                    }
                  }
                }
              }
            }
          }
        }
      }

      if (prof_detail) {
        const double host_post_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_host0)
                .count();
        std::fprintf(stderr,
                     "[FLIP SURF HOST] nv=%d ne=%d nq=%d cuda=%.2f host_post=%.2f\n",
                     nv,
                     target.ne,
                     nq,
                     mesh_out.gpu_ms,
                     host_post_ms);
      }

      r_surface_output.replace_mesh(out_mesh);
      return true;
    }
  }
#endif

  /* Lazily materialize resident fluid snapshot ONLY when executing CPU OpenVDB path
   * (filtering / VDB output / adaptivity > 0 / custom domain / CPU fallback). */
  struct MatGuard {
    PointCloud *pc = nullptr;
    Volume *vol = nullptr;
    ~MatGuard()
    {
      if (pc != nullptr) {
        BKE_id_free(nullptr, pc);
      }
      if (vol != nullptr) {
        BKE_id_free(nullptr, vol);
      }
    }
  } mat_guard;

  if ((pc == nullptr || pc->totpoint <= 0) && has_resident_pt &&
      params.resident_handle != nullptr)
  {
    FlipParticleData mat_pd;
    std::string mat_err;
    if (flip_resident_fluid_materialize_particles(*params.resident_handle, false, mat_pd, mat_err) &&
        !mat_pd.positions.is_empty())
    {
      const int n = int(mat_pd.positions.size());
      PointCloud *mpc = BKE_pointcloud_new_nomain(PointCloudType::Points, n);
      mpc->positions_for_write().copy_from(mat_pd.positions.as_span());
      mpc->tag_positions_changed();
      bke::MutableAttributeAccessor dst = mpc->attributes_for_write();
      auto write_v3 = [&](const StringRef nm, const Span<float3> vals) {
        if (vals.size() == n) {
          if (auto w = dst.lookup_or_add_for_write_span<float3>(nm, bke::AttrDomain::Point)) {
            w.span.copy_from(vals);
            w.finish();
          }
        }
      };
      auto write_f = [&](const StringRef nm, const Span<float> vals) {
        if (vals.size() == n) {
          if (auto w = dst.lookup_or_add_for_write_span<float>(nm, bke::AttrDomain::Point)) {
            w.span.copy_from(vals);
            w.finish();
          }
        }
      };
      write_v3(flip_names::attr_velocity, mat_pd.velocities.as_span());
      if (mat_pd.radii.size() == n) {
        write_f(flip_names::attr_radius, mat_pd.radii.as_span());
      }
      else if (res_info->max_particle_radius > 1.0e-6f) {
        dst.add<float>(
            flip_names::attr_radius,
            bke::AttrDomain::Point,
            bke::AttributeInitValue(res_info->max_particle_radius));
      }
      write_f(flip_names::attr_vorticity, mat_pd.vorticities.as_span());
      write_f(flip_names::attr_viscosity, mat_pd.viscosities.as_span());
      write_f(flip_names::attr_density, mat_pd.densities.as_span());
      write_f(flip_names::attr_droplet, mat_pd.droplets.as_span());
      write_f(flip_names::attr_age, mat_pd.ages.as_span());
      write_f(flip_names::attr_life, mat_pd.lives.as_span());
      write_v3(flip_names::attr_rest, mat_pd.rest.as_span());
      write_v3(flip_names::attr_rest2, mat_pd.rest2.as_span());
      mat_guard.pc = mpc;
      pc = mpc;
    }
  }
  if (in_vol == nullptr && res_info.has_value() && params.resident_handle != nullptr &&
      ((params.union_narrow_band_surface && res_info->has_nb_surface) ||
       (params.transfer_attributes && res_info->has_nb_velocity)))
  {
    Volume *mvol = BKE_id_new_nomain<Volume>("FLIP Surface Materialized Volume");
    std::string vol_err;
    if (flip_resident_fluid_materialize_volume(*params.resident_handle,
                                               mvol,
                                               params.union_narrow_band_surface &&
                                                   res_info->has_nb_surface,
                                               params.transfer_attributes && res_info->has_nb_velocity,
                                               false,
                                               vol_err) &&
        BKE_volume_num_grids(mvol) > 0)
    {
      mat_guard.vol = mvol;
      in_vol = mvol;
    }
    else {
      BKE_id_free(nullptr, mvol);
    }
  }

  openvdb::math::Transform::Ptr mesh_xform = openvdb::math::Transform::createLinearTransform(
      double(dx_m));

  Span<float3> positions;
  Vector<float> radii;
  std::unique_ptr<KDTree<float3>> kdtree;

  openvdb::FloatGrid::Ptr mesh_sdf;

  /* Step 1: Particle SDF reconstruction. */
  if (pc != nullptr && pc->totpoint > 0) {
    positions = pc->positions();
    radii.resize(pc->totpoint);
    const bke::AttributeAccessor attrs = pc->attributes();
    const auto rad_reader =
        attrs.lookup<float>(flip_names::attr_radius, bke::AttrDomain::Point) ?
            attrs.lookup<float>(flip_names::attr_radius, bke::AttrDomain::Point) :
            attrs.lookup<float>(flip_names::attr_pscale_houdini, bke::AttrDomain::Point);
    const auto drop_reader = attrs.lookup<float>(flip_names::attr_droplet, bke::AttrDomain::Point);

    const float min_r_vox = (params.method == FlipSurfaceMethod::Spherical) ?
                                (std::max(0.5f, params.min_voxel_radius) * dx_m) :
                                (0.75f * dx_m);
    const float drop_scale = std::clamp(params.droplet_scale, 0.1f, 2.0f);

    threading::parallel_for(IndexRange(pc->totpoint), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        float r = (rad_reader && rad_reader.varray[i] > 1.0e-6f) ? rad_reader.varray[i] :
                                                                   default_rp;
        if (drop_reader && drop_reader.varray[i] > 0.5f) {
          r *= drop_scale;
        }
        radii[i] = std::max(r, min_r_vox);
      }
    });

    const float bg = half_band * dx_m;
    const float R = std::max(1.0f, params.influence_radius) * dp;
    const float surf_dist = std::clamp(params.surface_distance, 0.25f, 4.0f);
    /* Calibrate Zhu-Bridson kernel centroid offset at a flat liquid boundary:
     * |x - x_bar(0)| = (35/128) * R for W(r) = (1 - (r/R)^2)^3. */
    const float zb_scale = std::max(
        1.0f,
        (35.0f / 128.0f) * std::max(1.0f, params.influence_radius) /
            std::max(0.5f * params.radius_scale, 0.1f));

    bool gpu_sdf_built = false;
#ifdef WITH_FLIP_CUDA
    if (params.use_gpu && cuda::flip_solver_cuda_is_available()) {
      cuda::FlipSurfaceCudaParams scfg{};
      scfg.dx = dx_m;
      scfg.particle_radius = default_rp;
      scfg.radius_scale = params.radius_scale;
      scfg.influence_radius_world = R;
      scfg.zb_r_scale = surf_dist * zb_scale;
      scfg.half_band_voxels = half_band;
      scfg.half_band_world = bg;
      scfg.method = (params.method == FlipSurfaceMethod::AveragePosition) ? 1 : 0;
      scfg.use_pscale = true;

      cuda::FlipSurfaceCudaOutput cuda_out;
      std::string cuda_err;
      if (cuda::flip_surface_cuda_build_sdf(
              scfg,
              reinterpret_cast<const cuda::FlipCudaVec3 *>(positions.data()),
              radii.data(),
              size_t(pc->totpoint),
              cuda_out,
              cuda_err))
      {
        mesh_sdf = openvdb::FloatGrid::create(bg);
        mesh_sdf->setTransform(mesh_xform->copy());
        mesh_sdf->setGridClass(openvdb::GRID_LEVEL_SET);

        using LeafT = openvdb::FloatTree::LeafNodeType;
        const size_t num_active = cuda_out.tile_coords.size();
        Array<LeafT *> leaves(int64_t(num_active), nullptr);
        threading::parallel_for(IndexRange(int64_t(num_active)), 32, [&](const IndexRange range) {
          for (const int64_t i : range) {
            const cuda::FlipCudaInt3 tc = cuda_out.tile_coords[size_t(i)];
            std::unique_ptr<LeafT> leaf = std::make_unique<LeafT>(
                openvdb::Coord(tc.x << 3, tc.y << 3, tc.z << 3), bg);
            std::memcpy(leaf->buffer().data(),
                        &cuda_out.phi_tiles[size_t(i) * 512],
                        512 * sizeof(float));
            auto &mask = leaf->getValueMask();
            for (int w = 0; w < 8; ++w) {
              mask.template getWord<uint64_t>(w) = cuda_out.active_masks[size_t(i) * 8 + size_t(w)];
            }
            leaves[i] = leaf.release();
          }
        });

        openvdb::FloatTree &tree = mesh_sdf->tree();
        for (const cuda::FlipCudaInt3 &tc : cuda_out.interior_tile_coords) {
          tree.addTile(0, openvdb::Coord(tc.x << 3, tc.y << 3, tc.z << 3), -bg, false);
        }
        for (LeafT *leaf : leaves) {
          if (leaf != nullptr) {
            tree.addLeaf(leaf);
          }
        }
        if (num_active > 0 || !cuda_out.interior_tile_coords.empty()) {
          openvdb::tools::signedFloodFill(tree);
          if (params.method == FlipSurfaceMethod::AveragePosition) {
            /* Zhu-Bridson averaged SDF does not have unit gradient everywhere; normalize the narrow
             * band before LevelSetFilter / CSG so Filtering matches CPU (`T03`/`T12`) exactly. */
            mesh_sdf = openvdb::tools::levelSetRebuild(*mesh_sdf, 0.0f, half_band, half_band);
            mesh_sdf->setGridClass(openvdb::GRID_LEVEL_SET);
          }
        }
        gpu_sdf_built = true;
      }
    }
#endif

    if (!gpu_sdf_built) {
      /* CPU fallback: spherical narrow-band level set + optional Zhu-Bridson Average Position. */
      mesh_sdf = openvdb::FloatGrid::create(bg);
      mesh_sdf->setTransform(mesh_xform->copy());
      mesh_sdf->setGridClass(openvdb::GRID_LEVEL_SET);

      const float seed_min_r =
          (params.method == FlipSurfaceMethod::AveragePosition) ? (0.85f * dp) : 0.0f;
      FlipVdbParticleList plist(positions, radii.as_span(), seed_min_r);
      openvdb::tools::ParticlesToLevelSet<openvdb::FloatGrid> raster(*mesh_sdf);
      raster.setRmin(0.25f);
      raster.setRmax(1000.0f);
      raster.rasterizeSpheres(plist);
      raster.finalize(true);

      if (params.method == FlipSurfaceMethod::AveragePosition) {
        kdtree = std::make_unique<KDTree<float3>>(positions);
        const float inv_R_sq = 1.0f / std::max(1.0e-12f, R * R);

        /* Evaluate Zhu-Bridson weighted average position across active narrow-band leaf voxels. */
        openvdb::tree::LeafManager<openvdb::FloatTree> leaf_mgr(mesh_sdf->tree());
        tbb::parallel_for(
            leaf_mgr.leafRange(), [&](const openvdb::tree::LeafManager<openvdb::FloatTree>::LeafRange
                                          &leaf_range) {
              for (auto leaf_it = leaf_range.begin(); leaf_it; ++leaf_it) {
                for (auto vox_it = leaf_it->beginValueOn(); vox_it; ++vox_it) {
                  const openvdb::Vec3d w = mesh_xform->indexToWorld(vox_it.getCoord());
                  const float3 x(float(w.x()), float(w.y()), float(w.z()));

                  float sum_w = 0.0f;
                  float3 sum_pos(0.0f);
                  float sum_r = 0.0f;
                  float min_sphere = bg;

                  kdtree->foreach_in_radius(x, R, [&](const int idx, const float dist_sq) {
                    const float u = 1.0f - dist_sq * inv_R_sq;
                    if (u <= 0.0f) {
                      return;
                    }
                    const float w_k = u * u * u;
                    sum_w += w_k;
                    sum_pos += positions[idx] * w_k;
                    sum_r += radii[idx] * w_k;
                    const float d = std::sqrt(dist_sq) - radii[idx];
                    if (d < min_sphere) {
                      min_sphere = d;
                    }
                  });

                  if (sum_w > 1.0e-6f) {
                    const float inv_w = 1.0f / sum_w;
                    const float3 x_bar = sum_pos * inv_w;
                    const float r_bar = sum_r * inv_w;
                    const float phi_avg = math::length(x - x_bar) - surf_dist * (r_bar * zb_scale);
                    /* Smooth blend to single-sphere distance for isolated droplets. */
                    const float alpha = std::clamp(sum_w, 0.0f, 1.0f);
                    const float phi = (1.0f - alpha) * min_sphere + alpha * phi_avg;
                    vox_it.setValue(std::clamp(phi, -bg, bg));
                  }
                }
              }
            });

        mesh_sdf = openvdb::tools::levelSetRebuild(*mesh_sdf, 0.0f, half_band, half_band);
        mesh_sdf->setGridClass(openvdb::GRID_LEVEL_SET);
      }
    }
  }

  /* Step 2: Compressed Narrow-Band `surface` VDB union (`dosurfunion`). */
  bke::VolumeTreeAccessToken in_vol_tok;
  openvdb::Vec3SGrid::ConstPtr in_vel_grid = find_exact_vec3_grid(
      in_vol, flip_names::grid_vel, in_vol_tok);

  if (params.union_narrow_band_surface && in_vol != nullptr) {
    if (openvdb::FloatGrid::ConstPtr nb_surf = find_exact_float_grid(
            in_vol, flip_names::grid_surface, in_vol_tok))
    {
      openvdb::FloatGrid::Ptr aligned_nb = resample_float_grid_to_transform(
          *nb_surf, mesh_xform, false, half_band);
      if (aligned_nb) {
        /* Erode interior NB SDF BEFORE domain box clipping so closed container walls never
         * suffer an artificial inward wall step/crease when unioned with particles. */
        if (mesh_sdf) {
          const float erosion_offset =
              ((params.surface_erosion > 1.0e-5f) ? (params.surface_erosion * dx_sim) : 0.0f) +
              (params.preserve_bubbles ? (0.5f * dx_sim) : 0.0f);
          if (erosion_offset > 1.0e-5f) {
            safe_offset_levelset(*aligned_nb, erosion_offset);
          }
        }

        /* Clip Narrow-Band interior SDF to container domain so closed-wall halo extensions stay
         * strictly inside the container walls. */
        if (!params.implicit_box_domain && domain_volume != nullptr) {
          bke::VolumeTreeAccessToken dom_tok;
          if (openvdb::FloatGrid::ConstPtr dom = find_exact_float_grid(
                  domain_volume, flip_names::grid_domain, dom_tok))
          {
            openvdb::FloatGrid::Ptr aligned_dom = resample_float_grid_to_transform(
                *dom, mesh_xform, false, half_band);
            if (aligned_dom) {
              openvdb::tools::csgIntersection(*aligned_nb, *aligned_dom);
            }
          }
        }
        else if (params.domain_max.x > params.domain_min.x &&
                 params.domain_max.y > params.domain_min.y &&
                 params.domain_max.z > params.domain_min.z)
        {
          openvdb::FloatGrid::Ptr dom_box = create_box_levelset_vdb(
              params.domain_min, params.domain_max, dx_m, half_band);
          if (dom_box) {
            openvdb::tools::csgIntersection(*aligned_nb, *dom_box);
          }
        }

        if (!mesh_sdf) {
          mesh_sdf = std::move(aligned_nb);
        }
        else {
          openvdb::tools::csgUnion(*mesh_sdf, *aligned_nb);
        }
      }
    }
  }

  if (!mesh_sdf || mesh_sdf->activeVoxelCount() == 0) {
    return true;
  }

  /* Step 3: OpenVDB Level-Set Filtering (Dilate -> Mean Curvature -> Erode -> Mean Smooth). */
  if (params.enable_filtering) {
    if (params.dilate > 1.0e-5f) {
      safe_offset_levelset(*mesh_sdf, -params.dilate * dx_m);
    }
    if (params.mean_curvature_iterations > 0) {
      openvdb::tools::LevelSetFilter<openvdb::FloatGrid> filter(*mesh_sdf);
      const int iters = std::clamp(params.mean_curvature_iterations, 0, 32);
      for (int i = 0; i < iters; ++i) {
        filter.meanCurvature();
      }
    }
    if (params.erode > 1.0e-5f) {
      safe_offset_levelset(*mesh_sdf, params.erode * dx_m);
    }
    if (params.final_smooth_iterations > 0) {
      openvdb::tools::LevelSetFilter<openvdb::FloatGrid> filter(*mesh_sdf);
      const int iters = std::clamp(params.final_smooth_iterations, 0, 32);
      for (int i = 0; i < iters; ++i) {
        filter.mean(1);
      }
    }
  }

  /* Step 4: Collision CSG Subtraction & Region Clipping. */
  if (params.subtract_collisions && collision_volume != nullptr) {
    bke::VolumeTreeAccessToken col_tok;
    if (openvdb::FloatGrid::ConstPtr col = find_exact_float_grid(
            collision_volume, flip_names::grid_collision, col_tok))
    {
      openvdb::FloatGrid::Ptr aligned_col = resample_float_grid_to_transform(
          *col, mesh_xform, false, half_band);
      if (aligned_col) {
        if (std::abs(params.collision_offset) > 1.0e-6f) {
          /* Positive collision_offset expands the subtracted solid slightly to avoid Z-fighting.
           */
          safe_offset_levelset(*aligned_col, -params.collision_offset);
        }
        openvdb::tools::csgDifference(*mesh_sdf, *aligned_col);
      }
    }
  }

  if (params.clip_to_domain) {
    if (!params.implicit_box_domain && domain_volume != nullptr) {
      bke::VolumeTreeAccessToken dom_tok;
      if (openvdb::FloatGrid::ConstPtr dom = find_exact_float_grid(
              domain_volume, flip_names::grid_domain, dom_tok))
      {
        openvdb::FloatGrid::Ptr aligned_dom = resample_float_grid_to_transform(
            *dom, mesh_xform, false, half_band);
        if (aligned_dom) {
          openvdb::tools::csgIntersection(*mesh_sdf, *aligned_dom);
        }
      }
    }
    else if (params.domain_max.x > params.domain_min.x &&
             params.domain_max.y > params.domain_min.y &&
             params.domain_max.z > params.domain_min.z)
    {
      const openvdb::CoordBBox mbbox = mesh_sdf->evalActiveVoxelBoundingBox();
      if (!mbbox.empty()) {
        openvdb::FloatGrid::Ptr box_sdf = create_box_levelset_vdb(
            params.domain_min, params.domain_max, dx_m, half_band);
        if (box_sdf) {
          openvdb::tools::csgIntersection(*mesh_sdf, *box_sdf);
        }
      }
    }
  }

  if (params.clip_to_bbox && params.bbox_max.x > params.bbox_min.x &&
      params.bbox_max.y > params.bbox_min.y && params.bbox_max.z > params.bbox_min.z)
  {
    openvdb::FloatGrid::Ptr clip_sdf = create_box_levelset_vdb(
        params.bbox_min, params.bbox_max, dx_m, half_band);
    if (clip_sdf) {
      openvdb::tools::csgIntersection(*mesh_sdf, *clip_sdf);
    }
  }

  /* Step 5: Volume Output and/or Adaptive Polygonization + `elendt` Attribute Transfer. */
  const bool want_mesh = (params.output_mode == FlipSurfaceOutputMode::SurfaceMesh ||
                          params.output_mode == FlipSurfaceOutputMode::MeshAndVDB);
  const bool want_vdb = (params.output_mode == FlipSurfaceOutputMode::SurfaceVDB ||
                         params.output_mode == FlipSurfaceOutputMode::MeshAndVDB);

  if (want_mesh) {
    Mesh *out_mesh = bke::volume_grid_to_mesh(
        *mesh_sdf, params.iso_value, std::clamp(params.adaptivity, 0.0f, 1.0f));
    if (out_mesh != nullptr && out_mesh->verts_num > 0) {
      bke::mesh_smooth_set(*out_mesh, params.smooth_shading);
      if (params.transfer_attributes && pc != nullptr && pc->totpoint > 0) {
        if (!kdtree) {
          kdtree = std::make_unique<KDTree<float3>>(positions);
        }
        const Vector<std::string> requested = split_attribute_names(params.attribute_names);
        const float xfer_radius = std::max(1.0e-4f, params.transfer_radius_scale * dp);
        const int max_k = std::clamp(params.max_samples, 1, 64);
        const bke::AttributeAccessor src_attrs = pc->attributes();
        bke::MutableAttributeAccessor dst_attrs = out_mesh->attributes_for_write();
        const Span<float3> mesh_verts = out_mesh->vert_positions();

        for (const std::string &attr_name : requested) {
          if (attr_name == "position" || attr_name.empty()) {
            continue;
          }
          /* Support Houdini alias fallback on read while writing canonical requested name. */
          StringRef read_name = attr_name;
          if (!src_attrs.contains(read_name)) {
            if (attr_name == "velocity" && src_attrs.contains(flip_names::attr_velocity_houdini)) {
              read_name = flip_names::attr_velocity_houdini;
            }
            else if (attr_name == "v" && src_attrs.contains(flip_names::attr_velocity)) {
              read_name = flip_names::attr_velocity;
            }
            else if (attr_name == "radius" &&
                     src_attrs.contains(flip_names::attr_pscale_houdini))
            {
              read_name = flip_names::attr_pscale_houdini;
            }
            else if (attr_name == "density" &&
                     src_attrs.contains(flip_names::attr_massdensity_houdini))
            {
              read_name = flip_names::attr_massdensity_houdini;
            }
            else {
              continue;
            }
          }

          const std::optional<bke::AttributeMetaData> meta = src_attrs.lookup_meta_data(read_name);
          if (!meta || meta->domain != bke::AttrDomain::Point) {
            continue;
          }

          const bool is_vel = (attr_name == "velocity" || attr_name == "v");
          switch (meta->data_type) {
            case bke::AttrType::Float: {
              const auto r = src_attrs.lookup<float>(read_name, bke::AttrDomain::Point);
              auto w = dst_attrs.lookup_or_add_for_write_span<float>(attr_name,
                                                                     bke::AttrDomain::Point);
              if (r && w) {
                transfer_attr_typed<float>(r.varray,
                                           *kdtree,
                                           mesh_verts,
                                           xfer_radius,
                                           max_k,
                                           false,
                                           nullptr,
                                           w.span);
                w.finish();
              }
              break;
            }
            case bke::AttrType::Float3: {
              const auto r = src_attrs.lookup<float3>(read_name, bke::AttrDomain::Point);
              auto w = dst_attrs.lookup_or_add_for_write_span<float3>(attr_name,
                                                                      bke::AttrDomain::Point);
              if (r && w) {
                transfer_attr_typed<float3>(r.varray,
                                            *kdtree,
                                            mesh_verts,
                                            xfer_radius,
                                            max_k,
                                            is_vel,
                                            in_vel_grid.get(),
                                            w.span);
                w.finish();
              }
              break;
            }
            case bke::AttrType::Float2: {
              const auto r = src_attrs.lookup<float2>(read_name, bke::AttrDomain::Point);
              auto w = dst_attrs.lookup_or_add_for_write_span<float2>(attr_name,
                                                                      bke::AttrDomain::Point);
              if (r && w) {
                transfer_attr_typed<float2>(r.varray,
                                            *kdtree,
                                            mesh_verts,
                                            xfer_radius,
                                            max_k,
                                            false,
                                            nullptr,
                                            w.span);
                w.finish();
              }
              break;
            }
            case bke::AttrType::Int32: {
              const auto r = src_attrs.lookup<int>(read_name, bke::AttrDomain::Point);
              auto w = dst_attrs.lookup_or_add_for_write_span<int>(attr_name,
                                                                   bke::AttrDomain::Point);
              if (r && w) {
                transfer_attr_typed<int>(r.varray,
                                         *kdtree,
                                         mesh_verts,
                                         xfer_radius,
                                         max_k,
                                         false,
                                         nullptr,
                                         w.span);
                w.finish();
              }
              break;
            }
            case bke::AttrType::Bool: {
              const auto r = src_attrs.lookup<bool>(read_name, bke::AttrDomain::Point);
              auto w = dst_attrs.lookup_or_add_for_write_span<bool>(attr_name,
                                                                    bke::AttrDomain::Point);
              if (r && w) {
                transfer_attr_typed<bool>(r.varray,
                                          *kdtree,
                                          mesh_verts,
                                          xfer_radius,
                                          max_k,
                                          false,
                                          nullptr,
                                          w.span);
                w.finish();
              }
              break;
            }
            default:
              break;
          }
        }
      }
      r_surface_output.replace_mesh(out_mesh);
    }
    else if (out_mesh != nullptr) {
      BKE_id_free(nullptr, out_mesh);
    }
  }

  if (want_vdb) {
    Volume *out_vol = ensure_volume_for_write(r_surface_output, "Particle Fluid Surface Volume");
    mesh_sdf->setGridClass(openvdb::GRID_LEVEL_SET);
    replace_volume_grid_vdb(*out_vol, flip_names::grid_surface, std::move(mesh_sdf));
    if (in_vel_grid) {
      replace_volume_grid_vdb(*out_vol, flip_names::grid_vel, in_vel_grid->deepCopy());
    }
  }

  return true;
#endif
}

bool flip_combine_force_volumes(const Span<const Volume *> src_volumes,
                                const Span<float> strengths,
                                Volume &dst_volume)
{
#ifdef WITH_OPENVDB
  if (src_volumes.is_empty() || src_volumes.size() != strengths.size()) {
    return false;
  }
  openvdb::Vec3SGrid::Ptr out_grid;
  for (int i = 0; i < src_volumes.size(); ++i) {
    const Volume *vol = src_volumes[i];
    const float s = strengths[i];
    if (vol == nullptr || s == 0.0f) {
      continue;
    }
    bke::VolumeTreeAccessToken tok;
    openvdb::Vec3SGrid::ConstPtr g = find_exact_vec3_grid(vol, flip_names::grid_force, tok);
    if (!g) {
      g = find_exact_vec3_grid(vol, flip_names::grid_vel, tok);
    }
    if (!g) {
      continue;
    }
    if (!out_grid) {
      out_grid = g->deepCopy();
      if (s != 1.0f) {
        for (auto it = out_grid->beginValueOn(); it; ++it) {
          it.setValue(*it * s);
        }
        out_grid->tree().root().setBackground(g->background() * s, true);
      }
    }
    else {
      openvdb::Vec3SGrid::Ptr add_grid;
      if (out_grid->transform() == g->transform()) {
        add_grid = g->deepCopy();
      }
      else {
        add_grid = openvdb::Vec3SGrid::create(g->background());
        add_grid->setTransform(out_grid->transform().copy());
        openvdb::tools::resampleToMatch<openvdb::tools::BoxSampler>(*g, *add_grid);
      }
      if (s != 1.0f) {
        const openvdb::Vec3s bg = add_grid->background();
        for (auto it = add_grid->beginValueOn(); it; ++it) {
          it.setValue(*it * s);
        }
        add_grid->tree().root().setBackground(bg * s, true);
      }
      openvdb::tools::compSum(*out_grid, *add_grid);
    }
  }
  if (!out_grid || out_grid->activeVoxelCount() == 0) {
    return false;
  }
  replace_volume_grid_vdb(dst_volume, flip_names::grid_force, std::move(out_grid));
  return true;
#else
  UNUSED_VARS(src_volumes, strengths, dst_volume);
  return false;
#endif
}

/** \} */

}  // namespace blender::geometry
