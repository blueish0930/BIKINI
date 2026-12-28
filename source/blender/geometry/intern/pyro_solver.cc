/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Shared 8x8x8 Block-Sparse Pyro3D Solver (OpenVDB 13.0 bridge, Mesh/PointCloud/Volume
 * sourcing, BVH collision SDF, CUDA dispatch, and TBB CPU MG-PCG fallback).
 */

#include "GEO_pyro_bricks.hh"
#include "GEO_pyro_solver.hh"
#include "pyro_cuda.hh"
#include "pyro_sparse_grid.hh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#include "BKE_attribute.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"
#include "BKE_volume.hh"
#include "BKE_volume_grid.hh"
#include "BKE_volume_openvdb.hh"

#include "BLI_index_range.hh"
#include "BLI_kdopbvh.hh"
#include "BLI_map.hh"
#include "BLI_math_base.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"
#include "DNA_volume_types.h"

#ifdef WITH_OPENVDB
#  include <openvdb/openvdb.h>
#  include <openvdb/tools/Interpolation.h>
#  include <openvdb/tools/Prune.h>
#endif

namespace blender::geometry {

namespace {

static uint32_t next_power_of_two_u32(uint32_t v)
{
  if (v <= 1u) {
    return 1u;
  }
  v--;
  v |= v >> 1u;
  v |= v >> 2u;
  v |= v >> 4u;
  v |= v >> 8u;
  v |= v >> 16u;
  return v + 1u;
}

static uint64_t hash_bytes_fnv(uint64_t h, const void *data, const size_t len)
{
  const uint8_t *b = static_cast<const uint8_t *>(data);
  for (size_t i = 0; i < len; ++i) {
    h = (h ^ uint64_t(b[i])) * 1099511628211ULL;
  }
  return h;
}

static int find_tile_in_table(const uint32_t hash_mask,
                              const Span<uint64_t> hash_keys,
                              const Span<int32_t> hash_tile_ids,
                              const uint64_t key)
{
  if (hash_keys.is_empty()) {
    return -1;
  }
  uint32_t slot = uint32_t(pyro_hash_tile_key(key)) & hash_mask;
  for (uint32_t probe = 0; probe <= hash_mask; ++probe) {
    const uint64_t k = hash_keys[slot];
    if (k == key) {
      return hash_tile_ids[slot];
    }
    if (k == PYRO_EMPTY_TILE_KEY) {
      return -1;
    }
    slot = (slot + 1u) & hash_mask;
  }
  return -1;
}

template<typename T>
static void copy_preserved_tiles(const Span<T> old_data,
                                 const MutableSpan<T> new_data,
                                 const Span<int32_t> new_to_old_tile)
{
  if (old_data.is_empty() || new_data.is_empty()) {
    return;
  }
  threading::parallel_for(IndexRange(new_to_old_tile.size()), 16, [&](const IndexRange range) {
    for (const int64_t new_tid : range) {
      const int32_t old_tid = new_to_old_tile[new_tid];
      if (old_tid < 0) {
        continue;
      }
      const int64_t src_off = int64_t(old_tid) << 9;
      const int64_t dst_off = int64_t(new_tid) << 9;
      std::memcpy(
          new_data.data() + dst_off, old_data.data() + src_off, sizeof(T) * PYRO_TILE_VOXELS);
    }
  });
}

#ifdef WITH_OPENVDB
static openvdb::math::Transform::Ptr make_pyro_vdb_transform(const PyroSparseMacGrid &grid)
{
  openvdb::math::Transform::Ptr xform = openvdb::math::Transform::createLinearTransform(
      double(grid.dx));
  const openvdb::Vec3d offset(double(grid.origin.x) + 0.5 * double(grid.dx),
                              double(grid.origin.y) + 0.5 * double(grid.dx),
                              double(grid.origin.z) + 0.5 * double(grid.dx));
  xform->postTranslate(offset);
  return xform;
}

static bool vdb_transform_matches_grid(const openvdb::math::Transform &vdb_xform,
                                       const PyroSparseMacGrid &grid)
{
  if (!vdb_xform.isLinear()) {
    return false;
  }
  const openvdb::Vec3d vs = vdb_xform.voxelSize();
  const double eps = 1.0e-5 * std::max(double(grid.dx), 1.0);
  if (std::abs(vs.x() - double(grid.dx)) > eps || std::abs(vs.y() - double(grid.dx)) > eps ||
      std::abs(vs.z() - double(grid.dx)) > eps)
  {
    return false;
  }
  const openvdb::Vec3d w0 = vdb_xform.indexToWorld(openvdb::Vec3d(0.0, 0.0, 0.0));
  const openvdb::Vec3d expected_w0(double(grid.origin.x) + 0.5 * double(grid.dx),
                                   double(grid.origin.y) + 0.5 * double(grid.dx),
                                   double(grid.origin.z) + 0.5 * double(grid.dx));
  return (w0 - expected_w0).length() <= 1.0e-4 * double(grid.dx);
}

static void replace_or_add_vdb_grid(Volume &volume,
                                    const StringRef grid_name,
                                    openvdb::GridBase::Ptr vdb_grid)
{
  if (const bke::VolumeGridData *existing = BKE_volume_grid_find(&volume, grid_name)) {
    BKE_volume_grid_remove(&volume, existing);
  }
  BKE_volume_grid_add_vdb(volume, grid_name, std::move(vdb_grid));
}

static void replace_or_add_lazy_grid(Volume &volume,
                                     const StringRef grid_name,
                                     bke::GVolumeGrid grid)
{
  if (const bke::VolumeGridData *existing = BKE_volume_grid_find(&volume, grid_name)) {
    BKE_volume_grid_remove(&volume, existing);
  }
  const bke::VolumeGridData *gd = grid.release();
  BKE_volume_grid_add(&volume, *gd);
}
#endif

}  // namespace

/* -------------------------------------------------------------------- */
/* PyroSparseMacGrid Implementation                                     */
/* -------------------------------------------------------------------- */

void PyroSparseMacGrid::configure_transform(const float voxel_size,
                                            const float3 &bounds_min,
                                            const float3 &bounds_max,
                                            const uint8_t closed_mask,
                                            const bool clip_domain)
{
  this->dx = std::max(voxel_size, 1.0e-5f);
  this->inv_dx = 1.0f / this->dx;
  this->origin = bounds_min;
  this->domain_min = bounds_min;
  this->domain_max = bounds_max;
  this->domain_min_cell = int3(0, 0, 0);
  this->domain_max_cell = int3(
      std::max(1, int(std::ceil((bounds_max.x - bounds_min.x) * this->inv_dx))),
      std::max(1, int(std::ceil((bounds_max.y - bounds_min.y) * this->inv_dx))),
      std::max(1, int(std::ceil((bounds_max.z - bounds_min.z) * this->inv_dx))));
  this->closed_bounds_mask = closed_mask;
  this->clip_to_domain = clip_domain;
}

int PyroSparseMacGrid::find_tile(const int tx, const int ty, const int tz) const
{
  return find_tile_in_table(
      this->hash_mask, this->hash_keys, this->hash_tile_ids, pyro_pack_tile_key(tx, ty, tz));
}

void PyroSparseMacGrid::activate_tiles(const Span<int3> seed_tiles,
                                       const int dilation_tiles,
                                       const Span<int3> keep_only_tiles)
{
  const int dil = std::clamp(dilation_tiles, 0, 3);
  const int dom_tx0 = pyro_floor_div8(this->domain_min_cell.x);
  const int dom_ty0 = pyro_floor_div8(this->domain_min_cell.y);
  const int dom_tz0 = pyro_floor_div8(this->domain_min_cell.z);
  const int dom_tx1 = pyro_floor_div8(std::max(this->domain_max_cell.x - 1, this->domain_min_cell.x));
  const int dom_ty1 = pyro_floor_div8(std::max(this->domain_max_cell.y - 1, this->domain_min_cell.y));
  const int dom_tz1 = pyro_floor_div8(std::max(this->domain_max_cell.z - 1, this->domain_min_cell.z));

  auto in_dom_tile = [&](const int tx, const int ty, const int tz) {
    if (!this->clip_to_domain) {
      return true;
    }
    const int x_hi = (this->closed_bounds_mask & PYRO_BOUND_POS_X) ? dom_tx1 : (dom_tx1 + 1);
    const int y_hi = (this->closed_bounds_mask & PYRO_BOUND_POS_Y) ? dom_ty1 : (dom_ty1 + 1);
    const int z_hi = (this->closed_bounds_mask & PYRO_BOUND_POS_Z) ? dom_tz1 : (dom_tz1 + 1);
    return tx >= dom_tx0 && tx <= x_hi && ty >= dom_ty0 && ty <= y_hi && tz >= dom_tz0 &&
           tz <= z_hi;
  };

  std::unordered_set<uint64_t> unique_keys;
  unique_keys.reserve(size_t(seed_tiles.size()) * size_t((2 * dil + 1) * (2 * dil + 1) * 2) +
                      size_t(keep_only_tiles.size()) + 64);

  for (const int3 &tc : seed_tiles) {
    for (int dz = -dil; dz <= dil; ++dz) {
      for (int dy = -dil; dy <= dil; ++dy) {
        for (int dx_t = -dil; dx_t <= dil; ++dx_t) {
          const int nx = tc.x + dx_t;
          const int ny = tc.y + dy;
          const int nz = tc.z + dz;
          if (in_dom_tile(nx, ny, nz)) {
            unique_keys.insert(pyro_pack_tile_key(nx, ny, nz));
          }
        }
      }
    }
  }
  for (const int3 &tc : keep_only_tiles) {
    if (in_dom_tile(tc.x, tc.y, tc.z)) {
      unique_keys.insert(pyro_pack_tile_key(tc.x, tc.y, tc.z));
    }
  }

  this->tile_keys.clear();
  this->tile_keys.reserve(int64_t(unique_keys.size()));
  for (const uint64_t k : unique_keys) {
    this->tile_keys.append(k);
  }
  std::sort(this->tile_keys.begin(), this->tile_keys.end());

  this->num_tiles = int(this->tile_keys.size());
  this->tile_coords.resize(this->num_tiles);
  for (int t = 0; t < this->num_tiles; ++t) {
    this->tile_coords[t] = pyro_unpack_tile_key(this->tile_keys[t]);
  }

  if (this->num_tiles > 0) {
    const uint32_t table_cap = next_power_of_two_u32(
        std::max<uint32_t>(16u, uint32_t(this->num_tiles) * 4u));
    this->hash_mask = table_cap - 1u;
    this->hash_keys.reinitialize(table_cap);
    this->hash_tile_ids.reinitialize(table_cap);
    this->hash_keys.fill(PYRO_EMPTY_TILE_KEY);
    this->hash_tile_ids.fill(-1);

    for (int t = 0; t < this->num_tiles; ++t) {
      const uint64_t key = this->tile_keys[t];
      uint32_t slot = uint32_t(pyro_hash_tile_key(key)) & this->hash_mask;
      while (this->hash_keys[slot] != PYRO_EMPTY_TILE_KEY) {
        slot = (slot + 1u) & this->hash_mask;
      }
      this->hash_keys[slot] = key;
      this->hash_tile_ids[slot] = t;
    }

    this->tile_neighbors.reinitialize(int64_t(this->num_tiles) * PYRO_NBR_COUNT);
    threading::parallel_for(IndexRange(this->num_tiles), 32, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int3 tc = this->tile_coords[t];
        int32_t *nbrs = this->tile_neighbors.data() + t * PYRO_NBR_COUNT;
        for (int dtz = -1; dtz <= 1; ++dtz) {
          for (int dty = -1; dty <= 1; ++dty) {
            for (int dtx = -1; dtx <= 1; ++dtx) {
              const int idx = pyro_nbr27_index(dtx, dty, dtz);
              if (dtx == 0 && dty == 0 && dtz == 0) {
                nbrs[idx] = int32_t(t);
              }
              else {
                nbrs[idx] = this->find_tile(tc.x + dtx, tc.y + dty, tc.z + dtz);
              }
            }
          }
        }
      }
    });
  }
  else {
    this->hash_mask = 0;
    this->hash_keys = {};
    this->hash_tile_ids = {};
    this->tile_neighbors = {};
  }

  const int64_t n_vox = this->total_voxels();
  this->density.reinitialize(n_vox);
  this->temperature.reinitialize(n_vox);
  this->fuel.reinitialize(n_vox);
  this->flame.reinitialize(n_vox);
  this->divergence.reinitialize(n_vox);
  this->pressure.reinitialize(n_vox);
  this->phi_solid.reinitialize(n_vox);
  this->density.fill(0.0f);
  this->temperature.fill(0.0f);
  this->fuel.fill(0.0f);
  this->flame.fill(0.0f);
  this->divergence.fill(0.0f);
  this->pressure.fill(0.0f);
  this->phi_solid.fill(1.0e6f);
  for (int axis = 0; axis < 3; ++axis) {
    this->vel[axis].reinitialize(n_vox);
    this->open_weight[axis].reinitialize(n_vox);
    this->solid_vel[axis].reinitialize(n_vox);
    this->vel[axis].fill(0.0f);
    this->open_weight[axis].fill(1.0f);
    this->solid_vel[axis].fill(0.0f);
  }
}

void PyroSparseMacGrid::rebuild_preserving_fields(const Span<int3> seed_tiles,
                                                  const int dilation_tiles,
                                                  const Span<int3> keep_only_tiles)
{
  const uint32_t old_mask = this->hash_mask;
  Array<uint64_t> old_hkeys = std::move(this->hash_keys);
  Array<int32_t> old_hvals = std::move(this->hash_tile_ids);

  Array<float> old_d = std::move(this->density);
  Array<float> old_t = std::move(this->temperature);
  Array<float> old_fu = std::move(this->fuel);
  Array<float> old_fl = std::move(this->flame);
  Array<float> old_div = std::move(this->divergence);
  Array<float> old_pr = std::move(this->pressure);
  Array<float> old_phi = std::move(this->phi_solid);
  Array<float> old_vel[3] = {
      std::move(this->vel[0]), std::move(this->vel[1]), std::move(this->vel[2])};
  Array<float> old_open[3] = {std::move(this->open_weight[0]),
                              std::move(this->open_weight[1]),
                              std::move(this->open_weight[2])};
  Array<float> old_svel[3] = {
      std::move(this->solid_vel[0]), std::move(this->solid_vel[1]), std::move(this->solid_vel[2])};

  this->activate_tiles(seed_tiles, dilation_tiles, keep_only_tiles);

  if (this->num_tiles == 0 || old_hkeys.is_empty()) {
    return;
  }

  Array<int32_t> new_to_old(this->num_tiles);
  threading::parallel_for(IndexRange(this->num_tiles), 64, [&](const IndexRange range) {
    for (const int64_t new_tid : range) {
      new_to_old[new_tid] = find_tile_in_table(
          old_mask, old_hkeys, old_hvals, this->tile_keys[new_tid]);
    }
  });

  copy_preserved_tiles<float>(old_d, this->density, new_to_old);
  copy_preserved_tiles<float>(old_t, this->temperature, new_to_old);
  copy_preserved_tiles<float>(old_fu, this->fuel, new_to_old);
  copy_preserved_tiles<float>(old_fl, this->flame, new_to_old);
  copy_preserved_tiles<float>(old_div, this->divergence, new_to_old);
  copy_preserved_tiles<float>(old_pr, this->pressure, new_to_old);
  copy_preserved_tiles<float>(old_phi, this->phi_solid, new_to_old);
  for (int axis = 0; axis < 3; ++axis) {
    copy_preserved_tiles<float>(old_vel[axis], this->vel[axis], new_to_old);
    copy_preserved_tiles<float>(old_open[axis], this->open_weight[axis], new_to_old);
    copy_preserved_tiles<float>(old_svel[axis], this->solid_vel[axis], new_to_old);
  }
}

float PyroSparseMacGrid::sample_cell_scalar(const Span<float> field,
                                            const float3 &world_pos,
                                            const float background) const
{
  if (this->num_tiles == 0 || field.is_empty()) {
    return background;
  }
  const float3 idx = this->world_to_index(world_pos) - float3(0.5f);
  const int i0 = int(std::floor(idx.x));
  const int j0 = int(std::floor(idx.y));
  const int k0 = int(std::floor(idx.z));
  const float tx = idx.x - float(i0);
  const float ty = idx.y - float(j0);
  const float tz = idx.z - float(k0);
  const float wx[2] = {1.0f - tx, tx};
  const float wy[2] = {1.0f - ty, ty};
  const float wz[2] = {1.0f - tz, tz};

  float sum = 0.0f;
  for (int dk = 0; dk <= 1; ++dk) {
    for (int dj = 0; dj <= 1; ++dj) {
      for (int di = 0; di <= 1; ++di) {
        const int v = this->find_voxel(i0 + di, j0 + dj, k0 + dk);
        const float val = (v >= 0) ? field[v] : background;
        sum += (wx[di] * wy[dj] * wz[dk]) * val;
      }
    }
  }
  return sum;
}

float3 PyroSparseMacGrid::sample_mac_velocity(const float3 &world_pos) const
{
  if (this->num_tiles == 0) {
    return float3(0.0f);
  }
  const float3 idx_base = this->world_to_index(world_pos);
  const bool has_solid = !this->phi_solid.is_empty();
  float3 out(0.0f);
  for (int axis = 0; axis < 3; ++axis) {
    const float3 p(idx_base.x - ((axis == 0) ? 0.0f : 0.5f),
                   idx_base.y - ((axis == 1) ? 0.0f : 0.5f),
                   idx_base.z - ((axis == 2) ? 0.0f : 0.5f));
    const int i0 = int(std::floor(p.x));
    const int j0 = int(std::floor(p.y));
    const int k0 = int(std::floor(p.z));
    const float tx = p.x - float(i0);
    const float ty = p.y - float(j0);
    const float tz = p.z - float(k0);
    const float wx[2] = {1.0f - tx, tx};
    const float wy[2] = {1.0f - ty, ty};
    const float wz[2] = {1.0f - tz, tz};
    const int ddx = (axis == 0) ? -1 : 0;
    const int ddy = (axis == 1) ? -1 : 0;
    const int ddz = (axis == 2) ? -1 : 0;
    const bool has_open = has_solid && !this->open_weight[axis].is_empty();
    float s = 0.0f;
    float w_sum = 0.0f;
    for (int dk = 0; dk <= 1; ++dk) {
      for (int dj = 0; dj <= 1; ++dj) {
        for (int di = 0; di <= 1; ++di) {
          const int fx = i0 + di;
          const int fy = j0 + dj;
          const int fz = k0 + dk;
          const int v = this->find_voxel(fx, fy, fz);
          if (has_open && v >= 0 && this->open_weight[axis][v] <= 0.0f) {
            const int nid = this->find_voxel(fx + ddx, fy + ddy, fz + ddz);
            const bool in_c = !this->clip_to_domain ||
                              (fx >= this->domain_min_cell.x && fx < this->domain_max_cell.x &&
                               fy >= this->domain_min_cell.y && fy < this->domain_max_cell.y &&
                               fz >= this->domain_min_cell.z && fz < this->domain_max_cell.z);
            const int nx = fx + ddx, ny = fy + ddy, nz = fz + ddz;
            const bool in_n = !this->clip_to_domain ||
                              (nx >= this->domain_min_cell.x && nx < this->domain_max_cell.x &&
                               ny >= this->domain_min_cell.y && ny < this->domain_max_cell.y &&
                               nz >= this->domain_min_cell.z && nz < this->domain_max_cell.z);
            const bool cs = in_c && (this->phi_solid[v] <= 0.0f);
            const bool ns = (nid >= 0) && in_n && (this->phi_solid[nid] <= 0.0f);
            if (cs && ns) {
              continue;
            }
          }
          const float val = (v >= 0) ? this->vel[axis][v] : 0.0f;
          const float w = wx[di] * wy[dj] * wz[dk];
          s += w * val;
          w_sum += w;
        }
      }
    }
    out[axis] = (w_sum > 1.0e-5f) ? (s / w_sum) : 0.0f;
  }
  return out;
}

void PyroSparseMacGrid::gather_active_vdb_tiles(const Volume *volume,
                                                const StringRef grid_name,
                                                Vector<int3> &r_tiles) const
{
#ifdef WITH_OPENVDB
  if (volume == nullptr) {
    return;
  }
  const bke::VolumeGridData *grid_data = BKE_volume_grid_find(volume, grid_name);
  if (grid_data == nullptr) {
    return;
  }
  bke::VolumeTreeAccessToken token;
  const openvdb::GridBase &base = grid_data->grid(token);
  const openvdb::math::Transform &xform = base.transform();

  auto gather_typed = [&](const auto &typed) {
    const bool direct = vdb_transform_matches_grid(xform, *this);
    const auto &tree = typed.tree();
    for (auto it = tree.cbeginLeaf(); it; ++it) {
      const openvdb::CoordBBox lb = it->getNodeBoundingBox();
      if (direct) {
        r_tiles.append(int3(pyro_floor_div8(lb.min().x()),
                            pyro_floor_div8(lb.min().y()),
                            pyro_floor_div8(lb.min().z())));
      }
      else {
        const openvdb::BBoxd wb = xform.indexToWorld(lb);
        const float3 pmin(float(wb.min().x()), float(wb.min().y()), float(wb.min().z()));
        const float3 pmax(float(wb.max().x()), float(wb.max().y()), float(wb.max().z()));
        const float3 imin = this->world_to_index(pmin);
        const float3 imax = this->world_to_index(pmax);
        const int tx0 = pyro_floor_div8(int(std::floor(std::min(imin.x, imax.x))));
        const int ty0 = pyro_floor_div8(int(std::floor(std::min(imin.y, imax.y))));
        const int tz0 = pyro_floor_div8(int(std::floor(std::min(imin.z, imax.z))));
        const int tx1 = pyro_floor_div8(int(std::ceil(std::max(imin.x, imax.x))));
        const int ty1 = pyro_floor_div8(int(std::ceil(std::max(imin.y, imax.y))));
        const int tz1 = pyro_floor_div8(int(std::ceil(std::max(imin.z, imax.z))));
        for (int tz = tz0; tz <= tz1; ++tz) {
          for (int ty = ty0; ty <= ty1; ++ty) {
            for (int tx = tx0; tx <= tx1; ++tx) {
              r_tiles.append(int3(tx, ty, tz));
            }
          }
        }
      }
    }
  };

  if (base.isType<openvdb::FloatGrid>()) {
    gather_typed(static_cast<const openvdb::FloatGrid &>(base));
  }
  else if (base.isType<openvdb::Vec3SGrid>()) {
    gather_typed(static_cast<const openvdb::Vec3SGrid &>(base));
  }
#else
  UNUSED_VARS(volume, grid_name, r_tiles);
#endif
}

bool PyroSparseMacGrid::import_scalar_vdb(const Volume *volume,
                                          const StringRef grid_name,
                                          MutableSpan<float> dst,
                                          const float background) const
{
#ifdef WITH_OPENVDB
  if (volume == nullptr || this->num_tiles == 0 || dst.size() != this->total_voxels()) {
    return false;
  }
  const bke::VolumeGridData *grid_data = BKE_volume_grid_find(volume, grid_name);
  if (grid_data == nullptr) {
    return false;
  }
  bke::VolumeTreeAccessToken token;
  const openvdb::GridBase &base = grid_data->grid(token);
  if (!base.isType<openvdb::FloatGrid>()) {
    return false;
  }
  const openvdb::FloatGrid &vdb_grid = static_cast<const openvdb::FloatGrid &>(base);
  const openvdb::math::Transform &xform = vdb_grid.transform();
  const bool direct_match = vdb_transform_matches_grid(xform, *this);

  threading::parallel_for(IndexRange(this->num_tiles), 8, [&](const IndexRange range) {
    const auto accessor = vdb_grid.getConstAccessor();
    const openvdb::tools::GridSampler<openvdb::FloatGrid::ConstAccessor, openvdb::tools::BoxSampler>
        sampler(accessor, xform);

    for (const int64_t t : range) {
      const int3 tc = this->tile_coords[t];
      const int gx0 = tc.x << 3;
      const int gy0 = tc.y << 3;
      const int gz0 = tc.z << 3;
      float *tile_dst = dst.data() + (t << 9);

      if (direct_match) {
        const auto *leaf = accessor.probeConstLeaf(openvdb::Coord(gx0, gy0, gz0));
        for (int lz = 0; lz < 8; ++lz) {
          for (int ly = 0; ly < 8; ++ly) {
            for (int lx = 0; lx < 8; ++lx) {
              const openvdb::Coord c(gx0 + lx, gy0 + ly, gz0 + lz);
              const float v = (leaf != nullptr) ? leaf->getValue(c) : accessor.getValue(c);
              tile_dst[pyro_local_idx(lx, ly, lz)] = std::isfinite(v) ? v : background;
            }
          }
        }
      }
      else {
        for (int lz = 0; lz < 8; ++lz) {
          for (int ly = 0; ly < 8; ++ly) {
            for (int lx = 0; lx < 8; ++lx) {
              const float3 wp = this->cell_center_world(gx0 + lx, gy0 + ly, gz0 + lz);
              const float v = sampler.wsSample(openvdb::Vec3R(wp.x, wp.y, wp.z));
              tile_dst[pyro_local_idx(lx, ly, lz)] = std::isfinite(v) ? v : background;
            }
          }
        }
      }
    }
  });
  return true;
#else
  UNUSED_VARS(volume, grid_name, dst, background);
  return false;
#endif
}

bool PyroSparseMacGrid::import_mac_velocity_vdb(const Volume *volume, const StringRef grid_name)
{
#ifdef WITH_OPENVDB
  if (volume == nullptr || this->num_tiles == 0) {
    return false;
  }
  const bke::VolumeGridData *grid_data = BKE_volume_grid_find(volume, grid_name);
  if (grid_data == nullptr) {
    return false;
  }
  bke::VolumeTreeAccessToken token;
  const openvdb::GridBase &base = grid_data->grid(token);
  if (!base.isType<openvdb::Vec3SGrid>()) {
    return false;
  }
  const openvdb::Vec3SGrid &vdb_grid = static_cast<const openvdb::Vec3SGrid &>(base);
  const openvdb::math::Transform &xform = vdb_grid.transform();
  const bool direct_match = vdb_transform_matches_grid(xform, *this);
  const bool is_staggered = (vdb_grid.getGridClass() == openvdb::GRID_STAGGERED);

  threading::parallel_for(IndexRange(this->num_tiles), 8, [&](const IndexRange range) {
    const auto accessor = vdb_grid.getConstAccessor();
    const openvdb::tools::GridSampler<openvdb::Vec3SGrid::ConstAccessor, openvdb::tools::BoxSampler>
        box_sampler(accessor, xform);
    const openvdb::tools::GridSampler<openvdb::Vec3SGrid::ConstAccessor,
                                      openvdb::tools::StaggeredBoxSampler>
        stag_sampler(accessor, xform);

    for (const int64_t t : range) {
      const int3 tc = this->tile_coords[t];
      const int gx0 = tc.x << 3;
      const int gy0 = tc.y << 3;
      const int gz0 = tc.z << 3;
      const int64_t base_off = t << 9;

      if (direct_match && is_staggered) {
        const auto *leaf = accessor.probeConstLeaf(openvdb::Coord(gx0, gy0, gz0));
        for (int lz = 0; lz < 8; ++lz) {
          for (int ly = 0; ly < 8; ++ly) {
            for (int lx = 0; lx < 8; ++lx) {
              const openvdb::Coord c(gx0 + lx, gy0 + ly, gz0 + lz);
              const openvdb::Vec3s v = (leaf != nullptr) ? leaf->getValue(c) : accessor.getValue(c);
              const int64_t idx = base_off | pyro_local_idx(lx, ly, lz);
              this->vel[0][idx] = std::isfinite(v.x()) ? v.x() : 0.0f;
              this->vel[1][idx] = std::isfinite(v.y()) ? v.y() : 0.0f;
              this->vel[2][idx] = std::isfinite(v.z()) ? v.z() : 0.0f;
            }
          }
        }
      }
      else {
        for (int lz = 0; lz < 8; ++lz) {
          for (int ly = 0; ly < 8; ++ly) {
            for (int lx = 0; lx < 8; ++lx) {
              const int loc = pyro_local_idx(lx, ly, lz);
              const int64_t idx = base_off | loc;
              for (int axis = 0; axis < 3; ++axis) {
                const float3 wp = this->face_position_world(axis, int(t), loc);
                const openvdb::Vec3s v = is_staggered ?
                                             stag_sampler.wsSample(openvdb::Vec3R(wp.x, wp.y, wp.z)) :
                                             box_sampler.wsSample(openvdb::Vec3R(wp.x, wp.y, wp.z));
                this->vel[axis][idx] = std::isfinite(v[axis]) ? v[axis] : 0.0f;
              }
            }
          }
        }
      }
    }
  });
  return true;
#else
  UNUSED_VARS(volume, grid_name);
  return false;
#endif
}

#ifdef WITH_OPENVDB
static openvdb::FloatGrid::Ptr build_scalar_vdb_grid(const PyroSparseMacGrid &g,
                                                     const StringRef grid_name,
                                                     const Span<float> src,
                                                     const float background,
                                                     const bool prune_bg)
{
  openvdb::FloatGrid::Ptr vdb_grid = openvdb::FloatGrid::create(background);
  vdb_grid->setTransform(make_pyro_vdb_transform(g));
  vdb_grid->setGridClass(openvdb::GRID_FOG_VOLUME);
  vdb_grid->setName(std::string(grid_name));
  if (grid_name == pyro_names::grid_density) {
    vdb_grid->insertMeta("bikini_pyro_sim", openvdb::BoolMetadata(true));
  }

  if (g.num_tiles > 0 && src.size() == g.total_voxels()) {
    using LeafT = openvdb::FloatTree::LeafNodeType;
    auto &tree = vdb_grid->tree();
    const float bg_eps = 1.0e-6f * std::max(1.0f, std::abs(background));

    Array<uint8_t> tile_non_bg(g.num_tiles, 0);
    threading::parallel_for(IndexRange(g.num_tiles), 32, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const float *tile_src = src.data() + (t << 9);
        for (int v = 0; v < PYRO_TILE_VOXELS; ++v) {
          if (std::abs(tile_src[v] - background) > bg_eps) {
            tile_non_bg[t] = 1;
            break;
          }
        }
      }
    });

    Vector<std::pair<int, LeafT *>> active_leaves;
    active_leaves.reserve(g.num_tiles);
    for (int t = 0; t < g.num_tiles; ++t) {
      if (!tile_non_bg[t]) {
        continue;
      }
      const int3 tc = g.tile_coords[t];
      LeafT *leaf = tree.touchLeaf(openvdb::Coord(tc.x << 3, tc.y << 3, tc.z << 3));
      active_leaves.append({t, leaf});
    }

    threading::parallel_for(active_leaves.index_range(), 32, [&](const IndexRange range) {
      for (const int64_t idx : range) {
        const int t = active_leaves[idx].first;
        LeafT *leaf = active_leaves[idx].second;
        const float *tile_src = src.data() + (int64_t(t) << 9);
        for (int lz = 0; lz < 8; ++lz) {
          for (int ly = 0; ly < 8; ++ly) {
            for (int lx = 0; lx < 8; ++lx) {
              const float val = tile_src[pyro_local_idx(lx, ly, lz)];
              if (std::abs(val - background) > bg_eps) {
                const openvdb::Index off = LeafT::coordToOffset(openvdb::Coord(lx, ly, lz));
                leaf->setValueOn(off, val);
              }
            }
          }
        }
      }
    });
    if (prune_bg) {
      openvdb::tools::prune(tree, bg_eps);
    }
  }
  return vdb_grid;
}

static openvdb::Vec3SGrid::Ptr build_mac_velocity_vdb_grid(const PyroSparseMacGrid &g,
                                                           const StringRef grid_name)
{
  openvdb::Vec3SGrid::Ptr vdb_grid = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.0f));
  vdb_grid->setTransform(make_pyro_vdb_transform(g));
  vdb_grid->setGridClass(openvdb::GRID_STAGGERED);
  vdb_grid->setVectorType(openvdb::VEC_CONTRAVARIANT_RELATIVE);
  vdb_grid->setName(std::string(grid_name));

  if (g.num_tiles > 0) {
    using LeafT = openvdb::Vec3STree::LeafNodeType;
    auto &tree = vdb_grid->tree();
    const float eps = 1.0e-7f;

    Array<uint8_t> tile_nz(g.num_tiles, 0);
    threading::parallel_for(IndexRange(g.num_tiles), 32, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int64_t base_off = t << 9;
        for (int v = 0; v < PYRO_TILE_VOXELS; ++v) {
          const int64_t idx = base_off | v;
          if (std::abs(g.vel[0][idx]) > eps || std::abs(g.vel[1][idx]) > eps ||
              std::abs(g.vel[2][idx]) > eps)
          {
            tile_nz[t] = 1;
            break;
          }
        }
      }
    });

    Vector<std::pair<int, LeafT *>> active_leaves;
    active_leaves.reserve(g.num_tiles);
    for (int t = 0; t < g.num_tiles; ++t) {
      if (!tile_nz[t]) {
        continue;
      }
      const int3 tc = g.tile_coords[t];
      LeafT *leaf = tree.touchLeaf(openvdb::Coord(tc.x << 3, tc.y << 3, tc.z << 3));
      active_leaves.append({t, leaf});
    }

    threading::parallel_for(active_leaves.index_range(), 32, [&](const IndexRange range) {
      for (const int64_t idx_l : range) {
        const int t = active_leaves[idx_l].first;
        LeafT *leaf = active_leaves[idx_l].second;
        const int64_t base_off = int64_t(t) << 9;
        for (int lz = 0; lz < 8; ++lz) {
          for (int ly = 0; ly < 8; ++ly) {
            for (int lx = 0; lx < 8; ++lx) {
              const int64_t idx = base_off | pyro_local_idx(lx, ly, lz);
              const float u = g.vel[0][idx];
              const float v = g.vel[1][idx];
              const float w = g.vel[2][idx];
              if (std::abs(u) > eps || std::abs(v) > eps || std::abs(w) > eps) {
                const openvdb::Index off = LeafT::coordToOffset(openvdb::Coord(lx, ly, lz));
                leaf->setValueOn(off, openvdb::Vec3s(u, v, w));
              }
            }
          }
        }
      }
    });
    openvdb::tools::prune(tree, openvdb::Vec3s(1.0e-6f));
  }
  return vdb_grid;
}
#endif

void PyroSparseMacGrid::export_scalar_vdb(Volume &volume,
                                          const StringRef grid_name,
                                          const Span<float> src,
                                          const float background,
                                          const bool prune_bg) const
{
#ifdef WITH_OPENVDB
  replace_or_add_vdb_grid(
      volume, grid_name, build_scalar_vdb_grid(*this, grid_name, src, background, prune_bg));
#else
  UNUSED_VARS(volume, grid_name, src, background, prune_bg);
#endif
}

void PyroSparseMacGrid::export_mac_velocity_vdb(Volume &volume, const StringRef grid_name) const
{
#ifdef WITH_OPENVDB
  replace_or_add_vdb_grid(volume, grid_name, build_mac_velocity_vdb_grid(*this, grid_name));
#else
  UNUSED_VARS(volume, grid_name);
#endif
}

/* -------------------------------------------------------------------- */
/* Host Geometry Evaluation (Sources + Colliders)                        */
/* -------------------------------------------------------------------- */

namespace {

struct PreparedMeshColliderHost {
  bool enabled = false;
  bool animated = false;
  float solid_offset = 0.0f;
  float friction = 0.0f;
  uint64_t hash = 0;
  Vector<float> vert_pos;      /* 3 * V */
  Vector<float> vert_vel;      /* 3 * V (optional) */
  Vector<int32_t> tri_indices; /* 3 * T */

  bool is_volume = false;
  int vol_nx = 0;
  int vol_ny = 0;
  int vol_nz = 0;
  float vol_w2i[12] = {};
  float vol_bg_phi = 1.0f;
  float vol_voxel_size = 0.05f;
  bool vol_has_vel = false;
  Vector<float> vol_sdf;
  Vector<float> vol_vel;

  PyroCudaMeshCollider to_cuda_desc() const
  {
    PyroCudaMeshCollider c{};
    c.enabled = enabled;
    c.animated = animated;
    c.is_volume = is_volume;
    c.num_verts = int(vert_pos.size() / 3);
    c.num_tris = int(tri_indices.size() / 3);
    c.vert_pos = vert_pos.data();
    c.vert_vel = vert_vel.is_empty() ? nullptr : vert_vel.data();
    c.tri_indices = tri_indices.data();
    c.solid_offset = solid_offset;
    c.friction = friction;
    c.geometry_hash = hash;
    c.vol_nx = vol_nx;
    c.vol_ny = vol_ny;
    c.vol_nz = vol_nz;
    for (int k = 0; k < 12; ++k) {
      c.vol_w2i[k] = vol_w2i[k];
    }
    c.vol_bg_phi = vol_bg_phi;
    c.vol_voxel_size = vol_voxel_size;
    c.vol_has_vel = vol_has_vel;
    c.vol_sdf = vol_sdf.is_empty() ? nullptr : vol_sdf.data();
    c.vol_vel = vol_vel.is_empty() ? nullptr : vol_vel.data();
    return c;
  }
};

struct PreparedDenseBatchHost {
  int mode = 0;
  bool continuous = true;
  Vector<int32_t> gx, gy, gz;
  Vector<float> density, temperature, fuel, flame, divergence, vx, vy, vz;

  PyroCudaDenseVoxelSource to_cuda_desc() const
  {
    PyroCudaDenseVoxelSource s{};
    s.count = int(gx.size());
    s.gx = gx.data();
    s.gy = gy.data();
    s.gz = gz.data();
    s.density = density.is_empty() ? nullptr : density.data();
    s.temperature = temperature.is_empty() ? nullptr : temperature.data();
    s.fuel = fuel.is_empty() ? nullptr : fuel.data();
    s.flame = flame.is_empty() ? nullptr : flame.data();
    s.divergence = divergence.is_empty() ? nullptr : divergence.data();
    s.vx = vx.is_empty() ? nullptr : vx.data();
    s.vy = vy.is_empty() ? nullptr : vy.data();
    s.vz = vz.is_empty() ? nullptr : vz.data();
    s.mode = mode;
    s.continuous = continuous;
    return s;
  }
};

struct CpuBvhData {
  Span<float3> positions;
  Span<int3> triangles;
};

static void cpu_nearest_tri_cb(void *userdata,
                               const int index,
                               const float co[3],
                               BVHTreeNearest *nearest)
{
  const CpuBvhData &d = *static_cast<const CpuBvhData *>(userdata);
  const int3 tri = d.triangles[index];
  float closest[3];
  closest_on_tri_to_point_v3(
      closest, co, d.positions[tri.x], d.positions[tri.y], d.positions[tri.z]);
  const float3 delta = float3(closest) - float3(co);
  const float dist_sq = math::dot(delta, delta);
  if (dist_sq >= nearest->dist_sq) {
    return;
  }
  nearest->index = index;
  nearest->dist_sq = dist_sq;
  copy_v3_v3(nearest->co, closest);
  normal_tri_v3(nearest->no, d.positions[tri.x], d.positions[tri.y], d.positions[tri.z]);
}

static int cpu_ray_parity_count(const BVHTree &tree,
                                const CpuBvhData &d,
                                const float3 &origin,
                                const float3 &dir)
{
  int hits = 0;
  BLI_bvhtree_ray_cast_all_cpp(
      tree,
      origin,
      dir,
      0.0f,
      BVH_RAYCAST_DIST_MAX,
      [&](const int index, const BVHTreeRay &ray, BVHTreeRayHit & /*hit*/) {
        const int3 tri = d.triangles[index];
        float dist = 0.0f;
        if (isect_ray_tri_epsilon_v3(ray.origin,
                                     ray.direction,
                                     d.positions[tri.x],
                                     d.positions[tri.y],
                                     d.positions[tri.z],
                                     &dist,
                                     nullptr,
                                     1.0e-7f) &&
            dist > 1.0e-6f)
        {
          hits++;
        }
      });
  return hits & 1;
}

static uint32_t cpu_hash3(int x, int y, int z, uint32_t seed)
{
  uint32_t h = uint32_t(x) * 374761393u + uint32_t(y) * 668265263u + uint32_t(z) * 2147483647u +
               seed * 1597334677u;
  h = (h ^ (h >> 13)) * 1274126177u;
  return h ^ (h >> 16);
}

static float cpu_grad_dot(uint32_t h, float x, float y, float z)
{
  const uint32_t b = h & 15u;
  const float u = (b < 8u) ? x : y;
  const float v = (b < 4u) ? y : ((b == 12u || b == 14u) ? x : z);
  return (((b & 1u) == 0u) ? u : -u) + (((b & 2u) == 0u) ? v : -v);
}

static float cpu_noise3(float x, float y, float z, uint32_t seed)
{
  const int ix = int(std::floor(x));
  const int iy = int(std::floor(y));
  const int iz = int(std::floor(z));
  const float fx = x - float(ix);
  const float fy = y - float(iy);
  const float fz = z - float(iz);
  auto fade = [](const float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); };
  const float u = fade(fx);
  const float v = fade(fy);
  const float w = fade(fz);

  const float c000 = cpu_grad_dot(cpu_hash3(ix, iy, iz, seed), fx, fy, fz);
  const float c100 = cpu_grad_dot(cpu_hash3(ix + 1, iy, iz, seed), fx - 1.0f, fy, fz);
  const float c010 = cpu_grad_dot(cpu_hash3(ix, iy + 1, iz, seed), fx, fy - 1.0f, fz);
  const float c110 = cpu_grad_dot(cpu_hash3(ix + 1, iy + 1, iz, seed), fx - 1.0f, fy - 1.0f, fz);
  const float c001 = cpu_grad_dot(cpu_hash3(ix, iy, iz + 1, seed), fx, fy, fz - 1.0f);
  const float c101 = cpu_grad_dot(cpu_hash3(ix + 1, iy, iz + 1, seed), fx - 1.0f, fy, fz - 1.0f);
  const float c011 = cpu_grad_dot(cpu_hash3(ix, iy + 1, iz + 1, seed), fx, fy - 1.0f, fz - 1.0f);
  const float c111 = cpu_grad_dot(
      cpu_hash3(ix + 1, iy + 1, iz + 1, seed), fx - 1.0f, fy - 1.0f, fz - 1.0f);

  const float x00 = c000 + u * (c100 - c000);
  const float x10 = c010 + u * (c110 - c010);
  const float x01 = c001 + u * (c101 - c001);
  const float x11 = c011 + u * (c111 - c011);
  const float y0 = x00 + v * (x10 - x00);
  const float y1 = x01 + v * (x11 - x01);
  return y0 + w * (y1 - y0);
}

static float cpu_fbm3(float x, float y, float z, int octaves, float roughness, uint32_t seed)
{
  float sum = 0.0f;
  float amp = 1.0f;
  float freq = 1.0f;
  float norm = 0.0f;
  for (int i = 0; i < octaves; ++i) {
    sum += amp * cpu_noise3(x * freq, y * freq, z * freq, seed + uint32_t(i) * 97u);
    norm += amp;
    amp *= roughness;
    freq *= 2.03f;
  }
  return (norm > 0.0f) ? (sum / norm) : 0.0f;
}

static float3 cpu_grad_vec(const uint32_t h)
{
  const uint32_t b = h & 15u;
  const float s0 = ((b & 1u) == 0u) ? 1.0f : -1.0f;
  const float s1 = ((b & 2u) == 0u) ? 1.0f : -1.0f;
  if (b < 4u) {
    return float3(s0, s1, 0.0f);
  }
  if (b < 8u) {
    return float3(s0, 0.0f, s1);
  }
  if (b < 12u) {
    return float3(0.0f, s0, s1);
  }
  return float3((b == 12u) ? 1.0f : -1.0f, (b < 14u) ? 1.0f : -1.0f, 0.0f);
}

static float3 cpu_noise3_grad(const float x, const float y, const float z, const uint32_t seed)
{
  const int ix = int(std::floor(x));
  const int iy = int(std::floor(y));
  const int iz = int(std::floor(z));
  const float fx = x - float(ix);
  const float fy = y - float(iy);
  const float fz = z - float(iz);
  auto fade = [](const float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); };
  auto dfade = [](const float t) { return 30.0f * t * t * (t * (t - 2.0f) + 1.0f); };
  const float u = fade(fx);
  const float v = fade(fy);
  const float w = fade(fz);
  const float du = dfade(fx);
  const float dv = dfade(fy);
  const float dw = dfade(fz);

  const float3 g000 = cpu_grad_vec(cpu_hash3(ix, iy, iz, seed));
  const float3 g100 = cpu_grad_vec(cpu_hash3(ix + 1, iy, iz, seed));
  const float3 g010 = cpu_grad_vec(cpu_hash3(ix, iy + 1, iz, seed));
  const float3 g110 = cpu_grad_vec(cpu_hash3(ix + 1, iy + 1, iz, seed));
  const float3 g001 = cpu_grad_vec(cpu_hash3(ix, iy, iz + 1, seed));
  const float3 g101 = cpu_grad_vec(cpu_hash3(ix + 1, iy, iz + 1, seed));
  const float3 g011 = cpu_grad_vec(cpu_hash3(ix, iy + 1, iz + 1, seed));
  const float3 g111 = cpu_grad_vec(cpu_hash3(ix + 1, iy + 1, iz + 1, seed));

  const float c000 = math::dot(g000, float3(fx, fy, fz));
  const float c100 = math::dot(g100, float3(fx - 1.0f, fy, fz));
  const float c010 = math::dot(g010, float3(fx, fy - 1.0f, fz));
  const float c110 = math::dot(g110, float3(fx - 1.0f, fy - 1.0f, fz));
  const float c001 = math::dot(g001, float3(fx, fy, fz - 1.0f));
  const float c101 = math::dot(g101, float3(fx - 1.0f, fy, fz - 1.0f));
  const float c011 = math::dot(g011, float3(fx, fy - 1.0f, fz - 1.0f));
  const float c111 = math::dot(g111, float3(fx - 1.0f, fy - 1.0f, fz - 1.0f));

  const float3 gx00 = g000 + u * (g100 - g000);
  const float3 gx10 = g010 + u * (g110 - g010);
  const float3 gx01 = g001 + u * (g101 - g001);
  const float3 gx11 = g011 + u * (g111 - g011);
  const float3 gx0 = gx00 + v * (gx10 - gx00);
  const float3 gx1 = gx01 + v * (gx11 - gx01);
  const float3 grad_g = gx0 + w * (gx1 - gx0);

  const float k0 = c100 - c000;
  const float k1 = c010 - c000;
  const float k2 = c001 - c000;
  const float k3 = c000 - c100 - c010 + c110;
  const float k4 = c000 - c010 - c001 + c011;
  const float k5 = c000 - c100 - c001 + c101;
  const float k6 = -c000 + c100 + c010 - c110 + c001 - c101 - c011 + c111;

  return float3(grad_g.x + (k0 + v * k3 + w * k5 + v * w * k6) * du,
                grad_g.y + (k1 + u * k3 + w * k4 + u * w * k6) * dv,
                grad_g.z + (k2 + v * k4 + u * k5 + u * v * k6) * dw);
}

static float cpu_smoothstep(const float edge0, const float edge1, const float x)
{
  const float den = std::max(edge1 - edge0, 1.0e-6f);
  const float t = std::clamp((x - edge0) / den, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

static float3 cpu_curl_noise3_scaled(const float3 &world_pos,
                                     const float base_scale,
                                     const float phase,
                                     const int octaves,
                                     const float rough,
                                     const float dx)
{
  const float eff_scale = std::max(base_scale, 1.0e-4f);
  const float f_nyq = (dx > 0.0f) ? (0.40f / std::max(dx, 1.0e-5f)) : 1.0e9f;
  float freq = eff_scale;
  float3 p_base = world_pos * eff_scale;
  float3 shift(0.0f);

  const float inv49 = 1.0f / 49.0f;
  const float3 s0(9.0f * inv49, -36.0f * inv49, 32.0f * inv49);
  const float3 s1(-4.0f * inv49, -33.0f * inv49, -36.0f * inv49);
  const float3 s2(48.0f * inv49, 4.0f * inv49, -9.0f * inv49);
  float3 r0(1.0f, 0.0f, 0.0f);
  float3 r1(0.0f, 1.0f, 0.0f);
  float3 r2(0.0f, 0.0f, 1.0f);

  float3 curl_acc(0.0f);
  float amp = 1.0f;
  float norm2_sum = 0.0f;
  const float r_clamped = std::clamp(rough, 0.0f, 0.90f);

  for (int i = 0; i < octaves; ++i) {
    const float nyq_fade = (dx > 0.0f) ? (1.0f - cpu_smoothstep(f_nyq * 0.72f, f_nyq, freq)) : 1.0f;
    if (nyq_fade <= 1.0e-4f) {
      break;
    }
    const float w = amp * nyq_fade;
    const float3 p_oct(math::dot(r0, p_base) + shift.x,
                       math::dot(r1, p_base) + shift.y,
                       math::dot(r2, p_base) + shift.z);
    const uint32_t oct_off = uint32_t(i) * 97u;
    const float3 dPx = cpu_noise3_grad(p_oct.x, p_oct.y, p_oct.z + phase, 101u + oct_off);
    const float3 dPy = cpu_noise3_grad(
        p_oct.x + 17.3f, p_oct.y - 9.1f, p_oct.z + 5.7f - phase, 203u + oct_off);
    const float3 dPz = cpu_noise3_grad(
        p_oct.x - 11.4f, p_oct.y + 23.8f, p_oct.z - 13.2f + 0.7f * phase, 307u + oct_off);

    const float3 c_raw(dPz.y - dPy.z, dPx.z - dPz.x, dPy.x - dPx.y);
    curl_acc += (r0 * c_raw.x + r1 * c_raw.y + r2 * c_raw.z) * w;
    norm2_sum += w * w;

    p_base *= 1.90f;
    shift = float3(math::dot(s0, shift), math::dot(s1, shift), math::dot(s2, shift)) * 1.90f +
            float3(11.3f, 23.7f, 37.9f);
    const float3 nr0(s0.x * r0.x + s0.y * r1.x + s0.z * r2.x,
                     s0.x * r0.y + s0.y * r1.y + s0.z * r2.y,
                     s0.x * r0.z + s0.y * r1.z + s0.z * r2.z);
    const float3 nr1(s1.x * r0.x + s1.y * r1.x + s1.z * r2.x,
                     s1.x * r0.y + s1.y * r1.y + s1.z * r2.y,
                     s1.x * r0.z + s1.y * r1.z + s1.z * r2.z);
    const float3 nr2(s2.x * r0.x + s2.y * r1.x + s2.z * r2.x,
                     s2.x * r0.y + s2.y * r1.y + s2.z * r2.y,
                     s2.x * r0.z + s2.y * r1.z + s2.z * r2.z);
    r0 = nr0;
    r1 = nr1;
    r2 = nr2;
    freq *= 1.90f;
    amp *= r_clamped;
  }

  if (norm2_sum > 1.0e-8f) {
    curl_acc *= (1.0f / std::sqrt(norm2_sum)) * 0.65f;
  }
  return curl_acc;
}

static float3 cpu_curl_noise3(const float3 &p, const float phase, const int octaves, const float rough)
{
  return cpu_curl_noise3_scaled(p, 1.0f, phase, octaves, rough, 0.0f);
}

struct CachedMeshSourceVoxels {
  Vector<int32_t> gx, gy, gz;
  Vector<float> w, mvx, mvy, mvz;
};

static std::mutex &static_geom_cache_mutex()
{
  static std::mutex *mtx = new std::mutex();
  return *mtx;
}

static Map<uint64_t, std::shared_ptr<const PreparedMeshColliderHost>> &static_mesh_col_cache()
{
  static auto *m = new Map<uint64_t, std::shared_ptr<const PreparedMeshColliderHost>>();
  return *m;
}

static Map<uint64_t, std::shared_ptr<const PreparedMeshColliderHost>> &static_vol_col_cache()
{
  static auto *m = new Map<uint64_t, std::shared_ptr<const PreparedMeshColliderHost>>();
  return *m;
}

static Map<uint64_t, std::shared_ptr<const PreparedDenseBatchHost>> &static_source_batch_cache()
{
  static auto *m = new Map<uint64_t, std::shared_ptr<const PreparedDenseBatchHost>>();
  return *m;
}

static Map<uint64_t, std::shared_ptr<const CachedMeshSourceVoxels>> &static_mesh_src_vox_cache()
{
  static auto *m = new Map<uint64_t, std::shared_ptr<const CachedMeshSourceVoxels>>();
  return *m;
}

static void clear_static_geometry_caches()
{
  std::lock_guard<std::mutex> lock(static_geom_cache_mutex());
  static_mesh_col_cache().clear();
  static_vol_col_cache().clear();
  static_source_batch_cache().clear();
  static_mesh_src_vox_cache().clear();
}

template<typename T>
static void cache_put_bounded(Map<uint64_t, std::shared_ptr<const T>> &cache,
                              const uint64_t key,
                              std::shared_ptr<const T> val)
{
  constexpr int64_t kMaxEntries = 32;
  if (cache.size() >= kMaxEntries) {
    cache.clear();
  }
  cache.add_overwrite(key, std::move(val));
}

static uint64_t hash_mesh_geometry_signature(const Mesh &mesh,
                                             const Span<float3> pos,
                                             const Span<int> corner_verts,
                                             const Span<int3> corner_tris)
{
  uint64_t h = 14695981039346656037ULL;
  const int64_t ntris = corner_tris.size();
  h = hash_bytes_fnv(h, &mesh.verts_num, sizeof(mesh.verts_num));
  h = hash_bytes_fnv(h, &ntris, sizeof(int64_t));
  const int64_t stride = std::max<int64_t>(1, pos.size() / 512);
  for (int64_t i = 0; i < pos.size(); i += stride) {
    h = hash_bytes_fnv(h, &pos[i], sizeof(float3));
  }
  if (!pos.is_empty()) {
    const float3 &last_p = pos.last();
    h = hash_bytes_fnv(h, &last_p, sizeof(float3));
  }
  if (!corner_tris.is_empty() && !corner_verts.is_empty()) {
    const int3 first_ct = corner_tris.first();
    const int3 last_ct = corner_tris.last();
    const int tri_ends[6] = {corner_verts[first_ct.x],
                             corner_verts[first_ct.y],
                             corner_verts[first_ct.z],
                             corner_verts[last_ct.x],
                             corner_verts[last_ct.y],
                             corner_verts[last_ct.z]};
    h = hash_bytes_fnv(h, tri_ends, sizeof(tri_ends));
  }
  return h;
}

static std::shared_ptr<const PreparedMeshColliderHost> prepare_mesh_collider(
    const PyroColliderInput &in, const float frame_dt)
{
  if (!in.enabled || in.mesh == nullptr || in.mesh->verts_num <= 0 || in.mesh->faces_num <= 0) {
    return std::make_shared<PreparedMeshColliderHost>();
  }
  const Mesh &mesh = *in.mesh;
  const Span<float3> pos = mesh.vert_positions();
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<int3> corner_tris = mesh.corner_tris();
  if (corner_tris.is_empty()) {
    return std::make_shared<PreparedMeshColliderHost>();
  }

  const float clamped_friction = std::clamp(in.friction, 0.0f, 1.0f);
  const uint64_t geom_hash = hash_mesh_geometry_signature(mesh, pos, corner_verts, corner_tris);
  const bool is_strictly_static =
      (in.motion_mode == PyroCollisionMotionMode::Static) ||
      (in.motion_mode == PyroCollisionMotionMode::Auto &&
       (in.previous_mesh == nullptr || in.previous_mesh == in.mesh) &&
       !mesh.attributes().contains("velocity"));

  uint64_t cache_key = 0;
  if (is_strictly_static) {
    const uintptr_t mesh_ptr = reinterpret_cast<uintptr_t>(in.mesh);
    cache_key = 14695981039346656037ULL;
    cache_key = hash_bytes_fnv(cache_key, &mesh_ptr, sizeof(mesh_ptr));
    cache_key = hash_bytes_fnv(cache_key, &geom_hash, sizeof(geom_hash));
    cache_key = hash_bytes_fnv(cache_key, &in.solid_offset, sizeof(in.solid_offset));
    cache_key = hash_bytes_fnv(cache_key, &clamped_friction, sizeof(clamped_friction));
    std::lock_guard<std::mutex> lock(static_geom_cache_mutex());
    if (const auto *hit = static_mesh_col_cache().lookup_ptr(cache_key)) {
      return *hit;
    }
  }

  auto out = std::make_shared<PreparedMeshColliderHost>();
  out->enabled = true;
  out->solid_offset = in.solid_offset;
  out->friction = clamped_friction;
  out->hash = geom_hash;
  out->vert_pos.resize(pos.size() * 3);
  for (const int64_t i : pos.index_range()) {
    out->vert_pos[i * 3 + 0] = pos[i].x;
    out->vert_pos[i * 3 + 1] = pos[i].y;
    out->vert_pos[i * 3 + 2] = pos[i].z;
  }
  out->tri_indices.resize(corner_tris.size() * 3);
  for (const int64_t i : corner_tris.index_range()) {
    const int3 ct = corner_tris[i];
    out->tri_indices[i * 3 + 0] = corner_verts[ct.x];
    out->tri_indices[i * 3 + 1] = corner_verts[ct.y];
    out->tri_indices[i * 3 + 2] = corner_verts[ct.z];
  }

  if (in.motion_mode != PyroCollisionMotionMode::Static && frame_dt > 1.0e-6f) {
    if (in.previous_mesh != nullptr && in.previous_mesh->verts_num == mesh.verts_num) {
      const Span<float3> prev = in.previous_mesh->vert_positions();
      out->vert_vel.resize(pos.size() * 3);
      const float inv_dt = 1.0f / frame_dt;
      float max_v2 = 0.0f;
      for (const int64_t i : pos.index_range()) {
        const float3 v = (pos[i] - prev[i]) * inv_dt;
        out->vert_vel[i * 3 + 0] = v.x;
        out->vert_vel[i * 3 + 1] = v.y;
        out->vert_vel[i * 3 + 2] = v.z;
        max_v2 = std::max(max_v2, math::length_squared(v));
      }
      if (max_v2 > 1.0e-12f || in.motion_mode == PyroCollisionMotionMode::Animated) {
        out->animated = true;
      }
      else {
        out->vert_vel.clear_and_shrink();
      }
    }
    else {
      const bke::AttributeAccessor attrs = mesh.attributes();
      if (const bke::GAttributeReader vel_r = attrs.lookup("velocity", bke::AttrDomain::Point)) {
        if (vel_r.varray.type().is<float3>()) {
          const VArray<float3> va = vel_r.varray.typed<float3>();
          out->vert_vel.resize(pos.size() * 3);
          for (const int64_t i : pos.index_range()) {
            const float3 v = va[i];
            out->vert_vel[i * 3 + 0] = v.x;
            out->vert_vel[i * 3 + 1] = v.y;
            out->vert_vel[i * 3 + 2] = v.z;
          }
          out->animated = true;
        }
      }
    }
  }
  if (in.motion_mode == PyroCollisionMotionMode::Animated) {
    out->animated = true;
  }

  if (is_strictly_static && out->enabled) {
    std::lock_guard<std::mutex> lock(static_geom_cache_mutex());
    cache_put_bounded(static_mesh_col_cache(), cache_key, std::shared_ptr<const PreparedMeshColliderHost>(out));
  }
  return out;
}

static void cpu_closest_bary(const float3 &p,
                             const float3 &a,
                             const float3 &b,
                             const float3 &c,
                             float &r_b0,
                             float &r_b1,
                             float &r_b2)
{
  const float3 v0 = b - a;
  const float3 v1 = c - a;
  const float3 v2 = p - a;
  const float d00 = math::dot(v0, v0);
  const float d01 = math::dot(v0, v1);
  const float d11 = math::dot(v1, v1);
  const float d20 = math::dot(v2, v0);
  const float d21 = math::dot(v2, v1);
  const float denom = d00 * d11 - d01 * d01;
  if (std::abs(denom) < 1.0e-12f) {
    r_b0 = 1.0f;
    r_b1 = 0.0f;
    r_b2 = 0.0f;
    return;
  }
  const float inv = 1.0f / denom;
  float v = (d11 * d20 - d01 * d21) * inv;
  float w = (d00 * d21 - d01 * d20) * inv;
  v = std::clamp(v, 0.0f, 1.0f);
  w = std::clamp(w, 0.0f, 1.0f);
  if (v + w > 1.0f) {
    const float s = 1.0f / (v + w);
    v *= s;
    w *= s;
  }
  r_b0 = 1.0f - v - w;
  r_b1 = v;
  r_b2 = w;
}

#ifdef WITH_OPENVDB
static uint64_t hash_vdb_grid_signature(const openvdb::GridBase &base)
{
  uint64_t h = 14695981039346656037ULL;
  const uintptr_t gptr = reinterpret_cast<uintptr_t>(&base);
  const openvdb::Index64 active_cnt = base.activeVoxelCount();
  const openvdb::CoordBBox bbox = base.evalActiveVoxelBoundingBox();
  const openvdb::Coord bmin = bbox.min();
  const openvdb::Coord bmax = bbox.max();
  const openvdb::math::Transform &xform = base.transform();
  const openvdb::Vec3d i0 = xform.worldToIndex(openvdb::Vec3d(0.0, 0.0, 0.0));
  const openvdb::Vec3d ix = xform.worldToIndex(openvdb::Vec3d(1.0, 0.0, 0.0)) - i0;
  const openvdb::Vec3d iy = xform.worldToIndex(openvdb::Vec3d(0.0, 1.0, 0.0)) - i0;
  const openvdb::Vec3d iz = xform.worldToIndex(openvdb::Vec3d(0.0, 0.0, 1.0)) - i0;
  const int gclass = int(base.getGridClass());
  h = hash_bytes_fnv(h, &gptr, sizeof(gptr));
  h = hash_bytes_fnv(h, &active_cnt, sizeof(active_cnt));
  h = hash_bytes_fnv(h, &bmin, sizeof(bmin));
  h = hash_bytes_fnv(h, &bmax, sizeof(bmax));
  h = hash_bytes_fnv(h, &i0, sizeof(i0));
  h = hash_bytes_fnv(h, &ix, sizeof(ix));
  h = hash_bytes_fnv(h, &iy, sizeof(iy));
  h = hash_bytes_fnv(h, &iz, sizeof(iz));
  h = hash_bytes_fnv(h, &gclass, sizeof(gclass));

  if (base.isType<openvdb::FloatGrid>()) {
    const auto &fg = static_cast<const openvdb::FloatGrid &>(base);
    const float bg = fg.background();
    const uintptr_t tptr = reinterpret_cast<uintptr_t>(&fg.tree());
    h = hash_bytes_fnv(h, &bg, sizeof(bg));
    h = hash_bytes_fnv(h, &tptr, sizeof(tptr));
    const size_t nleaf = fg.tree().leafCount();
    const size_t step = std::max<size_t>(1, nleaf / 32);
    size_t idx = 0;
    for (auto it = fg.tree().cbeginLeaf(); it; ++it, ++idx) {
      if ((idx % step) == 0) {
        const openvdb::Coord org = it->origin();
        const float v0 = it->getValue(openvdb::Index(0));
        const float vm = it->getValue(openvdb::Index(255));
        h = hash_bytes_fnv(h, &org, sizeof(org));
        h = hash_bytes_fnv(h, &v0, sizeof(v0));
        h = hash_bytes_fnv(h, &vm, sizeof(vm));
      }
    }
  }
  else if (base.isType<openvdb::Vec3SGrid>()) {
    const auto &vg = static_cast<const openvdb::Vec3SGrid &>(base);
    const uintptr_t tptr = reinterpret_cast<uintptr_t>(&vg.tree());
    h = hash_bytes_fnv(h, &tptr, sizeof(tptr));
    const size_t nleaf = vg.tree().leafCount();
    const size_t step = std::max<size_t>(1, nleaf / 32);
    size_t idx = 0;
    for (auto it = vg.tree().cbeginLeaf(); it; ++it, ++idx) {
      if ((idx % step) == 0) {
        const openvdb::Coord org = it->origin();
        const openvdb::Vec3s v0 = it->getValue(openvdb::Index(0));
        h = hash_bytes_fnv(h, &org, sizeof(org));
        h = hash_bytes_fnv(h, &v0, sizeof(v0));
      }
    }
  }
  return h;
}
#endif

static std::shared_ptr<const PreparedMeshColliderHost> prepare_volume_collider(
    const PyroColliderInput &in)
{
  if (!in.enabled || in.volume == nullptr || BKE_volume_num_grids(in.volume) <= 0) {
    return std::make_shared<PreparedMeshColliderHost>();
  }
#ifdef WITH_OPENVDB
  const Volume *vol = in.volume;
  const bke::VolumeGridData *sdf_gd = nullptr;
  static const char *const kPrefNames[] = {
      "collision", "surface", "sdf", "distance", "phi", "density"};
  for (const char *name : kPrefNames) {
    if (const bke::VolumeGridData *gd = BKE_volume_grid_find(vol, name)) {
      bke::VolumeTreeAccessToken tok;
      if (gd->grid(tok).isType<openvdb::FloatGrid>()) {
        sdf_gd = gd;
        break;
      }
    }
  }
  if (sdf_gd == nullptr) {
    const int n_grids = BKE_volume_num_grids(vol);
    for (int i = 0; i < n_grids; ++i) {
      if (const bke::VolumeGridData *gd = BKE_volume_grid_get(vol, i)) {
        bke::VolumeTreeAccessToken tok;
        if (gd->grid(tok).isType<openvdb::FloatGrid>()) {
          sdf_gd = gd;
          break;
        }
      }
    }
  }
  if (sdf_gd == nullptr) {
    return std::make_shared<PreparedMeshColliderHost>();
  }

  bke::VolumeTreeAccessToken sdf_tok;
  const openvdb::FloatGrid &sdf_vdb = static_cast<const openvdb::FloatGrid &>(
      sdf_gd->grid(sdf_tok));
  openvdb::CoordBBox bbox = sdf_vdb.evalActiveVoxelBoundingBox();
  if (bbox.empty()) {
    return std::make_shared<PreparedMeshColliderHost>();
  }

  const bke::VolumeGridData *vg = nullptr;
  if (in.motion_mode != PyroCollisionMotionMode::Static) {
    vg = BKE_volume_grid_find(vol, "vel");
    if (vg == nullptr) {
      vg = BKE_volume_grid_find(vol, "velocity");
    }
  }
  const float clamped_friction = std::clamp(in.friction, 0.0f, 1.0f);
  const bool is_strictly_static =
      (in.motion_mode == PyroCollisionMotionMode::Static) ||
      (in.motion_mode == PyroCollisionMotionMode::Auto && vg == nullptr);

  uint64_t cache_key = 0;
  if (is_strictly_static) {
    const uintptr_t vol_ptr = reinterpret_cast<uintptr_t>(vol);
    const uint64_t sig = hash_vdb_grid_signature(sdf_vdb);
    cache_key = 14695981039346656037ULL;
    cache_key = hash_bytes_fnv(cache_key, &vol_ptr, sizeof(vol_ptr));
    cache_key = hash_bytes_fnv(cache_key, &sig, sizeof(sig));
    cache_key = hash_bytes_fnv(cache_key, &in.solid_offset, sizeof(in.solid_offset));
    cache_key = hash_bytes_fnv(cache_key, &clamped_friction, sizeof(clamped_friction));
    std::lock_guard<std::mutex> lock(static_geom_cache_mutex());
    if (const auto *hit = static_vol_col_cache().lookup_ptr(cache_key)) {
      return *hit;
    }
  }

  bbox.expand(2);

  const openvdb::Coord dims = bbox.dim();
  const int sx = std::max(1, (dims.x() + 191) / 192);
  const int sy = std::max(1, (dims.y() + 191) / 192);
  const int sz = std::max(1, (dims.z() + 191) / 192);
  const int nx = std::max(2, (dims.x() - 1 + sx - 1) / sx + 1);
  const int ny = std::max(2, (dims.y() - 1 + sy - 1) / sy + 1);
  const int nz = std::max(2, (dims.z() - 1 + sz - 1) / sz + 1);
  const openvdb::Coord cmin = bbox.min();

  const openvdb::Vec3d vs = sdf_vdb.voxelSize();
  const float vdb_dx = float(std::max({vs.x(), vs.y(), vs.z(), 1.0e-4}));

  const openvdb::math::Transform &xform = sdf_vdb.transform();
  const openvdb::Vec3d i0 = xform.worldToIndex(openvdb::Vec3d(0.0, 0.0, 0.0));
  const openvdb::Vec3d ix = xform.worldToIndex(openvdb::Vec3d(1.0, 0.0, 0.0)) - i0;
  const openvdb::Vec3d iy = xform.worldToIndex(openvdb::Vec3d(0.0, 1.0, 0.0)) - i0;
  const openvdb::Vec3d iz = xform.worldToIndex(openvdb::Vec3d(0.0, 0.0, 1.0)) - i0;

  auto out = std::make_shared<PreparedMeshColliderHost>();
  out->enabled = true;
  out->is_volume = true;
  out->solid_offset = in.solid_offset;
  out->friction = clamped_friction;
  out->vol_nx = nx;
  out->vol_ny = ny;
  out->vol_nz = nz;
  out->vol_voxel_size = vdb_dx * float(std::max({sx, sy, sz}));
  out->vol_w2i[0] = float(ix.x() / double(sx));
  out->vol_w2i[1] = float(iy.x() / double(sx));
  out->vol_w2i[2] = float(iz.x() / double(sx));
  out->vol_w2i[3] = float((i0.x() - double(cmin.x())) / double(sx));
  out->vol_w2i[4] = float(ix.y() / double(sy));
  out->vol_w2i[5] = float(iy.y() / double(sy));
  out->vol_w2i[6] = float(iz.y() / double(sy));
  out->vol_w2i[7] = float((i0.y() - double(cmin.y())) / double(sy));
  out->vol_w2i[8] = float(ix.z() / double(sz));
  out->vol_w2i[9] = float(iy.z() / double(sz));
  out->vol_w2i[10] = float(iz.z() / double(sz));
  out->vol_w2i[11] = float((i0.z() - double(cmin.z())) / double(sz));

  const size_t n_vox = size_t(nx) * size_t(ny) * size_t(nz);
  out->vol_sdf.resize(int64_t(n_vox));

  std::mutex min_mtx;
  float min_val = FLT_MAX;
  threading::parallel_for(IndexRange(nz), 2, [&](const IndexRange range) {
    const auto acc = sdf_vdb.getConstAccessor();
    float local_min = FLT_MAX;
    for (const int64_t kz : range) {
      const int gz_vdb = cmin.z() + int(kz) * sz;
      for (int ky = 0; ky < ny; ++ky) {
        const int gy_vdb = cmin.y() + ky * sy;
        for (int kx = 0; kx < nx; ++kx) {
          const int gx_vdb = cmin.x() + kx * sx;
          const float val = acc.getValue(openvdb::Coord(gx_vdb, gy_vdb, gz_vdb));
          local_min = std::min(local_min, val);
          out->vol_sdf[(size_t(kz) * ny + ky) * nx + kx] = val;
        }
      }
    }
    std::lock_guard<std::mutex> lock(min_mtx);
    min_val = std::min(min_val, local_min);
  });

  const bool is_levelset = (sdf_vdb.getGridClass() == openvdb::GRID_LEVEL_SET) ||
                           (min_val < -1.0e-5f);
  if (!is_levelset) {
    for (float &v : out->vol_sdf) {
      v = (0.5f - v) * vdb_dx;
    }
    out->vol_bg_phi = 0.5f * vdb_dx;
  }
  else {
    out->vol_bg_phi = (sdf_vdb.background() > 1.0e-5f) ? float(sdf_vdb.background()) : vdb_dx;
  }

  if (vg != nullptr) {
    bke::VolumeTreeAccessToken vtok;
    const openvdb::GridBase &vbase = vg->grid(vtok);
    if (vbase.isType<openvdb::Vec3SGrid>()) {
      const openvdb::Vec3SGrid &vel_vdb = static_cast<const openvdb::Vec3SGrid &>(vbase);
      out->vol_vel.resize(int64_t(n_vox * 3));
      out->vol_has_vel = true;
      out->animated = true;
      threading::parallel_for(IndexRange(nz), 2, [&](const IndexRange range) {
        const auto vacc = vel_vdb.getConstAccessor();
        const openvdb::tools::GridSampler<openvdb::Vec3SGrid::ConstAccessor,
                                            openvdb::tools::BoxSampler>
            vsampler(vacc, vel_vdb.transform());
        for (const int64_t kz : range) {
          const int gz_vdb = cmin.z() + int(kz) * sz;
          for (int ky = 0; ky < ny; ++ky) {
            const int gy_vdb = cmin.y() + ky * sy;
            for (int kx = 0; kx < nx; ++kx) {
              const int gx_vdb = cmin.x() + kx * sx;
              const openvdb::Vec3d wp = xform.indexToWorld(
                  openvdb::Vec3d(gx_vdb, gy_vdb, gz_vdb));
              const openvdb::Vec3s vv = vsampler.wsSample(wp);
              const size_t idx3 = ((size_t(kz) * ny + ky) * nx + kx) * 3;
              out->vol_vel[idx3 + 0] = vv.x();
              out->vol_vel[idx3 + 1] = vv.y();
              out->vol_vel[idx3 + 2] = vv.z();
            }
          }
        }
      });
    }
  }
  if (in.motion_mode == PyroCollisionMotionMode::Animated) {
    out->animated = true;
  }

  uint64_t h = 14695981039346656037ULL;
  h = hash_bytes_fnv(h, &out->vol_nx, sizeof(int) * 3);
  h = hash_bytes_fnv(h, out->vol_w2i, sizeof(out->vol_w2i));
  const int64_t hstride = std::max<int64_t>(1, out->vol_sdf.size() / 512);
  for (int64_t i = 0; i < out->vol_sdf.size(); i += hstride) {
    h = hash_bytes_fnv(h, &out->vol_sdf[i], sizeof(float));
  }
  out->hash = h;

  if (is_strictly_static && out->enabled) {
    std::lock_guard<std::mutex> lock(static_geom_cache_mutex());
    cache_put_bounded(static_vol_col_cache(), cache_key, std::shared_ptr<const PreparedMeshColliderHost>(out));
  }
  return out;
#else
  UNUSED_VARS(in);
  return std::make_shared<PreparedMeshColliderHost>();
#endif
}

static uint64_t hash_geometry_source_input(const PyroSourceInput &src)
{
  uint64_t h = 14695981039346656037ULL;
  const int shape_i = int(src.shape);
  h = hash_bytes_fnv(h, &shape_i, sizeof(shape_i));
  if (src.shape == PyroShapeType::Mesh && src.mesh != nullptr) {
    const uintptr_t mptr = reinterpret_cast<uintptr_t>(src.mesh);
    const Mesh &mesh = *src.mesh;
    const Span<float3> pos = mesh.vert_positions();
    const Span<int> corner_verts = mesh.corner_verts();
    const Span<int3> corner_tris = mesh.corner_tris();
    const uint64_t msig = hash_mesh_geometry_signature(mesh, pos, corner_verts, corner_tris);
    h = hash_bytes_fnv(h, &mptr, sizeof(mptr));
    h = hash_bytes_fnv(h, &msig, sizeof(msig));
    const bke::AttributeAccessor attrs = mesh.attributes();
    if (const bke::GAttributeReader vr = attrs.lookup("velocity", bke::AttrDomain::Point)) {
      if (vr.varray.type().is<float3>()) {
        const uint8_t has_v = 1;
        h = hash_bytes_fnv(h, &has_v, sizeof(has_v));
        const VArray<float3> va = vr.varray.typed<float3>();
        const int64_t stride = std::max<int64_t>(1, pos.size() / 256);
        for (int64_t i = 0; i < pos.size(); i += stride) {
          const float3 v = va[i];
          h = hash_bytes_fnv(h, &v, sizeof(float3));
        }
      }
    }
  }
  else if (src.shape == PyroShapeType::PointCloud && src.pointcloud != nullptr) {
    const uintptr_t pptr = reinterpret_cast<uintptr_t>(src.pointcloud);
    const PointCloud &pc = *src.pointcloud;
    const Span<float3> pts = pc.positions();
    h = hash_bytes_fnv(h, &pptr, sizeof(pptr));
    h = hash_bytes_fnv(h, &pc.totpoint, sizeof(pc.totpoint));
    const int64_t stride = std::max<int64_t>(1, pts.size() / 256);
    for (int64_t i = 0; i < pts.size(); i += stride) {
      h = hash_bytes_fnv(h, &pts[i], sizeof(float3));
    }
    if (!pts.is_empty()) {
      const float3 &last_p = pts.last();
      h = hash_bytes_fnv(h, &last_p, sizeof(float3));
    }
    const bke::AttributeAccessor attrs = pc.attributes();
    auto mix_float_attr = [&](const char *name) {
      if (const bke::GAttributeReader r = attrs.lookup(name, bke::AttrDomain::Point)) {
        if (r.varray.type().is<float>()) {
          const VArray<float> va = r.varray.typed<float>();
          const uint8_t present = 1;
          h = hash_bytes_fnv(h, &present, sizeof(present));
          for (int64_t i = 0; i < pts.size(); i += stride) {
            const float val = va[i];
            h = hash_bytes_fnv(h, &val, sizeof(float));
          }
          return;
        }
      }
      const uint8_t present = 0;
      h = hash_bytes_fnv(h, &present, sizeof(present));
    };
    mix_float_attr("pscale");
    mix_float_attr("radius");
    mix_float_attr("density");
    mix_float_attr("temperature");
    mix_float_attr("fuel");
    mix_float_attr("flame");
    if (const bke::GAttributeReader r = attrs.lookup("velocity", bke::AttrDomain::Point)) {
      if (r.varray.type().is<float3>()) {
        const VArray<float3> va = r.varray.typed<float3>();
        const uint8_t present = 1;
        h = hash_bytes_fnv(h, &present, sizeof(present));
        for (int64_t i = 0; i < pts.size(); i += stride) {
          const float3 val = va[i];
          h = hash_bytes_fnv(h, &val, sizeof(float3));
        }
      }
    }
  }
  else if (src.shape == PyroShapeType::Volume && src.volume != nullptr) {
#ifdef WITH_OPENVDB
    const uintptr_t vptr = reinterpret_cast<uintptr_t>(src.volume);
    const int n_grids = BKE_volume_num_grids(src.volume);
    h = hash_bytes_fnv(h, &vptr, sizeof(vptr));
    h = hash_bytes_fnv(h, &n_grids, sizeof(n_grids));
    static const char *const kNames[] = {"density", "temperature", "fuel", "flame", "vel"};
    for (const char *name : kNames) {
      if (const bke::VolumeGridData *gd = BKE_volume_grid_find(src.volume, name)) {
        bke::VolumeTreeAccessToken tok;
        const uint64_t gsig = hash_vdb_grid_signature(gd->grid(tok));
        h = hash_bytes_fnv(h, &gsig, sizeof(gsig));
      }
      else {
        const uint64_t zero = 0;
        h = hash_bytes_fnv(h, &zero, sizeof(zero));
      }
    }
#endif
  }
  return h;
}

static std::shared_ptr<const PreparedDenseBatchHost> evaluate_geometry_source(
    const PyroSourceInput &src, const PyroSolverSettings &settings)
{
  const float dx = std::max(settings.voxel_size, 1.0e-5f);
  const float inv_dx = 1.0f / dx;
  const float3 orig = settings.domain_min;
  const uint32_t seed_u = uint32_t(int(src.seed * 131.0f) + 17);
  const bool animated_noise = (src.noise_amount > 0.0f) && (std::abs(src.noise_speed) > 1.0e-9f);

  const uint64_t geom_sig = hash_geometry_source_input(src);
  uint64_t batch_key = 14695981039346656037ULL;
  batch_key = hash_bytes_fnv(batch_key, &geom_sig, sizeof(geom_sig));
  batch_key = hash_bytes_fnv(batch_key, &dx, sizeof(dx));
  batch_key = hash_bytes_fnv(batch_key, &settings.domain_min, sizeof(float3));
  batch_key = hash_bytes_fnv(batch_key, &settings.domain_max, sizeof(float3));
  batch_key = hash_bytes_fnv(batch_key, &settings.clip_to_domain, sizeof(bool));
  const int mode_i = int(src.mode);
  batch_key = hash_bytes_fnv(batch_key, &mode_i, sizeof(mode_i));
  batch_key = hash_bytes_fnv(batch_key, &src.continuous, sizeof(src.continuous));
  batch_key = hash_bytes_fnv(batch_key, &src.center, sizeof(float3));
  batch_key = hash_bytes_fnv(batch_key, &src.density, sizeof(float));
  batch_key = hash_bytes_fnv(batch_key, &src.temperature, sizeof(float));
  batch_key = hash_bytes_fnv(batch_key, &src.fuel, sizeof(float));
  batch_key = hash_bytes_fnv(batch_key, &src.flame, sizeof(float));
  batch_key = hash_bytes_fnv(batch_key, &src.divergence, sizeof(float));
  batch_key = hash_bytes_fnv(batch_key, &src.velocity, sizeof(float3));
  batch_key = hash_bytes_fnv(batch_key, &src.radial_speed, sizeof(float));
  batch_key = hash_bytes_fnv(batch_key, &src.noise_amount, sizeof(float));
  batch_key = hash_bytes_fnv(batch_key, &src.noise_scale, sizeof(float));
  batch_key = hash_bytes_fnv(batch_key, &src.noise_speed, sizeof(float));
  batch_key = hash_bytes_fnv(batch_key, &src.seed, sizeof(float));
  batch_key = hash_bytes_fnv(batch_key, &src.falloff, sizeof(float));
  batch_key = hash_bytes_fnv(batch_key, &src.shell_thickness, sizeof(float));
  if (animated_noise) {
    batch_key = hash_bytes_fnv(batch_key, &settings.simulation_time, sizeof(float));
  }

  if (!animated_noise) {
    std::lock_guard<std::mutex> lock(static_geom_cache_mutex());
    if (const auto *hit = static_source_batch_cache().lookup_ptr(batch_key)) {
      return *hit;
    }
  }

  auto batch = std::make_shared<PreparedDenseBatchHost>();
  batch->mode = int(src.mode);
  batch->continuous = src.continuous;

  auto in_dom_cell = [&](const int gx, const int gy, const int gz) {
    if (!settings.clip_to_domain) {
      return true;
    }
    const float3 p = orig + float3(gx + 0.5f, gy + 0.5f, gz + 0.5f) * dx;
    return p.x >= settings.domain_min.x && p.x <= settings.domain_max.x &&
           p.y >= settings.domain_min.y && p.y <= settings.domain_max.y &&
           p.z >= settings.domain_min.z && p.z <= settings.domain_max.z;
  };

  auto push_voxel = [&](const int gx,
                        const int gy,
                        const int gz,
                        const float3 &pos,
                        const float w,
                        const float3 &extra_vel,
                        const float d_mul = 1.0f,
                        const float t_mul = 1.0f,
                        const float fu_mul = 1.0f,
                        const float fl_mul = 1.0f) {
    if (w <= 1.0e-5f || !in_dom_cell(gx, gy, gz)) {
      return;
    }
    float nw = w;
    if (src.noise_amount > 0.0f) {
      const float n = cpu_fbm3(pos.x * src.noise_scale + settings.simulation_time * src.noise_speed,
                               pos.y * src.noise_scale,
                               pos.z * src.noise_scale,
                               3,
                               0.5f,
                               seed_u);
      nw *= std::max(0.0f, 1.0f + src.noise_amount * (2.0f * n));
    }
    if (nw <= 1.0e-5f) {
      return;
    }
    batch->gx.append(gx);
    batch->gy.append(gy);
    batch->gz.append(gz);
    batch->density.append(src.density * d_mul * nw);
    batch->temperature.append(src.temperature * t_mul * nw);
    batch->fuel.append(src.fuel * fu_mul * nw);
    batch->flame.append(src.flame * fl_mul * nw);
    batch->divergence.append(src.divergence * nw);

    const float3 dvec = pos - src.center;
    const float rlen = math::length(dvec);
    const float3 rdir = (rlen > 1.0e-5f) ? (dvec / rlen) : float3(0.0f);
    const float3 v = (src.velocity + extra_vel + rdir * src.radial_speed) * nw;
    batch->vx.append(v.x);
    batch->vy.append(v.y);
    batch->vz.append(v.z);
  };

  if (src.shape == PyroShapeType::Mesh && src.mesh != nullptr && src.mesh->verts_num > 0 &&
      src.mesh->faces_num > 0)
  {
    uint64_t vox_key = 14695981039346656037ULL;
    vox_key = hash_bytes_fnv(vox_key, &geom_sig, sizeof(geom_sig));
    vox_key = hash_bytes_fnv(vox_key, &dx, sizeof(dx));
    vox_key = hash_bytes_fnv(vox_key, &settings.domain_min, sizeof(float3));
    vox_key = hash_bytes_fnv(vox_key, &settings.domain_max, sizeof(float3));
    vox_key = hash_bytes_fnv(vox_key, &settings.clip_to_domain, sizeof(bool));
    vox_key = hash_bytes_fnv(vox_key, &src.shell_thickness, sizeof(float));
    vox_key = hash_bytes_fnv(vox_key, &src.falloff, sizeof(float));

    std::shared_ptr<const CachedMeshSourceVoxels> cached_vox;
    {
      std::lock_guard<std::mutex> lock(static_geom_cache_mutex());
      if (const auto *hit = static_mesh_src_vox_cache().lookup_ptr(vox_key)) {
        cached_vox = *hit;
      }
    }

    if (!cached_vox) {
      auto built = std::make_shared<CachedMeshSourceVoxels>();
      const Mesh &mesh = *src.mesh;
      const Span<float3> pos = mesh.vert_positions();
      const Span<int> corner_verts = mesh.corner_verts();
      const Span<int3> corner_tris = mesh.corner_tris();
      if (!corner_tris.is_empty()) {
        Array<int3> tris(corner_tris.size());
        for (const int64_t ti : corner_tris.index_range()) {
          const int3 ct = corner_tris[ti];
          tris[ti] = int3(corner_verts[ct.x], corner_verts[ct.y], corner_verts[ct.z]);
        }
        float3 bmin(1.0e30f), bmax(-1.0e30f);
        for (const float3 &p : pos) {
          bmin = math::min(bmin, p);
          bmax = math::max(bmax, p);
        }
        const float pad = std::max(src.shell_thickness, dx * 2.0f);
        bmin -= float3(pad);
        bmax += float3(pad);

        BVHTree *tree = BLI_bvhtree_new(int(tris.size()), 0.0f, 4, 6);
        for (const int64_t ti : tris.index_range()) {
          const int3 tri = tris[ti];
          float coords[9] = {pos[tri.x].x,
                             pos[tri.x].y,
                             pos[tri.x].z,
                             pos[tri.y].x,
                             pos[tri.y].y,
                             pos[tri.y].z,
                             pos[tri.z].x,
                             pos[tri.z].y,
                             pos[tri.z].z};
          BLI_bvhtree_insert(tree, int(ti), coords, 3);
        }
        BLI_bvhtree_balance(tree);
        CpuBvhData bvh_d{pos, tris};

        Vector<float3> vert_vel;
        const bke::AttributeAccessor attrs = mesh.attributes();
        if (const bke::GAttributeReader vr = attrs.lookup("velocity", bke::AttrDomain::Point)) {
          if (vr.varray.type().is<float3>()) {
            const VArray<float3> va = vr.varray.typed<float3>();
            vert_vel.resize(pos.size());
            for (const int64_t i : pos.index_range()) {
              vert_vel[i] = va[i];
            }
          }
        }

        const int gx0 = int(std::floor((bmin.x - orig.x) * inv_dx));
        const int gy0 = int(std::floor((bmin.y - orig.y) * inv_dx));
        const int gz0 = int(std::floor((bmin.z - orig.z) * inv_dx));
        const int gx1 = int(std::ceil((bmax.x - orig.x) * inv_dx));
        const int gy1 = int(std::ceil((bmax.y - orig.y) * inv_dx));
        const int gz1 = int(std::ceil((bmax.z - orig.z) * inv_dx));

        const int nz = std::max(gz1 - gz0 + 1, 0);
        std::mutex append_mtx;
        threading::parallel_for(IndexRange(nz), 1, [&](const IndexRange range) {
          CachedMeshSourceVoxels local;
          for (const int64_t kz : range) {
            const int gz = gz0 + int(kz);
            for (int gy = gy0; gy <= gy1; ++gy) {
              for (int gx = gx0; gx <= gx1; ++gx) {
                if (!in_dom_cell(gx, gy, gz)) {
                  continue;
                }
                const float3 p = orig + float3(gx + 0.5f, gy + 0.5f, gz + 0.5f) * dx;
                BVHTreeNearest nearest{};
                nearest.index = -1;
                nearest.dist_sq = FLT_MAX;
                BLI_bvhtree_find_nearest(tree, p, &nearest, cpu_nearest_tri_cb, &bvh_d);
                if (nearest.index < 0) {
                  continue;
                }
                float dist = std::sqrt(std::max(nearest.dist_sq, 0.0f));
                const int p0 = cpu_ray_parity_count(*tree, bvh_d, p, float3(1.0f, 0.137f, 0.293f));
                const int p1 = cpu_ray_parity_count(*tree, bvh_d, p, float3(-0.311f, 1.0f, -0.179f));
                const bool inside = (p0 + p1) >= 1;

                float w = 0.0f;
                if (src.shell_thickness > 1.0e-5f) {
                  if (dist <= src.shell_thickness) {
                    w = 1.0f - cpu_smoothstep(src.shell_thickness * (1.0f - src.falloff),
                                              src.shell_thickness,
                                              dist);
                  }
                }
                else {
                  if (inside) {
                    const float band = std::max(src.falloff * pad, dx);
                    w = cpu_smoothstep(0.0f, band, dist + 0.5f * dx);
                  }
                  else if (dist < 0.75f * dx) {
                    w = 1.0f - dist / (0.75f * dx);
                  }
                }
                if (w <= 1.0e-4f) {
                  continue;
                }
                float3 mv(0.0f);
                if (!vert_vel.is_empty()) {
                  const int3 tri = tris[nearest.index];
                  mv = (vert_vel[tri.x] + vert_vel[tri.y] + vert_vel[tri.z]) * (1.0f / 3.0f);
                }
                local.gx.append(gx);
                local.gy.append(gy);
                local.gz.append(gz);
                local.w.append(w);
                local.mvx.append(mv.x);
                local.mvy.append(mv.y);
                local.mvz.append(mv.z);
              }
            }
          }
          if (!local.gx.is_empty()) {
            std::lock_guard<std::mutex> lock(append_mtx);
            built->gx.extend(local.gx);
            built->gy.extend(local.gy);
            built->gz.extend(local.gz);
            built->w.extend(local.w);
            built->mvx.extend(local.mvx);
            built->mvy.extend(local.mvy);
            built->mvz.extend(local.mvz);
          }
        });

        BLI_bvhtree_free(tree);
      }
      cached_vox = built;
      std::lock_guard<std::mutex> lock(static_geom_cache_mutex());
      cache_put_bounded(static_mesh_src_vox_cache(), vox_key, cached_vox);
    }

    for (const int64_t i : cached_vox->gx.index_range()) {
      const float3 p =
          orig + float3(cached_vox->gx[i] + 0.5f, cached_vox->gy[i] + 0.5f, cached_vox->gz[i] + 0.5f) * dx;
      push_voxel(cached_vox->gx[i],
                 cached_vox->gy[i],
                 cached_vox->gz[i],
                 p,
                 cached_vox->w[i],
                 float3(cached_vox->mvx[i], cached_vox->mvy[i], cached_vox->mvz[i]));
    }
  }
  else if (src.shape == PyroShapeType::PointCloud && src.pointcloud != nullptr &&
           src.pointcloud->totpoint > 0)
  {
    const PointCloud &pc = *src.pointcloud;
    const Span<float3> pts = pc.positions();
    const bke::AttributeAccessor attrs = pc.attributes();
    const VArray<float> rad_va = attrs.contains("pscale") ?
                                     *attrs.lookup_or_default<float>(
                                         "pscale", bke::AttrDomain::Point, dx * 2.5f) :
                                     *attrs.lookup_or_default<float>(
                                         "radius", bke::AttrDomain::Point, dx * 2.5f);
    const VArray<float> d_va = *attrs.lookup_or_default<float>(
        "density", bke::AttrDomain::Point, 1.0f);
    const VArray<float> t_va = *attrs.lookup_or_default<float>(
        "temperature", bke::AttrDomain::Point, 1.0f);
    const VArray<float> fu_va = *attrs.lookup_or_default<float>(
        "fuel", bke::AttrDomain::Point, 1.0f);
    const VArray<float> fl_va = *attrs.lookup_or_default<float>(
        "flame", bke::AttrDomain::Point, 1.0f);
    const VArray<float3> v_va = *attrs.lookup_or_default<float3>(
        "velocity", bke::AttrDomain::Point, float3(0.0f));

    for (const int64_t pi : pts.index_range()) {
      const float3 &p0 = pts[pi];
      const float r = std::max(rad_va[pi], dx * 0.75f);
      const float inv_r = 1.0f / r;
      const int gx0 = int(std::floor((p0.x - r - orig.x) * inv_dx));
      const int gy0 = int(std::floor((p0.y - r - orig.y) * inv_dx));
      const int gz0 = int(std::floor((p0.z - r - orig.z) * inv_dx));
      const int gx1 = int(std::ceil((p0.x + r - orig.x) * inv_dx));
      const int gy1 = int(std::ceil((p0.y + r - orig.y) * inv_dx));
      const int gz1 = int(std::ceil((p0.z + r - orig.z) * inv_dx));
      for (int gz = gz0; gz <= gz1; ++gz) {
        for (int gy = gy0; gy <= gy1; ++gy) {
          for (int gx = gx0; gx <= gx1; ++gx) {
            const float3 cp = orig + float3(gx + 0.5f, gy + 0.5f, gz + 0.5f) * dx;
            const float dnorm = math::length(cp - p0) * inv_r;
            if (dnorm >= 1.0f) {
              continue;
            }
            const float w = 1.0f - cpu_smoothstep(1.0f - std::clamp(src.falloff, 0.05f, 0.95f), 1.0f, dnorm);
            push_voxel(gx, gy, gz, cp, w, v_va[pi], d_va[pi], t_va[pi], fu_va[pi], fl_va[pi]);
          }
        }
      }
    }
  }
  else if (src.shape == PyroShapeType::Volume && src.volume != nullptr) {
#ifdef WITH_OPENVDB
    const Volume *vol = src.volume;
    const bke::VolumeGridData *dg = BKE_volume_grid_find(vol, "density");
    const bke::VolumeGridData *tg = BKE_volume_grid_find(vol, "temperature");
    const bke::VolumeGridData *fug = BKE_volume_grid_find(vol, "fuel");
    const bke::VolumeGridData *flg = BKE_volume_grid_find(vol, "flame");
    const bke::VolumeGridData *vg = BKE_volume_grid_find(vol, "vel");
    const bke::VolumeGridData *primary = dg ? dg : (tg ? tg : (fug ? fug : flg));
    if (primary != nullptr) {
      PyroSparseMacGrid tmp_grid;
      tmp_grid.configure_transform(dx, settings.domain_min, settings.domain_max, 0, settings.clip_to_domain);
      Vector<int3> vdb_tiles;
      if (dg) {
        tmp_grid.gather_active_vdb_tiles(vol, "density", vdb_tiles);
      }
      if (tg) {
        tmp_grid.gather_active_vdb_tiles(vol, "temperature", vdb_tiles);
      }
      if (fug) {
        tmp_grid.gather_active_vdb_tiles(vol, "fuel", vdb_tiles);
      }
      if (!vdb_tiles.is_empty()) {
        tmp_grid.activate_tiles(vdb_tiles, 0);
        if (dg) {
          tmp_grid.import_scalar_vdb(vol, "density", tmp_grid.density, 0.0f);
        }
        if (tg) {
          tmp_grid.import_scalar_vdb(vol, "temperature", tmp_grid.temperature, 0.0f);
        }
        if (fug) {
          tmp_grid.import_scalar_vdb(vol, "fuel", tmp_grid.fuel, 0.0f);
        }
        if (flg) {
          tmp_grid.import_scalar_vdb(vol, "flame", tmp_grid.flame, 0.0f);
        }
        if (vg) {
          tmp_grid.import_mac_velocity_vdb(vol, "vel");
        }
        for (int t = 0; t < tmp_grid.num_tiles; ++t) {
          const int3 tc = tmp_grid.tile_coords[t];
          const int64_t base = int64_t(t) << 9;
          for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
            const int64_t cid = base + loc;
            const float dv = tmp_grid.density[cid];
            const float tv = tmp_grid.temperature[cid];
            const float fuv = tmp_grid.fuel[cid];
            const float flv = tmp_grid.flame[cid];
            if (dv <= 1.0e-5f && tv <= 1.0e-5f && fuv <= 1.0e-5f && flv <= 1.0e-5f) {
              continue;
            }
            const int gx = (tc.x << 3) + (loc & 7);
            const int gy = (tc.y << 3) + ((loc >> 3) & 7);
            const int gz = (tc.z << 3) + ((loc >> 6) & 7);
            const float3 p = tmp_grid.cell_center_world(gx, gy, gz);
            push_voxel(gx,
                       gy,
                       gz,
                       p,
                       1.0f,
                       float3(tmp_grid.vel[0][cid], tmp_grid.vel[1][cid], tmp_grid.vel[2][cid]),
                       dv,
                       tv,
                       fuv,
                       flv);
          }
        }
      }
    }
#endif
  }

  if (!animated_noise) {
    std::lock_guard<std::mutex> lock(static_geom_cache_mutex());
    cache_put_bounded(static_source_batch_cache(), batch_key, std::shared_ptr<const PreparedDenseBatchHost>(batch));
  }
  return batch;
}

/* -------------------------------------------------------------------- */
/* TBB CPU Fallback Solver (Exact Parity with CUDA Sparse Engine)       */
/* -------------------------------------------------------------------- */

struct CpuPyroSession {
  bool has_state = false;
  PyroSolverSettings last_settings = {};
  PyroSparseMacGrid grid;
  std::vector<int32_t> flat_tile_coords;
};

static std::mutex &cpu_session_mutex()
{
  static std::mutex *mtx = new std::mutex();
  return *mtx;
}

static Map<uint64_t, std::unique_ptr<CpuPyroSession>> &cpu_sessions()
{
  static auto *m = new Map<uint64_t, std::unique_ptr<CpuPyroSession>>();
  return *m;
}

static CpuPyroSession &get_or_create_cpu_session(const uint64_t key)
{
  auto &m = cpu_sessions();
  if (auto *ptr = m.lookup_ptr(key)) {
    return **ptr;
  }
  auto s = std::make_unique<CpuPyroSession>();
  CpuPyroSession &ref = *s;
  m.add(key, std::move(s));
  return ref;
}

static bool cpu_cell_in_domain(const PyroSparseMacGrid &g,
                               const int gx,
                               const int gy,
                               const int gz)
{
  if (!g.clip_to_domain) {
    return true;
  }
  return gx >= g.domain_min_cell.x && gx < g.domain_max_cell.x && gy >= g.domain_min_cell.y &&
         gy < g.domain_max_cell.y && gz >= g.domain_min_cell.z && gz < g.domain_max_cell.z;
}

static float cpu_ground_phi(const PyroSolverSettings &s,
                            const PyroSparseMacGrid &g,
                            const int gx,
                            const int gy,
                            const int gz)
{
  if (!s.ground_collision) {
    return 1.0e6f;
  }
  const int c = (s.ground_axis == 1) ? gy : ((s.ground_axis == 0) ? gx : gz);
  const float pos = g.origin[s.ground_axis] + (float(c) + 0.5f) * g.dx;
  return pos - s.ground_height;
}

static void cpu_finalize_collider_faces(const PyroSolverSettings &s,
                                        PyroSparseMacGrid &g,
                                        const float fric_blend)
{
  if (g.num_tiles == 0) {
    return;
  }
  threading::parallel_for(IndexRange(g.num_tiles), 4, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int3 tc = g.tile_coords[t];
      const int64_t base = t << 9;
      for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
        const int gx = (tc.x << 3) + (loc & 7);
        const int gy = (tc.y << 3) + ((loc >> 3) & 7);
        const int gz = (tc.z << 3) + ((loc >> 6) & 7);
        const int64_t cid = base + loc;
        const bool in_c = cpu_cell_in_domain(g, gx, gy, gz);
        const float phi_c = g.phi_solid[cid];
        const bool solid_c = in_c && (phi_c <= 0.0f);
        if (solid_c) {
          g.density[cid] = 0.0f;
          g.temperature[cid] = 0.0f;
          g.fuel[cid] = 0.0f;
          g.flame[cid] = 0.0f;
          g.divergence[cid] = 0.0f;
        }

        const int offs[3][3] = {{-1, 0, 0}, {0, -1, 0}, {0, 0, -1}};
        const uint8_t mask_neg[3] = {PYRO_BOUND_NEG_X, PYRO_BOUND_NEG_Y, PYRO_BOUND_NEG_Z};
        const uint8_t mask_pos[3] = {PYRO_BOUND_POS_X, PYRO_BOUND_POS_Y, PYRO_BOUND_POS_Z};
        const int c_coord[3] = {gx, gy, gz};
        const int dmin_c[3] = {g.domain_min_cell.x, g.domain_min_cell.y, g.domain_min_cell.z};
        const int dmax_c[3] = {g.domain_max_cell.x, g.domain_max_cell.y, g.domain_max_cell.z};

        for (int axis = 0; axis < 3; ++axis) {
          const int ngx = gx + offs[axis][0];
          const int ngy = gy + offs[axis][1];
          const int ngz = gz + offs[axis][2];
          const int nid = g.neighbor_voxel(int(t), loc, offs[axis][0], offs[axis][1], offs[axis][2]);
          const bool in_n = cpu_cell_in_domain(g, ngx, ngy, ngz);
          const float phi_n = (nid >= 0) ? g.phi_solid[nid] : cpu_ground_phi(s, g, ngx, ngy, ngz);
          const bool solid_n = in_n && (phi_n <= 0.0f);
          const bool closed_neg = g.clip_to_domain &&
                                  ((g.closed_bounds_mask & mask_neg[axis]) != 0) &&
                                  (c_coord[axis] == dmin_c[axis]);
          const bool closed_pos = g.clip_to_domain &&
                                  ((g.closed_bounds_mask & mask_pos[axis]) != 0) &&
                                  (c_coord[axis] == dmax_c[axis]);
          bool is_open = true;
          if (!in_c && !in_n) {
            is_open = false;
          }
          else if (closed_neg || closed_pos || solid_c || solid_n || phi_c <= 0.0f ||
                   phi_n <= 0.0f)
          {
            is_open = false;
          }
          if (!is_open) {
            g.open_weight[axis][cid] = 0.0f;
            const float sv = (closed_neg || closed_pos || (!in_c && !in_n)) ?
                                 0.0f :
                                 ((phi_c <= 0.0f && nid >= 0) ?
                                      g.solid_vel[axis][cid] :
                                      ((nid >= 0 && phi_n <= 0.0f) ? g.solid_vel[axis][nid] : 0.0f));
            g.solid_vel[axis][cid] = sv;
            g.vel[axis][cid] = sv;
          }
          else {
            g.open_weight[axis][cid] = 1.0f;
            if (fric_blend > 0.0f && (phi_c < g.dx || phi_n < g.dx)) {
              const float sv = 0.5f *
                               (g.solid_vel[axis][cid] + ((nid >= 0) ? g.solid_vel[axis][nid] : 0.0f));
              g.vel[axis][cid] += (sv - g.vel[axis][cid]) * fric_blend;
            }
          }
        }
      }
    }
  });
}

static void cpu_apply_colliders(const PyroSolverSettings &s,
                                  PyroSparseMacGrid &g,
                                  Span<std::shared_ptr<const PreparedMeshColliderHost>> cols,
                                  const float dt)
{
  if (g.num_tiles == 0) {
    return;
  }
  g.phi_solid.fill(1.0e6f);
  for (int a = 0; a < 3; ++a) {
    g.solid_vel[a].fill(0.0f);
  }

  threading::parallel_for(IndexRange(g.num_tiles), 4, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int3 tc = g.tile_coords[t];
      const int64_t base = t << 9;
      for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
        const int gx = (tc.x << 3) + (loc & 7);
        const int gy = (tc.y << 3) + ((loc >> 3) & 7);
        const int gz = (tc.z << 3) + ((loc >> 6) & 7);
        g.phi_solid[base + loc] = cpu_ground_phi(s, g, gx, gy, gz);
      }
    }
  });

  float max_fric = 0.0f;
  for (const std::shared_ptr<const PreparedMeshColliderHost> &col_ptr : cols) {
    if (!col_ptr || !col_ptr->enabled) {
      continue;
    }
    const PreparedMeshColliderHost &col = *col_ptr;
    if (col.is_volume) {
      if (col.vol_nx < 2 || col.vol_ny < 2 || col.vol_nz < 2 || col.vol_sdf.is_empty()) {
        continue;
      }
      max_fric = std::max(max_fric, col.friction);
      threading::parallel_for(IndexRange(g.num_tiles), 4, [&](const IndexRange range) {
        const int nx = col.vol_nx;
        const int ny = col.vol_ny;
        const int nz = col.vol_nz;
        const int stride_y = nx;
        const int stride_z = nx * ny;
        const float mx = float(nx - 1);
        const float my = float(ny - 1);
        const float mz = float(nz - 1);
        for (const int64_t t : range) {
          const int3 tc = g.tile_coords[t];
          const int64_t base = t << 9;
          for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
            const int gx = (tc.x << 3) + (loc & 7);
            const int gy = (tc.y << 3) + ((loc >> 3) & 7);
            const int gz = (tc.z << 3) + ((loc >> 6) & 7);
            const float3 wp = g.cell_center_world(gx, gy, gz);

            const float fx = col.vol_w2i[0] * wp.x + col.vol_w2i[1] * wp.y +
                             col.vol_w2i[2] * wp.z + col.vol_w2i[3];
            const float fy = col.vol_w2i[4] * wp.x + col.vol_w2i[5] * wp.y +
                             col.vol_w2i[6] * wp.z + col.vol_w2i[7];
            const float fz = col.vol_w2i[8] * wp.x + col.vol_w2i[9] * wp.y +
                             col.vol_w2i[10] * wp.z + col.vol_w2i[11];

            float phi;
            float3 cv(0.0f);
            if (fx < 0.0f || fy < 0.0f || fz < 0.0f || fx > mx || fy > my || fz > mz) {
              const float dx_out = (fx < 0.0f) ? -fx : ((fx > mx) ? (fx - mx) : 0.0f);
              const float dy_out = (fy < 0.0f) ? -fy : ((fy > my) ? (fy - my) : 0.0f);
              const float dz_out = (fz < 0.0f) ? -fz : ((fz > mz) ? (fz - mz) : 0.0f);
              const float dist_vox = std::sqrt(dx_out * dx_out + dy_out * dy_out +
                                               dz_out * dz_out);
              phi = col.vol_bg_phi + dist_vox * col.vol_voxel_size - col.solid_offset;
            }
            else {
              const int ix0 = std::clamp(int(std::floor(fx)), 0, nx - 2);
              const int iy0 = std::clamp(int(std::floor(fy)), 0, ny - 2);
              const int iz0 = std::clamp(int(std::floor(fz)), 0, nz - 2);
              const float tx = std::clamp(fx - float(ix0), 0.0f, 1.0f);
              const float ty = std::clamp(fy - float(iy0), 0.0f, 1.0f);
              const float tz = std::clamp(fz - float(iz0), 0.0f, 1.0f);

              const int i000 = iz0 * stride_z + iy0 * stride_y + ix0;
              const int i100 = i000 + 1;
              const int i010 = i000 + stride_y;
              const int i110 = i010 + 1;
              const int i001 = i000 + stride_z;
              const int i101 = i001 + 1;
              const int i011 = i001 + stride_y;
              const int i111 = i011 + 1;

              const float c00 = col.vol_sdf[i000] * (1.0f - tx) + col.vol_sdf[i100] * tx;
              const float c10 = col.vol_sdf[i010] * (1.0f - tx) + col.vol_sdf[i110] * tx;
              const float c01 = col.vol_sdf[i001] * (1.0f - tx) + col.vol_sdf[i101] * tx;
              const float c11 = col.vol_sdf[i011] * (1.0f - tx) + col.vol_sdf[i111] * tx;
              const float c0 = c00 * (1.0f - ty) + c10 * ty;
              const float c1 = c01 * (1.0f - ty) + c11 * ty;
              phi = (c0 * (1.0f - tz) + c1 * tz) - col.solid_offset;

              if (col.vol_has_vel && !col.vol_vel.is_empty() && phi < g.dx * 1.5f) {
                for (int comp = 0; comp < 3; ++comp) {
                  const float v00 = col.vol_vel[i000 * 3 + comp] * (1.0f - tx) +
                                    col.vol_vel[i100 * 3 + comp] * tx;
                  const float v10 = col.vol_vel[i010 * 3 + comp] * (1.0f - tx) +
                                    col.vol_vel[i110 * 3 + comp] * tx;
                  const float v01 = col.vol_vel[i001 * 3 + comp] * (1.0f - tx) +
                                    col.vol_vel[i101 * 3 + comp] * tx;
                  const float v11 = col.vol_vel[i011 * 3 + comp] * (1.0f - tx) +
                                    col.vol_vel[i111 * 3 + comp] * tx;
                  cv[comp] = (v00 * (1.0f - ty) + v10 * ty) * (1.0f - tz) +
                             (v01 * (1.0f - ty) + v11 * ty) * tz;
                }
              }
            }

            const int64_t cid = base + loc;
            if (phi < g.phi_solid[cid]) {
              g.phi_solid[cid] = phi;
              if (phi < g.dx * 1.5f) {
                g.solid_vel[0][cid] = cv.x;
                g.solid_vel[1][cid] = cv.y;
                g.solid_vel[2][cid] = cv.z;
              }
              else {
                g.solid_vel[0][cid] = 0.0f;
                g.solid_vel[1][cid] = 0.0f;
                g.solid_vel[2][cid] = 0.0f;
              }
            }
          }
        }
      });
      continue;
    }
    if (col.tri_indices.is_empty()) {
      continue;
    }
    max_fric = std::max(max_fric, col.friction);
    const int n_verts = int(col.vert_pos.size() / 3);
    const int n_tris = int(col.tri_indices.size() / 3);
    Array<float3> pos(n_verts);
    Array<int3> tris(n_tris);
    for (int i = 0; i < n_verts; ++i) {
      pos[i] = float3(col.vert_pos[i * 3 + 0], col.vert_pos[i * 3 + 1], col.vert_pos[i * 3 + 2]);
    }
    for (int i = 0; i < n_tris; ++i) {
      tris[i] = int3(col.tri_indices[i * 3 + 0], col.tri_indices[i * 3 + 1], col.tri_indices[i * 3 + 2]);
    }
    BVHTree *tree = BLI_bvhtree_new(n_tris, 0.0f, 4, 6);
    for (int i = 0; i < n_tris; ++i) {
      const int3 tri = tris[i];
      float coords[9] = {pos[tri.x].x,
                         pos[tri.x].y,
                         pos[tri.x].z,
                         pos[tri.y].x,
                         pos[tri.y].y,
                         pos[tri.y].z,
                         pos[tri.z].x,
                         pos[tri.z].y,
                         pos[tri.z].z};
      BLI_bvhtree_insert(tree, i, coords, 3);
    }
    BLI_bvhtree_balance(tree);
    CpuBvhData bvh_d{pos, tris};

    threading::parallel_for(IndexRange(g.num_tiles), 2, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int3 tc = g.tile_coords[t];
        const int64_t base = t << 9;
        for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
          const int gx = (tc.x << 3) + (loc & 7);
          const int gy = (tc.y << 3) + ((loc >> 3) & 7);
          const int gz = (tc.z << 3) + ((loc >> 6) & 7);
          const float3 wp = g.cell_center_world(gx, gy, gz);
          BVHTreeNearest nearest{};
          nearest.index = -1;
          nearest.dist_sq = FLT_MAX;
          BLI_bvhtree_find_nearest(tree, wp, &nearest, cpu_nearest_tri_cb, &bvh_d);
          if (nearest.index < 0) {
            continue;
          }
          float dist = std::sqrt(std::max(nearest.dist_sq, 0.0f));
          const int p0 = cpu_ray_parity_count(*tree, bvh_d, wp, float3(1.0f, 0.137f, 0.293f));
          const int p1 = cpu_ray_parity_count(*tree, bvh_d, wp, float3(-0.311f, 1.0f, -0.179f));
          const int p2 = cpu_ray_parity_count(*tree, bvh_d, wp, float3(0.217f, -0.251f, 1.0f));
          if ((p0 + p1 + p2) >= 2) {
            dist = -dist;
          }
          const float phi = dist - col.solid_offset;
          const int64_t cid = base + loc;
          if (phi < g.phi_solid[cid]) {
            g.phi_solid[cid] = phi;
            if (phi < g.dx * 1.5f) {
              if (col.animated && !col.vert_vel.is_empty()) {
                const int3 tri = tris[nearest.index];
                float b0, b1, b2;
                cpu_closest_bary(float3(nearest.co), pos[tri.x], pos[tri.y], pos[tri.z], b0, b1, b2);
                g.solid_vel[0][cid] = b0 * col.vert_vel[tri.x * 3 + 0] +
                                      b1 * col.vert_vel[tri.y * 3 + 0] +
                                      b2 * col.vert_vel[tri.z * 3 + 0];
                g.solid_vel[1][cid] = b0 * col.vert_vel[tri.x * 3 + 1] +
                                      b1 * col.vert_vel[tri.y * 3 + 1] +
                                      b2 * col.vert_vel[tri.z * 3 + 1];
                g.solid_vel[2][cid] = b0 * col.vert_vel[tri.x * 3 + 2] +
                                      b1 * col.vert_vel[tri.y * 3 + 2] +
                                      b2 * col.vert_vel[tri.z * 3 + 2];
              }
              else {
                g.solid_vel[0][cid] = 0.0f;
                g.solid_vel[1][cid] = 0.0f;
                g.solid_vel[2][cid] = 0.0f;
              }
            }
            else {
              g.solid_vel[0][cid] = 0.0f;
              g.solid_vel[1][cid] = 0.0f;
              g.solid_vel[2][cid] = 0.0f;
            }
          }
        }
      }
    });

    BLI_bvhtree_free(tree);
  }

  const float fric_blend = (max_fric > 0.0f) ? std::clamp(max_fric * dt * 10.0f, 0.0f, 1.0f) : 0.0f;
  cpu_finalize_collider_faces(s, g, fric_blend);
}

static double cpu_compute_constrained_div(const PyroSparseMacGrid &g, const bool use_target_div)
{
  if (g.num_tiles <= 0) {
    return 0.0;
  }
  double max_div = 0.0;
  for (int t = 0; t < g.num_tiles; ++t) {
    const int3 tc = g.tile_coords[t];
    const int64_t base = int64_t(t) << 9;
    for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
      const int gx = (tc.x << 3) + (loc & 7);
      const int gy = (tc.y << 3) + ((loc >> 3) & 7);
      const int gz = (tc.z << 3) + ((loc >> 6) & 7);
      const int64_t cid = base + loc;
      if (!cpu_cell_in_domain(g, gx, gy, gz) || g.phi_solid[cid] <= 0.0f) {
        continue;
      }
      const int cxp = g.neighbor_voxel(t, loc, 1, 0, 0);
      const int cyp = g.neighbor_voxel(t, loc, 0, 1, 0);
      const int czp = g.neighbor_voxel(t, loc, 0, 0, 1);

      const float oxm = g.open_weight[0][cid];
      const float oym = g.open_weight[1][cid];
      const float ozm = g.open_weight[2][cid];
      const float oxp = (cxp >= 0) ? g.open_weight[0][cxp] :
                                     ((g.clip_to_domain && (g.closed_bounds_mask & PYRO_BOUND_POS_X) &&
                                       gx + 1 == g.domain_max_cell.x) ?
                                          0.0f :
                                          1.0f);
      const float oyp = (cyp >= 0) ? g.open_weight[1][cyp] :
                                     ((g.clip_to_domain && (g.closed_bounds_mask & PYRO_BOUND_POS_Y) &&
                                       gy + 1 == g.domain_max_cell.y) ?
                                          0.0f :
                                          1.0f);
      const float ozp = (czp >= 0) ? g.open_weight[2][czp] :
                                     ((g.clip_to_domain && (g.closed_bounds_mask & PYRO_BOUND_POS_Z) &&
                                       gz + 1 == g.domain_max_cell.z) ?
                                          0.0f :
                                          1.0f);
      if ((oxm + oym + ozm + oxp + oyp + ozp) <= 0.0f) {
        continue;
      }
      const float um = oxm * g.vel[0][cid] + (1.0f - oxm) * g.solid_vel[0][cid];
      const float vm = oym * g.vel[1][cid] + (1.0f - oym) * g.solid_vel[1][cid];
      const float wm = ozm * g.vel[2][cid] + (1.0f - ozm) * g.solid_vel[2][cid];
      const float up = (cxp >= 0) ? (oxp * g.vel[0][cxp] + (1.0f - oxp) * g.solid_vel[0][cxp]) :
                                    (oxp * g.pressure[cid] * g.inv_dx);
      const float vp = (cyp >= 0) ? (oyp * g.vel[1][cyp] + (1.0f - oyp) * g.solid_vel[1][cyp]) :
                                    (oyp * g.pressure[cid] * g.inv_dx);
      const float wp = (czp >= 0) ? (ozp * g.vel[2][czp] + (1.0f - ozp) * g.solid_vel[2][czp]) :
                                    (ozp * g.pressure[cid] * g.inv_dx);
      const float div_u = ((up - um) + (vp - vm) + (wp - wm)) * g.inv_dx;
      const float target_s = use_target_div ? g.divergence[cid] : 0.0f;
      max_div = std::max(max_div, double(std::abs(div_u - target_s)));
    }
  }
  return max_div;
}

static void cpu_pressure_project(const PyroSolverSettings &s,
                                 PyroSparseMacGrid &g,
                                 int &r_iters,
                                 double &r_rel_res,
                                 bool &r_conv,
                                 const bool use_target_div = true,
                                 const bool clear_div = true,
                                 const bool warm_start_override = true,
                                 double *r_max_div_out = nullptr)
{
  const int64_t n = g.total_voxels();
  r_iters = 0;
  r_rel_res = 0.0;
  r_conv = true;
  if (r_max_div_out) {
    *r_max_div_out = 0.0;
  }
  if (n <= 0) {
    return;
  }

  Array<float> diag(n, 0.0f);
  Array<float> dir_ex(n, 0.0f);
  Array<float> px(n, 0.0f);
  Array<float> py(n, 0.0f);
  Array<float> pz(n, 0.0f);
  Array<float> rhs(n, 0.0f);
  Array<float> x(n, 0.0f);
  const float dx2 = g.dx * g.dx;
  std::atomic<uint64_t> has_dir{0};
  std::atomic<int64_t> first_act{std::numeric_limits<int64_t>::max()};

  threading::parallel_for(IndexRange(g.num_tiles), 4, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int3 tc = g.tile_coords[t];
      const int64_t base = t << 9;
      for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
        const int gx = (tc.x << 3) + (loc & 7);
        const int gy = (tc.y << 3) + ((loc >> 3) & 7);
        const int gz = (tc.z << 3) + ((loc >> 6) & 7);
        const int64_t cid = base + loc;
        if (!cpu_cell_in_domain(g, gx, gy, gz) || g.phi_solid[cid] <= 0.0f) {
          continue;
        }
        const int cxp = g.neighbor_voxel(int(t), loc, 1, 0, 0);
        const int cyp = g.neighbor_voxel(int(t), loc, 0, 1, 0);
        const int czp = g.neighbor_voxel(int(t), loc, 0, 0, 1);
        const int cxm = g.neighbor_voxel(int(t), loc, -1, 0, 0);
        const int cym = g.neighbor_voxel(int(t), loc, 0, -1, 0);
        const int czm = g.neighbor_voxel(int(t), loc, 0, 0, -1);

        const float oxm = g.open_weight[0][cid];
        const float oym = g.open_weight[1][cid];
        const float ozm = g.open_weight[2][cid];
        const float oxp = (cxp >= 0) ? g.open_weight[0][cxp] :
                                       ((g.clip_to_domain && (g.closed_bounds_mask & PYRO_BOUND_POS_X) &&
                                         gx + 1 == g.domain_max_cell.x) ?
                                            0.0f :
                                            1.0f);
        const float oyp = (cyp >= 0) ? g.open_weight[1][cyp] :
                                       ((g.clip_to_domain && (g.closed_bounds_mask & PYRO_BOUND_POS_Y) &&
                                         gy + 1 == g.domain_max_cell.y) ?
                                            0.0f :
                                            1.0f);
        const float ozp = (czp >= 0) ? g.open_weight[2][czp] :
                                       ((g.clip_to_domain && (g.closed_bounds_mask & PYRO_BOUND_POS_Z) &&
                                         gz + 1 == g.domain_max_cell.z) ?
                                            0.0f :
                                            1.0f);

        auto act = [&](const int id, const int nx, const int ny, const int nz) {
          return (id >= 0) && cpu_cell_in_domain(g, nx, ny, nz) && (g.phi_solid[id] > 0.0f);
        };
        const bool axm = act(cxm, gx - 1, gy, gz), aym = act(cym, gx, gy - 1, gz),
                   azm = act(czm, gx, gy, gz - 1);
        const bool axp = act(cxp, gx + 1, gy, gz), ayp = act(cyp, gx, gy + 1, gz),
                   azp = act(czp, gx, gy, gz + 1);

        float d_ex = (!axm ? oxm : 0.0f) + (!aym ? oym : 0.0f) + (!azm ? ozm : 0.0f) +
                     (!axp ? oxp : 0.0f) + (!ayp ? oyp : 0.0f) + (!azp ? ozp : 0.0f);
        dir_ex[cid] = d_ex;
        px[cid] = axp ? oxp : 0.0f;
        py[cid] = ayp ? oyp : 0.0f;
        pz[cid] = azp ? ozp : 0.0f;
        diag[cid] = oxm + oym + ozm + oxp + oyp + ozp;

        const float um = oxm * g.vel[0][cid] + (1.0f - oxm) * g.solid_vel[0][cid];
        const float vm = oym * g.vel[1][cid] + (1.0f - oym) * g.solid_vel[1][cid];
        const float wm = ozm * g.vel[2][cid] + (1.0f - ozm) * g.solid_vel[2][cid];
        const float up = (cxp >= 0) ? (oxp * g.vel[0][cxp] + (1.0f - oxp) * g.solid_vel[0][cxp]) :
                                      0.0f;
        const float vp = (cyp >= 0) ? (oyp * g.vel[1][cyp] + (1.0f - oyp) * g.solid_vel[1][cyp]) :
                                      0.0f;
        const float wp = (czp >= 0) ? (ozp * g.vel[2][czp] + (1.0f - ozp) * g.solid_vel[2][czp]) :
                                      0.0f;
        const float div_u = ((up - um) + (vp - vm) + (wp - wm)) * g.inv_dx;
        rhs[cid] = ((use_target_div ? g.divergence[cid] : 0.0f) - div_u) * dx2;
        x[cid] = (diag[cid] > 0.0f && s.warm_start_pressure && warm_start_override) ?
                     g.pressure[cid] :
                     0.0f;
        if (d_ex > 0.0f) {
          has_dir.fetch_add(1, std::memory_order_relaxed);
        }
        if (diag[cid] > 0.0f) {
          int64_t cur = first_act.load(std::memory_order_relaxed);
          while (cid < cur && !first_act.compare_exchange_weak(cur, cid)) {
          }
        }
      }
    }
  });

  if (has_dir.load() == 0 && first_act.load() < n) {
    const int64_t pin = first_act.load();
    dir_ex[pin] += 1.0f;
    diag[pin] += 1.0f;
  }

  /* 4-level Tile Galerkin hierarchy for CPU MG-PCG parity. */
  struct CpuMgLvl {
    int d = 8, v = 512;
    Array<float> diag, dir, px, py, pz, rhs, x;
  };
  auto build_coarse = [&](const CpuMgLvl &f_l, CpuMgLvl &c_l, const int cd) {
    c_l.d = cd;
    c_l.v = cd * cd * cd;
    const int64_t nc = int64_t(g.num_tiles) * c_l.v;
    c_l.diag.reinitialize(nc);
    c_l.dir.reinitialize(nc);
    c_l.px.reinitialize(nc);
    c_l.py.reinitialize(nc);
    c_l.pz.reinitialize(nc);
    c_l.rhs.reinitialize(nc);
    c_l.x.reinitialize(nc);
    const int fd = f_l.d;
    auto floc = [&](int ix, int iy, int iz) { return (iz * fd + iy) * fd + ix; };

    threading::parallel_for(IndexRange(g.num_tiles), 4, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int64_t fb = t * f_l.v;
        const int64_t cb = t * c_l.v;
        for (int ci = 0; ci < c_l.v; ++ci) {
          const int cx = ci % cd, cy = (ci / cd) % cd, cz = ci / (cd * cd);
          float ds = 0.0f, pxs = 0.0f, pys = 0.0f, pzs = 0.0f;
          for (int dk = 0; dk < 2; ++dk) {
            for (int dj = 0; dj < 2; ++dj) {
              for (int di = 0; di < 2; ++di) {
                const int64_t fid = fb + floc(cx * 2 + di, cy * 2 + dj, cz * 2 + dk);
                ds += f_l.dir[fid];
                if (di == 1) {
                  pxs += f_l.px[fid];
                }
                if (dj == 1) {
                  pys += f_l.py[fid];
                }
                if (dk == 1) {
                  pzs += f_l.pz[fid];
                }
              }
            }
          }
          c_l.dir[cb + ci] = ds;
          c_l.px[cb + ci] = pxs;
          c_l.py[cb + ci] = pys;
          c_l.pz[cb + ci] = pzs;
        }
      }
    });

    threading::parallel_for(IndexRange(g.num_tiles), 4, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int64_t cb = t * c_l.v;
        const int32_t *nbr = g.tile_neighbors.data() + t * PYRO_NBR_COUNT;
        for (int ci = 0; ci < c_l.v; ++ci) {
          const int cx = ci % cd, cy = (ci / cd) % cd, cz = ci / (cd * cd);
          float dg = c_l.dir[cb + ci] + c_l.px[cb + ci] + c_l.py[cb + ci] + c_l.pz[cb + ci];
          auto nbr_p = [&](const Array<float> &arr, int dx, int dy, int dz, int sx, int sy, int sz) {
            const int nt = nbr[pyro_nbr27_index(dx, dy, dz)];
            return (nt >= 0) ? arr[int64_t(nt) * c_l.v + (sz * cd + sy) * cd + sx] : 0.0f;
          };
          dg += (cx > 0) ? c_l.px[cb + (cz * cd + cy) * cd + (cx - 1)] :
                           nbr_p(c_l.px, -1, 0, 0, cd - 1, cy, cz);
          dg += (cy > 0) ? c_l.py[cb + (cz * cd + (cy - 1)) * cd + cx] :
                           nbr_p(c_l.py, 0, -1, 0, cx, cd - 1, cz);
          dg += (cz > 0) ? c_l.pz[cb + ((cz - 1) * cd + cy) * cd + cx] :
                           nbr_p(c_l.pz, 0, 0, -1, cx, cy, cd - 1);
          c_l.diag[cb + ci] = dg;
        }
      }
    });
  };

  auto nsum_lvl = [&](const CpuMgLvl &lvl,
                      const Span<float> vec,
                      const int t,
                      const int cx,
                      const int cy,
                      const int cz) -> float {
    const int d = lvl.d;
    const int64_t base = int64_t(t) * lvl.v;
    const int64_t cid = base + (cz * d + cy) * d + cx;
    const int32_t *nbr = g.tile_neighbors.data() + int64_t(t) * PYRO_NBR_COUNT;
    float sum = 0.0f;
    if (lvl.px[cid] > 0.0f) {
      const int64_t nid = (cx + 1 < d) ? (cid + 1) :
                          (nbr[pyro_nbr27_index(1, 0, 0)] >= 0 ?
                               int64_t(nbr[pyro_nbr27_index(1, 0, 0)]) * lvl.v + (cz * d + cy) * d :
                               -1);
      if (nid >= 0) {
        sum += lvl.px[cid] * vec[nid];
      }
    }
    if (lvl.py[cid] > 0.0f) {
      const int64_t nid = (cy + 1 < d) ? (cid + d) :
                          (nbr[pyro_nbr27_index(0, 1, 0)] >= 0 ?
                               int64_t(nbr[pyro_nbr27_index(0, 1, 0)]) * lvl.v + (cz * d) * d + cx :
                               -1);
      if (nid >= 0) {
        sum += lvl.py[cid] * vec[nid];
      }
    }
    if (lvl.pz[cid] > 0.0f) {
      const int64_t nid = (cz + 1 < d) ? (cid + d * d) :
                          (nbr[pyro_nbr27_index(0, 0, 1)] >= 0 ?
                               int64_t(nbr[pyro_nbr27_index(0, 0, 1)]) * lvl.v + cy * d + cx :
                               -1);
      if (nid >= 0) {
        sum += lvl.pz[cid] * vec[nid];
      }
    }
    {
      const int64_t nid = (cx > 0) ? (cid - 1) :
                          (nbr[pyro_nbr27_index(-1, 0, 0)] >= 0 ?
                               int64_t(nbr[pyro_nbr27_index(-1, 0, 0)]) * lvl.v +
                                   (cz * d + cy) * d + (d - 1) :
                               -1);
      if (nid >= 0 && lvl.px[nid] > 0.0f) {
        sum += lvl.px[nid] * vec[nid];
      }
    }
    {
      const int64_t nid = (cy > 0) ? (cid - d) :
                          (nbr[pyro_nbr27_index(0, -1, 0)] >= 0 ?
                               int64_t(nbr[pyro_nbr27_index(0, -1, 0)]) * lvl.v +
                                   (cz * d + (d - 1)) * d + cx :
                               -1);
      if (nid >= 0 && lvl.py[nid] > 0.0f) {
        sum += lvl.py[nid] * vec[nid];
      }
    }
    {
      const int64_t nid = (cz > 0) ? (cid - d * d) :
                          (nbr[pyro_nbr27_index(0, 0, -1)] >= 0 ?
                               int64_t(nbr[pyro_nbr27_index(0, 0, -1)]) * lvl.v +
                                   ((d - 1) * d + cy) * d + cx :
                               -1);
      if (nid >= 0 && lvl.pz[nid] > 0.0f) {
        sum += lvl.pz[nid] * vec[nid];
      }
    }
    return sum;
  };

  auto spmv_lvl = [&](const CpuMgLvl &lvl, const Span<float> in_v, MutableSpan<float> out_v) {
    const int d = lvl.d;
    threading::parallel_for(IndexRange(g.num_tiles), 4, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int64_t base = t * lvl.v;
        for (int idx = 0; idx < lvl.v; ++idx) {
          const int64_t cid = base + idx;
          const float dg = lvl.diag[cid];
          if (dg <= 0.0f) {
            out_v[cid] = 0.0f;
            continue;
          }
          const int cx = idx % d, cy = (idx / d) % d, cz = idx / (d * d);
          out_v[cid] = dg * in_v[cid] - nsum_lvl(lvl, in_v, int(t), cx, cy, cz);
        }
      }
    });
  };

  auto rbgs_lvl =
      [&](const CpuMgLvl &lvl, MutableSpan<float> xv, const Span<float> rhsv, const int color) {
        const int d = lvl.d;
        threading::parallel_for(IndexRange(g.num_tiles), 4, [&](const IndexRange range) {
          for (const int64_t t : range) {
            const int3 tc = g.tile_coords[t];
            const int bp = (d == 1) ? ((tc.x ^ tc.y ^ tc.z) & 1) : 0;
            const int64_t base = t * lvl.v;
            for (int idx = 0; idx < lvl.v; ++idx) {
              const int cx = idx % d, cy = (idx / d) % d, cz = idx / (d * d);
              if (((bp ^ cx ^ cy ^ cz) & 1) != color) {
                continue;
              }
              const int64_t cid = base + idx;
              const float dg = lvl.diag[cid];
              xv[cid] = (dg > 0.0f) ? ((rhsv[cid] + nsum_lvl(lvl, xv, int(t), cx, cy, cz)) / dg) :
                                      0.0f;
            }
          }
        });
      };

  auto restrict_lvl = [&](const CpuMgLvl &fl,
                          CpuMgLvl &cl,
                          const Span<float> fx,
                          const Span<float> frhs) {
    const int fd = fl.d, cd = cl.d;
    threading::parallel_for(IndexRange(g.num_tiles), 4, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int64_t fb = t * fl.v;
        const int64_t cb = t * cl.v;
        for (int ci = 0; ci < cl.v; ++ci) {
          const int cx = ci % cd, cy = (ci / cd) % cd, cz = ci / (cd * cd);
          float rs = 0.0f;
          for (int dk = 0; dk < 2; ++dk) {
            for (int dj = 0; dj < 2; ++dj) {
              for (int di = 0; di < 2; ++di) {
                const int fx0 = cx * 2 + di, fy0 = cy * 2 + dj, fz0 = cz * 2 + dk;
                const int64_t fid = fb + (fz0 * fd + fy0) * fd + fx0;
                if (fl.diag[fid] > 0.0f) {
                  rs += frhs[fid] - (fl.diag[fid] * fx[fid] - nsum_lvl(fl, fx, int(t), fx0, fy0, fz0));
                }
              }
            }
          }
          cl.rhs[cb + ci] = rs;
          cl.x[cb + ci] = 0.0f;
        }
      }
    });
  };

  auto prolong_lvl = [&](const CpuMgLvl &cl, const CpuMgLvl &fl, MutableSpan<float> fx) {
    const int fd = fl.d, cd = cl.d;
    threading::parallel_for(IndexRange(g.num_tiles), 4, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int64_t fb = t * fl.v;
        const int64_t cb = t * cl.v;
        for (int fi = 0; fi < fl.v; ++fi) {
          if (fl.diag[fb + fi] <= 0.0f) {
            continue;
          }
          const int fx0 = fi % fd, fy0 = (fi / fd) % fd, fz0 = fi / (fd * fd);
          const int64_t cid = cb + ((fz0 >> 1) * cd + (fy0 >> 1)) * cd + (fx0 >> 1);
          fx[fb + fi] += cl.x[cid];
        }
      }
    });
  };

  CpuMgLvl l0{8, 512, std::move(diag), std::move(dir_ex), std::move(px), std::move(py), std::move(pz), std::move(rhs), std::move(x)};
  CpuMgLvl l1, l2, l3;
  if (s.use_multigrid) {
    build_coarse(l0, l1, 4);
    build_coarse(l1, l2, 2);
    build_coarse(l2, l3, 1);
  }

  Array<float> r(n, 0.0f), z(n, 0.0f), p(n, 0.0f), ap(n, 0.0f);
  spmv_lvl(l0, l0.x, ap);
  double b2 = 0.0, r2 = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    if (l0.diag[i] > 0.0f) {
      r[i] = l0.rhs[i] - ap[i];
      r2 += double(r[i]) * double(r[i]);
      b2 += double(l0.rhs[i]) * double(l0.rhs[i]);
    }
  }
  const double b_norm = std::sqrt(b2);
  const double r0_norm = std::sqrt(r2);
  const float tol = std::max(s.pressure_tolerance, 1.0e-8f);
  if (b_norm > 1.0e-18 && r0_norm > double(tol) * b_norm) {
    double rz_old = 0.0;
    double last_rel = r0_norm / b_norm;
    const int max_it = std::clamp(s.pressure_max_iterations, 1, 2000);
    for (int it = 0; it < max_it; ++it) {
      if (s.use_multigrid) {
        z.fill(0.0f);
        rbgs_lvl(l0, z, r, 0);
        rbgs_lvl(l0, z, r, 1);
        restrict_lvl(l0, l1, z, r);
        rbgs_lvl(l1, l1.x, l1.rhs, 0);
        rbgs_lvl(l1, l1.x, l1.rhs, 1);
        restrict_lvl(l1, l2, l1.x, l1.rhs);
        rbgs_lvl(l2, l2.x, l2.rhs, 0);
        rbgs_lvl(l2, l2.x, l2.rhs, 1);
        restrict_lvl(l2, l3, l2.x, l2.rhs);
        for (int k = 0; k < 8; ++k) {
          rbgs_lvl(l3, l3.x, l3.rhs, 0);
          rbgs_lvl(l3, l3.x, l3.rhs, 1);
        }
        for (int k = 0; k < 8; ++k) {
          rbgs_lvl(l3, l3.x, l3.rhs, 1);
          rbgs_lvl(l3, l3.x, l3.rhs, 0);
        }
        prolong_lvl(l3, l2, l2.x);
        rbgs_lvl(l2, l2.x, l2.rhs, 1);
        rbgs_lvl(l2, l2.x, l2.rhs, 0);
        prolong_lvl(l2, l1, l1.x);
        rbgs_lvl(l1, l1.x, l1.rhs, 1);
        rbgs_lvl(l1, l1.x, l1.rhs, 0);
        prolong_lvl(l1, l0, z);
        rbgs_lvl(l0, z, r, 1);
        rbgs_lvl(l0, z, r, 0);
      }
      else {
        for (int64_t i = 0; i < n; ++i) {
          z[i] = (l0.diag[i] > 0.0f) ? (r[i] / l0.diag[i]) : 0.0f;
        }
      }

      double rz_new = 0.0;
      for (int64_t i = 0; i < n; ++i) {
        rz_new += double(r[i]) * double(z[i]);
      }
      if (rz_new <= 1.0e-30 || !std::isfinite(rz_new)) {
        break;
      }
      const float beta = (it == 0 || rz_old <= 1.0e-30) ? 0.0f : float(rz_new / rz_old);
      threading::parallel_for(IndexRange(n), 4096, [&](const IndexRange range) {
        for (const int64_t i : range) {
          p[i] = (it == 0) ? z[i] : (z[i] + beta * p[i]);
        }
      });
      spmv_lvl(l0, p, ap);
      double pAp = 0.0;
      for (int64_t i = 0; i < n; ++i) {
        pAp += double(p[i]) * double(ap[i]);
      }
      if (pAp <= 1.0e-30 || !std::isfinite(pAp)) {
        break;
      }
      const float alpha = float(rz_new / pAp);
      r2 = 0.0;
      for (int64_t i = 0; i < n; ++i) {
        l0.x[i] += alpha * p[i];
        r[i] -= alpha * ap[i];
        r2 += double(r[i]) * double(r[i]);
      }
      rz_old = rz_new;
      r_iters = it + 1;
      last_rel = std::sqrt(r2) / b_norm;
      if (last_rel <= double(tol)) {
        break;
      }
    }
    r_rel_res = last_rel;
    r_conv = (r_rel_res <= double(tol) * 1.25);
  }
  else {
    r_rel_res = (b_norm > 1.0e-18) ? (r0_norm / b_norm) : 0.0;
    r_conv = true;
  }

  threading::parallel_for(IndexRange(g.num_tiles), 4, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int3 tc = g.tile_coords[t];
      const int64_t base = t << 9;
      for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
        const int gx = (tc.x << 3) + (loc & 7);
        const int gy = (tc.y << 3) + ((loc >> 3) & 7);
        const int gz = (tc.z << 3) + ((loc >> 6) & 7);
        const int64_t cid = base + loc;
        const bool act_c = cpu_cell_in_domain(g, gx, gy, gz) && (g.phi_solid[cid] > 0.0f);
        const float pc = act_c ? l0.x[cid] : 0.0f;
        g.pressure[cid] = pc;
        const int offs[3][3] = {{-1, 0, 0}, {0, -1, 0}, {0, 0, -1}};
        for (int axis = 0; axis < 3; ++axis) {
          if (g.open_weight[axis][cid] <= 0.0f) {
            g.vel[axis][cid] = g.solid_vel[axis][cid];
            continue;
          }
          const int nid = g.neighbor_voxel(int(t), loc, offs[axis][0], offs[axis][1], offs[axis][2]);
          const bool act_n = (nid >= 0) &&
                             cpu_cell_in_domain(g, gx + offs[axis][0], gy + offs[axis][1], gz + offs[axis][2]) &&
                             (g.phi_solid[nid] > 0.0f);
          if (!act_c && !act_n) {
            continue;
          }
          const float pn = act_n ? l0.x[nid] : 0.0f;
          g.vel[axis][cid] -= (pc - pn) * g.inv_dx;
        }
      }
    }
  });
  if (r_max_div_out) {
    *r_max_div_out = cpu_compute_constrained_div(g, use_target_div);
  }
  if (clear_div) {
    std::fill(g.divergence.begin(), g.divergence.end(), 0.0f);
  }
}

static float3 cpu_clamp_backtrace_idx(const PyroSolverSettings &s,
                                      const PyroSparseMacGrid &g,
                                      float3 p)
{
  auto clamp_dom_ground = [&](float3 q) -> float3 {
    if (g.clip_to_domain) {
      if (g.closed_bounds_mask & PYRO_BOUND_NEG_X) {
        q.x = std::max(q.x, float(g.domain_min_cell.x) + 0.5f);
      }
      if (g.closed_bounds_mask & PYRO_BOUND_POS_X) {
        q.x = std::min(q.x, float(g.domain_max_cell.x) - 0.5f);
      }
      if (g.closed_bounds_mask & PYRO_BOUND_NEG_Y) {
        q.y = std::max(q.y, float(g.domain_min_cell.y) + 0.5f);
      }
      if (g.closed_bounds_mask & PYRO_BOUND_POS_Y) {
        q.y = std::min(q.y, float(g.domain_max_cell.y) - 0.5f);
      }
      if (g.closed_bounds_mask & PYRO_BOUND_NEG_Z) {
        q.z = std::max(q.z, float(g.domain_min_cell.z) + 0.5f);
      }
      if (g.closed_bounds_mask & PYRO_BOUND_POS_Z) {
        q.z = std::min(q.z, float(g.domain_max_cell.z) - 0.5f);
      }
    }
    if (s.ground_collision) {
      const float gh = (s.ground_height - g.origin[s.ground_axis]) * g.inv_dx + 0.5f;
      q[s.ground_axis] = std::max(q[s.ground_axis], gh);
    }
    return q;
  };

  p = clamp_dom_ground(p);

  if (!g.phi_solid.is_empty() && g.num_tiles > 0) {
    const float fallback_phi = g.dx;
    auto sample_phi_node = [&](const int ix, const int iy, const int iz, bool &valid) -> float {
      const int cid = g.find_voxel(ix, iy, iz);
      if (cid >= 0) {
        valid = true;
        return g.phi_solid[cid];
      }
      return fallback_phi;
    };
    for (int it = 0; it < 2; ++it) {
      const float sx = p.x - 0.5f;
      const float sy = p.y - 0.5f;
      const float sz = p.z - 0.5f;
      const int x0 = int(std::floor(sx));
      const int y0 = int(std::floor(sy));
      const int z0 = int(std::floor(sz));
      const float fx = sx - float(x0);
      const float fy = sy - float(y0);
      const float fz = sz - float(z0);

      bool any_valid = false;
      const float p000 = sample_phi_node(x0, y0, z0, any_valid);
      const float p100 = sample_phi_node(x0 + 1, y0, z0, any_valid);
      const float p010 = sample_phi_node(x0, y0 + 1, z0, any_valid);
      const float p110 = sample_phi_node(x0 + 1, y0 + 1, z0, any_valid);
      const float p001 = sample_phi_node(x0, y0, z0 + 1, any_valid);
      const float p101 = sample_phi_node(x0 + 1, y0, z0 + 1, any_valid);
      const float p011 = sample_phi_node(x0, y0 + 1, z0 + 1, any_valid);
      const float p111 = sample_phi_node(x0 + 1, y0 + 1, z0 + 1, any_valid);
      if (!any_valid) {
        break;
      }

      const float p00 = p000 + fx * (p100 - p000);
      const float p10 = p010 + fx * (p110 - p010);
      const float p01 = p001 + fx * (p101 - p001);
      const float p11 = p011 + fx * (p111 - p011);
      const float p0 = p00 + fy * (p10 - p00);
      const float p1 = p01 + fy * (p11 - p01);
      const float phi = p0 + fz * (p1 - p0);
      if (phi > 1.0e-4f * g.dx) {
        break;
      }

      const float gpx = ((p100 - p000) * (1.0f - fy) + (p110 - p010) * fy) * (1.0f - fz) +
                        ((p101 - p001) * (1.0f - fy) + (p111 - p011) * fy) * fz;
      const float gpy = ((p010 - p000) * (1.0f - fx) + (p110 - p100) * fx) * (1.0f - fz) +
                        ((p011 - p001) * (1.0f - fx) + (p111 - p101) * fx) * fz;
      const float gpz = (p01 - p00) * (1.0f - fy) + (p11 - p10) * fy;
      const float glen = std::sqrt(gpx * gpx + gpy * gpy + gpz * gpz);
      if (glen < 1.0e-6f * g.dx) {
        break;
      }
      const float step_vox = std::min(std::max((0.02f * g.dx - phi) / glen, 0.0f), 1.5f);
      const float sc = step_vox / glen;
      p.x += gpx * sc;
      p.y += gpy * sc;
      p.z += gpz * sc;
    }
    p = clamp_dom_ground(p);
  }
  return p;
}

static float cpu_sample_cell_scalar_minmax(const PyroSparseMacGrid &g,
                                           const Span<float> field,
                                           const float3 &idx_pos,
                                           float &r_min,
                                           float &r_max)
{
  const float px = idx_pos.x - 0.5f;
  const float py = idx_pos.y - 0.5f;
  const float pz = idx_pos.z - 0.5f;
  const int i0 = int(std::floor(px));
  const int j0 = int(std::floor(py));
  const int k0 = int(std::floor(pz));
  const float tx = px - float(i0);
  const float ty = py - float(j0);
  const float tz = pz - float(k0);
  const float wx[2] = {1.0f - tx, tx};
  const float wy[2] = {1.0f - ty, ty};
  const float wz[2] = {1.0f - tz, tz};

  float mn = FLT_MAX;
  float mx = -FLT_MAX;
  float sum = 0.0f;
  float w_sum = 0.0f;
  const bool has_solid = !g.phi_solid.is_empty();
  for (int dk = 0; dk <= 1; ++dk) {
    for (int dj = 0; dj <= 1; ++dj) {
      for (int di = 0; di <= 1; ++di) {
        const int gx = i0 + di;
        const int gy = j0 + dj;
        const int gz = k0 + dk;
        const bool in_d = cpu_cell_in_domain(g, gx, gy, gz);
        const int v = in_d ? g.find_voxel(gx, gy, gz) : -1;
        if (has_solid && v >= 0 && in_d && g.phi_solid[v] <= 0.0f) {
          continue;
        }
        const float val = (v >= 0 && in_d) ? field[v] : 0.0f;
        const float w = wx[di] * wy[dj] * wz[dk];
        mn = std::min(mn, val);
        mx = std::max(mx, val);
        sum += w * val;
        w_sum += w;
      }
    }
  }
  r_min = (mn <= mx) ? mn : 0.0f;
  r_max = (mn <= mx) ? mx : 0.0f;
  return (w_sum > 1.0e-5f) ? (sum / w_sum) : 0.0f;
}

static float cpu_sample_face_scalar_minmax(const PyroSparseMacGrid &g,
                                           const Span<float> face_field,
                                           const int axis,
                                           const float3 &idx_base,
                                           float &r_min,
                                           float &r_max)
{
  const float3 p(idx_base.x - ((axis == 0) ? 0.0f : 0.5f),
                 idx_base.y - ((axis == 1) ? 0.0f : 0.5f),
                 idx_base.z - ((axis == 2) ? 0.0f : 0.5f));
  const int i0 = int(std::floor(p.x));
  const int j0 = int(std::floor(p.y));
  const int k0 = int(std::floor(p.z));
  const float tx = p.x - float(i0);
  const float ty = p.y - float(j0);
  const float tz = p.z - float(k0);
  const float wx[2] = {1.0f - tx, tx};
  const float wy[2] = {1.0f - ty, ty};
  const float wz[2] = {1.0f - tz, tz};
  const int ddx = (axis == 0) ? -1 : 0;
  const int ddy = (axis == 1) ? -1 : 0;
  const int ddz = (axis == 2) ? -1 : 0;
  const bool has_open = !g.phi_solid.is_empty() && !g.open_weight[axis].is_empty();

  float mn = FLT_MAX;
  float mx = -FLT_MAX;
  float sum = 0.0f;
  float w_sum = 0.0f;
  for (int dk = 0; dk <= 1; ++dk) {
    for (int dj = 0; dj <= 1; ++dj) {
      for (int di = 0; di <= 1; ++di) {
        const int fx = i0 + di;
        const int fy = j0 + dj;
        const int fz = k0 + dk;
        const int v = g.find_voxel(fx, fy, fz);
        if (has_open && v >= 0 && g.open_weight[axis][v] <= 0.0f) {
          const int nid = g.find_voxel(fx + ddx, fy + ddy, fz + ddz);
          const bool cs = cpu_cell_in_domain(g, fx, fy, fz) && (g.phi_solid[v] <= 0.0f);
          const bool ns = (nid >= 0) && cpu_cell_in_domain(g, fx + ddx, fy + ddy, fz + ddz) &&
                          (g.phi_solid[nid] <= 0.0f);
          if (cs && ns) {
            continue;
          }
        }
        const float val = (v >= 0) ? face_field[v] : 0.0f;
        const float w = wx[di] * wy[dj] * wz[dk];
        mn = std::min(mn, val);
        mx = std::max(mx, val);
        sum += w * val;
        w_sum += w;
      }
    }
  }
  r_min = (mn <= mx) ? mn : 0.0f;
  r_max = (mn <= mx) ? mx : 0.0f;
  return (w_sum > 1.0e-5f) ? (sum / w_sum) : 0.0f;
}

static void cpu_advect_scalars(const PyroSolverSettings &s, PyroSparseMacGrid &g, const float dt)
{
  const int64_t n = g.total_voxels();
  if (n <= 0 || dt <= 0.0f) {
    return;
  }
  const float step_idx = dt * g.inv_dx;

  auto advect_scalar = [&](MutableSpan<float> field) {
    Array<float> fwd(n, 0.0f), dst(n, 0.0f);
    const bool mc_mode = (s.advection_method == PyroAdvectionMethod::MacCormack);
    threading::parallel_for(IndexRange(g.num_tiles), 4, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int3 tc = g.tile_coords[t];
        const int64_t base = t << 9;
        for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
          const int gx = (tc.x << 3) + (loc & 7);
          const int gy = (tc.y << 3) + ((loc >> 3) & 7);
          const int gz = (tc.z << 3) + ((loc >> 6) & 7);
          const int64_t cid = base + loc;
          if (!cpu_cell_in_domain(g, gx, gy, gz) || g.phi_solid[cid] <= 0.0f) {
            continue;
          }
          const float3 p0(float(gx) + 0.5f, float(gy) + 0.5f, float(gz) + 0.5f);
          const float3 v0 = g.sample_mac_velocity(g.index_to_world(p0));
          const float3 vm = g.sample_mac_velocity(g.index_to_world(p0 - 0.5f * step_idx * v0));
          const float3 pb = cpu_clamp_backtrace_idx(s, g, p0 - step_idx * vm);
          float mn, mx;
          fwd[cid] = std::max(cpu_sample_cell_scalar_minmax(g, field, pb, mn, mx), 0.0f);
        }
      }
    });
    if (mc_mode) {
      threading::parallel_for(IndexRange(g.num_tiles), 4, [&](const IndexRange range) {
        for (const int64_t t : range) {
          const int3 tc = g.tile_coords[t];
          const int64_t base = t << 9;
          for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
            const int gx = (tc.x << 3) + (loc & 7);
            const int gy = (tc.y << 3) + ((loc >> 3) & 7);
            const int gz = (tc.z << 3) + ((loc >> 6) & 7);
            const int64_t cid = base + loc;
            if (!cpu_cell_in_domain(g, gx, gy, gz) || g.phi_solid[cid] <= 0.0f) {
              continue;
            }
            const float3 p0(float(gx) + 0.5f, float(gy) + 0.5f, float(gz) + 0.5f);
            const float3 v0 = g.sample_mac_velocity(g.index_to_world(p0));
            const float3 vm = g.sample_mac_velocity(g.index_to_world(p0 - 0.5f * step_idx * v0));
            const float3 pb = cpu_clamp_backtrace_idx(s, g, p0 - step_idx * vm);
            float mn, mx;
            const float val_sl = std::max(cpu_sample_cell_scalar_minmax(g, field, pb, mn, mx),
                                          0.0f);

            const float3 v_fwd_mid = g.sample_mac_velocity(
                g.index_to_world(p0 + 0.5f * step_idx * v0));
            const float3 pf = cpu_clamp_backtrace_idx(s, g, p0 + step_idx * v_fwd_mid);
            float fmn, fmx;
            const float vhat = cpu_sample_cell_scalar_minmax(g, fwd, pf, fmn, fmx);
            const float mc = val_sl + 0.5f * (field[cid] - vhat);
            dst[cid] = (mc >= mn && mc <= mx) ? std::max(mc, 0.0f) : val_sl;
          }
        }
      });
      std::memcpy(field.data(), dst.data(), size_t(n) * sizeof(float));
    }
    else {
      std::memcpy(field.data(), fwd.data(), size_t(n) * sizeof(float));
    }
  };

  advect_scalar(g.density);
  advect_scalar(g.temperature);
  advect_scalar(g.fuel);
  advect_scalar(g.flame);
}

static void cpu_advect_vel_components(const PyroSolverSettings &s,
                                      const PyroSparseMacGrid &g_trace,
                                      const Array<float> src_vel[3],
                                      const float dt,
                                      Array<float> dst_vel[3])
{
  const int64_t n = g_trace.total_voxels();
  if (n <= 0 || dt <= 0.0f) {
    return;
  }
  const float step_idx = dt * g_trace.inv_dx;
  const bool mc_mode = (s.advection_method == PyroAdvectionMethod::MacCormack);

  for (int axis = 0; axis < 3; ++axis) {
    Array<float> fwd(n, 0.0f);
    threading::parallel_for(IndexRange(g_trace.num_tiles), 4, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int3 tc = g_trace.tile_coords[t];
        const int64_t base = t << 9;
        for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
          const int gx = (tc.x << 3) + (loc & 7);
          const int gy = (tc.y << 3) + ((loc >> 3) & 7);
          const int gz = (tc.z << 3) + ((loc >> 6) & 7);
          const int64_t cid = base + loc;
          if (g_trace.open_weight[axis][cid] <= 0.0f) {
            fwd[cid] = g_trace.solid_vel[axis][cid];
            continue;
          }
          const float3 p0(float(gx) + ((axis == 0) ? 0.0f : 0.5f),
                          float(gy) + ((axis == 1) ? 0.0f : 0.5f),
                          float(gz) + ((axis == 2) ? 0.0f : 0.5f));
          const float3 v0 = g_trace.sample_mac_velocity(g_trace.index_to_world(p0));
          const float3 vm = g_trace.sample_mac_velocity(
              g_trace.index_to_world(p0 - 0.5f * step_idx * v0));
          const float3 pb = cpu_clamp_backtrace_idx(s, g_trace, p0 - step_idx * vm);
          float mn, mx;
          fwd[cid] = cpu_sample_face_scalar_minmax(g_trace, src_vel[axis], axis, pb, mn, mx);
        }
      }
    });

    if (mc_mode) {
      dst_vel[axis].reinitialize(n);
      threading::parallel_for(IndexRange(g_trace.num_tiles), 4, [&](const IndexRange range) {
        for (const int64_t t : range) {
          const int3 tc = g_trace.tile_coords[t];
          const int64_t base = t << 9;
          for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
            const int gx = (tc.x << 3) + (loc & 7);
            const int gy = (tc.y << 3) + ((loc >> 3) & 7);
            const int gz = (tc.z << 3) + ((loc >> 6) & 7);
            const int64_t cid = base + loc;
            if (g_trace.open_weight[axis][cid] <= 0.0f) {
              dst_vel[axis][cid] = g_trace.solid_vel[axis][cid];
              continue;
            }
            const float3 p0(float(gx) + ((axis == 0) ? 0.0f : 0.5f),
                            float(gy) + ((axis == 1) ? 0.0f : 0.5f),
                            float(gz) + ((axis == 2) ? 0.0f : 0.5f));
            const float3 v0 = g_trace.sample_mac_velocity(g_trace.index_to_world(p0));
            const float3 vm = g_trace.sample_mac_velocity(
                g_trace.index_to_world(p0 - 0.5f * step_idx * v0));
            const float3 pb = cpu_clamp_backtrace_idx(s, g_trace, p0 - step_idx * vm);
            float mn, mx;
            const float val_sl = cpu_sample_face_scalar_minmax(
                g_trace, src_vel[axis], axis, pb, mn, mx);

            const float3 v_fwd_mid = g_trace.sample_mac_velocity(
                g_trace.index_to_world(p0 + 0.5f * step_idx * v0));
            const float3 pf = cpu_clamp_backtrace_idx(s, g_trace, p0 + step_idx * v_fwd_mid);
            float fmn, fmx;
            const float vhat = cpu_sample_face_scalar_minmax(g_trace, fwd, axis, pf, fmn, fmx);
            const float mc = val_sl + 0.5f * (src_vel[axis][cid] - vhat);
            dst_vel[axis][cid] = (mc >= mn && mc <= mx) ? mc : val_sl;
          }
        }
      });
    }
    else {
      dst_vel[axis] = std::move(fwd);
    }
  }
}

static void cpu_advect_all(const PyroSolverSettings &s, PyroSparseMacGrid &g, const float dt)
{
  const int64_t n = g.total_voxels();
  if (n <= 0 || dt <= 0.0f) {
    return;
  }
  cpu_advect_scalars(s, g, dt);
  Array<float> vnew[3];
  cpu_advect_vel_components(s, g, g.vel, dt, vnew);
  for (int axis = 0; axis < 3; ++axis) {
    std::memcpy(g.vel[axis].data(), vnew[axis].data(), size_t(n) * sizeof(float));
  }
}

static void cpu_advect_reflect(const PyroSolverSettings &s,
                               PyroSparseMacGrid &g,
                               const float dt,
                               double &r_proj_ms,
                               double &r_adv_ms,
                               double &r_mid_div)
{
  const int64_t n = g.total_voxels();
  if (n <= 0 || dt <= 0.0f) {
    return;
  }
  const float dt_half = 0.5f * dt;

  /* 1. Half-step velocity advection -> u_tilde. */
  const auto ta0 = std::chrono::high_resolution_clock::now();
  Array<float> u_tilde[3];
  cpu_advect_vel_components(s, g, g.vel, dt_half, u_tilde);
  for (int axis = 0; axis < 3; ++axis) {
    std::memcpy(g.vel[axis].data(), u_tilde[axis].data(), size_t(n) * sizeof(float));
  }
  const auto ta1 = std::chrono::high_resolution_clock::now();
  r_adv_ms += std::chrono::duration<double, std::milli>(ta1 - ta0).count();

  /* 2. Reflection-intermediate projection -> g.vel = u_{1/2} (preserves g.divergence). */
  {
    const auto tp0 = std::chrono::high_resolution_clock::now();
    int mid_it = 0;
    double mid_rr = 0.0;
    bool mid_conv = true;
    cpu_pressure_project(s, g, mid_it, mid_rr, mid_conv, true, false, false, &r_mid_div);
    const auto tp1 = std::chrono::high_resolution_clock::now();
    r_proj_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
  }

  /* 3-5. Advect scalars (dt along u_{1/2}), reflect u_ref = 2 * u_{1/2} - u_tilde, 2nd half vel. */
  const auto tb0 = std::chrono::high_resolution_clock::now();
  cpu_advect_scalars(s, g, dt);
  Array<float> u_ref[3] = {Array<float>(n, 0.0f), Array<float>(n, 0.0f), Array<float>(n, 0.0f)};
  const float wall_band = 2.5f * std::max(g.dx, 1.0e-5f);
  threading::parallel_for(IndexRange(g.num_tiles), 4, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int64_t base = t << 9;
      for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
        const int64_t cid = base + loc;
        const float r = cpu_smoothstep(0.0f, wall_band, g.phi_solid[cid]);
        const float one_plus_r = 1.0f + r;
        for (int axis = 0; axis < 3; ++axis) {
          u_ref[axis][cid] = (g.open_weight[axis][cid] > 0.0f) ?
                                 (one_plus_r * g.vel[axis][cid] - r * u_tilde[axis][cid]) :
                                 g.solid_vel[axis][cid];
        }
      }
    }
  });
  Array<float> u_out[3];
  cpu_advect_vel_components(s, g, u_ref, dt_half, u_out);
  for (int axis = 0; axis < 3; ++axis) {
    std::memcpy(g.vel[axis].data(), u_out[axis].data(), size_t(n) * sizeof(float));
  }
  const auto tb1 = std::chrono::high_resolution_clock::now();
  r_adv_ms += std::chrono::duration<double, std::milli>(tb1 - tb0).count();
}

static void cpu_gather_active_seed_tiles(const PyroSolverSettings &s,
                                         const PyroSparseMacGrid &g,
                                         Vector<int3> &r_dilate_tiles,
                                         Vector<int3> *r_keep_only_tiles = nullptr)
{
  const float v_keep_eps = s.prune_vel_eps;
  const float v_dilate_eps = std::max(s.prune_vel_eps, 5.0e-2f);
  for (int t = 0; t < g.num_tiles; ++t) {
    const int64_t base = int64_t(t) << 9;
    bool dilate_hit = false;
    bool keep_hit = false;
    for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
      const int64_t cid = base + loc;
      const float spd = std::max(
          {std::abs(g.vel[0][cid]), std::abs(g.vel[1][cid]), std::abs(g.vel[2][cid])});
      const bool scalar_hit = std::abs(g.density[cid]) > s.prune_density_eps ||
                              std::abs(g.temperature[cid]) > s.prune_temp_eps ||
                              std::abs(g.fuel[cid]) > s.prune_fuel_eps ||
                              std::abs(g.flame[cid]) > s.prune_flame_eps ||
                              std::abs(g.divergence[cid]) > 1.0e-4f;
      if (scalar_hit || spd > v_dilate_eps) {
        dilate_hit = true;
        break;
      }
      if (spd > v_keep_eps) {
        keep_hit = true;
      }
    }
    if (dilate_hit) {
      r_dilate_tiles.append(g.tile_coords[t]);
    }
    else if (keep_hit && r_keep_only_tiles != nullptr) {
      r_keep_only_tiles->append(g.tile_coords[t]);
    }
  }
}

static void cpu_apply_combustion(const PyroSparseMacGrid &g,
                                 const PyroCombustionSettings &c,
                                 const float dt,
                                 PyroSparseMacGrid &io_g)
{
  const float dt_safe = std::max(dt, 1.0e-5f);
  const float burn_f = 1.0f - std::exp(-std::max(c.burn_rate, 0.0f) * dt_safe);
  const float fl_decay = std::exp(-std::max(c.flame_decay, 0.0f) * dt_safe);
  const float cool_f = std::exp(-std::max(c.cooling_rate, 0.0f) * dt_safe);

  threading::parallel_for(IndexRange(g.num_tiles), 4, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int3 tc = g.tile_coords[t];
      const int64_t base = t << 9;
      for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
        const int gx = (tc.x << 3) + (loc & 7);
        const int gy = (tc.y << 3) + ((loc >> 3) & 7);
        const int gz = (tc.z << 3) + ((loc >> 6) & 7);
        const int64_t cid = base + loc;
        if (!cpu_cell_in_domain(g, gx, gy, gz) || g.phi_solid[cid] <= 0.0f) {
          continue;
        }
        float dens = std::max(io_g.density[cid], 0.0f);
        float temp = std::max(io_g.temperature[cid], 0.0f);
        float fuel = std::max(io_g.fuel[cid], 0.0f);
        float flame = std::max(io_g.flame[cid], 0.0f);
        float burned = 0.0f;
        if (c.enabled && fuel > 1.0e-6f && temp >= c.ignition_temp) {
          const float gate = cpu_smoothstep(c.ignition_temp, c.ignition_temp + 0.1f, temp);
          burned = std::min(fuel, fuel * burn_f * std::max(gate, 0.05f) * std::max(c.burn_efficiency, 0.0f));
          const float loss = std::min(fuel, burned * (1.0f + std::max(c.fuel_inefficiency, 0.0f)));
          fuel = std::max(fuel - loss, 0.0f);
          dens += burned * std::max(c.smoke_emit, 0.0f);
          temp += burned * std::max(c.heat_emit, 0.0f);
          io_g.divergence[cid] += (burned / dt_safe) * c.expansion_rate * c.div_scale;
        }
        flame = flame * fl_decay + burned * std::max(c.flame_emit, 0.0f);
        temp = c.ambient_temp + (temp - c.ambient_temp) * cool_f;
        io_g.density[cid] = dens;
        io_g.temperature[cid] = temp;
        io_g.fuel[cid] = fuel;
        io_g.flame[cid] = flame;
      }
    }
  });
}

static void cpu_apply_shaping(const PyroSparseMacGrid &g,
                              const PyroShapingSettings &sh,
                              const float ambient_temp,
                              const float sim_time,
                              const float dt,
                              PyroSparseMacGrid &io_g)
{
  const int64_t n = io_g.total_voxels();
  if (n <= 0 || dt <= 0.0f) {
    return;
  }

  if (sh.enable_buoyancy) {
    threading::parallel_for(IndexRange(io_g.num_tiles), 4, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int3 tc = io_g.tile_coords[t];
        const int64_t base = t << 9;
        for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
          const int gx = (tc.x << 3) + (loc & 7);
          const int gy = (tc.y << 3) + ((loc >> 3) & 7);
          const int gz = (tc.z << 3) + ((loc >> 6) & 7);
          const int64_t cid = base + loc;
          const bool in_c = cpu_cell_in_domain(io_g, gx, gy, gz) && io_g.phi_solid[cid] > 0.0f;
          const float fc = in_c ? (sh.buoyancy_lift * (io_g.temperature[cid] - ambient_temp) -
                                   sh.density_weight * io_g.density[cid]) :
                                  0.0f;
          const int offs[3][3] = {{-1, 0, 0}, {0, -1, 0}, {0, 0, -1}};
          for (int a = 0; a < 3; ++a) {
            if (std::abs(sh.up_axis[a]) < 1.0e-6f || io_g.open_weight[a][cid] <= 0.0f) {
              continue;
            }
            const int nid = io_g.neighbor_voxel(int(t), loc, offs[a][0], offs[a][1], offs[a][2]);
            const bool in_n = (nid >= 0) &&
                              cpu_cell_in_domain(io_g, gx + offs[a][0], gy + offs[a][1], gz + offs[a][2]) &&
                              io_g.phi_solid[nid] > 0.0f;
            if (!in_c && !in_n) {
              continue;
            }
            const float fn = in_n ? (sh.buoyancy_lift * (io_g.temperature[nid] - ambient_temp) -
                                     sh.density_weight * io_g.density[nid]) :
                                    fc;
            const float favg = (in_c && in_n) ? 0.5f * (fc + fn) : (in_c ? fc : fn);
            io_g.vel[a][cid] += sh.up_axis[a] * favg * dt;
          }
        }
      }
    });
  }

  if (sh.enable_vorticity && sh.vorticity > 0.0f) {
    Array<float3> curl(n, float3(0.0f));
    Array<float> cmag(n, 0.0f);
    Array<float3> force(n, float3(0.0f));
    auto cell_vel_of = [&](const int c0) -> float3 {
      const int t0 = c0 >> 9, l0 = c0 & 511;
      const int cxp = io_g.neighbor_voxel(t0, l0, 1, 0, 0);
      const int cyp = io_g.neighbor_voxel(t0, l0, 0, 1, 0);
      const int czp = io_g.neighbor_voxel(t0, l0, 0, 0, 1);
      return float3(
          0.5f * (io_g.vel[0][c0] + (cxp >= 0 ? io_g.vel[0][cxp] : io_g.vel[0][c0])),
          0.5f * (io_g.vel[1][c0] + (cyp >= 0 ? io_g.vel[1][cyp] : io_g.vel[1][c0])),
          0.5f * (io_g.vel[2][c0] + (czp >= 0 ? io_g.vel[2][czp] : io_g.vel[2][c0])));
    };
    threading::parallel_for(IndexRange(io_g.num_tiles), 4, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int3 tc = io_g.tile_coords[t];
        for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
          const int lx = loc & 7, ly = (loc >> 3) & 7, lz = (loc >> 6) & 7;
          const int gx = (tc.x << 3) + lx, gy = (tc.y << 3) + ly, gz = (tc.z << 3) + lz;
          const int64_t cid = (t << 9) | loc;
          if (!cpu_cell_in_domain(io_g, gx, gy, gz) || io_g.phi_solid[cid] <= 0.0f) {
            continue;
          }
          const float3 vc = cell_vel_of(int(cid));
          auto axis_deriv = [&](const int ddx, const int ddy, const int ddz) -> float3 {
            const int cp = io_g.neighbor_voxel(int(t), loc, ddx, ddy, ddz);
            const int cm = io_g.neighbor_voxel(int(t), loc, -ddx, -ddy, -ddz);
            const bool ok_p = (cp >= 0) &&
                              cpu_cell_in_domain(io_g, gx + ddx, gy + ddy, gz + ddz) &&
                              (io_g.phi_solid[cp] > 0.0f);
            const bool ok_m = (cm >= 0) &&
                              cpu_cell_in_domain(io_g, gx - ddx, gy - ddy, gz - ddz) &&
                              (io_g.phi_solid[cm] > 0.0f);
            if (ok_p && ok_m) {
              return (cell_vel_of(cp) - cell_vel_of(cm)) * (0.5f * io_g.inv_dx);
            }
            if (ok_p) {
              return (cell_vel_of(cp) - vc) * io_g.inv_dx;
            }
            if (ok_m) {
              return (vc - cell_vel_of(cm)) * io_g.inv_dx;
            }
            return float3(0.0f);
          };
          const float3 dv_dx = axis_deriv(1, 0, 0);
          const float3 dv_dy = axis_deriv(0, 1, 0);
          const float3 dv_dz = axis_deriv(0, 0, 1);
          const float3 o(dv_dy.z - dv_dz.y, dv_dz.x - dv_dx.z, dv_dx.y - dv_dy.x);
          curl[cid] = o;
          cmag[cid] = math::length(o);
        }
      }
    });
    threading::parallel_for(IndexRange(io_g.num_tiles), 4, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int3 tc = io_g.tile_coords[t];
        for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
          const int gx = (tc.x << 3) + (loc & 7);
          const int gy = (tc.y << 3) + ((loc >> 3) & 7);
          const int gz = (tc.z << 3) + ((loc >> 6) & 7);
          const int64_t cid = (t << 9) | loc;
          if (!cpu_cell_in_domain(io_g, gx, gy, gz) || io_g.phi_solid[cid] <= 0.0f) {
            continue;
          }
          const float cm_c = cmag[cid];
          auto axis_gmag = [&](const int ddx, const int ddy, const int ddz) -> float {
            const int cp = io_g.neighbor_voxel(int(t), loc, ddx, ddy, ddz);
            const int cm = io_g.neighbor_voxel(int(t), loc, -ddx, -ddy, -ddz);
            const bool ok_p = (cp >= 0) &&
                              cpu_cell_in_domain(io_g, gx + ddx, gy + ddy, gz + ddz) &&
                              (io_g.phi_solid[cp] > 0.0f);
            const bool ok_m = (cm >= 0) &&
                              cpu_cell_in_domain(io_g, gx - ddx, gy - ddy, gz - ddz) &&
                              (io_g.phi_solid[cm] > 0.0f);
            if (ok_p && ok_m) {
              return (cmag[cp] - cmag[cm]) * (0.5f * io_g.inv_dx);
            }
            if (ok_p) {
              return (cmag[cp] - cm_c) * io_g.inv_dx;
            }
            if (ok_m) {
              return (cm_c - cmag[cm]) * io_g.inv_dx;
            }
            return 0.0f;
          };
          const float3 gr(axis_gmag(1, 0, 0), axis_gmag(0, 1, 0), axis_gmag(0, 0, 1));
          const float len = math::length(gr);
          if (len > 1.0e-6f) {
            float3 f_conf = math::cross(gr / len, curl[cid]) * (sh.vorticity * io_g.dx * dt);
            const float v_mag = math::length(cell_vel_of(int(cid)));
            const float f_cap = std::min(0.35f * v_mag + 0.12f, 0.85f);
            const float f_len = math::length(f_conf);
            if (f_len > f_cap && f_len > 1.0e-8f) {
              f_conf *= (f_cap / f_len);
            }
            force[cid] = f_conf;
          }
        }
      }
    });
    threading::parallel_for(IndexRange(io_g.num_tiles), 4, [&](const IndexRange range) {
      for (const int64_t t : range) {
        for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
          const int64_t cid = (t << 9) | loc;
          const int offs[3][3] = {{-1, 0, 0}, {0, -1, 0}, {0, 0, -1}};
          for (int a = 0; a < 3; ++a) {
            if (io_g.open_weight[a][cid] > 0.0f) {
              const int nid = io_g.neighbor_voxel(int(t), loc, offs[a][0], offs[a][1], offs[a][2]);
              io_g.vel[a][cid] += 0.5f * (force[cid][a] + (nid >= 0 ? force[nid][a] : force[cid][a]));
            }
          }
        }
      }
    });
  }

  if (sh.enable_turbulence && sh.turbulence_strength > 0.0f) {
    const int oct = std::clamp(sh.turbulence_octaves, 1, 6);
    const float rough = std::clamp(sh.turbulence_roughness, 0.1f, 0.95f);
    const float phase = sim_time * sh.turbulence_speed;
    auto cell_turb_mask = [&](const int c, const int cx, const int cy, const int cz) -> float {
      if (c < 0 || !cpu_cell_in_domain(io_g, cx, cy, cz) || io_g.phi_solid[c] <= 0.0f) {
        return 0.0f;
      }
      const float d = io_g.density[c];
      const float t_val = io_g.temperature[c];
      const float act = std::max({d, t_val, io_g.fuel[c], io_g.flame[c]});
      if (act <= 1.0e-3f) {
        return 0.0f;
      }
      float m = cpu_smoothstep(1.0e-3f, 0.02f, act);
      if (sh.turbulence_influence_temp > 0.0f) {
        m *= cpu_smoothstep(0.0f, sh.turbulence_influence_temp, t_val);
      }
      if (sh.turbulence_influence_density > 0.0f) {
        m *= cpu_smoothstep(0.0f, sh.turbulence_influence_density, d);
      }
      return m;
    };
    threading::parallel_for(IndexRange(io_g.num_tiles), 4, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int3 tc = io_g.tile_coords[t];
        const int64_t base = t << 9;
        for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
          const int gx = (tc.x << 3) + (loc & 7);
          const int gy = (tc.y << 3) + ((loc >> 3) & 7);
          const int gz = (tc.z << 3) + ((loc >> 6) & 7);
          const int64_t cid = base + loc;
          const float mc = cell_turb_mask(int(cid), gx, gy, gz);

          if (io_g.open_weight[0][cid] > 0.0f) {
            const int cxm = io_g.neighbor_voxel(int(t), loc, -1, 0, 0);
            const float mfx = 0.5f * (mc + cell_turb_mask(cxm, gx - 1, gy, gz));
            if (mfx > 1.0e-4f) {
              const float3 fwp(io_g.origin.x + float(gx) * io_g.dx,
                               io_g.origin.y + (float(gy) + 0.5f) * io_g.dx,
                               io_g.origin.z + (float(gz) + 0.5f) * io_g.dx);
              const float3 cn = cpu_curl_noise3_scaled(
                  fwp, sh.turbulence_scale, phase, oct, rough, io_g.dx);
              io_g.vel[0][cid] += cn.x * (sh.turbulence_strength * mfx * dt);
            }
          }
          if (io_g.open_weight[1][cid] > 0.0f) {
            const int cym = io_g.neighbor_voxel(int(t), loc, 0, -1, 0);
            const float mfy = 0.5f * (mc + cell_turb_mask(cym, gx, gy - 1, gz));
            if (mfy > 1.0e-4f) {
              const float3 fwp(io_g.origin.x + (float(gx) + 0.5f) * io_g.dx,
                               io_g.origin.y + float(gy) * io_g.dx,
                               io_g.origin.z + (float(gz) + 0.5f) * io_g.dx);
              const float3 cn = cpu_curl_noise3_scaled(
                  fwp, sh.turbulence_scale, phase, oct, rough, io_g.dx);
              io_g.vel[1][cid] += cn.y * (sh.turbulence_strength * mfy * dt);
            }
          }
          if (io_g.open_weight[2][cid] > 0.0f) {
            const int czm = io_g.neighbor_voxel(int(t), loc, 0, 0, -1);
            const float mfz = 0.5f * (mc + cell_turb_mask(czm, gx, gy, gz - 1));
            if (mfz > 1.0e-4f) {
              const float3 fwp(io_g.origin.x + (float(gx) + 0.5f) * io_g.dx,
                               io_g.origin.y + (float(gy) + 0.5f) * io_g.dx,
                               io_g.origin.z + float(gz) * io_g.dx);
              const float3 cn = cpu_curl_noise3_scaled(
                  fwp, sh.turbulence_scale, phase, oct, rough, io_g.dx);
              io_g.vel[2][cid] += cn.z * (sh.turbulence_strength * mfz * dt);
            }
          }
        }
      }
    });
  }

  if (sh.enable_disturbance && sh.disturbance_strength > 0.0f) {
    const int oct = std::clamp(sh.disturbance_octaves, 1, 5);
    const float phase = sim_time * 0.6f;
    Array<float3> force(n, float3(0.0f));
    threading::parallel_for(IndexRange(io_g.num_tiles), 4, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int3 tc = io_g.tile_coords[t];
        const int64_t base = t << 9;
        for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
          const int gx = (tc.x << 3) + (loc & 7);
          const int gy = (tc.y << 3) + ((loc >> 3) & 7);
          const int gz = (tc.z << 3) + ((loc >> 6) & 7);
          const int64_t cid = base + loc;
          if (!cpu_cell_in_domain(io_g, gx, gy, gz) || io_g.phi_solid[cid] <= 0.0f) {
            continue;
          }
          const float act = std::max({io_g.density[cid], io_g.temperature[cid] * 0.25f, io_g.flame[cid]});
          if (act <= sh.disturbance_threshold) {
            continue;
          }
          const float3 wp = io_g.cell_center_world(gx, gy, gz);
          const float3 cn = cpu_curl_noise3_scaled(
              wp, sh.disturbance_scale, phase, oct, 0.55f, io_g.dx);
          const float clen = math::length(cn);
          if (clen <= 1.0e-5f) {
            continue;
          }
          const float gate = cpu_smoothstep(
              sh.disturbance_threshold, sh.disturbance_threshold * 3.0f + 0.02f, act);
          if (sh.disturbance_rotate_only) {
            const int cxp = io_g.neighbor_voxel(int(t), loc, 1, 0, 0);
            const int cyp = io_g.neighbor_voxel(int(t), loc, 0, 1, 0);
            const int czp = io_g.neighbor_voxel(int(t), loc, 0, 0, 1);
            const float3 v(
                0.5f * (io_g.vel[0][cid] + (cxp >= 0 ? io_g.vel[0][cxp] : io_g.vel[0][cid])),
                0.5f * (io_g.vel[1][cid] + (cyp >= 0 ? io_g.vel[1][cyp] : io_g.vel[1][cid])),
                0.5f * (io_g.vel[2][cid] + (czp >= 0 ? io_g.vel[2][czp] : io_g.vel[2][cid])));
            const float3 k = cn / clen;
            const float th = std::clamp(sh.disturbance_strength * clen * gate * dt, -0.75f, 0.75f);
            const float ct = std::cos(th), st = std::sin(th);
            const float3 vr = v * ct + math::cross(k, v) * st + k * math::dot(k, v) * (1.0f - ct);
            force[cid] = vr - v;
          }
          else {
            const float sc = sh.disturbance_strength * gate * dt;
            force[cid] = cn * sc;
          }
        }
      }
    });
    threading::parallel_for(IndexRange(io_g.num_tiles), 4, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int64_t base = t << 9;
        for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
          const int64_t cid = base + loc;
          const int offs[3][3] = {{-1, 0, 0}, {0, -1, 0}, {0, 0, -1}};
          for (int a = 0; a < 3; ++a) {
            if (io_g.open_weight[a][cid] > 0.0f) {
              const int nid = io_g.neighbor_voxel(int(t), loc, offs[a][0], offs[a][1], offs[a][2]);
              io_g.vel[a][cid] += 0.5f * (force[cid][a] + (nid >= 0 ? force[nid][a] : force[cid][a]));
            }
          }
        }
      }
    });
  }

  if (sh.enable_dissipation) {
    const float fd = std::exp(-std::max(sh.density_dissipation, 0.0f) * dt);
    const float ft = std::exp(-std::max(sh.temperature_dissipation, 0.0f) * dt);
    const float ffu = std::exp(-std::max(sh.fuel_dissipation, 0.0f) * dt);
    const float ffl = std::exp(-std::max(sh.flame_dissipation, 0.0f) * dt);
    const float fv = std::exp(-std::max(sh.velocity_dissipation, 0.0f) * dt);
    threading::parallel_for(IndexRange(n), 4096, [&](const IndexRange range) {
      for (const int64_t cid : range) {
        io_g.density[cid] *= fd;
        io_g.temperature[cid] = ambient_temp + (io_g.temperature[cid] - ambient_temp) * ft;
        io_g.fuel[cid] *= ffu;
        io_g.flame[cid] *= ffl;
        for (int a = 0; a < 3; ++a) {
          if (io_g.open_weight[a][cid] > 0.0f) {
            io_g.vel[a][cid] *= fv;
          }
        }
      }
    });
  }
}

static void cpu_compute_stats(const PyroSparseMacGrid &g, PyroSolverStats &r_stats)
{
  r_stats.active_tiles = g.num_tiles;
  r_stats.active_voxels = int(g.total_voxels());
  r_stats.grid_x = g.domain_max_cell.x - g.domain_min_cell.x;
  r_stats.grid_y = g.domain_max_cell.y - g.domain_min_cell.y;
  r_stats.grid_z = g.domain_max_cell.z - g.domain_min_cell.z;
  double mspd = 0.0, md = 0.0, mt = 0.0;
  for (int t = 0; t < g.num_tiles; ++t) {
    const int3 tc = g.tile_coords[t];
    const int64_t base = int64_t(t) << 9;
    for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
      const int gx = (tc.x << 3) + (loc & 7);
      const int gy = (tc.y << 3) + ((loc >> 3) & 7);
      const int gz = (tc.z << 3) + ((loc >> 6) & 7);
      const int64_t cid = base + loc;
      mspd = std::max(
          mspd,
          double(std::max({std::abs(g.vel[0][cid]), std::abs(g.vel[1][cid]), std::abs(g.vel[2][cid])})));
      if (cpu_cell_in_domain(g, gx, gy, gz) && g.phi_solid[cid] > 0.0f) {
        md = std::max(md, double(g.density[cid]));
        mt = std::max(mt, double(g.temperature[cid]));
      }
    }
  }
  r_stats.max_divergence_after_project = cpu_compute_constrained_div(g, true);
  r_stats.max_speed = mspd;
  r_stats.max_density = md;
  r_stats.max_temperature = mt;
}

static void merge_shaping_list(const Span<PyroShapingSettings> shapings,
                               PyroShapingSettings &r_merged)
{
  if (shapings.is_empty()) {
    r_merged = {};
    r_merged.enable_buoyancy = true;
    r_merged.enable_vorticity = true;
    r_merged.enable_dissipation = true;
    return;
  }
  r_merged = {};
  r_merged.enable_buoyancy = false;
  r_merged.buoyancy_lift = 0.0f;
  r_merged.density_weight = 0.0f;
  r_merged.enable_vorticity = false;
  r_merged.vorticity = 0.0f;
  r_merged.enable_turbulence = false;
  r_merged.turbulence_strength = 0.0f;
  r_merged.enable_disturbance = false;
  r_merged.disturbance_strength = 0.0f;
  r_merged.enable_dissipation = false;
  r_merged.density_dissipation = 0.0f;
  r_merged.temperature_dissipation = 0.0f;
  r_merged.fuel_dissipation = 0.0f;
  r_merged.flame_dissipation = 0.0f;
  r_merged.velocity_dissipation = 0.0f;

  for (const PyroShapingSettings &s : shapings) {
    if (s.enable_buoyancy) {
      r_merged.enable_buoyancy = true;
      r_merged.buoyancy_lift += s.buoyancy_lift;
      r_merged.density_weight += s.density_weight;
      r_merged.up_axis = s.up_axis;
    }
    if (s.enable_vorticity) {
      r_merged.enable_vorticity = true;
      r_merged.vorticity += s.vorticity;
    }
    if (s.enable_turbulence) {
      r_merged.enable_turbulence = true;
      r_merged.turbulence_strength += s.turbulence_strength;
      r_merged.turbulence_scale = s.turbulence_scale;
      r_merged.turbulence_octaves = s.turbulence_octaves;
      r_merged.turbulence_roughness = s.turbulence_roughness;
      r_merged.turbulence_speed = s.turbulence_speed;
      r_merged.turbulence_influence_temp = std::max(r_merged.turbulence_influence_temp,
                                                    s.turbulence_influence_temp);
      r_merged.turbulence_influence_density = std::max(r_merged.turbulence_influence_density,
                                                       s.turbulence_influence_density);
    }
    if (s.enable_disturbance) {
      r_merged.enable_disturbance = true;
      r_merged.disturbance_strength += s.disturbance_strength;
      r_merged.disturbance_scale = s.disturbance_scale;
      r_merged.disturbance_threshold = s.disturbance_threshold;
      r_merged.disturbance_octaves = s.disturbance_octaves;
      r_merged.disturbance_rotate_only = s.disturbance_rotate_only;
    }
    if (s.enable_dissipation) {
      r_merged.enable_dissipation = true;
      r_merged.density_dissipation += s.density_dissipation;
      r_merged.temperature_dissipation += s.temperature_dissipation;
      r_merged.fuel_dissipation += s.fuel_dissipation;
      r_merged.flame_dissipation += s.flame_dissipation;
      r_merged.velocity_dissipation += s.velocity_dissipation;
    }
  }
}

struct SparseExportStorage {
  Vector<int32_t> coords;
  Vector<float> density, temperature, fuel, flame, vx, vy, vz, div, press;
};

static void sparse_export_resize_cb(void *userdata,
                                    const int num_tiles,
                                    int32_t **out_coords,
                                    float **out_density,
                                    float **out_temperature,
                                    float **out_fuel,
                                    float **out_flame,
                                    float **out_vx,
                                    float **out_vy,
                                    float **out_vz,
                                    float **out_div,
                                    float **out_press)
{
  SparseExportStorage &st = *static_cast<SparseExportStorage *>(userdata);
  const int64_t nv = int64_t(num_tiles) * PYRO_TILE_VOXELS;
  st.coords.resize(int64_t(num_tiles) * 3);
  if (out_coords) {
    *out_coords = st.coords.data();
  }
  auto prep = [&](Vector<float> &v, float **out_p) {
    if (out_p) {
      v.resize(nv);
      *out_p = v.data();
    }
  };
  prep(st.density, out_density);
  prep(st.temperature, out_temperature);
  prep(st.fuel, out_fuel);
  prep(st.flame, out_flame);
  prep(st.vx, out_vx);
  prep(st.vy, out_vy);
  prep(st.vz, out_vz);
  prep(st.div, out_div);
  prep(st.press, out_press);
}

static void compact_export_resize_cb(void *userdata,
                                     const int virtual_res,
                                     const int ox,
                                     const int oy,
                                     const int oz,
                                     const int rx,
                                     const int ry,
                                     const int rz,
                                     float **out_d,
                                     float **out_t,
                                     float **out_fl,
                                     float **out_fu,
                                     float **out_v)
{
  PyroCompactFieldsHost &dst = *static_cast<PyroCompactFieldsHost *>(userdata);
  dst.virtual_res = virtual_res;
  dst.grid_origin = int3(ox, oy, oz);
  dst.active_res = int3(rx, ry, rz);
  const int64_t nv = int64_t(rx) * ry * rz;
  if (nv <= 0) {
    dst.density.clear();
    dst.temperature.clear();
    dst.flame.clear();
    dst.fuel.clear();
    dst.velocity.clear();
    if (out_d) *out_d = nullptr;
    if (out_t) *out_t = nullptr;
    if (out_fl) *out_fl = nullptr;
    if (out_fu) *out_fu = nullptr;
    if (out_v) *out_v = nullptr;
    return;
  }
  dst.density.resize(nv);
  dst.temperature.resize(nv);
  dst.flame.resize(nv);
  if (out_d) *out_d = dst.density.data();
  if (out_t) *out_t = dst.temperature.data();
  if (out_fl) *out_fl = dst.flame.data();
  if (out_fu) {
    dst.fuel.resize(nv);
    *out_fu = dst.fuel.data();
  }
  if (out_v) {
    dst.velocity.resize(nv * 3);
    *out_v = dst.velocity.data();
  }
}

static PyroCudaGridConfig make_cuda_grid_cfg(const PyroSolverSettings &s)
{
  PyroCudaGridConfig cfg{};
  const float dx = std::max(s.voxel_size, 1.0e-5f);
  cfg.dx = dx;
  cfg.inv_dx = 1.0f / dx;
  cfg.origin = {s.domain_min.x, s.domain_min.y, s.domain_min.z};
  cfg.domain_min = {s.domain_min.x, s.domain_min.y, s.domain_min.z};
  cfg.domain_max = {s.domain_max.x, s.domain_max.y, s.domain_max.z};
  cfg.domain_min_cell = {0, 0, 0};
  cfg.domain_max_cell = {
      std::max(1, int(std::ceil((s.domain_max.x - s.domain_min.x) / dx))),
      std::max(1, int(std::ceil((s.domain_max.y - s.domain_min.y) / dx))),
      std::max(1, int(std::ceil((s.domain_max.z - s.domain_min.z) / dx)))};
  cfg.closed_bounds_mask = uint8_t(s.closed_bounds_mask & 0x3F);
  cfg.clip_to_domain = s.clip_to_domain;
  cfg.ground_collision = s.ground_collision;
  cfg.ground_axis = s.ground_axis;
  cfg.ground_height = s.ground_height;
  cfg.tile_padding = std::clamp(s.tile_padding, 0, 3);
  cfg.prune_density_eps = s.prune_density_eps;
  cfg.prune_temp_eps = s.prune_temp_eps;
  cfg.prune_fuel_eps = s.prune_fuel_eps;
  cfg.prune_flame_eps = s.prune_flame_eps;
  cfg.prune_vel_eps = s.prune_vel_eps;
  return cfg;
}

static PyroSolverSettings make_gte_solver_settings(const PyroCompactVolumeDesc &desc)
{
  PyroSolverSettings s{};
  const int vres = std::max(desc.virtual_res, 16);
  s.domain_min = float3(0.0f, 0.0f, 0.0f);
  s.domain_max = float3(1.0f, 1.0f, 1.0f);
  s.voxel_size = 1.0f / float(vres);
  s.closed_bounds_mask = (desc.boundary_mode != 0) ? PYRO_BOUND_ALL_CLOSED : PYRO_BOUND_NONE;
  s.clip_to_domain = true;
  s.ground_collision = desc.ground_collision;
  s.ground_axis = 1; /* +Y up in GTE! */
  s.ground_height = desc.ground_height;
  s.tile_padding = 1;
  return s;
}

static void gte_export_cpu_compact(const PyroSolverSettings &s,
                                   const PyroSparseMacGrid &g,
                                   const bool export_fuel_vel,
                                   PyroCompactFieldsHost *out_dst)
{
  if (!out_dst) {
    return;
  }
  const int vres = std::max(g.domain_max_cell.x - g.domain_min_cell.x, 16);
  int minx = INT_MAX, miny = INT_MAX, minz = INT_MAX;
  int maxx = INT_MIN, maxy = INT_MIN, maxz = INT_MIN;

  for (int t = 0; t < g.num_tiles; ++t) {
    const int3 tc = g.tile_coords[t];
    const int64_t base = int64_t(t) << 9;
    for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
      const int gx = (tc.x << 3) + (loc & 7);
      const int gy = (tc.y << 3) + ((loc >> 3) & 7);
      const int gz = (tc.z << 3) + ((loc >> 6) & 7);
      if (!cpu_cell_in_domain(g, gx, gy, gz)) {
        continue;
      }
      const int64_t cid = base + loc;
      if (g.density[cid] > 1.0e-5f || g.temperature[cid] > 1.0e-4f || g.flame[cid] > 1.0e-5f ||
          g.fuel[cid] > 1.0e-5f ||
          (export_fuel_vel && (std::abs(g.vel[0][cid]) > 1.0e-5f ||
                               std::abs(g.vel[1][cid]) > 1.0e-5f ||
                               std::abs(g.vel[2][cid]) > 1.0e-5f)))
      {
        minx = std::min(minx, gx);
        miny = std::min(miny, gy);
        minz = std::min(minz, gz);
        maxx = std::max(maxx, gx);
        maxy = std::max(maxy, gy);
        maxz = std::max(maxz, gz);
      }
    }
  }
  if (minx > maxx) {
    out_dst->virtual_res = vres;
    out_dst->grid_origin = int3(0);
    out_dst->active_res = int3(0);
    return;
  }
  const int ox = std::max(minx - 2, g.domain_min_cell.x);
  const int oy = std::max(miny - 2, g.domain_min_cell.y);
  const int oz = std::max(minz - 2, g.domain_min_cell.z);
  const int ex = std::min(maxx + 3, g.domain_max_cell.x);
  const int ey = std::min(maxy + 3, g.domain_max_cell.y);
  const int ez = std::min(maxz + 3, g.domain_max_cell.z);
  const int rx = std::max(ex - ox, 1), ry = std::max(ey - oy, 1), rz = std::max(ez - oz, 1);

  float *od = nullptr, *ot = nullptr, *ofl = nullptr, *ofu = nullptr, *ov = nullptr;
  compact_export_resize_cb(out_dst,
                           vres,
                           ox,
                           oy,
                           oz,
                           rx,
                           ry,
                           rz,
                           &od,
                           &ot,
                           &ofl,
                           export_fuel_vel ? &ofu : nullptr,
                           export_fuel_vel ? &ov : nullptr);
  for (int z = 0; z < rz; ++z) {
    for (int y = 0; y < ry; ++y) {
      for (int x = 0; x < rx; ++x) {
        const int64_t dst_i = (int64_t(z) * ry + y) * rx + x;
        const int cid = g.find_voxel(ox + x, oy + y, oz + z);
        if (cid >= 0) {
          od[dst_i] = g.density[cid];
          ot[dst_i] = g.temperature[cid];
          ofl[dst_i] = g.flame[cid];
          if (ofu) {
            ofu[dst_i] = g.fuel[cid];
          }
          if (ov) {
            ov[dst_i * 3 + 0] = g.vel[0][cid];
            ov[dst_i * 3 + 1] = g.vel[1][cid];
            ov[dst_i * 3 + 2] = g.vel[2][cid];
          }
        }
      }
    }
  }
  (void)s;
}

static void cpu_apply_param_source(const PyroCudaParamSource &ps,
                                   const float dt,
                                   PyroSparseMacGrid &g)
{
  if (g.num_tiles <= 0) {
    return;
  }
  const uint32_t seed_u = uint32_t(int(ps.seed * 131.0f) + 17);
  const float edge0 = 1.0f - std::clamp(ps.falloff, 0.01f, 0.99f);
  const float inv_rx = 1.0f / std::max(ps.radius.x, 1.0e-5f);
  const float inv_ry = 1.0f / std::max(ps.radius.y, 1.0e-5f);
  const float inv_rz = 1.0f / std::max(ps.radius.z, 1.0e-5f);
  const float vel_blend = (ps.mode == 0) ? std::min(dt * 4.0f, 1.0f) : 1.0f;

  auto eval_src_at = [&](const float3 &p, float &out_w, float3 &out_rdir) -> bool {
    const float dx_s = p.x - ps.center.x;
    const float dy_s = p.y - ps.center.y;
    const float dz_s = p.z - ps.center.z;
    const float nx = dx_s * inv_rx;
    const float ny = dy_s * inv_ry;
    const float nz = dz_s * inv_rz;
    const float dnorm = (ps.shape == 1) ? std::max({std::abs(nx), std::abs(ny), std::abs(nz)}) :
                                          std::sqrt(nx * nx + ny * ny + nz * nz);
    if (dnorm >= 1.0f) {
      return false;
    }
    float w = 1.0f - cpu_smoothstep(edge0, 1.0f, dnorm);
    if (ps.noise_amount > 0.0f) {
      const float n = cpu_fbm3(p.x * ps.noise_scale + ps.sim_time * ps.noise_speed,
                               p.y * ps.noise_scale,
                               p.z * ps.noise_scale,
                               3,
                               0.5f,
                               seed_u);
      w *= std::max(0.0f, 1.0f + ps.noise_amount * (2.0f * n));
    }
    if (w <= 1.0e-5f) {
      return false;
    }
    const float rlen = std::sqrt(dx_s * dx_s + dy_s * dy_s + dz_s * dz_s);
    out_rdir = (rlen > 1.0e-5f) ? float3(dx_s / rlen, dy_s / rlen, dz_s / rlen) : float3(0.0f);
    out_w = w;
    return true;
  };

  threading::parallel_for(IndexRange(g.num_tiles), 4, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int3 tc = g.tile_coords[t];
      const int64_t base = t << 9;
      for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
        const int gx = (tc.x << 3) + (loc & 7);
        const int gy = (tc.y << 3) + ((loc >> 3) & 7);
        const int gz = (tc.z << 3) + ((loc >> 6) & 7);
        const int64_t cid = base + loc;

        if (cpu_cell_in_domain(g, gx, gy, gz) && g.phi_solid[cid] > 0.0f) {
          float w = 0.0f;
          float3 rdir;
          if (eval_src_at(g.cell_center_world(gx, gy, gz), w, rdir)) {
            const float sd = ps.density * w;
            const float st = ps.temperature * w;
            const float sfu = ps.fuel * w;
            const float sfl = ps.flame * w;
            const float sdiv = ps.divergence * w;
            if (ps.mode == 0) {
              g.density[cid] += sd * dt;
              g.temperature[cid] += st * dt;
              g.fuel[cid] += sfu * dt;
              g.flame[cid] += sfl * dt;
              g.divergence[cid] += sdiv;
            }
            else if (ps.mode == 1) {
              g.density[cid] = std::max(g.density[cid], sd);
              g.temperature[cid] = std::max(g.temperature[cid], st);
              g.fuel[cid] = std::max(g.fuel[cid], sfu);
              g.flame[cid] = std::max(g.flame[cid], sfl);
              g.divergence[cid] += sdiv;
            }
            else {
              g.density[cid] = g.density[cid] * (1.0f - w) + sd;
              g.temperature[cid] = g.temperature[cid] * (1.0f - w) + st;
              g.fuel[cid] = g.fuel[cid] * (1.0f - w) + sfu;
              g.flame[cid] = g.flame[cid] * (1.0f - w) + sfl;
              g.divergence[cid] += sdiv;
            }
          }
        }

        const float base_vel[3] = {ps.velocity.x, ps.velocity.y, ps.velocity.z};
        for (int axis = 0; axis < 3; ++axis) {
          if (g.open_weight[axis][cid] <= 0.0f) {
            continue;
          }
          const float3 fpos(g.origin.x + (float(gx) + ((axis == 0) ? 0.0f : 0.5f)) * g.dx,
                            g.origin.y + (float(gy) + ((axis == 1) ? 0.0f : 0.5f)) * g.dx,
                            g.origin.z + (float(gz) + ((axis == 2) ? 0.0f : 0.5f)) * g.dx);
          float fw = 0.0f;
          float3 frdir;
          if (!eval_src_at(fpos, fw, frdir)) {
            continue;
          }
          const float comp_vel = (base_vel[axis] + frdir[axis] * ps.radial_speed) * fw;
          if (ps.mode == 0) {
            g.vel[axis][cid] += comp_vel * dt;
          }
          else if (ps.mode == 1) {
            if (std::abs(comp_vel) > std::abs(g.vel[axis][cid])) {
              g.vel[axis][cid] = comp_vel;
            }
          }
          else {
            g.vel[axis][cid] = g.vel[axis][cid] * (1.0f - fw * vel_blend) + comp_vel * vel_blend;
          }
        }
      }
    }
  });
}

static void cpu_apply_dense_batches(
    const Span<std::shared_ptr<const PreparedDenseBatchHost>> dense_batches,
    const float dt,
    const bool frame0_only,
    PyroSparseMacGrid &g)
{
  const int64_t n = g.total_voxels();
  if (n <= 0 || dense_batches.is_empty()) {
    return;
  }
  Array<float> acc_v[3] = {Array<float>(n, 0.0f), Array<float>(n, 0.0f), Array<float>(n, 0.0f)};
  Array<float> acc_mask(n, 0.0f);

  for (const std::shared_ptr<const PreparedDenseBatchHost> &b_ptr : dense_batches) {
    if (!b_ptr) {
      continue;
    }
    const PreparedDenseBatchHost &b = *b_ptr;
    if (frame0_only && b.continuous && b.mode == 0) {
      continue;
    }
    acc_v[0].fill(0.0f);
    acc_v[1].fill(0.0f);
    acc_v[2].fill(0.0f);
    acc_mask.fill(0.0f);

    for (const int64_t i : b.gx.index_range()) {
      const int cid = g.find_voxel(b.gx[i], b.gy[i], b.gz[i]);
      if (cid < 0 || g.phi_solid[cid] <= 0.0f) {
        continue;
      }
      if (b.mode == 0) {
        g.density[cid] += b.density[i] * dt;
        g.temperature[cid] += b.temperature[i] * dt;
        g.fuel[cid] += b.fuel[i] * dt;
        g.flame[cid] += b.flame[i] * dt;
        g.divergence[cid] += b.divergence[i];
        acc_v[0][cid] += b.vx[i];
        acc_v[1][cid] += b.vy[i];
        acc_v[2][cid] += b.vz[i];
        acc_mask[cid] = 1.0f;
      }
      else if (b.mode == 1) {
        g.density[cid] = std::max(g.density[cid], b.density[i]);
        g.temperature[cid] = std::max(g.temperature[cid], b.temperature[i]);
        g.fuel[cid] = std::max(g.fuel[cid], b.fuel[i]);
        g.flame[cid] = std::max(g.flame[cid], b.flame[i]);
        g.divergence[cid] += b.divergence[i];
        const float bv[3] = {b.vx[i], b.vy[i], b.vz[i]};
        for (int a = 0; a < 3; ++a) {
          if (acc_mask[cid] <= 0.0f || std::abs(bv[a]) > std::abs(acc_v[a][cid])) {
            acc_v[a][cid] = bv[a];
          }
        }
        acc_mask[cid] = 1.0f;
      }
      else {
        g.density[cid] = b.density[i];
        g.temperature[cid] = b.temperature[i];
        g.fuel[cid] = b.fuel[i];
        g.flame[cid] = b.flame[i];
        g.divergence[cid] += b.divergence[i];
        acc_v[0][cid] = b.vx[i];
        acc_v[1][cid] = b.vy[i];
        acc_v[2][cid] = b.vz[i];
        acc_mask[cid] = 1.0f;
      }
    }

    threading::parallel_for(IndexRange(g.num_tiles), 4, [&](const IndexRange range) {
      const int offs[3][3] = {{-1, 0, 0}, {0, -1, 0}, {0, 0, -1}};
      for (const int64_t t : range) {
        const int64_t base = t << 9;
        for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
          const int64_t cid = base + loc;
          const bool h_c = (acc_mask[cid] > 0.0f);
          for (int a = 0; a < 3; ++a) {
            if (g.open_weight[a][cid] <= 0.0f) {
              continue;
            }
            const int nid = g.neighbor_voxel(int(t), loc, offs[a][0], offs[a][1], offs[a][2]);
            const bool h_n = (nid >= 0) && (acc_mask[nid] > 0.0f);
            if (!h_c && !h_n) {
              continue;
            }
            if (b.mode == 0) {
              const float vc = h_c ? acc_v[a][cid] : 0.0f;
              const float vn = h_n ? acc_v[a][nid] : 0.0f;
              g.vel[a][cid] += 0.5f * (vc + vn) * dt;
            }
            else {
              const float sv = (h_c && h_n) ? 0.5f * (acc_v[a][cid] + acc_v[a][nid]) :
                                              (h_c ? acc_v[a][cid] : acc_v[a][nid]);
              if (b.mode == 1) {
                if (std::abs(sv) > std::abs(g.vel[a][cid])) {
                  g.vel[a][cid] = sv;
                }
              }
              else {
                g.vel[a][cid] = sv;
              }
            }
          }
        }
      }
    });
  }
}

}  // namespace

/* -------------------------------------------------------------------- */
/* Public C++ Interface (`GEO_pyro_solver.hh`)                          */
/* -------------------------------------------------------------------- */

bool pyro_cuda_is_available()
{
#ifdef WITH_FLIP_CUDA
  return pyro_cuda_check_available();
#else
  return false;
#endif
}

bool pyro_volume_has_sim_tag(const Volume *volume)
{
#ifdef WITH_OPENVDB
  if (volume == nullptr) {
    return false;
  }
  const bke::VolumeGridData *gd = BKE_volume_grid_find(volume, pyro_names::grid_density);
  if (gd == nullptr) {
    return false;
  }
  if (gd->gpu_display_source() != nullptr) {
    return true;
  }
  bke::VolumeTreeAccessToken token;
  const openvdb::GridBase &base = gd->grid(token);
  return base.getMetadata<openvdb::BoolMetadata>("bikini_pyro_sim") != nullptr;
#else
  UNUSED_VARS(volume);
  return false;
#endif
}

namespace {

#if defined(WITH_FLIP_CUDA) && defined(WITH_OPENVDB)
struct PyroGpuSnapshotCache {
  uint64_t snapshot_id = 0;
  float dx = 0.05f;
  float3 domain_min = float3(0.0f);
  float3 domain_max = float3(1.0f);
  uint8_t closed_bounds_mask = 0;
  bool clip_to_domain = true;
  bool export_vel = false;
  bool export_fuel_flame = false;
  bool export_div_pressure = false;

  std::mutex mutex;
  bool initialized = false;
  bool valid = false;
  PyroSparseMacGrid grid;

  ~PyroGpuSnapshotCache()
  {
    if (snapshot_id != 0) {
      pyro_cuda_snapshot_release(snapshot_id);
      snapshot_id = 0;
    }
  }

  bool ensure_materialized()
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (initialized) {
      return valid;
    }
    initialized = true;
    if (snapshot_id == 0) {
      return false;
    }
    SparseExportStorage sp_out;
    PyroCudaHostOutBuffers host_out{};
    host_out.userdata = &sp_out;
    host_out.resize_sparse = sparse_export_resize_cb;
    if (!pyro_cuda_snapshot_export_sparse(
            snapshot_id, export_vel, export_fuel_flame, export_div_pressure, host_out))
    {
      return false;
    }
    grid.configure_transform(dx, domain_min, domain_max, closed_bounds_mask, clip_to_domain);
    const int nt = int(sp_out.coords.size() / 3);
    Vector<int3> tcoords(nt);
    for (int t = 0; t < nt; ++t) {
      tcoords[t] = int3(
          sp_out.coords[t * 3 + 0], sp_out.coords[t * 3 + 1], sp_out.coords[t * 3 + 2]);
    }
    grid.activate_tiles(tcoords, 0);
    if (nt > 0 && grid.num_tiles == nt) {
      const size_t nbytes = size_t(nt) * PYRO_TILE_VOXELS * sizeof(float);
      if (!sp_out.density.is_empty()) {
        std::memcpy(grid.density.data(), sp_out.density.data(), nbytes);
      }
      if (!sp_out.temperature.is_empty()) {
        std::memcpy(grid.temperature.data(), sp_out.temperature.data(), nbytes);
      }
      if (!sp_out.fuel.is_empty()) {
        std::memcpy(grid.fuel.data(), sp_out.fuel.data(), nbytes);
      }
      if (!sp_out.flame.is_empty()) {
        std::memcpy(grid.flame.data(), sp_out.flame.data(), nbytes);
      }
      if (!sp_out.vx.is_empty()) {
        std::memcpy(grid.vel[0].data(), sp_out.vx.data(), nbytes);
      }
      if (!sp_out.vy.is_empty()) {
        std::memcpy(grid.vel[1].data(), sp_out.vy.data(), nbytes);
      }
      if (!sp_out.vz.is_empty()) {
        std::memcpy(grid.vel[2].data(), sp_out.vz.data(), nbytes);
      }
      if (!sp_out.div.is_empty()) {
        std::memcpy(grid.divergence.data(), sp_out.div.data(), nbytes);
      }
      if (!sp_out.press.is_empty()) {
        std::memcpy(grid.pressure.data(), sp_out.press.data(), nbytes);
      }
    }
    valid = true;
    return true;
  }
};

class PyroLazyGpuDisplaySource final : public bke::volume_grid::VolumeGpuDisplaySource {
 private:
  std::shared_ptr<PyroGpuSnapshotCache> cache_;
  PyroCudaSnapshotField field_;

 public:
  PyroLazyGpuDisplaySource(std::shared_ptr<PyroGpuSnapshotCache> cache,
                           const PyroCudaSnapshotField field)
      : cache_(std::move(cache)), field_(field)
  {
  }

  bool get_desc(bke::volume_grid::VolumeGpuDisplayDesc &r_desc) const override
  {
    if (!cache_ || cache_->snapshot_id == 0) {
      return false;
    }
    PyroCudaDisplaySnapshotDesc sd{};
    if (!pyro_cuda_snapshot_get_desc(cache_->snapshot_id, sd)) {
      return false;
    }
    r_desc = {};
    r_desc.snapshot_id = sd.snapshot_id;
    r_desc.is_empty = sd.is_empty;
    if (sd.is_empty) {
      return true;
    }
    if ((field_ == PyroCudaSnapshotField::Flame || field_ == PyroCudaSnapshotField::Fuel) &&
        !sd.has_fuel_flame)
    {
      return false;
    }
    if (field_ == PyroCudaSnapshotField::Velocity && !sd.has_vel) {
      return false;
    }
    r_desc.resolution[0] = sd.resolution[0];
    r_desc.resolution[1] = sd.resolution[1];
    r_desc.resolution[2] = sd.resolution[2];
    r_desc.channels = (field_ == PyroCudaSnapshotField::Velocity) ? 3 : 1;
    std::memcpy(r_desc.texture_to_object, sd.texture_to_object, sizeof(sd.texture_to_object));
    for (int k = 0; k < 3; ++k) {
      r_desc.bounds_min[k] = sd.bounds_min[k];
      r_desc.bounds_max[k] = sd.bounds_max[k];
    }
    return true;
  }

  bool copy_to_gl_pbo(const int64_t gl_pbo_handle, const size_t byte_size) const override
  {
    if (!cache_ || cache_->snapshot_id == 0) {
      return false;
    }
    return pyro_cuda_snapshot_copy_to_gl_pbo(
        cache_->snapshot_id, field_, gl_pbo_handle, byte_size);
  }

  bool copy_to_vk_buffer(const int64_t vk_win32_handle,
                         const size_t alloc_size,
                         const size_t byte_size) const override
  {
    if (!cache_ || cache_->snapshot_id == 0) {
      return false;
    }
    return pyro_cuda_snapshot_copy_to_vk_buffer(
        cache_->snapshot_id, field_, vk_win32_handle, alloc_size, byte_size);
  }

  bool copy_to_mapped_pbo(void *mapped_ptr, const size_t byte_size) const override
  {
    if (!cache_ || cache_->snapshot_id == 0) {
      return false;
    }
    return pyro_cuda_snapshot_copy_to_mapped_pbo(
        cache_->snapshot_id, field_, mapped_ptr, byte_size);
  }
};

enum class PyroSnapshotScalarChannel {
  Density,
  Temperature,
  Fuel,
  Flame,
  Divergence,
  Pressure,
};

static void add_pyro_lazy_scalar_grid(Volume &volume,
                                      const StringRef grid_name,
                                      const PyroSparseMacGrid &meta_cfg,
                                      const std::shared_ptr<PyroGpuSnapshotCache> &cache,
                                      const PyroSnapshotScalarChannel ch,
                                      const bool attach_display_source,
                                      const PyroCudaSnapshotField disp_field)
{
  openvdb::FloatGrid::Ptr meta = openvdb::FloatGrid::create(0.0f);
  meta->setTransform(make_pyro_vdb_transform(meta_cfg));
  meta->setGridClass(openvdb::GRID_FOG_VOLUME);
  meta->setName(std::string(grid_name));
  if (grid_name == pyro_names::grid_density) {
    meta->insertMeta("bikini_pyro_sim", openvdb::BoolMetadata(true));
  }
  const std::string name_str(grid_name);
  auto lazy_fn = [cache, name_str, ch]() -> bke::volume_grid::LazyLoadedGrid {
    if (!cache->ensure_materialized()) {
      return {};
    }
    Span<float> src;
    switch (ch) {
      case PyroSnapshotScalarChannel::Density:
        src = cache->grid.density;
        break;
      case PyroSnapshotScalarChannel::Temperature:
        src = cache->grid.temperature;
        break;
      case PyroSnapshotScalarChannel::Fuel:
        src = cache->grid.fuel;
        break;
      case PyroSnapshotScalarChannel::Flame:
        src = cache->grid.flame;
        break;
      case PyroSnapshotScalarChannel::Divergence:
        src = cache->grid.divergence;
        break;
      case PyroSnapshotScalarChannel::Pressure:
        src = cache->grid.pressure;
        break;
    }
    return {build_scalar_vdb_grid(cache->grid, name_str, src, 0.0f, true), {}};
  };
  bke::GVolumeGrid vol_grid(
      MEM_new<bke::VolumeGridData>(__func__, std::move(lazy_fn), std::move(meta)));
  if (attach_display_source) {
    vol_grid->set_gpu_display_source(
        std::make_shared<PyroLazyGpuDisplaySource>(cache, disp_field));
  }
  replace_or_add_lazy_grid(volume, grid_name, std::move(vol_grid));
}

static void add_pyro_lazy_velocity_grid(Volume &volume,
                                        const StringRef grid_name,
                                        const PyroSparseMacGrid &meta_cfg,
                                        const std::shared_ptr<PyroGpuSnapshotCache> &cache)
{
  openvdb::Vec3SGrid::Ptr meta = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.0f));
  meta->setTransform(make_pyro_vdb_transform(meta_cfg));
  meta->setGridClass(openvdb::GRID_STAGGERED);
  meta->setVectorType(openvdb::VEC_CONTRAVARIANT_RELATIVE);
  meta->setName(std::string(grid_name));
  const std::string name_str(grid_name);
  auto lazy_fn = [cache, name_str]() -> bke::volume_grid::LazyLoadedGrid {
    if (!cache->ensure_materialized()) {
      return {};
    }
    return {build_mac_velocity_vdb_grid(cache->grid, name_str), {}};
  };
  bke::GVolumeGrid vol_grid(
      MEM_new<bke::VolumeGridData>(__func__, std::move(lazy_fn), std::move(meta)));
  vol_grid->set_gpu_display_source(
      std::make_shared<PyroLazyGpuDisplaySource>(cache, PyroCudaSnapshotField::Velocity));
  replace_or_add_lazy_grid(volume, grid_name, std::move(vol_grid));
}
#endif

}  // namespace

void pyro_solver_reset_cache_key(const uint64_t cache_key)
{
  if (cache_key == 0) {
    return;
  }
  pyro_brick_pool_reset_cache_key(cache_key);
#ifdef WITH_FLIP_CUDA
  pyro_cuda_reset_session(cache_key);
#endif
  std::lock_guard<std::mutex> lock(cpu_session_mutex());
  cpu_sessions().remove(cache_key);
}

void pyro_solver_free_session_caches()
{
  pyro_brick_pool_free_all();
#ifdef WITH_FLIP_CUDA
  pyro_cuda_free_all_sessions();
#endif
  clear_static_geometry_caches();
  std::lock_guard<std::mutex> lock(cpu_session_mutex());
  cpu_sessions().clear();
}

static void cpu_apply_flip_liquid_boundary(const PyroSolverSettings &settings,
                                           const coupling::MultiCudaFieldView &flip_view,
                                           const float dt_sub,
                                           PyroSparseMacGrid &g)
{
  if (!flip_view.valid || flip_view.on_device || g.num_tiles <= 0) {
    return;
  }
  const int64_t n_vox = g.total_voxels();
  std::vector<coupling::CouplingVec3> pos(static_cast<size_t>(n_vox));
  for (int t = 0; t < g.num_tiles; ++t) {
    const int3 tc = g.tile_coords[t];
    const int64_t base = int64_t(t) << 9;
    for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
      const int gx = (tc.x << 3) + (loc & 7);
      const int gy = (tc.y << 3) + ((loc >> 3) & 7);
      const int gz = (tc.z << 3) + ((loc >> 6) & 7);
      pos[size_t(base + loc)] = {
          g.origin.x + (float(gx) + 0.5f) * g.dx,
          g.origin.y + (float(gy) + 0.5f) * g.dx,
          g.origin.z + (float(gz) + 0.5f) * g.dx,
      };
    }
  }
  std::vector<coupling::CouplingVec3> f_vel(static_cast<size_t>(n_vox));
  std::vector<float> liq_frac(static_cast<size_t>(n_vox), 0.0f);
  coupling::sample_field_view_on_cpu(
      flip_view, pos.data(), size_t(n_vox), f_vel.data(), nullptr, liq_frac.data(), nullptr);

  for (int64_t cid = 0; cid < n_vox; ++cid) {
    const float lf = liq_frac[size_t(cid)];
    if (lf <= 0.01f) {
      continue;
    }
    const float phi_flip = (0.5f - lf) * std::max(flip_view.dx, g.dx);
    if (phi_flip < g.phi_solid[cid]) {
      g.phi_solid[cid] = phi_flip;
      g.solid_vel[0][cid] = f_vel[size_t(cid)].x;
      g.solid_vel[1][cid] = f_vel[size_t(cid)].y;
      g.solid_vel[2][cid] = f_vel[size_t(cid)].z;
    }
    if (phi_flip <= 0.0f) {
      g.flame[cid] = 0.0f;
      g.fuel[cid] *= 0.25f;
      g.temperature[cid] = std::min(g.temperature[cid], 0.15f);
    }
    else if (g.temperature[cid] > 1.0f && dt_sub > 0.0f) {
      g.density[cid] += std::min(1.0f, 0.25f * dt_sub * (g.temperature[cid] - 1.0f));
      g.temperature[cid] = std::max(0.15f, g.temperature[cid] - 0.5f * dt_sub);
    }
  }
  cpu_finalize_collider_faces(settings, g, 0.0f);
}

static void cpu_apply_thermal_deposits(const coupling::CouplingMomentumDeposit *deposits,
                                       const size_t num_deposits,
                                       const float sub_weight,
                                       PyroSparseMacGrid &g)
{
  if (deposits == nullptr || num_deposits == 0 || g.num_tiles <= 0) {
    return;
  }
  const float cell_mass = std::max(1.225f * g.dx * g.dx * g.dx, 1.0e-5f);
  for (size_t i = 0; i < num_deposits; ++i) {
    const coupling::CouplingMomentumDeposit &dep = deposits[i];
    const float rad = std::max(dep.radius, g.dx);
    const int r_cells = std::clamp(int(std::ceil(rad * g.inv_dx)), 0, 3);
    const int ci = int(std::floor((dep.pos.x - g.origin.x) * g.inv_dx));
    const int cj = int(std::floor((dep.pos.y - g.origin.y) * g.inv_dx));
    const int ck = int(std::floor((dep.pos.z - g.origin.z) * g.inv_dx));

    float w_sum = 0.0f;
    for (int dz = -r_cells; dz <= r_cells; ++dz) {
      for (int dy = -r_cells; dy <= r_cells; ++dy) {
        for (int dx_i = -r_cells; dx_i <= r_cells; ++dx_i) {
          const float d = std::sqrt(float(dx_i * dx_i + dy * dy + dz * dz)) * g.dx;
          w_sum += std::max(0.0f, 1.0f - d / (rad + 1.0e-5f));
        }
      }
    }
    const float inv_w = (w_sum > 1.0e-6f) ? (1.0f / w_sum) : 1.0f;
    float3 dv((dep.impulse.x * sub_weight) / cell_mass,
              (dep.impulse.y * sub_weight) / cell_mass,
              (dep.impulse.z * sub_weight) / cell_mass);
    const float dv_len = math::length(dv);
    if (dv_len > 20.0f) {
      dv *= (20.0f / dv_len);
    }

    for (int dz = -r_cells; dz <= r_cells; ++dz) {
      for (int dy = -r_cells; dy <= r_cells; ++dy) {
        for (int dx_i = -r_cells; dx_i <= r_cells; ++dx_i) {
          const int gx = ci + dx_i;
          const int gy = cj + dy;
          const int gz = ck + dz;
          const int cid = g.find_voxel(gx, gy, gz);
          if (cid < 0 || !cpu_cell_in_domain(g, gx, gy, gz) || g.phi_solid[cid] <= 0.0f) {
            continue;
          }
          const float d = std::sqrt(float(dx_i * dx_i + dy * dy + dz * dz)) * g.dx;
          const float w = std::max(0.0f, 1.0f - d / (rad + 1.0e-5f)) * inv_w;
          if (w <= 0.0f) {
            continue;
          }
          if (dep.smoke_emit > 0.0f) {
            g.density[cid] += dep.smoke_emit * w * sub_weight;
          }
          if (dep.heat_emit != 0.0f) {
            g.temperature[cid] = std::max(0.0f, g.temperature[cid] + dep.heat_emit * w * sub_weight);
          }
          if (dep.fuel_emit > 0.0f) {
            g.fuel[cid] += dep.fuel_emit * w * sub_weight;
          }
          if (dv_len > 1.0e-6f) {
            g.vel[0][cid] += dv.x * w;
            g.vel[1][cid] += dv.y * w;
            g.vel[2][cid] += dv.z * w;
          }
        }
      }
    }
  }
}

static bool pyro_solver_step_impl(const PyroSolverSettings &in_settings,
                                  const float delta_time,
                                  const Volume *in_state_vol,
                                  const Span<PyroSourceInput> sources,
                                  const PyroCombustionSettings *combustion,
                                  const Span<PyroShapingSettings> shapings,
                                  const Span<PyroColliderInput> colliders,
                                  Volume *out_state_vol,
                                  const PyroCouplingInputs *coupling_in,
                                  PyroCouplingOutputs *coupling_out,
                                  PyroSolverStats &r_stats)
{
  const auto t_start = std::chrono::high_resolution_clock::now();
  r_stats = {};
  if (coupling_out != nullptr) {
    coupling_out->field_view = coupling::MultiCudaFieldView{};
    coupling_out->rbd_blast_wrenches.clear();
  }
  PyroSolverSettings settings = in_settings;
  if (settings.interactive_mode) {
    settings.advection_method = PyroAdvectionMethod::SemiLagrangian;
    settings.advect_reflect = false;
    settings.min_substeps = 1;
    settings.max_substeps = 1;
    settings.pressure_max_iterations = std::min(settings.pressure_max_iterations, 32);
    settings.pressure_tolerance = std::max(settings.pressure_tolerance, 1.0e-3f);
  }
  const float frame_dt = std::max(0.0f, delta_time) * std::max(0.0f, settings.time_scale);
  const float dx = std::max(settings.voxel_size, 1.0e-5f);
  r_stats.grid_x = std::max(1, int(std::ceil((settings.domain_max.x - settings.domain_min.x) / dx)));
  r_stats.grid_y = std::max(1, int(std::ceil((settings.domain_max.y - settings.domain_min.y) / dx)));
  r_stats.grid_z = std::max(1, int(std::ceil((settings.domain_max.z - settings.domain_min.z) / dx)));

  if (settings.reset_cache && settings.cache_key != 0) {
    pyro_solver_reset_cache_key(settings.cache_key);
  }

  /* Merge shaping modules and prepare sources/colliders. */
  PyroShapingSettings merged_shape;
  merge_shaping_list(shapings, merged_shape);
  const float ambient_temp = (combustion != nullptr) ? combustion->ambient_temp : 0.0f;

  PyroCudaCombustion cuda_comb{};
  if (combustion != nullptr && combustion->enabled) {
    cuda_comb.enabled = true;
    cuda_comb.ignition_temp = combustion->ignition_temp;
    cuda_comb.burn_rate = combustion->burn_rate;
    cuda_comb.burn_efficiency = combustion->burn_efficiency;
    cuda_comb.fuel_inefficiency = combustion->fuel_inefficiency;
    cuda_comb.heat_emit = combustion->heat_emit;
    cuda_comb.smoke_emit = combustion->smoke_emit;
    cuda_comb.expansion_rate = combustion->expansion_rate;
    cuda_comb.div_scale = combustion->div_scale;
    cuda_comb.flame_emit = combustion->flame_emit;
    cuda_comb.flame_decay = combustion->flame_decay;
    cuda_comb.cooling_rate = combustion->cooling_rate;
    cuda_comb.ambient_temp = combustion->ambient_temp;
    cuda_comb.gte_flame_rule = false;
  }

  PyroCudaShaping cuda_shape{};
  cuda_shape.enable_buoyancy = merged_shape.enable_buoyancy;
  cuda_shape.buoyancy_lift = merged_shape.buoyancy_lift;
  cuda_shape.density_weight = merged_shape.density_weight;
  cuda_shape.up_axis = {merged_shape.up_axis.x, merged_shape.up_axis.y, merged_shape.up_axis.z};
  cuda_shape.ambient_temp = ambient_temp;
  cuda_shape.enable_vorticity = merged_shape.enable_vorticity;
  cuda_shape.vorticity = merged_shape.vorticity;
  cuda_shape.enable_turbulence = merged_shape.enable_turbulence;
  cuda_shape.turbulence_strength = merged_shape.turbulence_strength;
  cuda_shape.turbulence_scale = merged_shape.turbulence_scale;
  cuda_shape.turbulence_octaves = merged_shape.turbulence_octaves;
  cuda_shape.turbulence_roughness = merged_shape.turbulence_roughness;
  cuda_shape.turbulence_speed = merged_shape.turbulence_speed;
  cuda_shape.turbulence_influence_temp = merged_shape.turbulence_influence_temp;
  cuda_shape.turbulence_influence_density = merged_shape.turbulence_influence_density;
  cuda_shape.enable_disturbance = merged_shape.enable_disturbance;
  cuda_shape.disturbance_strength = merged_shape.disturbance_strength;
  cuda_shape.disturbance_scale = merged_shape.disturbance_scale;
  cuda_shape.disturbance_threshold = merged_shape.disturbance_threshold;
  cuda_shape.disturbance_octaves = merged_shape.disturbance_octaves;
  cuda_shape.disturbance_rotate_only = merged_shape.disturbance_rotate_only;
  cuda_shape.enable_dissipation = merged_shape.enable_dissipation;
  cuda_shape.density_dissipation = merged_shape.density_dissipation;
  cuda_shape.temperature_dissipation = merged_shape.temperature_dissipation;
  cuda_shape.fuel_dissipation = merged_shape.fuel_dissipation;
  cuda_shape.flame_dissipation = merged_shape.flame_dissipation;
  cuda_shape.velocity_dissipation = merged_shape.velocity_dissipation;

  /* Prepare sources (filtering Initial sources after first step unless reset). */
  const bool cuda_warm =
#ifdef WITH_FLIP_CUDA
      (settings.use_gpu && settings.use_persistent_cache && !settings.reset_cache &&
       settings.cache_key != 0 && pyro_cuda_session_has_state(settings.cache_key));
#else
      false;
#endif
  const bool in_vol_empty = (in_state_vol == nullptr || BKE_volume_num_grids(in_state_vol) == 0);

  Vector<PyroCudaParamSource> param_srcs;
  Vector<std::shared_ptr<const PreparedDenseBatchHost>> dense_batches;
  for (const PyroSourceInput &src : sources) {
    if (!src.enabled) {
      continue;
    }
    if (!src.continuous && !(src.is_first_step || settings.reset_cache || (!cuda_warm && in_vol_empty))) {
      continue;
    }
    if (src.shape == PyroShapeType::Sphere || src.shape == PyroShapeType::Box) {
      PyroCudaParamSource ps{};
      ps.shape = (src.shape == PyroShapeType::Box) ? 1 : 0;
      ps.mode = int(src.mode);
      ps.center = {src.center.x, src.center.y, src.center.z};
      ps.radius = {src.radius.x, src.radius.y, src.radius.z};
      ps.density = src.density;
      ps.temperature = src.temperature;
      ps.fuel = src.fuel;
      ps.flame = src.flame;
      ps.divergence = src.divergence;
      ps.velocity = {src.velocity.x, src.velocity.y, src.velocity.z};
      ps.radial_speed = src.radial_speed;
      ps.noise_amount = src.noise_amount;
      ps.noise_scale = src.noise_scale;
      ps.noise_speed = src.noise_speed;
      ps.seed = src.seed;
      ps.falloff = src.falloff;
      ps.sim_time = settings.simulation_time;
      ps.continuous = src.continuous;
      param_srcs.append(ps);
    }
    else {
      std::shared_ptr<const PreparedDenseBatchHost> b = evaluate_geometry_source(src, settings);
      if (b && !b->gx.is_empty()) {
        dense_batches.append(std::move(b));
      }
    }
  }

  /* Prepare colliders (mesh BVH and/or volume SDF, cached when static). */
  Vector<std::shared_ptr<const PreparedMeshColliderHost>> prepared_cols;
  for (const PyroColliderInput &c : colliders) {
    if (!c.enabled) {
      continue;
    }
    if (c.mesh != nullptr) {
      std::shared_ptr<const PreparedMeshColliderHost> mc = prepare_mesh_collider(c, frame_dt);
      if (mc && mc->enabled) {
        prepared_cols.append(std::move(mc));
      }
    }
    if (c.volume != nullptr) {
      std::shared_ptr<const PreparedMeshColliderHost> vc = prepare_volume_collider(c);
      if (vc && vc->enabled) {
        prepared_cols.append(std::move(vc));
      }
    }
  }

  /* Optional initial OpenVDB host import when GPU session isn't warm yet or running CPU. */
  PyroSparseMacGrid host_init_grid;
  bool has_host_init = false;
  double vdb_import_ms = 0.0;
  auto import_input_state = [&]() {
    if (in_vol_empty) {
      return;
    }
    const auto ti0 = std::chrono::high_resolution_clock::now();
    host_init_grid.configure_transform(dx,
                                       settings.domain_min,
                                       settings.domain_max,
                                       uint8_t(settings.closed_bounds_mask),
                                       settings.clip_to_domain);
    Vector<int3> vtiles;
    host_init_grid.gather_active_vdb_tiles(in_state_vol, pyro_names::grid_density, vtiles);
    host_init_grid.gather_active_vdb_tiles(in_state_vol, pyro_names::grid_temperature, vtiles);
    host_init_grid.gather_active_vdb_tiles(in_state_vol, pyro_names::grid_fuel, vtiles);
    host_init_grid.gather_active_vdb_tiles(in_state_vol, pyro_names::grid_flame, vtiles);
    host_init_grid.gather_active_vdb_tiles(in_state_vol, pyro_names::grid_vel, vtiles);
    if (!vtiles.is_empty()) {
      host_init_grid.activate_tiles(vtiles, settings.tile_padding);
      host_init_grid.import_scalar_vdb(in_state_vol, pyro_names::grid_density, host_init_grid.density, 0.0f);
      host_init_grid.import_scalar_vdb(
          in_state_vol, pyro_names::grid_temperature, host_init_grid.temperature, 0.0f);
      host_init_grid.import_scalar_vdb(in_state_vol, pyro_names::grid_fuel, host_init_grid.fuel, 0.0f);
      host_init_grid.import_scalar_vdb(in_state_vol, pyro_names::grid_flame, host_init_grid.flame, 0.0f);
      host_init_grid.import_mac_velocity_vdb(in_state_vol, pyro_names::grid_vel);
      has_host_init = true;
    }
    const auto ti1 = std::chrono::high_resolution_clock::now();
    vdb_import_ms = std::chrono::duration<double, std::milli>(ti1 - ti0).count();
  };
  if (!cuda_warm) {
    import_input_state();
  }
  r_stats.vdb_io_ms = vdb_import_ms;

  bool ran_gpu = false;
  bool gpu_fallback = false;
  std::string gpu_error;

#ifdef WITH_FLIP_CUDA
  if (settings.use_gpu && pyro_cuda_check_available(&gpu_error)) {
    const PyroCudaGridConfig cfg = make_cuda_grid_cfg(settings);
    PyroCudaStepParams sp{};
    sp.frame_dt = frame_dt;
    sp.sim_time = settings.simulation_time;
    sp.min_substeps = settings.min_substeps;
    sp.max_substeps = settings.max_substeps;
    sp.cfl_number = settings.cfl_number;
    sp.advection_method = int(settings.advection_method);
    sp.advect_reflect = settings.advect_reflect;
    sp.do_advect = settings.do_advect;
    sp.do_project = settings.do_project;
    sp.pressure_max_iterations = settings.pressure_max_iterations;
    sp.pressure_tolerance = settings.pressure_tolerance;
    sp.use_multigrid = settings.use_multigrid;
    sp.warm_start_pressure = settings.warm_start_pressure;
    sp.interactive_mode = settings.interactive_mode;

    PyroCudaHostSparseExport init_exp{};
    Vector<int32_t> init_coords;
    if (has_host_init && host_init_grid.num_tiles > 0) {
      init_coords.resize(int64_t(host_init_grid.num_tiles) * 3);
      for (int t = 0; t < host_init_grid.num_tiles; ++t) {
        init_coords[t * 3 + 0] = host_init_grid.tile_coords[t].x;
        init_coords[t * 3 + 1] = host_init_grid.tile_coords[t].y;
        init_coords[t * 3 + 2] = host_init_grid.tile_coords[t].z;
      }
      init_exp.num_tiles = host_init_grid.num_tiles;
      init_exp.tile_coords = init_coords.data();
      init_exp.density = host_init_grid.density.data();
      init_exp.temperature = host_init_grid.temperature.data();
      init_exp.fuel = host_init_grid.fuel.data();
      init_exp.flame = host_init_grid.flame.data();
      init_exp.vel_x = host_init_grid.vel[0].data();
      init_exp.vel_y = host_init_grid.vel[1].data();
      init_exp.vel_z = host_init_grid.vel[2].data();
    }

    Vector<PyroCudaDenseVoxelSource> cuda_dense;
    for (const std::shared_ptr<const PreparedDenseBatchHost> &b : dense_batches) {
      cuda_dense.append(b->to_cuda_desc());
    }
    Vector<PyroCudaMeshCollider> cuda_cols;
    for (const std::shared_ptr<const PreparedMeshColliderHost> &c : prepared_cols) {
      cuda_cols.append(c->to_cuda_desc());
    }

    const char *eager_env = std::getenv("BLENDER_PYRO_FORCE_EAGER_VDB");
    const bool force_eager_vdb = (eager_env != nullptr && eager_env[0] == '1');
    const bool snap_export_vel = settings.export_vel_grid && !settings.interactive_mode;
    const bool snap_export_ff = settings.export_fuel_flame_grids;
    const bool snap_export_diag =
        settings.export_divergence_pressure_grids && !settings.interactive_mode;

    SparseExportStorage sp_out;
    PyroCudaHostOutBuffers host_out{};
    if (out_state_vol != nullptr && force_eager_vdb) {
      host_out.userdata = &sp_out;
      host_out.resize_sparse = sparse_export_resize_cb;
    }

    uint64_t snapshot_id = 0;
    PyroCudaRunStats cstats{};
    if (pyro_cuda_step_gn(settings.cache_key,
                          settings.reset_cache,
                          settings.use_persistent_cache,
                          cfg,
                          sp,
                          has_host_init ? &init_exp : nullptr,
                          int(param_srcs.size()),
                          param_srcs.data(),
                          int(cuda_dense.size()),
                          cuda_dense.data(),
                          cuda_comb,
                          cuda_shape,
                          int(cuda_cols.size()),
                          cuda_cols.data(),
                          nullptr,
                          0,
                          snap_export_vel,
                          snap_export_ff,
                          snap_export_diag,
                          (out_state_vol != nullptr && force_eager_vdb) ? &host_out : nullptr,
                          cstats,
                          (out_state_vol != nullptr && !force_eager_vdb) ? &snapshot_id : nullptr,
                          coupling_in,
                          coupling_out))
    {
      ran_gpu = true;
      r_stats.active_tiles = cstats.active_tiles;
      r_stats.active_voxels = cstats.active_voxels;
      r_stats.internal_substeps = cstats.internal_substeps;
      r_stats.pressure_iterations = cstats.pressure_iterations;
      r_stats.pressure_relative_residual = cstats.pressure_relative_residual;
      r_stats.mid_divergence_after_project = cstats.mid_divergence_after_project;
      r_stats.max_divergence_after_project = cstats.max_divergence_after_project;
      r_stats.max_speed = cstats.max_speed;
      r_stats.max_density = cstats.max_density;
      r_stats.max_temperature = cstats.max_temperature;
      r_stats.vram_bytes_allocated = cstats.vram_bytes_allocated;
      r_stats.pressure_solve_ms = cstats.pressure_solve_ms;
      r_stats.proj_pre_ms = cstats.proj_pre_ms;
      r_stats.proj_mid_ms = cstats.proj_mid_ms;
      r_stats.proj_fin_ms = cstats.proj_fin_ms;
      r_stats.proj_asm_ms = cstats.proj_asm_ms;
      r_stats.proj_coarse_ms = cstats.proj_coarse_ms;
      r_stats.proj_pcg_ms = cstats.proj_pcg_ms;
      r_stats.advect_ms = cstats.advect_ms;
      r_stats.topo_ms = cstats.topo_ms;
      r_stats.sync_ms = cstats.sync_ms;
      r_stats.h2d_bytes = cstats.h2d_bytes;
      r_stats.d2h_bytes = cstats.d2h_bytes;
      r_stats.pressure_converged = cstats.pressure_converged;
      r_stats.gpu_used = true;

      if (out_state_vol != nullptr) {
        const auto tv0 = std::chrono::high_resolution_clock::now();
        if (!force_eager_vdb && snapshot_id != 0) {
#ifdef WITH_OPENVDB
          PyroSparseMacGrid meta_cfg;
          meta_cfg.configure_transform(dx,
                                       settings.domain_min,
                                       settings.domain_max,
                                       uint8_t(settings.closed_bounds_mask),
                                       settings.clip_to_domain);
          auto snap_cache = std::make_shared<PyroGpuSnapshotCache>();
          snap_cache->snapshot_id = snapshot_id;
          snap_cache->dx = dx;
          snap_cache->domain_min = settings.domain_min;
          snap_cache->domain_max = settings.domain_max;
          snap_cache->closed_bounds_mask = uint8_t(settings.closed_bounds_mask);
          snap_cache->clip_to_domain = settings.clip_to_domain;
          snap_cache->export_vel = snap_export_vel;
          snap_cache->export_fuel_flame = snap_export_ff;
          snap_cache->export_div_pressure = snap_export_diag;

          add_pyro_lazy_scalar_grid(*out_state_vol,
                                    pyro_names::grid_density,
                                    meta_cfg,
                                    snap_cache,
                                    PyroSnapshotScalarChannel::Density,
                                    true,
                                    PyroCudaSnapshotField::Density);
          add_pyro_lazy_scalar_grid(*out_state_vol,
                                    pyro_names::grid_temperature,
                                    meta_cfg,
                                    snap_cache,
                                    PyroSnapshotScalarChannel::Temperature,
                                    true,
                                    PyroCudaSnapshotField::Temperature);
          if (snap_export_ff) {
            add_pyro_lazy_scalar_grid(*out_state_vol,
                                      pyro_names::grid_fuel,
                                      meta_cfg,
                                      snap_cache,
                                      PyroSnapshotScalarChannel::Fuel,
                                      true,
                                      PyroCudaSnapshotField::Fuel);
            add_pyro_lazy_scalar_grid(*out_state_vol,
                                      pyro_names::grid_flame,
                                      meta_cfg,
                                      snap_cache,
                                      PyroSnapshotScalarChannel::Flame,
                                      true,
                                      PyroCudaSnapshotField::Flame);
          }
          if (snap_export_vel) {
            add_pyro_lazy_velocity_grid(*out_state_vol, pyro_names::grid_vel, meta_cfg, snap_cache);
          }
          if (snap_export_diag) {
            add_pyro_lazy_scalar_grid(*out_state_vol,
                                      pyro_names::grid_divergence,
                                      meta_cfg,
                                      snap_cache,
                                      PyroSnapshotScalarChannel::Divergence,
                                      false,
                                      PyroCudaSnapshotField::Density);
            add_pyro_lazy_scalar_grid(*out_state_vol,
                                      pyro_names::grid_pressure,
                                      meta_cfg,
                                      snap_cache,
                                      PyroSnapshotScalarChannel::Pressure,
                                      false,
                                      PyroCudaSnapshotField::Density);
          }
#else
          pyro_cuda_snapshot_release(snapshot_id);
#endif
        }
        else {
          if (snapshot_id != 0) {
            pyro_cuda_snapshot_release(snapshot_id);
          }
          PyroSparseMacGrid exp_grid;
          exp_grid.configure_transform(dx,
                                       settings.domain_min,
                                       settings.domain_max,
                                       uint8_t(settings.closed_bounds_mask),
                                       settings.clip_to_domain);
          const int nt = int(sp_out.coords.size() / 3);
          Vector<int3> tcoords(nt);
          for (int t = 0; t < nt; ++t) {
            tcoords[t] = int3(
                sp_out.coords[t * 3 + 0], sp_out.coords[t * 3 + 1], sp_out.coords[t * 3 + 2]);
          }
          exp_grid.activate_tiles(tcoords, 0);
          if (nt > 0 && exp_grid.num_tiles == nt) {
            const size_t nbytes = size_t(nt) * PYRO_TILE_VOXELS * sizeof(float);
            if (!sp_out.density.is_empty()) {
              std::memcpy(exp_grid.density.data(), sp_out.density.data(), nbytes);
            }
            if (!sp_out.temperature.is_empty()) {
              std::memcpy(exp_grid.temperature.data(), sp_out.temperature.data(), nbytes);
            }
            if (!sp_out.fuel.is_empty()) {
              std::memcpy(exp_grid.fuel.data(), sp_out.fuel.data(), nbytes);
            }
            if (!sp_out.flame.is_empty()) {
              std::memcpy(exp_grid.flame.data(), sp_out.flame.data(), nbytes);
            }
            if (!sp_out.vx.is_empty()) {
              std::memcpy(exp_grid.vel[0].data(), sp_out.vx.data(), nbytes);
            }
            if (!sp_out.vy.is_empty()) {
              std::memcpy(exp_grid.vel[1].data(), sp_out.vy.data(), nbytes);
            }
            if (!sp_out.vz.is_empty()) {
              std::memcpy(exp_grid.vel[2].data(), sp_out.vz.data(), nbytes);
            }
            if (!sp_out.div.is_empty()) {
              std::memcpy(exp_grid.divergence.data(), sp_out.div.data(), nbytes);
            }
            if (!sp_out.press.is_empty()) {
              std::memcpy(exp_grid.pressure.data(), sp_out.press.data(), nbytes);
            }
          }
          exp_grid.export_scalar_vdb(*out_state_vol, pyro_names::grid_density, exp_grid.density, 0.0f);
          exp_grid.export_scalar_vdb(
              *out_state_vol, pyro_names::grid_temperature, exp_grid.temperature, 0.0f);
          if (settings.export_fuel_flame_grids) {
            exp_grid.export_scalar_vdb(*out_state_vol, pyro_names::grid_fuel, exp_grid.fuel, 0.0f);
            exp_grid.export_scalar_vdb(*out_state_vol, pyro_names::grid_flame, exp_grid.flame, 0.0f);
          }
          if (settings.export_vel_grid) {
            exp_grid.export_mac_velocity_vdb(*out_state_vol, pyro_names::grid_vel);
          }
          if (settings.export_divergence_pressure_grids) {
            exp_grid.export_scalar_vdb(
                *out_state_vol, pyro_names::grid_divergence, exp_grid.divergence, 0.0f);
            exp_grid.export_scalar_vdb(
                *out_state_vol, pyro_names::grid_pressure, exp_grid.pressure, 0.0f);
          }
        }
        const auto tv1 = std::chrono::high_resolution_clock::now();
        r_stats.vdb_io_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
      }
      else if (snapshot_id != 0) {
        pyro_cuda_snapshot_release(snapshot_id);
      }
    }
    else {
      gpu_error = "CUDA step failed";
      gpu_fallback = true;
      if (cuda_warm) {
        import_input_state();
        r_stats.vdb_io_ms += vdb_import_ms;
      }
      pyro_cuda_reset_session(settings.cache_key != 0 ? settings.cache_key
                                                      : 0xFEEDFACEULL);
    }
  } else if (settings.use_gpu) {
    if (cuda_warm) {
      import_input_state();
      r_stats.vdb_io_ms += vdb_import_ms;
    }
    gpu_fallback = true;
  }
#else
  if (settings.use_gpu) {
    gpu_fallback = true;
  }
#endif

  if (!ran_gpu) {
    std::lock_guard<std::mutex> lock(cpu_session_mutex());
    CpuPyroSession &sess = get_or_create_cpu_session(
        settings.cache_key != 0 ? settings.cache_key : 0xCAFEBABEULL);
    if (settings.reset_cache || !settings.use_persistent_cache ||
        (gpu_fallback && has_host_init) ||
        std::abs(sess.grid.dx - dx) > 1.0e-7f) {
      sess.has_state = false;
    }
    PyroSparseMacGrid &g = sess.grid;
    if (!sess.has_state) {
      if (has_host_init) {
        g = std::move(host_init_grid);
        sess.has_state = true;
      }
      else {
        g.configure_transform(dx,
                              settings.domain_min,
                              settings.domain_max,
                              uint8_t(settings.closed_bounds_mask),
                              settings.clip_to_domain);
        g.activate_tiles({}, 0);
        sess.has_state = true;
      }
    }

    Vector<int3> seeds;
    Vector<int3> keep_only;
    cpu_gather_active_seed_tiles(settings, g, seeds, &keep_only);
    for (const PyroCudaParamSource &ps : param_srcs) {
      const int gx0 = int(std::floor((ps.center.x - ps.radius.x - g.origin.x) * g.inv_dx)) - 1;
      const int gy0 = int(std::floor((ps.center.y - ps.radius.y - g.origin.y) * g.inv_dx)) - 1;
      const int gz0 = int(std::floor((ps.center.z - ps.radius.z - g.origin.z) * g.inv_dx)) - 1;
      const int gx1 = int(std::ceil((ps.center.x + ps.radius.x - g.origin.x) * g.inv_dx)) + 1;
      const int gy1 = int(std::ceil((ps.center.y + ps.radius.y - g.origin.y) * g.inv_dx)) + 1;
      const int gz1 = int(std::ceil((ps.center.z + ps.radius.z - g.origin.z) * g.inv_dx)) + 1;
      for (int tz = pyro_floor_div8(gz0); tz <= pyro_floor_div8(gz1); ++tz) {
        for (int ty = pyro_floor_div8(gy0); ty <= pyro_floor_div8(gy1); ++ty) {
          for (int tx = pyro_floor_div8(gx0); tx <= pyro_floor_div8(gx1); ++tx) {
            seeds.append(int3(tx, ty, tz));
          }
        }
      }
    }
    for (const std::shared_ptr<const PreparedDenseBatchHost> &b : dense_batches) {
      for (const int64_t i : b->gx.index_range()) {
        seeds.append(int3(pyro_floor_div8(b->gx[i]), pyro_floor_div8(b->gy[i]), pyro_floor_div8(b->gz[i])));
      }
    }
    if (coupling_in != nullptr && coupling_in->thermal_deposits != nullptr &&
        coupling_in->num_thermal_deposits > 0)
    {
      for (size_t i = 0; i < coupling_in->num_thermal_deposits; ++i) {
        const coupling::CouplingMomentumDeposit &dep = coupling_in->thermal_deposits[i];
        const float r = std::max(dep.radius, g.dx);
        const int gx0 = int(std::floor((dep.pos.x - r - g.origin.x) * g.inv_dx));
        const int gy0 = int(std::floor((dep.pos.y - r - g.origin.y) * g.inv_dx));
        const int gz0 = int(std::floor((dep.pos.z - r - g.origin.z) * g.inv_dx));
        const int gx1 = int(std::ceil((dep.pos.x + r - g.origin.x) * g.inv_dx));
        const int gy1 = int(std::ceil((dep.pos.y + r - g.origin.y) * g.inv_dx));
        const int gz1 = int(std::ceil((dep.pos.z + r - g.origin.z) * g.inv_dx));
        for (int tz = pyro_floor_div8(gz0); tz <= pyro_floor_div8(gz1); ++tz) {
          for (int ty = pyro_floor_div8(gy0); ty <= pyro_floor_div8(gy1); ++ty) {
            for (int tx = pyro_floor_div8(gx0); tx <= pyro_floor_div8(gx1); ++tx) {
              seeds.append(int3(tx, ty, tz));
            }
          }
        }
      }
    }
    const auto tt0 = std::chrono::high_resolution_clock::now();
    g.rebuild_preserving_fields(seeds, settings.tile_padding, keep_only);
    const auto tt1 = std::chrono::high_resolution_clock::now();
    r_stats.topo_ms += std::chrono::duration<double, std::milli>(tt1 - tt0).count();

    float cpu_dt_sub_used = std::max(frame_dt, 1.0f / 24.0f);
    if (g.num_tiles > 0 && frame_dt > 0.0f) {
      cpu_compute_stats(g, r_stats);
      const float max_v = float(r_stats.max_speed);
      const float cfl_dt = (max_v > 1.0e-5f) ? (settings.cfl_number * dx / max_v) : frame_dt;
      const int substeps = std::clamp(
          int(std::ceil(frame_dt / std::max(cfl_dt, 1.0e-5f))),
          std::max(settings.min_substeps, 1),
          std::max(settings.max_substeps, std::max(settings.min_substeps, 1)));
      const float dt_sub = frame_dt / float(substeps);
      cpu_dt_sub_used = dt_sub;
      r_stats.internal_substeps = substeps;

      bool has_animated_col = false;
      for (const std::shared_ptr<const PreparedMeshColliderHost> &c : prepared_cols) {
        if (c && c->enabled && c->animated) {
          has_animated_col = true;
          break;
        }
      }
      const bool shaping_adds_vel =
          (merged_shape.enable_buoyancy &&
           (std::abs(merged_shape.buoyancy_lift) > 0.0f ||
            std::abs(merged_shape.density_weight) > 0.0f)) ||
          (merged_shape.enable_vorticity && merged_shape.vorticity > 0.0f) ||
          (merged_shape.enable_turbulence && merged_shape.turbulence_strength > 0.0f) ||
          (merged_shape.enable_disturbance && merged_shape.disturbance_strength > 0.0f);
      const bool need_pre_project =
          settings.do_project && settings.do_advect &&
          (!param_srcs.is_empty() || !dense_batches.is_empty() ||
           (combustion != nullptr && combustion->enabled) || shaping_adds_vel || has_animated_col);
      double last_mid_div = 0.0;
      double last_fin_div = 0.0;

      for (int sub = 0; sub < substeps; ++sub) {
        if (sub > 0) {
          const auto ts0 = std::chrono::high_resolution_clock::now();
          Vector<int3> sub_seeds;
          Vector<int3> sub_keep;
          cpu_gather_active_seed_tiles(settings, g, sub_seeds, &sub_keep);
          g.rebuild_preserving_fields(sub_seeds, settings.tile_padding, sub_keep);
          const auto ts1 = std::chrono::high_resolution_clock::now();
          r_stats.topo_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        }
        cpu_apply_colliders(settings, g, prepared_cols, dt_sub);
        if (coupling_in != nullptr && coupling_in->flip_field != nullptr &&
            coupling_in->flip_field->valid && !coupling_in->flip_field->on_device)
        {
          cpu_apply_flip_liquid_boundary(settings, *coupling_in->flip_field, dt_sub, g);
        }

        /* Param sources */
        for (const PyroCudaParamSource &ps : param_srcs) {
          cpu_apply_param_source(ps, dt_sub, g);
        }

        /* Dense geometry batches */
        cpu_apply_dense_batches(dense_batches, dt_sub, false, g);

        if (coupling_in != nullptr && coupling_in->thermal_deposits != nullptr &&
            coupling_in->num_thermal_deposits > 0)
        {
          cpu_apply_thermal_deposits(coupling_in->thermal_deposits,
                                     coupling_in->num_thermal_deposits,
                                     1.0f / float(substeps),
                                     g);
        }

        if (combustion != nullptr) {
          cpu_apply_combustion(g, *combustion, dt_sub, g);
        }

        cpu_apply_shaping(
            g, merged_shape, ambient_temp, settings.simulation_time + sub * dt_sub, dt_sub, g);
        cpu_finalize_collider_faces(settings, g, 0.0f);

        if (need_pre_project) {
          const auto tp0 = std::chrono::high_resolution_clock::now();
          int pre_it = 0;
          double pre_rr = 0.0;
          bool pre_conv = true;
          cpu_pressure_project(settings,
                               g,
                               pre_it,
                               pre_rr,
                               pre_conv,
                               true,
                               false,
                               settings.warm_start_pressure,
                               nullptr);
          const auto tp1 = std::chrono::high_resolution_clock::now();
          r_stats.pressure_solve_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        }

        if (settings.do_advect) {
          if (settings.advect_reflect && settings.do_project) {
            cpu_advect_reflect(
                settings, g, dt_sub, r_stats.pressure_solve_ms, r_stats.advect_ms, last_mid_div);
          }
          else {
            const auto ta0 = std::chrono::high_resolution_clock::now();
            cpu_advect_all(settings, g, dt_sub);
            const auto ta1 = std::chrono::high_resolution_clock::now();
            r_stats.advect_ms += std::chrono::duration<double, std::milli>(ta1 - ta0).count();
          }
          cpu_finalize_collider_faces(settings, g, 0.0f);
        }

        if (settings.do_project) {
          const auto tp0 = std::chrono::high_resolution_clock::now();
          int it = 0;
          double rr = 0.0;
          bool conv = true;
          double fin_div = 0.0;
          cpu_pressure_project(settings,
                               g,
                               it,
                               rr,
                               conv,
                               true,
                               true,
                               !need_pre_project && settings.warm_start_pressure,
                               &fin_div);
          const auto tp1 = std::chrono::high_resolution_clock::now();
          r_stats.pressure_solve_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
          r_stats.pressure_iterations = it;
          r_stats.pressure_relative_residual = rr;
          r_stats.pressure_converged = conv;
          last_fin_div = fin_div;
        }
      }
      r_stats.mid_divergence_after_project = last_mid_div;
      cpu_compute_stats(g, r_stats);
      if (settings.do_project) {
        r_stats.max_divergence_after_project = last_fin_div;
      }
      const auto tf0 = std::chrono::high_resolution_clock::now();
      Vector<int3> fin_seeds;
      Vector<int3> fin_keep;
      cpu_gather_active_seed_tiles(settings, g, fin_seeds, &fin_keep);
      g.rebuild_preserving_fields(fin_seeds, 0, fin_keep);
      const auto tf1 = std::chrono::high_resolution_clock::now();
      r_stats.topo_ms += std::chrono::duration<double, std::milli>(tf1 - tf0).count();
      r_stats.active_tiles = g.num_tiles;
      r_stats.active_voxels = int(g.total_voxels());
    }
    else if (g.num_tiles > 0 && frame_dt <= 0.0f) {
      cpu_apply_colliders(settings, g, prepared_cols, 0.0f);
      for (const PyroCudaParamSource &ps : param_srcs) {
        if (ps.continuous && ps.mode == 0) {
          continue;
        }
        cpu_apply_param_source(ps, 1.0f, g);
      }
      cpu_apply_dense_batches(dense_batches, 1.0f, true, g);
      cpu_finalize_collider_faces(settings, g, 0.0f);
      cpu_compute_stats(g, r_stats);
    }
    else {
      cpu_compute_stats(g, r_stats);
    }

    r_stats.gpu_used = false;
    r_stats.gpu_fallback = gpu_fallback;
    if (gpu_fallback) {
      r_stats.error_message =
          "Pyro switched to CPU: " +
          (gpu_error.empty()
               ? std::string("CUDA support disabled at build time")
               : gpu_error);
    }

    if (out_state_vol != nullptr) {
      const auto tv0 = std::chrono::high_resolution_clock::now();
      g.export_scalar_vdb(*out_state_vol, pyro_names::grid_density, g.density, 0.0f);
      g.export_scalar_vdb(*out_state_vol, pyro_names::grid_temperature, g.temperature, 0.0f);
      if (settings.export_fuel_flame_grids) {
        g.export_scalar_vdb(*out_state_vol, pyro_names::grid_fuel, g.fuel, 0.0f);
        g.export_scalar_vdb(*out_state_vol, pyro_names::grid_flame, g.flame, 0.0f);
      }
      if (settings.export_vel_grid) {
        g.export_mac_velocity_vdb(*out_state_vol, pyro_names::grid_vel);
      }
      if (settings.export_divergence_pressure_grids) {
        g.export_scalar_vdb(*out_state_vol, pyro_names::grid_divergence, g.divergence, 0.0f);
        g.export_scalar_vdb(*out_state_vol, pyro_names::grid_pressure, g.pressure, 0.0f);
      }
      const auto tv1 = std::chrono::high_resolution_clock::now();
      r_stats.vdb_io_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
    }

    if (coupling_out != nullptr && g.num_tiles > 0) {
      sess.flat_tile_coords.resize(size_t(g.num_tiles) * 3);
      for (int t = 0; t < g.num_tiles; ++t) {
        sess.flat_tile_coords[size_t(t) * 3 + 0] = g.tile_coords[t].x;
        sess.flat_tile_coords[size_t(t) * 3 + 1] = g.tile_coords[t].y;
        sess.flat_tile_coords[size_t(t) * 3 + 2] = g.tile_coords[t].z;
      }
      coupling::MultiCudaFieldView host_fv{};
      host_fv.valid = true;
      host_fv.on_device = false;
      host_fv.device_id = 0;
      host_fv.num_tiles = g.num_tiles;
      host_fv.dx = g.dx;
      host_fv.origin = {g.origin.x, g.origin.y, g.origin.z};
      host_fv.bounds[0] = g.domain_min_cell.x;
      host_fv.bounds[1] = g.domain_min_cell.y;
      host_fv.bounds[2] = g.domain_min_cell.z;
      host_fv.bounds[3] = g.domain_max_cell.x;
      host_fv.bounds[4] = g.domain_max_cell.y;
      host_fv.bounds[5] = g.domain_max_cell.z;
      host_fv.fluid_density = 1.225f;
      host_fv.vel_is_mac_staggered = true;
      host_fv.tile_coords = sess.flat_tile_coords.data();
      host_fv.vel_x = g.vel[0].data();
      host_fv.vel_y = g.vel[1].data();
      host_fv.vel_z = g.vel[2].data();
      host_fv.pressure = g.pressure.data();
      host_fv.density = g.density.data();
      host_fv.temperature = g.temperature.data();
      host_fv.flame = g.flame.data();

      if (coupling_in != nullptr && coupling_in->num_rbd_bodies > 0 &&
          coupling_in->rbd_body_coms != nullptr)
      {
        const float blast_phys = coupling_in->blast_scale *
                                 (1.225f / std::max(cpu_dt_sub_used, 1.0e-3f));
        coupling::compute_rbd_blast_wrenches_on_cpu(host_fv,
                                                    coupling_in->rbd_body_coms,
                                                    coupling_in->rbd_body_extents,
                                                    coupling_in->rbd_body_vels,
                                                    coupling_in->num_rbd_bodies,
                                                    blast_phys,
                                                    coupling_in->drag_coeff,
                                                    coupling_out->rbd_blast_wrenches);
      }
      if (coupling_in != nullptr && coupling_in->want_field_view) {
        coupling_out->field_view = host_fv;
      }
    }
  }

  const auto t_end = std::chrono::high_resolution_clock::now();
  r_stats.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
  return true;
}

bool pyro_solver_step(const PyroSolverSettings &in_settings,
                      const float delta_time,
                      const Volume *in_state_vol,
                      const Span<PyroSourceInput> sources,
                      const PyroCombustionSettings *combustion,
                      const Span<PyroShapingSettings> shapings,
                      const Span<PyroColliderInput> colliders,
                      Volume *out_state_vol,
                      PyroSolverStats &r_stats)
{
  return pyro_solver_step_impl(in_settings,
                               delta_time,
                               in_state_vol,
                               sources,
                               combustion,
                               shapings,
                               colliders,
                               out_state_vol,
                               nullptr,
                               nullptr,
                               r_stats);
}

bool pyro_step_coupled(const PyroSolverSettings &settings,
                       const float delta_time,
                       const int frame_index,
                       const Volume *in_state_vol,
                       const Span<PyroSourceInput> sources,
                       const PyroCombustionSettings *combustion,
                       const Span<PyroShapingSettings> shapings,
                       const Span<PyroColliderInput> colliders,
                       Volume *out_state_vol,
                       const PyroCouplingInputs *coupling_in,
                       PyroCouplingOutputs *coupling_out,
                       PyroSolverStats &r_stats)
{
  const bool has_flip_coupling =
      (coupling_in != nullptr && coupling_in->flip_field != nullptr &&
       coupling_in->flip_field->valid);

  bool has_volume_only_collider = false;
  for (const PyroColliderInput &c : colliders) {
    if (c.enabled && c.mesh == nullptr && c.volume != nullptr) {
      has_volume_only_collider = true;
      break;
    }
  }

  if (!has_volume_only_collider && (std::getenv("GN_PYRO_DISABLE_BRICK_SOLVER") == nullptr)) {
    PointCloud *dep_pc = nullptr;
    struct DepPcGuard {
      PointCloud **pc_ptr;
      ~DepPcGuard()
      {
        if (*pc_ptr != nullptr) {
          BKE_id_free(nullptr, *pc_ptr);
          *pc_ptr = nullptr;
        }
      }
    } dep_pc_guard{&dep_pc};

    Vector<PyroSourceInput> combined_sources;
    Span<PyroSourceInput> brick_sources = sources;
    if (coupling_in != nullptr && coupling_in->thermal_deposits != nullptr &&
        coupling_in->num_thermal_deposits > 0)
    {
      const size_t n_dep = coupling_in->num_thermal_deposits;
      dep_pc = BKE_pointcloud_new_nomain(PointCloudType::Points, int(n_dep));
      if (dep_pc != nullptr) {
        MutableSpan<float3> pos_span = dep_pc->positions_for_write();
        bke::MutableAttributeAccessor attrs = dep_pc->attributes_for_write();
        auto rad_w = attrs.lookup_or_add_for_write_span<float>("radius", bke::AttrDomain::Point);
        auto dens_w = attrs.lookup_or_add_for_write_span<float>("density", bke::AttrDomain::Point);
        auto temp_w = attrs.lookup_or_add_for_write_span<float>("temperature",
                                                               bke::AttrDomain::Point);
        auto flame_w = attrs.lookup_or_add_for_write_span<float>("flame", bke::AttrDomain::Point);
        auto vel_w = attrs.lookup_or_add_for_write_span<float3>("velocity",
                                                                bke::AttrDomain::Point);

        const float vox = std::max(settings.voxel_size, 1.0e-4f);
        const float cell_mass = std::max(1.225f * vox * vox * vox, 1.0e-5f);
        for (size_t i = 0; i < n_dep; ++i) {
          const coupling::CouplingMomentumDeposit &dep = coupling_in->thermal_deposits[i];
          pos_span[i] = float3(dep.pos.x, dep.pos.y, dep.pos.z);
          if (rad_w) {
            rad_w.span[i] = std::max(dep.radius, vox * 1.5f);
          }
          if (dens_w) {
            dens_w.span[i] = std::max(0.0f, dep.smoke_emit);
          }
          if (temp_w) {
            temp_w.span[i] = std::max(0.0f, dep.heat_emit);
          }
          if (flame_w) {
            flame_w.span[i] = std::max(0.0f, dep.fuel_emit);
          }
          if (vel_w) {
            float3 dv(dep.impulse.x / cell_mass,
                      dep.impulse.y / cell_mass,
                      dep.impulse.z / cell_mass);
            const float dv_len = math::length(dv);
            if (dv_len > 20.0f) {
              dv *= (20.0f / dv_len);
            }
            vel_w.span[i] = dv;
          }
        }
        if (rad_w) rad_w.finish();
        if (dens_w) dens_w.finish();
        if (temp_w) temp_w.finish();
        if (flame_w) flame_w.finish();
        if (vel_w) vel_w.finish();

        combined_sources.reserve(sources.size() + 1);
        for (const PyroSourceInput &s : sources) {
          combined_sources.append(s);
        }
        PyroSourceInput dep_src{};
        dep_src.enabled = true;
        dep_src.continuous = true;
        dep_src.shape = PyroShapeType::PointCloud;
        dep_src.pointcloud = dep_pc;
        dep_src.density = 1.0f / 3.0f;
        dep_src.temperature = 1.0f;
        dep_src.flame = 1.0f;
        dep_src.fuel = 1.0f;
        dep_src.velocity = float3(0.0f);
        combined_sources.append(dep_src);
        brick_sources = combined_sources.as_span();
      }
    }

    /* FLIP -> Pyro in the brick-pool path: the brick solver cannot read foreign device fields, so
     * a bounded subsample of the moving liquid free-surface band (position + velocity) drives the
     * gas as velocity-only external points. This keeps `Pyro Lighting` active in FLIP+Pyro scenes. */
    PointCloud *flip_pc = nullptr;
    struct FlipPcGuard {
      PointCloud **pc_ptr;
      ~FlipPcGuard()
      {
        if (*pc_ptr != nullptr) {
          BKE_id_free(nullptr, *pc_ptr);
          *pc_ptr = nullptr;
        }
      }
    } flip_pc_guard{&flip_pc};
    Vector<PyroSourceInput> flip_sources;
    if (has_flip_coupling) {
      const coupling::MultiCudaFieldView &ff = *coupling_in->flip_field;
      std::vector<float> samples;
      constexpr int kMaxFlipSamples = 8192;
      if (ff.on_device) {
#ifdef WITH_FLIP_CUDA
        pyro_cuda_extract_flip_surface_samples(ff, kMaxFlipSamples, samples);
#endif
      }
      else if (ff.tile_coords != nullptr && ff.phi_surface != nullptr && ff.vel_x != nullptr &&
               ff.vel_y != nullptr && ff.vel_z != nullptr && ff.num_tiles > 0)
      {
        int32_t stride = 2;
        const int64_t est_band = std::max<int64_t>(int64_t(ff.num_tiles) * 512 / 16, 1);
        while (est_band / int64_t(stride) > kMaxFlipSamples && stride < 64) {
          stride *= 2;
        }
        const float fdx = std::max(ff.dx, 1.0e-5f);
        for (int t = 0; t < ff.num_tiles && samples.size() < size_t(kMaxFlipSamples) * 6; ++t) {
          for (int local = 0; local < 512; ++local) {
            const int64_t g = (int64_t(t) << 9) | local;
            if (!(std::abs(ff.phi_surface[g]) < 0.75f * fdx)) {
              continue;
            }
            const int lx = local & 7;
            const int ly = (local >> 3) & 7;
            const int lz = (local >> 6) & 7;
            if (((lx + ly + lz + t) % stride) != 0) {
              continue;
            }
            const float3 v(ff.vel_x[g], ff.vel_y[g], ff.vel_z[g]);
            if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
              continue;
            }
            const int gx = (ff.tile_coords[t * 3 + 0] << 3) + lx;
            const int gy = (ff.tile_coords[t * 3 + 1] << 3) + ly;
            const int gz = (ff.tile_coords[t * 3 + 2] << 3) + lz;
            samples.push_back(ff.origin.x + (float(gx) + 0.5f) * fdx);
            samples.push_back(ff.origin.y + (float(gy) + 0.5f) * fdx);
            samples.push_back(ff.origin.z + (float(gz) + 0.5f) * fdx);
            samples.push_back(v.x);
            samples.push_back(v.y);
            samples.push_back(v.z);
            if (samples.size() >= size_t(kMaxFlipSamples) * 6) {
              break;
            }
          }
        }
      }

      const int n_flip = int(samples.size() / 6);
      if (n_flip > 0) {
        flip_pc = BKE_pointcloud_new_nomain(PointCloudType::Points, n_flip);
        if (flip_pc != nullptr) {
          MutableSpan<float3> pos_span = flip_pc->positions_for_write();
          bke::MutableAttributeAccessor attrs = flip_pc->attributes_for_write();
          auto rad_w = attrs.lookup_or_add_for_write_span<float>("radius", bke::AttrDomain::Point);
          auto vel_w = attrs.lookup_or_add_for_write_span<float3>("velocity",
                                                                  bke::AttrDomain::Point);
          auto dens_w = attrs.lookup_or_add_for_write_span<float>("density",
                                                                  bke::AttrDomain::Point);
          auto temp_w = attrs.lookup_or_add_for_write_span<float>("temperature",
                                                                  bke::AttrDomain::Point);
          auto flame_w = attrs.lookup_or_add_for_write_span<float>("flame",
                                                                   bke::AttrDomain::Point);
          const float rad = std::max(ff.dx * 1.25f, std::max(settings.voxel_size, 1.0e-4f) * 1.5f);
          for (int i = 0; i < n_flip; ++i) {
            pos_span[i] = float3(samples[size_t(i) * 6 + 0],
                                 samples[size_t(i) * 6 + 1],
                                 samples[size_t(i) * 6 + 2]);
            float3 v(samples[size_t(i) * 6 + 3],
                     samples[size_t(i) * 6 + 4],
                     samples[size_t(i) * 6 + 5]);
            const float vl = math::length(v);
            if (vl > 20.0f) {
              v *= (20.0f / vl);
            }
            if (rad_w) rad_w.span[i] = rad;
            if (vel_w) vel_w.span[i] = v;
            if (dens_w) dens_w.span[i] = 0.0f;
            if (temp_w) temp_w.span[i] = 0.0f;
            if (flame_w) flame_w.span[i] = 0.0f;
          }
          if (rad_w) rad_w.finish();
          if (vel_w) vel_w.finish();
          if (dens_w) dens_w.finish();
          if (temp_w) temp_w.finish();
          if (flame_w) flame_w.finish();

          flip_sources.reserve(brick_sources.size() + 1);
          for (const PyroSourceInput &s : brick_sources) {
            flip_sources.append(s);
          }
          PyroSourceInput flip_src{};
          flip_src.enabled = true;
          flip_src.continuous = true;
          flip_src.shape = PyroShapeType::PointCloud;
          flip_src.pointcloud = flip_pc;
          flip_src.density = 0.0f;
          flip_src.temperature = 0.0f;
          flip_src.flame = 0.0f;
          flip_src.fuel = 0.0f;
          flip_src.velocity = float3(0.0f);
          flip_sources.append(flip_src);
          brick_sources = flip_sources.as_span();
        }
      }
    }

    if (pyro_brick_pool_step(settings,
                             delta_time,
                             frame_index,
                             in_state_vol,
                             brick_sources,
                             combustion,
                             shapings,
                             colliders,
                             out_state_vol,
                             r_stats))
    {
      if (coupling_out != nullptr && out_state_vol != nullptr) {
        pyro_brick_pool_extract_coupling_outputs(
            *out_state_vol, settings, coupling_in, coupling_out);
      }
      return true;
    }
  }

  return pyro_solver_step_impl(settings,
                               delta_time,
                               in_state_vol,
                               sources,
                               combustion,
                               shapings,
                               colliders,
                               out_state_vol,
                               coupling_in,
                               coupling_out,
                               r_stats);
}

bool pyro_gte_execute_op(const uint64_t session_key,
                         const PyroGteOpType op,
                         const PyroGteOpParams &params,
                         const PyroCompactVolumeDesc &desc,
                         const PyroCompactFieldsHost *optional_seed_fields,
                         PyroCompactFieldsHost *out_display_fields,
                         const bool export_display,
                         const bool export_fuel_vel,
                         const bool use_gpu,
                         PyroSolverStats *r_stats)
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  const PyroSolverSettings s = make_gte_solver_settings(desc);
  PyroSolverStats local_stats{};
  local_stats.grid_x = desc.virtual_res;
  local_stats.grid_y = desc.virtual_res;
  local_stats.grid_z = desc.virtual_res;

  bool ran_gpu = false;
  bool gpu_fb = false;
  std::string gpu_error;

#ifdef WITH_FLIP_CUDA
  if (use_gpu && pyro_cuda_check_available(&gpu_error)) {
    const PyroCudaGridConfig cfg = make_cuda_grid_cfg(s);
    PyroCudaGteRequest req{};
    req.op = static_cast<PyroCudaGteOp>(int(op));
    req.dt = std::max(params.dt, 0.0f);
    req.sim_time = params.sim_time;

    req.emit.shape = params.emit_shape;
    req.emit.mode = params.emit_mode;
    req.emit.center = {params.emit_center.x, params.emit_center.y, params.emit_center.z};
    req.emit.radius = {params.emit_radius.x, params.emit_radius.y, params.emit_radius.z};
    req.emit.density = params.emit_density;
    req.emit.temperature = params.emit_temp;
    req.emit.fuel = params.emit_fuel;
    req.emit.velocity = {params.emit_vel.x, params.emit_vel.y, params.emit_vel.z};
    req.emit.radial_speed = params.emit_radial_vel;
    req.emit.noise_amount = params.emit_noise_amp;
    req.emit.noise_scale = params.emit_noise_freq;
    req.emit.seed = params.emit_noise_seed;
    req.emit.falloff = params.emit_falloff;
    req.emit.sim_time = params.sim_time;

    req.comb.enabled = true;
    req.comb.ignition_temp = params.comb_ignition_temp;
    req.comb.burn_rate = params.comb_burn_rate;
    req.comb.smoke_emit = params.comb_smoke_emit;
    req.comb.heat_emit = params.comb_heat_emit;
    req.comb.expansion_rate = params.comb_expansion;
    req.comb.div_scale = 0.15f;
    req.comb.flame_decay = params.comb_flame_decay;
    req.comb.cooling_rate = params.temp_cooling;
    req.comb.gte_flame_rule = true;

    req.shape.up_axis = {params.buoy_dir.x, params.buoy_dir.y, params.buoy_dir.z};
    req.shape.ambient_temp = params.buoy_ambient_temp;
    if (op == PyroGteOpType::Buoyancy) {
      req.shape.enable_buoyancy = true;
      req.shape.buoyancy_lift = params.buoy_lift;
      req.shape.density_weight = params.buoy_smoke_weight;
    }
    else if (op == PyroGteOpType::Turbulence) {
      req.shape.enable_turbulence = true;
      req.shape.turbulence_strength = params.turb_strength;
      req.shape.turbulence_scale = params.turb_scale;
      req.shape.turbulence_roughness = params.turb_roughness;
      req.shape.turbulence_octaves = params.turb_octaves;
      req.shape.turbulence_speed = params.turb_speed;
      req.shape.turbulence_influence_temp = params.turb_influence_temp;
      req.shape.turbulence_influence_density = params.turb_influence_density;
    }
    else if (op == PyroGteOpType::Disturbance) {
      req.shape.enable_disturbance = true;
      req.shape.disturbance_strength = params.dist_strength;
      req.shape.disturbance_scale = params.dist_scale;
      req.shape.disturbance_threshold = params.dist_threshold;
      req.shape.disturbance_octaves = params.dist_octaves;
      req.shape.disturbance_rotate_only = params.dist_rotate_only;
    }
    else if (op == PyroGteOpType::Dissipate) {
      req.shape.enable_dissipation = true;
      req.shape.density_dissipation = params.field_dissipation;
      req.shape.temperature_dissipation = params.temp_cooling;
      req.shape.fuel_dissipation = params.fuel_dissipation;
      req.shape.flame_dissipation = params.flame_dissipation;
      req.shape.velocity_dissipation = params.vel_dissipation;
    }
    else if (op == PyroGteOpType::StepSolver) {
      req.shape.enable_vorticity = (params.vorticity > 0.0f);
      req.shape.vorticity = params.vorticity;
      req.shape.enable_dissipation = true;
      req.shape.density_dissipation = params.field_dissipation;
      req.shape.temperature_dissipation = params.temp_cooling;
      req.shape.velocity_dissipation = params.vel_dissipation;
    }

    req.step.frame_dt = std::max(params.dt, 0.0f);
    req.step.sim_time = params.sim_time;
    req.step.min_substeps = std::clamp(params.substeps, 1, 8);
    req.step.max_substeps = req.step.min_substeps;
    req.step.advection_method = params.use_maccormack ? 1 : 0;
    req.step.advect_reflect = params.advect_reflect;
    req.step.do_advect = params.do_advect;
    req.step.do_project = params.do_project;
    req.step.pressure_max_iterations = std::max(64, params.proj_iters * 40);
    req.step.pressure_tolerance = 1.0e-4f;
    req.step.use_multigrid = true;
    req.step.warm_start_pressure = true;

    PyroCudaCompactExport seed_exp{};
    if (optional_seed_fields != nullptr && optional_seed_fields->active_res.x > 0 &&
        optional_seed_fields->active_res.y > 0 && optional_seed_fields->active_res.z > 0)
    {
      seed_exp.virtual_res = optional_seed_fields->virtual_res;
      seed_exp.origin_x = optional_seed_fields->grid_origin.x;
      seed_exp.origin_y = optional_seed_fields->grid_origin.y;
      seed_exp.origin_z = optional_seed_fields->grid_origin.z;
      seed_exp.res_x = optional_seed_fields->active_res.x;
      seed_exp.res_y = optional_seed_fields->active_res.y;
      seed_exp.res_z = optional_seed_fields->active_res.z;
      seed_exp.density =
          optional_seed_fields->density.is_empty() ? nullptr : optional_seed_fields->density.data();
      seed_exp.temperature = optional_seed_fields->temperature.is_empty() ?
                                 nullptr :
                                 optional_seed_fields->temperature.data();
      seed_exp.flame =
          optional_seed_fields->flame.is_empty() ? nullptr : optional_seed_fields->flame.data();
      seed_exp.fuel =
          optional_seed_fields->fuel.is_empty() ? nullptr : optional_seed_fields->fuel.data();
      seed_exp.vel_interleaved = optional_seed_fields->velocity.is_empty() ?
                                     nullptr :
                                     optional_seed_fields->velocity.data();
    }

    PyroCudaHostOutBuffers host_out{};
    if (export_display && out_display_fields != nullptr) {
      host_out.userdata = out_display_fields;
      host_out.resize_compact = compact_export_resize_cb;
    }

    PyroCudaRunStats cstats{};
    if (pyro_cuda_gte_execute(
            session_key,
            cfg,
            req,
            (optional_seed_fields && optional_seed_fields->active_res.x > 0) ? &seed_exp : nullptr,
            export_display && (out_display_fields != nullptr),
            export_fuel_vel,
            &host_out,
            cstats))
    {
      ran_gpu = true;
      local_stats.active_tiles = cstats.active_tiles;
      local_stats.active_voxels = cstats.active_voxels;
      local_stats.internal_substeps = cstats.internal_substeps;
      local_stats.pressure_iterations = cstats.pressure_iterations;
      local_stats.pressure_relative_residual = cstats.pressure_relative_residual;
      local_stats.mid_divergence_after_project = cstats.mid_divergence_after_project;
      local_stats.max_divergence_after_project = cstats.max_divergence_after_project;
      local_stats.max_speed = cstats.max_speed;
      local_stats.max_density = cstats.max_density;
      local_stats.max_temperature = cstats.max_temperature;
      local_stats.vram_bytes_allocated = cstats.vram_bytes_allocated;
      local_stats.pressure_solve_ms = cstats.pressure_solve_ms;
      local_stats.proj_pre_ms = cstats.proj_pre_ms;
      local_stats.proj_mid_ms = cstats.proj_mid_ms;
      local_stats.proj_fin_ms = cstats.proj_fin_ms;
      local_stats.proj_asm_ms = cstats.proj_asm_ms;
      local_stats.proj_coarse_ms = cstats.proj_coarse_ms;
      local_stats.proj_pcg_ms = cstats.proj_pcg_ms;
      local_stats.advect_ms = cstats.advect_ms;
      local_stats.topo_ms = cstats.topo_ms;
      local_stats.sync_ms = cstats.sync_ms;
      local_stats.h2d_bytes = cstats.h2d_bytes;
      local_stats.d2h_bytes = cstats.d2h_bytes;
      local_stats.pressure_converged = cstats.pressure_converged;
      local_stats.gpu_used = true;
    }
    else {
      gpu_error = "CUDA step failed";
      gpu_fb = true;
    }
  } else if (use_gpu) {
    gpu_fb = true;
  }
#else
  if (use_gpu) {
    gpu_fb = true;
  }
#endif

  if (!ran_gpu) {
    std::lock_guard<std::mutex> lock(cpu_session_mutex());
    CpuPyroSession &sess = get_or_create_cpu_session(session_key);
    PyroSparseMacGrid &g = sess.grid;
    if (!sess.has_state || std::abs(g.dx - s.voxel_size) > 1.0e-7f) {
      g.configure_transform(
          s.voxel_size, s.domain_min, s.domain_max, uint8_t(s.closed_bounds_mask), true);
      g.activate_tiles({}, 0);
      sess.has_state = true;
    }
    if (optional_seed_fields && optional_seed_fields->active_res.x > 0 && g.num_tiles == 0) {
      Vector<int3> seeds;
      const int tx0 = pyro_floor_div8(optional_seed_fields->grid_origin.x);
      const int ty0 = pyro_floor_div8(optional_seed_fields->grid_origin.y);
      const int tz0 = pyro_floor_div8(optional_seed_fields->grid_origin.z);
      const int tx1 = pyro_floor_div8(optional_seed_fields->grid_origin.x +
                                      optional_seed_fields->active_res.x - 1);
      const int ty1 = pyro_floor_div8(optional_seed_fields->grid_origin.y +
                                      optional_seed_fields->active_res.y - 1);
      const int tz1 = pyro_floor_div8(optional_seed_fields->grid_origin.z +
                                      optional_seed_fields->active_res.z - 1);
      for (int tz = tz0; tz <= tz1; ++tz) {
        for (int ty = ty0; ty <= ty1; ++ty) {
          for (int tx = tx0; tx <= tx1; ++tx) {
            seeds.append(int3(tx, ty, tz));
          }
        }
      }
      g.activate_tiles(seeds, s.tile_padding);
      const int rx = optional_seed_fields->active_res.x, ry = optional_seed_fields->active_res.y,
                rz = optional_seed_fields->active_res.z;
      for (int z = 0; z < rz; ++z) {
        for (int y = 0; y < ry; ++y) {
          for (int x = 0; x < rx; ++x) {
            const int cid = g.find_voxel(optional_seed_fields->grid_origin.x + x,
                                         optional_seed_fields->grid_origin.y + y,
                                         optional_seed_fields->grid_origin.z + z);
            if (cid < 0) {
              continue;
            }
            const int64_t si = (int64_t(z) * ry + y) * rx + x;
            if (!optional_seed_fields->density.is_empty()) {
              g.density[cid] = optional_seed_fields->density[si];
            }
            if (!optional_seed_fields->temperature.is_empty()) {
              g.temperature[cid] = optional_seed_fields->temperature[si];
            }
            if (!optional_seed_fields->flame.is_empty()) {
              g.flame[cid] = optional_seed_fields->flame[si];
            }
            if (!optional_seed_fields->fuel.is_empty()) {
              g.fuel[cid] = optional_seed_fields->fuel[si];
            }
            if (!optional_seed_fields->velocity.is_empty()) {
              g.vel[0][cid] = optional_seed_fields->velocity[si * 3 + 0];
              g.vel[1][cid] = optional_seed_fields->velocity[si * 3 + 1];
              g.vel[2][cid] = optional_seed_fields->velocity[si * 3 + 2];
            }
          }
        }
      }
      cpu_apply_colliders(s, g, {}, 0.0f);
    }

    switch (op) {
      case PyroGteOpType::EnsureInit:
        break;
      case PyroGteOpType::Emit: {
        Vector<int3> seeds;
        Vector<int3> keep_only;
        cpu_gather_active_seed_tiles(s, g, seeds, &keep_only);
        const int gx0 = int(std::floor((params.emit_center.x - params.emit_radius.x) * g.inv_dx)) - 1;
        const int gy0 = int(std::floor((params.emit_center.y - params.emit_radius.y) * g.inv_dx)) - 1;
        const int gz0 = int(std::floor((params.emit_center.z - params.emit_radius.z) * g.inv_dx)) - 1;
        const int gx1 = int(std::ceil((params.emit_center.x + params.emit_radius.x) * g.inv_dx)) + 1;
        const int gy1 = int(std::ceil((params.emit_center.y + params.emit_radius.y) * g.inv_dx)) + 1;
        const int gz1 = int(std::ceil((params.emit_center.z + params.emit_radius.z) * g.inv_dx)) + 1;
        for (int tz = pyro_floor_div8(gz0); tz <= pyro_floor_div8(gz1); ++tz) {
          for (int ty = pyro_floor_div8(gy0); ty <= pyro_floor_div8(gy1); ++ty) {
            for (int tx = pyro_floor_div8(gx0); tx <= pyro_floor_div8(gx1); ++tx) {
              seeds.append(int3(tx, ty, tz));
            }
          }
        }
        g.rebuild_preserving_fields(seeds, s.tile_padding, keep_only);
        cpu_apply_colliders(s, g, {}, 0.0f);
        const float edge0 = 1.0f - std::clamp(params.emit_falloff, 0.01f, 0.99f);
        const uint32_t seed_u = uint32_t(int(params.emit_noise_seed * 131.0f) + 17);
        for (int t = 0; t < g.num_tiles; ++t) {
          const int3 tc = g.tile_coords[t];
          const int64_t base = int64_t(t) << 9;
          for (int loc = 0; loc < PYRO_TILE_VOXELS; ++loc) {
            const int gx = (tc.x << 3) + (loc & 7);
            const int gy = (tc.y << 3) + ((loc >> 3) & 7);
            const int gz = (tc.z << 3) + ((loc >> 6) & 7);
            const int64_t cid = base + loc;
            if (!cpu_cell_in_domain(g, gx, gy, gz) || g.phi_solid[cid] <= 0.0f) {
              continue;
            }
            const float3 p = g.cell_center_world(gx, gy, gz);
            const float3 dv = p - params.emit_center;
            const float nx = dv.x / std::max(params.emit_radius.x, 1.0e-5f);
            const float ny = dv.y / std::max(params.emit_radius.y, 1.0e-5f);
            const float nz = dv.z / std::max(params.emit_radius.z, 1.0e-5f);
            const float dn = (params.emit_shape == 1) ?
                                 std::max({std::abs(nx), std::abs(ny), std::abs(nz)}) :
                                 std::sqrt(nx * nx + ny * ny + nz * nz);
            if (dn >= 1.0f) {
              continue;
            }
            float w = 1.0f - cpu_smoothstep(edge0, 1.0f, dn);
            if (params.emit_noise_amp > 0.0f) {
              const float n = cpu_fbm3(
                  p.x * params.emit_noise_freq + params.sim_time,
                  p.y * params.emit_noise_freq,
                  p.z * params.emit_noise_freq,
                  3,
                  0.5f,
                  seed_u);
              w *= std::max(0.0f, 1.0f + params.emit_noise_amp * (2.0f * n));
            }
            if (w <= 1.0e-5f) {
              continue;
            }
            if (params.emit_mode == 0) {
              g.density[cid] += params.emit_density * w * params.dt;
              g.temperature[cid] += params.emit_temp * w * params.dt;
              g.fuel[cid] += params.emit_fuel * w * params.dt;
            }
            else if (params.emit_mode == 1) {
              g.density[cid] = std::max(g.density[cid], params.emit_density * w);
              g.temperature[cid] = std::max(g.temperature[cid], params.emit_temp * w);
              g.fuel[cid] = std::max(g.fuel[cid], params.emit_fuel * w);
            }
            else {
              g.density[cid] = g.density[cid] * (1.0f - w) + params.emit_density * w;
              g.temperature[cid] = g.temperature[cid] * (1.0f - w) + params.emit_temp * w;
              g.fuel[cid] = g.fuel[cid] * (1.0f - w) + params.emit_fuel * w;
            }
            const float rl = math::length(dv);
            const float3 rd = (rl > 1.0e-5f) ? (dv / rl) : float3(0.0f);
            const float3 ve = (params.emit_vel + rd * params.emit_radial_vel) * w;
            for (int a = 0; a < 3; ++a) {
              if (g.open_weight[a][cid] > 0.0f) {
                g.vel[a][cid] = (params.emit_mode == 0) ? (g.vel[a][cid] + ve[a] * params.dt) : ve[a];
              }
            }
          }
        }
        break;
      }
      case PyroGteOpType::Combustion: {
        PyroCombustionSettings cs{};
        cs.enabled = true;
        cs.ignition_temp = params.comb_ignition_temp;
        cs.burn_rate = params.comb_burn_rate;
        cs.smoke_emit = params.comb_smoke_emit;
        cs.heat_emit = params.comb_heat_emit;
        cs.expansion_rate = params.comb_expansion;
        cs.div_scale = 0.15f;
        cs.flame_decay = params.comb_flame_decay;
        cs.cooling_rate = params.temp_cooling;
        cpu_apply_combustion(g, cs, params.dt, g);
        break;
      }
      case PyroGteOpType::Buoyancy: {
        PyroShapingSettings sh{};
        sh.enable_buoyancy = true;
        sh.enable_vorticity = false;
        sh.enable_dissipation = false;
        sh.buoyancy_lift = params.buoy_lift;
        sh.density_weight = params.buoy_smoke_weight;
        sh.up_axis = params.buoy_dir;
        cpu_apply_shaping(g, sh, params.buoy_ambient_temp, params.sim_time, params.dt, g);
        break;
      }
      case PyroGteOpType::Turbulence: {
        PyroShapingSettings sh{};
        sh.enable_buoyancy = false;
        sh.enable_vorticity = false;
        sh.enable_dissipation = false;
        sh.enable_turbulence = true;
        sh.turbulence_strength = params.turb_strength;
        sh.turbulence_scale = params.turb_scale;
        sh.turbulence_roughness = params.turb_roughness;
        sh.turbulence_octaves = params.turb_octaves;
        sh.turbulence_speed = params.turb_speed;
        cpu_apply_shaping(g, sh, 0.0f, params.sim_time, params.dt, g);
        break;
      }
      case PyroGteOpType::Disturbance: {
        PyroShapingSettings sh{};
        sh.enable_buoyancy = false;
        sh.enable_vorticity = false;
        sh.enable_dissipation = false;
        sh.enable_disturbance = true;
        sh.disturbance_strength = params.dist_strength;
        sh.disturbance_scale = params.dist_scale;
        sh.disturbance_threshold = params.dist_threshold;
        sh.disturbance_octaves = params.dist_octaves;
        sh.disturbance_rotate_only = params.dist_rotate_only;
        cpu_apply_shaping(g, sh, 0.0f, params.sim_time, params.dt, g);
        break;
      }
      case PyroGteOpType::Dissipate: {
        PyroShapingSettings sh{};
        sh.enable_buoyancy = false;
        sh.enable_vorticity = false;
        sh.enable_dissipation = true;
        sh.density_dissipation = params.field_dissipation;
        sh.temperature_dissipation = params.temp_cooling;
        sh.fuel_dissipation = params.fuel_dissipation;
        sh.flame_dissipation = params.flame_dissipation;
        sh.velocity_dissipation = params.vel_dissipation;
        cpu_apply_shaping(g, sh, 0.0f, params.sim_time, params.dt, g);
        break;
      }
      case PyroGteOpType::Advect: {
        PyroSolverSettings ss = s;
        ss.advection_method = params.use_maccormack ? PyroAdvectionMethod::MacCormack :
                                                      PyroAdvectionMethod::SemiLagrangian;
        cpu_advect_all(ss, g, params.dt);
        break;
      }
      case PyroGteOpType::StepSolver: {
        const int sub = std::clamp(params.substeps, 1, 8);
        const float dt_sub = std::max(params.dt, 0.0f) / float(sub);
        PyroSolverSettings ss = s;
        ss.advection_method = params.use_maccormack ? PyroAdvectionMethod::MacCormack :
                                                      PyroAdvectionMethod::SemiLagrangian;
        ss.advect_reflect = params.advect_reflect;
        ss.pressure_max_iterations = std::max(64, params.proj_iters * 40);
        PyroShapingSettings sh{};
        sh.enable_buoyancy = false;
        sh.enable_vorticity = (params.vorticity > 0.0f);
        sh.vorticity = params.vorticity;
        sh.enable_dissipation = true;
        sh.density_dissipation = params.field_dissipation;
        sh.temperature_dissipation = params.temp_cooling;
        sh.velocity_dissipation = params.vel_dissipation;
        double last_mid_div = 0.0;
        double last_fin_div = 0.0;
        for (int i = 0; i < sub; ++i) {
          if (i > 0) {
            const auto ts0 = std::chrono::high_resolution_clock::now();
            Vector<int3> seeds;
            Vector<int3> keep_only;
            cpu_gather_active_seed_tiles(s, g, seeds, &keep_only);
            g.rebuild_preserving_fields(seeds, s.tile_padding, keep_only);
            const auto ts1 = std::chrono::high_resolution_clock::now();
            local_stats.topo_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
          }
          cpu_apply_colliders(s, g, {}, dt_sub);
          cpu_finalize_collider_faces(s, g, 0.0f);

          const bool need_pre = params.do_project && params.do_advect && (i == 0);
          if (need_pre) {
            const auto tp0 = std::chrono::high_resolution_clock::now();
            int pre_it = 0;
            double pre_rr = 0.0;
            bool pre_cv = true;
            cpu_pressure_project(
                ss, g, pre_it, pre_rr, pre_cv, true, false, ss.warm_start_pressure, nullptr);
            const auto tp1 = std::chrono::high_resolution_clock::now();
            local_stats.pressure_solve_ms +=
                std::chrono::duration<double, std::milli>(tp1 - tp0).count();
          }

          if (params.do_advect) {
            if (ss.advect_reflect && params.do_project) {
              cpu_advect_reflect(ss,
                                 g,
                                 dt_sub,
                                 local_stats.pressure_solve_ms,
                                 local_stats.advect_ms,
                                 last_mid_div);
            }
            else {
              const auto ta0 = std::chrono::high_resolution_clock::now();
              cpu_advect_all(ss, g, dt_sub);
              const auto ta1 = std::chrono::high_resolution_clock::now();
              local_stats.advect_ms += std::chrono::duration<double, std::milli>(ta1 - ta0).count();
            }
          }

          cpu_apply_shaping(g, sh, 0.0f, params.sim_time + i * dt_sub, dt_sub, g);
          cpu_finalize_collider_faces(s, g, 0.0f);

          if (params.do_project) {
            const auto tp0 = std::chrono::high_resolution_clock::now();
            int it = 0;
            double rr = 0.0;
            bool cv = true;
            double fin_div = 0.0;
            cpu_pressure_project(ss,
                                 g,
                                 it,
                                 rr,
                                 cv,
                                 true,
                                 true,
                                 !need_pre && ss.warm_start_pressure,
                                 &fin_div);
            const auto tp1 = std::chrono::high_resolution_clock::now();
            local_stats.pressure_solve_ms +=
                std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            local_stats.pressure_iterations = it;
            local_stats.pressure_relative_residual = rr;
            local_stats.pressure_converged = cv;
            last_fin_div = fin_div;
          }
        }
        local_stats.mid_divergence_after_project = last_mid_div;
        cpu_compute_stats(g, local_stats);
        if (params.do_project) {
          local_stats.max_divergence_after_project = last_fin_div;
        }
        const auto tf0 = std::chrono::high_resolution_clock::now();
        Vector<int3> fin;
        Vector<int3> fin_keep;
        cpu_gather_active_seed_tiles(s, g, fin, &fin_keep);
        g.rebuild_preserving_fields(fin, 0, fin_keep);
        const auto tf1 = std::chrono::high_resolution_clock::now();
        local_stats.topo_ms += std::chrono::duration<double, std::milli>(tf1 - tf0).count();
        local_stats.active_tiles = g.num_tiles;
        local_stats.active_voxels = int(g.total_voxels());
        break;
      }
    }

    local_stats.gpu_used = false;
    local_stats.gpu_fallback = gpu_fb;
    if (gpu_fb) {
      local_stats.error_message =
          "Pyro switched to CPU: " +
          (gpu_error.empty()
               ? std::string("CUDA support disabled at build time")
               : gpu_error);
    }
    if (op != PyroGteOpType::StepSolver) {
      cpu_compute_stats(g, local_stats);
    }
    if (export_display && out_display_fields != nullptr) {
      gte_export_cpu_compact(s, g, export_fuel_vel, out_display_fields);
    }
  }

  const auto t1 = std::chrono::high_resolution_clock::now();
  local_stats.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  if (r_stats != nullptr) {
    *r_stats = local_stats;
  }
  return true;
}

bool pyro_gte_export_display(const uint64_t session_key,
                             const PyroCompactVolumeDesc &desc,
                             PyroCompactFieldsHost &out_display_fields,
                             const bool export_fuel_vel,
                             const bool use_gpu)
{
  PyroGteOpParams dummy{};
  return pyro_gte_execute_op(session_key,
                              PyroGteOpType::EnsureInit,
                              dummy,
                              desc,
                              nullptr,
                              &out_display_fields,
                              true,
                              export_fuel_vel,
                              use_gpu,
                              nullptr);
}

bool pyro_visit_bricks(const uint64_t id,
                       void *stream,
                       const PyroBrickConsumer consume,
                       void *user)
{
  return pyro_cuda_visit_bricks(id, stream, consume, user);
}

}  // namespace blender::geometry
