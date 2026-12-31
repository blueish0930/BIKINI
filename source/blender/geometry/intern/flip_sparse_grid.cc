/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Block-sparse 8x8x8 MAC tile grid (`FlipSparseMacGrid`), O(1) 27-neighbor LUT,
 * OpenVDB leaf bridge, CSR particle grid binning, and uniform spatial hashing.
 */

#include "flip_sparse_grid.hh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_set>

#include "BLI_index_range.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "BKE_volume.hh"
#include "BKE_volume_grid.hh"
#include "BKE_volume_openvdb.hh"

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

static void parallel_prefix_sum_counts(const Span<int32_t> counts,
                                       const MutableSpan<int32_t> offsets)
{
  const int64_t n = counts.size();
  BLI_assert(offsets.size() == n + 1);
  if (n == 0) {
    offsets[0] = 0;
    return;
  }
  constexpr int64_t chunk_size = 16384;
  const int64_t chunk_count = (n + chunk_size - 1) / chunk_size;
  Array<int32_t> chunk_sums(chunk_count);

  threading::parallel_for(IndexRange(chunk_count), 1, [&](const IndexRange range) {
    for (const int64_t c : range) {
      const int64_t start = c * chunk_size;
      const int64_t end = std::min(start + chunk_size, n);
      int32_t sum = 0;
      for (int64_t i = start; i < end; ++i) {
        sum += counts[i];
      }
      chunk_sums[c] = sum;
    }
  });

  int32_t running_total = 0;
  for (const int64_t c : IndexRange(chunk_count)) {
    const int32_t s = chunk_sums[c];
    chunk_sums[c] = running_total;
    running_total += s;
  }

  threading::parallel_for(IndexRange(chunk_count), 1, [&](const IndexRange range) {
    for (const int64_t c : range) {
      int32_t running = chunk_sums[c];
      const int64_t start = c * chunk_size;
      const int64_t end = std::min(start + chunk_size, n);
      for (int64_t i = start; i < end; ++i) {
        offsets[i] = running;
        running += counts[i];
      }
    }
  });
  offsets[n] = running_total;
}

static int find_tile_in_table(const uint32_t hash_mask,
                              const Span<uint64_t> hash_keys,
                              const Span<int32_t> hash_tile_ids,
                              const uint64_t key)
{
  if (hash_keys.is_empty()) {
    return -1;
  }
  uint32_t slot = uint32_t(flip_hash_tile_key(key)) & hash_mask;
  for (uint32_t probe = 0; probe <= hash_mask; ++probe) {
    const uint64_t k = hash_keys[slot];
    if (k == key) {
      return hash_tile_ids[slot];
    }
    if (k == FLIP_EMPTY_TILE_KEY) {
      return -1;
    }
    slot = (slot + 1u) & hash_mask;
  }
  return -1;
}

static float box_signed_distance(const float3 &p, const float3 &bmin, const float3 &bmax)
{
  const float3 center = 0.5f * (bmin + bmax);
  const float3 half = 0.5f * (bmax - bmin);
  const float3 q = math::abs(p - center) - half;
  const float3 q_pos = math::max(q, float3(0.0f));
  const float outside = math::length(q_pos);
  const float inside = std::min(std::max(q.x, std::max(q.y, q.z)), 0.0f);
  return outside + inside;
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
          new_data.data() + dst_off, old_data.data() + src_off, sizeof(T) * FLIP_TILE_VOXELS);
    }
  });
}

#ifdef WITH_OPENVDB
static openvdb::math::Transform::Ptr make_flip_vdb_transform(const FlipSparseMacGrid &grid)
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
                                       const FlipSparseMacGrid &grid)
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
  const openvdb::Vec3d w1 = vdb_xform.indexToWorld(openvdb::Vec3d(1.0, 0.0, 0.0));
  const openvdb::Vec3d w2 = vdb_xform.indexToWorld(openvdb::Vec3d(0.0, 1.0, 0.0));
  const openvdb::Vec3d w3 = vdb_xform.indexToWorld(openvdb::Vec3d(0.0, 0.0, 1.0));
  const double tol = 1.0e-4 * double(grid.dx);
  const openvdb::Vec3d expected_w0(double(grid.origin.x) + 0.5 * double(grid.dx),
                                   double(grid.origin.y) + 0.5 * double(grid.dx),
                                   double(grid.origin.z) + 0.5 * double(grid.dx));
  if ((w0 - expected_w0).length() > tol) {
    return false;
  }
  if ((w1 - w0 - openvdb::Vec3d(double(grid.dx), 0.0, 0.0)).length() > tol ||
      (w2 - w0 - openvdb::Vec3d(0.0, double(grid.dx), 0.0)).length() > tol ||
      (w3 - w0 - openvdb::Vec3d(0.0, 0.0, double(grid.dx))).length() > tol)
  {
    return false;
  }
  return true;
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
#endif

}  // namespace

/* -------------------------------------------------------------------- */
/** \name FlipSparseMacGrid Implementation
 * \{ */

void FlipSparseMacGrid::configure_transform(const float voxel_size,
                                            const float3 &bounds_min,
                                            const float3 &bounds_max,
                                            const uint8_t closed_mask,
                                            const bool implicit_box)
{
  this->dx = std::max(voxel_size, 1.0e-5f);
  this->inv_dx = 1.0f / this->dx;
  this->domain_min = bounds_min;
  this->domain_max = math::max(bounds_max, bounds_min + float3(this->dx));
  this->origin = this->domain_min;
  this->domain_min_cell = int3(0, 0, 0);
  const float3 extent = this->domain_max - this->domain_min;
  if (implicit_box) {
    /* Snap implicit box domain_max_cell and domain_max to exact integer cell multiples inside
     * the requested bounds so non-integer extent/dx never creates a partial-cell p=0 vacuum
     * behind closed +X/+Y/+Z walls where particles get sucked in and clumped. */
    this->domain_max_cell = int3(
        std::max(1, int(std::floor(extent.x * this->inv_dx + 1.0e-4f))),
        std::max(1, int(std::floor(extent.y * this->inv_dx + 1.0e-4f))),
        std::max(1, int(std::floor(extent.z * this->inv_dx + 1.0e-4f))));
    this->domain_max = this->domain_min + float3(this->domain_max_cell) * this->dx;
  }
  else {
    this->domain_max_cell = int3(
        std::max(1, int(std::ceil(extent.x * this->inv_dx - 1.0e-5f))),
        std::max(1, int(std::ceil(extent.y * this->inv_dx - 1.0e-5f))),
        std::max(1, int(std::ceil(extent.z * this->inv_dx - 1.0e-5f))));
  }
  this->closed_bounds_mask = closed_mask;
  this->implicit_box_domain = implicit_box;
}

void FlipSparseMacGrid::activate_tiles(const Span<int3> seed_tiles,
                                       const int dilation_tiles,
                                       const bool allocate_boundary_channels,
                                       const bool allocate_force_channel,
                                       const float default_density,
                                       const float default_viscosity,
                                       const float sdf_background)
{
  const int dil = std::clamp(dilation_tiles, 0, 4);
  const bool clamp_box = this->implicit_box_domain;
  const uint8_t mask = this->closed_bounds_mask;
  const int min_tx = (clamp_box && (mask & FLIP_BOUND_X_NEG)) ?
                         flip_floor_div8(this->domain_min_cell.x - 1) :
                         std::numeric_limits<int>::min();
  const int min_ty = (clamp_box && (mask & FLIP_BOUND_Y_NEG)) ?
                         flip_floor_div8(this->domain_min_cell.y - 1) :
                         std::numeric_limits<int>::min();
  const int min_tz = (clamp_box && (mask & FLIP_BOUND_Z_NEG)) ?
                         flip_floor_div8(this->domain_min_cell.z - 1) :
                         std::numeric_limits<int>::min();
  const int max_tx = (clamp_box && (mask & FLIP_BOUND_X_POS)) ?
                         flip_floor_div8(this->domain_max_cell.x) :
                         std::numeric_limits<int>::max();
  const int max_ty = (clamp_box && (mask & FLIP_BOUND_Y_POS)) ?
                         flip_floor_div8(this->domain_max_cell.y) :
                         std::numeric_limits<int>::max();
  const int max_tz = (clamp_box && (mask & FLIP_BOUND_Z_POS)) ?
                         flip_floor_div8(this->domain_max_cell.z) :
                         std::numeric_limits<int>::max();

  /* Deduplicate and dilate seed tile coordinates deterministically, clamping closed walls to at
   * most a 1-cell boundary halo while preserving open boundaries. */
  std::unordered_set<uint64_t> unique_keys;
  unique_keys.reserve(size_t(seed_tiles.size()) * size_t((2 * dil + 1) * (2 * dil + 1)) + 64);

  for (const int3 &tc : seed_tiles) {
    for (int dz = -dil; dz <= dil; ++dz) {
      const int nz = tc.z + dz;
      if (nz < min_tz || nz > max_tz) {
        continue;
      }
      for (int dy = -dil; dy <= dil; ++dy) {
        const int ny = tc.y + dy;
        if (ny < min_ty || ny > max_ty) {
          continue;
        }
        for (int dx_t = -dil; dx_t <= dil; ++dx_t) {
          const int nx = tc.x + dx_t;
          if (nx < min_tx || nx > max_tx) {
            continue;
          }
          unique_keys.insert(flip_pack_tile_key(nx, ny, nz));
        }
      }
    }
  }

  this->tile_keys.clear();
  this->tile_keys.reserve(int64_t(unique_keys.size()));
  for (const uint64_t k : unique_keys) {
    this->tile_keys.append(k);
  }
  /* Sort keys for 100% deterministic tile ordering across runs and CPU/GPU parity. */
  std::sort(this->tile_keys.begin(), this->tile_keys.end());

  this->num_tiles = int(this->tile_keys.size());
  this->tile_coords.resize(this->num_tiles);
  for (int t = 0; t < this->num_tiles; ++t) {
    this->tile_coords[t] = flip_unpack_tile_key(this->tile_keys[t]);
  }

  /* Build power-of-two open-addressing tile hash table (~25% load factor). */
  if (this->num_tiles > 0) {
    const uint32_t table_cap = next_power_of_two_u32(std::max<uint32_t>(16u, uint32_t(this->num_tiles) * 4u));
    this->hash_mask = table_cap - 1u;
    this->hash_keys.reinitialize(table_cap);
    this->hash_tile_ids.reinitialize(table_cap);
    this->hash_keys.fill(FLIP_EMPTY_TILE_KEY);
    this->hash_tile_ids.fill(-1);

    for (int t = 0; t < this->num_tiles; ++t) {
      const uint64_t key = this->tile_keys[t];
      uint32_t slot = uint32_t(flip_hash_tile_key(key)) & this->hash_mask;
      while (this->hash_keys[slot] != FLIP_EMPTY_TILE_KEY) {
        slot = (slot + 1u) & this->hash_mask;
      }
      this->hash_keys[slot] = key;
      this->hash_tile_ids[slot] = t;
    }

    /* Build O(1) 27-neighbor tile lookup table in parallel. */
    this->tile_neighbors.reinitialize(int64_t(this->num_tiles) * FLIP_NBR_COUNT);
    threading::parallel_for(IndexRange(this->num_tiles), 32, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int3 tc = this->tile_coords[t];
        int32_t *nbrs = this->tile_neighbors.data() + t * FLIP_NBR_COUNT;
        for (int dtz = -1; dtz <= 1; ++dtz) {
          for (int dty = -1; dty <= 1; ++dty) {
            for (int dtx = -1; dtx <= 1; ++dtx) {
              const int idx = flip_nbr27_index(dtx, dty, dtz);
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

  /* Allocate and initialize staggered MAC channels. */
  for (int axis = 0; axis < 3; ++axis) {
    this->vel[axis].reinitialize(n_vox);
    this->vel_old[axis].reinitialize(n_vox);
    this->vel_temp[axis].reinitialize(n_vox);
    this->p2g_weight[axis].reinitialize(n_vox);
    this->open_weight[axis].reinitialize(n_vox);
    this->surface_weight[axis].reinitialize(n_vox);
    this->solid_vel[axis].reinitialize(n_vox);
    this->face_valid[axis].reinitialize(n_vox);

    this->vel[axis].fill(0.0f);
    this->vel_old[axis].fill(0.0f);
    this->vel_temp[axis].fill(0.0f);
    this->p2g_weight[axis].fill(0.0f);
    this->open_weight[axis].fill(1.0f);
    this->surface_weight[axis].fill(0.0f);
    this->solid_vel[axis].fill(0.0f);
    this->face_valid[axis].fill(0);
  }

  /* Allocate and initialize core cell-centered SDF and physical fields. */
  this->phi_surface.reinitialize(n_vox);
  this->phi_nb_particles.reinitialize(n_vox);
  this->phi_solid.reinitialize(n_vox);
  this->solid_vel_cell.reinitialize(n_vox);

  this->phi_surface.fill(sdf_background);
  this->phi_nb_particles.fill(sdf_background);
  this->phi_solid.fill(sdf_background);
  this->solid_vel_cell.fill(float3(0.0f));

  if (!this->implicit_box_domain) {
    this->phi_domain.reinitialize(n_vox);
    this->phi_domain.fill(sdf_background);
  }
  else {
    this->phi_domain = {};
  }

  /* Optional boundary volume channels. */
  this->has_boundary_volumes = allocate_boundary_channels;
  if (allocate_boundary_channels) {
    this->phi_source.reinitialize(n_vox);
    this->phi_sink.reinitialize(n_vox);
    this->phi_velsurface.reinitialize(n_vox);
    this->phi_guidingsurface.reinitialize(n_vox);
    this->phi_pressuresurface.reinitialize(n_vox);
    this->boundary_vel_cell.reinitialize(n_vox);
    this->boundary_pressure_cell.reinitialize(n_vox);

    this->phi_source.fill(sdf_background);
    this->phi_sink.fill(sdf_background);
    this->phi_velsurface.fill(sdf_background);
    this->phi_guidingsurface.fill(sdf_background);
    this->phi_pressuresurface.fill(sdf_background);
    this->boundary_vel_cell.fill(float3(0.0f));
    this->boundary_pressure_cell.fill(0.0f);
  }
  else {
    this->phi_source = {};
    this->phi_sink = {};
    this->phi_velsurface = {};
    this->phi_guidingsurface = {};
    this->phi_pressuresurface = {};
    this->boundary_vel_cell = {};
    this->boundary_pressure_cell = {};
  }

  /* Optional external force channel. */
  this->has_force_volume = allocate_force_channel;
  if (allocate_force_channel) {
    this->force_cell.reinitialize(n_vox);
    this->force_cell.fill(float3(0.0f));
  }
  else {
    this->force_cell = {};
  }

  /* Pressure, viscosity, density, divergence & solver indexing. */
  this->pressure.reinitialize(n_vox);
  this->visc_pressure.reinitialize(n_vox);
  this->surface_pressure.reinitialize(n_vox);
  this->density.reinitialize(n_vox);
  this->viscosity.reinitialize(n_vox);
  this->goal_divergence.reinitialize(n_vox);
  this->particle_count_cell.reinitialize(n_vox);
  this->dof_index.reinitialize(n_vox);

  this->pressure.fill(0.0f);
  this->visc_pressure.fill(0.0f);
  this->surface_pressure.fill(0.0f);
  this->density.fill(default_density);
  this->viscosity.fill(default_viscosity);
  this->goal_divergence.fill(0.0f);
  this->particle_count_cell.fill(0);
  this->dof_index.fill(-1);

  /* Resize any registered paired custom channels. */
  for (FlipGridScalarChannel &ch : this->paired_scalars) {
    ch.data.reinitialize(n_vox);
    ch.temp.reinitialize(n_vox);
    ch.weight.reinitialize(n_vox);
    ch.data.fill(ch.background);
    ch.temp.fill(ch.background);
    ch.weight.fill(0.0f);
  }
  for (FlipGridVec3Channel &ch : this->paired_vec3s) {
    ch.data.reinitialize(n_vox);
    ch.temp.reinitialize(n_vox);
    ch.weight.reinitialize(n_vox);
    ch.data.fill(ch.background);
    ch.temp.fill(ch.background);
    ch.weight.fill(0.0f);
  }
}

void FlipSparseMacGrid::rebuild_preserving_fields(const Span<int3> seed_tiles,
                                                  const int dilation_tiles,
                                                  const bool allocate_boundary_channels,
                                                  const bool allocate_force_channel,
                                                  const float default_density,
                                                  const float default_viscosity,
                                                  const float sdf_background)
{
  if (this->num_tiles == 0) {
    this->activate_tiles(seed_tiles,
                         dilation_tiles,
                         allocate_boundary_channels,
                         allocate_force_channel,
                         default_density,
                         default_viscosity,
                         sdf_background);
    return;
  }

  /* Move old hash table and preserved fields aside. */
  const uint32_t old_hash_mask = this->hash_mask;
  Array<uint64_t> old_hash_keys = std::move(this->hash_keys);
  Array<int32_t> old_hash_tile_ids = std::move(this->hash_tile_ids);

  std::array<Array<float>, 3> old_vel;
  for (int a = 0; a < 3; ++a) {
    old_vel[a] = std::move(this->vel[a]);
  }
  Array<float> old_phi_surface = std::move(this->phi_surface);
  Array<float> old_pressure = std::move(this->pressure);
  Array<float> old_visc_pressure = std::move(this->visc_pressure);
  Array<float> old_density = std::move(this->density);
  Array<float> old_viscosity = std::move(this->viscosity);
  Array<float> old_phi_domain = std::move(this->phi_domain);

  Vector<Array<float>> old_paired_scalars;
  old_paired_scalars.reserve(this->paired_scalars.size());
  for (FlipGridScalarChannel &ch : this->paired_scalars) {
    old_paired_scalars.append(std::move(ch.data));
  }
  Vector<Array<float3>> old_paired_vec3s;
  old_paired_vec3s.reserve(this->paired_vec3s.size());
  for (FlipGridVec3Channel &ch : this->paired_vec3s) {
    old_paired_vec3s.append(std::move(ch.data));
  }

  this->activate_tiles(seed_tiles,
                       dilation_tiles,
                       allocate_boundary_channels,
                       allocate_force_channel,
                       default_density,
                       default_viscosity,
                       sdf_background);

  if (this->num_tiles == 0) {
    return;
  }

  /* Build mapping from new tile_id -> old tile_id (-1 if newly activated). */
  Array<int32_t> new_to_old(this->num_tiles, -1);
  threading::parallel_for(IndexRange(this->num_tiles), 64, [&](const IndexRange range) {
    for (const int64_t t : range) {
      new_to_old[t] = find_tile_in_table(
          old_hash_mask, old_hash_keys, old_hash_tile_ids, this->tile_keys[t]);
    }
  });

  for (int a = 0; a < 3; ++a) {
    copy_preserved_tiles<float>(old_vel[a], this->vel[a], new_to_old);
  }
  copy_preserved_tiles<float>(old_phi_surface, this->phi_surface, new_to_old);
  copy_preserved_tiles<float>(old_pressure, this->pressure, new_to_old);
  copy_preserved_tiles<float>(old_visc_pressure, this->visc_pressure, new_to_old);
  copy_preserved_tiles<float>(old_density, this->density, new_to_old);
  copy_preserved_tiles<float>(old_viscosity, this->viscosity, new_to_old);
  if (!this->implicit_box_domain && !old_phi_domain.is_empty()) {
    copy_preserved_tiles<float>(old_phi_domain, this->phi_domain, new_to_old);
  }

  for (int64_t c = 0; c < this->paired_scalars.size(); ++c) {
    copy_preserved_tiles<float>(old_paired_scalars[c], this->paired_scalars[c].data, new_to_old);
  }
  for (int64_t c = 0; c < this->paired_vec3s.size(); ++c) {
    copy_preserved_tiles<float3>(old_paired_vec3s[c], this->paired_vec3s[c].data, new_to_old);
  }
}

float FlipSparseMacGrid::sample_mac_axis(const int axis,
                                         const float3 &world_pos,
                                         const Span<float> axis_field) const
{
  if (this->num_tiles == 0 || axis_field.is_empty()) {
    return 0.0f;
  }
  const float3 idx = this->world_to_index(world_pos);
  const float fx = idx.x - ((axis == 0) ? 0.0f : 0.5f);
  const float fy = idx.y - ((axis == 1) ? 0.0f : 0.5f);
  const float fz = idx.z - ((axis == 2) ? 0.0f : 0.5f);

  const int i0 = int(std::floor(fx));
  const int j0 = int(std::floor(fy));
  const int k0 = int(std::floor(fz));
  const float tx = fx - float(i0);
  const float ty = fy - float(j0);
  const float tz = fz - float(k0);

  const float wx[2] = {1.0f - tx, tx};
  const float wy[2] = {1.0f - ty, ty};
  const float wz[2] = {1.0f - tz, tz};

  /* Fast path when base voxel exists: use O(1) neighbor_voxel without hashing. */
  const int base_vox = this->find_voxel(i0, j0, k0);
  float sum = 0.0f;
  float w_sum = 0.0f;

  if (base_vox >= 0) {
    const int base_tid = base_vox >> 9;
    const int base_loc = base_vox & 511;
    for (int dk = 0; dk <= 1; ++dk) {
      for (int dj = 0; dj <= 1; ++dj) {
        for (int di = 0; di <= 1; ++di) {
          const int v = (di == 0 && dj == 0 && dk == 0) ?
                            base_vox :
                            this->neighbor_voxel(base_tid, base_loc, di, dj, dk);
          if (v >= 0) {
            const float w = wx[di] * wy[dj] * wz[dk];
            sum += w * axis_field[v];
            w_sum += w;
          }
        }
      }
    }
  }
  else {
    for (int dk = 0; dk <= 1; ++dk) {
      for (int dj = 0; dj <= 1; ++dj) {
        for (int di = 0; di <= 1; ++di) {
          const int v = this->find_voxel(i0 + di, j0 + dj, k0 + dk);
          if (v >= 0) {
            const float w = wx[di] * wy[dj] * wz[dk];
            sum += w * axis_field[v];
            w_sum += w;
          }
        }
      }
    }
  }
  return (w_sum > 1.0e-7f) ? (sum / w_sum) : 0.0f;
}

float3 FlipSparseMacGrid::sample_mac_velocity(const float3 &world_pos) const
{
  return float3(this->sample_mac_axis(0, world_pos, this->vel[0]),
                this->sample_mac_axis(1, world_pos, this->vel[1]),
                this->sample_mac_axis(2, world_pos, this->vel[2]));
}

float3 FlipSparseMacGrid::sample_mac_old_velocity(const float3 &world_pos) const
{
  return float3(this->sample_mac_axis(0, world_pos, this->vel_old[0]),
                this->sample_mac_axis(1, world_pos, this->vel_old[1]),
                this->sample_mac_axis(2, world_pos, this->vel_old[2]));
}

float FlipSparseMacGrid::sample_cell_scalar(const Span<float> field,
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

  const int base_vox = this->find_voxel(i0, j0, k0);
  float sum = 0.0f;
  if (base_vox >= 0) {
    const int base_tid = base_vox >> 9;
    const int base_loc = base_vox & 511;
    for (int dk = 0; dk <= 1; ++dk) {
      for (int dj = 0; dj <= 1; ++dj) {
        for (int di = 0; di <= 1; ++di) {
          const int v = (di == 0 && dj == 0 && dk == 0) ?
                            base_vox :
                            this->neighbor_voxel(base_tid, base_loc, di, dj, dk);
          const float val = (v >= 0) ? field[v] : background;
          sum += (wx[di] * wy[dj] * wz[dk]) * val;
        }
      }
    }
  }
  else {
    for (int dk = 0; dk <= 1; ++dk) {
      for (int dj = 0; dj <= 1; ++dj) {
        for (int di = 0; di <= 1; ++di) {
          const int v = this->find_voxel(i0 + di, j0 + dj, k0 + dk);
          const float val = (v >= 0) ? field[v] : background;
          sum += (wx[di] * wy[dj] * wz[dk]) * val;
        }
      }
    }
  }
  return sum;
}

float3 FlipSparseMacGrid::sample_cell_vec3(const Span<float3> field,
                                           const float3 &world_pos,
                                           const float3 &background) const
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

  const int base_vox = this->find_voxel(i0, j0, k0);
  float3 sum(0.0f);
  if (base_vox >= 0) {
    const int base_tid = base_vox >> 9;
    const int base_loc = base_vox & 511;
    for (int dk = 0; dk <= 1; ++dk) {
      for (int dj = 0; dj <= 1; ++dj) {
        for (int di = 0; di <= 1; ++di) {
          const int v = (di == 0 && dj == 0 && dk == 0) ?
                            base_vox :
                            this->neighbor_voxel(base_tid, base_loc, di, dj, dk);
          const float3 val = (v >= 0) ? field[v] : background;
          sum += (wx[di] * wy[dj] * wz[dk]) * val;
        }
      }
    }
  }
  else {
    for (int dk = 0; dk <= 1; ++dk) {
      for (int dj = 0; dj <= 1; ++dj) {
        for (int di = 0; di <= 1; ++di) {
          const int v = this->find_voxel(i0 + di, j0 + dj, k0 + dk);
          const float3 val = (v >= 0) ? field[v] : background;
          sum += (wx[di] * wy[dj] * wz[dk]) * val;
        }
      }
    }
  }
  return sum;
}

float3 FlipSparseMacGrid::sample_cell_gradient(const Span<float> field,
                                               const float3 &world_pos,
                                               const float background) const
{
  const float eps = 0.5f * this->dx;
  const float inv_2eps = this->inv_dx;
  const float gx = (this->sample_cell_scalar(field, world_pos + float3(eps, 0.0f, 0.0f), background) -
                    this->sample_cell_scalar(field, world_pos - float3(eps, 0.0f, 0.0f), background)) *
                   inv_2eps;
  const float gy = (this->sample_cell_scalar(field, world_pos + float3(0.0f, eps, 0.0f), background) -
                    this->sample_cell_scalar(field, world_pos - float3(0.0f, eps, 0.0f), background)) *
                   inv_2eps;
  const float gz = (this->sample_cell_scalar(field, world_pos + float3(0.0f, 0.0f, eps), background) -
                    this->sample_cell_scalar(field, world_pos - float3(0.0f, 0.0f, eps), background)) *
                   inv_2eps;
  return float3(gx, gy, gz);
}

float FlipSparseMacGrid::domain_sdf_at_cell(const int tile_id, const int local_idx) const
{
  if (!this->implicit_box_domain && !this->phi_domain.is_empty()) {
    return this->phi_domain[(tile_id << 9) | local_idx];
  }
  const float3 snapped_min = this->origin + float3(this->domain_min_cell) * this->dx;
  const float3 snapped_max = this->origin + float3(this->domain_max_cell) * this->dx;
  const float3 p = this->cell_center_world(tile_id, local_idx);
  return box_signed_distance(p, snapped_min, snapped_max);
}

float FlipSparseMacGrid::domain_sdf_at_world(const float3 &world_pos) const
{
  const float box_sdf = box_signed_distance(world_pos, this->domain_min, this->domain_max);
  if (!this->implicit_box_domain && !this->phi_domain.is_empty()) {
    return this->sample_cell_scalar(this->phi_domain, world_pos, box_sdf);
  }
  return box_sdf;
}

void FlipSparseMacGrid::gather_active_vdb_tiles(const Volume *volume,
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

  auto gather_from_typed = [&](const auto &typed_grid) {
    const bool direct_match = vdb_transform_matches_grid(xform, *this);
    const bool clip_to_box_domain = this->implicit_box_domain &&
                                    (grid_name != flip_names::grid_collision);
    const uint8_t mask = this->closed_bounds_mask;
    const int dom_tx0 = (mask & FLIP_BOUND_X_NEG) ? flip_floor_div8(this->domain_min_cell.x) :
                                                    std::numeric_limits<int>::min();
    const int dom_ty0 = (mask & FLIP_BOUND_Y_NEG) ? flip_floor_div8(this->domain_min_cell.y) :
                                                    std::numeric_limits<int>::min();
    const int dom_tz0 = (mask & FLIP_BOUND_Z_NEG) ? flip_floor_div8(this->domain_min_cell.z) :
                                                    std::numeric_limits<int>::min();
    const int dom_tx1 = (mask & FLIP_BOUND_X_POS) ? flip_floor_div8(this->domain_max_cell.x - 1) :
                                                    std::numeric_limits<int>::max();
    const int dom_ty1 = (mask & FLIP_BOUND_Y_POS) ? flip_floor_div8(this->domain_max_cell.y - 1) :
                                                    std::numeric_limits<int>::max();
    const int dom_tz1 = (mask & FLIP_BOUND_Z_POS) ? flip_floor_div8(this->domain_max_cell.z - 1) :
                                                    std::numeric_limits<int>::max();
    auto append_tile_filtered = [&](const int tx, const int ty, const int tz) {
      if (clip_to_box_domain &&
          (tx < dom_tx0 || tx > dom_tx1 || ty < dom_ty0 || ty > dom_ty1 || tz < dom_tz0 ||
           tz > dom_tz1))
      {
        return;
      }
      r_tiles.append(int3(tx, ty, tz));
    };

    const auto &tree = typed_grid.tree();
    if (direct_match) {
      for (auto leaf_iter = tree.cbeginLeaf(); leaf_iter; ++leaf_iter) {
        const openvdb::Coord orig = leaf_iter->origin();
        append_tile_filtered(flip_floor_div8(orig.x()),
                             flip_floor_div8(orig.y()),
                             flip_floor_div8(orig.z()));
      }
      /* Also cover any active tile values at internal/root levels, plus inactive negative interior
       * constant tiles created by `openvdb::tools::pruneLevelSet` so deep Narrow-Band regions are
       * never dropped. */
      for (auto val_iter = tree.cbeginValueAll(); val_iter; ++val_iter) {
        if (!val_iter.isTileValue()) {
          continue;
        }
        bool keep_tile = val_iter.isValueOn();
        if constexpr (std::is_same_v<std::decay_t<decltype(typed_grid)>, openvdb::FloatGrid>) {
          if (!keep_tile && typed_grid.getGridClass() == openvdb::GRID_LEVEL_SET &&
              val_iter.getValue() < 0.0f)
          {
            keep_tile = true;
          }
        }
        if (!keep_tile) {
          continue;
        }
        const openvdb::CoordBBox bbox = val_iter.getBoundingBox();
        int tx0 = flip_floor_div8(bbox.min().x());
        int ty0 = flip_floor_div8(bbox.min().y());
        int tz0 = flip_floor_div8(bbox.min().z());
        int tx1 = flip_floor_div8(bbox.max().x());
        int ty1 = flip_floor_div8(bbox.max().y());
        int tz1 = flip_floor_div8(bbox.max().z());
        if (clip_to_box_domain) {
          tx0 = std::max(tx0, dom_tx0);
          ty0 = std::max(ty0, dom_ty0);
          tz0 = std::max(tz0, dom_tz0);
          tx1 = std::min(tx1, dom_tx1);
          ty1 = std::min(ty1, dom_ty1);
          tz1 = std::min(tz1, dom_tz1);
        }
        for (int tz = tz0; tz <= tz1; ++tz) {
          for (int ty = ty0; ty <= ty1; ++ty) {
            for (int tx = tx0; tx <= tx1; ++tx) {
              r_tiles.append(int3(tx, ty, tz));
            }
          }
        }
      }
    }
    else {
      for (auto leaf_iter = tree.cbeginLeaf(); leaf_iter; ++leaf_iter) {
        const openvdb::CoordBBox lb = leaf_iter->getNodeBoundingBox();
        float3 wmin(std::numeric_limits<float>::max());
        float3 wmax(-std::numeric_limits<float>::max());
        for (int cz = 0; cz <= 1; ++cz) {
          for (int cy = 0; cy <= 1; ++cy) {
            for (int cx = 0; cx <= 1; ++cx) {
              const openvdb::Vec3d idx_pt(cx ? double(lb.max().x()) + 0.5 : double(lb.min().x()) - 0.5,
                                          cy ? double(lb.max().y()) + 0.5 : double(lb.min().y()) - 0.5,
                                          cz ? double(lb.max().z()) + 0.5 : double(lb.min().z()) - 0.5);
              const openvdb::Vec3d wp = xform.indexToWorld(idx_pt);
              const float3 fp(float(wp.x()), float(wp.y()), float(wp.z()));
              wmin = math::min(wmin, fp);
              wmax = math::max(wmax, fp);
            }
          }
        }
        const float3 idx_min = this->world_to_index(wmin);
        const float3 idx_max = this->world_to_index(wmax);
        int tx0 = flip_floor_div8(int(std::floor(idx_min.x)));
        int ty0 = flip_floor_div8(int(std::floor(idx_min.y)));
        int tz0 = flip_floor_div8(int(std::floor(idx_min.z)));
        int tx1 = flip_floor_div8(int(std::floor(idx_max.x)));
        int ty1 = flip_floor_div8(int(std::floor(idx_max.y)));
        int tz1 = flip_floor_div8(int(std::floor(idx_max.z)));
        if (clip_to_box_domain) {
          tx0 = std::max(tx0, dom_tx0);
          ty0 = std::max(ty0, dom_ty0);
          tz0 = std::max(tz0, dom_tz0);
          tx1 = std::min(tx1, dom_tx1);
          ty1 = std::min(ty1, dom_ty1);
          tz1 = std::min(tz1, dom_tz1);
        }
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
    gather_from_typed(static_cast<const openvdb::FloatGrid &>(base));
  }
  else if (base.isType<openvdb::Vec3SGrid>()) {
    gather_from_typed(static_cast<const openvdb::Vec3SGrid &>(base));
  }
#else
  UNUSED_VARS(volume, grid_name, r_tiles);
#endif
}

bool FlipSparseMacGrid::import_scalar_vdb(const Volume *volume,
                                          const StringRef grid_name,
                                          const MutableSpan<float> dst,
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
  const float bg_fallback = std::isfinite(background) ? background : vdb_grid.background();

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
        if (leaf != nullptr) {
          for (int lz = 0; lz < 8; ++lz) {
            for (int ly = 0; ly < 8; ++ly) {
              for (int lx = 0; lx < 8; ++lx) {
                const openvdb::Coord c(gx0 + lx, gy0 + ly, gz0 + lz);
                const float val = leaf->getValue(c);
                tile_dst[flip_local_linear_index(lx, ly, lz)] = std::isfinite(val) ? val :
                                                                                     bg_fallback;
              }
            }
          }
        }
        else {
          for (int lz = 0; lz < 8; ++lz) {
            for (int ly = 0; ly < 8; ++ly) {
              for (int lx = 0; lx < 8; ++lx) {
                const float val = accessor.getValue(openvdb::Coord(gx0 + lx, gy0 + ly, gz0 + lz));
                tile_dst[flip_local_linear_index(lx, ly, lz)] = std::isfinite(val) ? val :
                                                                                     bg_fallback;
              }
            }
          }
        }
      }
      else {
        for (int lz = 0; lz < 8; ++lz) {
          for (int ly = 0; ly < 8; ++ly) {
            for (int lx = 0; lx < 8; ++lx) {
              const float3 wp = this->cell_center_world(gx0 + lx, gy0 + ly, gz0 + lz);
              const float val = sampler.wsSample(openvdb::Vec3R(wp.x, wp.y, wp.z));
              tile_dst[flip_local_linear_index(lx, ly, lz)] = std::isfinite(val) ? val :
                                                                                   bg_fallback;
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

bool FlipSparseMacGrid::import_vec3_cell_vdb(const Volume *volume,
                                             const StringRef grid_name,
                                             const MutableSpan<float3> dst,
                                             const float3 &background) const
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
      float3 *tile_dst = dst.data() + (t << 9);

      if (direct_match && !is_staggered) {
        for (int lz = 0; lz < 8; ++lz) {
          for (int ly = 0; ly < 8; ++ly) {
            for (int lx = 0; lx < 8; ++lx) {
              const openvdb::Vec3s v = accessor.getValue(
                  openvdb::Coord(gx0 + lx, gy0 + ly, gz0 + lz));
              const float3 fv(v.x(), v.y(), v.z());
              tile_dst[flip_local_linear_index(lx, ly, lz)] =
                  (std::isfinite(fv.x) && std::isfinite(fv.y) && std::isfinite(fv.z)) ? fv :
                                                                                        background;
            }
          }
        }
      }
      else {
        for (int lz = 0; lz < 8; ++lz) {
          for (int ly = 0; ly < 8; ++ly) {
            for (int lx = 0; lx < 8; ++lx) {
              const float3 wp = this->cell_center_world(gx0 + lx, gy0 + ly, gz0 + lz);
              const openvdb::Vec3s v = is_staggered ?
                                           stag_sampler.wsSample(openvdb::Vec3R(wp.x, wp.y, wp.z)) :
                                           box_sampler.wsSample(openvdb::Vec3R(wp.x, wp.y, wp.z));
              const float3 fv(v.x(), v.y(), v.z());
              tile_dst[flip_local_linear_index(lx, ly, lz)] =
                  (std::isfinite(fv.x) && std::isfinite(fv.y) && std::isfinite(fv.z)) ? fv :
                                                                                        background;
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

bool FlipSparseMacGrid::import_mac_velocity_vdb(const Volume *volume, const StringRef grid_name)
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
              const int64_t idx = base_off | flip_local_linear_index(lx, ly, lz);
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
              const int local_idx = flip_local_linear_index(lx, ly, lz);
              const int64_t idx = base_off | local_idx;
              for (int axis = 0; axis < 3; ++axis) {
                const float3 wp = this->face_position_world(axis, int(t), local_idx);
                const openvdb::Vec3s v = is_staggered ?
                                             stag_sampler.wsSample(openvdb::Vec3R(wp.x, wp.y, wp.z)) :
                                             box_sampler.wsSample(openvdb::Vec3R(wp.x, wp.y, wp.z));
                const float comp = v[axis];
                this->vel[axis][idx] = std::isfinite(comp) ? comp : 0.0f;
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

void FlipSparseMacGrid::export_scalar_vdb(Volume &volume,
                                          const StringRef grid_name,
                                          const Span<float> src,
                                          const float background,
                                          const bool is_level_set) const
{
#ifdef WITH_OPENVDB
  openvdb::FloatGrid::Ptr vdb_grid = openvdb::FloatGrid::create(background);
  vdb_grid->setTransform(make_flip_vdb_transform(*this));
  vdb_grid->setGridClass(is_level_set ? openvdb::GRID_LEVEL_SET : openvdb::GRID_FOG_VOLUME);
  vdb_grid->setName(std::string(grid_name));

  if (this->num_tiles > 0 && src.size() == this->total_voxels()) {
    auto &tree = vdb_grid->tree();
    const float bg_eps = 1.0e-6f * std::max(1.0f, std::abs(background));
    for (int t = 0; t < this->num_tiles; ++t) {
      const float *tile_src = src.data() + (int64_t(t) << 9);
      bool has_non_bg = false;
      for (int v = 0; v < FLIP_TILE_VOXELS; ++v) {
        if (std::abs(tile_src[v] - background) > bg_eps) {
          has_non_bg = true;
          break;
        }
      }
      if (!has_non_bg) {
        continue;
      }
      const int3 tc = this->tile_coords[t];
      const openvdb::Coord leaf_origin(tc.x << 3, tc.y << 3, tc.z << 3);
      auto *leaf = tree.touchLeaf(leaf_origin);
      for (int lz = 0; lz < 8; ++lz) {
        for (int ly = 0; ly < 8; ++ly) {
          for (int lx = 0; lx < 8; ++lx) {
            const float val = tile_src[flip_local_linear_index(lx, ly, lz)];
            if (std::abs(val - background) > bg_eps) {
              leaf->setValueOn(openvdb::Coord(leaf_origin.x() + lx,
                                              leaf_origin.y() + ly,
                                              leaf_origin.z() + lz),
                               val);
            }
          }
        }
      }
    }
    if (is_level_set) {
      openvdb::tools::pruneLevelSet(tree);
    }
    else {
      openvdb::tools::prune(tree, bg_eps);
    }
  }

  replace_or_add_vdb_grid(volume, grid_name, std::move(vdb_grid));
#else
  UNUSED_VARS(volume, grid_name, src, background, is_level_set);
#endif
}

void FlipSparseMacGrid::export_vec3_cell_vdb(Volume &volume,
                                             const StringRef grid_name,
                                             const Span<float3> src,
                                             const float3 &background) const
{
#ifdef WITH_OPENVDB
  const openvdb::Vec3s bg_vdb(background.x, background.y, background.z);
  openvdb::Vec3SGrid::Ptr vdb_grid = openvdb::Vec3SGrid::create(bg_vdb);
  vdb_grid->setTransform(make_flip_vdb_transform(*this));
  vdb_grid->setGridClass(openvdb::GRID_UNKNOWN);
  vdb_grid->setName(std::string(grid_name));

  if (this->num_tiles > 0 && src.size() == this->total_voxels()) {
    auto &tree = vdb_grid->tree();
    const float bg_eps_sq = 1.0e-12f;
    for (int t = 0; t < this->num_tiles; ++t) {
      const float3 *tile_src = src.data() + (int64_t(t) << 9);
      bool has_non_bg = false;
      for (int v = 0; v < FLIP_TILE_VOXELS; ++v) {
        if (math::distance_squared(tile_src[v], background) > bg_eps_sq) {
          has_non_bg = true;
          break;
        }
      }
      if (!has_non_bg) {
        continue;
      }
      const int3 tc = this->tile_coords[t];
      const openvdb::Coord leaf_origin(tc.x << 3, tc.y << 3, tc.z << 3);
      auto *leaf = tree.touchLeaf(leaf_origin);
      for (int lz = 0; lz < 8; ++lz) {
        for (int ly = 0; ly < 8; ++ly) {
          for (int lx = 0; lx < 8; ++lx) {
            const float3 val = tile_src[flip_local_linear_index(lx, ly, lz)];
            if (math::distance_squared(val, background) > bg_eps_sq) {
              leaf->setValueOn(openvdb::Coord(leaf_origin.x() + lx,
                                              leaf_origin.y() + ly,
                                              leaf_origin.z() + lz),
                               openvdb::Vec3s(val.x, val.y, val.z));
            }
          }
        }
      }
    }
    openvdb::tools::prune(tree, openvdb::Vec3s(1.0e-6f));
  }

  replace_or_add_vdb_grid(volume, grid_name, std::move(vdb_grid));
#else
  UNUSED_VARS(volume, grid_name, src, background);
#endif
}

void FlipSparseMacGrid::export_mac_velocity_vdb(Volume &volume, const StringRef grid_name) const
{
#ifdef WITH_OPENVDB
  openvdb::Vec3SGrid::Ptr vdb_grid = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.0f));
  vdb_grid->setTransform(make_flip_vdb_transform(*this));
  vdb_grid->setGridClass(openvdb::GRID_STAGGERED);
  vdb_grid->setVectorType(openvdb::VEC_CONTRAVARIANT_RELATIVE);
  vdb_grid->setName(std::string(grid_name));

  if (this->num_tiles > 0) {
    auto &tree = vdb_grid->tree();
    const float eps = 1.0e-7f;
    for (int t = 0; t < this->num_tiles; ++t) {
      const int64_t base_off = int64_t(t) << 9;
      bool has_non_zero = false;
      for (int v = 0; v < FLIP_TILE_VOXELS; ++v) {
        const int64_t idx = base_off | v;
        if (std::abs(this->vel[0][idx]) > eps || std::abs(this->vel[1][idx]) > eps ||
            std::abs(this->vel[2][idx]) > eps)
        {
          has_non_zero = true;
          break;
        }
      }
      if (!has_non_zero) {
        continue;
      }
      const int3 tc = this->tile_coords[t];
      const openvdb::Coord leaf_origin(tc.x << 3, tc.y << 3, tc.z << 3);
      auto *leaf = tree.touchLeaf(leaf_origin);
      for (int lz = 0; lz < 8; ++lz) {
        for (int ly = 0; ly < 8; ++ly) {
          for (int lx = 0; lx < 8; ++lx) {
            const int64_t idx = base_off | flip_local_linear_index(lx, ly, lz);
            const float u = this->vel[0][idx];
            const float v = this->vel[1][idx];
            const float w = this->vel[2][idx];
            if (std::abs(u) > eps || std::abs(v) > eps || std::abs(w) > eps) {
              leaf->setValueOn(openvdb::Coord(leaf_origin.x() + lx,
                                              leaf_origin.y() + ly,
                                              leaf_origin.z() + lz),
                               openvdb::Vec3s(u, v, w));
            }
          }
        }
      }
    }
    openvdb::tools::prune(tree, openvdb::Vec3s(1.0e-6f));
  }

  replace_or_add_vdb_grid(volume, grid_name, std::move(vdb_grid));
#else
  UNUSED_VARS(volume, grid_name);
#endif
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name CSR Particle Grid Binning (`FlipParticleGridBins`)
 * \{ */

void FlipParticleGridBins::build(const FlipSparseMacGrid &grid, const Span<float3> positions)
{
  const int64_t n_vox = grid.total_voxels();
  const int64_t n_part = positions.size();

  this->cell_counts.reinitialize(n_vox);
  this->cell_offsets.reinitialize(n_vox + 1);
  this->particle_cell_ids.reinitialize(n_part);

  if (n_vox == 0) {
    this->cell_offsets[0] = 0;
    this->sorted_particles = {};
    this->particle_cell_ids.fill(-1);
    return;
  }

  this->cell_counts.fill(0);
  if (n_part == 0) {
    this->cell_offsets.fill(0);
    this->sorted_particles = {};
    return;
  }

  /* Pass 1: Parallel cell lookup + atomic cell histogram. */
  threading::parallel_for(IndexRange(n_part), 4096, [&](const IndexRange range) {
    for (const int64_t p : range) {
      const float3 idx = grid.world_to_index(positions[p]);
      const int ci = int(std::floor(idx.x));
      const int cj = int(std::floor(idx.y));
      const int ck = int(std::floor(idx.z));
      const int linear_vox = grid.find_voxel(ci, cj, ck);
      this->particle_cell_ids[p] = linear_vox;
      if (linear_vox >= 0) {
        std::atomic_ref<int32_t>(this->cell_counts[linear_vox])
            .fetch_add(1, std::memory_order_relaxed);
      }
    }
  });

  /* Pass 2: Parallel prefix sum into CSR offsets. */
  parallel_prefix_sum_counts(this->cell_counts, this->cell_offsets);
  const int32_t total_binned = this->cell_offsets[n_vox];
  this->sorted_particles.reinitialize(total_binned);

  if (total_binned == 0) {
    return;
  }

  /* Pass 3: Parallel scatter using atomic write cursors, then sort within each cell for
   * deterministic particle order across runs. */
  Array<int32_t> cursors(this->cell_offsets.as_span().slice(0, n_vox));
  threading::parallel_for(IndexRange(n_part), 4096, [&](const IndexRange range) {
    for (const int64_t p : range) {
      const int32_t v = this->particle_cell_ids[p];
      if (v >= 0) {
        const int32_t dst = std::atomic_ref<int32_t>(cursors[v])
                                .fetch_add(1, std::memory_order_relaxed);
        this->sorted_particles[dst] = int32_t(p);
      }
    }
  });

  threading::parallel_for(IndexRange(n_vox), 2048, [&](const IndexRange range) {
    for (const int64_t v : range) {
      const int32_t count = this->cell_counts[v];
      if (count > 1) {
        const int32_t start = this->cell_offsets[v];
        std::sort(this->sorted_particles.data() + start,
                  this->sorted_particles.data() + start + count);
      }
    }
  });
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Standalone Uniform Spatial Hash (`FlipUniformSpatialHash`)
 * \{ */

void FlipUniformSpatialHash::build(const Span<float3> positions, const float spacing)
{
  this->cell_size = std::max(spacing, 1.0e-5f);
  this->inv_cell_size = 1.0f / this->cell_size;

  const int64_t n_part = positions.size();
  if (n_part == 0) {
    this->table_mask = 0;
    this->bucket_offsets = {};
    this->sorted_particles = {};
    this->particle_keys = {};
    return;
  }

  const uint32_t table_size = next_power_of_two_u32(
      std::max<uint32_t>(64u, uint32_t(std::min<int64_t>(n_part * 2, int64_t(1u << 24)))));
  this->table_mask = table_size - 1u;

  Array<int32_t> counts(table_size, 0);
  this->bucket_offsets.reinitialize(int64_t(table_size) + 1);
  this->sorted_particles.reinitialize(n_part);
  this->particle_keys.reinitialize(n_part);

  threading::parallel_for(IndexRange(n_part), 4096, [&](const IndexRange range) {
    for (const int64_t p : range) {
      const float3 pos = positions[p];
      const int ix = int(std::floor(pos.x * this->inv_cell_size));
      const int iy = int(std::floor(pos.y * this->inv_cell_size));
      const int iz = int(std::floor(pos.z * this->inv_cell_size));
      const uint64_t key = flip_pack_tile_key(ix, iy, iz);
      this->particle_keys[p] = key;
      const uint32_t bucket = uint32_t(flip_hash_tile_key(key)) & this->table_mask;
      std::atomic_ref<int32_t>(counts[bucket]).fetch_add(1, std::memory_order_relaxed);
    }
  });

  parallel_prefix_sum_counts(counts, this->bucket_offsets);

  Array<int32_t> cursors(this->bucket_offsets.as_span().slice(0, table_size));
  threading::parallel_for(IndexRange(n_part), 4096, [&](const IndexRange range) {
    for (const int64_t p : range) {
      const uint32_t bucket = uint32_t(flip_hash_tile_key(this->particle_keys[p])) &
                              this->table_mask;
      const int32_t dst = std::atomic_ref<int32_t>(cursors[bucket])
                              .fetch_add(1, std::memory_order_relaxed);
      this->sorted_particles[dst] = int32_t(p);
    }
  });
}

/** \} */

}  // namespace blender::geometry
