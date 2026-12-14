/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Block-sparse 8x8x8 MAC tile grid (`PyroSparseMacGrid`) with O(1) 27-neighbor LUT,
 * dynamic sparse tile activation/pruning, OpenVDB 13.0 I/O, and compact AABB export.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "BLI_array.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

namespace blender {
struct Volume;
}  // namespace blender

namespace blender::geometry {

inline constexpr int PYRO_TILE_DIM = 8;
inline constexpr int PYRO_TILE_MASK = 7;
inline constexpr int PYRO_TILE_VOXELS = 512;
inline constexpr int PYRO_NBR_COUNT = 27;
inline constexpr uint64_t PYRO_EMPTY_TILE_KEY = 0ULL;

namespace pyro_names {
inline constexpr StringRefNull grid_density = "density";
inline constexpr StringRefNull grid_temperature = "temperature";
inline constexpr StringRefNull grid_fuel = "fuel";
inline constexpr StringRefNull grid_flame = "flame";
inline constexpr StringRefNull grid_vel = "vel";
inline constexpr StringRefNull grid_divergence = "divergence";
inline constexpr StringRefNull grid_pressure = "pressure";
}  // namespace pyro_names

inline int pyro_floor_div8(const int i)
{
  return i >> 3;
}

inline int pyro_mod8(const int i)
{
  return i & 7;
}

inline int pyro_local_idx(const int lx, const int ly, const int lz)
{
  return (lz << 6) | (ly << 3) | lx;
}

inline uint64_t pyro_pack_tile_key(const int tx, const int ty, const int tz)
{
  constexpr int64_t bias = 1 << 19;
  const uint64_t ux = uint64_t(int64_t(tx) + bias) & 0xFFFFFULL;
  const uint64_t uy = uint64_t(int64_t(ty) + bias) & 0xFFFFFULL;
  const uint64_t uz = uint64_t(int64_t(tz) + bias) & 0xFFFFFULL;
  return (1ULL << 63) | ux | (uy << 20) | (uz << 40);
}

inline int3 pyro_unpack_tile_key(const uint64_t key)
{
  constexpr int64_t bias = 1 << 19;
  const int tx = int(int64_t(key & 0xFFFFFULL) - bias);
  const int ty = int(int64_t((key >> 20) & 0xFFFFFULL) - bias);
  const int tz = int(int64_t((key >> 40) & 0xFFFFFULL) - bias);
  return int3(tx, ty, tz);
}

inline uint64_t pyro_hash_tile_key(uint64_t x)
{
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

inline int pyro_nbr27_index(const int dx, const int dy, const int dz)
{
  return (dz + 1) * 9 + (dy + 1) * 3 + (dx + 1);
}

struct PyroSparseMacGrid {
  float dx = 0.05f;
  float inv_dx = 20.0f;
  float3 origin = float3(0.0f);
  float3 domain_min = float3(-1.0f);
  float3 domain_max = float3(1.0f);
  int3 domain_min_cell = int3(0);
  int3 domain_max_cell = int3(0);
  uint8_t closed_bounds_mask = 0;
  bool clip_to_domain = true;

  int num_tiles = 0;
  Vector<uint64_t> tile_keys;
  Vector<int3> tile_coords;
  Array<int32_t> tile_neighbors;

  uint32_t hash_mask = 0;
  Array<uint64_t> hash_keys;
  Array<int32_t> hash_tile_ids;

  /* Active cell-centered scalar fields (length = num_tiles * 512). */
  Array<float> density;
  Array<float> temperature;
  Array<float> fuel;
  Array<float> flame;
  Array<float> divergence;
  Array<float> pressure;
  Array<float> phi_solid;

  /* Staggered MAC face fields (-X, -Y, -Z face of cell). */
  Array<float> vel[3];
  Array<float> open_weight[3];
  Array<float> solid_vel[3];

  int64_t total_voxels() const
  {
    return int64_t(this->num_tiles) * PYRO_TILE_VOXELS;
  }

  float3 world_to_index(const float3 &p) const
  {
    return (p - this->origin) * this->inv_dx;
  }

  float3 index_to_world(const float3 &idx) const
  {
    return this->origin + idx * this->dx;
  }

  float3 cell_center_world(const int gx, const int gy, const int gz) const
  {
    return this->origin + float3(gx + 0.5f, gy + 0.5f, gz + 0.5f) * this->dx;
  }

  float3 cell_center_world(const int tile_id, const int local_idx) const
  {
    const int3 tc = this->tile_coords[tile_id];
    const int lx = local_idx & 7;
    const int ly = (local_idx >> 3) & 7;
    const int lz = (local_idx >> 6) & 7;
    return this->cell_center_world((tc.x << 3) + lx, (tc.y << 3) + ly, (tc.z << 3) + lz);
  }

  float3 face_position_world(const int axis, const int tile_id, const int local_idx) const
  {
    const int3 tc = this->tile_coords[tile_id];
    const int lx = local_idx & 7;
    const int ly = (local_idx >> 3) & 7;
    const int lz = (local_idx >> 6) & 7;
    const float gx = float((tc.x << 3) + lx) + ((axis == 0) ? 0.0f : 0.5f);
    const float gy = float((tc.y << 3) + ly) + ((axis == 1) ? 0.0f : 0.5f);
    const float gz = float((tc.z << 3) + lz) + ((axis == 2) ? 0.0f : 0.5f);
    return this->origin + float3(gx, gy, gz) * this->dx;
  }

  void configure_transform(float voxel_size,
                           const float3 &bounds_min,
                           const float3 &bounds_max,
                           uint8_t closed_mask,
                           bool clip_domain);

  int find_tile(int tx, int ty, int tz) const;

  int find_voxel(const int gx, const int gy, const int gz) const
  {
    const int tid = this->find_tile(pyro_floor_div8(gx), pyro_floor_div8(gy), pyro_floor_div8(gz));
    if (tid < 0) {
      return -1;
    }
    return (tid << 9) | pyro_local_idx(pyro_mod8(gx), pyro_mod8(gy), pyro_mod8(gz));
  }

  int neighbor_voxel(const int tile_id, const int local_idx, const int dx, const int dy, const int dz)
      const
  {
    const int lx = (local_idx & 7) + dx;
    const int ly = ((local_idx >> 3) & 7) + dy;
    const int lz = ((local_idx >> 6) & 7) + dz;
    const int dtx = pyro_floor_div8(lx);
    const int dty = pyro_floor_div8(ly);
    const int dtz = pyro_floor_div8(lz);
    const int nbr_tid =
        (dtx == 0 && dty == 0 && dtz == 0) ?
            tile_id :
            this->tile_neighbors[int64_t(tile_id) * PYRO_NBR_COUNT + pyro_nbr27_index(dtx, dty, dtz)];
    if (nbr_tid < 0) {
      return -1;
    }
    return (nbr_tid << 9) | pyro_local_idx(pyro_mod8(lx), pyro_mod8(ly), pyro_mod8(lz));
  }

  void activate_tiles(Span<int3> seed_tiles, int dilation_tiles, Span<int3> keep_only_tiles = {});
  void rebuild_preserving_fields(Span<int3> seed_tiles,
                                 int dilation_tiles,
                                 Span<int3> keep_only_tiles = {});

  float sample_cell_scalar(Span<float> field, const float3 &world_pos, float background = 0.0f) const;
  float3 sample_mac_velocity(const float3 &world_pos) const;

  void gather_active_vdb_tiles(const Volume *volume, StringRef grid_name, Vector<int3> &r_tiles) const;
  bool import_scalar_vdb(const Volume *volume,
                         StringRef grid_name,
                         MutableSpan<float> dst,
                         float background = 0.0f) const;
  bool import_mac_velocity_vdb(const Volume *volume, StringRef grid_name);
  void export_scalar_vdb(Volume &volume,
                         StringRef grid_name,
                         Span<float> src,
                         float background = 0.0f,
                         bool prune_bg = true) const;
  void export_mac_velocity_vdb(Volume &volume, StringRef grid_name) const;
};

}  // namespace blender::geometry
