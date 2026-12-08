/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Block-sparse 8x8x8 MAC tile grid (`FlipSparseMacGrid`), O(1) 27-neighbor tile lookup,
 * OpenVDB leaf bridge, spatial-hash CSR particle binning, and Module 1 stage declarations.
 */

#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <string>

#include "BLI_array.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "GEO_flip_solver.hh"

namespace blender::geometry {

class FlipMultiColliderSystem;

/* -------------------------------------------------------------------- */
/** \name 8x8x8 Sparse Tile Constants & O(1) Coordinate Indexing
 * \{ */

inline constexpr int FLIP_TILE_SHIFT = 3;
inline constexpr int FLIP_TILE_DIM = (1 << FLIP_TILE_SHIFT); /* 8 */
inline constexpr int FLIP_TILE_MASK = (FLIP_TILE_DIM - 1);   /* 7 */
inline constexpr int FLIP_TILE_VOXELS = FLIP_TILE_DIM * FLIP_TILE_DIM * FLIP_TILE_DIM; /* 512 */
inline constexpr int FLIP_NBR_COUNT = 27;
inline constexpr int FLIP_NBR_CENTER_INDEX = 13;
inline constexpr int FLIP_TILE_KEY_BIAS = (1 << 20);
inline constexpr uint64_t FLIP_EMPTY_TILE_KEY = ~uint64_t(0);

/** Exact two's-complement floor division by 8 for positive and negative integer voxel indices. */
inline int flip_floor_div8(const int x)
{
  return (x >= 0) ? (x >> FLIP_TILE_SHIFT) : -(((~x) >> FLIP_TILE_SHIFT) + 1);
}

/** Intra-tile offset [0..7] matching `x - 8 * flip_floor_div8(x)`. */
inline int flip_mod8(const int x)
{
  return int(uint32_t(x) & uint32_t(FLIP_TILE_MASK));
}

inline int flip_local_linear_index(const int lx, const int ly, const int lz)
{
  return lx | (ly << 3) | (lz << 6);
}

inline void flip_unpack_local_index(const int local_idx, int &r_lx, int &r_ly, int &r_lz)
{
  r_lx = local_idx & 7;
  r_ly = (local_idx >> 3) & 7;
  r_lz = (local_idx >> 6) & 7;
}

inline void flip_cell_to_tile_and_local(
    const int i, const int j, const int k, int3 &r_tile, int &r_local_idx)
{
  r_tile = int3(flip_floor_div8(i), flip_floor_div8(j), flip_floor_div8(k));
  r_local_idx = flip_local_linear_index(flip_mod8(i), flip_mod8(j), flip_mod8(k));
}

inline int flip_nbr27_index(const int dtx, const int dty, const int dtz)
{
  return (dtz + 1) * 9 + (dty + 1) * 3 + (dtx + 1);
}

inline uint64_t flip_pack_tile_key(const int tx, const int ty, const int tz)
{
  const uint64_t ux = uint64_t(uint32_t(tx + FLIP_TILE_KEY_BIAS) & 0x1FFFFFu);
  const uint64_t uy = uint64_t(uint32_t(ty + FLIP_TILE_KEY_BIAS) & 0x1FFFFFu);
  const uint64_t uz = uint64_t(uint32_t(tz + FLIP_TILE_KEY_BIAS) & 0x1FFFFFu);
  return (uz << 42) | (uy << 21) | ux;
}

inline int3 flip_unpack_tile_key(const uint64_t key)
{
  const int tx = int(uint32_t(key & 0x1FFFFFu)) - FLIP_TILE_KEY_BIAS;
  const int ty = int(uint32_t((key >> 21) & 0x1FFFFFu)) - FLIP_TILE_KEY_BIAS;
  const int tz = int(uint32_t((key >> 42) & 0x1FFFFFu)) - FLIP_TILE_KEY_BIAS;
  return int3(tx, ty, tz);
}

inline uint64_t flip_hash_tile_key(uint64_t x)
{
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Block-Sparse 8x8x8 MAC Grid (`FlipSparseMacGrid`)
 * \{ */

struct FlipGridScalarChannel {
  std::string name;
  float background = 0.0f;
  Array<float> data;
  Array<float> temp;
  Array<float> weight;
};

struct FlipGridVec3Channel {
  std::string name;
  float3 background = float3(0.0f);
  Array<float3> data;
  Array<float3> temp;
  Array<float> weight;
};

class FlipSparseMacGrid {
 public:
  /* Uniform voxel transform: cell (i,j,k) center is `origin + (i+0.5, j+0.5, k+0.5) * dx`. */
  float dx = 0.1f;
  float inv_dx = 10.0f;
  float3 origin = float3(0.0f);

  /* Container domain bounds in world and integer cell index space [domain_min_cell, domain_max_cell). */
  float3 domain_min = float3(-1.0f);
  float3 domain_max = float3(1.0f);
  int3 domain_min_cell = int3(-10, -10, -10);
  int3 domain_max_cell = int3(10, 10, 10);
  uint8_t closed_bounds_mask = FLIP_BOUND_ALL_CLOSED;
  bool implicit_box_domain = true;

  /* Active 8x8x8 tile topology. */
  int num_tiles = 0;
  Vector<int3> tile_coords;
  Vector<uint64_t> tile_keys;
  /** Flattened `[num_tiles * 27]` lookup of neighboring `tile_id`s (`-1` if unallocated). */
  Array<int32_t> tile_neighbors;

  /* Open-addressing power-of-two tile hash table (`hash_mask = capacity - 1`). */
  uint32_t hash_mask = 0;
  Array<uint64_t> hash_keys;
  Array<int32_t> hash_tile_ids;

  /* Staggered MAC face channels (each `[num_tiles * 512]`, owning lower -X/-Y/-Z face of voxel). */
  std::array<Array<float>, 3> vel;            /* Current MAC velocity (u, v, w). */
  std::array<Array<float>, 3> vel_old;        /* Pre-solve velocity for FLIP delta. */
  std::array<Array<float>, 3> vel_temp;       /* Narrow-Band stashed / scratch MAC velocity. */
  std::array<Array<float>, 3> p2g_weight;     /* Accumulated P2G kernel weight W_{ia}. */
  std::array<Array<float>, 3> open_weight;    /* Non-solid face open fraction beta_f in [0, 1]. */
  std::array<Array<float>, 3> surface_weight; /* Liquid face area fraction in [0, 1]. */
  std::array<Array<float>, 3> solid_vel;      /* Collider MAC face normal velocity. */
  std::array<Array<uint8_t>, 3> face_valid;   /* Valid velocity mask for wavefront extrapolation. */

  /* Cell-centered SDF & physical channels (each `[num_tiles * 512]` when active). */
  Array<float> phi_surface;          /* Liquid SDF (< 0 inside fluid, > 0 in air). */
  Array<float> phi_nb_particles;     /* Current substep particle-only sphere SDF. */
  Array<float> phi_solid;            /* Solid collider SDF (< 0 inside solid, > 0 outside). */
  Array<float> phi_domain;           /* Custom non-box container SDF (< 0 inside container). */
  Array<float3> solid_vel_cell;      /* Cell-centered solid collider velocity. */

  /* Optional boundary & external force channels (allocated when boundaries/forces exist). */
  bool has_boundary_volumes = false;
  bool has_force_volume = false;
  Array<float> phi_source;
  Array<float> phi_sink;
  Array<float> phi_velsurface;
  Array<float> phi_guidingsurface;
  Array<float> phi_pressuresurface;
  Array<float3> boundary_vel_cell;
  Array<float> boundary_pressure_cell;
  Array<float3> force_cell;

  /* Pressure, surface tension, viscosity & divergence channels. */
  Array<float> pressure;
  Array<float> visc_pressure;
  Array<float> surface_pressure;
  Array<float> density;
  Array<float> viscosity;
  Array<float> goal_divergence;
  Array<int32_t> particle_count_cell;
  Array<int32_t> dof_index;

  /* Optional Narrow-Band paired custom point-attribute channels. */
  Vector<FlipGridScalarChannel> paired_scalars;
  Vector<FlipGridVec3Channel> paired_vec3s;

  int64_t total_voxels() const
  {
    return int64_t(this->num_tiles) * int64_t(FLIP_TILE_VOXELS);
  }

  float3 world_to_index(const float3 &p) const
  {
    return (p - this->origin) * this->inv_dx;
  }

  float3 cell_center_world(const int i, const int j, const int k) const
  {
    return this->origin + float3(float(i) + 0.5f, float(j) + 0.5f, float(k) + 0.5f) * this->dx;
  }

  float3 cell_center_world(const int tile_id, const int local_idx) const
  {
    int lx, ly, lz;
    flip_unpack_local_index(local_idx, lx, ly, lz);
    const int3 tc = this->tile_coords[tile_id];
    return this->cell_center_world((tc.x << 3) + lx, (tc.y << 3) + ly, (tc.z << 3) + lz);
  }

  float3 face_position_world(const int axis, const int tile_id, const int local_idx) const
  {
    int lx, ly, lz;
    flip_unpack_local_index(local_idx, lx, ly, lz);
    const int3 tc = this->tile_coords[tile_id];
    const float fx = float((tc.x << 3) + lx) + ((axis == 0) ? 0.0f : 0.5f);
    const float fy = float((tc.y << 3) + ly) + ((axis == 1) ? 0.0f : 0.5f);
    const float fz = float((tc.z << 3) + lz) + ((axis == 2) ? 0.0f : 0.5f);
    return this->origin + float3(fx, fy, fz) * this->dx;
  }

  void voxel_global_coord(const int tile_id, const int local_idx, int &r_i, int &r_j, int &r_k) const
  {
    int lx, ly, lz;
    flip_unpack_local_index(local_idx, lx, ly, lz);
    const int3 tc = this->tile_coords[tile_id];
    r_i = (tc.x << 3) + lx;
    r_j = (tc.y << 3) + ly;
    r_k = (tc.z << 3) + lz;
  }

  /** Lookup `tile_id` in `[0, num_tiles)` from tile coordinates, or `-1` if inactive. */
  int find_tile(const int tx, const int ty, const int tz) const
  {
    if (this->num_tiles == 0 || this->hash_keys.is_empty()) {
      return -1;
    }
    const uint64_t key = flip_pack_tile_key(tx, ty, tz);
    uint32_t slot = uint32_t(flip_hash_tile_key(key)) & this->hash_mask;
    for (uint32_t probe = 0; probe <= this->hash_mask; ++probe) {
      const uint64_t k = this->hash_keys[slot];
      if (k == key) {
        return this->hash_tile_ids[slot];
      }
      if (k == FLIP_EMPTY_TILE_KEY) {
        return -1;
      }
      slot = (slot + 1u) & this->hash_mask;
    }
    return -1;
  }

  /** Lookup linear voxel index `tile_id * 512 + local_idx`, or `-1` if unallocated. */
  int find_voxel(const int i, const int j, const int k) const
  {
    int3 tc;
    int local_idx;
    flip_cell_to_tile_and_local(i, j, k, tc, local_idx);
    const int tid = this->find_tile(tc.x, tc.y, tc.z);
    return (tid >= 0) ? ((tid << 9) | local_idx) : -1;
  }

  /**
   * O(1) stencil neighbor lookup without hashing (`di, dj, dk` in `[-8, +8]`).
   * Returns linear voxel index `nbr_tile * 512 + nbr_local`, or `-1` if neighbor tile is inactive.
   */
  int neighbor_voxel(
      const int tile_id, const int local_idx, const int di, const int dj, const int dk) const
  {
    const int ni = (local_idx & 7) + di;
    const int nj = ((local_idx >> 3) & 7) + dj;
    const int nk = ((local_idx >> 6) & 7) + dk;
    if (((ni | nj | nk) & ~7) == 0) {
      return (tile_id << 9) | ni | (nj << 3) | (nk << 6);
    }
    const int dtx = flip_floor_div8(ni);
    const int dty = flip_floor_div8(nj);
    const int dtz = flip_floor_div8(nk);
    if (dtx < -1 || dtx > 1 || dty < -1 || dty > 1 || dtz < -1 || dtz > 1) {
      int gi, gj, gk;
      this->voxel_global_coord(tile_id, local_idx, gi, gj, gk);
      return this->find_voxel(gi + di, gj + dj, gk + dk);
    }
    const int nbr_tile = this->tile_neighbors[tile_id * FLIP_NBR_COUNT +
                                              flip_nbr27_index(dtx, dty, dtz)];
    if (nbr_tile < 0) {
      return -1;
    }
    return (nbr_tile << 9) | flip_mod8(ni) | (flip_mod8(nj) << 3) | (flip_mod8(nk) << 6);
  }

  /** Upper (+X/+Y/+Z) MAC face index of voxel `(tile_id, local_idx)` along `axis` in `{0,1,2}`. */
  int upper_face_index(const int axis, const int tile_id, const int local_idx) const
  {
    return this->neighbor_voxel(
        tile_id, local_idx, int(axis == 0), int(axis == 1), int(axis == 2));
  }

  /* Grid setup, dynamic tile activation, interpolation & OpenVDB bridge (`flip_sparse_grid.cc`). */
  void configure_transform(float voxel_size,
                           const float3 &bounds_min,
                           const float3 &bounds_max,
                           uint8_t closed_mask,
                           bool implicit_box);

  void activate_tiles(Span<int3> seed_tiles,
                      int dilation_tiles,
                      bool allocate_boundary_channels,
                      bool allocate_force_channel,
                      float default_density,
                      float default_viscosity,
                      float sdf_background);

  void rebuild_preserving_fields(Span<int3> seed_tiles,
                                 int dilation_tiles,
                                 bool allocate_boundary_channels,
                                 bool allocate_force_channel,
                                 float default_density,
                                 float default_viscosity,
                                 float sdf_background);

  float sample_mac_axis(int axis, const float3 &world_pos, Span<float> axis_field) const;
  float3 sample_mac_velocity(const float3 &world_pos) const;
  float3 sample_mac_old_velocity(const float3 &world_pos) const;
  float sample_cell_scalar(Span<float> field, const float3 &world_pos, float background) const;
  float3 sample_cell_vec3(Span<float3> field,
                          const float3 &world_pos,
                          const float3 &background) const;
  float3 sample_cell_gradient(Span<float> field, const float3 &world_pos, float background) const;
  float domain_sdf_at_cell(int tile_id, int local_idx) const;
  float domain_sdf_at_world(const float3 &world_pos) const;

  /* OpenVDB import/export (`flip_sparse_grid.cc`). */
  void gather_active_vdb_tiles(const Volume *volume,
                               StringRef grid_name,
                               Vector<int3> &r_tiles) const;
  bool import_scalar_vdb(const Volume *volume,
                         StringRef grid_name,
                         MutableSpan<float> dst,
                         float background) const;
  bool import_vec3_cell_vdb(const Volume *volume,
                            StringRef grid_name,
                            MutableSpan<float3> dst,
                            const float3 &background) const;
  bool import_mac_velocity_vdb(const Volume *volume, StringRef grid_name);

  void export_scalar_vdb(Volume &volume,
                         StringRef grid_name,
                         Span<float> src,
                         float background,
                         bool is_level_set) const;
  void export_vec3_cell_vdb(Volume &volume,
                            StringRef grid_name,
                            Span<float3> src,
                            const float3 &background) const;
  void export_mac_velocity_vdb(Volume &volume, StringRef grid_name) const;
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name CSR Particle Binning & Uniform Spatial Hash (`flip_sparse_grid.cc`)
 * \{ */

/** Compressed-sparse-row particle bins over active `FlipSparseMacGrid` cells (`num_tiles * 512`). */
struct FlipParticleGridBins {
  Array<int32_t> cell_counts;
  Array<int32_t> cell_offsets;
  Array<int32_t> sorted_particles;
  Array<int32_t> particle_cell_ids;

  void build(const FlipSparseMacGrid &grid, Span<float3> positions);

  Span<int32_t> particles_in_cell(const int linear_voxel) const
  {
    const int start = this->cell_offsets[linear_voxel];
    const int count = this->cell_counts[linear_voxel];
    return this->sorted_particles.as_span().slice(start, count);
  }
};

/** Standalone power-of-two spatial hash for particle separation at arbitrary cell size `h_sep`. */
struct FlipUniformSpatialHash {
  float cell_size = 0.05f;
  float inv_cell_size = 20.0f;
  uint32_t table_mask = 0;
  Array<int32_t> bucket_offsets;
  Array<int32_t> sorted_particles;
  Array<uint64_t> particle_keys;

  void build(Span<float3> positions, float spacing);
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Module 1 Stage Function Declarations (`flip_narrowband.cc`, `flip_particles.cc`)
 * \{ */

/** Stage 00: Ensure and periodically reset `rest` and `rest2` attributes. */
void flip_update_rest_attributes(FlipParticleData &particles,
                                 const FlipSolverSettings &settings,
                                 bool is_first_substep_of_frame);

/** Stage 01a: Jacobi spatial-hash particle separation (`gasparticleseparate`, zero velocity gain). */
void flip_separate_particles_jacobi(FlipParticleData &particles,
                                    const FlipSolverSettings &settings,
                                    const FlipMultiColliderSystem *colliders);

/** Stage 01b & 01d: Advance particle `age`, reap `age >= life`, and apply particle external forces. */
void flip_apply_particle_forces_and_aging(FlipParticleData &particles,
                                          const FlipSparseMacGrid *force_grid,
                                          const FlipSolverSettings &settings,
                                          float substep_dt);

/** Stage 02a: Apply gravity, drag, and volume forces to Narrow-Band interior MAC faces. */
void flip_apply_narrowband_volume_forces(FlipSparseMacGrid &grid,
                                         const FlipSolverSettings &settings,
                                         float substep_dt);

/** Stage 02c: Build particle sphere SDF, blend Narrow-Band `surface`, and FIM-reinitialize. */
void flip_build_surface_and_narrowband(FlipSparseMacGrid &grid,
                                       const FlipParticleData &particles,
                                       const FlipParticleGridBins &bins,
                                       const FlipSolverSettings &settings,
                                       bool has_prev_narrowband_surface);

/** Parallel synchronous Fast Iterative Method (FIM) Eikonal SDF reinitialization. */
void flip_fim_reinitialize_sdf(FlipSparseMacGrid &grid,
                               MutableSpan<float> phi,
                               float bandwidth_cells,
                               int max_sweeps);

/**
 * Bootstrap initial MAC APIC affine matrices (`apic_cx, apic_cy, apic_cz`) via 2-pass P2G -> G2P
 * gradient estimation when `use_apic` is active and incoming particles lack `C` attributes,
 * leaving `particles.velocities` untouched so initial rigid/vortical fields retain full angular
 * momentum on Substep 0.
 */
void flip_bootstrap_initial_apic_affines(FlipSparseMacGrid &grid,
                                         FlipParticleData &particles,
                                         const FlipParticleGridBins &bins,
                                         const FlipSolverSettings &settings);

/** Stage 02e: Quadratic B-spline / Trilinear MAC APIC & FLIP/PIC P2G + Narrow-Band interior blend. */
void flip_p2g_transfer(FlipSparseMacGrid &grid,
                       const FlipParticleData &particles,
                       const FlipParticleGridBins &bins,
                       const FlipSolverSettings &settings,
                       bool has_prev_narrowband_vel);

/** Optional Vorticity Confinement impulse on interior fluid MAC velocity faces. */
void flip_apply_vorticity_confinement(FlipSparseMacGrid &grid,
                                      float confinement_strength,
                                      float substep_dt);

/** Stage 03f: Wavefront layer-by-layer MAC velocity extrapolation into air and retreating solids. */
void flip_extrapolate_mac_velocity(FlipSparseMacGrid &grid,
                                   int layers,
                                   bool into_solids_first,
                                   bool preserve_apic_p2g_gradient = false);

/** Stage 04a: Unconstrained single-pass reseeding, Narrow-Band sink culling, and boundary emission. */
void flip_reseed_and_source_particles(FlipSparseMacGrid &grid,
                                      FlipParticleData &particles,
                                      FlipParticleGridBins &bins,
                                      const FlipSolverSettings &settings,
                                      uint32_t step_seed,
                                      FlipSolverStats *stats);

/** Stage 04b–04d: Droplet & under-resolved detection, FLIP/PIC or MAC APIC G2P, and vorticity. */
void flip_g2p_and_attributes(const FlipSparseMacGrid &grid,
                             FlipParticleData &particles,
                             const FlipParticleGridBins &bins,
                             const FlipSolverSettings &settings,
                             float substep_dt,
                             FlipSolverStats *stats);

/** Stage 05: Dual-velocity RK3 streamline trace, ballistic blend, collision contact & wall clamp. */
void flip_advect_particles_rk3_and_collide(const FlipSparseMacGrid &grid,
                                           FlipParticleData &particles,
                                           const FlipMultiColliderSystem *colliders,
                                           const FlipSolverSettings &settings,
                                           float substep_dt,
                                           FlipSolverStats *stats);

/** Stage 06 (`post_source`): Semi-Lagrangian / Clamped MacCormack advection of NB grids & pressure. */
void flip_advect_narrowband_grids(FlipSparseMacGrid &grid,
                                  const FlipSolverSettings &settings,
                                  float substep_dt);

/** \} */

}  // namespace blender::geometry
