/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Top-level Houdini-aligned (`Dop/flipsolver::2.0`) FLIP/APIC liquid solver orchestrator
 * supporting adaptive CFL substepping, Narrow-Band OpenVDB state, custom domains, continuous
 * boundary sources/sinks/pressures, multi-colliders, and transparent CUDA GPU dispatch.
 */

#include "GEO_flip_solver.hh"

#include "flip_solver_private.hh"
#include "flip_sparse_grid.hh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

#include "BLI_array.hh"
#include "BLI_index_range.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_span.hh"
#include "BLI_task.hh"
#include "BLI_timeit.hh"
#include "BLI_vector.hh"

#include "BKE_lib_id.hh"
#include "BKE_pointcloud.hh"
#include "BKE_volume.hh"

#ifdef WITH_FLIP_CUDA
#  include "flip_cuda.hh"
#endif

namespace blender::geometry {

namespace {

class ScopedPerformanceTimer {
 private:
  double *milliseconds_;
  timeit::TimePoint start_;

 public:
  explicit ScopedPerformanceTimer(double *milliseconds)
      : milliseconds_(milliseconds), start_(timeit::Clock::now())
  {
  }

  ~ScopedPerformanceTimer()
  {
    if (milliseconds_ != nullptr) {
      const std::chrono::duration<double, std::milli> elapsed = timeit::Clock::now() - start_;
      *milliseconds_ += elapsed.count();
    }
  }
};

static bool is_finite_vec3(const float3 &v)
{
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

static void append_box_tiles(const FlipSparseMacGrid &grid,
                             const float3 &wmin,
                             const float3 &wmax,
                             Vector<int3> &r_tiles)
{
  const float3 imin = grid.world_to_index(wmin);
  const float3 imax = grid.world_to_index(wmax);
  const int tx0 = flip_floor_div8(int(std::floor(imin.x)));
  const int ty0 = flip_floor_div8(int(std::floor(imin.y)));
  const int tz0 = flip_floor_div8(int(std::floor(imin.z)));
  const int tx1 = flip_floor_div8(int(std::floor(imax.x)));
  const int ty1 = flip_floor_div8(int(std::floor(imax.y)));
  const int tz1 = flip_floor_div8(int(std::floor(imax.z)));

  /* Safety clamp to prevent pathological tile explosions if huge coordinates occur. */
  const int64_t count = int64_t(tx1 - tx0 + 1) * int64_t(ty1 - ty0 + 1) * int64_t(tz1 - tz0 + 1);
  if (count <= 0 || count > 262144) {
    return;
  }
  for (int tz = tz0; tz <= tz1; ++tz) {
    for (int ty = ty0; ty <= ty1; ++ty) {
      for (int tx = tx0; tx <= tx1; ++tx) {
        r_tiles.append(int3(tx, ty, tz));
      }
    }
  }
}

static void gather_particle_and_swept_tiles(const FlipSparseMacGrid &grid,
                                            const FlipParticleData &particles,
                                            const float dt_est,
                                            Vector<int3> &r_tiles)
{
  const int64_t n = particles.positions.size();
  for (int64_t p = 0; p < n; ++p) {
    const float3 p0 = particles.positions[p];
    const float3 idx0 = grid.world_to_index(p0);
    r_tiles.append(int3(flip_floor_div8(int(std::floor(idx0.x))),
                        flip_floor_div8(int(std::floor(idx0.y))),
                        flip_floor_div8(int(std::floor(idx0.z)))));
    if (dt_est > 0.0f) {
      const float3 p1 = p0 + particles.velocities[p] * dt_est;
      const float3 idx1 = grid.world_to_index(p1);
      const int3 tc1(flip_floor_div8(int(std::floor(idx1.x))),
                     flip_floor_div8(int(std::floor(idx1.y))),
                     flip_floor_div8(int(std::floor(idx1.z))));
      if (tc1 != r_tiles.last()) {
        r_tiles.append(tc1);
      }
    }
  }
}

static void gather_waterline_tiles(const FlipSparseMacGrid &grid,
                                   const FlipSolverSettings &settings,
                                   Vector<int3> &r_tiles)
{
  if (!settings.enable_waterline) {
    return;
  }
  const float band = std::max(1.0f, settings.waterline_band) * grid.dx;
  const float3 dmin = grid.domain_min;
  const float3 dmax = grid.domain_max;
  /* Activate tiles along the 4 side walls up to waterline height (+ margin). */
  const float wl_top = std::clamp(
      settings.waterline_origin.z + settings.waterline_height + 2.0f * grid.dx, dmin.z, dmax.z);
  append_box_tiles(grid, dmin, float3(dmin.x + band, dmax.y, wl_top), r_tiles);
  append_box_tiles(grid, float3(dmax.x - band, dmin.y, dmin.z), float3(dmax.x, dmax.y, wl_top), r_tiles);
  append_box_tiles(grid, dmin, float3(dmax.x, dmin.y + band, wl_top), r_tiles);
  append_box_tiles(grid, float3(dmin.x, dmax.y - band, dmin.z), float3(dmax.x, dmax.y, wl_top), r_tiles);
}

static void gather_active_nb_surface_tiles(const FlipSparseMacGrid &grid, Vector<int3> &r_tiles)
{
  if (grid.num_tiles == 0 || grid.phi_surface.is_empty()) {
    return;
  }
  const float thresh = 2.0f * grid.dx;
  const int3 dmin = grid.domain_min_cell;
  const int3 dmax = grid.domain_max_cell;
  const uint8_t mask = grid.closed_bounds_mask;
  for (int t = 0; t < grid.num_tiles; ++t) {
    const float *tile_phi = grid.phi_surface.data() + (int64_t(t) << 9);
    for (int v = 0; v < FLIP_TILE_VOXELS; ++v) {
      if (grid.implicit_box_domain && mask != 0) {
        int gi, gj, gk;
        grid.voxel_global_coord(t, v, gi, gj, gk);
        if (((mask & FLIP_BOUND_X_NEG) && gi < dmin.x) ||
            ((mask & FLIP_BOUND_X_POS) && gi >= dmax.x) ||
            ((mask & FLIP_BOUND_Y_NEG) && gj < dmin.y) ||
            ((mask & FLIP_BOUND_Y_POS) && gj >= dmax.y) ||
            ((mask & FLIP_BOUND_Z_NEG) && gk < dmin.z) ||
            ((mask & FLIP_BOUND_Z_POS) && gk >= dmax.z))
        {
          continue;
        }
      }
      if (tile_phi[v] < thresh) {
        r_tiles.append(grid.tile_coords[t]);
        break;
      }
    }
  }
}

static void populate_boundary_and_aux_fields(FlipSparseMacGrid &grid,
                                             const FlipVolumeInputs *volumes_in,
                                             const FlipSolverSettings &settings,
                                             const float sdf_bg)
{
  if (grid.num_tiles == 0) {
    return;
  }

  /* Custom domain SDF. */
  if (!grid.implicit_box_domain && volumes_in != nullptr && volumes_in->domain_volume != nullptr) {
    grid.import_scalar_vdb(volumes_in->domain_volume, flip_names::grid_domain, grid.phi_domain, sdf_bg);
  }

  /* Boundary flow VDBs. */
  if (grid.has_boundary_volumes) {
    grid.phi_source.fill(sdf_bg);
    grid.phi_sink.fill(sdf_bg);
    grid.phi_velsurface.fill(sdf_bg);
    grid.phi_guidingsurface.fill(sdf_bg);
    grid.phi_pressuresurface.fill(sdf_bg);
    grid.boundary_vel_cell.fill(float3(0.0f));
    grid.boundary_pressure_cell.fill(0.0f);

    if (volumes_in != nullptr && volumes_in->boundary_volume != nullptr) {
      const Volume *bvol = volumes_in->boundary_volume;
      grid.import_scalar_vdb(bvol, flip_names::grid_source, grid.phi_source, sdf_bg);
      grid.import_scalar_vdb(bvol, flip_names::grid_sink, grid.phi_sink, sdf_bg);
      grid.import_scalar_vdb(bvol, flip_names::grid_vel_surface, grid.phi_velsurface, sdf_bg);
      grid.import_scalar_vdb(bvol, flip_names::grid_guiding_surface, grid.phi_guidingsurface, sdf_bg);
      grid.import_scalar_vdb(bvol, flip_names::grid_pressure_surface, grid.phi_pressuresurface, sdf_bg);
      grid.import_vec3_cell_vdb(
          bvol, flip_names::grid_boundary_vel, grid.boundary_vel_cell, float3(0.0f));
      grid.import_scalar_vdb(
          bvol, flip_names::grid_boundary_pressure, grid.boundary_pressure_cell, 0.0f);
    }

    /* Analytical Waterline strip injection inside container side walls. */
    if (settings.enable_waterline) {
      const float g_len = math::length(settings.gravity);
      const float3 up = (g_len > 1.0e-6f) ? (-settings.gravity / g_len) : float3(0.0f, 0.0f, 1.0f);
      const float band = std::max(0.5f, settings.waterline_band) * grid.dx;
      const float rho_g = std::max(settings.density, 1.0e-3f) * g_len;

      threading::parallel_for(IndexRange(grid.num_tiles), 8, [&](const IndexRange range) {
        for (const int64_t t : range) {
          const int tid = int(t);
          const int64_t base = t << 9;
          for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
            const int64_t vox = base | loc;
            const float dom_sdf = grid.domain_sdf_at_cell(tid, loc);
            if (dom_sdf > 0.0f || dom_sdf < -band) {
              continue;
            }
            const float3 xc = grid.cell_center_world(tid, loc);
            const float phi_wl = math::dot(xc - settings.waterline_origin, up) -
                                 settings.waterline_height;
            grid.phi_source[vox] = std::min(grid.phi_source[vox], phi_wl);
            if (settings.waterline_mode == FlipWaterlineMode::Velocity) {
              grid.phi_velsurface[vox] = std::min(grid.phi_velsurface[vox], phi_wl);
              grid.phi_guidingsurface[vox] = std::min(grid.phi_guidingsurface[vox], phi_wl);
            }
            else {
              grid.phi_pressuresurface[vox] = std::min(grid.phi_pressuresurface[vox], phi_wl);
              if (phi_wl < 0.0f) {
                const float p_hydro = std::max(0.0f, -phi_wl * rho_g);
                grid.boundary_pressure_cell[vox] = std::max(grid.boundary_pressure_cell[vox],
                                                            p_hydro);
              }
            }
          }
        }
      });
    }
  }

  /* External Volume Force (`force` preferred, falling back to `vel`). */
  if (grid.has_force_volume && volumes_in != nullptr && volumes_in->force_volume != nullptr) {
    if (!grid.import_vec3_cell_vdb(
            volumes_in->force_volume, flip_names::grid_force, grid.force_cell, float3(0.0f)))
    {
      grid.import_vec3_cell_vdb(
          volumes_in->force_volume, flip_names::grid_vel, grid.force_cell, float3(0.0f));
    }
  }
}

static float compute_max_fluid_speed(const FlipParticleData &particles,
                                     const FlipSparseMacGrid &grid,
                                     const bool include_grid_vel)
{
  float max_sq = 0.0f;
  if (!particles.velocities.is_empty()) {
    max_sq = threading::parallel_reduce(
        particles.velocities.index_range(),
        4096,
        0.0f,
        [&](const IndexRange range, float init) {
          for (const int64_t i : range) {
            init = std::max(init, math::length_squared(particles.velocities[i]));
          }
          return init;
        },
        [](const float a, const float b) { return std::max(a, b); });
  }

  float max_speed = std::sqrt(max_sq);
  if (include_grid_vel && grid.num_tiles > 0) {
    const int64_t n_vox = grid.total_voxels();
    const float grid_max = threading::parallel_reduce(
        IndexRange(n_vox),
        4096,
        0.0f,
        [&](const IndexRange range, float init) {
          for (const int64_t v : range) {
            const float u = grid.vel[0][v];
            const float vv = grid.vel[1][v];
            const float w = grid.vel[2][v];
            init = std::max(init, std::sqrt(u * u + vv * vv + w * w));
          }
          return init;
        },
        [](const float a, const float b) { return std::max(a, b); });
    max_speed = std::max(max_speed, grid_max);
  }
  return max_speed;
}

static bool has_active_viscosity(const FlipSolverSettings &settings,
                                 const FlipParticleData &particles)
{
  constexpr float mu_min = 1.0e-5f;
  if (settings.viscosity > mu_min) {
    return true;
  }
  if (settings.varying_viscosity && !particles.viscosities.is_empty()) {
    for (const float mu : particles.viscosities) {
      if (mu > mu_min) {
        return true;
      }
    }
  }
  return false;
}

static void export_output_volumes(const FlipSparseMacGrid &grid,
                                  const FlipSolverSettings &settings,
                                  FlipVolumeOutputs *volumes_out,
                                  const float sdf_bg)
{
  if (volumes_out == nullptr || volumes_out->output_volume == nullptr) {
    return;
  }
  Volume &out_vol = *volumes_out->output_volume;
  if (settings.output_surface_vdb || settings.enable_narrow_band) {
    grid.export_scalar_vdb(out_vol, flip_names::grid_surface, grid.phi_surface, sdf_bg, true);
  }
  if (settings.output_velocity_vdb || settings.enable_narrow_band) {
    grid.export_mac_velocity_vdb(out_vol, flip_names::grid_vel);
  }
  if (settings.output_pressure_vdb || (settings.enable_narrow_band && settings.warm_start_pressure)) {
    grid.export_scalar_vdb(out_vol, flip_names::grid_pressure, grid.pressure, 0.0f, false);
  }
  if (settings.enable_narrow_band) {
    for (const FlipGridScalarChannel &ch : grid.paired_scalars) {
      grid.export_scalar_vdb(out_vol, ch.name, ch.data, ch.background, false);
    }
    for (const FlipGridVec3Channel &ch : grid.paired_vec3s) {
      grid.export_vec3_cell_vdb(out_vol, ch.name, ch.data, ch.background);
    }
  }
}

static void collect_grid_and_particle_stats(const FlipSparseMacGrid &grid,
                                            const FlipParticleData &particles,
                                            const FlipParticleGridBins &bins,
                                            const FlipSolverSettings &settings,
                                            FlipSolverStats &stats)
{
  stats.particle_count = int(particles.positions.size());
  stats.active_tiles = grid.num_tiles;
  stats.grid_x = grid.domain_max_cell.x - grid.domain_min_cell.x;
  stats.grid_y = grid.domain_max_cell.y - grid.domain_min_cell.y;
  stats.grid_z = grid.domain_max_cell.z - grid.domain_min_cell.z;

  const int64_t n_vox = grid.total_voxels();
  if (n_vox == 0) {
    return;
  }

  int64_t fluid_cells = 0;
  int64_t nb_cells = 0;
  int64_t empty_fluid = 0;
  int64_t sparse_fluid = 0;
  int64_t total_fluid_particles = 0;
  int max_ppc = 0;
  const float W = std::max(1.5f, settings.narrow_band_width) * grid.dx;
  const bool have_bins = (bins.cell_counts.size() == n_vox);
  const int3 dmin = grid.domain_min_cell;
  const int3 dmax = grid.domain_max_cell;
  const bool check_box = grid.implicit_box_domain;
  const bool check_dom_vdb = (!grid.implicit_box_domain && !grid.phi_domain.is_empty());

  for (int t = 0; t < grid.num_tiles; ++t) {
    const int64_t base = int64_t(t) << 9;
    const int3 tc = grid.tile_coords[t];
    const int bx = tc.x << 3;
    const int by = tc.y << 3;
    const int bz = tc.z << 3;
    const bool tile_fully_in_box = check_box && (bx >= dmin.x) && (bx + 7 < dmax.x) &&
                                   (by >= dmin.y) && (by + 7 < dmax.y) && (bz >= dmin.z) &&
                                   (bz + 7 < dmax.z);
    if (check_box && ((bx + 7 < dmin.x) || (bx >= dmax.x) || (by + 7 < dmin.y) ||
                      (by >= dmax.y) || (bz + 7 < dmin.z) || (bz >= dmax.z)))
    {
      continue;
    }
    for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
      const int64_t v = base | loc;
      if (check_box && !tile_fully_in_box) {
        int lx, ly, lz;
        flip_unpack_local_index(loc, lx, ly, lz);
        const int gi = bx + lx;
        const int gj = by + ly;
        const int gk = bz + lz;
        if (gi < dmin.x || gi >= dmax.x || gj < dmin.y || gj >= dmax.y || gk < dmin.z ||
            gk >= dmax.z)
        {
          continue;
        }
      }
      if (check_dom_vdb && grid.phi_domain[v] > 0.0f) {
        continue;
      }
      const float phi = grid.phi_surface[v];
      if (phi < 0.0f && grid.phi_solid[v] > 0.0f) {
        ++fluid_cells;
        const bool in_nb = !settings.enable_narrow_band || (phi >= -W);
        if (in_nb) {
          ++nb_cells;
          const int cnt = have_bins ? bins.cell_counts[v] : 0;
          total_fluid_particles += cnt;
          max_ppc = std::max(max_ppc, cnt);
          if (cnt == 0) {
            ++empty_fluid;
          }
          else if (cnt < settings.min_particles_per_cell) {
            ++sparse_fluid;
          }
        }
      }
    }
  }

  stats.fluid_cells = int(fluid_cells);
  stats.narrow_band_cells = int(nb_cells);
  stats.empty_fluid_cells = int(empty_fluid);
  stats.sparse_fluid_cells = int(sparse_fluid);
  stats.max_particles_in_cell = max_ppc;
  stats.average_particles_per_fluid_cell =
      (nb_cells > 0) ? (float(total_fluid_particles) / float(nb_cells)) : 0.0f;
  stats.particle_undersampled = (nb_cells > 0) &&
                                (float(empty_fluid + sparse_fluid) > 0.25f * float(nb_cells));
}

#ifdef WITH_FLIP_CUDA
static cuda::FlipCudaVec3 to_cuda_vec3(const float3 &v)
{
  return cuda::FlipCudaVec3{v.x, v.y, v.z};
}

static float3 from_cuda_vec3(const cuda::FlipCudaVec3 &v)
{
  return float3(v.x, v.y, v.z);
}

static cuda::FlipCudaInt3 to_cuda_int3(const int3 &v)
{
  return cuda::FlipCudaInt3{v.x, v.y, v.z};
}

static int3 from_cuda_int3(const cuda::FlipCudaInt3 &v)
{
  return int3(v.x, v.y, v.z);
}

template<typename SrcT, typename DstT, typename ConvertFn>
static void pack_vec_to_std(const Span<SrcT> src, std::vector<DstT> &dst, ConvertFn &&convert)
{
  dst.resize(size_t(src.size()));
  for (int64_t i = 0; i < src.size(); ++i) {
    dst[size_t(i)] = convert(src[i]);
  }
}

template<typename SrcT, typename DstT, typename ConvertFn>
static void unpack_std_to_vec(const std::vector<SrcT> &src, Vector<DstT> &dst, ConvertFn &&convert)
{
  dst.resize(int64_t(src.size()));
  for (size_t i = 0; i < src.size(); ++i) {
    dst[int64_t(i)] = convert(src[i]);
  }
}

static_assert(sizeof(float3) == sizeof(cuda::FlipCudaVec3) &&
              alignof(float3) == alignof(cuda::FlipCudaVec3));
static_assert(sizeof(int3) == sizeof(cuda::FlipCudaInt3) &&
              alignof(int3) == alignof(cuda::FlipCudaInt3));

template<typename SrcT, typename DstT>
static cuda::FlipCudaSpan<DstT> make_cuda_span(const Span<SrcT> s)
{
  return cuda::FlipCudaSpan<DstT>{
      s.is_empty() ? nullptr : reinterpret_cast<const DstT *>(s.data()),
      size_t(s.size()),
  };
}

static Vector<float3> *get_vec3_channel_ptr(FlipParticleData &p, const int32_t channel)
{
  switch (channel) {
    case cuda::FLIP_CUDA_CH_POSITION:
      return &p.positions;
    case cuda::FLIP_CUDA_CH_VELOCITY:
      return &p.velocities;
    case cuda::FLIP_CUDA_CH_APIC_CX:
      return &p.apic_cx;
    case cuda::FLIP_CUDA_CH_APIC_CY:
      return &p.apic_cy;
    case cuda::FLIP_CUDA_CH_APIC_CZ:
      return &p.apic_cz;
    case cuda::FLIP_CUDA_CH_REST:
      return &p.rest;
    case cuda::FLIP_CUDA_CH_REST2:
      return &p.rest2;
    default:
      return nullptr;
  }
}

static Vector<float> *get_float_channel_ptr(FlipParticleData &p, const int32_t channel)
{
  switch (channel) {
    case cuda::FLIP_CUDA_CH_RADIUS:
      return &p.radii;
    case cuda::FLIP_CUDA_CH_UNDERRESOLVED:
      return &p.underresolved;
    case cuda::FLIP_CUDA_CH_AGE:
      return &p.ages;
    case cuda::FLIP_CUDA_CH_LIFE:
      return &p.lives;
    case cuda::FLIP_CUDA_CH_VORTICITY:
      return &p.vorticities;
    case cuda::FLIP_CUDA_CH_VISCOSITY:
      return &p.viscosities;
    case cuda::FLIP_CUDA_CH_DENSITY:
      return &p.densities;
    case cuda::FLIP_CUDA_CH_DIVERGENCE:
      return &p.divergences;
    case cuda::FLIP_CUDA_CH_DROPLET:
      return &p.droplets;
    case cuda::FLIP_CUDA_CH_BALLISTIC:
      return &p.ballistics;
    default:
      return nullptr;
  }
}

static cuda::FlipCudaVec3 *alloc_out_vec3_cb(void *ctx, const int32_t channel, const size_t count)
{
  FlipParticleData &p = *static_cast<FlipParticleData *>(ctx);
  Vector<float3> *vec = get_vec3_channel_ptr(p, channel);
  if (vec == nullptr || count == 0) {
    if (vec != nullptr) {
      vec->clear();
    }
    return nullptr;
  }
  vec->resize(int64_t(count));
  return reinterpret_cast<cuda::FlipCudaVec3 *>(vec->data());
}

static float *alloc_out_float_cb(void *ctx, const int32_t channel, const size_t count)
{
  FlipParticleData &p = *static_cast<FlipParticleData *>(ctx);
  Vector<float> *vec = get_float_channel_ptr(p, channel);
  if (vec == nullptr || count == 0) {
    if (vec != nullptr) {
      vec->clear();
    }
    return nullptr;
  }
  vec->resize(int64_t(count));
  return vec->data();
}

static int64_t *alloc_out_int64_cb(void *ctx, const int32_t channel, const size_t count)
{
  FlipParticleData &p = *static_cast<FlipParticleData *>(ctx);
  if (channel != cuda::FLIP_CUDA_CH_ID || count == 0) {
    if (channel == cuda::FLIP_CUDA_CH_ID) {
      p.ids.clear();
    }
    return nullptr;
  }
  p.ids.resize(int64_t(count));
  return p.ids.data();
}

static int32_t *alloc_out_int32_cb(void *ctx, const int32_t channel, const size_t count)
{
  FlipParticleData &p = *static_cast<FlipParticleData *>(ctx);
  if (channel != cuda::FLIP_CUDA_CH_SOURCE_INDEX || count == 0) {
    if (channel == cuda::FLIP_CUDA_CH_SOURCE_INDEX) {
      p.source_indices.clear();
    }
    return nullptr;
  }
  p.source_indices.resize(int64_t(count));
  return p.source_indices.data();
}

static cuda::FlipCudaSolverConfig build_cuda_solver_config(
    const FlipSolverSettings &settings,
    const FlipSparseMacGrid &initial_grid,
    const FlipParticleData &particles,
    const FlipVolumeOutputs *volumes_out)
{
  cuda::FlipCudaSolverConfig cfg{};
  cfg.domain_min = to_cuda_vec3(initial_grid.domain_min);
  cfg.domain_max = to_cuda_vec3(initial_grid.domain_max);
  cfg.origin = to_cuda_vec3(initial_grid.origin);
  cfg.domain_min_cell = to_cuda_int3(initial_grid.domain_min_cell);
  cfg.domain_max_cell = to_cuda_int3(initial_grid.domain_max_cell);
  cfg.closed_bounds_mask = settings.closed_bounds_mask;
  cfg.implicit_box_domain = initial_grid.implicit_box_domain;
  cfg.dynamic_resize = settings.dynamic_resize;
  cfg.boundary_padding = settings.boundary_padding;

  cfg.dx = initial_grid.dx;
  cfg.particle_spacing = settings.effective_particle_spacing();
  cfg.grid_scale = settings.grid_scale;
  cfg.particle_radius_scale = settings.particle_radius_scale;
  cfg.classification_radius_scale = settings.classification_radius_scale;

  cfg.time_scale = 1.0f; /* frame_dt already scaled before calling CUDA. */
  cfg.adaptive_substeps = settings.adaptive_substeps;
  cfg.cfl_number = settings.cfl_number;
  cfg.particle_cfl = settings.particle_cfl;
  cfg.min_substeps = settings.min_substeps;
  cfg.max_substeps = settings.max_substeps;

  cfg.velocity_transfer = int8_t(settings.velocity_transfer);
  cfg.transfer_kernel = int8_t(settings.transfer_kernel);
  cfg.flip_ratio = settings.flip_ratio;
  cfg.velocity_smoothing = settings.velocity_smoothing;
  cfg.use_houdini_smoothing = settings.use_houdini_smoothing;
  cfg.enable_narrow_band = settings.enable_narrow_band;
  cfg.narrow_band_width = settings.narrow_band_width;

  cfg.gravity = to_cuda_vec3(settings.gravity);
  cfg.drag = settings.drag;
  cfg.vorticity_confinement = settings.vorticity_confinement;
  cfg.surface_tension = settings.surface_tension;
  cfg.curvature_blur = settings.curvature_blur;
  cfg.curvature_blur_radius = settings.curvature_blur_radius;

  cfg.density = settings.density;
  cfg.varying_density = settings.varying_density;
  cfg.pressure_max_iterations = settings.pressure_max_iterations;
  cfg.pressure_tolerance = settings.pressure_tolerance;
  cfg.use_multigrid_preconditioner = settings.use_multigrid_preconditioner;
  cfg.warm_start_pressure = settings.warm_start_pressure;
  cfg.wall_separation = settings.wall_separation;
  cfg.surface_extrapolation = settings.surface_extrapolation;
  cfg.enable_waterline = settings.enable_waterline;
  cfg.waterline_height = settings.waterline_height;
  cfg.waterline_origin = to_cuda_vec3(settings.waterline_origin);
  cfg.waterline_mode = int8_t(settings.waterline_mode);
  cfg.waterline_band = settings.waterline_band;

  cfg.viscosity = settings.viscosity;
  cfg.varying_viscosity = settings.varying_viscosity;
  cfg.pre_project_viscosity = settings.pre_project_viscosity;
  cfg.viscosity_max_iterations = settings.viscosity_max_iterations;
  cfg.viscosity_tolerance = settings.viscosity_tolerance;
  cfg.enable_slip = settings.enable_slip;
  cfg.slip_scale = settings.slip_scale;

  cfg.reseeding = settings.reseeding;
  cfg.target_particles_per_cell = settings.target_particles_per_cell;
  cfg.min_particles_per_cell = settings.min_particles_per_cell;
  cfg.max_particles_per_cell = settings.max_particles_per_cell;
  cfg.surface_oversampling = settings.surface_oversampling;
  cfg.oversampling_band = settings.oversampling_band;
  cfg.enable_particle_separation = settings.enable_particle_separation;
  cfg.separation_iterations = settings.separation_iterations;
  cfg.separation_amount = settings.separation_amount;
  cfg.separation_scale = settings.separation_scale;
  cfg.detect_droplets = settings.detect_droplets;
  cfg.droplet_min_density = settings.droplet_min_density;
  cfg.droplet_max_density = settings.droplet_max_density;
  cfg.droplet_behavior = int8_t(settings.droplet_behavior);
  cfg.kill_outside_domain = settings.kill_outside_domain;
  cfg.reap_expired_particles = settings.reap_expired_particles;

  cfg.particle_collision_mode = int8_t(settings.particle_collision_mode);
  cfg.enable_stick = settings.enable_stick;
  cfg.stick_scale = settings.stick_scale;
  cfg.stick_cells = settings.stick_cells;
  cfg.stick_bias = settings.stick_bias;

  cfg.enable_id = settings.enable_id;
  cfg.enable_age = settings.enable_age;
  cfg.enable_vorticity = settings.enable_vorticity;
  cfg.enable_rest = settings.enable_rest;
  cfg.dual_rest = settings.dual_rest;
  cfg.rest_frame_delay = settings.rest_frame_delay;
  cfg.extrapolation_layers = settings.extrapolation_layers;
  cfg.auto_extrapolate_cfl = settings.auto_extrapolate_cfl;

  const bool has_out_vol = (volumes_out != nullptr && volumes_out->output_volume != nullptr);
  const bool need_host_nb_state = settings.enable_narrow_band && !settings.use_persistent_cache;
  cfg.export_surface_tiles = has_out_vol && (settings.output_surface_vdb || need_host_nb_state);
  cfg.export_velocity_tiles = has_out_vol && (settings.output_velocity_vdb || need_host_nb_state);
  cfg.export_pressure_tiles =
      has_out_vol &&
      (settings.output_pressure_vdb || (need_host_nb_state && settings.warm_start_pressure));

  cfg.max_particles_cap = settings.max_particles_cap;
  cfg.random_seed = settings.random_seed;
  cfg.solver_cache_key = settings.solver_cache_key;
  cfg.eval_instance_key = settings.eval_instance_key;
  cfg.sim_frame = (settings.sim_frame != 0.0f || particles.sim_frame == 0) ?
                      settings.sim_frame :
                      float(particles.sim_frame);
  cfg.use_persistent_cache = settings.use_persistent_cache;
  cfg.export_internal_attributes = settings.export_internal_attributes;
  cfg.export_cpu_pointcloud = settings.export_cpu_pointcloud;
  cfg.export_source_indices = settings.export_source_indices;
  cfg.input_resident_handle = particles.resident_handle.get();
  cfg.input_pc_matches_resident = particles.input_pc_matches_resident;
  return cfg;
}

static void export_cuda_tiles_to_volume(const FlipSparseMacGrid &template_grid,
                                        const cuda::FlipCudaSparseTilesIO &tiles,
                                        const uint8_t closed_bounds_mask,
                                        const bool export_surf,
                                        const bool export_vel,
                                        const bool export_press,
                                        const bool export_paired,
                                        const float sdf_bg,
                                        Volume &out_vol)
{
  if (tiles.tile_coords.empty()) {
    return;
  }
  auto from_cuda_vec3_l = [](const cuda::FlipCudaVec3 &v) { return float3(v.x, v.y, v.z); };
  auto from_cuda_int3_l = [](const cuda::FlipCudaInt3 &v) { return int3(v.x, v.y, v.z); };
  FlipSparseMacGrid export_grid;
  export_grid.configure_transform(template_grid.dx,
                                  template_grid.domain_min,
                                  template_grid.domain_max,
                                  closed_bounds_mask,
                                  template_grid.implicit_box_domain);
  Vector<int3> out_coords;
  unpack_std_to_vec(tiles.tile_coords, out_coords, from_cuda_int3_l);
  export_grid.num_tiles = int(out_coords.size());
  export_grid.tile_coords = std::move(out_coords);
  const int64_t n_vox = export_grid.total_voxels();

  if (export_surf && int64_t(tiles.phi_surface.size()) == n_vox) {
    export_grid.export_scalar_vdb(
        out_vol, flip_names::grid_surface, Span<float>(tiles.phi_surface), sdf_bg, true);
  }
  if (export_vel && int64_t(tiles.vel_u.size()) == n_vox &&
      int64_t(tiles.vel_v.size()) == n_vox && int64_t(tiles.vel_w.size()) == n_vox)
  {
    export_grid.vel[0].reinitialize(n_vox);
    export_grid.vel[1].reinitialize(n_vox);
    export_grid.vel[2].reinitialize(n_vox);
    export_grid.vel[0].as_mutable_span().copy_from(Span<float>(tiles.vel_u));
    export_grid.vel[1].as_mutable_span().copy_from(Span<float>(tiles.vel_v));
    export_grid.vel[2].as_mutable_span().copy_from(Span<float>(tiles.vel_w));
    export_grid.export_mac_velocity_vdb(out_vol, flip_names::grid_vel);
  }
  if (export_press && int64_t(tiles.pressure.size()) == n_vox) {
    export_grid.export_scalar_vdb(
        out_vol, flip_names::grid_pressure, Span<float>(tiles.pressure), 0.0f, false);
  }
  if (export_paired && (export_surf || export_vel)) {
    for (const cuda::FlipCudaCustomFloatChannel &ch : tiles.paired_scalar_tiles) {
      if (int64_t(ch.values.size()) == n_vox) {
        export_grid.export_scalar_vdb(out_vol, ch.name, Span<float>(ch.values), 0.0f, false);
      }
    }
    for (const cuda::FlipCudaCustomVec3Channel &ch : tiles.paired_vec3_tiles) {
      if (int64_t(ch.values.size()) == n_vox) {
        Array<float3> tmp(n_vox);
        for (int64_t i = 0; i < n_vox; ++i) {
          tmp[i] = from_cuda_vec3_l(ch.values[size_t(i)]);
        }
        export_grid.export_vec3_cell_vdb(out_vol, ch.name, tmp.as_span(), float3(0.0f));
      }
    }
  }
}

static bool try_run_cuda_backend(const FlipSolverSettings &settings,
                                 const FlipSparseMacGrid &initial_grid,
                                 const FlipMultiColliderSystem &colliders,
                                 FlipParticleData &particles,
                                 const float effective_frame_dt,
                                 const bool has_prev_nb_surface,
                                 const bool has_prev_nb_vel,
                                 const float sdf_bg,
                                 FlipVolumeOutputs *volumes_out,
                                 FlipSolverStats *stats,
                                 std::string &r_cuda_error)
{
  if (!cuda::flip_solver_cuda_is_available(&r_cuda_error)) {
    return false;
  }

  cuda::FlipCudaSolverConfig cfg = build_cuda_solver_config(
      settings, initial_grid, particles, volumes_out);

  /* Zero-copy particle SoA view directly referencing Blender FlipParticleData spans & alloc hooks. */
  cuda::FlipCudaParticlesIO io_particles;
  auto id_copy = [](const auto &v) { return v; };
  io_particles.host_view.in_positions = make_cuda_span<float3, cuda::FlipCudaVec3>(
      particles.positions.as_span());
  io_particles.host_view.in_velocities = make_cuda_span<float3, cuda::FlipCudaVec3>(
      particles.velocities.as_span());
  io_particles.host_view.in_ids = make_cuda_span<int64_t, int64_t>(particles.ids.as_span());
  io_particles.host_view.in_source_indices = make_cuda_span<int32_t, int32_t>(
      particles.source_indices.as_span());
  io_particles.host_view.in_apic_cx = make_cuda_span<float3, cuda::FlipCudaVec3>(
      particles.apic_cx.as_span());
  io_particles.host_view.in_apic_cy = make_cuda_span<float3, cuda::FlipCudaVec3>(
      particles.apic_cy.as_span());
  io_particles.host_view.in_apic_cz = make_cuda_span<float3, cuda::FlipCudaVec3>(
      particles.apic_cz.as_span());
  io_particles.host_view.in_radii = make_cuda_span<float, float>(particles.radii.as_span());
  io_particles.host_view.in_ages = make_cuda_span<float, float>(particles.ages.as_span());
  io_particles.host_view.in_lives = make_cuda_span<float, float>(particles.lives.as_span());
  io_particles.host_view.in_vorticities = make_cuda_span<float, float>(
      particles.vorticities.as_span());
  io_particles.host_view.in_viscosities = make_cuda_span<float, float>(
      particles.viscosities.as_span());
  io_particles.host_view.in_densities = make_cuda_span<float, float>(
      particles.densities.as_span());
  io_particles.host_view.in_divergences = make_cuda_span<float, float>(
      particles.divergences.as_span());
  io_particles.host_view.in_droplets = make_cuda_span<float, float>(
      particles.droplets.as_span());
  io_particles.host_view.in_underresolved = make_cuda_span<float, float>(
      particles.underresolved.as_span());
  io_particles.host_view.in_ballistics = make_cuda_span<float, float>(
      particles.ballistics.as_span());
  io_particles.host_view.in_rest = make_cuda_span<float3, cuda::FlipCudaVec3>(
      particles.rest.as_span());
  io_particles.host_view.in_rest2 = make_cuda_span<float3, cuda::FlipCudaVec3>(
      particles.rest2.as_span());
  io_particles.host_view.in_custom_forces = make_cuda_span<float3, cuda::FlipCudaVec3>(
      particles.custom_forces.as_span());
  /* A late download or volume export error must leave the CPU retry's input
   * intact. */
  FlipParticleData downloaded;
  io_particles.host_view.output_user_data = &downloaded;
  io_particles.host_view.alloc_out_vec3 = alloc_out_vec3_cb;
  io_particles.host_view.alloc_out_float = alloc_out_float_cb;
  io_particles.host_view.alloc_out_int64 = alloc_out_int64_cb;
  io_particles.host_view.alloc_out_int32 = alloc_out_int32_cb;

  io_particles.paired_floats.resize(size_t(particles.paired_float_channels.size()));
  for (int64_t c = 0; c < particles.paired_float_channels.size(); ++c) {
    io_particles.paired_floats[size_t(c)].name = particles.paired_float_channels[c].name;
    pack_vec_to_std(particles.paired_float_channels[c].values.as_span(),
                    io_particles.paired_floats[size_t(c)].values,
                    id_copy);
  }
  io_particles.paired_vec3s.resize(size_t(particles.paired_vec3_channels.size()));
  for (int64_t c = 0; c < particles.paired_vec3_channels.size(); ++c) {
    io_particles.paired_vec3s[size_t(c)].name = particles.paired_vec3_channels[c].name;
    pack_vec_to_std(particles.paired_vec3_channels[c].values.as_span(),
                    io_particles.paired_vec3s[size_t(c)].values,
                    to_cuda_vec3);
  }
  io_particles.next_id = particles.next_id;
  io_particles.sim_frame = particles.sim_frame;
  io_particles.rest_ratio = particles.rest_ratio;
  io_particles.rest2_ratio = particles.rest2_ratio;
  io_particles.initialized = particles.initialized;

  /* Pack sparse input tiles (NB state, domain, collider VDB, boundary, force, paired channels). */
  cuda::FlipCudaSparseTilesIO input_tiles;
  const bool need_input_tiles = (initial_grid.num_tiles > 0) &&
                                (has_prev_nb_surface || has_prev_nb_vel ||
                                 settings.warm_start_pressure || !initial_grid.implicit_box_domain ||
                                 colliders.has_collision_volume() ||
                                 initial_grid.has_boundary_volumes || initial_grid.has_force_volume);
  if (need_input_tiles) {
    pack_vec_to_std(initial_grid.tile_coords.as_span(), input_tiles.tile_coords, to_cuda_int3);
    if (has_prev_nb_surface) {
      pack_vec_to_std(initial_grid.phi_surface.as_span(), input_tiles.phi_surface, id_copy);
    }
    if (has_prev_nb_vel) {
      pack_vec_to_std(initial_grid.vel[0].as_span(), input_tiles.vel_u, id_copy);
      pack_vec_to_std(initial_grid.vel[1].as_span(), input_tiles.vel_v, id_copy);
      pack_vec_to_std(initial_grid.vel[2].as_span(), input_tiles.vel_w, id_copy);
    }
    if (settings.warm_start_pressure && !initial_grid.pressure.is_empty()) {
      pack_vec_to_std(initial_grid.pressure.as_span(), input_tiles.pressure, id_copy);
    }
    if (!initial_grid.implicit_box_domain && !initial_grid.phi_domain.is_empty()) {
      pack_vec_to_std(initial_grid.phi_domain.as_span(), input_tiles.phi_domain, id_copy);
    }
    if (colliders.has_collision_volume() && colliders.collision_volume() != nullptr) {
      Array<float> col_phi(initial_grid.total_voxels(), sdf_bg);
      Array<float3> col_vel(initial_grid.total_voxels(), float3(0.0f));
      if (initial_grid.import_scalar_vdb(
              colliders.collision_volume(), flip_names::grid_collision, col_phi, sdf_bg))
      {
        pack_vec_to_std(col_phi.as_span(), input_tiles.phi_solid_vdb, id_copy);
      }
      if (initial_grid.import_vec3_cell_vdb(
              colliders.collision_volume(), flip_names::grid_collision_vel, col_vel, float3(0.0f)))
      {
        pack_vec_to_std(col_vel.as_span(), input_tiles.solid_vel_vdb, to_cuda_vec3);
      }
    }
    if (initial_grid.has_boundary_volumes) {
      pack_vec_to_std(initial_grid.phi_source.as_span(), input_tiles.phi_source, id_copy);
      pack_vec_to_std(initial_grid.phi_sink.as_span(), input_tiles.phi_sink, id_copy);
      pack_vec_to_std(initial_grid.phi_velsurface.as_span(), input_tiles.phi_velsurface, id_copy);
      pack_vec_to_std(
          initial_grid.phi_guidingsurface.as_span(), input_tiles.phi_guidingsurface, id_copy);
      pack_vec_to_std(
          initial_grid.phi_pressuresurface.as_span(), input_tiles.phi_pressuresurface, id_copy);
      pack_vec_to_std(
          initial_grid.boundary_vel_cell.as_span(), input_tiles.boundary_vel, to_cuda_vec3);
      pack_vec_to_std(
          initial_grid.boundary_pressure_cell.as_span(), input_tiles.boundary_pressure, id_copy);
    }
    if (initial_grid.has_force_volume && !initial_grid.force_cell.is_empty()) {
      pack_vec_to_std(initial_grid.force_cell.as_span(), input_tiles.force_vec, to_cuda_vec3);
    }
    input_tiles.paired_scalar_tiles.resize(size_t(initial_grid.paired_scalars.size()));
    for (int64_t c = 0; c < initial_grid.paired_scalars.size(); ++c) {
      input_tiles.paired_scalar_tiles[size_t(c)].name = initial_grid.paired_scalars[c].name;
      pack_vec_to_std(initial_grid.paired_scalars[c].data.as_span(),
                      input_tiles.paired_scalar_tiles[size_t(c)].values,
                      id_copy);
    }
    input_tiles.paired_vec3_tiles.resize(size_t(initial_grid.paired_vec3s.size()));
    for (int64_t c = 0; c < initial_grid.paired_vec3s.size(); ++c) {
      input_tiles.paired_vec3_tiles[size_t(c)].name = initial_grid.paired_vec3s[c].name;
      pack_vec_to_std(initial_grid.paired_vec3s[c].data.as_span(),
                      input_tiles.paired_vec3_tiles[size_t(c)].values,
                      to_cuda_vec3);
    }
  }

  /* Pack surface mesh collider payload. */
  cuda::FlipCudaMeshColliderIO mesh_col;
  if (colliders.has_surface_mesh()) {
    const PreparedFlipCollider &pm = colliders.prepared_mesh();
    mesh_col.enabled = pm.enabled;
    mesh_col.animated = pm.animated;
    mesh_col.static_cache_key = colliders.static_cache_key();
    mesh_col.default_thickness = pm.thickness;
    mesh_col.default_friction = pm.friction;
    mesh_col.default_bounce = pm.bounce;
    mesh_col.default_stick = pm.stick;
    mesh_col.default_kill = pm.kill_particles;
    mesh_col.max_speed = pm.max_speed;
    mesh_col.bounds_min = to_cuda_vec3(pm.bounds_min);
    mesh_col.bounds_max = to_cuda_vec3(pm.bounds_max);
    pack_vec_to_std(pm.previous_positions.as_span(), mesh_col.previous_positions, to_cuda_vec3);
    pack_vec_to_std(pm.current_positions.as_span(), mesh_col.current_positions, to_cuda_vec3);
    pack_vec_to_std(pm.vertex_velocities.as_span(), mesh_col.vertex_velocities, to_cuda_vec3);
    pack_vec_to_std(pm.triangles.as_span(), mesh_col.triangles, to_cuda_int3);
    pack_vec_to_std(pm.tri_friction.as_span(), mesh_col.tri_friction, id_copy);
    pack_vec_to_std(pm.tri_bounce.as_span(), mesh_col.tri_bounce, id_copy);
    pack_vec_to_std(pm.tri_stick.as_span(), mesh_col.tri_stick, id_copy);
    pack_vec_to_std(pm.tri_thickness.as_span(), mesh_col.tri_thickness, id_copy);
    pack_vec_to_std(pm.tri_kill.as_span(), mesh_col.tri_kill, id_copy);
  }

  cuda::FlipCudaSparseTilesIO output_tiles;
  cuda::FlipCudaStepStats cuda_stats{};
  const bool ok = cuda::flip_solver_cuda_step(cfg,
                                              effective_frame_dt,
                                              io_particles,
                                              need_input_tiles ? &input_tiles : nullptr,
                                              mesh_col.enabled ? &mesh_col : nullptr,
                                              (cfg.export_surface_tiles || cfg.export_velocity_tiles ||
                                               cfg.export_pressure_tiles) ?
                                                  &output_tiles :
                                                  nullptr,
                                              &cuda_stats,
                                              r_cuda_error);
  if (!ok) {
    return false;
  }

  if (cfg.export_cpu_pointcloud) {
    downloaded.custom_forces = std::move(particles.custom_forces);
    particles = std::move(downloaded);
  }
  particles.paired_float_channels.resize(int64_t(io_particles.paired_floats.size()));
  for (size_t c = 0; c < io_particles.paired_floats.size(); ++c) {
    particles.paired_float_channels[int64_t(c)].name = io_particles.paired_floats[c].name;
    unpack_std_to_vec(io_particles.paired_floats[c].values,
                      particles.paired_float_channels[int64_t(c)].values,
                      id_copy);
  }
  particles.paired_vec3_channels.resize(int64_t(io_particles.paired_vec3s.size()));
  for (size_t c = 0; c < io_particles.paired_vec3s.size(); ++c) {
    particles.paired_vec3_channels[int64_t(c)].name = io_particles.paired_vec3s[c].name;
    unpack_std_to_vec(io_particles.paired_vec3s[c].values,
                      particles.paired_vec3_channels[int64_t(c)].values,
                      from_cuda_vec3);
  }
  particles.next_id = io_particles.next_id;
  particles.sim_frame = io_particles.sim_frame + 1;
  particles.rest_ratio = io_particles.rest_ratio;
  particles.rest2_ratio = io_particles.rest2_ratio;
  particles.initialized = true;
  particles.resident_handle = cuda_stats.resident_handle;

  /* Export GPU output tiles to OpenVDB if requested. */
  if (volumes_out != nullptr && volumes_out->output_volume != nullptr &&
      !output_tiles.tile_coords.empty())
  {
    ScopedPerformanceTimer vdb_timer(stats ? &stats->performance.vdb_io_ms : nullptr);
    export_cuda_tiles_to_volume(initial_grid,
                                output_tiles,
                                settings.closed_bounds_mask,
                                cfg.export_surface_tiles,
                                cfg.export_velocity_tiles,
                                cfg.export_pressure_tiles,
                                settings.enable_narrow_band,
                                sdf_bg,
                                *volumes_out->output_volume);
  }

  if (stats != nullptr) {
    stats->gpu_used = true;
    stats->gpu_fallback = false;
    stats->resident_handle = cuda_stats.resident_handle;
    stats->particle_count = cfg.export_cpu_pointcloud ?
                                int(particles.positions.size()) :
                                (cuda_stats.resident_handle ?
                                     cuda::flip_cuda_resident_get_meta(
                                         *cuda_stats.resident_handle)
                                         .particle_count :
                                     0);
    stats->active_tiles = cuda_stats.active_tiles;
    stats->fluid_cells = cuda_stats.fluid_cells;
    stats->narrow_band_cells = cuda_stats.narrow_band_cells;
    stats->internal_substeps = cuda_stats.internal_substeps;
    stats->particles_seeded = cuda_stats.particles_seeded;
    stats->particles_culled = cuda_stats.particles_culled;
    stats->particles_killed_sink = cuda_stats.particles_killed_sink;
    stats->particles_killed_domain = cuda_stats.particles_killed_domain;
    stats->particles_killed_droplet = cuda_stats.particles_killed_droplet;
    stats->droplet_count = cuda_stats.droplet_count;
    stats->collider_particles_projected = cuda_stats.collider_particles_projected;
    stats->pressure_iterations = cuda_stats.pressure_iterations;
    stats->pressure_relative_residual = cuda_stats.pressure_relative_residual;
    stats->mean_div_before = cuda_stats.mean_div_before;
    stats->mean_div_after = cuda_stats.mean_div_after;
    stats->max_div_before = cuda_stats.max_div_before;
    stats->max_div_after = cuda_stats.max_div_after;
    stats->viscosity_iterations = cuda_stats.viscosity_iterations;
    stats->viscosity_relative_residual = cuda_stats.viscosity_relative_residual;
    stats->pressure_converged = cuda_stats.pressure_converged;
    stats->viscosity_converged = cuda_stats.viscosity_converged;
    stats->pressure_breakdown = cuda_stats.pressure_breakdown;
    stats->viscosity_breakdown = cuda_stats.viscosity_breakdown;
    stats->cfl_clamped = cuda_stats.cfl_clamped;
    stats->collider_cfl_clamped = cuda_stats.collider_cfl_clamped;
    stats->particle_undersampled = cuda_stats.particle_undersampled;
    stats->grid_x = initial_grid.domain_max_cell.x - initial_grid.domain_min_cell.x;
    stats->grid_y = initial_grid.domain_max_cell.y - initial_grid.domain_min_cell.y;
    stats->grid_z = initial_grid.domain_max_cell.z - initial_grid.domain_min_cell.z;

    stats->performance.gpu_ms = cuda_stats.gpu_total_ms;
    stats->performance.particle_binning_ms = cuda_stats.particle_binning_ms;
    stats->performance.separation_ms = cuda_stats.separation_ms;
    stats->performance.narrow_band_ms = cuda_stats.narrow_band_ms;
    stats->performance.reseeding_ms = cuda_stats.reseeding_ms;
    stats->performance.collider_ms = cuda_stats.collider_ms;
    stats->performance.p2g_ms = cuda_stats.p2g_ms;
    stats->performance.extrapolation_ms = cuda_stats.extrapolation_ms;
    stats->performance.gravity_ms = cuda_stats.gravity_ms;
    stats->performance.surface_tension_ms = cuda_stats.surface_tension_ms;
    stats->performance.viscosity_ms = cuda_stats.viscosity_ms;
    stats->performance.pressure_build_ms = cuda_stats.pressure_build_ms;
    stats->performance.pressure_solve_ms = cuda_stats.pressure_solve_ms;
    stats->performance.pressure_project_ms = cuda_stats.pressure_project_ms;
    stats->performance.g2p_ms = cuda_stats.g2p_ms;
    stats->performance.advection_ms = cuda_stats.advection_ms;
    stats->performance.grid_advection_ms = cuda_stats.grid_advection_ms;
  }

  if (std::getenv("BLENDER_FLIP_PROFILE") != nullptr) {
    std::fprintf(stderr,
                 "[FLIP GPU Cache] key=0x%llx frame=%.2f hit_pt=%d hit_col=%d hit_grid=%d\n",
                 static_cast<unsigned long long>(cfg.solver_cache_key),
                 cfg.sim_frame,
                 int(cuda_stats.cache_hit_particles),
                 int(cuda_stats.cache_hit_collider),
                 int(cuda_stats.cache_hit_grid));
  }

  return true;
}
#endif

}  // namespace

/* -------------------------------------------------------------------- */
/** \name Public FLIP Solver Entry Points
 * \{ */

bool flip_solver_step(const FlipSolverSettings &settings,
                      FlipParticleData &particles,
                      const float frame_dt,
                      const FlipColliderInput *collider,
                      const FlipVolumeInputs *volumes_in,
                      FlipVolumeOutputs *volumes_out,
                      FlipSolverStats *stats,
                      std::string &r_error)
{
  r_error.clear();
  if (stats != nullptr) {
    *stats = FlipSolverStats{};
  }
  const timeit::TimePoint step_t0 = timeit::Clock::now();
  ScopedPerformanceTimer total_timer(stats ? &stats->performance.total_ms : nullptr);

  if (!std::isfinite(frame_dt) || frame_dt < 0.0f) {
    r_error = "FLIP solver received invalid negative or non-finite delta time.";
    return false;
  }

  const float effective_frame_dt = frame_dt * std::max(0.0f, settings.time_scale);
  if (!settings.use_gpu && particles.positions.is_empty() &&
      particles.resident_handle != nullptr && effective_frame_dt > 1.0e-9f)
  {
    std::string mat_err;
    if (!flip_resident_fluid_materialize_particles(
            *particles.resident_handle, true, particles, mat_err))
    {
      r_error = mat_err.empty() ? "FLIP: failed materializing resident particles for CPU path" :
                                  mat_err;
      return false;
    }
  }
  if (particles.velocities.size() != particles.positions.size()) {
    particles.velocities.resize(particles.positions.size(), float3(0.0f));
  }

  /* Sanitize input particle vectors & initialize monotonic IDs / source indices / APIC buffers. */
  const int64_t initial_n = particles.positions.size();
  if (initial_n > 0) {
    const float3 domain_center = 0.5f * (settings.domain_min + settings.domain_max);
    threading::parallel_for(IndexRange(initial_n), 4096, [&](const IndexRange range) {
      for (const int64_t i : range) {
        if (!is_finite_vec3(particles.positions[i])) {
          particles.positions[i] = domain_center;
        }
        if (!is_finite_vec3(particles.velocities[i])) {
          particles.velocities[i] = float3(0.0f);
        }
      }
    });
  }

  if (settings.enable_id) {
    if (particles.ids.size() != initial_n) {
      const int64_t old_sz = particles.ids.size();
      particles.ids.resize(initial_n);
      for (int64_t i = old_sz; i < initial_n; ++i) {
        particles.ids[i] = particles.next_id++;
      }
    }
    if (!particles.ids.is_empty()) {
      const int64_t max_id = threading::parallel_reduce(
          particles.ids.index_range(),
          8192,
          particles.next_id - 1,
          [&](const IndexRange range, int64_t cur_max) {
            for (const int64_t i : range) {
              if (particles.ids[i] > cur_max) {
                cur_max = particles.ids[i];
              }
            }
            return cur_max;
          },
          [](const int64_t a, const int64_t b) { return std::max(a, b); });
      particles.next_id = std::max(particles.next_id, max_id + 1);
    }
  }

  if (particles.source_indices.size() != initial_n) {
    particles.source_indices.resize(initial_n);
    for (int64_t i = 0; i < initial_n; ++i) {
      particles.source_indices[i] = int(i);
    }
  }

  const bool need_apic_bootstrap = (settings.velocity_transfer == FlipVelocityTransfer::APIC) &&
                                   (initial_n > 0) && particles.apic_cx.is_empty();

  /* Preserve empty `apic_cx/cy/cz` when `need_apic_bootstrap` is true so both the CUDA backend
   * (`io_particles.apic_cx.empty()`) and the CPU substep bootstrap detect Step-0 APIC init 1:1. */
  if (settings.velocity_transfer == FlipVelocityTransfer::APIC && !need_apic_bootstrap) {
    if (particles.apic_cx.size() != initial_n) {
      particles.apic_cx.resize(initial_n, float3(0.0f));
    }
    if (particles.apic_cy.size() != initial_n) {
      particles.apic_cy.resize(initial_n, float3(0.0f));
    }
    if (particles.apic_cz.size() != initial_n) {
      particles.apic_cz.resize(initial_n, float3(0.0f));
    }
  }

  if (effective_frame_dt <= 1.0e-9f) {
#ifdef WITH_FLIP_CUDA
    if (settings.use_gpu && settings.solver_cache_key != 0ULL) {
      const float reset_frame = (settings.sim_frame != 0.0f || particles.sim_frame == 0) ?
                                    settings.sim_frame :
                                    float(particles.sim_frame);
      cuda::flip_solver_cuda_reset_cache_key(
          settings.solver_cache_key, reset_frame, !settings.use_persistent_cache);
    }
#endif
    if (stats != nullptr) {
      stats->particle_count = int(initial_n);
    }
    return true;
  }

  const bool has_state_vol = (volumes_in != nullptr && volumes_in->state_volume != nullptr);
  const bool has_domain_vol = (volumes_in != nullptr && volumes_in->domain_volume != nullptr);
  const bool has_boundary_vol = (volumes_in != nullptr && volumes_in->boundary_volume != nullptr);
  const bool has_force_vol = (volumes_in != nullptr && volumes_in->force_volume != nullptr);

  const int64_t res_n =
      (initial_n == 0 && particles.resident_handle != nullptr) ?
          int64_t(flip_resident_fluid_get_info(*particles.resident_handle).particle_count) :
          0;
  if (initial_n == 0 && res_n == 0 && !has_boundary_vol && !settings.enable_waterline &&
      !(settings.enable_narrow_band && has_state_vol))
  {
    particles.sim_frame += 1;
    particles.initialized = true;
    return true;
  }

  const float voxel_size = std::max(settings.effective_cell_size(), 1.0e-4f);
  const float sdf_bg = std::max(4.5f, settings.narrow_band_width + 3.0f) * voxel_size;

  /* Prepare multi-collider system (mesh BVH keyframes + collision VDBs). */
  FlipMultiColliderSystem colliders;
  {
    ScopedPerformanceTimer col_timer(stats ? &stats->performance.collider_ms : nullptr);
    if (!colliders.prepare(collider, effective_frame_dt, voxel_size, stats, r_error)) {
      return false;
    }
  }

  /* Configure sparse tile grid transform & register paired Narrow-Band channels. */
  FlipSparseMacGrid grid;
  grid.configure_transform(voxel_size,
                           settings.domain_min,
                           settings.domain_max,
                           settings.closed_bounds_mask,
                           settings.implicit_box_domain && !has_domain_vol);
  for (const FlipCustomFloatChannel &pch : particles.paired_float_channels) {
    FlipGridScalarChannel gch;
    gch.name = pch.name;
    gch.background = 0.0f;
    grid.paired_scalars.append(std::move(gch));
  }
  for (const FlipCustomVec3Channel &pch : particles.paired_vec3_channels) {
    FlipGridVec3Channel gch;
    gch.name = pch.name;
    gch.background = float3(0.0f);
    grid.paired_vec3s.append(std::move(gch));
  }

  const int halo_voxels = std::max(
                              {settings.extrapolation_layers,
                               settings.enable_narrow_band ?
                                   int(std::ceil(settings.narrow_band_width)) + 2 :
                                   2,
                               4}) +
                          2;
  const int dilation_tiles = std::clamp((halo_voxels + 7) / 8, 1, 2);

  bool has_prev_nb_surface = false;
  bool has_prev_nb_vel = false;
  bool cpu_grid_full_initialized = false;

  const auto ensure_cpu_sparse_grid = [&](const bool for_gpu_external_vdbs_only,
                                          const bool include_state_volume) {
    if (!for_gpu_external_vdbs_only && cpu_grid_full_initialized) {
      return;
    }
    if (!for_gpu_external_vdbs_only) {
      cpu_grid_full_initialized = true;
    }
    ScopedPerformanceTimer vdb_timer(stats ? &stats->performance.vdb_io_ms : nullptr);
    Vector<int3> seed_tiles;
    if (!settings.dynamic_resize) {
      append_box_tiles(grid, grid.domain_min, grid.domain_max, seed_tiles);
    }
    else {
      if (!for_gpu_external_vdbs_only || colliders.has_collision_volume() || has_force_vol) {
        if (!particles.positions.is_empty()) {
          gather_particle_and_swept_tiles(grid, particles, effective_frame_dt, seed_tiles);
        }
#ifdef WITH_FLIP_CUDA
        else if (particles.resident_handle != nullptr) {
          cuda::FlipCudaSparseTilesIO tile_io;
          std::string t_err;
          if (cuda::flip_cuda_resident_materialize_tiles(
                  *particles.resident_handle, tile_io, false, false, false, t_err))
          {
            for (const cuda::FlipCudaInt3 &tc : tile_io.tile_coords) {
              seed_tiles.append(int3(tc.x, tc.y, tc.z));
            }
          }
        }
#endif
      }
      if (include_state_volume && has_state_vol) {
        grid.gather_active_vdb_tiles(
            volumes_in->state_volume, flip_names::grid_surface, seed_tiles);
        grid.gather_active_vdb_tiles(volumes_in->state_volume, flip_names::grid_vel, seed_tiles);
      }
      if (has_boundary_vol) {
        grid.gather_active_vdb_tiles(
            volumes_in->boundary_volume, flip_names::grid_source, seed_tiles);
        grid.gather_active_vdb_tiles(
            volumes_in->boundary_volume, flip_names::grid_sink, seed_tiles);
        grid.gather_active_vdb_tiles(
            volumes_in->boundary_volume, flip_names::grid_vel_surface, seed_tiles);
        grid.gather_active_vdb_tiles(
            volumes_in->boundary_volume, flip_names::grid_pressure_surface, seed_tiles);
      }
      if (has_domain_vol && !settings.implicit_box_domain) {
        grid.gather_active_vdb_tiles(
            volumes_in->domain_volume, flip_names::grid_domain, seed_tiles);
      }
      if (for_gpu_external_vdbs_only && colliders.has_collision_volume() &&
          colliders.collision_volume() != nullptr)
      {
        grid.gather_active_vdb_tiles(
            colliders.collision_volume(), flip_names::grid_collision, seed_tiles);
      }
      if (!for_gpu_external_vdbs_only) {
        gather_waterline_tiles(grid, settings, seed_tiles);
      }
    }

    grid.activate_tiles(seed_tiles,
                        dilation_tiles,
                        has_boundary_vol || (!for_gpu_external_vdbs_only && settings.enable_waterline),
                        has_force_vol,
                        std::max(settings.density, 1.0e-3f),
                        std::max(0.0f, settings.viscosity),
                        sdf_bg);

    if (include_state_volume && has_state_vol) {
      has_prev_nb_surface = grid.import_scalar_vdb(
          volumes_in->state_volume, flip_names::grid_surface, grid.phi_surface, sdf_bg);
      has_prev_nb_vel = grid.import_mac_velocity_vdb(volumes_in->state_volume,
                                                     flip_names::grid_vel);
      if (settings.warm_start_pressure) {
        grid.import_scalar_vdb(
            volumes_in->state_volume, flip_names::grid_pressure, grid.pressure, 0.0f);
      }
      for (FlipGridScalarChannel &ch : grid.paired_scalars) {
        grid.import_scalar_vdb(volumes_in->state_volume, ch.name, ch.data, ch.background);
      }
      for (FlipGridVec3Channel &ch : grid.paired_vec3s) {
        grid.import_vec3_cell_vdb(volumes_in->state_volume, ch.name, ch.data, ch.background);
      }
    }

    populate_boundary_and_aux_fields(grid, volumes_in, settings, sdf_bg);
  };

  /* Dispatch to full-parity CUDA 12.8 GPU backend when requested and available.
   * Skip importing OpenVDB state_volume when grid state is already VRAM-resident (`grid_cache_hit`),
   * and skip CPU sparse grid allocation altogether when no dynamic external VDB inputs exist. */
  std::string fallback_reason;
  if (settings.use_gpu) {
#ifdef WITH_FLIP_CUDA
    bool gpu_resident_cache_hit = false;
    if (has_state_vol && settings.use_persistent_cache && settings.solver_cache_key != 0ULL) {
      const cuda::FlipCudaSolverConfig pre_cfg = build_cuda_solver_config(
          settings, grid, particles, volumes_out);
      cuda::FlipCudaParticlesIO pre_pt;
      pre_pt.host_view.in_positions = make_cuda_span<float3, cuda::FlipCudaVec3>(
          particles.positions.as_span());
      pre_pt.host_view.in_velocities = make_cuda_span<float3, cuda::FlipCudaVec3>(
          particles.velocities.as_span());
      pre_pt.host_view.in_ids = make_cuda_span<int64_t, int64_t>(particles.ids.as_span());
      pre_pt.paired_floats.resize(size_t(particles.paired_float_channels.size()));
      pre_pt.paired_vec3s.resize(size_t(particles.paired_vec3_channels.size()));
      gpu_resident_cache_hit = cuda::flip_solver_cuda_can_reuse_resident_grid(pre_cfg, pre_pt);
    }
    const bool need_state_for_gpu = has_state_vol && !gpu_resident_cache_hit;
    const bool need_external_vdb_for_gpu =
        need_state_for_gpu || has_boundary_vol ||
        (has_domain_vol && !settings.implicit_box_domain) ||
        (colliders.has_collision_volume() && colliders.collision_volume() != nullptr) ||
        has_force_vol;
    if (need_external_vdb_for_gpu) {
      ensure_cpu_sparse_grid(true, need_state_for_gpu);
    }

    std::string &cuda_error = fallback_reason;
    if (try_run_cuda_backend(settings,
                             grid,
                             colliders,
                             particles,
                             effective_frame_dt,
                             has_prev_nb_surface,
                             has_prev_nb_vel,
                             sdf_bg,
                             volumes_out,
                             stats,
                             cuda_error))
    {
      if (std::getenv("BLENDER_FLIP_PROFILE") != nullptr && stats != nullptr) {
        const double log_total_ms =
            std::chrono::duration<double, std::milli>(timeit::Clock::now() - step_t0).count();
        std::fprintf(stderr,
                     "[FLIP GPU] frame=%d particles=%d tiles=%d substeps=%d p_iter=%d total=%.2fms "
                     "(gpu=%.2fms)\n",
                     particles.sim_frame,
                     stats->particle_count,
                     stats->active_tiles,
                     stats->internal_substeps,
                     stats->pressure_iterations,
                     log_total_ms,
                     stats->performance.gpu_ms);
        std::fflush(stderr);
      }
      return true;
    }
    if (cuda_error.empty()) {
      cuda_error = "CUDA step failed";
    }
    if (settings.use_persistent_cache && settings.solver_cache_key != 0) {
      cuda::flip_solver_cuda_reset_cache_key(settings.solver_cache_key,
                                             settings.sim_frame, false);
    }
    if (stats != nullptr) {
      stats->gpu_fallback = true;
    }
    if (std::getenv("BLENDER_FLIP_PROFILE") != nullptr && !cuda_error.empty()) {
      std::fprintf(stderr,
                   "[FLIP GPU Fallback] frame=%d reason=%s\n",
                   particles.sim_frame,
                   cuda_error.c_str());
      std::fflush(stderr);
    }
#else
    fallback_reason = "CUDA support disabled at build time";
    if (stats != nullptr) {
      stats->gpu_fallback = true;
    }
    if (std::getenv("BLENDER_FLIP_PROFILE") != nullptr) {
      std::fprintf(stderr, "[FLIP GPU Fallback] frame=%d reason=WITH_FLIP_CUDA disabled\n", particles.sim_frame);
      std::fflush(stderr);
    }
#endif
  }

#ifdef WITH_FLIP_CUDA
  if (particles.positions.is_empty() && particles.resident_handle != nullptr) {
    std::string mat_err;
    if (!flip_resident_fluid_materialize_particles(
            *particles.resident_handle, true, particles, mat_err))
    {
      r_error = mat_err.empty() ? "FLIP: failed materializing resident particles for CPU fallback" :
                                  mat_err;
      return false;
    }
  }
#endif

  /* Lazily activate full CPU sparse grid ONLY when executing CPU backend or GPU fallback. */
  ensure_cpu_sparse_grid(false, has_state_vol);
#ifdef WITH_FLIP_CUDA
  if (settings.enable_narrow_band && !has_state_vol && particles.resident_handle != nullptr) {
    cuda::FlipCudaSparseTilesIO nb_tiles;
    std::string tile_err;
    if (cuda::flip_cuda_resident_materialize_tiles(
            *particles.resident_handle,
            nb_tiles,
            true,
            true,
            settings.warm_start_pressure,
            tile_err) &&
        !nb_tiles.tile_coords.empty())
    {
      Volume *tmp_state_vol = BKE_id_new_nomain<Volume>("FLIP Fallback NB Volume");
      export_cuda_tiles_to_volume(grid,
                                  nb_tiles,
                                  settings.closed_bounds_mask,
                                  true,
                                  true,
                                  settings.warm_start_pressure,
                                  true,
                                  sdf_bg,
                                  *tmp_state_vol);
      has_prev_nb_surface = grid.import_scalar_vdb(
          tmp_state_vol, flip_names::grid_surface, grid.phi_surface, sdf_bg);
      has_prev_nb_vel = grid.import_mac_velocity_vdb(tmp_state_vol, flip_names::grid_vel);
      if (settings.warm_start_pressure) {
        grid.import_scalar_vdb(tmp_state_vol, flip_names::grid_pressure, grid.pressure, 0.0f);
      }
      BKE_id_free(nullptr, tmp_state_vol);
    }
  }
#endif

  if (particles.custom_forces.size() == particles.positions.size() && effective_frame_dt > 0.0f) {
    const float dt_f = effective_frame_dt;
    threading::parallel_for(IndexRange(particles.positions.size()), 4096, [&](const IndexRange r) {
      for (const int64_t p : r) {
        particles.velocities[p] += particles.custom_forces[p] * dt_f;
      }
    });
  }

  /* CPU TBB Adaptive CFL Substep Loop (`Dop/flipsolver::2.0` Stage 00–06). */
  if (settings.velocity_transfer == FlipVelocityTransfer::APIC && !particles.positions.is_empty()) {
    const int64_t cpu_n = particles.positions.size();
    if (particles.apic_cx.size() != cpu_n) {
      particles.apic_cx.resize(cpu_n, float3(0.0f));
    }
    if (particles.apic_cy.size() != cpu_n) {
      particles.apic_cy.resize(cpu_n, float3(0.0f));
    }
    if (particles.apic_cz.size() != cpu_n) {
      particles.apic_cz.resize(cpu_n, float3(0.0f));
    }
  }
  const int min_sub = std::clamp(settings.min_substeps, 1, 128);
  const int max_sub = std::clamp(std::max(min_sub, settings.max_substeps), 1, 128);
  const float max_dt_sub = effective_frame_dt / float(min_sub);
  const float min_dt_sub = effective_frame_dt / float(max_sub);

  FlipParticleGridBins bins;
  float t_accum = 0.0f;
  int substep_idx = 0;

  while (t_accum < effective_frame_dt - 1.0e-7f && substep_idx < max_sub) {
    float dt_sub = max_dt_sub;
    if (settings.adaptive_substeps) {
      const float fluid_max_speed = compute_max_fluid_speed(
          particles, grid, settings.enable_narrow_band && has_prev_nb_vel);
      const float col_max_speed = colliders.is_enabled() ? colliders.max_speed() : 0.0f;
      const float u_max = std::max(fluid_max_speed, col_max_speed);
      const float cfl_val = std::max(settings.cfl_number, 0.05f);
      if (u_max > 1.0e-5f) {
        const float cfl_dt = cfl_val * grid.dx / u_max;
        if (cfl_dt < min_dt_sub && stats != nullptr) {
          stats->cfl_clamped = true;
          if (col_max_speed >= fluid_max_speed) {
            stats->collider_cfl_clamped = true;
          }
        }
        dt_sub = std::clamp(cfl_dt, min_dt_sub, max_dt_sub);
      }
      /* Brackbill capillary wave CFL stability bound when surface tension is active (`T09`). */
      if (settings.surface_tension > 0.0f) {
        const float dx_c = grid.dx;
        const float cap_dt = 0.5f *
                             std::sqrt(std::max(settings.density, 1.0e-3f) * dx_c * dx_c * dx_c /
                                       (2.0f * 3.14159265f * settings.surface_tension));
        if (cap_dt < min_dt_sub && stats != nullptr) {
          stats->cfl_clamped = true;
        }
        dt_sub = std::clamp(std::min(dt_sub, cap_dt), min_dt_sub, max_dt_sub);
      }
    }
    if (substep_idx == max_sub - 1 || t_accum + dt_sub >= effective_frame_dt - 1.0e-6f) {
      dt_sub = effective_frame_dt - t_accum;
    }
    if (dt_sub <= 1.0e-9f) {
      break;
    }

    const float alpha_end = std::clamp((t_accum + dt_sub) / effective_frame_dt, 0.0f, 1.0f);
    const bool is_first_substep = (substep_idx == 0);
    const uint32_t step_seed = settings.random_seed ^
                               uint32_t(particles.sim_frame * 1315423911u) ^
                               uint32_t(substep_idx * 2654435761u);

    /* [Stage 00: REST] Periodic dual rest coordinates. */
    flip_update_rest_attributes(particles, settings, is_first_substep);

    /* Advance animated collider keyframe to substep end fraction `alpha_end`. */
    if (colliders.is_enabled()) {
      ScopedPerformanceTimer col_timer(stats ? &stats->performance.collider_ms : nullptr);
      if (!colliders.update_substep(alpha_end, r_error)) {
        return false;
      }
    }

    /* [Stage 01: PARTICLE FORCES & SEPARATION] */
    {
      ScopedPerformanceTimer sep_timer(stats ? &stats->performance.separation_ms : nullptr);
      flip_separate_particles_jacobi(
          particles, settings, colliders.is_enabled() ? &colliders : nullptr);
    }
    {
      ScopedPerformanceTimer grav_timer(stats ? &stats->performance.gravity_ms : nullptr);
      flip_apply_particle_forces_and_aging(
          particles, grid.has_force_volume ? &grid : nullptr, settings, dt_sub);
    }

    /* [Stage 02: VOLUME SETUP, NARROW BAND & P2G] */
    if (settings.enable_narrow_band && has_prev_nb_vel) {
      ScopedPerformanceTimer grav_timer(stats ? &stats->performance.gravity_ms : nullptr);
      flip_apply_narrowband_volume_forces(grid, settings, dt_sub);
    }

    /* Dynamic tile rebuild on subsequent substeps so moving splashes never exit active tiles. */
    if (!is_first_substep && settings.dynamic_resize) {
      ScopedPerformanceTimer nb_timer(stats ? &stats->performance.narrow_band_ms : nullptr);
      Vector<int3> sub_seeds;
      gather_particle_and_swept_tiles(grid, particles, dt_sub, sub_seeds);
      if (settings.enable_narrow_band && has_prev_nb_surface) {
        gather_active_nb_surface_tiles(grid, sub_seeds);
      }
      if (has_boundary_vol) {
        grid.gather_active_vdb_tiles(
            volumes_in->boundary_volume, flip_names::grid_source, sub_seeds);
        grid.gather_active_vdb_tiles(
            volumes_in->boundary_volume, flip_names::grid_sink, sub_seeds);
        grid.gather_active_vdb_tiles(
            volumes_in->boundary_volume, flip_names::grid_vel_surface, sub_seeds);
        grid.gather_active_vdb_tiles(
            volumes_in->boundary_volume, flip_names::grid_pressure_surface, sub_seeds);
      }
      gather_waterline_tiles(grid, settings, sub_seeds);
      grid.rebuild_preserving_fields(sub_seeds,
                                     dilation_tiles,
                                     has_boundary_vol || settings.enable_waterline,
                                     has_force_vol,
                                     std::max(settings.density, 1.0e-3f),
                                     std::max(0.0f, settings.viscosity),
                                     sdf_bg);
      populate_boundary_and_aux_fields(grid, volumes_in, settings, sdf_bg);
    }

    {
      ScopedPerformanceTimer bin_timer(stats ? &stats->performance.particle_binning_ms : nullptr);
      bins.build(grid, particles.positions.as_span());
    }

    {
      ScopedPerformanceTimer nb_timer(stats ? &stats->performance.narrow_band_ms : nullptr);
      flip_build_surface_and_narrowband(grid, particles, bins, settings, has_prev_nb_surface);
    }

    if (colliders.is_enabled()) {
      ScopedPerformanceTimer col_timer(stats ? &stats->performance.collider_ms : nullptr);
      colliders.rasterize_to_sparse_grid(grid);
    }
    else {
      grid.phi_solid.fill(sdf_bg);
      grid.solid_vel_cell.fill(float3(0.0f));
      for (int a = 0; a < 3; ++a) {
        grid.solid_vel[a].fill(0.0f);
      }
    }

    {
      ScopedPerformanceTimer p2g_timer(stats ? &stats->performance.p2g_ms : nullptr);
      if (is_first_substep && need_apic_bootstrap) {
        flip_bootstrap_initial_apic_affines(grid, particles, bins, settings);
      }
      flip_p2g_transfer(grid, particles, bins, settings, has_prev_nb_vel);
      if (settings.vorticity_confinement > 0.0f) {
        flip_apply_vorticity_confinement(grid, settings.vorticity_confinement, dt_sub);
      }
    }

    /* [Stage 03: VARIATIONAL SOLVE — CUT-CELL, SURFACE TENSION, STICK, VISCOSITY, PRESSURE] */
    {
      ScopedPerformanceTimer pb_timer(stats ? &stats->performance.pressure_build_ms : nullptr);
      flip_compute_cutcell_and_surface_weights(grid, settings.surface_extrapolation);
    }

    if (settings.surface_tension > 0.0f) {
      ScopedPerformanceTimer st_timer(stats ? &stats->performance.surface_tension_ms : nullptr);
      flip_compute_surface_tension_pressure(
          grid, settings.surface_tension, settings.curvature_blur, settings.curvature_blur_radius);
    }
    else {
      grid.surface_pressure.fill(0.0f);
    }

    if (settings.enable_stick && colliders.is_enabled()) {
      ScopedPerformanceTimer col_timer(stats ? &stats->performance.collider_ms : nullptr);
      flip_apply_stick_on_collision(
          grid, settings.stick_scale, settings.stick_cells, settings.stick_bias);
    }

    /* Stage 03d: Variational Coupled Implicit Viscosity (with optional pre-projection). */
    grid.visc_pressure.fill(0.0f);
    if (has_active_viscosity(settings, particles)) {
      ScopedPerformanceTimer visc_timer(stats ? &stats->performance.viscosity_ms : nullptr);
      FlipViscositySolveResult visc_res{};
      FlipPressureSolveResult pre_proj_res{};
      if (!flip_solve_variational_viscosity(
              grid, settings, dt_sub, visc_res, &pre_proj_res, r_error))
      {
        return false;
      }
      if (stats != nullptr && visc_res.active) {
        stats->viscosity_iterations = visc_res.iterations;
        stats->viscosity_relative_residual = visc_res.relative_residual;
        stats->viscosity_converged = stats->viscosity_converged && visc_res.converged;
        stats->viscosity_breakdown = stats->viscosity_breakdown || visc_res.breakdown;
      }
    }

    /* Stage 03e: Variational Cut-Cell GFM Pressure Projection (MG-PCG / Jacobi-PCG). */
    {
      ScopedPerformanceTimer ps_timer(stats ? &stats->performance.pressure_solve_ms : nullptr);
      flip_enforce_domain_and_guiding_boundaries(grid, settings, false, true);
      FlipPressureSolveResult press_res{};
      if (!flip_solve_variational_pressure(
              grid, settings, dt_sub, false, settings.warm_start_pressure, press_res, r_error))
      {
        return false;
      }
      if (stats != nullptr) {
        stats->pressure_iterations = press_res.iterations;
        stats->pressure_relative_residual = press_res.relative_residual;
        stats->mean_div_before = press_res.mean_div_before;
        stats->mean_div_after = press_res.mean_div_after;
        stats->max_div_before = press_res.max_div_before;
        stats->max_div_after = press_res.max_div_after;
        stats->pressure_converged = stats->pressure_converged && press_res.converged;
        stats->pressure_breakdown = stats->pressure_breakdown || press_res.breakdown;
      }
    }

    /* Stage 03f: Wavefront MAC Velocity Extrapolation & Guiding/Collision Enforcement. */
    {
      ScopedPerformanceTimer ext_timer(stats ? &stats->performance.extrapolation_ms : nullptr);
      /* Preserve `grid.face_valid` set by `flip_solve_variational_pressure` Step 10 so
       * unprojected faces (air, isolated droplets, and carved pressure-boundary interiors)
       * receive wavefront-extrapolated velocities instead of keeping stale gravity velocities. */
      const int extrap_layers = std::max(
          settings.extrapolation_layers,
          settings.auto_extrapolate_cfl ? (int(std::ceil(1.25f * settings.cfl_number)) + 2) : 0);
      flip_extrapolate_mac_velocity(
          grid,
          extrap_layers,
          colliders.is_enabled(),
          settings.velocity_transfer == FlipVelocityTransfer::APIC);
      /* Keep `enforce_variational_solid = false` post-extrapolation so solid-halo faces filled by
       * `into_solids_first` are not zeroed back out before Quadratic B-Spline G2P (`T05`). */
      flip_enforce_domain_and_guiding_boundaries(grid, settings, true, false);
    }

    /* [Stage 04: PARTICLE UPDATES — RESEEDING, DROPLETS, G2P & VORTICITY] */
    {
      ScopedPerformanceTimer reseed_timer(stats ? &stats->performance.reseeding_ms : nullptr);
      flip_reseed_and_source_particles(grid, particles, bins, settings, step_seed, stats);
    }
    {
      ScopedPerformanceTimer g2p_timer(stats ? &stats->performance.g2p_ms : nullptr);
      flip_g2p_and_attributes(grid, particles, bins, settings, dt_sub, stats);
    }

    /* [Stage 05: PARTICLE MOTION — DUAL-VELOCITY RK3 ADVECTION & COLLISION] */
    {
      ScopedPerformanceTimer adv_timer(stats ? &stats->performance.advection_ms : nullptr);
      flip_advect_particles_rk3_and_collide(
          grid, particles, colliders.is_enabled() ? &colliders : nullptr, settings, dt_sub, stats);
    }

    /* [Stage 06: POST-SOURCE EULERIAN ADVECTION] */
    {
      ScopedPerformanceTimer gadv_timer(stats ? &stats->performance.grid_advection_ms : nullptr);
      flip_advect_narrowband_grids(grid, settings, dt_sub);
      if (settings.enable_narrow_band) {
        has_prev_nb_surface = true;
        has_prev_nb_vel = true;
      }
    }

    t_accum += dt_sub;
    ++substep_idx;
  }

  particles.sim_frame += 1;
  particles.initialized = true;

  /* Export output OpenVDB volumes (`surface`, `vel`, `pressure`, paired NB grids). */
  {
    ScopedPerformanceTimer vdb_timer(stats ? &stats->performance.vdb_io_ms : nullptr);
    export_output_volumes(grid, settings, volumes_out, sdf_bg);
  }

  if (stats != nullptr) {
    stats->internal_substeps = substep_idx;
    stats->gpu_used = false;
    bins.build(grid, particles.positions.as_span());
    collect_grid_and_particle_stats(grid, particles, bins, settings, *stats);

    if (std::getenv("BLENDER_FLIP_PROFILE") != nullptr) {
      const double log_total_ms =
          std::chrono::duration<double, std::milli>(timeit::Clock::now() - step_t0).count();
      std::fprintf(stderr,
                   "[FLIP CPU] frame=%d particles=%d tiles=%d substeps=%d p_iter=%d total=%.2fms "
                   "(p2g=%.2fms press=%.2fms visc=%.2fms g2p=%.2fms adv=%.2fms)\n",
                   particles.sim_frame,
                   stats->particle_count,
                   stats->active_tiles,
                   stats->internal_substeps,
                   stats->pressure_iterations,
                   log_total_ms,
                   stats->performance.p2g_ms,
                   stats->performance.pressure_solve_ms,
                   stats->performance.viscosity_ms,
                   stats->performance.g2p_ms,
                   stats->performance.advection_ms);
      std::fflush(stderr);
    }
  }

  particles.resident_handle.reset();
  particles.input_pc_matches_resident = false;
  if (!fallback_reason.empty()) {
    r_error = "FLIP switched to CPU: " + fallback_reason;
  }
  return true;
}

bool flip_solver_step(const FlipSolverSettings &settings,
                      FlipParticleData &particles,
                      const float frame_dt,
                      const FlipColliderInput *collider,
                      FlipSolverStats *stats,
                      std::string &r_error)
{
  return flip_solver_step(
      settings, particles, frame_dt, collider, nullptr, nullptr, stats, r_error);
}

void flip_solver_free_session_caches(const bool shutting_down)
{
#ifdef WITH_FLIP_CUDA
  cuda::flip_solver_cuda_free_session_caches(shutting_down);
#endif
}

FlipResidentFluidInfo flip_resident_fluid_get_info(const FlipResidentFluidHandle &handle)
{
  FlipResidentFluidInfo info;
#ifdef WITH_FLIP_CUDA
  const cuda::FlipCudaResidentFluidHandleMeta m = cuda::flip_cuda_resident_get_meta(handle);
  info.device_id = m.device_id;
  info.solver_cache_key = m.solver_cache_key;
  info.eval_instance_key = m.eval_instance_key;
  info.sim_frame = m.sim_frame;
  info.version = m.version;
  info.particle_count = m.particle_count;
  info.next_id = m.next_id;
  info.max_particle_radius = m.max_particle_radius;
  info.rest_ratio = m.rest_ratio;
  info.rest2_ratio = m.rest2_ratio;
  info.has_custom_radius = m.has_custom_radius;
  info.has_velocity = m.has_velocity;
  info.has_apic = m.has_apic;
  info.has_vorticity = m.has_vorticity;
  info.has_viscosity = m.has_viscosity;
  info.has_density = m.has_density;
  info.has_divergence = m.has_divergence;
  info.has_droplet = m.has_droplet;
  info.has_underresolved = m.has_underresolved;
  info.has_ballistic = m.has_ballistic;
  info.has_age_life = m.has_age_life;
  info.has_rest = m.has_rest;
  info.has_rest2 = m.has_rest2;
  info.has_nb_surface = m.has_nb_surface;
  info.has_nb_velocity = m.has_nb_velocity;
  info.dx = m.dx;
  info.origin = float3(m.origin.x, m.origin.y, m.origin.z);
  info.domain_min = float3(m.domain_min.x, m.domain_min.y, m.domain_min.z);
  info.domain_max = float3(m.domain_max.x, m.domain_max.y, m.domain_max.z);
  info.nb_bg = m.nb_bg;
  info.nb_num_tiles = m.nb_num_tiles;
  info.pc_ptr = m.pc_ptr;
  info.pos_sharing = m.pos_sharing;
  info.pos_version = m.pos_version;
  info.vel_sharing = m.vel_sharing;
  info.vel_version = m.vel_version;
  info.rad_sharing = m.rad_sharing;
  info.rad_version = m.rad_version;
  info.id_sharing = m.id_sharing;
  info.id_version = m.id_version;
  info.custom_float_count = m.custom_float_count;
  info.custom_vec3_count = m.custom_vec3_count;
#else
  UNUSED_VARS(handle);
#endif
  return info;
}

void flip_resident_fluid_record_pc_tokens(const FlipResidentFluidHandle &handle,
                                          const void *pc_ptr,
                                          const void *pos_sharing,
                                          const uint64_t pos_version,
                                          const void *vel_sharing,
                                          const uint64_t vel_version,
                                          const void *rad_sharing,
                                          const uint64_t rad_version,
                                          const void *id_sharing,
                                          const uint64_t id_version,
                                          const size_t custom_float_count,
                                          const size_t custom_vec3_count)
{
#ifdef WITH_FLIP_CUDA
  cuda::flip_cuda_resident_record_pc_tokens(handle,
                                            pc_ptr,
                                            pos_sharing,
                                            pos_version,
                                            vel_sharing,
                                            vel_version,
                                            rad_sharing,
                                            rad_version,
                                            id_sharing,
                                            id_version,
                                            custom_float_count,
                                            custom_vec3_count);
#else
  UNUSED_VARS(handle,
              pc_ptr,
              pos_sharing,
              pos_version,
              vel_sharing,
              vel_version,
              rad_sharing,
              rad_version,
              id_sharing,
              id_version,
              custom_float_count,
              custom_vec3_count);
#endif
}

bool flip_resident_fluid_materialize_particles(const FlipResidentFluidHandle &handle,
                                               const bool include_internal_attrs,
                                               FlipParticleData &r_particles,
                                               std::string &r_error)
{
#ifdef WITH_FLIP_CUDA
  cuda::FlipCudaParticlesIO io;
  if (!cuda::flip_cuda_resident_materialize_particles(
          handle, include_internal_attrs, io, r_error))
  {
    return false;
  }
  auto id_copy_l = [](const auto &v) { return v; };
  unpack_std_to_vec(io.positions, r_particles.positions, from_cuda_vec3);
  unpack_std_to_vec(io.velocities, r_particles.velocities, from_cuda_vec3);
  unpack_std_to_vec(io.ids, r_particles.ids, id_copy_l);
  unpack_std_to_vec(io.source_indices, r_particles.source_indices, id_copy_l);
  unpack_std_to_vec(io.apic_cx, r_particles.apic_cx, from_cuda_vec3);
  unpack_std_to_vec(io.apic_cy, r_particles.apic_cy, from_cuda_vec3);
  unpack_std_to_vec(io.apic_cz, r_particles.apic_cz, from_cuda_vec3);
  unpack_std_to_vec(io.radii, r_particles.radii, id_copy_l);
  unpack_std_to_vec(io.ages, r_particles.ages, id_copy_l);
  unpack_std_to_vec(io.lives, r_particles.lives, id_copy_l);
  unpack_std_to_vec(io.vorticities, r_particles.vorticities, id_copy_l);
  unpack_std_to_vec(io.viscosities, r_particles.viscosities, id_copy_l);
  unpack_std_to_vec(io.densities, r_particles.densities, id_copy_l);
  unpack_std_to_vec(io.divergences, r_particles.divergences, id_copy_l);
  unpack_std_to_vec(io.droplets, r_particles.droplets, id_copy_l);
  unpack_std_to_vec(io.underresolved, r_particles.underresolved, id_copy_l);
  unpack_std_to_vec(io.ballistics, r_particles.ballistics, id_copy_l);
  unpack_std_to_vec(io.rest, r_particles.rest, from_cuda_vec3);
  unpack_std_to_vec(io.rest2, r_particles.rest2, from_cuda_vec3);
  r_particles.paired_float_channels.resize(int64_t(io.paired_floats.size()));
  for (size_t c = 0; c < io.paired_floats.size(); ++c) {
    r_particles.paired_float_channels[int64_t(c)].name = io.paired_floats[c].name;
    unpack_std_to_vec(
        io.paired_floats[c].values, r_particles.paired_float_channels[int64_t(c)].values, id_copy_l);
  }
  r_particles.paired_vec3_channels.resize(int64_t(io.paired_vec3s.size()));
  for (size_t c = 0; c < io.paired_vec3s.size(); ++c) {
    r_particles.paired_vec3_channels[int64_t(c)].name = io.paired_vec3s[c].name;
    unpack_std_to_vec(io.paired_vec3s[c].values,
                      r_particles.paired_vec3_channels[int64_t(c)].values,
                      from_cuda_vec3);
  }
  r_particles.next_id = io.next_id;
  r_particles.sim_frame = io.sim_frame;
  r_particles.rest_ratio = io.rest_ratio;
  r_particles.rest2_ratio = io.rest2_ratio;
  r_particles.initialized = io.initialized;
  return true;
#else
  UNUSED_VARS(handle, include_internal_attrs, r_particles);
  r_error = "WITH_FLIP_CUDA is disabled";
  return false;
#endif
}

bool flip_resident_fluid_materialize_point_attr_float(const FlipResidentFluidHandle &handle,
                                                      const char *attr_name,
                                                      Vector<float> &r_out,
                                                      std::string &r_error)
{
#ifdef WITH_FLIP_CUDA
  std::vector<float> tmp;
  if (!cuda::flip_cuda_resident_materialize_point_attr_float(handle, attr_name, tmp, r_error)) {
    return false;
  }
  auto id_copy_l = [](const float v) { return v; };
  unpack_std_to_vec(tmp, r_out, id_copy_l);
  return true;
#else
  UNUSED_VARS(handle, attr_name, r_out);
  r_error = "WITH_FLIP_CUDA is disabled";
  return false;
#endif
}

bool flip_resident_fluid_materialize_point_attr_vec3(const FlipResidentFluidHandle &handle,
                                                     const char *attr_name,
                                                     Vector<float3> &r_out,
                                                     std::string &r_error)
{
#ifdef WITH_FLIP_CUDA
  std::vector<cuda::FlipCudaVec3> tmp;
  if (!cuda::flip_cuda_resident_materialize_point_attr_vec3(handle, attr_name, tmp, r_error)) {
    return false;
  }
  unpack_std_to_vec(tmp, r_out, from_cuda_vec3);
  return true;
#else
  UNUSED_VARS(handle, attr_name, r_out);
  r_error = "WITH_FLIP_CUDA is disabled";
  return false;
#endif
}

bool flip_resident_fluid_materialize_volume(const FlipResidentFluidHandle &handle,
                                            Volume *output_volume,
                                            const bool want_surface,
                                            const bool want_vel,
                                            const bool want_pressure,
                                            std::string &r_error)
{
  if (output_volume == nullptr) {
    return true;
  }
#ifdef WITH_FLIP_CUDA
  const cuda::FlipCudaResidentFluidHandleMeta m = cuda::flip_cuda_resident_get_meta(handle);
  cuda::FlipCudaSparseTilesIO tiles;
  if (!cuda::flip_cuda_resident_materialize_tiles(
          handle, tiles, want_surface, want_vel, want_pressure, r_error))
  {
    return false;
  }
  if (tiles.tile_coords.empty()) {
    return true;
  }
  FlipSparseMacGrid tmpl;
  tmpl.configure_transform(m.dx,
                           float3(m.domain_min.x, m.domain_min.y, m.domain_min.z),
                           float3(m.domain_max.x, m.domain_max.y, m.domain_max.z),
                           0x3Fu,
                           true);
  export_cuda_tiles_to_volume(tmpl,
                              tiles,
                              0x3Fu,
                              want_surface,
                              want_vel,
                              want_pressure,
                              m.has_nb_surface || m.has_nb_velocity,
                              m.nb_bg,
                              *output_volume);
  return true;
#else
  UNUSED_VARS(handle, output_volume, want_surface, want_vel, want_pressure);
  r_error = "WITH_FLIP_CUDA is disabled";
  return false;
#endif
}

namespace {

class FlipResidentPointCloudDisplaySource final : public bke::PointCloudGpuDisplaySource {
  std::shared_ptr<const FlipResidentFluidHandle> handle_;
  float viscosity_ = 0.0f;

#ifdef WITH_FLIP_CUDA
  static cuda::FlipCudaViewportCamera to_cuda_cam(const bke::PointCloudGpuViewportCamera &cam,
                                                  const float default_rad,
                                                  const float viscosity)
  {
    cuda::FlipCudaViewportCamera c{};
    c.w = cam.w;
    c.h = cam.h;
    std::memcpy(c.view_mat, cam.view_mat, sizeof(c.view_mat));
    std::memcpy(c.proj_mat, cam.proj_mat, sizeof(c.proj_mat));
    std::memcpy(c.inv_proj_mat, cam.inv_proj_mat, sizeof(c.inv_proj_mat));
    std::memcpy(c.sun_dir_view, cam.sun_dir_view, sizeof(c.sun_dir_view));
    std::memcpy(c.sun_color, cam.sun_color, sizeof(c.sun_color));
    std::memcpy(c.ambient_color, cam.ambient_color, sizeof(c.ambient_color));
    std::memcpy(c.base_color, cam.base_color, sizeof(c.base_color));
    c.roughness = cam.roughness;
    c.transmission = cam.transmission;
    c.ior = cam.ior;
    c.particle_radius = (cam.particle_radius > 1.0e-5f) ? cam.particle_radius : default_rad;
    c.viscosity = (cam.viscosity > 0.0f) ? cam.viscosity : viscosity;
    c.has_material_override = cam.has_material_override ? 1 : 0;
    c.alpha_is_transmittance = cam.alpha_is_transmittance ? 1 : 0;
    c.reversed_z = cam.reversed_z ? 1 : 0;
    c.smooth_surface = cam.smooth_surface ? 1 : 0;
    return c;
  }
#endif

 public:
  FlipResidentPointCloudDisplaySource(std::shared_ptr<const FlipResidentFluidHandle> handle,
                                      const float viscosity)
      : handle_(std::move(handle)), viscosity_(viscosity)
  {
  }

  bool get_desc(bke::PointCloudGpuDisplayDesc &r_desc) const override
  {
    if (!handle_) {
      return false;
    }
    const FlipResidentFluidInfo info = flip_resident_fluid_get_info(*handle_);
    r_desc.particle_count = info.particle_count;
    r_desc.particle_radius = std::max(info.max_particle_radius, info.dx * 0.5f);
    r_desc.dx = info.dx;
    r_desc.bounds_min[0] = info.domain_min.x;
    r_desc.bounds_min[1] = info.domain_min.y;
    r_desc.bounds_min[2] = info.domain_min.z;
    r_desc.bounds_max[0] = info.domain_max.x;
    r_desc.bounds_max[1] = info.domain_max.y;
    r_desc.bounds_max[2] = info.domain_max.z;
    r_desc.snapshot_version = info.version;
    r_desc.has_velocity = info.has_velocity;
    r_desc.viscosity = viscosity_;
    return true;
  }

  bool materialize_particles(bke::PointCloudGpuMaterialized &r_out) const override
  {
    if (!handle_) {
      return false;
    }
    FlipParticleData pd;
    std::string err;
    if (!flip_resident_fluid_materialize_particles(*handle_, false, pd, err)) {
      return false;
    }
    const FlipResidentFluidInfo info = flip_resident_fluid_get_info(*handle_);
    r_out.default_radius = std::max(info.max_particle_radius, info.dx * 0.5f);
    r_out.positions.assign(pd.positions.begin(), pd.positions.end());
    r_out.velocities.assign(pd.velocities.begin(), pd.velocities.end());
    r_out.radii.assign(pd.radii.begin(), pd.radii.end());
    return true;
  }

  bke::PointCloudGpuInteropOps get_interop_ops() const override
  {
    bke::PointCloudGpuInteropOps ops{};
#ifdef WITH_FLIP_CUDA
    ops.vk_map_color = cuda::flip_cuda_viewport_vk_map_color;
    ops.vk_unmap_color = cuda::flip_cuda_viewport_vk_unmap_color;
    ops.vk_map_depth = cuda::flip_cuda_viewport_vk_map_depth;
    ops.vk_unmap_depth = cuda::flip_cuda_viewport_vk_unmap_depth;
    ops.gl_map_image = cuda::flip_cuda_viewport_gl_map_image;
    ops.gl_unmap_image = cuda::flip_cuda_viewport_gl_unmap_image;
#endif
    return ops;
  }

  bool draw_viewport_vk(const bke::PointCloudGpuViewportCamera &cam,
                        void *cuda_color,
                        const uint64_t wait_value,
                        void *cuda_depth) const override
  {
#ifdef WITH_FLIP_CUDA
    if (!handle_) {
      return false;
    }
    const FlipResidentFluidInfo info = flip_resident_fluid_get_info(*handle_);
    const float rad = std::max(info.max_particle_radius, info.dx * 0.5f);
    return cuda::flip_cuda_viewport_draw_vk(
        *handle_, to_cuda_cam(cam, rad, viscosity_), cuda_color, wait_value, cuda_depth);
#else
    UNUSED_VARS(cam, cuda_color, wait_value, cuda_depth);
    return false;
#endif
  }

  bool draw_viewport_gl(const bke::PointCloudGpuViewportCamera &cam,
                        void *gl_color,
                        void *gl_depth) const override
  {
#ifdef WITH_FLIP_CUDA
    if (!handle_) {
      return false;
    }
    const FlipResidentFluidInfo info = flip_resident_fluid_get_info(*handle_);
    const float rad = std::max(info.max_particle_radius, info.dx * 0.5f);
    return cuda::flip_cuda_viewport_draw_gl(
        *handle_, to_cuda_cam(cam, rad, viscosity_), gl_color, gl_depth);
#else
    UNUSED_VARS(cam, gl_color, gl_depth);
    return false;
#endif
  }

  bool draw_viewport_cpu(const bke::PointCloudGpuViewportCamera &cam,
                         float *out_rgba) const override
  {
#ifdef WITH_FLIP_CUDA
    if (!handle_) {
      return false;
    }
    const FlipResidentFluidInfo info = flip_resident_fluid_get_info(*handle_);
    const float rad = std::max(info.max_particle_radius, info.dx * 0.5f);
    return cuda::flip_cuda_viewport_draw_cpu(
        *handle_, to_cuda_cam(cam, rad, viscosity_), out_rgba);
#else
    UNUSED_VARS(cam, out_rgba);
    return false;
#endif
  }
};

}  // namespace

std::shared_ptr<const bke::PointCloudGpuDisplaySource> flip_resident_fluid_create_display_source(
    std::shared_ptr<const FlipResidentFluidHandle> handle, const float viscosity)
{
  if (!handle) {
    return nullptr;
  }
  return std::make_shared<FlipResidentPointCloudDisplaySource>(std::move(handle), viscosity);
}

/** \} */

}  // namespace blender::geometry
