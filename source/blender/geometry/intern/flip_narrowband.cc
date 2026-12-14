/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Particle-to-SDF construction, Narrow-Band surface blending, Fast Iterative Method (FIM)
 * Eikonal SDF reinitialization, wavefront MAC velocity extrapolation, and Clamped Modified
 * MacCormack Eulerian advection of Narrow-Band grids.
 */

#include "flip_sparse_grid.hh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>

#include "BLI_array.hh"
#include "BLI_index_range.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"

namespace blender::geometry {

namespace {

static float solve_godunov_eikonal_3d(
    float a, float b, float c, const float dx, const float max_dist)
{
  /* Sort a <= b <= c. */
  if (a > b) {
    std::swap(a, b);
  }
  if (b > c) {
    std::swap(b, c);
  }
  if (a > b) {
    std::swap(a, b);
  }

  if (a >= max_dist) {
    return max_dist;
  }

  /* 1D upwind solution. */
  float u = a + dx;
  if (u <= b) {
    return std::min(u, max_dist);
  }

  /* 2D upwind quadratic: (u - a)^2 + (u - b)^2 = dx^2. */
  const float ab_diff = a - b;
  const float disc2 = std::max(0.0f, 2.0f * dx * dx - ab_diff * ab_diff);
  u = 0.5f * (a + b + std::sqrt(disc2));
  if (u <= c) {
    return std::min(u, max_dist);
  }

  /* 3D upwind quadratic: (u - a)^2 + (u - b)^2 + (u - c)^2 = dx^2. */
  const float s1 = a + b + c;
  const float s2 = a * a + b * b + c * c;
  const float disc3 = s1 * s1 - 3.0f * (s2 - dx * dx);
  if (disc3 >= 0.0f) {
    u = (s1 + std::sqrt(disc3)) / 3.0f;
  }
  return std::min(u, max_dist);
}

static float3 backtrace_midpoint(const FlipSparseMacGrid &grid,
                                 const float3 &world_pos,
                                 const float dt)
{
  const float3 v0 = grid.sample_mac_velocity(world_pos);
  const float3 p_mid = world_pos - (0.5f * dt) * v0;
  const float3 v_mid = grid.sample_mac_velocity(p_mid);
  return world_pos - dt * v_mid;
}

static void sample_cell_scalar_with_bounds(const FlipSparseMacGrid &grid,
                                           const Span<float> field,
                                           const float3 &world_pos,
                                           const float background,
                                           float &r_value,
                                           float &r_min,
                                           float &r_max)
{
  if (grid.num_tiles == 0 || field.is_empty()) {
    r_value = background;
    r_min = background;
    r_max = background;
    return;
  }
  const float3 idx = grid.world_to_index(world_pos) - float3(0.5f);
  const int i0 = int(std::floor(idx.x));
  const int j0 = int(std::floor(idx.y));
  const int k0 = int(std::floor(idx.z));
  const float tx = idx.x - float(i0);
  const float ty = idx.y - float(j0);
  const float tz = idx.z - float(k0);

  const float wx[2] = {1.0f - tx, tx};
  const float wy[2] = {1.0f - ty, ty};
  const float wz[2] = {1.0f - tz, tz};

  const int base_vox = grid.find_voxel(i0, j0, k0);
  float sum = 0.0f;
  float vmin = std::numeric_limits<float>::max();
  float vmax = -std::numeric_limits<float>::max();

  if (base_vox >= 0) {
    const int base_tid = base_vox >> 9;
    const int base_loc = base_vox & 511;
    for (int dk = 0; dk <= 1; ++dk) {
      for (int dj = 0; dj <= 1; ++dj) {
        for (int di = 0; di <= 1; ++di) {
          const int v = (di == 0 && dj == 0 && dk == 0) ?
                            base_vox :
                            grid.neighbor_voxel(base_tid, base_loc, di, dj, dk);
          const float val = (v >= 0) ? field[v] : background;
          sum += (wx[di] * wy[dj] * wz[dk]) * val;
          vmin = std::min(vmin, val);
          vmax = std::max(vmax, val);
        }
      }
    }
  }
  else {
    for (int dk = 0; dk <= 1; ++dk) {
      for (int dj = 0; dj <= 1; ++dj) {
        for (int di = 0; di <= 1; ++di) {
          const int v = grid.find_voxel(i0 + di, j0 + dj, k0 + dk);
          const float val = (v >= 0) ? field[v] : background;
          sum += (wx[di] * wy[dj] * wz[dk]) * val;
          vmin = std::min(vmin, val);
          vmax = std::max(vmax, val);
        }
      }
    }
  }
  r_value = sum;
  r_min = vmin;
  r_max = vmax;
}

static void sample_cell_vec3_with_bounds(const FlipSparseMacGrid &grid,
                                         const Span<float3> field,
                                         const float3 &world_pos,
                                         const float3 &background,
                                         float3 &r_value,
                                         float3 &r_min,
                                         float3 &r_max)
{
  if (grid.num_tiles == 0 || field.is_empty()) {
    r_value = background;
    r_min = background;
    r_max = background;
    return;
  }
  const float3 idx = grid.world_to_index(world_pos) - float3(0.5f);
  const int i0 = int(std::floor(idx.x));
  const int j0 = int(std::floor(idx.y));
  const int k0 = int(std::floor(idx.z));
  const float tx = idx.x - float(i0);
  const float ty = idx.y - float(j0);
  const float tz = idx.z - float(k0);

  const float wx[2] = {1.0f - tx, tx};
  const float wy[2] = {1.0f - ty, ty};
  const float wz[2] = {1.0f - tz, tz};

  const int base_vox = grid.find_voxel(i0, j0, k0);
  float3 sum(0.0f);
  float3 vmin(std::numeric_limits<float>::max());
  float3 vmax(-std::numeric_limits<float>::max());

  if (base_vox >= 0) {
    const int base_tid = base_vox >> 9;
    const int base_loc = base_vox & 511;
    for (int dk = 0; dk <= 1; ++dk) {
      for (int dj = 0; dj <= 1; ++dj) {
        for (int di = 0; di <= 1; ++di) {
          const int v = (di == 0 && dj == 0 && dk == 0) ?
                            base_vox :
                            grid.neighbor_voxel(base_tid, base_loc, di, dj, dk);
          const float3 val = (v >= 0) ? field[v] : background;
          sum += (wx[di] * wy[dj] * wz[dk]) * val;
          vmin = math::min(vmin, val);
          vmax = math::max(vmax, val);
        }
      }
    }
  }
  else {
    for (int dk = 0; dk <= 1; ++dk) {
      for (int dj = 0; dj <= 1; ++dj) {
        for (int di = 0; di <= 1; ++di) {
          const int v = grid.find_voxel(i0 + di, j0 + dj, k0 + dk);
          const float3 val = (v >= 0) ? field[v] : background;
          sum += (wx[di] * wy[dj] * wz[dk]) * val;
          vmin = math::min(vmin, val);
          vmax = math::max(vmax, val);
        }
      }
    }
  }
  r_value = sum;
  r_min = vmin;
  r_max = vmax;
}

static void sample_mac_axis_with_bounds(const FlipSparseMacGrid &grid,
                                        const int axis,
                                        const Span<float> axis_field,
                                        const float3 &world_pos,
                                        float &r_value,
                                        float &r_min,
                                        float &r_max)
{
  if (grid.num_tiles == 0 || axis_field.is_empty()) {
    r_value = 0.0f;
    r_min = 0.0f;
    r_max = 0.0f;
    return;
  }
  const float3 idx = grid.world_to_index(world_pos);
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

  const int base_vox = grid.find_voxel(i0, j0, k0);
  float sum = 0.0f;
  float w_sum = 0.0f;
  float vmin = std::numeric_limits<float>::max();
  float vmax = -std::numeric_limits<float>::max();

  if (base_vox >= 0) {
    const int base_tid = base_vox >> 9;
    const int base_loc = base_vox & 511;
    for (int dk = 0; dk <= 1; ++dk) {
      for (int dj = 0; dj <= 1; ++dj) {
        for (int di = 0; di <= 1; ++di) {
          const int v = (di == 0 && dj == 0 && dk == 0) ?
                            base_vox :
                            grid.neighbor_voxel(base_tid, base_loc, di, dj, dk);
          if (v >= 0) {
            const float val = axis_field[v];
            const float w = wx[di] * wy[dj] * wz[dk];
            sum += w * val;
            w_sum += w;
            vmin = std::min(vmin, val);
            vmax = std::max(vmax, val);
          }
        }
      }
    }
  }
  else {
    for (int dk = 0; dk <= 1; ++dk) {
      for (int dj = 0; dj <= 1; ++dj) {
        for (int di = 0; di <= 1; ++di) {
          const int v = grid.find_voxel(i0 + di, j0 + dj, k0 + dk);
          if (v >= 0) {
            const float val = axis_field[v];
            const float w = wx[di] * wy[dj] * wz[dk];
            sum += w * val;
            w_sum += w;
            vmin = std::min(vmin, val);
            vmax = std::max(vmax, val);
          }
        }
      }
    }
  }
  if (w_sum > 1.0e-7f) {
    r_value = sum / w_sum;
    r_min = vmin;
    r_max = vmax;
  }
  else {
    r_value = 0.0f;
    r_min = 0.0f;
    r_max = 0.0f;
  }
}

static void advect_cell_scalar_maccormack(const FlipSparseMacGrid &grid,
                                          const Span<float> src,
                                          const MutableSpan<float> dst,
                                          const MutableSpan<float> scratch_hat,
                                          const float background,
                                          const float dt)
{
  const int num_tiles = grid.num_tiles;
  if (num_tiles == 0) {
    return;
  }

  /* Step 1: Forward semi-Lagrangian pass -> scratch_hat. */
  threading::parallel_for(IndexRange(num_tiles), 4, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int64_t base = t << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const float3 xc = grid.cell_center_world(int(t), loc);
        const float3 back_p = backtrace_midpoint(grid, xc, dt);
        scratch_hat[base | loc] = grid.sample_cell_scalar(src, back_p, background);
      }
    }
  });

  /* Step 2: Backward error estimate + 8-corner min/max clamped MacCormack correction. */
  threading::parallel_for(IndexRange(num_tiles), 4, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int64_t base = t << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t idx = base | loc;
        const float3 xc = grid.cell_center_world(int(t), loc);
        const float3 back_p = backtrace_midpoint(grid, xc, dt);
        const float3 fwd_p = backtrace_midpoint(grid, xc, -dt);

        float sl_val = 0.0f;
        float vmin = 0.0f;
        float vmax = 0.0f;
        sample_cell_scalar_with_bounds(grid, src, back_p, background, sl_val, vmin, vmax);
        const float rev_val = grid.sample_cell_scalar(scratch_hat, fwd_p, background);
        const float mc_val = scratch_hat[idx] + 0.5f * (src[idx] - rev_val);
        dst[idx] = std::clamp(mc_val, vmin, vmax);
      }
    }
  });
}

static void advect_cell_vec3_maccormack(const FlipSparseMacGrid &grid,
                                        const Span<float3> src,
                                        const MutableSpan<float3> dst,
                                        const MutableSpan<float3> scratch_hat,
                                        const float3 &background,
                                        const float dt)
{
  const int num_tiles = grid.num_tiles;
  if (num_tiles == 0) {
    return;
  }

  threading::parallel_for(IndexRange(num_tiles), 4, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int64_t base = t << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const float3 xc = grid.cell_center_world(int(t), loc);
        const float3 back_p = backtrace_midpoint(grid, xc, dt);
        scratch_hat[base | loc] = grid.sample_cell_vec3(src, back_p, background);
      }
    }
  });

  threading::parallel_for(IndexRange(num_tiles), 4, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int64_t base = t << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t idx = base | loc;
        const float3 xc = grid.cell_center_world(int(t), loc);
        const float3 back_p = backtrace_midpoint(grid, xc, dt);
        const float3 fwd_p = backtrace_midpoint(grid, xc, -dt);

        float3 sl_val(0.0f);
        float3 vmin(0.0f);
        float3 vmax(0.0f);
        sample_cell_vec3_with_bounds(grid, src, back_p, background, sl_val, vmin, vmax);
        const float3 rev_val = grid.sample_cell_vec3(scratch_hat, fwd_p, background);
        const float3 mc_val = scratch_hat[idx] + 0.5f * (src[idx] - rev_val);
        dst[idx] = math::clamp(mc_val, vmin, vmax);
      }
    }
  });
}

static void mirror_closed_wall_phi(FlipSparseMacGrid &grid)
{
  const int num_tiles = grid.num_tiles;
  if (num_tiles == 0 || !grid.implicit_box_domain || grid.closed_bounds_mask == 0) {
    return;
  }
  const int3 dmin = grid.domain_min_cell;
  const int3 dmax = grid.domain_max_cell;
  const uint8_t mask = grid.closed_bounds_mask;
  Array<float> mirrored(grid.phi_surface);

  threading::parallel_for(IndexRange(num_tiles), 8, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int tid = int(t);
      const int64_t base = t << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        int gi, gj, gk;
        grid.voxel_global_coord(tid, loc, gi, gj, gk);
        int ci = gi;
        int cj = gj;
        int ck = gk;
        bool clamped = false;
        if (gi < dmin.x && (mask & FLIP_BOUND_X_NEG)) {
          ci = dmin.x;
          clamped = true;
        }
        else if (gi >= dmax.x && (mask & FLIP_BOUND_X_POS)) {
          ci = dmax.x - 1;
          clamped = true;
        }
        if (gj < dmin.y && (mask & FLIP_BOUND_Y_NEG)) {
          cj = dmin.y;
          clamped = true;
        }
        else if (gj >= dmax.y && (mask & FLIP_BOUND_Y_POS)) {
          cj = dmax.y - 1;
          clamped = true;
        }
        if (gk < dmin.z && (mask & FLIP_BOUND_Z_NEG)) {
          ck = dmin.z;
          clamped = true;
        }
        else if (gk >= dmax.z && (mask & FLIP_BOUND_Z_POS)) {
          ck = dmax.z - 1;
          clamped = true;
        }
        if (clamped) {
          const int cv = grid.find_voxel(ci, cj, ck);
          if (cv >= 0) {
            mirrored[base | loc] = grid.phi_surface[cv];
          }
        }
      }
    }
  });
  grid.phi_surface.as_mutable_span().copy_from(mirrored);
}

static bool cell_outside_closed_domain(const FlipSparseMacGrid &grid,
                                       const int gi,
                                       const int gj,
                                       const int gk,
                                       const int margin)
{
  const int3 dmin = grid.domain_min_cell;
  const int3 dmax = grid.domain_max_cell;
  const uint8_t mask = grid.closed_bounds_mask;
  return ((mask & FLIP_BOUND_X_NEG) && gi < dmin.x - margin) ||
         ((mask & FLIP_BOUND_X_POS) && gi >= dmax.x + margin) ||
         ((mask & FLIP_BOUND_Y_NEG) && gj < dmin.y - margin) ||
         ((mask & FLIP_BOUND_Y_POS) && gj >= dmax.y + margin) ||
         ((mask & FLIP_BOUND_Z_NEG) && gk < dmin.z - margin) ||
         ((mask & FLIP_BOUND_Z_POS) && gk >= dmax.z + margin);
}

static void cleanup_out_of_closed_domain_phi(FlipSparseMacGrid &grid,
                                             const float bg_dist,
                                             const bool keep_one_cell_closed_wall_halo)
{
  const int num_tiles = grid.num_tiles;
  if (num_tiles == 0 || !grid.implicit_box_domain || grid.phi_surface.is_empty()) {
    return;
  }
  const int3 dmin = grid.domain_min_cell;
  const int3 dmax = grid.domain_max_cell;
  const uint8_t mask = grid.closed_bounds_mask;

  if (!keep_one_cell_closed_wall_halo) {
    threading::parallel_for(IndexRange(num_tiles), 8, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int tid = int(t);
        const int64_t base = t << 9;
        for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
          int gi, gj, gk;
          grid.voxel_global_coord(tid, loc, gi, gj, gk);
          if (gi < dmin.x || gi >= dmax.x || gj < dmin.y || gj >= dmax.y || gk < dmin.z ||
              gk >= dmax.z)
          {
            grid.phi_surface[base | loc] = bg_dist;
          }
        }
      }
    });
    return;
  }

  /* Narrow-Band mode: reset any closed-wall exterior voxels strictly beyond a 1-cell Neumann
   * boundary halo back to positive background (`bg_dist`), and sync the 1-cell closed-wall halo
   * directly from the adjacent interior cell (`[ci, cj, ck]`). Open faces stay untouched so
   * splashes exiting open boundaries preserve their surface SDF. */
  if (mask == 0) {
    return;
  }
  threading::parallel_for(IndexRange(num_tiles), 8, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int tid = int(t);
      const int64_t base = t << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        int gi, gj, gk;
        grid.voxel_global_coord(tid, loc, gi, gj, gk);
        if (cell_outside_closed_domain(grid, gi, gj, gk, 1)) {
          grid.phi_surface[base | loc] = bg_dist;
          continue;
        }
        int ci = gi;
        int cj = gj;
        int ck = gk;
        bool in_one_cell_halo = false;
        if ((mask & FLIP_BOUND_X_NEG) && gi < dmin.x) {
          ci = dmin.x;
          in_one_cell_halo = true;
        }
        else if ((mask & FLIP_BOUND_X_POS) && gi >= dmax.x) {
          ci = dmax.x - 1;
          in_one_cell_halo = true;
        }
        if ((mask & FLIP_BOUND_Y_NEG) && gj < dmin.y) {
          cj = dmin.y;
          in_one_cell_halo = true;
        }
        else if ((mask & FLIP_BOUND_Y_POS) && gj >= dmax.y) {
          cj = dmax.y - 1;
          in_one_cell_halo = true;
        }
        if ((mask & FLIP_BOUND_Z_NEG) && gk < dmin.z) {
          ck = dmin.z;
          in_one_cell_halo = true;
        }
        else if ((mask & FLIP_BOUND_Z_POS) && gk >= dmax.z) {
          ck = dmax.z - 1;
          in_one_cell_halo = true;
        }
        if (in_one_cell_halo) {
          const int cv = grid.find_voxel(ci, cj, ck);
          grid.phi_surface[base | loc] = (cv >= 0) ? grid.phi_surface[cv] : bg_dist;
        }
      }
    }
  });
}

static void zero_closed_wall_outer_mac_vel(FlipSparseMacGrid &grid)
{
  const int num_tiles = grid.num_tiles;
  if (num_tiles == 0 || !grid.implicit_box_domain || grid.closed_bounds_mask == 0) {
    return;
  }
  const int3 dmin = grid.domain_min_cell;
  const int3 dmax = grid.domain_max_cell;
  const uint8_t mask = grid.closed_bounds_mask;

  threading::parallel_for(IndexRange(num_tiles), 8, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int tid = int(t);
      const int64_t base = t << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        int gi, gj, gk;
        grid.voxel_global_coord(tid, loc, gi, gj, gk);
        const int64_t vox = base | loc;
        const bool out_u = ((mask & FLIP_BOUND_X_NEG) && gi <= dmin.x) ||
                           ((mask & FLIP_BOUND_X_POS) && gi >= dmax.x) ||
                           ((mask & FLIP_BOUND_Y_NEG) && gj < dmin.y) ||
                           ((mask & FLIP_BOUND_Y_POS) && gj >= dmax.y) ||
                           ((mask & FLIP_BOUND_Z_NEG) && gk < dmin.z) ||
                           ((mask & FLIP_BOUND_Z_POS) && gk >= dmax.z);
        if (out_u) {
          grid.vel[0][vox] = 0.0f;
        }
        const bool out_v = ((mask & FLIP_BOUND_X_NEG) && gi < dmin.x) ||
                           ((mask & FLIP_BOUND_X_POS) && gi >= dmax.x) ||
                           ((mask & FLIP_BOUND_Y_NEG) && gj <= dmin.y) ||
                           ((mask & FLIP_BOUND_Y_POS) && gj >= dmax.y) ||
                           ((mask & FLIP_BOUND_Z_NEG) && gk < dmin.z) ||
                           ((mask & FLIP_BOUND_Z_POS) && gk >= dmax.z);
        if (out_v) {
          grid.vel[1][vox] = 0.0f;
        }
        const bool out_w = ((mask & FLIP_BOUND_X_NEG) && gi < dmin.x) ||
                           ((mask & FLIP_BOUND_X_POS) && gi >= dmax.x) ||
                           ((mask & FLIP_BOUND_Y_NEG) && gj < dmin.y) ||
                           ((mask & FLIP_BOUND_Y_POS) && gj >= dmax.y) ||
                           ((mask & FLIP_BOUND_Z_NEG) && gk <= dmin.z) ||
                           ((mask & FLIP_BOUND_Z_POS) && gk >= dmax.z);
        if (out_w) {
          grid.vel[2][vox] = 0.0f;
        }
      }
    }
  });
}

template<typename T>
static void reset_closed_wall_out_of_domain_field(const FlipSparseMacGrid &grid,
                                                  const MutableSpan<T> field,
                                                  const T &background)
{
  const int num_tiles = grid.num_tiles;
  if (num_tiles == 0 || !grid.implicit_box_domain || grid.closed_bounds_mask == 0 ||
      field.size() != grid.total_voxels())
  {
    return;
  }
  threading::parallel_for(IndexRange(num_tiles), 8, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int tid = int(t);
      const int64_t base = t << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        int gi, gj, gk;
        grid.voxel_global_coord(tid, loc, gi, gj, gk);
        if (cell_outside_closed_domain(grid, gi, gj, gk, 0)) {
          field[base | loc] = background;
        }
      }
    }
  });
}

}  // namespace

/* -------------------------------------------------------------------- */
/** \name FIM Eikonal SDF Reinitialization
 * \{ */

void flip_fim_reinitialize_sdf(FlipSparseMacGrid &grid,
                               const MutableSpan<float> phi,
                               const float bandwidth_cells,
                               const int max_sweeps)
{
  const int num_tiles = grid.num_tiles;
  const int64_t n_vox = grid.total_voxels();
  if (num_tiles == 0 || phi.size() != n_vox) {
    return;
  }

  const float dx = grid.dx;
  const float max_dist = std::max(2.0f, bandwidth_cells) * dx;

  Array<uint8_t> anchor_mask(n_vox, 0);
  Array<float> cur(n_vox);
  Array<float> next(n_vox);

  /* Step 1: Identify zero-crossing interface cells and compute sub-cell anchor distances. */
  threading::parallel_for(IndexRange(num_tiles), 8, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int tid = int(t);
      const int64_t base = t << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t vox = base | loc;
        const float val = phi[vox];
        const bool is_neg = (val < 0.0f);
        const float abs_val = std::abs(val);

        bool crosses = false;
        float inv_d2 = 0.0f;
        static constexpr int kAxisDirs[3][2][3] = {
            {{-1, 0, 0}, {1, 0, 0}},
            {{0, -1, 0}, {0, 1, 0}},
            {{0, 0, -1}, {0, 0, 1}},
        };

        for (int axis = 0; axis < 3; ++axis) {
          float axis_dist = dx + 1.0f;
          for (int side = 0; side < 2; ++side) {
            const int nv = grid.neighbor_voxel(
                tid, loc, kAxisDirs[axis][side][0], kAxisDirs[axis][side][1], kAxisDirs[axis][side][2]);
            if (nv < 0) {
              continue;
            }
            const float nval = phi[nv];
            if ((nval < 0.0f) != is_neg) {
              crosses = true;
              const float denom = abs_val + std::abs(nval);
              const float d = (denom > 1.0e-12f) ? (dx * abs_val / denom) : (0.5f * dx);
              axis_dist = std::min(axis_dist, d);
            }
          }
          if (axis_dist <= dx) {
            const float clamped = std::max(axis_dist, 1.0e-5f * dx);
            inv_d2 += 1.0f / (clamped * clamped);
          }
        }

        if (crosses) {
          anchor_mask[vox] = 1;
          const float anchor_d = (inv_d2 > 0.0f) ?
                                     std::clamp(1.0f / std::sqrt(inv_d2), 1.0e-5f * dx, dx) :
                                     std::clamp(abs_val, 1.0e-5f * dx, dx);
          cur[vox] = is_neg ? -anchor_d : anchor_d;
        }
        else {
          anchor_mask[vox] = 0;
          cur[vox] = is_neg ? -max_dist : max_dist;
        }
      }
    }
  });

  /* Step 2: Deterministic synchronous tile-local Gauss-Seidel Eikonal sweeps.
   * Each outer pass reads halo values from `cur` and performs one forward + one backward
   * sweep inside an 8x8x8 tile buffer before writing to `next`, propagating up to 8 cells
   * per outer pass while staying 100% deterministic and race-free. */
  const int sweeps = std::max(1, max_sweeps);
  const float tol = 0.01f * dx;

  for (int sweep = 0; sweep < sweeps; ++sweep) {
    const float max_delta = threading::parallel_reduce(
        IndexRange(num_tiles),
        8,
        0.0f,
        [&](const IndexRange range, float local_max_delta) {
          float tile_buf[FLIP_TILE_VOXELS];
          for (const int64_t t : range) {
            const int tid = int(t);
            const int64_t base = t << 9;
            for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
              tile_buf[loc] = cur[base | loc];
            }

            auto read_neighbor_abs = [&](const int lx,
                                         const int ly,
                                         const int lz,
                                         const int di,
                                         const int dj,
                                         const int dk,
                                         const bool is_neg) -> float {
              const int nx = lx + di;
              const int ny = ly + dj;
              const int nz = lz + dk;
              float nval = is_neg ? -max_dist : max_dist;
              if (((nx | ny | nz) & ~7) == 0) {
                nval = tile_buf[flip_local_linear_index(nx, ny, nz)];
              }
              else {
                const int nv = grid.neighbor_voxel(
                    tid, flip_local_linear_index(lx, ly, lz), di, dj, dk);
                if (nv >= 0) {
                  nval = cur[nv];
                }
              }
              if ((nval < 0.0f) != is_neg) {
                return max_dist;
              }
              return std::abs(nval);
            };

            auto update_voxel = [&](const int lx, const int ly, const int lz) {
              const int loc = flip_local_linear_index(lx, ly, lz);
              const int64_t vox = base | loc;
              if (anchor_mask[vox] != 0) {
                return;
              }
              const float prev_val = tile_buf[loc];
              const bool is_neg = (prev_val < 0.0f);
              const float ax = std::min(read_neighbor_abs(lx, ly, lz, -1, 0, 0, is_neg),
                                        read_neighbor_abs(lx, ly, lz, 1, 0, 0, is_neg));
              const float ay = std::min(read_neighbor_abs(lx, ly, lz, 0, -1, 0, is_neg),
                                        read_neighbor_abs(lx, ly, lz, 0, 1, 0, is_neg));
              const float az = std::min(read_neighbor_abs(lx, ly, lz, 0, 0, -1, is_neg),
                                        read_neighbor_abs(lx, ly, lz, 0, 0, 1, is_neg));
              const float solved = solve_godunov_eikonal_3d(ax, ay, az, dx, max_dist);
              tile_buf[loc] = is_neg ? -solved : solved;
            };

            /* Forward pass (0..7). */
            for (int lz = 0; lz < 8; ++lz) {
              for (int ly = 0; ly < 8; ++ly) {
                for (int lx = 0; lx < 8; ++lx) {
                  update_voxel(lx, ly, lz);
                }
              }
            }
            /* Backward pass (7..0). */
            for (int lz = 7; lz >= 0; --lz) {
              for (int ly = 7; ly >= 0; --ly) {
                for (int lx = 7; lx >= 0; --lx) {
                  update_voxel(lx, ly, lz);
                }
              }
            }

            for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
              const int64_t vox = base | loc;
              const float new_val = tile_buf[loc];
              next[vox] = new_val;
              local_max_delta = std::max(local_max_delta, std::abs(new_val - cur[vox]));
            }
          }
          return local_max_delta;
        },
        [](const float a, const float b) { return std::max(a, b); });

    std::swap(cur, next);
    if (max_delta < tol) {
      break;
    }
  }

  phi.copy_from(cur);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Stage 02c: Particle-to-SDF & Narrow-Band Surface Construction
 * \{ */

void flip_build_surface_and_narrowband(FlipSparseMacGrid &grid,
                                       const FlipParticleData &particles,
                                       const FlipParticleGridBins &bins,
                                       const FlipSolverSettings &settings,
                                       const bool has_prev_narrowband_surface)
{
  const int num_tiles = grid.num_tiles;
  if (num_tiles == 0) {
    return;
  }

  const float dx = grid.dx;
  const float inv_dx = grid.inv_dx;
  const float dp = settings.effective_particle_spacing();
  const float r_default = 0.5f * dp * std::max(settings.particle_radius_scale, 0.25f);
  const float r_min_sdf = 0.5f * std::sqrt(3.0f) * dx *
                          std::clamp(settings.classification_radius_scale, 0.25f, 1.5f);

  const float reinit_band_cells = settings.enable_narrow_band ?
                                      std::max(4.5f, settings.narrow_band_width + 3.0f) :
                                      float(std::max(4, settings.extrapolation_layers + 2));
  const float bg_dist = reinit_band_cells * dx;

  const Span<float3> positions = particles.positions.as_span();
  const Span<float> radii = particles.radii.as_span();
  const bool has_radii = (radii.size() == positions.size());

  float max_r = std::max(r_default, r_min_sdf);
  if (has_radii && !radii.is_empty()) {
    max_r = threading::parallel_reduce(
        radii.index_range(),
        4096,
        max_r,
        [&](const IndexRange range, float init) {
          for (const int64_t i : range) {
            init = std::max(init, radii[i]);
          }
          return init;
        },
        [](const float a, const float b) { return std::max(a, b); });
  }
  const int search_r = std::clamp(int(std::ceil(max_r * inv_dx)), 1, 3);

  /* Step 1: Particle sphere SDF (`phi_nb_particles`, `gasparticletosdf` method=2 equivalent). */
  threading::parallel_for(IndexRange(num_tiles), 4, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int tid = int(t);
      const int64_t base = t << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t vox = base | loc;
        grid.particle_count_cell[vox] = bins.cell_counts[vox];

        const float3 xc = grid.cell_center_world(tid, loc);
        float min_phi = bg_dist;

        for (int dk = -search_r; dk <= search_r; ++dk) {
          for (int dj = -search_r; dj <= search_r; ++dj) {
            for (int di = -search_r; di <= search_r; ++di) {
              const int nv = (di == 0 && dj == 0 && dk == 0) ?
                                 int(vox) :
                                 grid.neighbor_voxel(tid, loc, di, dj, dk);
              if (nv < 0 || bins.cell_counts[nv] == 0) {
                continue;
              }
              const Span<int32_t> plist = bins.particles_in_cell(nv);
              for (const int32_t p : plist) {
                const float r_p = (has_radii && radii[p] > 0.0f) ? radii[p] : r_default;
                const float r_sdf = std::max(r_p, r_min_sdf);
                const float d = math::length(xc - positions[p]) - r_sdf;
                if (d < min_phi) {
                  min_phi = d;
                }
              }
            }
          }
        }
        grid.phi_nb_particles[vox] = min_phi;
      }
    }
  });

  /* Step 2: Combine with Narrow-Band advected interior SDF & carve active sinks. */
  const bool has_sink = grid.has_boundary_volumes && !grid.phi_sink.is_empty();
  threading::parallel_for(IndexRange(num_tiles), 16, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int64_t base = t << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t vox = base | loc;
        float phi = grid.phi_nb_particles[vox];
        if (settings.enable_narrow_band && has_prev_narrowband_surface) {
          /* Erode previous advected interior SDF by 1 voxel so receding free surfaces track
           * particle motion cleanly, then union with current particle sphere SDF. */
          const float eroded_prev = grid.phi_surface[vox] + dx;
          phi = std::min(eroded_prev, phi);
        }
        if (has_sink) {
          phi = std::max(phi, -grid.phi_sink[vox]);
        }
        grid.phi_surface[vox] = phi;
      }
    }
  });

  /* Mirror `phi_surface` across closed box walls before FIM (in both Full-Volume and Narrow-Band
   * modes) so closed container walls never generate synthetic air free-surface zero-crossings
   * or corner meniscus kicks (`T02`, `T07`, `T12`). */
  if (grid.implicit_box_domain) {
    mirror_closed_wall_phi(grid);
  }

  /* Step 3: FIM Eikonal SDF reinitialization across the active narrow band. */
  const int fim_sweeps = std::clamp(int(std::ceil(reinit_band_cells * 0.5f)) + 4, 5, 12);
  flip_fim_reinitialize_sdf(grid, grid.phi_surface.as_mutable_span(), reinit_band_cells, fim_sweeps);

  /* Step 4: Post-FIM morphological closing erosion (`delta = max(0, r_min_sdf - r_default)`).
   * Interior pinholes stay closed because FIM reinitialized from the inflated outer envelope,
   * while the `phi_surface = 0` free surface returns to the physical particle radius envelope. */
  const float delta_erode = std::max(0.0f, r_min_sdf - r_default);
  if (!positions.is_empty() && delta_erode > 0.0f) {
    threading::parallel_for(IndexRange(num_tiles), 16, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int64_t base = t << 9;
        for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
          const int64_t vox = base | loc;
          float phi = std::min(grid.phi_surface[vox] + delta_erode, bg_dist);
          if (has_sink) {
            phi = std::max(phi, -grid.phi_sink[vox]);
          }
          grid.phi_surface[vox] = phi;
        }
      }
    });
  }

  /* Step 5: Post-FIM out-of-domain ghost cleanup (`bg_dist`). In Full-Volume mode clear all
   * out-of-domain voxels; in Narrow-Band mode preserve only the 1-cell closed-wall Neumann halo
   * needed for smooth wall-adjacent SDF interpolation while preventing unbounded ghost growth. */
  if (grid.implicit_box_domain) {
    cleanup_out_of_closed_domain_phi(grid, bg_dist, settings.enable_narrow_band);
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Stage 03f: Wavefront MAC Velocity Extrapolation
 * \{ */

void flip_extrapolate_mac_velocity(FlipSparseMacGrid &grid,
                                   const int layers,
                                   const bool into_solids_first,
                                   const bool preserve_apic_p2g_gradient)
{
  const int num_tiles = grid.num_tiles;
  const int64_t n_vox = grid.total_voxels();
  if (num_tiles == 0 || (layers <= 0 && !into_solids_first)) {
    return;
  }

  static constexpr int kNbr6[6][3] = {
      {-1, 0, 0},
      {1, 0, 0},
      {0, -1, 0},
      {0, 1, 0},
      {0, 0, -1},
      {0, 0, 1},
  };

  Array<float> next_vel(n_vox);
  Array<uint8_t> next_valid(n_vox);
  Array<uint8_t> init_valid;
  Array<float> delta;
  Array<float> next_delta;
  if (preserve_apic_p2g_gradient) {
    init_valid.reinitialize(n_vox);
    delta.reinitialize(n_vox);
    next_delta.reinitialize(n_vox);
  }

  const bool has_pressuresurface = grid.has_boundary_volumes &&
                                   !grid.phi_pressuresurface.is_empty();

  for (int axis = 0; axis < 3; ++axis) {
    MutableSpan<float> vel_a = grid.vel[axis].as_mutable_span();
    const Span<float> old_a = grid.vel_old[axis].as_span();
    const Span<float> p2g_w_a = grid.p2g_weight[axis].as_span();
    MutableSpan<uint8_t> valid_a = grid.face_valid[axis].as_mutable_span();
    const Span<float> open_a = grid.open_weight[axis].as_span();

    const bool do_apic_delta = preserve_apic_p2g_gradient && (old_a.size() == n_vox) &&
                               (p2g_w_a.size() == n_vox);
    if (do_apic_delta) {
      init_valid.as_mutable_span().copy_from(valid_a);
      threading::parallel_for(IndexRange(n_vox), 4096, [&](const IndexRange range) {
        for (const int64_t v : range) {
          delta[v] = (valid_a[v] != 0) ? (vel_a[v] - old_a[v]) : 0.0f;
        }
      });
    }

    const int di_axis = -int(axis == 0);
    const int dj_axis = -int(axis == 1);
    const int dk_axis = -int(axis == 2);

    auto run_wavefront_passes = [&](const int pass_count, const bool solid_only) {
      for (int pass = 0; pass < pass_count; ++pass) {
        std::atomic<int64_t> newly_valid{0};
        threading::parallel_for(IndexRange(num_tiles), 8, [&](const IndexRange range) {
          int64_t local_added = 0;
          for (const int64_t t : range) {
            const int tid = int(t);
            const int64_t base = t << 9;
            for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
              const int64_t vox = base | loc;
              if (valid_a[vox] != 0) {
                next_vel[vox] = vel_a[vox];
                if (do_apic_delta) {
                  next_delta[vox] = delta[vox];
                }
                next_valid[vox] = 1;
                continue;
              }
              if (solid_only) {
                const int nv_lo = grid.neighbor_voxel(tid, loc, di_axis, dj_axis, dk_axis);
                const float ps_hi = grid.phi_solid[vox];
                const float ps_lo = (nv_lo >= 0) ? grid.phi_solid[nv_lo] : ps_hi;
                if (std::min(ps_hi, ps_lo) >= 0.0f) {
                  next_vel[vox] = vel_a[vox];
                  if (do_apic_delta) {
                    next_delta[vox] = delta[vox];
                  }
                  next_valid[vox] = 0;
                  continue;
                }
              }

              float sum = 0.0f;
              float d_sum = 0.0f;
              int count = 0;
              for (int n = 0; n < 6; ++n) {
                const int nv = grid.neighbor_voxel(
                    tid, loc, kNbr6[n][0], kNbr6[n][1], kNbr6[n][2]);
                if (nv >= 0 && valid_a[nv] != 0) {
                  sum += vel_a[nv];
                  if (do_apic_delta) {
                    d_sum += delta[nv];
                  }
                  ++count;
                }
              }

              if (count > 0) {
                const float inv_cnt = 1.0f / float(count);
                next_vel[vox] = sum * inv_cnt;
                if (do_apic_delta) {
                  next_delta[vox] = d_sum * inv_cnt;
                }
                next_valid[vox] = 1;
                ++local_added;
              }
              else {
                next_vel[vox] = vel_a[vox];
                if (do_apic_delta) {
                  next_delta[vox] = delta[vox];
                }
                next_valid[vox] = 0;
              }
            }
          }
          if (local_added > 0) {
            newly_valid.fetch_add(local_added, std::memory_order_relaxed);
          }
        });

        vel_a.copy_from(next_vel);
        if (do_apic_delta) {
          delta.as_mutable_span().copy_from(next_delta);
        }
        valid_a.copy_from(next_valid);
        if (newly_valid.load(std::memory_order_relaxed) == 0) {
          break;
        }
      }
    };

    if (into_solids_first) {
      /* Propagate 2 layers inward into retreating solids so nearby particles never sample 0. */
      run_wavefront_passes(2, true);
    }
    if (layers > 0) {
      run_wavefront_passes(layers, false);
    }

    /* Preserve P2G APIC spatial velocity gradients on outer particle-supported faces by
     * applying the extrapolated velocity delta on top of `vel_old` (`T04`/`T08`). */
    if (do_apic_delta) {
      const int di = -int(axis == 0);
      const int dj = -int(axis == 1);
      const int dk = -int(axis == 2);
      threading::parallel_for(IndexRange(num_tiles), 8, [&](const IndexRange range) {
        for (const int64_t t : range) {
          const int tid = int(t);
          const int64_t base = t << 9;
          for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
            const int64_t vox = base | loc;
            if (init_valid[vox] != 0 || valid_a[vox] == 0) {
              continue;
            }
            if (p2g_w_a[vox] <= 1.0e-7f || open_a[vox] <= 0.0f) {
              continue;
            }
            if (has_pressuresurface) {
              const float pp0 = grid.phi_pressuresurface[vox];
              const int nv_neg = grid.neighbor_voxel(tid, loc, di, dj, dk);
              const float pp1 = (nv_neg >= 0) ? grid.phi_pressuresurface[nv_neg] : pp0;
              if (std::min(pp0, pp1) < 0.0f) {
                continue;
              }
            }
            vel_a[vox] = old_a[vox] + delta[vox];
          }
        }
      });
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Stage 06: Post-Source Narrow-Band Eulerian Grid Advection
 * \{ */

void flip_advect_narrowband_grids(FlipSparseMacGrid &grid,
                                  const FlipSolverSettings &settings,
                                  const float substep_dt)
{
  const int num_tiles = grid.num_tiles;
  const int64_t n_vox = grid.total_voxels();
  if (num_tiles == 0 || substep_dt <= 0.0f) {
    return;
  }

  Array<float> scratch_a;
  Array<float> scratch_b;

  /* Stage 6a: Warm-start pressure advection (Clamped MacCormack). */
  if (settings.warm_start_pressure && !grid.pressure.is_empty()) {
    scratch_a.reinitialize(n_vox);
    scratch_b.reinitialize(n_vox);
    advect_cell_scalar_maccormack(grid,
                                  grid.pressure.as_span(),
                                  scratch_b.as_mutable_span(),
                                  scratch_a.as_mutable_span(),
                                  0.0f,
                                  substep_dt);
    grid.pressure.as_mutable_span().copy_from(scratch_b);
    reset_closed_wall_out_of_domain_field(grid, grid.pressure.as_mutable_span(), 0.0f);
  }

  if (!settings.enable_narrow_band) {
    return;
  }

  const float reinit_band_cells = std::max(4.5f, settings.narrow_band_width + 3.0f);
  const float bg_dist = reinit_band_cells * grid.dx;

  if (scratch_a.is_empty()) {
    scratch_a.reinitialize(n_vox);
  }
  if (scratch_b.is_empty()) {
    scratch_b.reinitialize(n_vox);
  }

  /* Stage 6b.1: Monotone Semi-Lagrangian advection of `phi_surface` (preserves SDF monotonicity),
   * followed by solid clipping, source union, sink carving, and FIM reinitialization. */
  const bool has_source = grid.has_boundary_volumes && !grid.phi_source.is_empty();
  const bool has_sink = grid.has_boundary_volumes && !grid.phi_sink.is_empty();

  threading::parallel_for(IndexRange(num_tiles), 4, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int tid = int(t);
      const int64_t base = t << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t vox = base | loc;
        const float3 xc = grid.cell_center_world(tid, loc);
        const float3 back_p = backtrace_midpoint(grid, xc, substep_dt);
        float phi = grid.sample_cell_scalar(grid.phi_surface, back_p, bg_dist);
        /* Prevent fluid SDF from penetrating solids. */
        phi = std::max(phi, -grid.phi_solid[vox]);
        if (has_source) {
          phi = std::min(phi, grid.phi_source[vox]);
        }
        if (has_sink) {
          phi = std::max(phi, -grid.phi_sink[vox]);
        }
        scratch_a[vox] = phi;
      }
    }
  });
  grid.phi_surface.as_mutable_span().copy_from(scratch_a);
  if (grid.implicit_box_domain) {
    mirror_closed_wall_phi(grid);
  }
  const int fim_sweeps = std::clamp(int(std::ceil(reinit_band_cells * 0.5f)) + 3, 4, 10);
  flip_fim_reinitialize_sdf(grid, grid.phi_surface.as_mutable_span(), reinit_band_cells, fim_sweeps);
  if (grid.implicit_box_domain) {
    cleanup_out_of_closed_domain_phi(grid, bg_dist, settings.enable_narrow_band);
  }

  /* Stage 6b.2: Clamped Modified MacCormack advection of staggered MAC velocity `vel[0..2]`. */
  for (int axis = 0; axis < 3; ++axis) {
    const Span<float> src_u = grid.vel[axis].as_span();
    MutableSpan<float> hat_u = scratch_a.as_mutable_span();
    MutableSpan<float> dst_u = grid.vel_temp[axis].as_mutable_span();

    threading::parallel_for(IndexRange(num_tiles), 4, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int tid = int(t);
        const int64_t base = t << 9;
        for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
          const float3 xf = grid.face_position_world(axis, tid, loc);
          const float3 back_p = backtrace_midpoint(grid, xf, substep_dt);
          hat_u[base | loc] = grid.sample_mac_axis(axis, back_p, src_u);
        }
      }
    });

    threading::parallel_for(IndexRange(num_tiles), 4, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int tid = int(t);
        const int64_t base = t << 9;
        for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
          const int64_t vox = base | loc;
          const float3 xf = grid.face_position_world(axis, tid, loc);
          const float3 back_p = backtrace_midpoint(grid, xf, substep_dt);
          const float3 fwd_p = backtrace_midpoint(grid, xf, -substep_dt);

          float sl_val = 0.0f;
          float vmin = 0.0f;
          float vmax = 0.0f;
          sample_mac_axis_with_bounds(grid, axis, src_u, back_p, sl_val, vmin, vmax);
          const float rev_val = grid.sample_mac_axis(axis, fwd_p, hat_u);
          const float mc_val = hat_u[vox] + 0.5f * (src_u[vox] - rev_val);
          dst_u[vox] = std::clamp(mc_val, vmin, vmax);
        }
      }
    });
  }
  for (int axis = 0; axis < 3; ++axis) {
    grid.vel[axis].as_mutable_span().copy_from(grid.vel_temp[axis]);
  }
  zero_closed_wall_outer_mac_vel(grid);

  /* Stage 6b.3: Clamped MacCormack advection of paired custom Narrow-Band channels. */
  for (FlipGridScalarChannel &ch : grid.paired_scalars) {
    if (ch.data.size() != n_vox) {
      continue;
    }
    advect_cell_scalar_maccormack(grid,
                                  ch.data.as_span(),
                                  ch.temp.as_mutable_span(),
                                  scratch_a.as_mutable_span(),
                                  ch.background,
                                  substep_dt);
    ch.data.as_mutable_span().copy_from(ch.temp);
    reset_closed_wall_out_of_domain_field(grid, ch.data.as_mutable_span(), ch.background);
  }
  if (!grid.paired_vec3s.is_empty()) {
    Array<float3> vec_hat(n_vox);
    for (FlipGridVec3Channel &ch : grid.paired_vec3s) {
      if (ch.data.size() != n_vox) {
        continue;
      }
      advect_cell_vec3_maccormack(grid,
                                  ch.data.as_span(),
                                  ch.temp.as_mutable_span(),
                                  vec_hat.as_mutable_span(),
                                  ch.background,
                                  substep_dt);
      ch.data.as_mutable_span().copy_from(ch.temp);
      reset_closed_wall_out_of_domain_field(grid, ch.data.as_mutable_span(), ch.background);
    }
  }
}

/** \} */

}  // namespace blender::geometry
