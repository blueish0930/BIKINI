/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "flip_solver_private.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "BLI_array.hh"
#include "BLI_index_range.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"

namespace blender::geometry {

namespace {

static constexpr float FLIP_OPEN_WEIGHT_FLOOR = 0.025f;
static constexpr float FLIP_SURFACE_WEIGHT_FLOOR = 0.01f;
static constexpr float FLIP_GFM_THETA_MIN = 0.05f;

static uint8_t neg_bound_bit(const int axis)
{
  return uint8_t((axis == 0) ? FLIP_BOUND_X_NEG :
                 (axis == 1) ? FLIP_BOUND_Y_NEG :
                               FLIP_BOUND_Z_NEG);
}

static uint8_t pos_bound_bit(const int axis)
{
  return uint8_t((axis == 0) ? FLIP_BOUND_X_POS :
                 (axis == 1) ? FLIP_BOUND_Y_POS :
                               FLIP_BOUND_Z_POS);
}

static bool face_is_closed_domain_wall(const FlipSparseMacGrid &grid,
                                       const int axis,
                                       const int gi,
                                       const int gj,
                                       const int gk)
{
  if (!grid.implicit_box_domain) {
    return false;
  }
  const int coord = (axis == 0) ? gi : ((axis == 1) ? gj : gk);
  const int min_c = grid.domain_min_cell[axis];
  const int max_c = grid.domain_max_cell[axis];
  if (coord <= min_c && (grid.closed_bounds_mask & neg_bound_bit(axis)) != 0) {
    return true;
  }
  if (coord >= max_c && (grid.closed_bounds_mask & pos_bound_bit(axis)) != 0) {
    return true;
  }
  return false;
}

/**
 * Exact area fraction of a linear scalar field > 0 on a 2D triangle with corner values (a, b, c).
 * Returns 0.0 if all corners are <= 0 (so a flat solid wall aligned with a MAC face gives 0.0).
 */
static float tri_positive_fraction(float a, float b, float c)
{
  if (a > b) {
    std::swap(a, b);
  }
  if (b > c) {
    std::swap(b, c);
  }
  if (a > b) {
    std::swap(a, b);
  }
  if (c <= 0.0f) {
    return 0.0f;
  }
  if (a >= 0.0f) {
    return 1.0f;
  }
  if (b <= 0.0f) {
    const float t0 = c / (c - a);
    const float t1 = c / (c - b);
    return std::clamp(t0 * t1, 0.0f, 1.0f);
  }
  const float t1 = (-a) / (b - a);
  const float t2 = (-a) / (c - a);
  return std::clamp(1.0f - t1 * t2, 0.0f, 1.0f);
}

/** Orientation-invariant area fraction of `field > 0` on a 2D quad via 4-triangle center split. */
static float quad_positive_fraction(const float f00,
                                    const float f10,
                                    const float f01,
                                    const float f11)
{
  if (f00 <= 0.0f && f10 <= 0.0f && f01 <= 0.0f && f11 <= 0.0f) {
    return 0.0f;
  }
  if (f00 > 0.0f && f10 > 0.0f && f01 > 0.0f && f11 > 0.0f) {
    return 1.0f;
  }
  const float fc = 0.25f * (f00 + f10 + f01 + f11);
  return 0.25f * (tri_positive_fraction(f00, f10, fc) + tri_positive_fraction(f10, f11, fc) +
                  tri_positive_fraction(f11, f01, fc) + tri_positive_fraction(f01, f00, fc));
}

/**
 * 3x3 supersampled face area fraction where `sign_mult * field > 0` over the MAC face square.
 * Evaluates a 4x4 grid of corners across [-0.5*dx, +0.5*dx]^2 and integrates 9 sub-quads.
 */
static float supersample_face_fraction_3x3(const FlipSparseMacGrid &grid,
                                           const Span<float> field,
                                           const float background,
                                           const float sign_mult,
                                           const int axis,
                                           const int tile_id,
                                           const int local_idx)
{
  const float3 center = grid.face_position_world(axis, tile_id, local_idx);
  const int t1 = (axis + 1) % 3;
  const int t2 = (axis + 2) % 3;
  const float offsets[4] = {
      -0.5f * grid.dx,
      -(1.0f / 6.0f) * grid.dx,
      +(1.0f / 6.0f) * grid.dx,
      +0.5f * grid.dx,
  };

  float vals[4][4];
  for (int m = 0; m < 4; ++m) {
    for (int n = 0; n < 4; ++n) {
      float3 p = center;
      p[t1] += offsets[m];
      p[t2] += offsets[n];
      vals[m][n] = sign_mult * grid.sample_cell_scalar(field, p, background);
    }
  }

  float sum = 0.0f;
  for (int m = 0; m < 3; ++m) {
    for (int n = 0; n < 3; ++n) {
      sum += quad_positive_fraction(vals[m][n], vals[m + 1][n], vals[m][n + 1], vals[m + 1][n + 1]);
    }
  }
  return std::clamp(sum * (1.0f / 9.0f), 0.0f, 1.0f);
}

/**
 * 3x3 quadrature liquid surface fraction matching GPU `k_compute_cutcell_and_surface_weights`:
 * strictly zero on air (`pf >= 0`) and linear ramp `clamp(-pf * inv_dx, 0, 1)` inside liquid.
 */
static float supersample_surface_weight_3x3(const FlipSparseMacGrid &grid,
                                            const Span<float> phi_surface_ext,
                                            const float background,
                                            const int axis,
                                            const int tile_id,
                                            const int local_idx)
{
  const float3 center = grid.face_position_world(axis, tile_id, local_idx);
  const int t1 = (axis + 1) % 3;
  const int t2 = (axis + 2) % 3;
  const float offsets[3] = {-(1.0f / 3.0f) * grid.dx, 0.0f, +(1.0f / 3.0f) * grid.dx};

  float sum = 0.0f;
  for (int m = 0; m < 3; ++m) {
    for (int n = 0; n < 3; ++n) {
      float3 p = center;
      p[t1] += offsets[m];
      p[t2] += offsets[n];
      const float pf = grid.sample_cell_scalar(phi_surface_ext, p, background);
      sum += (pf < 0.0f) ? std::clamp(-pf * grid.inv_dx, 0.0f, 1.0f) : 0.0f;
    }
  }
  return std::clamp(sum * (1.0f / 9.0f), 0.0f, 1.0f);
}

static bool compute_waterline_basis(const FlipSolverSettings &settings,
                                    float3 &r_up_dir,
                                    float &r_grav_mag)
{
  const float g_sq = math::dot(settings.gravity, settings.gravity);
  if (g_sq > 1.0e-12f) {
    r_grav_mag = std::sqrt(g_sq);
    r_up_dir = -settings.gravity / r_grav_mag;
  }
  else {
    r_grav_mag = 9.80665f;
    r_up_dir = float3(0.0f, 0.0f, 1.0f);
  }
  return settings.enable_waterline;
}

static float waterline_sdf_at_world(const FlipSolverSettings &settings,
                                    const float3 &up_dir,
                                    const float3 &world_pos)
{
  return math::dot(world_pos - settings.waterline_origin, up_dir) - settings.waterline_height;
}

static bool cell_in_waterline_side_band(const FlipSparseMacGrid &grid,
                                        const FlipSolverSettings &settings,
                                        const int tile_id,
                                        const int local_idx,
                                        const float3 &world_pos)
{
  const float band_dist = std::max(settings.waterline_band, 0.5f) * grid.dx;
  if (grid.implicit_box_domain) {
    /* Distance inward from the 4 side walls (X and Y bounds). */
    const float dx_min = world_pos.x - grid.domain_min.x;
    const float dx_max = grid.domain_max.x - world_pos.x;
    const float dy_min = world_pos.y - grid.domain_min.y;
    const float dy_max = grid.domain_max.y - world_pos.y;
    const float dz_min = world_pos.z - grid.domain_min.z;
    const float dz_max = grid.domain_max.z - world_pos.z;
    if (dx_min < 0.0f || dx_max < 0.0f || dy_min < 0.0f || dy_max < 0.0f || dz_min < 0.0f ||
        dz_max < 0.0f)
    {
      return false;
    }
    const float side_dist = std::min({dx_min, dx_max, dy_min, dy_max});
    return side_dist <= band_dist;
  }
  const float phi_dom = grid.domain_sdf_at_cell(tile_id, local_idx);
  return phi_dom <= 0.0f && phi_dom >= -band_dist;
}

/* -------------------------------------------------------------------- */
/** \name 4-Level Tile-Aligned Galerkin Multigrid Hierarchy
 * \{ */

struct TileMgLevel {
  int dim = 8;             /* Cells per tile axis: 8, 4, 2, 1. */
  int shift = 3;           /* log2(dim): 3, 2, 1, 0. */
  int mask = 7;            /* dim - 1: 7, 3, 1, 0. */
  int cells_per_tile = 512; /* dim^3: 512, 64, 8, 1. */
  int num_tiles = 0;

  Array<double> diag;      /* Strictly > 0 for active DOFs, 0 for inactive cells. */
  Array<double> inv_diag;  /* 1.0 / diag for active DOFs, 0 for inactive cells. */
  Array<double> dir_diag;  /* Diagonal excess (Dirichlet + gauge) >= 0 for Galerkin coarsening. */
  Array<double> off_x;     /* Positive coupling weight w_{c, c+x} >= 0. */
  Array<double> off_y;     /* Positive coupling weight w_{c, c+y} >= 0. */
  Array<double> off_z;     /* Positive coupling weight w_{c, c+z} >= 0. */

  Array<double> rhs;
  Array<double> sol;
  Array<double> res;

  void allocate(const int level_dim, const int n_tiles)
  {
    this->dim = level_dim;
    this->shift = (level_dim == 8) ? 3 : ((level_dim == 4) ? 2 : ((level_dim == 2) ? 1 : 0));
    this->mask = level_dim - 1;
    this->cells_per_tile = level_dim * level_dim * level_dim;
    this->num_tiles = n_tiles;
    const int64_t n = int64_t(n_tiles) * int64_t(this->cells_per_tile);
    this->diag.reinitialize(n);
    this->inv_diag.reinitialize(n);
    this->dir_diag.reinitialize(n);
    this->off_x.reinitialize(n);
    this->off_y.reinitialize(n);
    this->off_z.reinitialize(n);
    this->rhs.reinitialize(n);
    this->sol.reinitialize(n);
    this->res.reinitialize(n);
  }

  inline int local_index(const int lx, const int ly, const int lz) const
  {
    return lx | (ly << this->shift) | (lz << (2 * this->shift));
  }

  inline int64_t voxel_index(const int tid, const int lx, const int ly, const int lz) const
  {
    return int64_t(tid) * int64_t(this->cells_per_tile) + this->local_index(lx, ly, lz);
  }

  inline int64_t neighbor_index(const FlipSparseMacGrid &grid,
                                const int tid,
                                const int lx,
                                const int ly,
                                const int lz,
                                const int di,
                                const int dj,
                                const int dk) const
  {
    int nx = lx + di;
    int ny = ly + dj;
    int nz = lz + dk;
    int dtx = 0;
    int dty = 0;
    int dtz = 0;
    if (nx < 0) {
      nx += this->dim;
      dtx = -1;
    }
    else if (nx >= this->dim) {
      nx -= this->dim;
      dtx = 1;
    }
    if (ny < 0) {
      ny += this->dim;
      dty = -1;
    }
    else if (ny >= this->dim) {
      ny -= this->dim;
      dty = 1;
    }
    if (nz < 0) {
      nz += this->dim;
      dtz = -1;
    }
    else if (nz >= this->dim) {
      nz -= this->dim;
      dtz = 1;
    }
    if ((dtx | dty | dtz) == 0) {
      return int64_t(tid) * int64_t(this->cells_per_tile) + this->local_index(nx, ny, nz);
    }
    const int nbr_tile =
        grid.tile_neighbors[tid * FLIP_NBR_COUNT + flip_nbr27_index(dtx, dty, dtz)];
    if (nbr_tile < 0) {
      return -1;
    }
    return int64_t(nbr_tile) * int64_t(this->cells_per_tile) + this->local_index(nx, ny, nz);
  }
};

/** Exact Galerkin coarsening A_coarse = P^T A_fine P (piecewise-constant P, R = P^T). */
static void mg_build_coarse_level(const FlipSparseMacGrid &grid,
                                  const TileMgLevel &fine,
                                  TileMgLevel &coarse)
{
  const int cdim = fine.dim >> 1;
  coarse.allocate(cdim, fine.num_tiles);

  /* Pass 1: Aggregate Dirichlet diagonal excess and inter-coarse-cell off-diagonal couplings. */
  threading::parallel_for(IndexRange(coarse.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      for (int cz = 0; cz < cdim; ++cz) {
        for (int cy = 0; cy < cdim; ++cy) {
          for (int cx = 0; cx < cdim; ++cx) {
            const int64_t cidx = coarse.voxel_index(tid, cx, cy, cz);
            const int fx0 = cx << 1;
            const int fy0 = cy << 1;
            const int fz0 = cz << 1;

            double dir_sum = 0.0;
            double wx_sum = 0.0;
            double wy_sum = 0.0;
            double wz_sum = 0.0;

            for (int dz = 0; dz < 2; ++dz) {
              for (int dy = 0; dy < 2; ++dy) {
                for (int dx_i = 0; dx_i < 2; ++dx_i) {
                  const int64_t fidx = fine.voxel_index(tid, fx0 + dx_i, fy0 + dy, fz0 + dz);
                  dir_sum += fine.dir_diag[fidx];
                  if (dx_i == 1) {
                    wx_sum += fine.off_x[fidx];
                  }
                  if (dy == 1) {
                    wy_sum += fine.off_y[fidx];
                  }
                  if (dz == 1) {
                    wz_sum += fine.off_z[fidx];
                  }
                }
              }
            }

            coarse.dir_diag[cidx] = dir_sum;
            coarse.off_x[cidx] = wx_sum;
            coarse.off_y[cidx] = wy_sum;
            coarse.off_z[cidx] = wz_sum;
          }
        }
      }
    }
  });

  /* Pass 2: Compute exact coarse diagonal = dir_diag + sum of all 6 incident couplings. */
  threading::parallel_for(IndexRange(coarse.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      for (int cz = 0; cz < cdim; ++cz) {
        for (int cy = 0; cy < cdim; ++cy) {
          for (int cx = 0; cx < cdim; ++cx) {
            const int64_t cidx = coarse.voxel_index(tid, cx, cy, cz);
            const int64_t nx_neg = coarse.neighbor_index(grid, tid, cx, cy, cz, -1, 0, 0);
            const int64_t ny_neg = coarse.neighbor_index(grid, tid, cx, cy, cz, 0, -1, 0);
            const int64_t nz_neg = coarse.neighbor_index(grid, tid, cx, cy, cz, 0, 0, -1);

            const double w_xm = (nx_neg >= 0) ? coarse.off_x[nx_neg] : 0.0;
            const double w_ym = (ny_neg >= 0) ? coarse.off_y[ny_neg] : 0.0;
            const double w_zm = (nz_neg >= 0) ? coarse.off_z[nz_neg] : 0.0;
            const double d = coarse.dir_diag[cidx] + coarse.off_x[cidx] + coarse.off_y[cidx] +
                             coarse.off_z[cidx] + w_xm + w_ym + w_zm;
            coarse.diag[cidx] = d;
            coarse.inv_diag[cidx] = (d > 1.0e-18) ? (1.0 / d) : 0.0;
          }
        }
      }
    }
  });
}

static void mg_apply_spmv(const FlipSparseMacGrid &grid,
                          const TileMgLevel &lvl,
                          const Span<double> x,
                          const MutableSpan<double> out)
{
  const int dim = lvl.dim;
  threading::parallel_for(IndexRange(lvl.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      for (int lz = 0; lz < dim; ++lz) {
        for (int ly = 0; ly < dim; ++ly) {
          for (int lx = 0; lx < dim; ++lx) {
            const int64_t idx = lvl.voxel_index(tid, lx, ly, lz);
            const double d = lvl.diag[idx];
            if (d <= 0.0) {
              out[idx] = 0.0;
              continue;
            }
            double val = d * x[idx];
            const double wxp = lvl.off_x[idx];
            if (wxp > 0.0) {
              const int64_t n = lvl.neighbor_index(grid, tid, lx, ly, lz, 1, 0, 0);
              if (n >= 0) {
                val -= wxp * x[n];
              }
            }
            const double wyp = lvl.off_y[idx];
            if (wyp > 0.0) {
              const int64_t n = lvl.neighbor_index(grid, tid, lx, ly, lz, 0, 1, 0);
              if (n >= 0) {
                val -= wyp * x[n];
              }
            }
            const double wzp = lvl.off_z[idx];
            if (wzp > 0.0) {
              const int64_t n = lvl.neighbor_index(grid, tid, lx, ly, lz, 0, 0, 1);
              if (n >= 0) {
                val -= wzp * x[n];
              }
            }
            const int64_t nxm = lvl.neighbor_index(grid, tid, lx, ly, lz, -1, 0, 0);
            if (nxm >= 0 && lvl.off_x[nxm] > 0.0) {
              val -= lvl.off_x[nxm] * x[nxm];
            }
            const int64_t nym = lvl.neighbor_index(grid, tid, lx, ly, lz, 0, -1, 0);
            if (nym >= 0 && lvl.off_y[nym] > 0.0) {
              val -= lvl.off_y[nym] * x[nym];
            }
            const int64_t nzm = lvl.neighbor_index(grid, tid, lx, ly, lz, 0, 0, -1);
            if (nzm >= 0 && lvl.off_z[nzm] > 0.0) {
              val -= lvl.off_z[nzm] * x[nzm];
            }
            out[idx] = val;
          }
        }
      }
    }
  });
}

/**
 * Single Red or Black Gauss-Seidel sweep (exact race-free 2-coloring across all tile boundaries).
 * Pre-smooth uses (color 0 -> color 1); post-smooth uses exact reverse (color 1 -> color 0) so
 * the complete V-cycle preconditioner is strictly symmetric positive-definite (M = M^T > 0).
 */
static void mg_smooth_rb_color(const FlipSparseMacGrid &grid,
                               const TileMgLevel &lvl,
                               const Span<double> rhs,
                               const MutableSpan<double> sol,
                               const int color)
{
  const int dim = lvl.dim;
  threading::parallel_for(IndexRange(lvl.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      const int tile_parity = (dim == 1) ?
                                  ((grid.tile_coords[tid].x + grid.tile_coords[tid].y +
                                    grid.tile_coords[tid].z) &
                                   1) :
                                  0;
      for (int lz = 0; lz < dim; ++lz) {
        for (int ly = 0; ly < dim; ++ly) {
          for (int lx = 0; lx < dim; ++lx) {
            if ((((lx + ly + lz) + tile_parity) & 1) != color) {
              continue;
            }
            const int64_t idx = lvl.voxel_index(tid, lx, ly, lz);
            const double inv_d = lvl.inv_diag[idx];
            if (inv_d <= 0.0) {
              sol[idx] = 0.0;
              continue;
            }
            double sum = rhs[idx];
            const double wxp = lvl.off_x[idx];
            if (wxp > 0.0) {
              const int64_t n = lvl.neighbor_index(grid, tid, lx, ly, lz, 1, 0, 0);
              if (n >= 0) {
                sum += wxp * sol[n];
              }
            }
            const double wyp = lvl.off_y[idx];
            if (wyp > 0.0) {
              const int64_t n = lvl.neighbor_index(grid, tid, lx, ly, lz, 0, 1, 0);
              if (n >= 0) {
                sum += wyp * sol[n];
              }
            }
            const double wzp = lvl.off_z[idx];
            if (wzp > 0.0) {
              const int64_t n = lvl.neighbor_index(grid, tid, lx, ly, lz, 0, 0, 1);
              if (n >= 0) {
                sum += wzp * sol[n];
              }
            }
            const int64_t nxm = lvl.neighbor_index(grid, tid, lx, ly, lz, -1, 0, 0);
            if (nxm >= 0 && lvl.off_x[nxm] > 0.0) {
              sum += lvl.off_x[nxm] * sol[nxm];
            }
            const int64_t nym = lvl.neighbor_index(grid, tid, lx, ly, lz, 0, -1, 0);
            if (nym >= 0 && lvl.off_y[nym] > 0.0) {
              sum += lvl.off_y[nym] * sol[nym];
            }
            const int64_t nzm = lvl.neighbor_index(grid, tid, lx, ly, lz, 0, 0, -1);
            if (nzm >= 0 && lvl.off_z[nzm] > 0.0) {
              sum += lvl.off_z[nzm] * sol[nzm];
            }
            sol[idx] = sum * inv_d;
          }
        }
      }
    }
  });
}

static void mg_restrict_residual(const FlipSparseMacGrid &grid,
                                 const TileMgLevel &fine,
                                 const Span<double> fine_rhs,
                                 const Span<double> fine_sol,
                                 TileMgLevel &coarse)
{
  const int cdim = coarse.dim;
  const int fdim = fine.dim;

  /* Compute fine residual r_f = b_f - A_f x_f and restrict r_c = P^T r_f in one fused tile pass. */
  threading::parallel_for(IndexRange(coarse.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      for (int cz = 0; cz < cdim; ++cz) {
        for (int cy = 0; cy < cdim; ++cy) {
          for (int cx = 0; cx < cdim; ++cx) {
            const int64_t cidx = coarse.voxel_index(tid, cx, cy, cz);
            if (coarse.diag[cidx] <= 0.0) {
              coarse.rhs[cidx] = 0.0;
              coarse.sol[cidx] = 0.0;
              continue;
            }
            const int fx0 = cx << 1;
            const int fy0 = cy << 1;
            const int fz0 = cz << 1;
            double r_sum = 0.0;
            for (int dz = 0; dz < 2; ++dz) {
              const int fz = fz0 + dz;
              for (int dy = 0; dy < 2; ++dy) {
                const int fy = fy0 + dy;
                for (int dx_i = 0; dx_i < 2; ++dx_i) {
                  const int fx = fx0 + dx_i;
                  const int64_t fidx = fine.voxel_index(tid, fx, fy, fz);
                  const double d = fine.diag[fidx];
                  if (d <= 0.0) {
                    continue;
                  }
                  double ax = d * fine_sol[fidx];
                  const double wxp = fine.off_x[fidx];
                  if (wxp > 0.0) {
                    const int64_t n = fine.neighbor_index(grid, tid, fx, fy, fz, 1, 0, 0);
                    if (n >= 0) {
                      ax -= wxp * fine_sol[n];
                    }
                  }
                  const double wyp = fine.off_y[fidx];
                  if (wyp > 0.0) {
                    const int64_t n = fine.neighbor_index(grid, tid, fx, fy, fz, 0, 1, 0);
                    if (n >= 0) {
                      ax -= wyp * fine_sol[n];
                    }
                  }
                  const double wzp = fine.off_z[fidx];
                  if (wzp > 0.0) {
                    const int64_t n = fine.neighbor_index(grid, tid, fx, fy, fz, 0, 0, 1);
                    if (n >= 0) {
                      ax -= wzp * fine_sol[n];
                    }
                  }
                  const int64_t nxm = fine.neighbor_index(grid, tid, fx, fy, fz, -1, 0, 0);
                  if (nxm >= 0 && fine.off_x[nxm] > 0.0) {
                    ax -= fine.off_x[nxm] * fine_sol[nxm];
                  }
                  const int64_t nym = fine.neighbor_index(grid, tid, fx, fy, fz, 0, -1, 0);
                  if (nym >= 0 && fine.off_y[nym] > 0.0) {
                    ax -= fine.off_y[nym] * fine_sol[nym];
                  }
                  const int64_t nzm = fine.neighbor_index(grid, tid, fx, fy, fz, 0, 0, -1);
                  if (nzm >= 0 && fine.off_z[nzm] > 0.0) {
                    ax -= fine.off_z[nzm] * fine_sol[nzm];
                  }
                  r_sum += (fine_rhs[fidx] - ax);
                }
              }
            }
            coarse.rhs[cidx] = r_sum;
            coarse.sol[cidx] = 0.0;
          }
        }
      }
    }
  });
  (void)fdim;
}

static void mg_prolongate_add(const TileMgLevel &coarse,
                              const TileMgLevel &fine,
                              const MutableSpan<double> fine_sol)
{
  const int cdim = coarse.dim;
  threading::parallel_for(IndexRange(coarse.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      for (int cz = 0; cz < cdim; ++cz) {
        for (int cy = 0; cy < cdim; ++cy) {
          for (int cx = 0; cx < cdim; ++cx) {
            const double val = coarse.sol[coarse.voxel_index(tid, cx, cy, cz)];
            if (val == 0.0) {
              continue;
            }
            const int fx0 = cx << 1;
            const int fy0 = cy << 1;
            const int fz0 = cz << 1;
            for (int dz = 0; dz < 2; ++dz) {
              for (int dy = 0; dy < 2; ++dy) {
                for (int dx_i = 0; dx_i < 2; ++dx_i) {
                  const int64_t fidx = fine.voxel_index(tid, fx0 + dx_i, fy0 + dy, fz0 + dz);
                  if (fine.diag[fidx] > 0.0) {
                    fine_sol[fidx] += val;
                  }
                }
              }
            }
          }
        }
      }
    }
  });
}

static void mg_v_cycle(const FlipSparseMacGrid &grid,
                       std::array<TileMgLevel, 4> &levels,
                       const Span<double> r0,
                       const MutableSpan<double> z0)
{
  /* Zero initial guess on level 0. */
  threading::parallel_for(IndexRange(z0.size()), 8192, [&](const IndexRange range) {
    for (const int64_t i : range) {
      z0[i] = 0.0;
    }
  });

  /* Downward sweep: Levels 0 -> 1 -> 2 -> 3. */
  constexpr int pre_sweeps = 2;
  for (int s = 0; s < pre_sweeps; ++s) {
    mg_smooth_rb_color(grid, levels[0], r0, z0, 0);
    mg_smooth_rb_color(grid, levels[0], r0, z0, 1);
  }
  mg_restrict_residual(grid, levels[0], r0, z0, levels[1]);

  for (int l = 1; l <= 2; ++l) {
    for (int s = 0; s < pre_sweeps; ++s) {
      mg_smooth_rb_color(grid, levels[l], levels[l].rhs, levels[l].sol, 0);
      mg_smooth_rb_color(grid, levels[l], levels[l].rhs, levels[l].sol, 1);
    }
    mg_restrict_residual(grid, levels[l], levels[l].rhs, levels[l].sol, levels[l + 1]);
  }

  /* Coarse level 3 (1 scalar per tile): symmetric RB + BR solve (16 + 16 sweeps). */
  constexpr int coarse_sweeps = 16;
  for (int s = 0; s < coarse_sweeps; ++s) {
    mg_smooth_rb_color(grid, levels[3], levels[3].rhs, levels[3].sol, 0);
    mg_smooth_rb_color(grid, levels[3], levels[3].rhs, levels[3].sol, 1);
  }
  for (int s = 0; s < coarse_sweeps; ++s) {
    mg_smooth_rb_color(grid, levels[3], levels[3].rhs, levels[3].sol, 1);
    mg_smooth_rb_color(grid, levels[3], levels[3].rhs, levels[3].sol, 0);
  }

  /* Upward sweep: Levels 2 -> 1 -> 0 with exact reverse (Black -> Red) post-smoothing. */
  for (int l = 2; l >= 1; --l) {
    mg_prolongate_add(levels[l + 1], levels[l], levels[l].sol);
    for (int s = 0; s < pre_sweeps; ++s) {
      mg_smooth_rb_color(grid, levels[l], levels[l].rhs, levels[l].sol, 1);
      mg_smooth_rb_color(grid, levels[l], levels[l].rhs, levels[l].sol, 0);
    }
  }

  mg_prolongate_add(levels[1], levels[0], z0);
  for (int s = 0; s < pre_sweeps; ++s) {
    mg_smooth_rb_color(grid, levels[0], r0, z0, 1);
    mg_smooth_rb_color(grid, levels[0], r0, z0, 0);
  }
}

static double parallel_dot(const Span<double> a, const Span<double> b)
{
  return threading::parallel_deterministic_reduce(
      IndexRange(a.size()),
      8192,
      0.0,
      [&](const IndexRange range, double init) {
        double sum = init;
        for (const int64_t i : range) {
          sum += a[i] * b[i];
        }
        return sum;
      },
      [](const double x, const double y) { return x + y; });
}

static double parallel_norm_sq(const Span<double> a)
{
  return threading::parallel_deterministic_reduce(
      IndexRange(a.size()),
      8192,
      0.0,
      [&](const IndexRange range, double init) {
        double sum = init;
        for (const int64_t i : range) {
          sum += a[i] * a[i];
        }
        return sum;
      },
      [](const double x, const double y) { return x + y; });
}

/**
 * Fix gauge on any connected component of active liquid DOFs that has zero Dirichlet boundary
 * couplings (e.g., completely sealed container or trapped pocket under an inverted solid).
 */
static void fix_sealed_pocket_gauges(const FlipSparseMacGrid &grid, TileMgLevel &lvl0)
{
  const int64_t total_voxels = grid.total_voxels();
  Array<uint8_t> visited(total_voxels, 0);
  std::vector<int64_t> queue;
  queue.reserve(1024);

  /* Seed BFS with all DOFs that already have a positive Dirichlet coupling. */
  for (int64_t idx = 0; idx < total_voxels; ++idx) {
    if (lvl0.diag[idx] > 0.0 && lvl0.dir_diag[idx] > 1.0e-12) {
      visited[idx] = 1;
      queue.push_back(idx);
    }
  }

  const auto run_bfs = [&]() {
    size_t head = 0;
    while (head < queue.size()) {
      const int64_t v = queue[head++];
      const int tid = int(v >> 9);
      const int loc = int(v & 511);
      int lx, ly, lz;
      flip_unpack_local_index(loc, lx, ly, lz);

      const auto try_push = [&](const int64_t n, const double w) {
        if (n >= 0 && w > 0.0 && !visited[n] && lvl0.diag[n] > 0.0) {
          visited[n] = 1;
          queue.push_back(n);
        }
      };

      try_push(lvl0.neighbor_index(grid, tid, lx, ly, lz, 1, 0, 0), lvl0.off_x[v]);
      try_push(lvl0.neighbor_index(grid, tid, lx, ly, lz, 0, 1, 0), lvl0.off_y[v]);
      try_push(lvl0.neighbor_index(grid, tid, lx, ly, lz, 0, 0, 1), lvl0.off_z[v]);

      const int64_t nxm = lvl0.neighbor_index(grid, tid, lx, ly, lz, -1, 0, 0);
      if (nxm >= 0) {
        try_push(nxm, lvl0.off_x[nxm]);
      }
      const int64_t nym = lvl0.neighbor_index(grid, tid, lx, ly, lz, 0, -1, 0);
      if (nym >= 0) {
        try_push(nym, lvl0.off_y[nym]);
      }
      const int64_t nzm = lvl0.neighbor_index(grid, tid, lx, ly, lz, 0, 0, -1);
      if (nzm >= 0) {
        try_push(nzm, lvl0.off_z[nzm]);
      }
    }
  };

  run_bfs();

  /* Pin the lowest-index DOF in any remaining unvisited sealed pocket. */
  for (int64_t idx = 0; idx < total_voxels; ++idx) {
    if (lvl0.diag[idx] > 0.0 && !visited[idx]) {
      lvl0.dir_diag[idx] += 1.0;
      lvl0.diag[idx] += 1.0;
      lvl0.inv_diag[idx] = 1.0 / lvl0.diag[idx];
      visited[idx] = 1;
      queue.clear();
      queue.push_back(idx);
      run_bfs();
    }
  }
}

/** \} */

}  // namespace

/* -------------------------------------------------------------------- */
/** \name Cut-Cell Weights, Surface Tension & Boundary Enforcement
 * \{ */

void flip_compute_cutcell_and_surface_weights(FlipSparseMacGrid &grid,
                                              const float surface_extrapolation)
{
  const int64_t total_voxels = grid.total_voxels();
  if (total_voxels <= 0) {
    return;
  }

  for (int a = 0; a < 3; ++a) {
    if (grid.open_weight[a].size() != total_voxels) {
      grid.open_weight[a].reinitialize(total_voxels);
    }
    if (grid.surface_weight[a].size() != total_voxels) {
      grid.surface_weight[a].reinitialize(total_voxels);
    }
  }

  const bool has_solid = !grid.phi_solid.is_empty();
  const bool has_surface = !grid.phi_surface.is_empty();
  const float solid_bg = std::max(6.0f * grid.dx, 1.0f);
  const float surf_bg = std::max(4.0f * grid.dx, 1.0f);
  const float extrap_dist = std::max(surface_extrapolation, 0.0f);

  /* Build solid-extended liquid SDF so sloped walls never develop spurious air leaks. */
  Array<float> phi_surface_ext(total_voxels, surf_bg);
  if (has_surface) {
    threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
      for (const int64_t idx : range) {
        float phi_s = grid.phi_surface[idx];
        if (has_solid && extrap_dist > 0.0f) {
          const float solid_pen = std::clamp(-grid.phi_solid[idx] * grid.inv_dx, 0.0f, 1.0f);
          phi_s -= extrap_dist * grid.dx * solid_pen;
        }
        phi_surface_ext[idx] = phi_s;
      }
    });
  }

  /* Evaluate 3x3 face-supersampled open_weight & surface_weight across all active tiles. */
  threading::parallel_for(IndexRange(grid.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      const int64_t base = int64_t(tid) << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t v_pos = base + loc;
        int gi, gj, gk;
        grid.voxel_global_coord(tid, loc, gi, gj, gk);

        for (int a = 0; a < 3; ++a) {
          const int v_neg = grid.neighbor_voxel(
              tid, loc, -int(a == 0), -int(a == 1), -int(a == 2));

          /* 1. Cut-cell open area fraction beta_f (`1 - collisionweights`). */
          float beta = 1.0f;
          if (face_is_closed_domain_wall(grid, a, gi, gj, gk)) {
            beta = 0.0f;
          }
          else if (has_solid) {
            const float s_pos = grid.phi_solid[v_pos];
            const float s_neg = (v_neg >= 0) ? grid.phi_solid[v_neg] : solid_bg;
            if (s_pos > 1.5f * grid.dx && s_neg > 1.5f * grid.dx) {
              beta = 1.0f;
            }
            else if (s_pos < -1.5f * grid.dx && s_neg < -1.5f * grid.dx) {
              beta = 0.0f;
            }
            else {
              beta = supersample_face_fraction_3x3(
                  grid, grid.phi_solid, solid_bg, +1.0f, a, tid, loc);
              if (beta < FLIP_OPEN_WEIGHT_FLOOR) {
                beta = 0.0f;
              }
              else if (beta > 0.9999f) {
                beta = 1.0f;
              }
            }
          }
          grid.open_weight[a][v_pos] = beta;

          /* 2. Liquid face fraction (`surface_weight`) with Houdini 0.01 floor. */
          float sw = 0.0f;
          if (has_surface) {
            const float f_pos = phi_surface_ext[v_pos];
            const float f_neg = (v_neg >= 0) ? phi_surface_ext[v_neg] : surf_bg;
            if (f_pos < -1.5f * grid.dx && f_neg < -1.5f * grid.dx) {
              sw = 1.0f;
            }
            else if (f_pos > 1.5f * grid.dx && f_neg > 1.5f * grid.dx) {
              sw = 0.0f;
            }
            else {
              sw = supersample_surface_weight_3x3(grid, phi_surface_ext, surf_bg, a, tid, loc);
              if (f_pos < 0.0f || f_neg < 0.0f) {
                sw = std::max(sw, FLIP_SURFACE_WEIGHT_FLOOR);
              }
            }
          }
          grid.surface_weight[a][v_pos] = sw;
        }
      }
    }
  });
}

void flip_compute_surface_tension_pressure(FlipSparseMacGrid &grid,
                                           const float surface_tension,
                                           const bool blur_curvature,
                                           const float blur_radius)
{
  const int64_t total_voxels = grid.total_voxels();
  if (total_voxels <= 0) {
    return;
  }

  if (grid.surface_pressure.size() != total_voxels) {
    grid.surface_pressure.reinitialize(total_voxels);
  }
  threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
    for (const int64_t i : range) {
      grid.surface_pressure[i] = 0.0f;
    }
  });

  if (surface_tension <= 0.0f || grid.phi_surface.is_empty()) {
    return;
  }

  const float dx = grid.dx;
  const float inv_dx = grid.inv_dx;
  const float normal_band = 4.0f * dx;
  const float curv_band = 3.0f * dx;
  const float max_kappa = inv_dx;

  Array<float3> normals(total_voxels, float3(0.0f));
  Array<float> kappa(total_voxels, 0.0f);
  Array<uint8_t> valid_curv(total_voxels, 0);

  /* Step 1: Normalized interface normals n = grad(phi) / |grad(phi)|. */
  threading::parallel_for(IndexRange(grid.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      const int64_t base = int64_t(tid) << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t v = base + loc;
        const float phi_c = grid.phi_surface[v];
        if (!std::isfinite(phi_c) || std::abs(phi_c) > normal_band) {
          continue;
        }

        const auto axis_grad = [&](const int di, const int dj, const int dk) -> float {
          const int vp = grid.neighbor_voxel(tid, loc, di, dj, dk);
          const int vm = grid.neighbor_voxel(tid, loc, -di, -dj, -dk);
          if (vp >= 0 && vm >= 0) {
            return 0.5f * (grid.phi_surface[vp] - grid.phi_surface[vm]) * inv_dx;
          }
          if (vp >= 0) {
            return (grid.phi_surface[vp] - phi_c) * inv_dx;
          }
          if (vm >= 0) {
            return (phi_c - grid.phi_surface[vm]) * inv_dx;
          }
          return 0.0f;
        };

        const float3 g(axis_grad(1, 0, 0), axis_grad(0, 1, 0), axis_grad(0, 0, 1));
        const float len = math::length(g);
        if (len > 1.0e-6f) {
          normals[v] = g / len;
        }
      }
    }
  });

  /* Step 2: Mean curvature kappa = div(n), clamped to [-1/dx, +1/dx]. */
  threading::parallel_for(IndexRange(grid.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      const int64_t base = int64_t(tid) << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t v = base + loc;
        const float phi_c = grid.phi_surface[v];
        if (!std::isfinite(phi_c) || std::abs(phi_c) > curv_band) {
          continue;
        }

        const int vxp = grid.neighbor_voxel(tid, loc, 1, 0, 0);
        const int vxm = grid.neighbor_voxel(tid, loc, -1, 0, 0);
        const int vyp = grid.neighbor_voxel(tid, loc, 0, 1, 0);
        const int vym = grid.neighbor_voxel(tid, loc, 0, -1, 0);
        const int vzp = grid.neighbor_voxel(tid, loc, 0, 0, 1);
        const int vzm = grid.neighbor_voxel(tid, loc, 0, 0, -1);

        const float3 nc = normals[v];
        const float dnx = ((vxp >= 0 ? normals[vxp].x : nc.x) -
                           (vxm >= 0 ? normals[vxm].x : nc.x)) *
                          (0.5f * inv_dx);
        const float dny = ((vyp >= 0 ? normals[vyp].y : nc.y) -
                           (vym >= 0 ? normals[vym].y : nc.y)) *
                          (0.5f * inv_dx);
        const float dnz = ((vzp >= 0 ? normals[vzp].z : nc.z) -
                           (vzm >= 0 ? normals[vzm].z : nc.z)) *
                          (0.5f * inv_dx);

        const float k = std::clamp(dnx + dny + dnz, -max_kappa, max_kappa);
        kappa[v] = std::isfinite(k) ? k : 0.0f;
        valid_curv[v] = 1;
      }
    }
  });

  /* Step 3: Optional 3-axis separable sliding-window box blur over active interface cells. */
  if (blur_curvature && blur_radius > 0.0f) {
    const int radius = std::clamp(int(std::round(blur_radius)), 1, 8);
    Array<float> tmp(total_voxels, 0.0f);

    for (int axis = 0; axis < 3; ++axis) {
      const int dax = int(axis == 0);
      const int day = int(axis == 1);
      const int daz = int(axis == 2);

      threading::parallel_for(IndexRange(grid.num_tiles), 4, [&](const IndexRange tile_range) {
        for (const int64_t tid_i64 : tile_range) {
          const int tid = int(tid_i64);
          const int64_t base = int64_t(tid) << 9;
          for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
            const int64_t v = base + loc;
            if (!valid_curv[v]) {
              tmp[v] = 0.0f;
              continue;
            }
            float sum = 0.0f;
            int count = 0;
            for (int d = -radius; d <= radius; ++d) {
              const int nbr = grid.neighbor_voxel(tid, loc, d * dax, d * day, d * daz);
              if (nbr >= 0 && valid_curv[nbr]) {
                sum += kappa[nbr];
                count++;
              }
            }
            tmp[v] = (count > 0) ? (sum / float(count)) : kappa[v];
          }
        }
      });

      std::swap(kappa, tmp);
    }
  }

  /* Step 4: Write Young-Laplace surface tension pressure jump p_surf = sigma * kappa. */
  threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
    for (const int64_t v : range) {
      if (valid_curv[v]) {
        const float k = std::clamp(kappa[v], -max_kappa, max_kappa);
        grid.surface_pressure[v] = surface_tension * k;
      }
    }
  });
}

void flip_enforce_domain_and_guiding_boundaries(FlipSparseMacGrid &grid,
                                                const FlipSolverSettings &settings,
                                                const bool enforce_guiding,
                                                const bool enforce_variational_solid)
{
  const int64_t total_voxels = grid.total_voxels();
  if (total_voxels <= 0) {
    return;
  }

  const bool has_guiding = enforce_guiding && grid.has_boundary_volumes &&
                           !grid.boundary_vel_cell.is_empty() &&
                           (!grid.phi_guidingsurface.is_empty() ||
                            !grid.phi_velsurface.is_empty());
  const bool has_waterline_vel = enforce_guiding && settings.enable_waterline &&
                                 settings.waterline_mode == FlipWaterlineMode::Velocity;
  float3 wl_up(0.0f, 0.0f, 1.0f);
  float wl_g = 9.80665f;
  if (has_waterline_vel) {
    compute_waterline_basis(settings, wl_up, wl_g);
  }

  threading::parallel_for(IndexRange(grid.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      const int64_t base = int64_t(tid) << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t v_pos = base + loc;
        int gi, gj, gk;
        grid.voxel_global_coord(tid, loc, gi, gj, gk);

        for (int a = 0; a < 3; ++a) {
          const bool closed_wall = face_is_closed_domain_wall(grid, a, gi, gj, gk);
          if (closed_wall) {
            grid.vel[a][v_pos] = 0.0f;
            continue;
          }

          const float beta = (!grid.open_weight[a].is_empty()) ? grid.open_weight[a][v_pos] : 1.0f;

          /* Guiding / Velocity boundary enforcement outside solids. */
          if (has_guiding && beta > 0.0f) {
            const int v_neg = grid.neighbor_voxel(
                tid, loc, -int(a == 0), -int(a == 1), -int(a == 2));
            const auto sample_bnd_sdf = [&](const int64_t idx) -> float {
              float phi = 1.0e6f;
              if (!grid.phi_guidingsurface.is_empty()) {
                phi = std::min(phi, grid.phi_guidingsurface[idx]);
              }
              if (!grid.phi_velsurface.is_empty()) {
                phi = std::min(phi, grid.phi_velsurface[idx]);
              }
              return phi;
            };
            const float gp_pos = sample_bnd_sdf(v_pos);
            const float gp_neg = (v_neg >= 0) ? sample_bnd_sdf(v_neg) : 1.0e6f;
            if (0.5f * (gp_pos + gp_neg) < 0.0f || (gp_pos < 0.0f && gp_neg < 0.0f)) {
              float bvel = 0.0f;
              if (gp_pos < 0.0f && v_neg >= 0 && gp_neg < 0.0f) {
                bvel = 0.5f * (grid.boundary_vel_cell[v_pos][a] + grid.boundary_vel_cell[v_neg][a]);
              }
              else if (gp_pos < 0.0f) {
                bvel = grid.boundary_vel_cell[v_pos][a];
              }
              else if (v_neg >= 0) {
                bvel = grid.boundary_vel_cell[v_neg][a];
              }
              grid.vel[a][v_pos] = bvel;
              if (!grid.face_valid[a].is_empty()) {
                grid.face_valid[a][v_pos] = 1;
              }
            }
          }

          /* Waterline velocity-driven absorption band along container side walls. */
          if (has_waterline_vel && beta > 0.0f) {
            const float3 fpos = grid.face_position_world(a, tid, loc);
            if (waterline_sdf_at_world(settings, wl_up, fpos) < 0.0f &&
                cell_in_waterline_side_band(grid, settings, tid, loc, fpos))
            {
              grid.vel[a][v_pos] = 0.0f;
              if (!grid.face_valid[a].is_empty()) {
                grid.face_valid[a][v_pos] = 1;
              }
            }
          }

          /* Variational solid boundary enforcement on solid-blocked faces. */
          if (enforce_variational_solid && beta <= 0.0f) {
            grid.vel[a][v_pos] = (!grid.solid_vel[a].is_empty()) ? grid.solid_vel[a][v_pos] : 0.0f;
          }
        }
      }
    }
  });
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Variational Cut-Cell + GFM Pressure Solve (4-Level Tile MG-PCG)
 * \{ */

bool flip_solve_variational_pressure(FlipSparseMacGrid &grid,
                                     const FlipSolverSettings &settings,
                                     const float substep_dt,
                                     const bool write_to_visc_pressure,
                                     const bool allow_warm_start,
                                     FlipPressureSolveResult &r_result,
                                     std::string &r_error)
{
  r_result = FlipPressureSolveResult();
  const int64_t total_voxels = grid.total_voxels();
  if (total_voxels <= 0 || grid.num_tiles <= 0 || substep_dt <= 0.0f) {
    return true;
  }

  if (grid.pressure.size() != total_voxels) {
    grid.pressure.reinitialize(total_voxels);
    grid.pressure.fill(0.0f);
  }
  if (grid.visc_pressure.size() != total_voxels) {
    grid.visc_pressure.reinitialize(total_voxels);
    grid.visc_pressure.fill(0.0f);
  }
  if (grid.dof_index.size() != total_voxels) {
    grid.dof_index.reinitialize(total_voxels);
  }

  const float dx = grid.dx;
  const float inv_dx = grid.inv_dx;
  const float rho0 = std::max(settings.density, 1.0e-3f);
  const double pressure_to_scaled = double(substep_dt) / (double(rho0) * double(dx));
  if (!std::isfinite(pressure_to_scaled) || pressure_to_scaled <= 0.0) {
    r_error = "Invalid pressure scaling factor (dt, density, or dx)";
    return false;
  }
  const double scaled_to_pressure = 1.0 / pressure_to_scaled;

  const bool has_solid = !grid.phi_solid.is_empty();
  const bool has_surface_pressure = !grid.surface_pressure.is_empty() &&
                                    settings.surface_tension > 0.0f;
  const bool has_pressure_bnd = grid.has_boundary_volumes &&
                                !grid.phi_pressuresurface.is_empty() &&
                                !grid.boundary_pressure_cell.is_empty();
  const bool has_goal_div = !grid.goal_divergence.is_empty();
  const bool has_var_density = settings.varying_density && !grid.density.is_empty();
  const bool has_waterline_hydro = settings.enable_waterline &&
                                   settings.waterline_mode ==
                                       FlipWaterlineMode::HydrostaticPressure;
  const float extrap_dist = std::max(settings.surface_extrapolation, 0.0f);

  float3 wl_up(0.0f, 0.0f, 1.0f);
  float wl_g = 9.80665f;
  if (has_waterline_hydro) {
    compute_waterline_basis(settings, wl_up, wl_g);
  }

  /* Enforce domain box walls before divergence computation. */
  flip_enforce_domain_and_guiding_boundaries(grid, settings, false, false);

  /* Step 1: Build effective projection SDF `phi_proj` & Dirichlet pressure map. */
  Array<float> phi_proj(total_voxels, dx);
  Array<float> dirichlet_pressure(total_voxels, 0.0f);
  Array<uint8_t> is_pressure_bc_cell(total_voxels, 0);

  threading::parallel_for(IndexRange(grid.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      const int64_t base = int64_t(tid) << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t v = base + loc;
        float phi_f = grid.phi_surface[v];
        if (has_solid && extrap_dist > 0.0f) {
          const float solid_pen = std::clamp(-grid.phi_solid[v] * inv_dx, 0.0f, 1.0f);
          phi_f -= extrap_dist * dx * solid_pen;
        }

        const float phi_dom = grid.domain_sdf_at_cell(tid, loc);
        float p_proj = std::max(phi_f, phi_dom);

        /* Carve Dirichlet `pressuresurface` boundary. */
        if (has_pressure_bnd && grid.phi_pressuresurface[v] < 0.0f) {
          p_proj = std::max(p_proj, -grid.phi_pressuresurface[v]);
          dirichlet_pressure[v] = grid.boundary_pressure_cell[v];
          is_pressure_bc_cell[v] = 1;
        }

        /* Waterline hydrostatic Dirichlet pressure band along container side walls. */
        if (has_waterline_hydro && phi_dom <= 0.0f) {
          const float3 wp = grid.cell_center_world(tid, loc);
          const float wl_sdf = waterline_sdf_at_world(settings, wl_up, wp);
          if (wl_sdf < 0.0f && cell_in_waterline_side_band(grid, settings, tid, loc, wp)) {
            p_proj = std::max(p_proj, -wl_sdf);
            dirichlet_pressure[v] = std::max(0.0f, -wl_sdf * rho0 * wl_g);
            is_pressure_bc_cell[v] = 1;
          }
        }

        phi_proj[v] = p_proj;
      }
    }
  });

  const auto get_face_beta = [&](const int axis,
                                 const int tid,
                                 const int loc,
                                 const bool upper) -> float {
    if (!upper) {
      return grid.open_weight[axis][(int64_t(tid) << 9) + loc];
    }
    const int uf = grid.upper_face_index(axis, tid, loc);
    if (uf >= 0) {
      return grid.open_weight[axis][uf];
    }
    int gi, gj, gk;
    grid.voxel_global_coord(tid, loc, gi, gj, gk);
    const int n_gi = gi + int(axis == 0);
    const int n_gj = gj + int(axis == 1);
    const int n_gk = gk + int(axis == 2);
    return face_is_closed_domain_wall(grid, axis, n_gi, n_gj, n_gk) ? 0.0f : 1.0f;
  };

  const auto get_face_inv_density = [&](const int64_t c_fluid, const int64_t c_other,
                                        const bool other_is_fluid) -> double {
    if (!has_var_density) {
      return 1.0;
    }
    const float rho_i = std::max(grid.density[c_fluid], 1.0e-3f * rho0);
    float rho_f = rho_i;
    if (other_is_fluid && c_other >= 0) {
      const float rho_j = std::max(grid.density[c_other], 1.0e-3f * rho0);
      rho_f = 0.5f * (rho_i + rho_j);
    }
    return double(std::clamp(rho0 / std::max(rho_f, 1.0e-3f * rho0), 0.01f, 100.0f));
  };

  const auto get_dirichlet_bc_scaled = [&](const int64_t c_fluid,
                                           const int64_t c_dir,
                                           const double theta) -> double {
    if (c_dir >= 0 && is_pressure_bc_cell[c_dir]) {
      if (has_pressure_bnd && grid.phi_pressuresurface[c_dir] < 0.0f &&
          !grid.boundary_pressure_cell.is_empty())
      {
        const double p_bc_phys = (1.0 - theta) * double(grid.boundary_pressure_cell[c_fluid]) +
                                 theta * double(dirichlet_pressure[c_dir]);
        return p_bc_phys * pressure_to_scaled;
      }
      if (has_waterline_hydro) {
        const float3 wp_fluid = grid.cell_center_world(int(c_fluid >> 9), int(c_fluid & 511));
        const float3 wp_dir = grid.cell_center_world(int(c_dir >> 9), int(c_dir & 511));
        const float3 x_gamma = float(1.0 - theta) * wp_fluid + float(theta) * wp_dir;
        const double p_bc_phys = std::max(
            0.0,
            -double(waterline_sdf_at_world(settings, wl_up, x_gamma)) * double(rho0) *
                double(wl_g));
        return p_bc_phys * pressure_to_scaled;
      }
      return double(dirichlet_pressure[c_dir]) * pressure_to_scaled;
    }
    if (has_surface_pressure) {
      const float p_i = grid.surface_pressure[c_fluid];
      const float p_j = (c_dir >= 0) ? grid.surface_pressure[c_dir] : p_i;
      return ((1.0 - theta) * double(p_i) + theta * double(p_j)) * pressure_to_scaled;
    }
    return 0.0;
  };

  /* Allocate 4-level MG hierarchy and PCG vectors. */
  std::array<TileMgLevel, 4> mg_levels;
  mg_levels[0].allocate(FLIP_TILE_DIM, grid.num_tiles);

  Array<double> x(total_voxels, 0.0);
  Array<double> r(total_voxels, 0.0);
  Array<double> z(total_voxels, 0.0);
  Array<double> p(total_voxels, 0.0);
  Array<double> Ap(total_voxels, 0.0);
  Array<uint8_t> is_dof(total_voxels, 0);

  /* Up to 3 passes when wall_separation is enabled (1 primary + up to 2 detachment re-solves). */
  const int max_detach_passes = (!write_to_visc_pressure && settings.wall_separation) ? 3 : 1;
  int total_iterations = 0;
  double final_rel_res = 0.0;
  bool final_converged = true;
  bool final_breakdown = false;
  int active_dof_count = 0;

  for (int detach_pass = 0; detach_pass < max_detach_passes; ++detach_pass) {
    /* Step 2: Classify active DOFs (phi_proj < 0 and at least one open incident face). */
    active_dof_count = threading::parallel_reduce(
        IndexRange(grid.num_tiles),
        4,
        0,
        [&](const IndexRange tile_range, int count) {
          for (const int64_t tid_i64 : tile_range) {
            const int tid = int(tid_i64);
            const int64_t base = int64_t(tid) << 9;
            for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
              const int64_t v = base + loc;
              bool active = false;
              if (phi_proj[v] < 0.0f) {
                for (int a = 0; a < 3; ++a) {
                  if (get_face_beta(a, tid, loc, false) > 0.0f ||
                      get_face_beta(a, tid, loc, true) > 0.0f)
                  {
                    active = true;
                    break;
                  }
                }
              }
              is_dof[v] = uint8_t(active ? 1 : 0);
              grid.dof_index[v] = active ? 1 : -1;
              if (active) {
                count++;
              }
            }
          }
          return count;
        },
        [](const int a, const int b) { return a + b; });

    r_result.fluid_cells = active_dof_count;
    if (active_dof_count == 0) {
      if (write_to_visc_pressure) {
        grid.visc_pressure.fill(0.0f);
      }
      else {
        grid.pressure.fill(0.0f);
        for (int a = 0; a < 3; ++a) {
          if (grid.face_valid[a].size() != total_voxels) {
            grid.face_valid[a].reinitialize(total_voxels);
          }
          grid.face_valid[a].fill(0);
        }
      }
      r_result.converged = true;
      return true;
    }

    /* Step 3: Assemble exact symmetric variational cut-cell + GFM 7-point matrix & RHS. */
    TileMgLevel &lvl0 = mg_levels[0];

    struct DivStats {
      double sum_abs = 0.0;
      double max_abs = 0.0;
    };

    const DivStats div_before = threading::parallel_reduce(
        IndexRange(grid.num_tiles),
        4,
        DivStats{},
        [&](const IndexRange tile_range, DivStats acc) {
          for (const int64_t tid_i64 : tile_range) {
            const int tid = int(tid_i64);
            const int64_t base = int64_t(tid) << 9;
            for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
              const int64_t v = base + loc;
              if (!is_dof[v]) {
                lvl0.diag[v] = 0.0;
                lvl0.inv_diag[v] = 0.0;
                lvl0.dir_diag[v] = 0.0;
                lvl0.off_x[v] = 0.0;
                lvl0.off_y[v] = 0.0;
                lvl0.off_z[v] = 0.0;
                lvl0.rhs[v] = 0.0;
                continue;
              }

              const float phi_i = phi_proj[v];
              double diag_val = 0.0;
              double dir_excess = 0.0;
              double rhs_val = has_goal_div ? (double(dx) * double(grid.goal_divergence[v])) : 0.0;
              double raw_div_flux = 0.0;
              double off_pos[3] = {0.0, 0.0, 0.0};

              for (int a = 0; a < 3; ++a) {
                /* Lower (-e_a) face: owned by v, outward sign s = -1. */
                {
                  const float beta = get_face_beta(a, tid, loc, false);
                  const float u_f = grid.vel[a][v];
                  const float u_sol = (!grid.solid_vel[a].is_empty()) ? grid.solid_vel[a][v] :
                                                                        0.0f;
                  const double flux = double(beta) * double(u_f) +
                                      double(1.0f - beta) * double(u_sol);
                  rhs_val += flux; /* -s * flux with s = -1 -> +flux */
                  raw_div_flux -= flux;

                  if (beta > 0.0f) {
                    const int nbr = grid.neighbor_voxel(
                        tid, loc, -int(a == 0), -int(a == 1), -int(a == 2));
                    if (nbr >= 0 && is_dof[nbr]) {
                      const double eta = get_face_inv_density(v, nbr, true);
                      diag_val += double(beta) * eta;
                    }
                    else {
                      const float phi_j = (nbr >= 0) ? phi_proj[nbr] : dx;
                      const double denom = double(std::max(phi_j - phi_i, 1.0e-6f * dx));
                      const double theta = std::clamp(
                          double(-phi_i) / denom, double(FLIP_GFM_THETA_MIN), 1.0);
                      const double eta = get_face_inv_density(v, nbr, false);
                      const double w_dir = (double(beta) * eta) / theta;
                      diag_val += w_dir;
                      dir_excess += w_dir;
                      rhs_val += w_dir * get_dirichlet_bc_scaled(v, nbr, theta);
                    }
                  }
                }

                /* Upper (+e_a) face: owned by nbr_pos, outward sign s = +1. */
                {
                  const int nbr = grid.upper_face_index(a, tid, loc);
                  const float beta = get_face_beta(a, tid, loc, true);
                  const float u_f = (nbr >= 0) ? grid.vel[a][nbr] : 0.0f;
                  const float u_sol = (nbr >= 0 && !grid.solid_vel[a].is_empty()) ?
                                          grid.solid_vel[a][nbr] :
                                          0.0f;
                  const double flux = double(beta) * double(u_f) +
                                      double(1.0f - beta) * double(u_sol);
                  rhs_val -= flux; /* -s * flux with s = +1 -> -flux */
                  raw_div_flux += flux;

                  if (beta > 0.0f) {
                    if (nbr >= 0 && is_dof[nbr]) {
                      const double eta = get_face_inv_density(v, nbr, true);
                      const double w = double(beta) * eta;
                      off_pos[a] = w;
                      diag_val += w;
                    }
                    else {
                      const float phi_j = (nbr >= 0) ? phi_proj[nbr] : dx;
                      const double denom = double(std::max(phi_j - phi_i, 1.0e-6f * dx));
                      const double theta = std::clamp(
                          double(-phi_i) / denom, double(FLIP_GFM_THETA_MIN), 1.0);
                      const double eta = get_face_inv_density(v, nbr, false);
                      const double w_dir = (double(beta) * eta) / theta;
                      diag_val += w_dir;
                      dir_excess += w_dir;
                      rhs_val += w_dir * get_dirichlet_bc_scaled(v, nbr, theta);
                    }
                  }
                }
              }

              lvl0.off_x[v] = off_pos[0];
              lvl0.off_y[v] = off_pos[1];
              lvl0.off_z[v] = off_pos[2];
              lvl0.dir_diag[v] = dir_excess;
              lvl0.diag[v] = diag_val;
              lvl0.inv_diag[v] = (diag_val > 1.0e-18) ? (1.0 / diag_val) : 0.0;
              lvl0.rhs[v] = rhs_val;

              if (detach_pass == 0) {
                const double abs_div = std::abs(raw_div_flux) * double(inv_dx);
                acc.sum_abs += abs_div;
                acc.max_abs = std::max(acc.max_abs, abs_div);
              }
            }
          }
          return acc;
        },
        [](const DivStats &a, const DivStats &b) {
          return DivStats{a.sum_abs + b.sum_abs, std::max(a.max_abs, b.max_abs)};
        });

    if (detach_pass == 0) {
      r_result.mean_div_before = div_before.sum_abs / double(active_dof_count);
      r_result.max_div_before = div_before.max_abs;
    }

    /* Step 4: Gauge-fix any sealed pocket with zero Dirichlet couplings. */
    fix_sealed_pocket_gauges(grid, lvl0);

    /* Step 5: Build coarse Galerkin MG levels 1..3 if MG preconditioner enabled. */
    bool use_mg = settings.use_multigrid_preconditioner && active_dof_count >= 64 &&
                  grid.num_tiles >= 1;
    if (use_mg) {
      mg_build_coarse_level(grid, mg_levels[0], mg_levels[1]);
      mg_build_coarse_level(grid, mg_levels[1], mg_levels[2]);
      mg_build_coarse_level(grid, mg_levels[2], mg_levels[3]);
    }

    /* Step 6: Warm-start pressure guess (if enabled and improves initial residual). */
    const double rhs_norm_sq = parallel_norm_sq(lvl0.rhs);
    const double rhs_norm = std::sqrt(rhs_norm_sq);

    if (detach_pass == 0) {
      if (allow_warm_start && settings.warm_start_pressure) {
        const Span<float> prev_p = write_to_visc_pressure ? grid.visc_pressure.as_span() :
                                                            grid.pressure.as_span();
        threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
          for (const int64_t v : range) {
            if (is_dof[v] && std::isfinite(prev_p[v])) {
              x[v] = double(prev_p[v]) * pressure_to_scaled;
            }
            else {
              x[v] = 0.0;
            }
          }
        });
      }
      else {
        threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
          for (const int64_t v : range) {
            x[v] = 0.0;
          }
        });
      }
    }
    else {
      /* Warm-start detachment re-solve from non-negative previous solution. */
      threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
        for (const int64_t v : range) {
          x[v] = (is_dof[v] && x[v] > 0.0) ? x[v] : 0.0;
        }
      });
    }

    /* Compute initial residual r = b - A x; discard warm-start if it worsens residual. */
    mg_apply_spmv(grid, lvl0, x, Ap);
    threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
      for (const int64_t v : range) {
        r[v] = is_dof[v] ? (lvl0.rhs[v] - Ap[v]) : 0.0;
      }
    });

    double r_norm_sq = parallel_norm_sq(r);
    if (r_norm_sq > rhs_norm_sq * 1.0001 && rhs_norm_sq > 0.0) {
      threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
        for (const int64_t v : range) {
          x[v] = 0.0;
          r[v] = lvl0.rhs[v];
        }
      });
      r_norm_sq = rhs_norm_sq;
    }

    /* Step 7: Preconditioned Conjugate Gradient (MG-PCG or Jacobi-PCG). */
    const double tol = std::max(double(settings.pressure_tolerance), 1.0e-12);
    const int max_iters = std::max(settings.pressure_max_iterations, 1);
    const double denom_norm = std::max(rhs_norm, 1.0e-12);
    double rel_res = std::sqrt(r_norm_sq) / denom_norm;
    bool converged = (rhs_norm <= 1.0e-15) || (rel_res <= tol);
    bool breakdown = false;
    int pass_iters = 0;

    if (!converged) {
      const auto apply_preconditioner = [&](const Span<double> in_r,
                                            const MutableSpan<double> out_z) {
        if (use_mg) {
          mg_v_cycle(grid, mg_levels, in_r, out_z);
        }
        else {
          threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
            for (const int64_t v : range) {
              out_z[v] = in_r[v] * lvl0.inv_diag[v];
            }
          });
        }
      };

      apply_preconditioner(r, z);
      double rz = parallel_dot(r, z);
      if (use_mg && (!std::isfinite(rz) || rz <= 0.0)) {
        /* Defensive fallback to Jacobi preconditioner if MG inner product fails. */
        use_mg = false;
        apply_preconditioner(r, z);
        rz = parallel_dot(r, z);
      }

      if (!std::isfinite(rz) || rz <= 0.0) {
        breakdown = true;
      }
      else {
        threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
          for (const int64_t v : range) {
            p[v] = z[v];
          }
        });

        for (int iter = 1; iter <= max_iters; ++iter) {
          mg_apply_spmv(grid, lvl0, p, Ap);
          const double pAp = parallel_dot(p, Ap);
          if (!std::isfinite(pAp) || pAp <= 1.0e-30) {
            breakdown = true;
            break;
          }

          const double alpha = rz / pAp;
          threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
            for (const int64_t v : range) {
              if (is_dof[v]) {
                x[v] += alpha * p[v];
                r[v] -= alpha * Ap[v];
              }
            }
          });

          pass_iters = iter;
          r_norm_sq = parallel_norm_sq(r);
          rel_res = std::sqrt(r_norm_sq) / denom_norm;
          if (rel_res <= tol) {
            converged = true;
            break;
          }

          apply_preconditioner(r, z);
          double rz_new = parallel_dot(r, z);
          if (use_mg && (!std::isfinite(rz_new) || rz_new <= 0.0)) {
            use_mg = false;
            apply_preconditioner(r, z);
            rz_new = parallel_dot(r, z);
          }
          if (!std::isfinite(rz_new) || rz_new <= 1.0e-30) {
            breakdown = true;
            break;
          }

          const double beta_cg = rz_new / rz;
          rz = rz_new;
          threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
            for (const int64_t v : range) {
              if (is_dof[v]) {
                p[v] = z[v] + beta_cg * p[v];
              }
            }
          });
        }
      }
    }

    total_iterations += pass_iters;
    final_rel_res = rel_res;
    final_converged = converged;
    final_breakdown = breakdown;

    /* Step 8: Optional wall-tension detachment (release negative-pressure wall-touching DOFs). */
    if (detach_pass + 1 < max_detach_passes && !breakdown) {
      const double neg_thresh = -1.0e-4 * double(dx);
      const int detached = threading::parallel_reduce(
          IndexRange(grid.num_tiles),
          4,
          0,
          [&](const IndexRange tile_range, int count) {
            for (const int64_t tid_i64 : tile_range) {
              const int tid = int(tid_i64);
              const int64_t base = int64_t(tid) << 9;
              for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
                const int64_t v = base + loc;
                if (!is_dof[v] || x[v] >= neg_thresh) {
                  continue;
                }
                bool touches_wall = false;
                for (int a = 0; a < 3; ++a) {
                  if (get_face_beta(a, tid, loc, false) < 1.0f ||
                      get_face_beta(a, tid, loc, true) < 1.0f)
                  {
                    touches_wall = true;
                    break;
                  }
                }
                if (touches_wall) {
                  phi_proj[v] = 0.5f * dx;
                  dirichlet_pressure[v] = 0.0f;
                  is_pressure_bc_cell[v] = 1;
                  count++;
                }
              }
            }
            return count;
          },
          [](const int a, const int b) { return a + b; });

      if (detached == 0) {
        break;
      }
    }
  }

  /* Step 9: Write physical pressure field & accumulate pre-viscosity pressure if applicable. */
  threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
    for (const int64_t v : range) {
      const float p_phys = is_dof[v] ? float(x[v] * scaled_to_pressure) : 0.0f;
      if (write_to_visc_pressure) {
        grid.visc_pressure[v] = p_phys;
      }
      else {
        grid.pressure[v] = p_phys + grid.visc_pressure[v];
        grid.visc_pressure[v] = 0.0f;
      }
    }
  });

  /* Step 10: Exact MAC face velocity gradient subtraction & face_valid update. */
  for (int a = 0; a < 3; ++a) {
    if (grid.face_valid[a].size() != total_voxels) {
      grid.face_valid[a].reinitialize(total_voxels);
    }
  }

  threading::parallel_for(IndexRange(grid.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      const int64_t base = int64_t(tid) << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t v_pos = base + loc;
        int gi, gj, gk;
        grid.voxel_global_coord(tid, loc, gi, gj, gk);

        for (int a = 0; a < 3; ++a) {
          const float beta = grid.open_weight[a][v_pos];
          if (beta <= 0.0f) {
            if (face_is_closed_domain_wall(grid, a, gi, gj, gk)) {
              grid.vel[a][v_pos] = 0.0f;
            }
            else if (!grid.solid_vel[a].is_empty()) {
              grid.vel[a][v_pos] = grid.solid_vel[a][v_pos];
            }
            grid.face_valid[a][v_pos] = 0;
            continue;
          }

          const int v_neg = grid.neighbor_voxel(
              tid, loc, -int(a == 0), -int(a == 1), -int(a == 2));
          const bool pos_dof = is_dof[v_pos] != 0;
          const bool neg_dof = (v_neg >= 0) && (is_dof[v_neg] != 0);

          if (pos_dof && neg_dof) {
            const double eta = get_face_inv_density(v_pos, v_neg, true);
            grid.vel[a][v_pos] -= float(eta * (x[v_pos] - x[v_neg]));
            grid.face_valid[a][v_pos] = 1;
          }
          else if (pos_dof && !neg_dof) {
            const float phi_i = phi_proj[v_pos];
            const float phi_j = (v_neg >= 0) ? phi_proj[v_neg] : dx;
            const double denom = double(std::max(phi_j - phi_i, 1.0e-6f * dx));
            const double theta = std::clamp(
                double(-phi_i) / denom, double(FLIP_GFM_THETA_MIN), 1.0);
            const double eta = get_face_inv_density(v_pos, v_neg, false);
            const double p_bc = get_dirichlet_bc_scaled(v_pos, v_neg, theta);
            grid.vel[a][v_pos] -= float((eta / theta) * (x[v_pos] - p_bc));
            grid.face_valid[a][v_pos] = 1;
          }
          else if (!pos_dof && neg_dof) {
            const float phi_i = phi_proj[v_neg];
            const float phi_j = phi_proj[v_pos];
            const double denom = double(std::max(phi_j - phi_i, 1.0e-6f * dx));
            const double theta = std::clamp(
                double(-phi_i) / denom, double(FLIP_GFM_THETA_MIN), 1.0);
            const double eta = get_face_inv_density(v_neg, v_pos, false);
            const double p_bc = get_dirichlet_bc_scaled(v_neg, v_pos, theta);
            grid.vel[a][v_pos] -= float((eta / theta) * (p_bc - x[v_neg]));
            grid.face_valid[a][v_pos] = 1;
          }
          else {
            grid.face_valid[a][v_pos] = 0;
          }
        }
      }
    }
  });

  /* Step 11: Compute post-projection divergence diagnostics. */
  struct DivStats {
    double sum_abs = 0.0;
    double max_abs = 0.0;
  };
  const DivStats div_after = threading::parallel_reduce(
      IndexRange(grid.num_tiles),
      4,
      DivStats{},
      [&](const IndexRange tile_range, DivStats acc) {
        for (const int64_t tid_i64 : tile_range) {
          const int tid = int(tid_i64);
          const int64_t base = int64_t(tid) << 9;
          for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
            const int64_t v = base + loc;
            if (!is_dof[v]) {
              continue;
            }
            double flux_sum = 0.0;
            for (int a = 0; a < 3; ++a) {
              const float b_neg = get_face_beta(a, tid, loc, false);
              const float u_neg = grid.vel[a][v];
              const float us_neg = (!grid.solid_vel[a].is_empty()) ? grid.solid_vel[a][v] : 0.0f;
              flux_sum -= double(b_neg) * double(u_neg) + double(1.0f - b_neg) * double(us_neg);

              const int nbr = grid.upper_face_index(a, tid, loc);
              const float b_pos = get_face_beta(a, tid, loc, true);
              const float u_pos = (nbr >= 0) ? grid.vel[a][nbr] : 0.0f;
              const float us_pos = (nbr >= 0 && !grid.solid_vel[a].is_empty()) ?
                                       grid.solid_vel[a][nbr] :
                                       0.0f;
              flux_sum += double(b_pos) * double(u_pos) + double(1.0f - b_pos) * double(us_pos);
            }
            const double goal = has_goal_div ? double(grid.goal_divergence[v]) : 0.0;
            const double abs_div = std::abs(flux_sum * double(inv_dx) - goal);
            acc.sum_abs += abs_div;
            acc.max_abs = std::max(acc.max_abs, abs_div);
          }
        }
        return acc;
      },
      [](const DivStats &a, const DivStats &b) {
        return DivStats{a.sum_abs + b.sum_abs, std::max(a.max_abs, b.max_abs)};
      });

  r_result.iterations = total_iterations;
  r_result.relative_residual = final_rel_res;
  r_result.mean_div_after = div_after.sum_abs / double(active_dof_count);
  r_result.max_div_after = div_after.max_abs;
  r_result.converged = final_converged;
  r_result.breakdown = final_breakdown;
  return true;
}

/** \} */

}  // namespace blender::geometry
