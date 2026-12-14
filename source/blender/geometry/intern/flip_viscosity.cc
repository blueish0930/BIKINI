/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "flip_solver_private.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "BLI_array.hh"
#include "BLI_index_range.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"

namespace blender::geometry {

namespace {

static constexpr float FLIP_VISCOSITY_MIN = 1.0e-5f;

static float houdini_bias(const float t, const float b)
{
  const float tc = std::clamp(t, 0.0f, 1.0f);
  if (tc <= 0.0f) {
    return 0.0f;
  }
  if (tc >= 1.0f) {
    return 1.0f;
  }
  const float bc = std::clamp(b, 1.0e-4f, 1.0f - 1.0e-4f);
  return bc / (((1.0f / tc) - 2.0f) * (1.0f - bc) + 1.0f);
}

static float3 safe_normalize(const float3 &v, const float3 &fallback = float3(0.0f, 0.0f, 1.0f))
{
  const float len_sq = math::dot(v, v);
  if (len_sq > 1.0e-20f) {
    return v / std::sqrt(len_sq);
  }
  return fallback;
}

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

struct CoupledViscosityFields {
  /* Cell-centered 2 * dt * mu_c * V_c / dx^2 coefficient for normal stresses D_xx, D_yy, D_zz. */
  Array<double> c_norm;
  /* Edge-centered dt * mu_e * V_e / dx^2 coefficient for shear stresses D_xy, D_xz, D_yz.
   * Owned by voxel (i,j,k) at lower-lower edges:
   *   e_xy at (i, j, k+0.5), e_xz at (i, j+0.5, k), e_yz at (i+0.5, j, k). */
  Array<double> e_xy;
  Array<double> e_xz;
  Array<double> e_yz;

  /* Staggered MAC face mass m_f = rho_f * V_f, active DOF mask, and Jacobi inverse diagonal. */
  std::array<Array<double>, 3> face_mass;
  std::array<Array<double>, 3> inv_diag;
  std::array<Array<uint8_t>, 3> active_face;

  /* Scratch stress arrays for two-pass matrix-free K*u = G^T W G u evaluation. */
  Array<double> tau_xx;
  Array<double> tau_yy;
  Array<double> tau_zz;
  Array<double> tau_xy;
  Array<double> tau_xz;
  Array<double> tau_yz;

  void allocate(const int64_t total_voxels)
  {
    this->c_norm.reinitialize(total_voxels);
    this->e_xy.reinitialize(total_voxels);
    this->e_xz.reinitialize(total_voxels);
    this->e_yz.reinitialize(total_voxels);
    this->tau_xx.reinitialize(total_voxels);
    this->tau_yy.reinitialize(total_voxels);
    this->tau_zz.reinitialize(total_voxels);
    this->tau_xy.reinitialize(total_voxels);
    this->tau_xz.reinitialize(total_voxels);
    this->tau_yz.reinitialize(total_voxels);
    for (int a = 0; a < 3; ++a) {
      this->face_mass[a].reinitialize(total_voxels);
      this->inv_diag[a].reinitialize(total_voxels);
      this->active_face[a].reinitialize(total_voxels);
    }
  }
};

/**
 * Evaluate the symmetric coupled strain-rate stiffness operator `out = K * vec` on active faces.
 *
 * By construction K = G^T W G where G maps staggered MAC velocities (u, v, w) to:
 *   - Cell normal strains:  D_aa(c) = (u_{c+e_a} - u_c) / dx
 *   - Edge shear strains:   D_ab(e) = 0.5 * ((u_a(e) - u_a(e-e_b)) + (u_b(e) - u_b(e-e_a))) / dx
 * Therefore K is strictly symmetric positive semi-definite and annihilates all 3D rigid-body
 * translations and rotations exactly (K * (v0 + omega x x) == 0).
 */
static void apply_coupled_stiffness(const FlipSparseMacGrid &grid,
                                    CoupledViscosityFields &vf,
                                    const std::array<Array<double>, 3> &vec,
                                    const bool include_mass,
                                    std::array<Array<double>, 3> &out)
{
  /* Pass 1: Compute scaled cell normal stresses & edge shear stresses. */
  threading::parallel_for(IndexRange(grid.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      const int64_t base = int64_t(tid) << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t v = base + loc;

        /* Normal stresses at cell center (i,j,k). */
        const double cn = vf.c_norm[v];
        if (cn > 0.0) {
          const int u_xp = grid.neighbor_voxel(tid, loc, 1, 0, 0);
          const int v_yp = grid.neighbor_voxel(tid, loc, 0, 1, 0);
          const int w_zp = grid.neighbor_voxel(tid, loc, 0, 0, 1);
          const double du_x = ((u_xp >= 0) ? vec[0][u_xp] : 0.0) - vec[0][v];
          const double dv_y = ((v_yp >= 0) ? vec[1][v_yp] : 0.0) - vec[1][v];
          const double dw_z = ((w_zp >= 0) ? vec[2][w_zp] : 0.0) - vec[2][v];
          vf.tau_xx[v] = cn * du_x;
          vf.tau_yy[v] = cn * dv_y;
          vf.tau_zz[v] = cn * dw_z;
        }
        else {
          vf.tau_xx[v] = 0.0;
          vf.tau_yy[v] = 0.0;
          vf.tau_zz[v] = 0.0;
        }

        /* Shear stress D_xy at xy-edge (i, j, k+0.5). */
        const double c_xy = vf.e_xy[v];
        if (c_xy > 0.0) {
          const int u_ym = grid.neighbor_voxel(tid, loc, 0, -1, 0);
          const int v_xm = grid.neighbor_voxel(tid, loc, -1, 0, 0);
          const double du_dy = vec[0][v] - ((u_ym >= 0) ? vec[0][u_ym] : 0.0);
          const double dv_dx = vec[1][v] - ((v_xm >= 0) ? vec[1][v_xm] : 0.0);
          vf.tau_xy[v] = c_xy * (du_dy + dv_dx);
        }
        else {
          vf.tau_xy[v] = 0.0;
        }

        /* Shear stress D_xz at xz-edge (i, j+0.5, k). */
        const double c_xz = vf.e_xz[v];
        if (c_xz > 0.0) {
          const int u_zm = grid.neighbor_voxel(tid, loc, 0, 0, -1);
          const int w_xm = grid.neighbor_voxel(tid, loc, -1, 0, 0);
          const double du_dz = vec[0][v] - ((u_zm >= 0) ? vec[0][u_zm] : 0.0);
          const double dw_dx = vec[2][v] - ((w_xm >= 0) ? vec[2][w_xm] : 0.0);
          vf.tau_xz[v] = c_xz * (du_dz + dw_dx);
        }
        else {
          vf.tau_xz[v] = 0.0;
        }

        /* Shear stress D_yz at yz-edge (i+0.5, j, k). */
        const double c_yz = vf.e_yz[v];
        if (c_yz > 0.0) {
          const int v_zm = grid.neighbor_voxel(tid, loc, 0, 0, -1);
          const int w_ym = grid.neighbor_voxel(tid, loc, 0, -1, 0);
          const double dv_dz = vec[1][v] - ((v_zm >= 0) ? vec[1][v_zm] : 0.0);
          const double dw_dy = vec[2][v] - ((w_ym >= 0) ? vec[2][w_ym] : 0.0);
          vf.tau_yz[v] = c_yz * (dv_dz + dw_dy);
        }
        else {
          vf.tau_yz[v] = 0.0;
        }
      }
    }
  });

  /* Pass 2: Take exact adjoint divergence G^T tau onto staggered (u, v, w) faces. */
  threading::parallel_for(IndexRange(grid.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      const int64_t base = int64_t(tid) << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t v = base + loc;

        /* u-face at (i, j+0.5, k+0.5). */
        if (vf.active_face[0][v]) {
          const int c_xm = grid.neighbor_voxel(tid, loc, -1, 0, 0);
          const int e_yp = grid.neighbor_voxel(tid, loc, 0, 1, 0);
          const int e_zp = grid.neighbor_voxel(tid, loc, 0, 0, 1);
          double val = ((c_xm >= 0) ? vf.tau_xx[c_xm] : 0.0) - vf.tau_xx[v] +
                       (vf.tau_xy[v] - ((e_yp >= 0) ? vf.tau_xy[e_yp] : 0.0)) +
                       (vf.tau_xz[v] - ((e_zp >= 0) ? vf.tau_xz[e_zp] : 0.0));
          if (include_mass) {
            val += vf.face_mass[0][v] * vec[0][v];
          }
          out[0][v] = val;
        }
        else {
          out[0][v] = 0.0;
        }

        /* v-face at (i+0.5, j, k+0.5). */
        if (vf.active_face[1][v]) {
          const int c_ym = grid.neighbor_voxel(tid, loc, 0, -1, 0);
          const int e_xp = grid.neighbor_voxel(tid, loc, 1, 0, 0);
          const int e_zp = grid.neighbor_voxel(tid, loc, 0, 0, 1);
          double val = ((c_ym >= 0) ? vf.tau_yy[c_ym] : 0.0) - vf.tau_yy[v] +
                       (vf.tau_xy[v] - ((e_xp >= 0) ? vf.tau_xy[e_xp] : 0.0)) +
                       (vf.tau_yz[v] - ((e_zp >= 0) ? vf.tau_yz[e_zp] : 0.0));
          if (include_mass) {
            val += vf.face_mass[1][v] * vec[1][v];
          }
          out[1][v] = val;
        }
        else {
          out[1][v] = 0.0;
        }

        /* w-face at (i+0.5, j+0.5, k). */
        if (vf.active_face[2][v]) {
          const int c_zm = grid.neighbor_voxel(tid, loc, 0, 0, -1);
          const int e_xp = grid.neighbor_voxel(tid, loc, 1, 0, 0);
          const int e_yp = grid.neighbor_voxel(tid, loc, 0, 1, 0);
          double val = ((c_zm >= 0) ? vf.tau_zz[c_zm] : 0.0) - vf.tau_zz[v] +
                       (vf.tau_xz[v] - ((e_xp >= 0) ? vf.tau_xz[e_xp] : 0.0)) +
                       (vf.tau_yz[v] - ((e_yp >= 0) ? vf.tau_yz[e_yp] : 0.0));
          if (include_mass) {
            val += vf.face_mass[2][v] * vec[2][v];
          }
          out[2][v] = val;
        }
        else {
          out[2][v] = 0.0;
        }
      }
    }
  });
}

static double parallel_dot3(const std::array<Array<double>, 3> &a,
                            const std::array<Array<double>, 3> &b)
{
  const int64_t n = a[0].size();
  return threading::parallel_deterministic_reduce(
      IndexRange(n),
      8192,
      0.0,
      [&](const IndexRange range, double init) {
        double sum = init;
        for (const int64_t i : range) {
          sum += a[0][i] * b[0][i] + a[1][i] * b[1][i] + a[2][i] * b[2][i];
        }
        return sum;
      },
      [](const double x, const double y) { return x + y; });
}

static double parallel_norm_sq3(const std::array<Array<double>, 3> &a)
{
  const int64_t n = a[0].size();
  return threading::parallel_deterministic_reduce(
      IndexRange(n),
      8192,
      0.0,
      [&](const IndexRange range, double init) {
        double sum = init;
        for (const int64_t i : range) {
          sum += a[0][i] * a[0][i] + a[1][i] * a[1][i] + a[2][i] * a[2][i];
        }
        return sum;
      },
      [](const double x, const double y) { return x + y; });
}

}  // namespace

/* -------------------------------------------------------------------- */
/** \name Stick & Viscous Slip on Collision (`gasStickOnCollision.cl`)
 * \{ */

void flip_apply_stick_on_collision(FlipSparseMacGrid &grid,
                                   const float stick_scale,
                                   const float stick_cells,
                                   const float stick_bias)
{
  const int64_t total_voxels = grid.total_voxels();
  if (total_voxels <= 0 || stick_scale <= 0.0f || stick_cells <= 0.0f || grid.phi_solid.is_empty())
  {
    return;
  }

  const float d_max = stick_cells * grid.dx;
  const float solid_bg = std::max(6.0f * grid.dx, 1.0f);
  const float scale = std::clamp(stick_scale, 0.0f, 1.0f);

  /* Snapshot current MAC velocities so cross-axis sampling is race-free and order-independent. */
  std::array<Array<float>, 3> vel_src;
  for (int a = 0; a < 3; ++a) {
    vel_src[a].reinitialize(total_voxels);
    vel_src[a].as_mutable_span().copy_from(grid.vel[a].as_span());
  }

  threading::parallel_for(IndexRange(grid.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      const int64_t base = int64_t(tid) << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t v = base + loc;
        for (int a = 0; a < 3; ++a) {
          if (!grid.open_weight[a].is_empty() && grid.open_weight[a][v] <= 0.0f) {
            continue;
          }
          const float3 xf = grid.face_position_world(a, tid, loc);
          const float phi_s = grid.sample_cell_scalar(grid.phi_solid, xf, solid_bg);
          if (!std::isfinite(phi_s) || phi_s <= 0.0f || phi_s >= d_max) {
            continue;
          }

          const float3 grad = grid.sample_cell_gradient(grid.phi_solid, xf, solid_bg);
          const float3 n = safe_normalize(grad);

          float3 u_fluid(0.0f);
          for (int k = 0; k < 3; ++k) {
            u_fluid[k] = (k == a) ? vel_src[a][v] : grid.sample_mac_axis(k, xf, vel_src[k]);
          }
          float3 u_solid = (!grid.solid_vel_cell.is_empty()) ?
                               grid.sample_cell_vec3(grid.solid_vel_cell, xf, float3(0.0f)) :
                               float3(0.0f);
          if (!grid.solid_vel[a].is_empty()) {
            u_solid[a] = grid.solid_vel[a][v];
          }

          const float3 du = u_solid - u_fluid;
          const float3 du_n = math::dot(du, n) * n;
          const float3 du_t = du - du_n;

          const float tau = 1.0f - std::clamp(phi_s / d_max, 0.0f, 1.0f);
          const float s = std::clamp(scale * houdini_bias(tau, stick_bias), 0.0f, 1.0f);
          grid.vel[a][v] = u_fluid[a] + s * (du_n[a] + du_t[a]);
        }
      }
    }
  });
}

void flip_compute_viscous_slip_velocity(const FlipSparseMacGrid &grid,
                                        const float slip_scale,
                                        const float stick_cells,
                                        std::array<Array<float>, 3> &r_slip_solid_vel)
{
  const int64_t total_voxels = grid.total_voxels();
  for (int a = 0; a < 3; ++a) {
    r_slip_solid_vel[a].reinitialize(total_voxels);
    if (!grid.solid_vel[a].is_empty() && grid.solid_vel[a].size() == total_voxels) {
      r_slip_solid_vel[a].as_mutable_span().copy_from(grid.solid_vel[a].as_span());
    }
    else {
      r_slip_solid_vel[a].fill(0.0f);
    }
  }

  if (total_voxels <= 0 || slip_scale <= 0.0f || grid.phi_solid.is_empty()) {
    return;
  }

  const float d_max = std::max(stick_cells, 1.5f) * grid.dx;
  const float solid_bg = std::max(6.0f * grid.dx, 1.0f);
  const float scale = std::clamp(slip_scale, 0.0f, 1.0f);

  /* Houdini `gasSlipOnCollision`: swaps fluid and solid velocity with normal_scale = 0,
   * tangent_scale = slip_scale, bias = 0.9 so viscous walls allow tangential sliding. */
  threading::parallel_for(IndexRange(grid.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      const int64_t base = int64_t(tid) << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t v = base + loc;
        for (int a = 0; a < 3; ++a) {
          const float3 xf = grid.face_position_world(a, tid, loc);
          const float phi_s = grid.sample_cell_scalar(grid.phi_solid, xf, solid_bg);
          if (!std::isfinite(phi_s) || phi_s < -2.0f * grid.dx || phi_s >= d_max) {
            continue;
          }

          const float3 grad = grid.sample_cell_gradient(grid.phi_solid, xf, solid_bg);
          const float3 n = safe_normalize(grad);

          /* Sample nearby fluid velocity just outside the solid boundary if inside solid. */
          const float3 sample_pos = (phi_s < 0.0f) ? (xf + (-phi_s + 0.5f * grid.dx) * n) : xf;
          const float3 u_fluid = grid.sample_mac_velocity(sample_pos);

          float3 u_solid = (!grid.solid_vel_cell.is_empty()) ?
                               grid.sample_cell_vec3(grid.solid_vel_cell, xf, float3(0.0f)) :
                               float3(0.0f);
          if (!grid.solid_vel[a].is_empty()) {
            u_solid[a] = grid.solid_vel[a][v];
          }

          const float3 du = u_fluid - u_solid;
          const float3 du_t = du - math::dot(du, n) * n;

          const float tau = (phi_s <= 0.0f) ? 1.0f : (1.0f - std::clamp(phi_s / d_max, 0.0f, 1.0f));
          const float s = std::clamp(scale * houdini_bias(tau, 0.9f), 0.0f, 1.0f);
          r_slip_solid_vel[a][v] = u_solid[a] + s * du_t[a];
        }
      }
    }
  });
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Batty & Bridson (2008) Coupled Variational Implicit Viscosity
 * \{ */

bool flip_solve_variational_viscosity(FlipSparseMacGrid &grid,
                                      const FlipSolverSettings &settings,
                                      const float substep_dt,
                                      FlipViscositySolveResult &r_result,
                                      FlipPressureSolveResult *r_pre_proj_result,
                                      std::string &r_error)
{
  r_result = FlipViscositySolveResult();
  const int64_t total_voxels = grid.total_voxels();
  if (total_voxels <= 0 || grid.num_tiles <= 0 || substep_dt <= 0.0f) {
    return true;
  }

  const bool has_var_visc = settings.varying_viscosity && !grid.viscosity.is_empty();
  const bool has_var_density = settings.varying_density && !grid.density.is_empty();
  const bool has_solid = !grid.phi_solid.is_empty();
  const float dx = grid.dx;
  const float inv_dx = grid.inv_dx;
  const float rho0 = std::max(settings.density, 1.0e-3f);

  /* Determine whether viscosity is active anywhere in the fluid. */
  float max_mu = has_var_visc ? 0.0f : std::max(settings.viscosity, 0.0f);
  if (has_var_visc) {
    max_mu = threading::parallel_reduce(
        IndexRange(total_voxels),
        8192,
        0.0f,
        [&](const IndexRange range, float m) {
          for (const int64_t v : range) {
            if (grid.phi_surface[v] < 1.5f * dx) {
              const float mu = grid.viscosity[v];
              if (std::isfinite(mu) && mu > m) {
                m = mu;
              }
            }
          }
          return m;
        },
        [](const float a, const float b) { return std::max(a, b); });
  }

  const double visc_cfl = (double(max_mu) * double(substep_dt)) /
                          (double(rho0) * double(dx) * double(dx));
  if (max_mu <= FLIP_VISCOSITY_MIN || visc_cfl < 1.0e-7) {
    if (!grid.visc_pressure.is_empty()) {
      grid.visc_pressure.fill(0.0f);
    }
    r_result.active = false;
    r_result.converged = true;
    return true;
  }

  r_result.active = true;

  /* Step 1: Enforce domain boundaries & optional pre-viscosity divergence projection. */
  flip_enforce_domain_and_guiding_boundaries(grid, settings, false, false);

  if (settings.pre_project_viscosity) {
    FlipPressureSolveResult pre_proj;
    if (!flip_solve_variational_pressure(
            grid, settings, substep_dt, true, false, pre_proj, r_error))
    {
      return false;
    }
    if (r_pre_proj_result != nullptr) {
      *r_pre_proj_result = pre_proj;
    }
    /* Extrapolate fresh pre-projected velocities onto boundary/corner faces touching active edges. */
    flip_extrapolate_mac_velocity(
        grid, 2, false, settings.velocity_transfer == FlipVelocityTransfer::APIC);
  }
  else if (!grid.visc_pressure.is_empty()) {
    grid.visc_pressure.fill(0.0f);
  }

  /* Step 2: Optional tangential slip boundary velocity (`gasSlipOnCollision`). */
  std::array<Array<float>, 3> slip_solid_vel;
  if (settings.enable_slip) {
    flip_compute_viscous_slip_velocity(
        grid, settings.slip_scale, std::max(settings.stick_cells, 1.5f), slip_solid_vel);
  }

  const auto get_dirichlet_solid_vel = [&](const int axis,
                                           const int tid,
                                           const int loc,
                                           const int64_t v) -> double {
    int gi, gj, gk;
    grid.voxel_global_coord(tid, loc, gi, gj, gk);
    if (face_is_closed_domain_wall(grid, axis, gi, gj, gk)) {
      if (settings.enable_slip) {
        /* Closed box wall has zero normal velocity; tangential faces are open_weight > 0. */
        return 0.0;
      }
      return 0.0;
    }
    if (settings.enable_slip) {
      return double(slip_solid_vel[axis][v]);
    }
    if (!grid.solid_vel[axis].is_empty()) {
      return double(grid.solid_vel[axis][v]);
    }
    return 0.0;
  };

  /* Step 3: Build staggered cell (`vol_c`), edge (`vol_e`), and face (`vol_f`) volume fractions
   *         and coupled strain-rate stiffness coefficients. */
  const double dt_over_dx2 = double(substep_dt) / (double(dx) * double(dx));

  CoupledViscosityFields vf;
  vf.allocate(total_voxels);

  Array<float> cell_vol(total_voxels, 0.0f);
  Array<float> cell_mu(total_voxels, 0.0f);

  threading::parallel_for(IndexRange(grid.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      const int64_t base = int64_t(tid) << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t v = base + loc;
        const float phi_dom = grid.domain_sdf_at_cell(tid, loc);
        if (phi_dom > 0.5f * dx) {
          cell_vol[v] = 0.0f;
          cell_mu[v] = 0.0f;
          vf.c_norm[v] = 0.0;
          continue;
        }
        const float phi_s = grid.phi_surface[v];
        const float v_fluid = (phi_s < 0.0f) ? std::clamp(-phi_s * inv_dx, 0.0f, 1.0f) : 0.0f;
        const float v_open = has_solid ?
                                 std::clamp(0.5f + grid.phi_solid[v] * inv_dx, 0.0f, 1.0f) :
                                 1.0f;
        const float vol = v_fluid * v_open;
        const float raw_mu = has_var_visc ? grid.viscosity[v] : settings.viscosity;
        const float mu = (std::isfinite(raw_mu) && raw_mu > 0.0f) ? raw_mu : 0.0f;

        cell_vol[v] = vol;
        cell_mu[v] = mu;
        vf.c_norm[v] = 2.0 * dt_over_dx2 * double(mu) * double(vol);
      }
    }
  });

  /* Compute edge shear coefficients `dt * mu_e * V_e / dx^2` from 4 surrounding cells. */
  const float surf_bg = std::max(4.0f * dx, 1.0f);

  threading::parallel_for(IndexRange(grid.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      const int64_t base = int64_t(tid) << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t v00 = base + loc;

        const auto eval_edge = [&](const int n1, const int n2, const int n3) -> double {
          if (n1 < 0 || n2 < 0 || n3 < 0) {
            return 0.0;
          }
          const float phi0 = grid.phi_surface[v00];
          const float phi1 = grid.phi_surface[n1];
          const float phi2 = grid.phi_surface[n2];
          const float phi3 = grid.phi_surface[n3];
          const float phi_e = 0.25f * (phi0 + phi1 + phi2 + phi3);
          const float v_fluid = (phi_e < 0.0f) ? std::clamp(-phi_e * inv_dx, 0.0f, 1.0f) : 0.0f;
          if (v_fluid <= 0.0f) {
            return 0.0;
          }

          float v_open = 1.0f;
          if (has_solid) {
            const float s0 = grid.phi_solid[v00];
            const float s1 = grid.phi_solid[n1];
            const float s2 = grid.phi_solid[n2];
            const float s3 = grid.phi_solid[n3];
            const float s_e = 0.25f * (s0 + s1 + s2 + s3);
            v_open = std::clamp(0.5f + s_e * inv_dx, 0.0f, 1.0f);
          }
          const float vol_e = v_fluid * v_open;
          if (vol_e <= 0.0f) {
            return 0.0;
          }

          float mu_e = settings.viscosity;
          if (has_var_visc) {
            const int64_t ids[4] = {v00, n1, n2, n3};
            float mu_sum = 0.0f;
            float w_sum = 0.0f;
            for (const int64_t id : ids) {
              if (id >= 0) {
                const float w = std::max(cell_vol[id], 1.0e-4f);
                mu_sum += w * cell_mu[id];
                w_sum += w;
              }
            }
            mu_e = (w_sum > 0.0f) ? (mu_sum / w_sum) : 0.0f;
          }
          return dt_over_dx2 * double(std::max(mu_e, 0.0f)) * double(vol_e);
        };

        /* xy-edge (i, j, k+0.5): cells (i,j,k), (i-1,j,k), (i,j-1,k), (i-1,j-1,k). */
        vf.e_xy[v00] = eval_edge(grid.neighbor_voxel(tid, loc, -1, 0, 0),
                                 grid.neighbor_voxel(tid, loc, 0, -1, 0),
                                 grid.neighbor_voxel(tid, loc, -1, -1, 0));

        /* xz-edge (i, j+0.5, k): cells (i,j,k), (i-1,j,k), (i,j,k-1), (i-1,j,k-1). */
        vf.e_xz[v00] = eval_edge(grid.neighbor_voxel(tid, loc, -1, 0, 0),
                                 grid.neighbor_voxel(tid, loc, 0, 0, -1),
                                 grid.neighbor_voxel(tid, loc, -1, 0, -1));

        /* yz-edge (i+0.5, j, k): cells (i,j,k), (i,j-1,k), (i,j,k-1), (i,j-1,k-1). */
        vf.e_yz[v00] = eval_edge(grid.neighbor_voxel(tid, loc, 0, -1, 0),
                                 grid.neighbor_voxel(tid, loc, 0, 0, -1),
                                 grid.neighbor_voxel(tid, loc, 0, -1, -1));
      }
    }
  });

  /* Step 4: Classify active MAC faces, compute face mass & exact Jacobi diagonal, and prepare
   *         Dirichlet solid velocity vector `u_bc`. */
  std::array<Array<double>, 3> u_bc;
  for (int a = 0; a < 3; ++a) {
    u_bc[a].reinitialize(total_voxels);
  }

  const int active_face_count = threading::parallel_reduce(
      IndexRange(grid.num_tiles),
      4,
      0,
      [&](const IndexRange tile_range, int count) {
        for (const int64_t tid_i64 : tile_range) {
          const int tid = int(tid_i64);
          const int64_t base = int64_t(tid) << 9;
          for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
            const int64_t v = base + loc;
            int gi, gj, gk;
            grid.voxel_global_coord(tid, loc, gi, gj, gk);

            const int v_xm = grid.neighbor_voxel(tid, loc, -1, 0, 0);
            const int v_ym = grid.neighbor_voxel(tid, loc, 0, -1, 0);
            const int v_zm = grid.neighbor_voxel(tid, loc, 0, 0, -1);
            const int v_xp = grid.neighbor_voxel(tid, loc, 1, 0, 0);
            const int v_yp = grid.neighbor_voxel(tid, loc, 0, 1, 0);
            const int v_zp = grid.neighbor_voxel(tid, loc, 0, 0, 1);

            for (int a = 0; a < 3; ++a) {
              const bool closed_wall = face_is_closed_domain_wall(grid, a, gi, gj, gk);
              const float beta = (!grid.open_weight[a].is_empty()) ? grid.open_weight[a][v] : 1.0f;
              const bool is_solid_dirichlet = closed_wall || (beta <= 0.0f);

              if (is_solid_dirichlet) {
                vf.active_face[a][v] = 0;
                vf.face_mass[a][v] = 0.0;
                vf.inv_diag[a][v] = 0.0;
                u_bc[a][v] = get_dirichlet_solid_vel(a, tid, loc, v);
                continue;
              }

              u_bc[a][v] = 0.0;

              const int c_neg = (a == 0) ? v_xm : ((a == 1) ? v_ym : v_zm);
              double k_diag = vf.c_norm[v] + ((c_neg >= 0) ? vf.c_norm[c_neg] : 0.0);
              if (a == 0) {
                k_diag += vf.e_xy[v] + ((v_yp >= 0) ? vf.e_xy[v_yp] : 0.0) + vf.e_xz[v] +
                          ((v_zp >= 0) ? vf.e_xz[v_zp] : 0.0);
              }
              else if (a == 1) {
                k_diag += vf.e_xy[v] + ((v_xp >= 0) ? vf.e_xy[v_xp] : 0.0) + vf.e_yz[v] +
                          ((v_zp >= 0) ? vf.e_yz[v_zp] : 0.0);
              }
              else {
                k_diag += vf.e_xz[v] + ((v_xp >= 0) ? vf.e_xz[v_xp] : 0.0) + vf.e_yz[v] +
                          ((v_yp >= 0) ? vf.e_yz[v_yp] : 0.0);
              }

              const float phi_pos = grid.phi_surface[v];
              const float phi_neg = (c_neg >= 0) ? grid.phi_surface[c_neg] : surf_bg;
              const float phi_f = 0.5f * (phi_pos + phi_neg);
              const float vol_f = ((phi_f < 0.0f) ? std::clamp(-phi_f * inv_dx, 0.0f, 1.0f) :
                                                    0.0f) *
                                  beta;

              if (vol_f <= 0.0f && k_diag <= 0.0) {
                vf.active_face[a][v] = 0;
                vf.face_mass[a][v] = 0.0;
                vf.inv_diag[a][v] = 0.0;
                continue;
              }

              float rho_f = rho0;
              if (has_var_density) {
                const float r_pos = std::max(grid.density[v], 1.0e-3f * rho0);
                const float r_neg = (c_neg >= 0) ? std::max(grid.density[c_neg], 1.0e-3f * rho0) :
                                                   r_pos;
                rho_f = 0.5f * (r_pos + r_neg);
              }

              /* Small regularization mass on air-edge faces guarantees strict SPD even when
               * two air-side faces share a partially wet free-surface edge. */
              const double mass_f = double(rho_f) * double(std::max(vol_f, 1.0e-4f));
              const double diag = mass_f + k_diag;

              vf.active_face[a][v] = 1;
              vf.face_mass[a][v] = mass_f;
              vf.inv_diag[a][v] = (diag > 1.0e-18) ? (1.0 / diag) : 0.0;
              count++;
            }
          }
        }
        return count;
      },
      [](const int a, const int b) { return a + b; });

  if (active_face_count == 0) {
    r_result.converged = true;
    return true;
  }

  /* Step 5: Assemble RHS b = M u* - K u_bc and warm-start x = u* on active faces. */
  std::array<Array<double>, 3> rhs;
  std::array<Array<double>, 3> x;
  std::array<Array<double>, 3> r;
  std::array<Array<double>, 3> z;
  std::array<Array<double>, 3> p;
  std::array<Array<double>, 3> Ap;
  for (int a = 0; a < 3; ++a) {
    rhs[a].reinitialize(total_voxels);
    x[a].reinitialize(total_voxels);
    r[a].reinitialize(total_voxels);
    z[a].reinitialize(total_voxels);
    p[a].reinitialize(total_voxels);
    Ap[a].reinitialize(total_voxels);
  }

  /* Compute K * u_bc into `Ap` using the exact same symmetric stiffness operator. */
  apply_coupled_stiffness(grid, vf, u_bc, false, Ap);

  threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
    for (const int64_t v : range) {
      for (int a = 0; a < 3; ++a) {
        if (vf.active_face[a][v]) {
          const double u_star = std::isfinite(grid.vel[a][v]) ? double(grid.vel[a][v]) : 0.0;
          rhs[a][v] = vf.face_mass[a][v] * u_star - Ap[a][v];
          x[a][v] = u_star;
        }
        else {
          rhs[a][v] = 0.0;
          x[a][v] = 0.0;
        }
      }
    }
  });

  /* Initial residual r = b - (M + K) x_0. For pure rigid-body rotation r_0 == 0 immediately! */
  apply_coupled_stiffness(grid, vf, x, true, Ap);
  threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
    for (const int64_t v : range) {
      for (int a = 0; a < 3; ++a) {
        r[a][v] = vf.active_face[a][v] ? (rhs[a][v] - Ap[a][v]) : 0.0;
      }
    }
  });

  const double rhs_norm = std::sqrt(parallel_norm_sq3(rhs));
  const double denom_norm = std::max(rhs_norm, 1.0e-12);
  double r_norm_sq = parallel_norm_sq3(r);
  double rel_res = std::sqrt(r_norm_sq) / denom_norm;
  const double tol = std::max(double(settings.viscosity_tolerance), 1.0e-12);
  const int max_iters = std::max(settings.viscosity_max_iterations, 1);

  bool converged = (rhs_norm <= 1.0e-15) || (rel_res <= tol);
  bool breakdown = false;
  int iterations = 0;

  /* Step 6: Matrix-free Jacobi-PCG in double precision. */
  if (!converged) {
    threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
      for (const int64_t v : range) {
        for (int a = 0; a < 3; ++a) {
          const double zv = r[a][v] * vf.inv_diag[a][v];
          z[a][v] = zv;
          p[a][v] = zv;
        }
      }
    });

    double rz = parallel_dot3(r, z);
    if (!std::isfinite(rz) || rz <= 0.0) {
      breakdown = true;
    }
    else {
      for (int iter = 1; iter <= max_iters; ++iter) {
        apply_coupled_stiffness(grid, vf, p, true, Ap);
        const double pAp = parallel_dot3(p, Ap);
        if (!std::isfinite(pAp) || pAp <= 1.0e-30) {
          breakdown = true;
          break;
        }

        const double alpha = rz / pAp;
        threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
          for (const int64_t v : range) {
            for (int a = 0; a < 3; ++a) {
              if (vf.active_face[a][v]) {
                x[a][v] += alpha * p[a][v];
                r[a][v] -= alpha * Ap[a][v];
              }
            }
          }
        });

        iterations = iter;
        r_norm_sq = parallel_norm_sq3(r);
        rel_res = std::sqrt(r_norm_sq) / denom_norm;
        if (rel_res <= tol) {
          converged = true;
          break;
        }

        threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
          for (const int64_t v : range) {
            for (int a = 0; a < 3; ++a) {
              z[a][v] = r[a][v] * vf.inv_diag[a][v];
            }
          }
        });

        const double rz_new = parallel_dot3(r, z);
        if (!std::isfinite(rz_new) || rz_new <= 1.0e-30) {
          breakdown = true;
          break;
        }

        const double beta_cg = rz_new / rz;
        rz = rz_new;
        threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
          for (const int64_t v : range) {
            for (int a = 0; a < 3; ++a) {
              if (vf.active_face[a][v]) {
                p[a][v] = z[a][v] + beta_cg * p[a][v];
              }
            }
          }
        });
      }
    }
  }

  /* Step 7: Write solved viscous velocities back to active MAC faces. */
  if (!breakdown) {
    threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
      for (const int64_t v : range) {
        for (int a = 0; a < 3; ++a) {
          if (vf.active_face[a][v] && std::isfinite(x[a][v])) {
            grid.vel[a][v] = float(x[a][v]);
          }
        }
      }
    });
  }

  r_result.iterations = iterations;
  r_result.relative_residual = rel_res;
  r_result.converged = converged;
  r_result.breakdown = breakdown;
  return true;
}

/** \} */

}  // namespace blender::geometry
