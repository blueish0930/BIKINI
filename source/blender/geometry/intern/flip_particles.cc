/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Dual rest attributes, Jacobi spatial-hash particle separation, external forces and aging,
 * Quadratic B-Spline & Trilinear MAC APIC/FLIP/PIC P2G and G2P transfers, Narrow-Band interior
 * blending, vorticity confinement, single-pass dynamic reseeding/sourcing/sinks, droplet
 * classification, and dual-velocity RK3 streamline advection with collider enforcement.
 */

#include "flip_solver_private.hh"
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
#include "BLI_vector.hh"

namespace blender::geometry {

namespace {

static uint32_t hash_u32(uint32_t x)
{
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

static float hash_unit_float(const uint32_t a, const uint32_t b, const uint32_t c)
{
  const uint32_t h = hash_u32(a ^ hash_u32(b + 0x9e3779b9u) ^ hash_u32(c * 0x85ebca6bu));
  return float(h & 0x00ffffffu) / float(0x01000000u);
}

static float smoothstep_f(const float edge0, const float edge1, const float x)
{
  const float denom = edge1 - edge0;
  if (std::abs(denom) <= 1.0e-12f) {
    return (x >= edge1) ? 1.0f : 0.0f;
  }
  const float t = std::clamp((x - edge0) / denom, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

/** 1D Quadratic B-Spline kernel N_2(r) with support |r| < 1.5. */
static inline float kernel_bspline2(const float r)
{
  const float ar = std::abs(r);
  if (ar < 0.5f) {
    return 0.75f - ar * ar;
  }
  if (ar < 1.5f) {
    const float t = 1.5f - ar;
    return 0.5f * t * t;
  }
  return 0.0f;
}

/** 1D Trilinear hat kernel N_1(r) with support |r| < 1.0. */
static inline float kernel_trilinear(const float r)
{
  const float ar = std::abs(r);
  return (ar < 1.0f) ? (1.0f - ar) : 0.0f;
}

/** 1D derivative d/dx_p N_1((x_p - x_i) / dx) = (-sign(r) / dx) for |r| < 1. */
static inline float kernel_trilinear_grad(const float r, const float inv_dx)
{
  const float ar = std::abs(r);
  if (ar >= 1.0f) {
    return 0.0f;
  }
  return (r >= 0.0f) ? -inv_dx : inv_dx;
}

template<typename T>
static void compact_optional_vector(Vector<T> &vec,
                                    const int64_t expected_old_size,
                                    const Span<uint8_t> keep_mask,
                                    const int64_t new_size)
{
  if (vec.size() != expected_old_size) {
    return;
  }
  Vector<T> compacted;
  compacted.reserve(new_size);
  for (int64_t i = 0; i < expected_old_size; ++i) {
    if (keep_mask[i] != 0) {
      compacted.append(vec[i]);
    }
  }
  vec = std::move(compacted);
}

static void compact_particle_data(FlipParticleData &particles, const Span<uint8_t> keep_mask)
{
  const int64_t old_n = particles.positions.size();
  BLI_assert(keep_mask.size() == old_n);
  int64_t new_n = 0;
  for (int64_t i = 0; i < old_n; ++i) {
    new_n += int64_t(keep_mask[i] != 0);
  }
  if (new_n == old_n) {
    return;
  }

  compact_optional_vector(particles.positions, old_n, keep_mask, new_n);
  compact_optional_vector(particles.velocities, old_n, keep_mask, new_n);
  compact_optional_vector(particles.ids, old_n, keep_mask, new_n);
  compact_optional_vector(particles.source_indices, old_n, keep_mask, new_n);
  compact_optional_vector(particles.apic_cx, old_n, keep_mask, new_n);
  compact_optional_vector(particles.apic_cy, old_n, keep_mask, new_n);
  compact_optional_vector(particles.apic_cz, old_n, keep_mask, new_n);
  compact_optional_vector(particles.radii, old_n, keep_mask, new_n);
  compact_optional_vector(particles.ages, old_n, keep_mask, new_n);
  compact_optional_vector(particles.lives, old_n, keep_mask, new_n);
  compact_optional_vector(particles.vorticities, old_n, keep_mask, new_n);
  compact_optional_vector(particles.viscosities, old_n, keep_mask, new_n);
  compact_optional_vector(particles.densities, old_n, keep_mask, new_n);
  compact_optional_vector(particles.divergences, old_n, keep_mask, new_n);
  compact_optional_vector(particles.droplets, old_n, keep_mask, new_n);
  compact_optional_vector(particles.underresolved, old_n, keep_mask, new_n);
  compact_optional_vector(particles.ballistics, old_n, keep_mask, new_n);
  compact_optional_vector(particles.rest, old_n, keep_mask, new_n);
  compact_optional_vector(particles.rest2, old_n, keep_mask, new_n);

  for (FlipCustomFloatChannel &ch : particles.paired_float_channels) {
    compact_optional_vector(ch.values, old_n, keep_mask, new_n);
  }
  for (FlipCustomVec3Channel &ch : particles.paired_vec3_channels) {
    compact_optional_vector(ch.values, old_n, keep_mask, new_n);
  }
}

static void extrapolate_cell_scalar(const FlipSparseMacGrid &grid,
                                    const MutableSpan<float> field,
                                    const MutableSpan<uint8_t> valid,
                                    const int layers)
{
  const int num_tiles = grid.num_tiles;
  const int64_t n_vox = grid.total_voxels();
  if (num_tiles == 0 || layers <= 0) {
    return;
  }
  static constexpr int kNbr6[6][3] = {
      {-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};

  Array<float> next_val(n_vox);
  Array<uint8_t> next_valid(n_vox);

  for (int pass = 0; pass < layers; ++pass) {
    std::atomic<int64_t> added{0};
    threading::parallel_for(IndexRange(num_tiles), 8, [&](const IndexRange range) {
      int64_t local_added = 0;
      for (const int64_t t : range) {
        const int tid = int(t);
        const int64_t base = t << 9;
        for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
          const int64_t vox = base | loc;
          if (valid[vox] != 0) {
            next_val[vox] = field[vox];
            next_valid[vox] = 1;
            continue;
          }
          float sum = 0.0f;
          int cnt = 0;
          for (int n = 0; n < 6; ++n) {
            const int nv = grid.neighbor_voxel(tid, loc, kNbr6[n][0], kNbr6[n][1], kNbr6[n][2]);
            if (nv >= 0 && valid[nv] != 0) {
              sum += field[nv];
              ++cnt;
            }
          }
          if (cnt > 0) {
            next_val[vox] = sum / float(cnt);
            next_valid[vox] = 1;
            ++local_added;
          }
          else {
            next_val[vox] = field[vox];
            next_valid[vox] = 0;
          }
        }
      }
      if (local_added > 0) {
        added.fetch_add(local_added, std::memory_order_relaxed);
      }
    });
    field.copy_from(next_val);
    valid.copy_from(next_valid);
    if (added.load(std::memory_order_relaxed) == 0) {
      break;
    }
  }
}

static void extrapolate_cell_vec3(const FlipSparseMacGrid &grid,
                                  const MutableSpan<float3> field,
                                  const MutableSpan<uint8_t> valid,
                                  const int layers)
{
  const int num_tiles = grid.num_tiles;
  const int64_t n_vox = grid.total_voxels();
  if (num_tiles == 0 || layers <= 0) {
    return;
  }
  static constexpr int kNbr6[6][3] = {
      {-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};

  Array<float3> next_val(n_vox);
  Array<uint8_t> next_valid(n_vox);

  for (int pass = 0; pass < layers; ++pass) {
    std::atomic<int64_t> added{0};
    threading::parallel_for(IndexRange(num_tiles), 8, [&](const IndexRange range) {
      int64_t local_added = 0;
      for (const int64_t t : range) {
        const int tid = int(t);
        const int64_t base = t << 9;
        for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
          const int64_t vox = base | loc;
          if (valid[vox] != 0) {
            next_val[vox] = field[vox];
            next_valid[vox] = 1;
            continue;
          }
          float3 sum(0.0f);
          int cnt = 0;
          for (int n = 0; n < 6; ++n) {
            const int nv = grid.neighbor_voxel(tid, loc, kNbr6[n][0], kNbr6[n][1], kNbr6[n][2]);
            if (nv >= 0 && valid[nv] != 0) {
              sum += field[nv];
              ++cnt;
            }
          }
          if (cnt > 0) {
            next_val[vox] = sum / float(cnt);
            next_valid[vox] = 1;
            ++local_added;
          }
          else {
            next_val[vox] = field[vox];
            next_valid[vox] = 0;
          }
        }
      }
      if (local_added > 0) {
        added.fetch_add(local_added, std::memory_order_relaxed);
      }
    });
    field.copy_from(next_val);
    valid.copy_from(next_valid);
    if (added.load(std::memory_order_relaxed) == 0) {
      break;
    }
  }
}

static void transfer_cell_scalar_p2g(const FlipSparseMacGrid &grid,
                                     const FlipParticleGridBins &bins,
                                     const Span<float3> positions,
                                     const Span<float> values,
                                     const FlipTransferKernel kernel,
                                     const MutableSpan<float> dst,
                                     const Span<float> prev_nb_temp,
                                     const bool blend_nb,
                                     const float nb_width,
                                     const float default_value)
{
  const int num_tiles = grid.num_tiles;
  const int64_t n_vox = grid.total_voxels();
  if (num_tiles == 0) {
    return;
  }

  const float dx = grid.dx;
  const float inv_dx = grid.inv_dx;
  const bool use_bspline = (kernel == FlipTransferKernel::QuadraticBSpline);
  Array<uint8_t> valid(n_vox, 0);

  threading::parallel_for(IndexRange(num_tiles), 4, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int tid = int(t);
      const int64_t base = t << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t vox = base | loc;
        const float3 xc = grid.cell_center_world(tid, loc);

        float num = 0.0f;
        float wsum = 0.0f;
        for (int dk = -1; dk <= 1; ++dk) {
          for (int dj = -1; dj <= 1; ++dj) {
            for (int di = -1; di <= 1; ++di) {
              const int nv = (di == 0 && dj == 0 && dk == 0) ?
                                 int(vox) :
                                 grid.neighbor_voxel(tid, loc, di, dj, dk);
              if (nv < 0 || bins.cell_counts[nv] == 0) {
                continue;
              }
              for (const int32_t p : bins.particles_in_cell(nv)) {
                const float3 d = (positions[p] - xc) * inv_dx;
                const float wx = use_bspline ? kernel_bspline2(d.x) : kernel_trilinear(d.x);
                if (wx <= 0.0f) {
                  continue;
                }
                const float wy = use_bspline ? kernel_bspline2(d.y) : kernel_trilinear(d.y);
                if (wy <= 0.0f) {
                  continue;
                }
                const float wz = use_bspline ? kernel_bspline2(d.z) : kernel_trilinear(d.z);
                const float w = wx * wy * wz;
                if (w > 0.0f) {
                  num += w * values[p];
                  wsum += w;
                }
              }
            }
          }
        }

        if (wsum > 1.0e-7f) {
          dst[vox] = num / wsum;
          valid[vox] = 1;
        }
        else {
          dst[vox] = default_value;
          valid[vox] = 0;
        }
      }
    }
  });

  extrapolate_cell_scalar(grid, dst, valid.as_mutable_span(), 2);

  if (blend_nb && prev_nb_temp.size() == n_vox) {
    const float W = std::max(1.5f, nb_width);
    threading::parallel_for(IndexRange(num_tiles), 16, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int64_t base = t << 9;
        for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
          const int64_t vox = base | loc;
          const float phi = grid.phi_surface[vox];
          if (phi < -W * dx) {
            dst[vox] = prev_nb_temp[vox];
            valid[vox] = 1;
          }
          else if (phi < -(W - 1.0f) * dx) {
            const float gamma = smoothstep_f(-W * dx, -(W - 1.0f) * dx, phi);
            if (valid[vox] != 0) {
              dst[vox] = gamma * dst[vox] + (1.0f - gamma) * prev_nb_temp[vox];
            }
            else {
              dst[vox] = prev_nb_temp[vox];
              valid[vox] = 1;
            }
          }
        }
      }
    });
  }
}

static void transfer_cell_vec3_p2g(const FlipSparseMacGrid &grid,
                                   const FlipParticleGridBins &bins,
                                   const Span<float3> positions,
                                   const Span<float3> values,
                                   const FlipTransferKernel kernel,
                                   const MutableSpan<float3> dst,
                                   const Span<float3> prev_nb_temp,
                                   const bool blend_nb,
                                   const float nb_width,
                                   const float3 &default_value)
{
  const int num_tiles = grid.num_tiles;
  const int64_t n_vox = grid.total_voxels();
  if (num_tiles == 0) {
    return;
  }

  const float dx = grid.dx;
  const float inv_dx = grid.inv_dx;
  const bool use_bspline = (kernel == FlipTransferKernel::QuadraticBSpline);
  Array<uint8_t> valid(n_vox, 0);

  threading::parallel_for(IndexRange(num_tiles), 4, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int tid = int(t);
      const int64_t base = t << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t vox = base | loc;
        const float3 xc = grid.cell_center_world(tid, loc);

        float3 num(0.0f);
        float wsum = 0.0f;
        for (int dk = -1; dk <= 1; ++dk) {
          for (int dj = -1; dj <= 1; ++dj) {
            for (int di = -1; di <= 1; ++di) {
              const int nv = (di == 0 && dj == 0 && dk == 0) ?
                                 int(vox) :
                                 grid.neighbor_voxel(tid, loc, di, dj, dk);
              if (nv < 0 || bins.cell_counts[nv] == 0) {
                continue;
              }
              for (const int32_t p : bins.particles_in_cell(nv)) {
                const float3 d = (positions[p] - xc) * inv_dx;
                const float wx = use_bspline ? kernel_bspline2(d.x) : kernel_trilinear(d.x);
                if (wx <= 0.0f) {
                  continue;
                }
                const float wy = use_bspline ? kernel_bspline2(d.y) : kernel_trilinear(d.y);
                if (wy <= 0.0f) {
                  continue;
                }
                const float wz = use_bspline ? kernel_bspline2(d.z) : kernel_trilinear(d.z);
                const float w = wx * wy * wz;
                if (w > 0.0f) {
                  num += w * values[p];
                  wsum += w;
                }
              }
            }
          }
        }

        if (wsum > 1.0e-7f) {
          dst[vox] = num / wsum;
          valid[vox] = 1;
        }
        else {
          dst[vox] = default_value;
          valid[vox] = 0;
        }
      }
    }
  });

  extrapolate_cell_vec3(grid, dst, valid.as_mutable_span(), 2);

  if (blend_nb && prev_nb_temp.size() == n_vox) {
    const float W = std::max(1.5f, nb_width);
    threading::parallel_for(IndexRange(num_tiles), 16, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int64_t base = t << 9;
        for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
          const int64_t vox = base | loc;
          const float phi = grid.phi_surface[vox];
          if (phi < -W * dx) {
            dst[vox] = prev_nb_temp[vox];
            valid[vox] = 1;
          }
          else if (phi < -(W - 1.0f) * dx) {
            const float gamma = smoothstep_f(-W * dx, -(W - 1.0f) * dx, phi);
            if (valid[vox] != 0) {
              dst[vox] = gamma * dst[vox] + (1.0f - gamma) * prev_nb_temp[vox];
            }
            else {
              dst[vox] = prev_nb_temp[vox];
              valid[vox] = 1;
            }
          }
        }
      }
    });
  }
}

/** Sample MAC velocity component `axis` + optional APIC gradient row `c_a` + valid fraction. */
static void sample_mac_g2p_axis(const FlipSparseMacGrid &grid,
                                const int axis,
                                const float3 &world_pos,
                                const Span<float> vel_field,
                                const Span<float> old_vel_field,
                                const FlipTransferKernel kernel,
                                const bool compute_apic,
                                const bool compute_old,
                                float &r_vel,
                                float &r_old_vel,
                                float3 &r_apic_c,
                                float &r_valid_weight)
{
  const float dx = grid.dx;
  const float inv_dx = grid.inv_dx;
  const float3 idx = grid.world_to_index(world_pos);
  const float fx = idx.x - ((axis == 0) ? 0.0f : 0.5f);
  const float fy = idx.y - ((axis == 1) ? 0.0f : 0.5f);
  const float fz = idx.z - ((axis == 2) ? 0.0f : 0.5f);

  const bool use_bspline = (kernel == FlipTransferKernel::QuadraticBSpline);
  const int i0 = use_bspline ? int(std::floor(fx - 0.5f)) : int(std::floor(fx));
  const int j0 = use_bspline ? int(std::floor(fy - 0.5f)) : int(std::floor(fy));
  const int k0 = use_bspline ? int(std::floor(fz - 0.5f)) : int(std::floor(fz));
  const int count = use_bspline ? 3 : 2;

  float wx[3], wy[3], wz[3];
  float dwx[3], dwy[3], dwz[3];
  for (int s = 0; s < count; ++s) {
    const float rx = fx - float(i0 + s);
    const float ry = fy - float(j0 + s);
    const float rz = fz - float(k0 + s);
    if (use_bspline) {
      wx[s] = kernel_bspline2(rx);
      wy[s] = kernel_bspline2(ry);
      wz[s] = kernel_bspline2(rz);
      dwx[s] = dwy[s] = dwz[s] = 0.0f;
    }
    else {
      wx[s] = kernel_trilinear(rx);
      wy[s] = kernel_trilinear(ry);
      wz[s] = kernel_trilinear(rz);
      dwx[s] = kernel_trilinear_grad(rx, inv_dx);
      dwy[s] = kernel_trilinear_grad(ry, inv_dx);
      dwz[s] = kernel_trilinear_grad(rz, inv_dx);
    }
  }

  float v_sum = 0.0f;
  float v_old_sum = 0.0f;
  float w_sum = 0.0f;
  float valid_sum = 0.0f;
  float3 c_sum(0.0f);
  float3 wx_sum(0.0f);

  const int base_vox = grid.find_voxel(i0, j0, k0);
  const int base_tid = (base_vox >= 0) ? (base_vox >> 9) : -1;
  const int base_loc = (base_vox >= 0) ? (base_vox & 511) : 0;
  const Span<uint8_t> valid_field = grid.face_valid[axis].as_span();

  for (int dk = 0; dk < count; ++dk) {
    for (int dj = 0; dj < count; ++dj) {
      for (int di = 0; di < count; ++di) {
        const float w = wx[di] * wy[dj] * wz[dk];
        if (!compute_apic && w <= 0.0f) {
          continue;
        }
        const int vox = (base_vox >= 0) ?
                            ((di == 0 && dj == 0 && dk == 0) ?
                                 base_vox :
                                 grid.neighbor_voxel(base_tid, base_loc, di, dj, dk)) :
                            grid.find_voxel(i0 + di, j0 + dj, k0 + dk);
        if (vox < 0) {
          continue;
        }
        const float u = vel_field[vox];
        v_sum += w * u;
        w_sum += w;
        if (valid_field[vox] != 0) {
          valid_sum += w;
        }
        if (compute_old) {
          v_old_sum += w * old_vel_field[vox];
        }
        if (compute_apic) {
          if (use_bspline) {
            /* x_f - x_p = ((i0 + di) - fx, (j0 + dj) - fy, (k0 + dk) - fz) * dx. */
            const float3 diff_fp(float(i0 + di) - fx, float(j0 + dj) - fy, float(k0 + dk) - fz);
            const float3 dx_fp = diff_fp * dx;
            c_sum += (w * u) * dx_fp;
            wx_sum += w * dx_fp;
          }
          else {
            const float3 grad_w(dwx[di] * wy[dj] * wz[dk],
                                wx[di] * dwy[dj] * wz[dk],
                                wx[di] * wy[dj] * dwz[dk]);
            c_sum += u * grad_w;
          }
        }
      }
    }
  }

  if (w_sum > 1.0e-7f) {
    const float inv_w = 1.0f / w_sum;
    r_vel = v_sum * inv_w;
    r_old_vel = compute_old ? (v_old_sum * inv_w) : 0.0f;
    r_valid_weight = valid_sum * inv_w;
    if (compute_apic) {
      if (use_bspline) {
        if (w_sum < 0.999f) {
          c_sum -= r_vel * wx_sum;
        }
        r_apic_c = c_sum * (4.0f * inv_dx * inv_dx * inv_w);
      }
      else {
        r_apic_c = c_sum;
      }
      const float c_len = math::length(r_apic_c);
      if (!std::isfinite(c_len)) {
        r_apic_c = float3(0.0f);
      }
      else if (c_len > 1.0e4f) {
        r_apic_c *= (1.0e4f / c_len);
      }
    }
    else {
      r_apic_c = float3(0.0f);
    }
  }
  else {
    r_vel = 0.0f;
    r_old_vel = 0.0f;
    r_apic_c = float3(0.0f);
    r_valid_weight = 0.0f;
  }
}

static int compute_cell_goal_ppc(const FlipSparseMacGrid &grid,
                                 const int tile_id,
                                 const int local_idx,
                                 const FlipSolverSettings &settings)
{
  const int64_t vox = (int64_t(tile_id) << 9) | local_idx;
  const float dx = grid.dx;
  if (grid.phi_solid[vox] <= 0.02f * dx || grid.domain_sdf_at_cell(tile_id, local_idx) > 0.0f) {
    return 0;
  }
  if (grid.has_boundary_volumes && !grid.phi_sink.is_empty() && grid.phi_sink[vox] < 0.0f) {
    return 0;
  }
  const float phi = grid.phi_surface[vox];
  const float W = std::max(1.5f, settings.narrow_band_width);
  if (settings.enable_narrow_band && (phi + W * dx < 0.0f)) {
    /* Deep narrow-band interior (`nb_sink < 0`): zero target particles. */
    return 0;
  }
  const bool is_src = grid.has_boundary_volumes && !grid.phi_source.is_empty() &&
                      grid.phi_source[vox] < 0.0f;
  const int base_ppc = std::max(1, settings.target_particles_per_cell);
  const float oversamp = std::max(1.0f, settings.surface_oversampling);
  const float oband = std::max(0.0f, settings.oversampling_band) * dx;
  if ((phi < -0.1f * dx || is_src) && phi <= 0.0f) {
    if (phi >= -oband) {
      return std::max(base_ppc, int(std::ceil(float(base_ppc) * oversamp)));
    }
    return base_ppc;
  }
  if (is_src) {
    return base_ppc;
  }
  return 0;
}

}  // namespace

/* -------------------------------------------------------------------- */
/** \name Stage 00: Periodic Dual Rest Attributes
 * \{ */

void flip_update_rest_attributes(FlipParticleData &particles,
                                 const FlipSolverSettings &settings,
                                 const bool is_first_substep_of_frame)
{
  if (!settings.enable_rest) {
    return;
  }
  const int64_t n = particles.positions.size();

  if (particles.rest.size() != n) {
    const int64_t old_size = particles.rest.size();
    particles.rest.resize(n);
    for (int64_t i = old_size; i < n; ++i) {
      particles.rest[i] = particles.positions[i];
    }
  }
  if (settings.dual_rest && particles.rest2.size() != n) {
    const int64_t old_size = particles.rest2.size();
    particles.rest2.resize(n);
    for (int64_t i = old_size; i < n; ++i) {
      particles.rest2[i] = particles.positions[i];
    }
  }

  if (!is_first_substep_of_frame) {
    return;
  }

  const float delay = std::max(1.0f, settings.rest_frame_delay);
  const float frame = float(std::max(0, particles.sim_frame));

  const float rem1 = std::fmod(frame, delay);
  const float phase1 = rem1 / delay;
  if (particles.sim_frame > 0 && rem1 < 0.5f) {
    particles.rest.as_mutable_span().copy_from(particles.positions);
  }
  particles.rest_ratio = 1.0f - std::abs(2.0f * phase1 - 1.0f);

  if (settings.dual_rest) {
    const float rem2 = std::fmod(frame + 0.5f * delay, delay);
    const float phase2 = rem2 / delay;
    if (particles.sim_frame > 0 && rem2 < 0.5f) {
      particles.rest2.as_mutable_span().copy_from(particles.positions);
    }
    particles.rest2_ratio = 1.0f - std::abs(2.0f * phase2 - 1.0f);
  }
  else {
    particles.rest2_ratio = 0.0f;
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Stage 01a: Spatial-Hash Jacobi Particle Separation
 * \{ */

void flip_separate_particles_jacobi(FlipParticleData &particles,
                                    const FlipSolverSettings &settings,
                                    const FlipMultiColliderSystem *colliders)
{
  const int64_t n = particles.positions.size();
  if (!settings.enable_particle_separation || n < 2 || settings.separation_iterations <= 0 ||
      settings.separation_amount <= 0.0f)
  {
    return;
  }

  const float dp = settings.effective_particle_spacing();
  const float d_min = std::max(1.0e-5f, settings.separation_scale * dp);
  const float d_min_sq = d_min * d_min;
  const float max_disp = 0.25f * dp;
  const float alpha = std::clamp(settings.separation_amount, 0.0f, 2.0f);
  const float margin = 0.02f * settings.effective_cell_size();
  const float pad = std::max(0.0f, settings.boundary_padding);
  const bool has_colliders = (colliders != nullptr && colliders->is_enabled());

  Array<float3> pos_out(n);
  FlipUniformSpatialHash hash;

  for (int iter = 0; iter < settings.separation_iterations; ++iter) {
    const Span<float3> pos_in = particles.positions.as_span();
    hash.build(pos_in, d_min);

    threading::parallel_for(IndexRange(n), 2048, [&](const IndexRange range) {
      for (const int64_t p : range) {
        const float3 xp = pos_in[p];
        const int ix = int(std::floor(xp.x * hash.inv_cell_size));
        const int iy = int(std::floor(xp.y * hash.inv_cell_size));
        const int iz = int(std::floor(xp.z * hash.inv_cell_size));

        float3 push_sum(0.0f);
        int nbr_count = 0;

        for (int dz = -1; dz <= 1; ++dz) {
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dx_i = -1; dx_i <= 1; ++dx_i) {
              const uint64_t key = flip_pack_tile_key(ix + dx_i, iy + dy, iz + dz);
              const uint32_t bucket = uint32_t(flip_hash_tile_key(key)) & hash.table_mask;
              const int32_t start = hash.bucket_offsets[bucket];
              const int32_t end = hash.bucket_offsets[bucket + 1];
              for (int32_t bi = start; bi < end; ++bi) {
                const int32_t q = hash.sorted_particles[bi];
                if (q == int32_t(p) || hash.particle_keys[q] != key) {
                  continue;
                }
                const float3 diff = xp - pos_in[q];
                const float dist_sq = math::length_squared(diff);
                if (dist_sq > 1.0e-14f && dist_sq < d_min_sq) {
                  const float dist = std::sqrt(dist_sq);
                  push_sum += (d_min - dist) * (diff / dist);
                  ++nbr_count;
                }
              }
            }
          }
        }

        float3 new_pos = xp;
        if (nbr_count > 0) {
          float3 delta = (0.5f * alpha / float(nbr_count)) * push_sum;
          const float delta_len = math::length(delta);
          if (delta_len > max_disp) {
            delta *= (max_disp / delta_len);
          }
          new_pos = xp + delta;

          if (has_colliders) {
            const FlipColliderSample sample = colliders->sample(new_pos);
            if (sample.valid && sample.phi < margin) {
              new_pos += (margin - sample.phi) * sample.normal;
            }
          }

          /* Keep separated particles inside closed box domain walls. */
          if (settings.implicit_box_domain) {
            if (settings.closed_bounds_mask & FLIP_BOUND_X_NEG) {
              new_pos.x = std::max(new_pos.x, settings.domain_min.x + pad);
            }
            if (settings.closed_bounds_mask & FLIP_BOUND_X_POS) {
              new_pos.x = std::min(new_pos.x, settings.domain_max.x - pad);
            }
            if (settings.closed_bounds_mask & FLIP_BOUND_Y_NEG) {
              new_pos.y = std::max(new_pos.y, settings.domain_min.y + pad);
            }
            if (settings.closed_bounds_mask & FLIP_BOUND_Y_POS) {
              new_pos.y = std::min(new_pos.y, settings.domain_max.y - pad);
            }
            if (settings.closed_bounds_mask & FLIP_BOUND_Z_NEG) {
              new_pos.z = std::max(new_pos.z, settings.domain_min.z + pad);
            }
            if (settings.closed_bounds_mask & FLIP_BOUND_Z_POS) {
              new_pos.z = std::min(new_pos.z, settings.domain_max.z - pad);
            }
          }
        }
        pos_out[p] = new_pos;
      }
    });

    particles.positions.as_mutable_span().copy_from(pos_out);
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Stage 01b, 01d & 02a: Particle Forces, Aging & Narrow-Band Volume Forces
 * \{ */

void flip_apply_particle_forces_and_aging(FlipParticleData &particles,
                                          const FlipSparseMacGrid *force_grid,
                                          const FlipSolverSettings &settings,
                                          const float substep_dt)
{
  if (substep_dt <= 0.0f) {
    return;
  }

  /* Stage 01b: Advance age and reap expired particles (`age >= life`). */
  if (settings.enable_age && !particles.positions.is_empty()) {
    const int64_t n = particles.positions.size();
    if (particles.ages.size() != n) {
      particles.ages.resize(n, 0.0f);
    }
    threading::parallel_for(IndexRange(n), 4096, [&](const IndexRange range) {
      for (const int64_t p : range) {
        particles.ages[p] += substep_dt;
      }
    });

    if (settings.reap_expired_particles && particles.lives.size() == n) {
      Array<uint8_t> keep(n, 1);
      bool any_dead = false;
      for (int64_t p = 0; p < n; ++p) {
        if (particles.ages[p] >= particles.lives[p]) {
          keep[p] = 0;
          any_dead = true;
        }
      }
      if (any_dead) {
        compact_particle_data(particles, keep);
      }
    }
  }

  /* Stage 01d: External particle forces (gravity, drag, optional Volume Force; vel only). */
  const int64_t n = particles.positions.size();
  if (n == 0) {
    return;
  }

  const float inv_drag_denom = 1.0f / (1.0f + std::max(0.0f, settings.drag) * substep_dt);
  const bool has_force_vol = (force_grid != nullptr && force_grid->has_force_volume &&
                              !force_grid->force_cell.is_empty());
  const float ref_rho = std::max(settings.density, 1.0e-3f);
  const bool has_var_rho = (settings.varying_density && particles.densities.size() == n);

  threading::parallel_for(IndexRange(n), 4096, [&](const IndexRange range) {
    for (const int64_t p : range) {
      float3 accel = settings.gravity;
      if (has_force_vol) {
        const float3 f_vol = force_grid->sample_cell_vec3(
            force_grid->force_cell, particles.positions[p], float3(0.0f));
        const float rho_p = (has_var_rho && particles.densities[p] > 1.0e-3f) ?
                                particles.densities[p] :
                                ref_rho;
        accel += f_vol * (ref_rho / rho_p);
      }
      particles.velocities[p] = (particles.velocities[p] + substep_dt * accel) * inv_drag_denom;
    }
  });
}

void flip_apply_narrowband_volume_forces(FlipSparseMacGrid &grid,
                                         const FlipSolverSettings &settings,
                                         const float substep_dt)
{
  const int num_tiles = grid.num_tiles;
  if (!settings.enable_narrow_band || num_tiles == 0 || substep_dt <= 0.0f) {
    return;
  }

  const float dx = grid.dx;
  const float W = std::max(1.5f, settings.narrow_band_width);
  const float nb_interior_thresh = -(W - 1.5f) * dx;
  const float inv_drag_denom = 1.0f / (1.0f + std::max(0.0f, settings.drag) * substep_dt);
  const float ref_rho = std::max(settings.density, 1.0e-3f);
  const bool has_force_vol = grid.has_force_volume && !grid.force_cell.is_empty();

  const int3 dmin = grid.domain_min_cell;
  const int3 dmax = grid.domain_max_cell;
  const uint8_t mask = grid.closed_bounds_mask;
  const bool check_closed_box = grid.implicit_box_domain && (mask != 0);

  for (int axis = 0; axis < 3; ++axis) {
    const int di = -int(axis == 0);
    const int dj = -int(axis == 1);
    const int dk = -int(axis == 2);
    const float g_a = settings.gravity[axis];
    MutableSpan<float> vel_a = grid.vel[axis].as_mutable_span();

    threading::parallel_for(IndexRange(num_tiles), 8, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int tid = int(t);
        const int64_t base = t << 9;
        for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
          if (check_closed_box) {
            int gi, gj, gk;
            grid.voxel_global_coord(tid, loc, gi, gj, gk);
            const bool out_x = ((mask & FLIP_BOUND_X_NEG) && (axis == 0 ? gi <= dmin.x : gi < dmin.x)) ||
                               ((mask & FLIP_BOUND_X_POS) && gi >= dmax.x);
            const bool out_y = ((mask & FLIP_BOUND_Y_NEG) && (axis == 1 ? gj <= dmin.y : gj < dmin.y)) ||
                               ((mask & FLIP_BOUND_Y_POS) && gj >= dmax.y);
            const bool out_z = ((mask & FLIP_BOUND_Z_NEG) && (axis == 2 ? gk <= dmin.z : gk < dmin.z)) ||
                               ((mask & FLIP_BOUND_Z_POS) && gk >= dmax.z);
            if (out_x || out_y || out_z) {
              continue;
            }
          }
          const int64_t vox = base | loc;
          const int nv_neg = grid.neighbor_voxel(tid, loc, di, dj, dk);
          const float phi_p = grid.phi_surface[vox];
          const float phi_m = (nv_neg >= 0) ? grid.phi_surface[nv_neg] : phi_p;
          const float phi_face = 0.5f * (phi_p + phi_m);
          if (phi_face >= nb_interior_thresh) {
            continue;
          }

          float accel_a = g_a;
          if (has_force_vol) {
            const float f_p = grid.force_cell[vox][axis];
            const float f_m = (nv_neg >= 0) ? grid.force_cell[nv_neg][axis] : f_p;
            const float rho_p = grid.density[vox];
            const float rho_m = (nv_neg >= 0) ? grid.density[nv_neg] : rho_p;
            const float rho_f = std::max(0.5f * (rho_p + rho_m), 1.0e-3f);
            accel_a += 0.5f * (f_p + f_m) * (ref_rho / rho_f);
          }
          vel_a[vox] = (vel_a[vox] + substep_dt * accel_a) * inv_drag_denom;
        }
      }
    });
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Stage 02e: MAC APIC Bootstrap & P2G Transfer + Narrow-Band Interior Blend
 * \{ */

void flip_bootstrap_initial_apic_affines(FlipSparseMacGrid &grid,
                                         FlipParticleData &particles,
                                         const FlipParticleGridBins &bins,
                                         const FlipSolverSettings &settings)
{
  const int num_tiles = grid.num_tiles;
  const int64_t n_part = particles.positions.size();
  if (num_tiles == 0 || n_part == 0 ||
      settings.velocity_transfer != FlipVelocityTransfer::APIC)
  {
    return;
  }

  particles.apic_cx.resize(n_part, float3(0.0f));
  particles.apic_cy.resize(n_part, float3(0.0f));
  particles.apic_cz.resize(n_part, float3(0.0f));

  const Span<float3> positions = particles.positions.as_span();
  const Span<float3> velocities = particles.velocities.as_span();
  const bool use_bspline = (settings.transfer_kernel == FlipTransferKernel::QuadraticBSpline);
  const bool has_var_rho = settings.varying_density && (particles.densities.size() == n_part);
  const float inv_dx = grid.inv_dx;
  const float ref_rho = std::max(settings.density, 1.0e-3f);

  /* 2-pass P2G -> G2P affine-only bootstrap (Pass 0 with C = 0, Pass 1 with C from Pass 0). */
  for (int pass = 0; pass < 2; ++pass) {
    const bool use_c = (pass > 0);
    for (int axis = 0; axis < 3; ++axis) {
      const int min_di = (axis == 0) ? (use_bspline ? -2 : -1) : -1;
      const int max_di = (axis == 0) ? (use_bspline ? 1 : 0) : 1;
      const int min_dj = (axis == 1) ? (use_bspline ? -2 : -1) : -1;
      const int max_dj = (axis == 1) ? (use_bspline ? 1 : 0) : 1;
      const int min_dk = (axis == 2) ? (use_bspline ? -2 : -1) : -1;
      const int max_dk = (axis == 2) ? (use_bspline ? 1 : 0) : 1;

      const Span<float3> apic_c = (axis == 0) ? particles.apic_cx.as_span() :
                                  (axis == 1) ? particles.apic_cy.as_span() :
                                                particles.apic_cz.as_span();
      MutableSpan<float> vel_a = grid.vel[axis].as_mutable_span();
      MutableSpan<float> w_a = grid.p2g_weight[axis].as_mutable_span();
      MutableSpan<uint8_t> valid_a = grid.face_valid[axis].as_mutable_span();

      threading::parallel_for(IndexRange(num_tiles), 4, [&](const IndexRange range) {
        for (const int64_t t : range) {
          const int tid = int(t);
          const int64_t base = t << 9;
          for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
            const int64_t vox = base | loc;
            const float3 xf = grid.face_position_world(axis, tid, loc);
            float num = 0.0f;
            float wsum = 0.0f;

            for (int dk = min_dk; dk <= max_dk; ++dk) {
              for (int dj = min_dj; dj <= max_dj; ++dj) {
                for (int di = min_di; di <= max_di; ++di) {
                  const int nv = (di == 0 && dj == 0 && dk == 0) ?
                                     int(vox) :
                                     grid.neighbor_voxel(tid, loc, di, dj, dk);
                  if (nv < 0 || bins.cell_counts[nv] == 0) {
                    continue;
                  }
                  for (const int32_t p : bins.particles_in_cell(nv)) {
                    const float3 xp = positions[p];
                    const float3 d_idx = (xp - xf) * inv_dx;
                    const float wx = use_bspline ? kernel_bspline2(d_idx.x) :
                                                   kernel_trilinear(d_idx.x);
                    if (wx <= 0.0f) {
                      continue;
                    }
                    const float wy = use_bspline ? kernel_bspline2(d_idx.y) :
                                                   kernel_trilinear(d_idx.y);
                    if (wy <= 0.0f) {
                      continue;
                    }
                    const float wz = use_bspline ? kernel_bspline2(d_idx.z) :
                                                   kernel_trilinear(d_idx.z);
                    const float k_w = wx * wy * wz;
                    if (k_w <= 0.0f) {
                      continue;
                    }
                    const float mass = (has_var_rho && particles.densities[p] > 1.0e-3f) ?
                                           (particles.densities[p] / ref_rho) :
                                           1.0f;
                    const float mw = mass * k_w;
                    float v_contrib = velocities[p][axis];
                    if (use_c) {
                      v_contrib += math::dot(apic_c[p], xf - xp);
                    }
                    num += mw * v_contrib;
                    wsum += mw;
                  }
                }
              }
            }

            w_a[vox] = wsum;
            if (wsum > 1.0e-7f) {
              vel_a[vox] = num / wsum;
              valid_a[vox] = 1;
            }
            else {
              vel_a[vox] = 0.0f;
              valid_a[vox] = 0;
            }
          }
        }
      });
    }

    /* Sample ONLY `apic_cx, apic_cy, apic_cz`, leaving `particles.velocities` untouched. */
    threading::parallel_for(IndexRange(n_part), 2048, [&](const IndexRange range) {
      for (const int64_t p : range) {
        const float3 pos = positions[p];
        float dummy_v = 0.0f;
        float dummy_old = 0.0f;
        float dummy_valid = 0.0f;
        float3 cx(0.0f), cy(0.0f), cz(0.0f);
        sample_mac_g2p_axis(grid,
                            0,
                            pos,
                            grid.vel[0],
                            Span<float>(),
                            settings.transfer_kernel,
                            true,
                            false,
                            dummy_v,
                            dummy_old,
                            cx,
                            dummy_valid);
        sample_mac_g2p_axis(grid,
                            1,
                            pos,
                            grid.vel[1],
                            Span<float>(),
                            settings.transfer_kernel,
                            true,
                            false,
                            dummy_v,
                            dummy_old,
                            cy,
                            dummy_valid);
        sample_mac_g2p_axis(grid,
                            2,
                            pos,
                            grid.vel[2],
                            Span<float>(),
                            settings.transfer_kernel,
                            true,
                            false,
                            dummy_v,
                            dummy_old,
                            cz,
                            dummy_valid);
        particles.apic_cx[p] = cx;
        particles.apic_cy[p] = cy;
        particles.apic_cz[p] = cz;
      }
    });
  }
}

void flip_p2g_transfer(FlipSparseMacGrid &grid,
                       const FlipParticleData &particles,
                       const FlipParticleGridBins &bins,
                       const FlipSolverSettings &settings,
                       const bool has_prev_narrowband_vel)
{
  const int num_tiles = grid.num_tiles;
  const int64_t n_vox = grid.total_voxels();
  if (num_tiles == 0) {
    return;
  }

  const bool blend_nb = settings.enable_narrow_band && has_prev_narrowband_vel;
  if (blend_nb) {
    for (int axis = 0; axis < 3; ++axis) {
      grid.vel_temp[axis].as_mutable_span().copy_from(grid.vel[axis]);
    }
    for (FlipGridScalarChannel &ch : grid.paired_scalars) {
      if (ch.data.size() == n_vox) {
        ch.temp.as_mutable_span().copy_from(ch.data);
      }
    }
    for (FlipGridVec3Channel &ch : grid.paired_vec3s) {
      if (ch.data.size() == n_vox) {
        ch.temp.as_mutable_span().copy_from(ch.data);
      }
    }
  }

  const Span<float3> positions = particles.positions.as_span();
  const Span<float3> velocities = particles.velocities.as_span();
  const int64_t n_part = positions.size();

  const bool use_apic = (settings.velocity_transfer == FlipVelocityTransfer::APIC);
  const bool use_bspline = (settings.transfer_kernel == FlipTransferKernel::QuadraticBSpline);
  const bool has_apic_c = use_apic && (particles.apic_cx.size() == n_part) &&
                          (particles.apic_cy.size() == n_part) &&
                          (particles.apic_cz.size() == n_part);
  const bool has_var_rho = settings.varying_density && (particles.densities.size() == n_part);
  const bool has_droplets = settings.detect_droplets && (particles.droplets.size() == n_part);

  const float dx = grid.dx;
  const float inv_dx = grid.inv_dx;
  const float ref_rho = std::max(settings.density, 1.0e-3f);

  /* Tile-centric deterministic MAC velocity gather (zero atomic contention). */
  for (int axis = 0; axis < 3; ++axis) {
    const int min_di = (axis == 0) ? (use_bspline ? -2 : -1) : -1;
    const int max_di = (axis == 0) ? (use_bspline ? 1 : 0) : 1;
    const int min_dj = (axis == 1) ? (use_bspline ? -2 : -1) : -1;
    const int max_dj = (axis == 1) ? (use_bspline ? 1 : 0) : 1;
    const int min_dk = (axis == 2) ? (use_bspline ? -2 : -1) : -1;
    const int max_dk = (axis == 2) ? (use_bspline ? 1 : 0) : 1;

    const Span<float3> apic_c = (axis == 0) ? particles.apic_cx.as_span() :
                                (axis == 1) ? particles.apic_cy.as_span() :
                                              particles.apic_cz.as_span();

    MutableSpan<float> vel_a = grid.vel[axis].as_mutable_span();
    MutableSpan<float> w_a = grid.p2g_weight[axis].as_mutable_span();
    MutableSpan<uint8_t> valid_a = grid.face_valid[axis].as_mutable_span();

    threading::parallel_for(IndexRange(num_tiles), 4, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int tid = int(t);
        const int64_t base = t << 9;
        for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
          const int64_t vox = base | loc;
          const float3 xf = grid.face_position_world(axis, tid, loc);

          float num = 0.0f;
          float wsum = 0.0f;

          for (int dk = min_dk; dk <= max_dk; ++dk) {
            for (int dj = min_dj; dj <= max_dj; ++dj) {
              for (int di = min_di; di <= max_di; ++di) {
                const int nv = (di == 0 && dj == 0 && dk == 0) ?
                                   int(vox) :
                                   grid.neighbor_voxel(tid, loc, di, dj, dk);
                if (nv < 0 || bins.cell_counts[nv] == 0) {
                  continue;
                }
                for (const int32_t p : bins.particles_in_cell(nv)) {
                  if (has_droplets && particles.droplets[p] >= 0.999f) {
                    continue;
                  }
                  const float3 xp = positions[p];
                  const float3 d_idx = (xp - xf) * inv_dx;
                  const float wx = use_bspline ? kernel_bspline2(d_idx.x) :
                                                 kernel_trilinear(d_idx.x);
                  if (wx <= 0.0f) {
                    continue;
                  }
                  const float wy = use_bspline ? kernel_bspline2(d_idx.y) :
                                                 kernel_trilinear(d_idx.y);
                  if (wy <= 0.0f) {
                    continue;
                  }
                  const float wz = use_bspline ? kernel_bspline2(d_idx.z) :
                                                 kernel_trilinear(d_idx.z);
                  const float k_w = wx * wy * wz;
                  if (k_w <= 0.0f) {
                    continue;
                  }

                  const float mass = (has_var_rho && particles.densities[p] > 1.0e-3f) ?
                                         (particles.densities[p] / ref_rho) :
                                         1.0f;
                  const float mw = mass * k_w;
                  float v_contrib = velocities[p][axis];
                  if (has_apic_c) {
                    v_contrib += math::dot(apic_c[p], xf - xp);
                  }
                  num += mw * v_contrib;
                  wsum += mw;
                }
              }
            }
          }

          w_a[vox] = wsum;
          if (wsum > 1.0e-7f) {
            vel_a[vox] = num / wsum;
            valid_a[vox] = 1;
          }
          else {
            vel_a[vox] = 0.0f;
            valid_a[vox] = 0;
          }
        }
      }
    });
  }

  /* Fill 2-cell near-surface gaps via wavefront extrapolation before Narrow-Band blend. */
  flip_extrapolate_mac_velocity(grid, 2, false);

  /* Smoothly blend particle MAC velocity (outer narrow band) with Eulerian interior `vel_temp`. */
  if (blend_nb) {
    const float W = std::max(1.5f, settings.narrow_band_width);
    for (int axis = 0; axis < 3; ++axis) {
      const int di = -int(axis == 0);
      const int dj = -int(axis == 1);
      const int dk = -int(axis == 2);
      MutableSpan<float> vel_a = grid.vel[axis].as_mutable_span();
      const Span<float> temp_a = grid.vel_temp[axis].as_span();
      MutableSpan<uint8_t> valid_a = grid.face_valid[axis].as_mutable_span();

      threading::parallel_for(IndexRange(num_tiles), 8, [&](const IndexRange range) {
        for (const int64_t t : range) {
          const int tid = int(t);
          const int64_t base = t << 9;
          for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
            const int64_t vox = base | loc;
            const int nv_neg = grid.neighbor_voxel(tid, loc, di, dj, dk);
            const float phi_p = grid.phi_surface[vox];
            const float phi_m = (nv_neg >= 0) ? grid.phi_surface[nv_neg] : phi_p;
            const float phi_face = 0.5f * (phi_p + phi_m);

            if (phi_face < -W * dx) {
              vel_a[vox] = temp_a[vox];
              valid_a[vox] = 1;
            }
            else if (phi_face < -(W - 1.0f) * dx) {
              const float gamma = smoothstep_f(-W * dx, -(W - 1.0f) * dx, phi_face);
              if (valid_a[vox] != 0) {
                vel_a[vox] = gamma * vel_a[vox] + (1.0f - gamma) * temp_a[vox];
              }
              else {
                vel_a[vox] = temp_a[vox];
                valid_a[vox] = 1;
              }
            }
            else if (phi_face < 0.0f && valid_a[vox] == 0) {
              vel_a[vox] = temp_a[vox];
              valid_a[vox] = 1;
            }
          }
        }
      });
    }
  }

  /* Transfer per-particle physical & paired Narrow-Band attributes to cell centers. */
  if (settings.varying_density && particles.densities.size() == n_part) {
    Array<float> prev_dens;
    if (blend_nb) {
      prev_dens = grid.density;
    }
    transfer_cell_scalar_p2g(grid,
                             bins,
                             positions,
                             particles.densities.as_span(),
                             settings.transfer_kernel,
                             grid.density.as_mutable_span(),
                             prev_dens.as_span(),
                             blend_nb,
                             settings.narrow_band_width,
                             ref_rho);
  }
  else {
    grid.density.fill(ref_rho);
  }

  if (settings.varying_viscosity && particles.viscosities.size() == n_part) {
    Array<float> prev_visc;
    if (blend_nb) {
      prev_visc = grid.viscosity;
    }
    transfer_cell_scalar_p2g(grid,
                             bins,
                             positions,
                             particles.viscosities.as_span(),
                             settings.transfer_kernel,
                             grid.viscosity.as_mutable_span(),
                             prev_visc.as_span(),
                             blend_nb,
                             settings.narrow_band_width,
                             std::max(0.0f, settings.viscosity));
  }
  else {
    grid.viscosity.fill(std::max(0.0f, settings.viscosity));
  }

  if (particles.divergences.size() == n_part) {
    transfer_cell_scalar_p2g(grid,
                             bins,
                             positions,
                             particles.divergences.as_span(),
                             settings.transfer_kernel,
                             grid.goal_divergence.as_mutable_span(),
                             Span<float>(),
                             false,
                             settings.narrow_band_width,
                             0.0f);
  }
  else {
    grid.goal_divergence.fill(0.0f);
  }

  for (int64_t c = 0; c < grid.paired_scalars.size() && c < particles.paired_float_channels.size();
       ++c)
  {
    FlipGridScalarChannel &gch = grid.paired_scalars[c];
    const FlipCustomFloatChannel &pch = particles.paired_float_channels[c];
    if (pch.values.size() != n_part) {
      continue;
    }
    transfer_cell_scalar_p2g(grid,
                             bins,
                             positions,
                             pch.values.as_span(),
                             settings.transfer_kernel,
                             gch.data.as_mutable_span(),
                             gch.temp.as_span(),
                             blend_nb,
                             settings.narrow_band_width,
                             gch.background);
  }

  for (int64_t c = 0; c < grid.paired_vec3s.size() && c < particles.paired_vec3_channels.size();
       ++c)
  {
    FlipGridVec3Channel &gch = grid.paired_vec3s[c];
    const FlipCustomVec3Channel &pch = particles.paired_vec3_channels[c];
    if (pch.values.size() != n_part) {
      continue;
    }
    transfer_cell_vec3_p2g(grid,
                           bins,
                           positions,
                           pch.values.as_span(),
                           settings.transfer_kernel,
                           gch.data.as_mutable_span(),
                           gch.temp.as_span(),
                           blend_nb,
                           settings.narrow_band_width,
                           gch.background);
  }

  /* Always stash pre-solve MAC velocity (used for FLIP delta and APIC delta-extrapolation). */
  for (int axis = 0; axis < 3; ++axis) {
    grid.vel_old[axis].as_mutable_span().copy_from(grid.vel[axis]);
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Vorticity Confinement
 * \{ */

void flip_apply_vorticity_confinement(FlipSparseMacGrid &grid,
                                      const float confinement_strength,
                                      const float substep_dt)
{
  const int num_tiles = grid.num_tiles;
  const int64_t n_vox = grid.total_voxels();
  if (num_tiles == 0 || confinement_strength <= 0.0f || substep_dt <= 0.0f) {
    return;
  }

  const float dx = grid.dx;
  const float inv_2dx = 0.5f * grid.inv_dx;

  Array<float3> cell_vel(n_vox, float3(0.0f));
  Array<float3> curl(n_vox, float3(0.0f));
  Array<float> curl_mag(n_vox, 0.0f);
  Array<float3> force_vc(n_vox, float3(0.0f));

  /* Pass 1: Average MAC faces to cell centers. */
  threading::parallel_for(IndexRange(num_tiles), 8, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int tid = int(t);
      const int64_t base = t << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t vox = base | loc;
        const int u_hi = grid.upper_face_index(0, tid, loc);
        const int v_hi = grid.upper_face_index(1, tid, loc);
        const int w_hi = grid.upper_face_index(2, tid, loc);
        const float uc = 0.5f * (grid.vel[0][vox] + ((u_hi >= 0) ? grid.vel[0][u_hi] : grid.vel[0][vox]));
        const float vc = 0.5f * (grid.vel[1][vox] + ((v_hi >= 0) ? grid.vel[1][v_hi] : grid.vel[1][vox]));
        const float wc = 0.5f * (grid.vel[2][vox] + ((w_hi >= 0) ? grid.vel[2][w_hi] : grid.vel[2][vox]));
        cell_vel[vox] = float3(uc, vc, wc);
      }
    }
  });

  /* Pass 2: Central-difference curl omega = curl(u) and magnitude |omega|. */
  threading::parallel_for(IndexRange(num_tiles), 8, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int tid = int(t);
      const int64_t base = t << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t vox = base | loc;
        const int xm = grid.neighbor_voxel(tid, loc, -1, 0, 0);
        const int xp = grid.neighbor_voxel(tid, loc, 1, 0, 0);
        const int ym = grid.neighbor_voxel(tid, loc, 0, -1, 0);
        const int yp = grid.neighbor_voxel(tid, loc, 0, 1, 0);
        const int zm = grid.neighbor_voxel(tid, loc, 0, 0, -1);
        const int zp = grid.neighbor_voxel(tid, loc, 0, 0, 1);

        const float3 vc = cell_vel[vox];
        const float3 v_xm = (xm >= 0) ? cell_vel[xm] : vc;
        const float3 v_xp = (xp >= 0) ? cell_vel[xp] : vc;
        const float3 v_ym = (ym >= 0) ? cell_vel[ym] : vc;
        const float3 v_yp = (yp >= 0) ? cell_vel[yp] : vc;
        const float3 v_zm = (zm >= 0) ? cell_vel[zm] : vc;
        const float3 v_zp = (zp >= 0) ? cell_vel[zp] : vc;

        const float dw_dy = (v_yp.z - v_ym.z) * inv_2dx;
        const float dv_dz = (v_zp.y - v_zm.y) * inv_2dx;
        const float du_dz = (v_zp.x - v_zm.x) * inv_2dx;
        const float dw_dx = (v_xp.z - v_xm.z) * inv_2dx;
        const float dv_dx = (v_xp.y - v_xm.y) * inv_2dx;
        const float du_dy = (v_yp.x - v_ym.x) * inv_2dx;

        const float3 w_vec(dw_dy - dv_dz, du_dz - dw_dx, dv_dx - du_dy);
        curl[vox] = w_vec;
        curl_mag[vox] = math::length(w_vec);
      }
    }
  });

  /* Pass 3: Interior confinement impulse f = eps * dx * (N x omega) * dt. */
  const float scale = confinement_strength * dx * substep_dt;
  threading::parallel_for(IndexRange(num_tiles), 8, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int tid = int(t);
      const int64_t base = t << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t vox = base | loc;
        if (grid.phi_surface[vox] >= -dx || grid.phi_solid[vox] <= 0.0f) {
          continue;
        }
        const int xm = grid.neighbor_voxel(tid, loc, -1, 0, 0);
        const int xp = grid.neighbor_voxel(tid, loc, 1, 0, 0);
        const int ym = grid.neighbor_voxel(tid, loc, 0, -1, 0);
        const int yp = grid.neighbor_voxel(tid, loc, 0, 1, 0);
        const int zm = grid.neighbor_voxel(tid, loc, 0, 0, -1);
        const int zp = grid.neighbor_voxel(tid, loc, 0, 0, 1);

        const float mc = curl_mag[vox];
        const float3 eta(((xp >= 0 ? curl_mag[xp] : mc) - (xm >= 0 ? curl_mag[xm] : mc)) * inv_2dx,
                         ((yp >= 0 ? curl_mag[yp] : mc) - (ym >= 0 ? curl_mag[ym] : mc)) * inv_2dx,
                         ((zp >= 0 ? curl_mag[zp] : mc) - (zm >= 0 ? curl_mag[zm] : mc)) * inv_2dx);
        const float eta_len = math::length(eta);
        if (eta_len > 1.0e-6f) {
          const float3 N = eta / eta_len;
          force_vc[vox] = scale * math::cross(N, curl[vox]);
        }
      }
    }
  });

  /* Pass 4: Average confinement impulse onto valid MAC faces. */
  for (int axis = 0; axis < 3; ++axis) {
    const int di = -int(axis == 0);
    const int dj = -int(axis == 1);
    const int dk = -int(axis == 2);
    MutableSpan<float> vel_a = grid.vel[axis].as_mutable_span();
    const Span<uint8_t> valid_a = grid.face_valid[axis].as_span();

    threading::parallel_for(IndexRange(num_tiles), 8, [&](const IndexRange range) {
      for (const int64_t t : range) {
        const int tid = int(t);
        const int64_t base = t << 9;
        for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
          const int64_t vox = base | loc;
          if (valid_a[vox] == 0) {
            continue;
          }
          const int nv_neg = grid.neighbor_voxel(tid, loc, di, dj, dk);
          const float f_p = force_vc[vox][axis];
          const float f_m = (nv_neg >= 0) ? force_vc[nv_neg][axis] : f_p;
          vel_a[vox] += 0.5f * (f_p + f_m);
        }
      }
    });
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Stage 04a: Unconstrained Single-Pass Reseeding, Sinks & Boundary Emission
 * \{ */

void flip_reseed_and_source_particles(FlipSparseMacGrid &grid,
                                      FlipParticleData &particles,
                                      FlipParticleGridBins &bins,
                                      const FlipSolverSettings &settings,
                                      const uint32_t step_seed,
                                      FlipSolverStats *stats)
{
  const int num_tiles = grid.num_tiles;
  const int64_t n_vox = grid.total_voxels();
  if (num_tiles == 0) {
    return;
  }

  const bool has_source = grid.has_boundary_volumes && !grid.phi_source.is_empty();
  const bool has_sink = grid.has_boundary_volumes && !grid.phi_sink.is_empty();
  const bool has_velsurface = grid.has_boundary_volumes && !grid.phi_velsurface.is_empty();
  const bool has_guiding = grid.has_boundary_volumes && !grid.phi_guidingsurface.is_empty();
  const bool has_pressuresurface = grid.has_boundary_volumes &&
                                   !grid.phi_pressuresurface.is_empty();

  if (!settings.reseeding && !settings.enable_narrow_band && !has_source && !has_sink) {
    return;
  }

  const float dx = grid.dx;
  const float dp = settings.effective_particle_spacing();
  const float W = std::max(1.5f, settings.narrow_band_width);

  /* Step 1: Particle deletion (sinks, Narrow-Band deep interior, and over-populated cells). */
  int64_t killed_sink_count = 0;
  int64_t culled_count = 0;
  const int64_t old_n = particles.positions.size();
  if (old_n > 0) {
    Array<uint8_t> keep(old_n, 1);
    std::atomic<int64_t> sink_dead{0};
    std::atomic<int64_t> nb_dead{0};

    if (has_sink || settings.enable_narrow_band) {
      const float nb_cull_depth = -(W + 0.5f) * dx;
      threading::parallel_for(IndexRange(old_n), 4096, [&](const IndexRange range) {
        int64_t local_sink = 0;
        int64_t local_nb = 0;
        for (const int64_t p : range) {
          const float3 pos = particles.positions[p];
          if (has_sink && grid.sample_cell_scalar(grid.phi_sink, pos, dx) < 0.0f) {
            keep[p] = 0;
            ++local_sink;
            continue;
          }
          if (settings.enable_narrow_band &&
              grid.sample_cell_scalar(grid.phi_surface, pos, dx) < nb_cull_depth)
          {
            keep[p] = 0;
            ++local_nb;
          }
        }
        if (local_sink > 0) {
          sink_dead.fetch_add(local_sink, std::memory_order_relaxed);
        }
        if (local_nb > 0) {
          nb_dead.fetch_add(local_nb, std::memory_order_relaxed);
        }
      });
    }

    std::atomic<int64_t> overpop_culled{0};
    if (settings.reseeding) {
      const bool has_ids = (particles.ids.size() == old_n);
      const bool has_droplets = settings.detect_droplets && (particles.droplets.size() == old_n);
      threading::parallel_for(IndexRange(num_tiles), 8, [&](const IndexRange range) {
        int64_t local_culled = 0;
        Vector<std::pair<uint32_t, int32_t>> ranked;
        for (const int64_t t : range) {
          const int tid = int(t);
          const int64_t base = t << 9;
          for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
            const int64_t vox = base | loc;
            if (bins.cell_counts[vox] <= settings.target_particles_per_cell) {
              continue;
            }
            const bool is_src = has_source && !grid.phi_source.is_empty() &&
                                grid.phi_source[vox] < 0.0f;
            if (!is_src && grid.phi_surface[vox] >= -0.1f * dx) {
              continue;
            }
            const int goal_ppc = compute_cell_goal_ppc(grid, tid, loc, settings);
            if (goal_ppc <= 0) {
              continue;
            }
            const int cull_limit = std::max(2 * settings.max_particles_per_cell, 2 * goal_ppc);
            const Span<int32_t> plist = bins.particles_in_cell(int(vox));

            int surviving = 0;
            for (const int32_t p : plist) {
              if (keep[p] != 0) {
                ++surviving;
              }
            }
            if (surviving <= cull_limit) {
              continue;
            }

            int gi, gj, gk;
            grid.voxel_global_coord(tid, loc, gi, gj, gk);
            const uint32_t cell_hash = hash_u32(uint32_t(gi * 73856093) ^ uint32_t(gj * 19349663) ^
                                                uint32_t(gk * 83492791) ^ step_seed);

            ranked.clear();
            int protected_count = 0;
            for (const int32_t p : plist) {
              if (keep[p] == 0) {
                continue;
              }
              if (has_droplets && particles.droplets[p] > 0.5f) {
                ++protected_count;
                continue;
              }
              const uint32_t pid = has_ids ? uint32_t(particles.ids[p] & 0xffffffffu) : uint32_t(p);
              ranked.append({hash_u32(pid ^ cell_hash), p});
            }
            const int allowed_ranked = std::max(0, cull_limit - protected_count);
            if (int(ranked.size()) > allowed_ranked) {
              std::sort(ranked.begin(), ranked.end());
              for (int i = allowed_ranked; i < int(ranked.size()); ++i) {
                keep[ranked[i].second] = 0;
                ++local_culled;
              }
            }
          }
        }
        if (local_culled > 0) {
          overpop_culled.fetch_add(local_culled, std::memory_order_relaxed);
        }
      });
    }

    killed_sink_count = sink_dead.load(std::memory_order_relaxed);
    culled_count = nb_dead.load(std::memory_order_relaxed) +
                   overpop_culled.load(std::memory_order_relaxed);
    if (killed_sink_count > 0 || culled_count > 0) {
      compact_particle_data(particles, keep);
      bins.build(grid, particles.positions.as_span());
    }
  }

  /* Step 2: Determine per-cell spawn quotas and boundary emitter flags. */
  Array<int32_t> spawn_quota(n_vox, 0);
  Array<uint8_t> cell_is_emitter(n_vox, 0);

  threading::parallel_for(IndexRange(num_tiles), 8, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int tid = int(t);
      const int64_t base = t << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t vox = base | loc;
        if (grid.phi_solid[vox] <= 0.02f * dx || grid.domain_sdf_at_cell(tid, loc) > 0.0f) {
          continue;
        }
        if (has_sink && grid.phi_sink[vox] < 0.0f) {
          continue;
        }
        const int goal_ppc = compute_cell_goal_ppc(grid, tid, loc, settings);
        if (goal_ppc <= 0) {
          continue;
        }
        const int cur_cnt = bins.cell_counts[vox];
        if (cur_cnt >= goal_ppc) {
          continue;
        }

        /* Case A: Active FLIP Boundary source emitter. */
        if (has_source && grid.phi_source[vox] < 0.0f) {
          const bool is_vel_bnd = (has_velsurface && grid.phi_velsurface[vox] < 0.0f) ||
                                  (has_guiding && grid.phi_guidingsurface[vox] < 0.0f);
          const bool has_bpress = !grid.boundary_pressure_cell.is_empty();
          const bool is_press_bnd = !is_vel_bnd && has_pressuresurface &&
                                    (grid.phi_pressuresurface[vox] < 2.5f * dx) &&
                                    (!has_bpress || grid.boundary_pressure_cell[vox] > 0.0f ||
                                     grid.phi_pressuresurface[vox] < 0.0f);
          bool allow_emit = false;
          if (is_vel_bnd) {
            allow_emit = true;
          }
          else if (is_press_bnd) {
            const float p_target = has_bpress ? grid.boundary_pressure_cell[vox] : 0.0f;
            float p_local = -1.0f;
            if (!grid.dof_index.is_empty() && grid.dof_index[vox] >= 0) {
              p_local = grid.pressure[vox];
            }
            else if (!grid.dof_index.is_empty()) {
              float p_sum = 0.0f;
              int p_cnt = 0;
              for (int dk = -1; dk <= 1; ++dk) {
                for (int dj = -1; dj <= 1; ++dj) {
                  for (int di = -1; di <= 1; ++di) {
                    if (di == 0 && dj == 0 && dk == 0) {
                      continue;
                    }
                    const int nv = grid.neighbor_voxel(tid, loc, di, dj, dk);
                    if (nv >= 0 && grid.dof_index[nv] >= 0) {
                      p_sum += grid.pressure[nv];
                      ++p_cnt;
                    }
                  }
                }
              }
              if (p_cnt > 0) {
                p_local = p_sum / float(p_cnt);
              }
            }
            allow_emit = (p_local <= p_target * 1.02f + 1.0e-3f);
          }
          else {
            allow_emit = (grid.phi_surface[vox] > -0.25f * dx);
          }
          if (allow_emit) {
            spawn_quota[vox] = goal_ppc - cur_cnt;
            cell_is_emitter[vox] = is_vel_bnd ? 1 : 2;
            continue;
          }
        }

        /* Case B: Interior / Narrow-Band reseeding. */
        if (settings.reseeding) {
          const float phi = grid.phi_surface[vox];
          const float nb_sink = phi + W * dx;
          const bool in_nb_or_full = (!settings.enable_narrow_band || nb_sink >= 0.0f);
          if (!in_nb_or_full || phi >= -0.25f * dx) {
            continue;
          }
          const int min_thresh = std::min(settings.min_particles_per_cell,
                                          std::max(1, int(std::ceil(0.5f * float(goal_ppc)))));
          const bool exposed_nb_gap = settings.enable_narrow_band &&
                                      (std::max({phi, -nb_sink, -grid.phi_nb_particles[vox]}) <
                                       0.0f);
          if ((phi < -0.5f * dx && cur_cnt < min_thresh) ||
              (exposed_nb_gap && phi < -0.25f * dx))
          {
            spawn_quota[vox] = goal_ppc - cur_cnt;
          }
        }
      }
    }
  });

  /* Collect active spawning voxels deterministically. */
  Vector<int32_t> spawn_voxels;
  int64_t total_quota = 0;
  for (int64_t v = 0; v < n_vox; ++v) {
    if (spawn_quota[v] > 0) {
      spawn_voxels.append(int32_t(v));
      total_quota += spawn_quota[v];
    }
  }

  int64_t seeded_count = 0;
  const int64_t cur_n = particles.positions.size();
  const int64_t max_allowed_new = std::max<int64_t>(0, int64_t(settings.max_particles_cap) - cur_n);

  if (total_quota > 0 && max_allowed_new > 0) {
    struct SpawnedParticle {
      float3 pos;
      float3 vel;
      float3 apic_cx;
      float3 apic_cy;
      float3 apic_cz;
      int32_t source_index;
      float viscosity;
      float density;
    };

    Array<Vector<SpawnedParticle>> per_cell_births(spawn_voxels.size());
    const float min_sep_sq = (0.45f * dp) * (0.45f * dp);
    const float ref_rho = std::max(settings.density, 1.0e-3f);
    const bool use_apic = (settings.velocity_transfer == FlipVelocityTransfer::APIC);
    const bool has_source_indices = (particles.source_indices.size() == cur_n);

    threading::parallel_for(IndexRange(spawn_voxels.size()), 64, [&](const IndexRange range) {
      for (const int64_t si : range) {
        const int32_t vox = spawn_voxels[si];
        const int tid = vox >> 9;
        const int loc = vox & 511;
        const int quota = spawn_quota[vox];
        const uint8_t emitter_mode = cell_is_emitter[vox];
        const bool is_emitter = (emitter_mode != 0);

        int gi, gj, gk;
        grid.voxel_global_coord(tid, loc, gi, gj, gk);
        const float3 cell_min = grid.origin + float3(float(gi), float(gj), float(gk)) * dx;
        const uint32_t cell_hash = hash_u32(uint32_t(gi * 73856093) ^ uint32_t(gj * 19349663) ^
                                            uint32_t(gk * 83492791) ^ step_seed);

        /* Stratified sub-cell lattice dimensions matching GPU kernel (`k_reseed_emit_particles`). */
        const int sx = (quota > 8) ? 3 : 2;
        const int sy = 2;
        const int sz = 2;
        const int total_slots = sx * sy * sz;
        const Span<int32_t> existing = bins.particles_in_cell(vox);
        Vector<SpawnedParticle> &births = per_cell_births[si];
        births.reserve(quota);

        for (int s = 0; s < quota; ++s) {
          float3 cand = cell_min + float3(0.5f * dx);
          bool accepted = false;
          for (int trial = 0; trial < 8; ++trial) {
            const int slot = (s + trial) % total_slots;
            const int lx = slot % sx;
            const int ly = (slot / sx) % sy;
            const int lz = slot / (sx * sy);

            const uint32_t rseed = cell_hash ^ uint32_t((s * 31 + trial * 17) * 2654435761u);
            auto rand01 = [](const uint32_t sd) -> float {
              return float(hash_u32(sd) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
            };
            const float jx = 0.15f + 0.70f * rand01(rseed + 1u);
            const float jy = 0.15f + 0.70f * rand01(rseed + 2u);
            const float jz = 0.15f + 0.70f * rand01(rseed + 3u);

            const float3 try_pos = cell_min + float3((float(lx) + jx) / float(sx),
                                                     (float(ly) + jy) / float(sy),
                                                     (float(lz) + jz) / float(sz)) *
                                                  dx;

            if (grid.sample_cell_scalar(grid.phi_solid, try_pos, dx) <= 0.02f * dx) {
              continue;
            }
            if (grid.domain_sdf_at_world(try_pos) > 0.0f) {
              continue;
            }
            if (is_emitter) {
              if (grid.sample_cell_scalar(grid.phi_source, try_pos, dx) >= 0.0f) {
                continue;
              }
            }
            else {
              if (grid.sample_cell_scalar(grid.phi_surface, try_pos, dx) >= -0.25f * dx) {
                continue;
              }
            }

            bool too_close = false;
            for (const int32_t ep : existing) {
              if (math::distance_squared(try_pos, particles.positions[ep]) < min_sep_sq) {
                too_close = true;
                break;
              }
            }
            if (!too_close) {
              for (const SpawnedParticle &bp : births) {
                if (math::distance_squared(try_pos, bp.pos) < min_sep_sq) {
                  too_close = true;
                  break;
                }
              }
            }
            if (!too_close) {
              cand = try_pos;
              accepted = true;
              break;
            }
            if (trial == 7) {
              cand = try_pos;
              accepted = true;
            }
          }
          if (!accepted) {
            continue;
          }

          /* Inherit `source_index` from nearest existing particle in 3x3x3 neighborhood. */
          int32_t inherited_src = -1;
          if (has_source_indices) {
            float best_d2 = std::numeric_limits<float>::max();
            for (int dk = -1; dk <= 1; ++dk) {
              for (int dj = -1; dj <= 1; ++dj) {
                for (int di = -1; di <= 1; ++di) {
                  const int nv = (di == 0 && dj == 0 && dk == 0) ?
                                     vox :
                                     grid.neighbor_voxel(tid, loc, di, dj, dk);
                  if (nv < 0 || bins.cell_counts[nv] == 0) {
                    continue;
                  }
                  for (const int32_t ep : bins.particles_in_cell(nv)) {
                    const float d2 = math::distance_squared(cand, particles.positions[ep]);
                    if (d2 < best_d2) {
                      best_d2 = d2;
                      inherited_src = particles.source_indices[ep];
                    }
                  }
                }
              }
            }
          }

          SpawnedParticle sp;
          sp.pos = cand;
          sp.source_index = inherited_src;
          sp.viscosity = grid.sample_cell_scalar(
              grid.viscosity, cand, std::max(0.0f, settings.viscosity));
          sp.density = grid.sample_cell_scalar(grid.density, cand, ref_rho);
          sp.apic_cx = float3(0.0f);
          sp.apic_cy = float3(0.0f);
          sp.apic_cz = float3(0.0f);

          if (emitter_mode == 1) {
            sp.vel = grid.sample_cell_vec3(
                grid.boundary_vel_cell, cand, grid.sample_mac_velocity(cand));
          }
          else {
            float dummy_old = 0.0f;
            float valid_x = 0.0f;
            float valid_y = 0.0f;
            float valid_z = 0.0f;
            sample_mac_g2p_axis(grid,
                                0,
                                cand,
                                grid.vel[0],
                                Span<float>(),
                                settings.transfer_kernel,
                                use_apic,
                                false,
                                sp.vel.x,
                                dummy_old,
                                sp.apic_cx,
                                valid_x);
            sample_mac_g2p_axis(grid,
                                1,
                                cand,
                                grid.vel[1],
                                Span<float>(),
                                settings.transfer_kernel,
                                use_apic,
                                false,
                                sp.vel.y,
                                dummy_old,
                                sp.apic_cy,
                                valid_y);
            sample_mac_g2p_axis(grid,
                                2,
                                cand,
                                grid.vel[2],
                                Span<float>(),
                                settings.transfer_kernel,
                                use_apic,
                                false,
                                sp.vel.z,
                                dummy_old,
                                sp.apic_cz,
                                valid_z);
            if (emitter_mode == 2 && std::min({valid_x, valid_y, valid_z}) <= 1.0e-4f) {
              sp.vel = grid.sample_cell_vec3(grid.boundary_vel_cell, cand, sp.vel);
              sp.apic_cx = float3(0.0f);
              sp.apic_cy = float3(0.0f);
              sp.apic_cz = float3(0.0f);
            }
          }
          births.append(sp);
        }
      }
    });

    /* Count accepted births and append deterministically with monotonic IDs. */
    int64_t accepted_total = 0;
    for (const Vector<SpawnedParticle> &births : per_cell_births) {
      accepted_total += births.size();
    }
    accepted_total = std::min(accepted_total, max_allowed_new);

    if (accepted_total > 0) {
      const int64_t new_n = cur_n + accepted_total;
      const float default_r = 0.5f * dp * std::max(settings.particle_radius_scale, 0.25f);
      const bool sync_ids = settings.enable_id || (particles.ids.size() == cur_n && cur_n > 0);
      const bool sync_src = (particles.source_indices.size() == cur_n);
      const bool sync_apic = use_apic || (particles.apic_cx.size() == cur_n && cur_n > 0);
      const bool sync_radii = (particles.radii.size() == cur_n && cur_n > 0);
      const bool sync_age = settings.enable_age || (particles.ages.size() == cur_n && cur_n > 0);
      const bool sync_life = (particles.lives.size() == cur_n && cur_n > 0);
      const bool sync_vort = settings.enable_vorticity ||
                             (particles.vorticities.size() == cur_n && cur_n > 0);
      const bool sync_visc = settings.varying_viscosity ||
                             (particles.viscosities.size() == cur_n && cur_n > 0);
      const bool sync_dens = settings.varying_density ||
                             (particles.densities.size() == cur_n && cur_n > 0);
      const bool sync_div = (particles.divergences.size() == cur_n && cur_n > 0);
      const bool sync_drop = settings.detect_droplets ||
                             (particles.droplets.size() == cur_n && cur_n > 0);
      const bool sync_under = (particles.underresolved.size() == cur_n && cur_n > 0);
      const bool sync_ball = (particles.ballistics.size() == cur_n && cur_n > 0);
      const bool sync_rest = settings.enable_rest || (particles.rest.size() == cur_n && cur_n > 0);
      const bool sync_rest2 = (settings.enable_rest && settings.dual_rest) ||
                              (particles.rest2.size() == cur_n && cur_n > 0);

      particles.positions.reserve(new_n);
      particles.velocities.reserve(new_n);
      if (sync_ids) {
        if (particles.ids.size() != cur_n) {
          particles.ids.resize(cur_n);
          for (int64_t i = 0; i < cur_n; ++i) {
            particles.ids[i] = particles.next_id++;
          }
        }
        particles.ids.reserve(new_n);
      }
      if (sync_src) {
        particles.source_indices.reserve(new_n);
      }
      if (sync_apic) {
        particles.apic_cx.resize(cur_n, float3(0.0f));
        particles.apic_cy.resize(cur_n, float3(0.0f));
        particles.apic_cz.resize(cur_n, float3(0.0f));
        particles.apic_cx.reserve(new_n);
        particles.apic_cy.reserve(new_n);
        particles.apic_cz.reserve(new_n);
      }
      if (sync_radii) {
        particles.radii.reserve(new_n);
      }
      if (sync_age) {
        particles.ages.resize(cur_n, 0.0f);
        particles.ages.reserve(new_n);
      }
      if (sync_life) {
        particles.lives.reserve(new_n);
      }
      if (sync_vort) {
        particles.vorticities.resize(cur_n, 0.0f);
        particles.vorticities.reserve(new_n);
      }
      if (sync_visc) {
        particles.viscosities.resize(cur_n, std::max(0.0f, settings.viscosity));
        particles.viscosities.reserve(new_n);
      }
      if (sync_dens) {
        particles.densities.resize(cur_n, ref_rho);
        particles.densities.reserve(new_n);
      }
      if (sync_div) {
        particles.divergences.reserve(new_n);
      }
      if (sync_drop) {
        particles.droplets.resize(cur_n, 0.0f);
        particles.droplets.reserve(new_n);
      }
      if (sync_under) {
        particles.underresolved.reserve(new_n);
      }
      if (sync_ball) {
        particles.ballistics.reserve(new_n);
      }
      if (sync_rest) {
        particles.rest.resize(cur_n);
        particles.rest.reserve(new_n);
      }
      if (sync_rest2) {
        particles.rest2.resize(cur_n);
        particles.rest2.reserve(new_n);
      }
      for (FlipCustomFloatChannel &ch : particles.paired_float_channels) {
        if (ch.values.size() == cur_n) {
          ch.values.reserve(new_n);
        }
      }
      for (FlipCustomVec3Channel &ch : particles.paired_vec3_channels) {
        if (ch.values.size() == cur_n) {
          ch.values.reserve(new_n);
        }
      }

      for (const Vector<SpawnedParticle> &births : per_cell_births) {
        for (const SpawnedParticle &sp : births) {
          if (seeded_count >= accepted_total) {
            break;
          }
          particles.positions.append(sp.pos);
          particles.velocities.append(sp.vel);
          if (sync_ids) {
            particles.ids.append(particles.next_id++);
          }
          if (sync_src) {
            particles.source_indices.append(sp.source_index);
          }
          if (sync_apic) {
            particles.apic_cx.append(sp.apic_cx);
            particles.apic_cy.append(sp.apic_cy);
            particles.apic_cz.append(sp.apic_cz);
          }
          if (sync_radii) {
            particles.radii.append(default_r);
          }
          if (sync_age) {
            particles.ages.append(0.0f);
          }
          if (sync_life) {
            particles.lives.append(100.0f);
          }
          if (sync_vort) {
            particles.vorticities.append(0.0f);
          }
          if (sync_visc) {
            particles.viscosities.append(sp.viscosity);
          }
          if (sync_dens) {
            particles.densities.append(sp.density);
          }
          if (sync_div) {
            particles.divergences.append(0.0f);
          }
          if (sync_drop) {
            particles.droplets.append(0.0f);
          }
          if (sync_under) {
            particles.underresolved.append(0.0f);
          }
          if (sync_ball) {
            particles.ballistics.append(0.0f);
          }
          if (sync_rest) {
            particles.rest.append(sp.pos);
          }
          if (sync_rest2) {
            particles.rest2.append(sp.pos);
          }
          for (int64_t c = 0; c < particles.paired_float_channels.size(); ++c) {
            if (particles.paired_float_channels[c].values.size() == cur_n + seeded_count) {
              const float val = (c < grid.paired_scalars.size()) ?
                                    grid.sample_cell_scalar(grid.paired_scalars[c].data,
                                                            sp.pos,
                                                            grid.paired_scalars[c].background) :
                                    0.0f;
              particles.paired_float_channels[c].values.append(val);
            }
          }
          for (int64_t c = 0; c < particles.paired_vec3_channels.size(); ++c) {
            if (particles.paired_vec3_channels[c].values.size() == cur_n + seeded_count) {
              const float3 val = (c < grid.paired_vec3s.size()) ?
                                     grid.sample_cell_vec3(grid.paired_vec3s[c].data,
                                                           sp.pos,
                                                           grid.paired_vec3s[c].background) :
                                     float3(0.0f);
              particles.paired_vec3_channels[c].values.append(val);
            }
          }
          ++seeded_count;
        }
        if (seeded_count >= accepted_total) {
          break;
        }
      }

      bins.build(grid, particles.positions.as_span());
    }
  }

  if (stats != nullptr) {
    stats->particles_killed_sink += int(killed_sink_count);
    stats->particles_culled += int(culled_count);
    stats->particles_seeded += int(seeded_count);
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Stage 04b–04d: Droplets, Under-Resolved, MAC APIC/FLIP G2P & Vorticity
 * \{ */

void flip_g2p_and_attributes(const FlipSparseMacGrid &grid,
                             FlipParticleData &particles,
                             const FlipParticleGridBins &bins,
                             const FlipSolverSettings &settings,
                             const float substep_dt,
                             FlipSolverStats *stats)
{
  int64_t n = particles.positions.size();
  if (n == 0 || grid.num_tiles == 0) {
    return;
  }

  /* Stage 04b: Droplet density classification & KillOnDetection / KillAtFluid behavior. */
  if (settings.detect_droplets) {
    if (particles.droplets.size() != n) {
      particles.droplets.resize(n, 0.0f);
    }
    const int64_t n_vox = grid.total_voxels();
    Array<float> cell_rel_density(n_vox, 0.0f);
    const float dp = settings.effective_particle_spacing();
    const float gs = (dp > 1.0e-6f) ? (grid.dx / dp) : std::max(settings.grid_scale, 1.0f);
    const float nat_ppc = std::max(1.0f, gs * gs * gs);
    const float ref_ppc = settings.reseeding ?
                              std::min(std::max(1.0f, float(settings.target_particles_per_cell)),
                                       nat_ppc) :
                              nat_ppc;
    const float norm_3x3x3 = 6.0f * ref_ppc;

    threading::parallel_for(IndexRange(grid.num_tiles), 64, [&](const IndexRange t_range) {
      for (const int64_t tid_i : t_range) {
        const int tid = int(tid_i);
        const int base = tid * 512;
        for (int loc = 0; loc < 512; ++loc) {
          const int v = base + loc;
          int sum_27 = 0;
          for (int dk = -1; dk <= 1; ++dk) {
            for (int dj = -1; dj <= 1; ++dj) {
              for (int di = -1; di <= 1; ++di) {
                const int nv = (di == 0 && dj == 0 && dk == 0) ?
                                   v :
                                   grid.neighbor_voxel(tid, loc, di, dj, dk);
                if (nv >= 0) {
                  sum_27 += bins.cell_counts[nv];
                }
              }
            }
          }
          cell_rel_density[v] = float(sum_27) / norm_3x3x3;
        }
      }
    });

    Array<uint8_t> keep(n, 1);
    std::atomic<int64_t> killed_drop{0};
    std::atomic<int64_t> drop_cnt{0};

    threading::parallel_for(IndexRange(n), 4096, [&](const IndexRange range) {
      int64_t local_kill = 0;
      int64_t local_drop = 0;
      for (const int64_t p : range) {
        const float prev_d = particles.droplets[p];
        const float3 &pos = particles.positions[p];
        const int cx = int(std::floor((pos.x - grid.origin.x) * grid.inv_dx));
        const int cy = int(std::floor((pos.y - grid.origin.y) * grid.inv_dx));
        const int cz = int(std::floor((pos.z - grid.origin.z) * grid.inv_dx));
        const int v_own = grid.find_voxel(cx, cy, cz);
        const float rel_dens = (v_own >= 0) ? cell_rel_density[v_own] : 0.0f;
        const float new_d = 1.0f - smoothstep_f(
                                       settings.droplet_min_density, settings.droplet_max_density, rel_dens);

        if (settings.droplet_behavior == FlipDropletBehavior::KillOnDetection && new_d >= 0.999f) {
          keep[p] = 0;
          ++local_kill;
        }
        else if (settings.droplet_behavior == FlipDropletBehavior::KillAtFluid &&
                 prev_d >= 0.999f && new_d < 0.5f)
        {
          keep[p] = 0;
          ++local_kill;
        }
        else {
          particles.droplets[p] = new_d;
          if (new_d > 0.5f) {
            ++local_drop;
          }
        }
      }
      if (local_kill > 0) {
        killed_drop.fetch_add(local_kill, std::memory_order_relaxed);
      }
      if (local_drop > 0) {
        drop_cnt.fetch_add(local_drop, std::memory_order_relaxed);
      }
    });

    const int64_t kd = killed_drop.load(std::memory_order_relaxed);
    if (kd > 0) {
      compact_particle_data(particles, keep);
      n = particles.positions.size();
    }
    if (stats != nullptr) {
      stats->particles_killed_droplet += int(kd);
      stats->droplet_count = int(drop_cnt.load(std::memory_order_relaxed));
    }
    if (n == 0) {
      return;
    }
  }

  /* Ensure output channels exist. */
  const bool use_apic = (settings.velocity_transfer == FlipVelocityTransfer::APIC);
  if (use_apic) {
    if (particles.apic_cx.size() != n) {
      particles.apic_cx.resize(n, float3(0.0f));
    }
    if (particles.apic_cy.size() != n) {
      particles.apic_cy.resize(n, float3(0.0f));
    }
    if (particles.apic_cz.size() != n) {
      particles.apic_cz.resize(n, float3(0.0f));
    }
  }
  if (particles.underresolved.size() != n) {
    particles.underresolved.resize(n, 0.0f);
  }
  if (settings.enable_vorticity && particles.vorticities.size() != n) {
    particles.vorticities.resize(n, 0.0f);
  }

  const float alpha_pic = settings.use_houdini_smoothing ?
                              std::clamp(settings.velocity_smoothing * substep_dt * 24.0f, 0.0f, 1.0f) :
                              std::clamp(1.0f - settings.flip_ratio, 0.0f, 1.0f);
  const bool has_droplets = settings.detect_droplets && (particles.droplets.size() == n);
  const bool has_ballistic = (particles.ballistics.size() == n);
  const bool has_guiding = grid.has_boundary_volumes && !grid.phi_guidingsurface.is_empty();
  const float vort_blend = std::clamp(5.0f * substep_dt, 0.0f, 1.0f);
  const float eps_curl = 0.5f * grid.dx;
  const float inv_2eps = grid.inv_dx;

  /* Stage 04c & 04d: MAC APIC or FLIP/PIC G2P + under-resolved + vorticity update. */
  threading::parallel_for(IndexRange(n), 2048, [&](const IndexRange range) {
    for (const int64_t p : range) {
      const float3 pos = particles.positions[p];
      const float3 v_ballistic = particles.velocities[p];

      float3 v_pic(0.0f);
      float3 v_old(0.0f);
      float3 cx(0.0f), cy(0.0f), cz(0.0f);
      float valid_x = 0.0f, valid_y = 0.0f, valid_z = 0.0f;

      sample_mac_g2p_axis(grid,
                          0,
                          pos,
                          grid.vel[0],
                          grid.vel_old[0],
                          settings.transfer_kernel,
                          use_apic,
                          !use_apic,
                          v_pic.x,
                          v_old.x,
                          cx,
                          valid_x);
      sample_mac_g2p_axis(grid,
                          1,
                          pos,
                          grid.vel[1],
                          grid.vel_old[1],
                          settings.transfer_kernel,
                          use_apic,
                          !use_apic,
                          v_pic.y,
                          v_old.y,
                          cy,
                          valid_y);
      sample_mac_g2p_axis(grid,
                          2,
                          pos,
                          grid.vel[2],
                          grid.vel_old[2],
                          settings.transfer_kernel,
                          use_apic,
                          !use_apic,
                          v_pic.z,
                          v_old.z,
                          cz,
                          valid_z);

      const float min_valid = std::min({valid_x, valid_y, valid_z});
      const float underres = std::clamp(1.0f - min_valid, 0.0f, 1.0f);
      particles.underresolved[p] = underres;

      const float drop_w = has_droplets ? std::clamp(particles.droplets[p], 0.0f, 1.0f) : 0.0f;
      const float ball_w = has_ballistic ? std::clamp(particles.ballistics[p], 0.0f, 1.0f) : 0.0f;
      const float b = std::clamp(std::max({ball_w, drop_w, underres}), 0.0f, 1.0f);

      float3 v_solved(0.0f);
      if (use_apic) {
        v_solved = v_pic;
        const float affine_scale = (drop_w >= 0.999f) ? 0.0f : (1.0f - b);
        particles.apic_cx[p] = cx * affine_scale;
        particles.apic_cy[p] = cy * affine_scale;
        particles.apic_cz[p] = cz * affine_scale;
      }
      else {
        const float3 v_flip = v_ballistic + (v_pic - v_old);
        v_solved = (1.0f - alpha_pic) * v_flip + alpha_pic * v_pic;
      }

      float3 v_new = (1.0f - b) * v_solved + b * v_ballistic;

      if (has_guiding && grid.sample_cell_scalar(grid.phi_guidingsurface, pos, grid.dx) < 0.0f) {
        v_new = grid.sample_cell_vec3(grid.boundary_vel_cell, pos, v_new);
      }

      particles.velocities[p] = v_new;

      if (settings.enable_vorticity) {
        const float3 v_xp = grid.sample_mac_velocity(pos + float3(eps_curl, 0.0f, 0.0f));
        const float3 v_xm = grid.sample_mac_velocity(pos - float3(eps_curl, 0.0f, 0.0f));
        const float3 v_yp = grid.sample_mac_velocity(pos + float3(0.0f, eps_curl, 0.0f));
        const float3 v_ym = grid.sample_mac_velocity(pos - float3(0.0f, eps_curl, 0.0f));
        const float3 v_zp = grid.sample_mac_velocity(pos + float3(0.0f, 0.0f, eps_curl));
        const float3 v_zm = grid.sample_mac_velocity(pos - float3(0.0f, 0.0f, eps_curl));

        const float3 omega((v_yp.z - v_ym.z - (v_zp.y - v_zm.y)) * inv_2eps,
                           (v_zp.x - v_zm.x - (v_xp.z - v_xm.z)) * inv_2eps,
                           (v_xp.y - v_xm.y - (v_yp.x - v_ym.x)) * inv_2eps);
        const float curl_mag = math::length(omega);
        particles.vorticities[p] = (1.0f - vort_blend) * particles.vorticities[p] +
                                   vort_blend * curl_mag;
      }
    }
  });
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Stage 05: Dual-Velocity RK3 Particle Advection & Collision Enforcement
 * \{ */

void flip_advect_particles_rk3_and_collide(const FlipSparseMacGrid &grid,
                                           FlipParticleData &particles,
                                           const FlipMultiColliderSystem *colliders,
                                           const FlipSolverSettings &settings,
                                           const float substep_dt,
                                           FlipSolverStats *stats)
{
  const int64_t n = particles.positions.size();
  if (n == 0 || substep_dt <= 0.0f) {
    return;
  }

  const float dx = grid.dx;
  const float inv_dx = grid.inv_dx;
  const float c_part = std::max(settings.particle_cfl, 0.05f);
  const float pad = std::max(0.0f, settings.boundary_padding);
  const float col_margin = 0.02f * dx;
  const bool has_colliders = (colliders != nullptr && colliders->is_enabled());
  const bool has_sink = grid.has_boundary_volumes && !grid.phi_sink.is_empty();
  const bool has_droplets = settings.detect_droplets && (particles.droplets.size() == n);
  const bool has_underres = (particles.underresolved.size() == n);
  const bool has_ballistic = (particles.ballistics.size() == n);

  Array<uint8_t> keep(n, 1);
  std::atomic<int64_t> projected_count{0};
  std::atomic<int64_t> killed_domain_count{0};
  std::atomic<int64_t> killed_collider_count{0};

  threading::parallel_for(IndexRange(n), 2048, [&](const IndexRange range) {
    int64_t local_proj = 0;
    int64_t local_dom_kill = 0;
    int64_t local_col_kill = 0;

    for (const int64_t p : range) {
      const float3 pos0 = particles.positions[p];
      const float3 v_dyn = particles.velocities[p];

      /* Sub-stepped Ralston / Gottlieb-Shu RK3 streamline trace. */
      const float3 u0 = grid.sample_mac_velocity(pos0);
      const float speed = std::max(math::length(u0), math::length(v_dyn));
      const int sub_traces = std::clamp(int(std::ceil(speed * substep_dt * inv_dx / c_part)), 1, 16);
      const float ht = substep_dt / float(sub_traces);

      float3 y = pos0;
      for (int s = 0; s < sub_traces; ++s) {
        const float3 k1 = grid.sample_mac_velocity(y);
        const float3 k2 = grid.sample_mac_velocity(y + (0.5f * ht) * k1);
        const float3 k3 = grid.sample_mac_velocity(y + (0.75f * ht) * k2);
        y += ht * ((2.0f / 9.0f) * k1 + (3.0f / 9.0f) * k2 + (4.0f / 9.0f) * k3);
      }
      const float3 v_trace = (y - pos0) / substep_dt;

      const float b_attr = has_ballistic ? std::clamp(particles.ballistics[p], 0.0f, 1.0f) : 0.0f;
      const float b_drop = has_droplets ? std::clamp(particles.droplets[p], 0.0f, 1.0f) : 0.0f;
      const float b_und = has_underres ? std::clamp(particles.underresolved[p], 0.0f, 1.0f) : 0.0f;
      const float b = std::clamp(std::max({b_attr, b_drop, b_und}), 0.0f, 1.0f);

      const float3 v_move = (1.0f - b) * v_trace + b * v_dyn;
      float3 cand_pos = pos0 + v_move * substep_dt;
      float3 new_vel = v_dyn;

      /* Swept BVH + SDF collision enforcement. */
      if (has_colliders) {
        const FlipContactResult contact = colliders->resolve_particle_contact(
            grid, pos0, cand_pos, new_vel, settings.particle_collision_mode, col_margin);
        if (contact.killed) {
          keep[p] = 0;
          ++local_col_kill;
          continue;
        }
        if (contact.collided) {
          cand_pos = contact.position;
          new_vel = contact.velocity;
          ++local_proj;
        }
      }

      /* Container domain wall clamp & open-boundary deletion. */
      bool killed_by_domain = false;
      if (grid.implicit_box_domain) {
        const float3 lo = grid.domain_min + float3(pad);
        const float3 hi = grid.domain_max - float3(pad);

        if (settings.closed_bounds_mask & FLIP_BOUND_X_NEG) {
          if (cand_pos.x < lo.x) {
            cand_pos.x = lo.x;
            new_vel.x = std::max(0.0f, new_vel.x);
          }
        }
        else if (settings.kill_outside_domain && cand_pos.x < grid.domain_min.x) {
          killed_by_domain = true;
        }

        if (settings.closed_bounds_mask & FLIP_BOUND_X_POS) {
          if (cand_pos.x > hi.x) {
            cand_pos.x = hi.x;
            new_vel.x = std::min(0.0f, new_vel.x);
          }
        }
        else if (settings.kill_outside_domain && cand_pos.x > grid.domain_max.x) {
          killed_by_domain = true;
        }

        if (settings.closed_bounds_mask & FLIP_BOUND_Y_NEG) {
          if (cand_pos.y < lo.y) {
            cand_pos.y = lo.y;
            new_vel.y = std::max(0.0f, new_vel.y);
          }
        }
        else if (settings.kill_outside_domain && cand_pos.y < grid.domain_min.y) {
          killed_by_domain = true;
        }

        if (settings.closed_bounds_mask & FLIP_BOUND_Y_POS) {
          if (cand_pos.y > hi.y) {
            cand_pos.y = hi.y;
            new_vel.y = std::min(0.0f, new_vel.y);
          }
        }
        else if (settings.kill_outside_domain && cand_pos.y > grid.domain_max.y) {
          killed_by_domain = true;
        }

        if (settings.closed_bounds_mask & FLIP_BOUND_Z_NEG) {
          if (cand_pos.z < lo.z) {
            cand_pos.z = lo.z;
            new_vel.z = std::max(0.0f, new_vel.z);
          }
        }
        else if (settings.kill_outside_domain && cand_pos.z < grid.domain_min.z) {
          killed_by_domain = true;
        }

        if (settings.closed_bounds_mask & FLIP_BOUND_Z_POS) {
          if (cand_pos.z > hi.z) {
            cand_pos.z = hi.z;
            new_vel.z = std::min(0.0f, new_vel.z);
          }
        }
        else if (settings.kill_outside_domain && cand_pos.z > grid.domain_max.z) {
          killed_by_domain = true;
        }
      }
      else {
        const float d_dom = grid.domain_sdf_at_world(cand_pos);
        if (d_dom > -pad) {
          if (settings.closed_bounds_mask != 0) {
            const float3 grad = grid.sample_cell_gradient(grid.phi_domain, cand_pos, dx);
            const float glen = math::length(grad);
            if (glen > 1.0e-6f) {
              const float3 n_out = grad / glen;
              cand_pos -= (d_dom + pad) * n_out;
              const float vn = math::dot(new_vel, n_out);
              if (vn > 0.0f) {
                new_vel -= vn * n_out;
              }
            }
          }
          else if (settings.kill_outside_domain && d_dom > 0.0f) {
            killed_by_domain = true;
          }
        }
      }

      if (killed_by_domain) {
        keep[p] = 0;
        ++local_dom_kill;
        continue;
      }

      if (has_sink && grid.sample_cell_scalar(grid.phi_sink, cand_pos, dx) < 0.0f) {
        keep[p] = 0;
        ++local_col_kill;
        continue;
      }

      particles.positions[p] = cand_pos;
      particles.velocities[p] = new_vel;
    }

    if (local_proj > 0) {
      projected_count.fetch_add(local_proj, std::memory_order_relaxed);
    }
    if (local_dom_kill > 0) {
      killed_domain_count.fetch_add(local_dom_kill, std::memory_order_relaxed);
    }
    if (local_col_kill > 0) {
      killed_collider_count.fetch_add(local_col_kill, std::memory_order_relaxed);
    }
  });

  const int64_t kd = killed_domain_count.load(std::memory_order_relaxed);
  const int64_t kc = killed_collider_count.load(std::memory_order_relaxed);
  if (kd > 0 || kc > 0) {
    compact_particle_data(particles, keep);
  }

  if (stats != nullptr) {
    stats->collider_particles_projected += int(projected_count.load(std::memory_order_relaxed));
    stats->particles_killed_domain += int(kd);
    stats->particles_killed_sink += int(kc);
  }
}

/** \} */

}  // namespace blender::geometry
