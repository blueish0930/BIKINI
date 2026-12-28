/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Host implementations of shared multi-physics coupling utilities:
 * - `stabilize_body_wrenches`: mass-ratio under-relaxation, max delta-v & torque clamping.
 * - `sample_field_view_on_cpu`: hash-accelerated 8x8x8 sparse tile trilinear sampler.
 * - `compute_rbd_blast_wrenches_on_cpu`: 7-point aerodynamic drag & pressure-gradient blast.
 * - `accumulate_body_wrenches`: safe wrench summation by `collider_id`.
 */

#include "GEO_multi_physics_coupling.hh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace blender::geometry::coupling {

namespace {

inline bool is_finite_vec3(const CouplingVec3 &v)
{
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline CouplingVec3 sanitize_vec3(const CouplingVec3 &v)
{
  return CouplingVec3{
      std::isfinite(v.x) ? v.x : 0.0f,
      std::isfinite(v.y) ? v.y : 0.0f,
      std::isfinite(v.z) ? v.z : 0.0f,
  };
}

inline float vec3_length(const CouplingVec3 &v)
{
  return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

inline CouplingVec3 vec3_sub(const CouplingVec3 &a, const CouplingVec3 &b)
{
  return CouplingVec3{a.x - b.x, a.y - b.y, a.z - b.z};
}

inline CouplingVec3 vec3_cross(const CouplingVec3 &a, const CouplingVec3 &b)
{
  return CouplingVec3{
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}

inline CouplingVec3 vec3_scale(const CouplingVec3 &a, const float s)
{
  return CouplingVec3{a.x * s, a.y * s, a.z * s};
}

inline int floor_div8(const int x)
{
  return (x >= 0) ? (x >> 3) : -(((~x) >> 3) + 1);
}

inline int mod8(const int x)
{
  return int(uint32_t(x) & 7u);
}

inline int local_voxel_index(const int lx, const int ly, const int lz)
{
  return lx | (ly << 3) | (lz << 6);
}

constexpr int TILE_KEY_BIAS = (1 << 20);
constexpr uint64_t EMPTY_TILE_KEY = ~uint64_t(0);

inline uint64_t pack_tile_key(const int tx, const int ty, const int tz)
{
  const uint64_t ux = uint64_t(uint32_t(tx + TILE_KEY_BIAS) & 0x1FFFFFu);
  const uint64_t uy = uint64_t(uint32_t(ty + TILE_KEY_BIAS) & 0x1FFFFFu);
  const uint64_t uz = uint64_t(uint32_t(tz + TILE_KEY_BIAS) & 0x1FFFFFu);
  return (uz << 42) | (uy << 21) | ux;
}

inline uint64_t hash_tile_key(uint64_t x)
{
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

struct TileHashTable {
  uint32_t mask = 0;
  std::vector<uint64_t> keys;
  std::vector<int32_t> tile_ids;

  void build(const int32_t *tile_coords, const int32_t num_tiles)
  {
    if (tile_coords == nullptr || num_tiles <= 0) {
      this->mask = 0;
      this->keys.clear();
      this->tile_ids.clear();
      return;
    }
    uint32_t cap = 16u;
    const uint32_t target = uint32_t(num_tiles) * 2u + 4u;
    while (cap < target && cap < (1u << 26)) {
      cap <<= 1u;
    }
    this->mask = cap - 1u;
    this->keys.assign(cap, EMPTY_TILE_KEY);
    this->tile_ids.assign(cap, -1);

    for (int32_t t = 0; t < num_tiles; ++t) {
      const int tx = tile_coords[size_t(t) * 3 + 0];
      const int ty = tile_coords[size_t(t) * 3 + 1];
      const int tz = tile_coords[size_t(t) * 3 + 2];
      const uint64_t key = pack_tile_key(tx, ty, tz);
      uint32_t slot = uint32_t(hash_tile_key(key)) & this->mask;
      for (uint32_t probe = 0; probe <= this->mask; ++probe) {
        if (this->keys[slot] == EMPTY_TILE_KEY || this->keys[slot] == key) {
          this->keys[slot] = key;
          this->tile_ids[slot] = t;
          break;
        }
        slot = (slot + 1u) & this->mask;
      }
    }
  }

  int32_t find_tile(const int tx, const int ty, const int tz) const
  {
    if (this->keys.empty()) {
      return -1;
    }
    const uint64_t key = pack_tile_key(tx, ty, tz);
    uint32_t slot = uint32_t(hash_tile_key(key)) & this->mask;
    for (uint32_t probe = 0; probe <= this->mask; ++probe) {
      const uint64_t k = this->keys[slot];
      if (k == key) {
        return this->tile_ids[slot];
      }
      if (k == EMPTY_TILE_KEY) {
        return -1;
      }
      slot = (slot + 1u) & this->mask;
    }
    return -1;
  }

  float fetch_voxel(const float *channel,
                    const int gx,
                    const int gy,
                    const int gz,
                    const float background) const
  {
    if (channel == nullptr) {
      return background;
    }
    const int32_t tid = this->find_tile(floor_div8(gx), floor_div8(gy), floor_div8(gz));
    if (tid < 0) {
      return background;
    }
    const size_t idx = (size_t(tid) << 9) |
                       size_t(local_voxel_index(mod8(gx), mod8(gy), mod8(gz)));
    const float v = channel[idx];
    return std::isfinite(v) ? v : background;
  }

  float sample_trilinear(const float *channel,
                         const float gx,
                         const float gy,
                         const float gz,
                         const float background) const
  {
    if (channel == nullptr) {
      return background;
    }
    const int i0 = int(std::floor(gx));
    const int j0 = int(std::floor(gy));
    const int k0 = int(std::floor(gz));
    const float fx = gx - float(i0);
    const float fy = gy - float(j0);
    const float fz = gz - float(k0);

    /* Fast path when all 8 corners live inside the same 8x8x8 tile. */
    const int lx = mod8(i0);
    const int ly = mod8(j0);
    const int lz = mod8(k0);
    if (lx < 7 && ly < 7 && lz < 7) {
      const int32_t tid = this->find_tile(floor_div8(i0), floor_div8(j0), floor_div8(k0));
      if (tid < 0) {
        return background;
      }
      const float *tile = channel + (size_t(tid) << 9);
      const float c000 = tile[local_voxel_index(lx, ly, lz)];
      const float c100 = tile[local_voxel_index(lx + 1, ly, lz)];
      const float c010 = tile[local_voxel_index(lx, ly + 1, lz)];
      const float c110 = tile[local_voxel_index(lx + 1, ly + 1, lz)];
      const float c001 = tile[local_voxel_index(lx, ly, lz + 1)];
      const float c101 = tile[local_voxel_index(lx + 1, ly, lz + 1)];
      const float c011 = tile[local_voxel_index(lx, ly + 1, lz + 1)];
      const float c111 = tile[local_voxel_index(lx + 1, ly + 1, lz + 1)];
      const float c00 = c000 + fx * (c100 - c000);
      const float c10 = c010 + fx * (c110 - c010);
      const float c01 = c001 + fx * (c101 - c001);
      const float c11 = c011 + fx * (c111 - c011);
      const float c0 = c00 + fy * (c10 - c00);
      const float c1 = c01 + fy * (c11 - c01);
      const float out = c0 + fz * (c1 - c0);
      return std::isfinite(out) ? out : background;
    }

    const float c000 = this->fetch_voxel(channel, i0, j0, k0, background);
    const float c100 = this->fetch_voxel(channel, i0 + 1, j0, k0, background);
    const float c010 = this->fetch_voxel(channel, i0, j0 + 1, k0, background);
    const float c110 = this->fetch_voxel(channel, i0 + 1, j0 + 1, k0, background);
    const float c001 = this->fetch_voxel(channel, i0, j0, k0 + 1, background);
    const float c101 = this->fetch_voxel(channel, i0 + 1, j0, k0 + 1, background);
    const float c011 = this->fetch_voxel(channel, i0, j0 + 1, k0 + 1, background);
    const float c111 = this->fetch_voxel(channel, i0 + 1, j0 + 1, k0 + 1, background);

    const float c00 = c000 + fx * (c100 - c000);
    const float c10 = c010 + fx * (c110 - c010);
    const float c01 = c001 + fx * (c101 - c001);
    const float c11 = c011 + fx * (c111 - c011);
    const float c0 = c00 + fy * (c10 - c00);
    const float c1 = c01 + fy * (c11 - c01);
    return c0 + fz * (c1 - c0);
  }
};

}  // namespace

void stabilize_body_wrenches(const float *body_masses,
                             const CouplingVec3 *body_velocities,
                             const int32_t num_bodies,
                             const float macro_dt,
                             const float relaxation,
                             const float max_delta_v_per_step,
                             std::vector<CouplingBodyWrench> &io_wrenches)
{
  const float alpha = std::clamp(std::isfinite(relaxation) ? relaxation : 1.0f, 0.0f, 1.0f);
  const bool valid_dt = std::isfinite(macro_dt) && macro_dt > 1.0e-8f;
  const float dv_limit = (std::isfinite(max_delta_v_per_step) && max_delta_v_per_step > 0.0f) ?
                             max_delta_v_per_step :
                             0.0f;

  for (CouplingBodyWrench &w : io_wrenches) {
    w.com = sanitize_vec3(w.com);
    w.force = sanitize_vec3(w.force);
    w.torque = sanitize_vec3(w.torque);

    if (!valid_dt || alpha <= 0.0f || w.collider_id < 0 ||
        (num_bodies > 0 && w.collider_id >= num_bodies))
    {
      w.force = {};
      w.torque = {};
      continue;
    }

    float mass = 0.0f;
    if (body_masses != nullptr && w.collider_id < num_bodies) {
      mass = body_masses[w.collider_id];
      if (!std::isfinite(mass) || mass <= 1.0e-6f) {
        /* Static or kinematic infinite-mass body receives no reaction wrench. */
        w.force = {};
        w.torque = {};
        continue;
      }
    }

    /* Mass-ratio under-relaxation protects very light bodies immersed in heavy fluid. */
    float effective_alpha = alpha;
    if (mass > 0.0f && mass < 0.1f) {
      effective_alpha *= mass / (mass + 0.05f);
    }

    w.force = vec3_scale(w.force, effective_alpha);
    w.torque = vec3_scale(w.torque, effective_alpha);

    /* Optional implicit velocity-opposition damping when body_velocities is supplied:
     * prevents high-frequency oscillatory sign-flips in staggered 2-way fluid-solid coupling. */
    if (mass > 0.0f && body_velocities != nullptr && w.collider_id < num_bodies) {
      const CouplingVec3 v = sanitize_vec3(body_velocities[w.collider_id]);
      const float v_mag = vec3_length(v);
      const float dv_mag = (vec3_length(w.force) / mass) * macro_dt;
      const float dot_fv = w.force.x * v.x + w.force.y * v.y + w.force.z * v.z;
      if (dot_fv < 0.0f && v_mag > 1.0e-4f && dv_mag > 2.0f * v_mag) {
        const float damp_scale = (2.0f * v_mag) / dv_mag;
        w.force = vec3_scale(w.force, damp_scale);
      }
    }

    /* Linear max delta-v clamping. */
    if (mass > 0.0f && dv_limit > 0.0f) {
      const float f_mag = vec3_length(w.force);
      const float max_force = (dv_limit * mass) / macro_dt;
      if (f_mag > max_force && f_mag > 1.0e-12f) {
        w.force = vec3_scale(w.force, max_force / f_mag);
      }

      /* Angular torque clamping using characteristic solid sphere inertia estimate. */
      const float r_char = std::max(0.25f, std::cbrt(mass / 500.0f));
      const float inertia_est = std::max(1.0e-4f, 0.4f * mass * r_char * r_char);
      const float max_delta_omega = dv_limit / r_char;
      const float max_torque = (max_delta_omega * inertia_est) / macro_dt;
      const float t_mag = vec3_length(w.torque);
      if (t_mag > max_torque && t_mag > 1.0e-12f) {
        w.torque = vec3_scale(w.torque, max_torque / t_mag);
      }
    }
  }
}

void sample_field_view_on_cpu(const MultiCudaFieldView &view,
                              const CouplingVec3 *positions,
                              const size_t count,
                              CouplingVec3 *r_vel,
                              CouplingVec3 *r_grad_p,
                              float *r_liquid_fraction,
                              float *r_temperature)
{
  if (count == 0) {
    return;
  }

  auto zero_outputs = [&]() {
    if (r_vel != nullptr) {
      std::fill(r_vel, r_vel + count, CouplingVec3{});
    }
    if (r_grad_p != nullptr) {
      std::fill(r_grad_p, r_grad_p + count, CouplingVec3{});
    }
    if (r_liquid_fraction != nullptr) {
      std::fill(r_liquid_fraction, r_liquid_fraction + count, 0.0f);
    }
    if (r_temperature != nullptr) {
      std::fill(r_temperature, r_temperature + count, 0.0f);
    }
  };

  if (!view.valid || view.on_device || view.num_tiles <= 0 || view.tile_coords == nullptr ||
      positions == nullptr || !std::isfinite(view.dx) || view.dx <= 1.0e-8f)
  {
    zero_outputs();
    return;
  }

  TileHashTable table;
  table.build(view.tile_coords, view.num_tiles);

  const float inv_dx = 1.0f / view.dx;
  const float inv_2h = 0.5f * inv_dx; /* central difference step = 1.0 voxel = dx */
  const float phi_bg = 2.0f * view.dx;

  for (size_t i = 0; i < count; ++i) {
    const CouplingVec3 p = positions[i];
    if (!is_finite_vec3(p)) {
      if (r_vel != nullptr) {
        r_vel[i] = {};
      }
      if (r_grad_p != nullptr) {
        r_grad_p[i] = {};
      }
      if (r_liquid_fraction != nullptr) {
        r_liquid_fraction[i] = 0.0f;
      }
      if (r_temperature != nullptr) {
        r_temperature[i] = 0.0f;
      }
      continue;
    }

    const float ix = (p.x - view.origin.x) * inv_dx;
    const float iy = (p.y - view.origin.y) * inv_dx;
    const float iz = (p.z - view.origin.z) * inv_dx;

    /* Cell-centered continuous grid coordinates: cell (i,j,k) center is (i+0.5, j+0.5, k+0.5). */
    const float cx = ix - 0.5f;
    const float cy = iy - 0.5f;
    const float cz = iz - 0.5f;

    if (r_vel != nullptr) {
      if (view.vel_is_mac_staggered) {
        /* MAC faces: u at (i, j+0.5, k+0.5), v at (i+0.5, j, k+0.5), w at (i+0.5, j+0.5, k). */
        r_vel[i] = CouplingVec3{
            table.sample_trilinear(view.vel_x, ix, cy, cz, 0.0f),
            table.sample_trilinear(view.vel_y, cx, iy, cz, 0.0f),
            table.sample_trilinear(view.vel_z, cx, cy, iz, 0.0f),
        };
      }
      else {
        r_vel[i] = CouplingVec3{
            table.sample_trilinear(view.vel_x, cx, cy, cz, 0.0f),
            table.sample_trilinear(view.vel_y, cx, cy, cz, 0.0f),
            table.sample_trilinear(view.vel_z, cx, cy, cz, 0.0f),
        };
      }
    }

    if (r_grad_p != nullptr) {
      if (view.pressure != nullptr) {
        const float px_p = table.sample_trilinear(view.pressure, cx + 1.0f, cy, cz, 0.0f);
        const float px_m = table.sample_trilinear(view.pressure, cx - 1.0f, cy, cz, 0.0f);
        const float py_p = table.sample_trilinear(view.pressure, cx, cy + 1.0f, cz, 0.0f);
        const float py_m = table.sample_trilinear(view.pressure, cx, cy - 1.0f, cz, 0.0f);
        const float pz_p = table.sample_trilinear(view.pressure, cx, cy, cz + 1.0f, 0.0f);
        const float pz_m = table.sample_trilinear(view.pressure, cx, cy, cz - 1.0f, 0.0f);
        r_grad_p[i] = CouplingVec3{
            (px_p - px_m) * inv_2h,
            (py_p - py_m) * inv_2h,
            (pz_p - pz_m) * inv_2h,
        };
      }
      else {
        r_grad_p[i] = {};
      }
    }

    if (r_liquid_fraction != nullptr) {
      if (view.phi_surface != nullptr) {
        const float phi = table.sample_trilinear(view.phi_surface, cx, cy, cz, phi_bg);
        r_liquid_fraction[i] = std::clamp(0.5f - phi * inv_dx, 0.0f, 1.0f);
      }
      else if (view.density != nullptr) {
        const float d = table.sample_trilinear(view.density, cx, cy, cz, 0.0f);
        r_liquid_fraction[i] = std::clamp(d, 0.0f, 1.0f);
      }
      else {
        r_liquid_fraction[i] = 0.0f;
      }
    }

    if (r_temperature != nullptr) {
      if (view.temperature != nullptr) {
        r_temperature[i] = table.sample_trilinear(view.temperature, cx, cy, cz, 0.0f);
      }
      else {
        r_temperature[i] = 0.0f;
      }
    }
  }
}

void compute_rbd_blast_wrenches_on_cpu(const MultiCudaFieldView &pyro_view,
                                       const CouplingVec3 *body_coms,
                                       const CouplingVec3 *body_extents,
                                       const CouplingVec3 *body_vels,
                                       const int32_t num_bodies,
                                       const float blast_scale,
                                       const float drag_coeff,
                                       std::vector<CouplingBodyWrench> &r_wrenches)
{
  r_wrenches.clear();
  if (!pyro_view.valid || pyro_view.on_device || body_coms == nullptr || num_bodies <= 0 ||
      (blast_scale <= 0.0f && drag_coeff <= 0.0f))
  {
    return;
  }

  /* Sample 7 points per body (COM + 6 oriented box face centers). */
  constexpr size_t kSamplesPerBody = 7;
  std::vector<CouplingVec3> sample_pos(size_t(num_bodies) * kSamplesPerBody);
  for (int32_t b = 0; b < num_bodies; ++b) {
    const CouplingVec3 com = sanitize_vec3(body_coms[b]);
    const CouplingVec3 ext = (body_extents != nullptr) ? sanitize_vec3(body_extents[b]) :
                                                         CouplingVec3{0.25f, 0.25f, 0.25f};
    const float ex = std::max(ext.x, 0.02f);
    const float ey = std::max(ext.y, 0.02f);
    const float ez = std::max(ext.z, 0.02f);
    const size_t base = size_t(b) * kSamplesPerBody;
    sample_pos[base + 0] = com;
    sample_pos[base + 1] = CouplingVec3{com.x + ex, com.y, com.z};
    sample_pos[base + 2] = CouplingVec3{com.x - ex, com.y, com.z};
    sample_pos[base + 3] = CouplingVec3{com.x, com.y + ey, com.z};
    sample_pos[base + 4] = CouplingVec3{com.x, com.y - ey, com.z};
    sample_pos[base + 5] = CouplingVec3{com.x, com.y, com.z + ez};
    sample_pos[base + 6] = CouplingVec3{com.x, com.y, com.z - ez};
  }

  std::vector<CouplingVec3> sample_vel(sample_pos.size());
  std::vector<CouplingVec3> sample_grad_p(sample_pos.size());
  std::vector<float> sample_temp(sample_pos.size());
  sample_field_view_on_cpu(pyro_view,
                           sample_pos.data(),
                           sample_pos.size(),
                           sample_vel.data(),
                           sample_grad_p.data(),
                           nullptr,
                           sample_temp.data());

  const float rho = (std::isfinite(pyro_view.fluid_density) && pyro_view.fluid_density > 0.0f) ?
                        pyro_view.fluid_density :
                        1.225f;
  const float cd = std::max(drag_coeff, 0.0f);
  const float bscale = std::max(blast_scale, 0.0f);

  r_wrenches.reserve(size_t(num_bodies));
  for (int32_t b = 0; b < num_bodies; ++b) {
    const CouplingVec3 com = sanitize_vec3(body_coms[b]);
    const CouplingVec3 ext = (body_extents != nullptr) ? sanitize_vec3(body_extents[b]) :
                                                         CouplingVec3{0.25f, 0.25f, 0.25f};
    const CouplingVec3 v_body = (body_vels != nullptr) ? sanitize_vec3(body_vels[b]) :
                                                         CouplingVec3{};
    const float ex = std::max(ext.x, 0.02f);
    const float ey = std::max(ext.y, 0.02f);
    const float ez = std::max(ext.z, 0.02f);
    const float volume = 8.0f * ex * ey * ez;
    const float area_avg = (4.0f * (ex * ey + ey * ez + ez * ex)) / 3.0f;

    CouplingBodyWrench wrench{};
    wrench.collider_id = b;
    wrench.com = com;

    const size_t base = size_t(b) * kSamplesPerBody;
    for (size_t s = 0; s < kSamplesPerBody; ++s) {
      const CouplingVec3 r = vec3_sub(sample_pos[base + s], com);
      const CouplingVec3 v_rel = vec3_sub(sample_vel[base + s], v_body);
      const float speed = vec3_length(v_rel);
      const CouplingVec3 gp = sample_grad_p[base + s];

      /* Quadratic aerodynamic drag force split across the 7 sample points. */
      const float drag_factor = (0.5f * rho * cd * area_avg * speed) / float(kSamplesPerBody);
      /* Pressure-gradient blast / buoyancy force: -V * grad(p). */
      const float p_factor = -(volume * bscale) / float(kSamplesPerBody);

      const CouplingVec3 f_sample{
          v_rel.x * drag_factor + gp.x * p_factor,
          v_rel.y * drag_factor + gp.y * p_factor,
          v_rel.z * drag_factor + gp.z * p_factor,
      };

      if (vec3_length(f_sample) > 1.0e-6f) {
        wrench.contact_count++;
        wrench.force.x += f_sample.x;
        wrench.force.y += f_sample.y;
        wrench.force.z += f_sample.z;
        const CouplingVec3 t_sample = vec3_cross(r, f_sample);
        wrench.torque.x += t_sample.x;
        wrench.torque.y += t_sample.y;
        wrench.torque.z += t_sample.z;
      }
    }

    if (wrench.contact_count > 0) {
      r_wrenches.push_back(wrench);
    }
  }
}

void accumulate_body_wrenches(const std::vector<CouplingBodyWrench> &src,
                              std::vector<CouplingBodyWrench> &dst,
                              const float weight)
{
  if (src.empty() || !std::isfinite(weight) || weight == 0.0f) {
    return;
  }

  std::unordered_map<int32_t, size_t> id_to_idx;
  id_to_idx.reserve(dst.size() + src.size());
  for (size_t i = 0; i < dst.size(); ++i) {
    id_to_idx.emplace(dst[i].collider_id, i);
  }

  for (const CouplingBodyWrench &w : src) {
    if (w.collider_id < 0) {
      continue;
    }
    const CouplingVec3 f = vec3_scale(sanitize_vec3(w.force), weight);
    const CouplingVec3 t = vec3_scale(sanitize_vec3(w.torque), weight);
    const auto it = id_to_idx.find(w.collider_id);
    if (it == id_to_idx.end()) {
      CouplingBodyWrench entry = w;
      entry.com = sanitize_vec3(w.com);
      entry.force = f;
      entry.torque = t;
      id_to_idx.emplace(w.collider_id, dst.size());
      dst.push_back(entry);
    }
    else {
      CouplingBodyWrench &acc = dst[it->second];
      acc.contact_count += w.contact_count;
      acc.force.x += f.x;
      acc.force.y += f.y;
      acc.force.z += f.z;
      acc.torque.x += t.x;
      acc.torque.y += t.y;
      acc.torque.z += t.z;
    }
  }
}

}  // namespace blender::geometry::coupling
