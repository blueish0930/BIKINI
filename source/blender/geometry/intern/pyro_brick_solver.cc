/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Geometry Nodes Pyro Solver bridge to the unified 8x8x8 FP16 CUDA Sparse Brick Pool
 * (`gte_pyro_pool.dll`). Keeps all simulation state 100% GPU-resident with zero OpenVDB
 * conversion during playback; lazy OpenVDB readback triggers only on Cycles / Volume-to-Mesh /
 * VDB export. */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  undef min
#  undef max
#endif

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"
#include "BKE_volume.hh"
#include "BKE_volume_grid.hh"
#include "BKE_volume_grid_topology.hh"
#include "BKE_volume_openvdb.hh"

#include "BLI_map.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"
#include "DNA_volume_types.h"

#include "GEO_pyro_solver.hh"

#include "../../nodes/image/nodes/pyro_brick_pool.h"

#ifdef WITH_OPENVDB
#  include <openvdb/openvdb.h>
#endif

namespace blender::geometry {

namespace {

static const brickfx::Api *load_brick_pool_api()
{
#ifdef _WIN32
  static const brickfx::Api *api = []() -> const brickfx::Api * {
    wchar_t buf[32768];
    DWORD n = GetModuleFileNameW(nullptr, buf, 32768);
    if (!n || n >= 32768) {
      return nullptr;
    }
    std::wstring path(buf, n);
    path.resize(path.find_last_of(L"\\/") + 1);
    path += L"gte_pyro_pool.dll";
    HMODULE mod = LoadLibraryExW(
        path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!mod) {
      return nullptr;
    }
    auto load_fn = reinterpret_cast<brickfx::Load>(GetProcAddress(mod, "gte_bricks"));
    const auto *a = load_fn ? load_fn(brickfx::version) : nullptr;
    return (a && a->version == brickfx::version && a->solve_full && a->draw_3d &&
            a->readback_bricks) ?
               a :
               nullptr;
  }();
  return api;
#else
  return nullptr;
#endif
}

static float half_to_float(const uint16_t h)
{
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    }
    else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        e -= 1;
      }
      m &= 0x03FFu;
      bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
    }
  }
  else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  }
  else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

struct BrickReadbackCache;

struct LiveRingEntry {
  int frame_index = 0;
  std::weak_ptr<BrickReadbackCache> cache;
};

struct BrickPoolSession {
  std::shared_ptr<void> state;
  int resolution = 0;
  int last_frame = 0;
  float3 domain_min = float3(0.0f);
  float3 domain_max = float3(0.0f);
  std::deque<LiveRingEntry> live_ring;
  std::shared_ptr<BrickReadbackCache> last_coupling_cache;
};

static std::mutex &brick_session_mutex()
{
  static std::mutex m;
  return m;
}

static Map<uint64_t, BrickPoolSession> &brick_session_map()
{
  static Map<uint64_t, BrickPoolSession> sessions;
  return sessions;
}

static std::atomic<size_t> g_host_snap_bytes{0};

static std::mutex &restored_ring_mutex()
{
  static std::mutex m;
  return m;
}

struct RestoredDisplayEntry {
  const void *cache_tag = nullptr;
  std::shared_ptr<void> state;
};

static std::deque<RestoredDisplayEntry> &restored_display_ring()
{
  static std::deque<RestoredDisplayEntry> ring;
  return ring;
}

#ifdef WITH_OPENVDB
struct FreeDeleter {
  void operator()(void *p) const noexcept
  {
    std::free(p);
  }
};

template<typename T>
static std::unique_ptr<T[], FreeDeleter> alloc_uninit(const size_t count)
{
  if (count == 0) {
    return nullptr;
  }
  return std::unique_ptr<T[], FreeDeleter>(static_cast<T *>(std::malloc(count * sizeof(T))));
}

struct BrickReadbackCache {
  const brickfx::Api *api = nullptr;
  std::shared_ptr<void> state;
  float3 domain_min = float3(0.0f);
  float3 domain_max = float3(1.0f);
  int resolution = 128;
  float detail = 1.0f;

  /* Compact host display snapshot populated before GPU eviction so timeline looping,
   * rewinding, and scrubbing across cached Simulation Zone frames always display at full 512^3!
   * Uses uninitialized malloc buffers so Windows never zero-fills or reallocates 200MB/frame. */
  bool has_host_snapshot = false;
  int snap_res = 0;
  int snap_pages = 0;
  int snap_frame = 0;
  float snap_detail = 1.0f;
  std::unique_ptr<int32_t[], FreeDeleter> snap_origins;
  std::unique_ptr<uint32_t[], FreeDeleter> snap_occ;
  std::unique_ptr<uint32_t[], FreeDeleter> snap_s;
  size_t snap_bytes_accounted = 0;

  std::mutex lock;
  bool have_leaf_stats = false;
  brickfx::LeafStats leaf_stats[5] = {};
  bool raw_fetched = false;
  int raw_res = 0;
  int raw_pages = 0;
  std::vector<int32_t> raw_origins;
  std::vector<uint16_t> raw_s_fp16;
  std::vector<uint16_t> raw_v_fp16;
  bool loaded_channel[5] = {false, false, false, false, false};
  openvdb::FloatGrid::Ptr density_grid;
  openvdb::FloatGrid::Ptr temp_grid;
  openvdb::FloatGrid::Ptr flame_grid;
  openvdb::FloatGrid::Ptr fuel_grid;
  openvdb::Vec3SGrid::Ptr vel_grid;

  bool host_fv_built = false;
  float fv_dx = 0.05f;
  coupling::CouplingVec3 fv_origin = {};
  int32_t fv_bounds[6] = {0, 0, 0, 0, 0, 0};
  int32_t fv_num_tiles = 0;
  std::vector<int32_t> fv_tile_coords;
  std::vector<float> fv_vel_x;
  std::vector<float> fv_vel_y;
  std::vector<float> fv_vel_z;
  std::vector<float> fv_pressure;
  std::vector<float> fv_density;
  std::vector<float> fv_temperature;
  std::vector<float> fv_flame;

  ~BrickReadbackCache()
  {
    if (snap_bytes_accounted > 0) {
      g_host_snap_bytes.fetch_sub(snap_bytes_accounted, std::memory_order_relaxed);
      snap_bytes_accounted = 0;
    }
    std::lock_guard<std::mutex> guard(restored_ring_mutex());
    auto &ring = restored_display_ring();
    ring.erase(std::remove_if(ring.begin(),
                              ring.end(),
                              [this](const RestoredDisplayEntry &e) { return e.cache_tag == this; }),
               ring.end());
  }

  openvdb::math::Transform::Ptr make_transform() const
  {
    const float3 sz = math::max(domain_max - domain_min, float3(1.0e-4f));
    const double dx = double(sz.x) / double(std::max(resolution, 1));
    const double dy = double(sz.y) / double(std::max(resolution, 1));
    const double dz = double(sz.z) / double(std::max(resolution, 1));
    openvdb::Mat4d mat = openvdb::Mat4d::identity();
    mat(0, 0) = dx;
    mat(1, 1) = dy;
    mat(2, 2) = dz;
    mat(3, 0) = double(domain_min.x) + 0.5 * dx;
    mat(3, 1) = double(domain_min.y) + 0.5 * dy;
    mat(3, 2) = double(domain_min.z) + 0.5 * dz;
    return openvdb::math::Transform::createLinearTransform(mat);
  }

  std::shared_ptr<void> get_live_sim_state(const int expected_res)
  {
    std::lock_guard<std::mutex> guard(lock);
    if (state && resolution == expected_res) {
      return state;
    }
    return nullptr;
  }

  void release_gpu_state_without_snapshot()
  {
    std::lock_guard<std::mutex> guard(lock);
    state.reset();
  }

  void evict_gpu_state()
  {
    std::shared_ptr<void> local_state;
    const brickfx::Api *local_api = nullptr;
    bool need_snapshot = false;
    {
      std::lock_guard<std::mutex> guard(lock);
      if (!state) {
        return;
      }
      local_state = state;
      local_api = api;
      need_snapshot = !has_host_snapshot && local_api && local_api->snapshot_display &&
                      local_api->get_info;
    }

    /* Spill compacted FP16 display bricks (origins + occupancy + scalar s) to host RAM on the
     * async copy stream WITHOUT holding `lock` so viewport queries never stall. */
    bool snap_ok = false;
    int out_res = 0;
    int out_pages = 0;
    int out_frame = 0;
    float out_detail = 1.0f;
    std::unique_ptr<int32_t[], FreeDeleter> tmp_origins;
    std::unique_ptr<uint32_t[], FreeDeleter> tmp_occ;
    std::unique_ptr<uint32_t[], FreeDeleter> tmp_s;
    size_t accounted_bytes = 0;

    if (need_snapshot) {
      size_t max_host_bytes = size_t(6) << 30; /* 6 GiB default host replay cache cap */
      if (const char *env = std::getenv("GN_PYRO_HOST_SNAP_GB")) {
        max_host_bytes = size_t(std::clamp(std::atoi(env), 1, 64)) << 30;
      }
      int res = 0, pages = 0;
      float det = 0.0f;
      if (local_api->get_info(local_state.get(), &res, &pages, &det) && res > 0) {
        constexpr size_t bytes_per_brick = 3 * sizeof(int32_t) + 8 * sizeof(uint32_t) +
                                           512 * sizeof(uint32_t);
        const size_t est_bytes = size_t(pages) * bytes_per_brick;
        if (g_host_snap_bytes.load(std::memory_order_relaxed) + est_bytes <= max_host_bytes) {
          if (pages > 0) {
            tmp_origins = alloc_uninit<int32_t>(size_t(pages) * 3);
            tmp_occ = alloc_uninit<uint32_t>(size_t(pages) * 8);
            tmp_s = alloc_uninit<uint32_t>(size_t(pages) * 512);
          }
          if ((pages == 0 || (tmp_origins && tmp_occ && tmp_s)) &&
              local_api->snapshot_display(local_state.get(),
                                          &out_res,
                                          &out_pages,
                                          &out_frame,
                                          &out_detail,
                                          pages > 0 ? tmp_origins.get() : nullptr,
                                          pages > 0 ? tmp_occ.get() : nullptr,
                                          pages > 0 ? reinterpret_cast<uint64_t *>(tmp_s.get()) :
                                                      nullptr))
          {
            out_pages = std::clamp(out_pages, 0, pages);
            accounted_bytes = size_t(out_pages) * bytes_per_brick;
            snap_ok = true;
          }
        }
      }
    }

    std::lock_guard<std::mutex> guard(lock);
    if (snap_ok && !has_host_snapshot) {
      snap_res = out_res;
      snap_pages = out_pages;
      snap_frame = out_frame;
      snap_detail = out_detail;
      snap_origins = std::move(tmp_origins);
      snap_occ = std::move(tmp_occ);
      snap_s = std::move(tmp_s);
      has_host_snapshot = true;
      snap_bytes_accounted = accounted_bytes;
      g_host_snap_bytes.fetch_add(accounted_bytes, std::memory_order_relaxed);
    }
    state.reset();
  }

  const void *ensure_display_handle()
  {
    std::lock_guard<std::mutex> guard(lock);
    if (state) {
      return state.get();
    }
    if (!has_host_snapshot || !api || !api->restore_display || snap_pages <= 0) {
      return nullptr;
    }
    {
      std::lock_guard<std::mutex> rguard(restored_ring_mutex());
      for (const RestoredDisplayEntry &e : restored_display_ring()) {
        if (e.cache_tag == this && e.state) {
          return e.state.get();
        }
      }
    }
    void *restored_raw = api->restore_display(snap_res,
                                              snap_pages,
                                              snap_frame,
                                              snap_detail,
                                              snap_origins.get(),
                                              snap_occ.get(),
                                              reinterpret_cast<const uint64_t *>(snap_s.get()));
    if (!restored_raw) {
      return nullptr;
    }
    const brickfx::Api *api_ptr = api;
    std::shared_ptr<void> restored(restored_raw, [api_ptr](void *p) {
      if (p) {
        api_ptr->release(p);
      }
    });
    std::lock_guard<std::mutex> rguard(restored_ring_mutex());
    auto &ring = restored_display_ring();
    ring.push_back({this, restored});
    while (ring.size() > 2) {
      ring.pop_front();
    }
    return restored.get();
  }

  void ensure_raw_readback_locked()
  {
    if (raw_fetched) {
      return;
    }
    raw_fetched = true;
    if (!api || !state) {
      return;
    }
    int res = 0, pages = 0;
    float det = 0.0f;
    if (!api->get_info(state.get(), &res, &pages, &det) || pages <= 0 || res <= 0) {
      return;
    }
    raw_origins.resize(size_t(pages) * 3);
    raw_s_fp16.resize(size_t(pages) * 512 * 4);
    raw_v_fp16.resize(size_t(pages) * 512 * 4);
    if (!api->readback_bricks(
            state.get(), &res, &pages, raw_origins.data(), raw_s_fp16.data(), raw_v_fp16.data()))
    {
      raw_origins.clear();
      raw_s_fp16.clear();
      raw_v_fp16.clear();
      return;
    }
    raw_res = res;
    raw_pages = pages;
  }

  bool ensure_host_field_view_locked()
  {
    if (host_fv_built) {
      return fv_num_tiles > 0;
    }
    ensure_raw_readback_locked();
    const int res = raw_res;
    const int pages = raw_pages;
    if (pages <= 0 || res <= 0) {
      host_fv_built = true;
      fv_num_tiles = 0;
      return false;
    }

    const float3 sz = math::max(domain_max - domain_min, float3(1.0e-4f));
    const float max_dim = std::max({sz.x, sz.y, sz.z});
    const float dx_iso = max_dim / float(res);
    const float dx_x = sz.x / float(res);
    const float dx_y = sz.y / float(res);
    const float dx_z = sz.z / float(res);

    fv_dx = dx_iso;
    fv_origin = {domain_min.x, domain_min.y, domain_min.z};
    fv_bounds[0] = 0;
    fv_bounds[1] = 0;
    fv_bounds[2] = 0;
    fv_bounds[3] = std::max(1, int32_t(std::ceil(sz.x / dx_iso)));
    fv_bounds[4] = std::max(1, int32_t(std::ceil(sz.y / dx_iso)));
    fv_bounds[5] = std::max(1, int32_t(std::ceil(sz.z / dx_iso)));

    const bool is_fast_cubic = ((res & 7) == 0) &&
                               (std::abs(dx_x - dx_iso) <= 1.0e-5f * dx_iso) &&
                               (std::abs(dx_y - dx_iso) <= 1.0e-5f * dx_iso) &&
                               (std::abs(dx_z - dx_iso) <= 1.0e-5f * dx_iso);

    if (is_fast_cubic) {
      fv_num_tiles = pages;
      const size_t nvox = size_t(pages) * 512u;
      fv_tile_coords.resize(size_t(pages) * 3u);
      fv_vel_x.assign(nvox, 0.0f);
      fv_vel_y.assign(nvox, 0.0f);
      fv_vel_z.assign(nvox, 0.0f);
      fv_pressure.assign(nvox, 0.0f);
      fv_density.assign(nvox, 0.0f);
      fv_temperature.assign(nvox, 0.0f);
      fv_flame.assign(nvox, 0.0f);

      const int tiles_per_axis = res >> 3;
      threading::parallel_for(IndexRange(pages), 64, [&](const IndexRange range) {
        for (const int b : range) {
          const int bx = raw_origins[size_t(b) * 3 + 0];
          const int by = raw_origins[size_t(b) * 3 + 1];
          const int bz = raw_origins[size_t(b) * 3 + 2];
          fv_tile_coords[size_t(b) * 3 + 0] = bx;
          fv_tile_coords[size_t(b) * 3 + 1] = tiles_per_axis - 1 - bz;
          fv_tile_coords[size_t(b) * 3 + 2] = by;
          const size_t src_base = size_t(b) * 512u * 4u;
          const size_t dst_base = size_t(b) << 9u;
          for (int loc = 0; loc < 512; ++loc) {
            const size_t idx = src_base + size_t(loc) * 4u;
            const int lx = loc & 7;
            const int ly = (loc >> 3) & 7;
            const int lz = loc >> 6;
            const size_t dst = dst_base | size_t(lx | ((7 - lz) << 3) | (ly << 6));
            const float d = half_to_float(raw_s_fp16[idx + 0]);
            const float t = half_to_float(raw_s_fp16[idx + 1]);
            const float fl = half_to_float(raw_s_fp16[idx + 2]);
            const float vx = half_to_float(raw_v_fp16[idx + 0]) * sz.x;
            const float vy = -half_to_float(raw_v_fp16[idx + 2]) * sz.y;
            const float vz = half_to_float(raw_v_fp16[idx + 1]) * sz.z;
            fv_density[dst] = d;
            fv_temperature[dst] = t;
            fv_flame[dst] = fl;
            fv_vel_x[dst] = vx;
            fv_vel_y[dst] = vy;
            fv_vel_z[dst] = vz;
            fv_pressure[dst] = 0.5f * 1.225f * (vx * vx + vy * vy + vz * vz);
          }
        }
      });
    }
    else {
      Map<int3, int> gte_brick_map;
      gte_brick_map.reserve(pages);
      Map<int3, int> iso_tile_map;
      Vector<int3> iso_tiles;
      const float inv_tile_w = 1.0f / (8.0f * dx_iso);

      for (int b = 0; b < pages; ++b) {
        const int bx = raw_origins[size_t(b) * 3 + 0];
        const int by = raw_origins[size_t(b) * 3 + 1];
        const int bz = raw_origins[size_t(b) * 3 + 2];
        gte_brick_map.add_overwrite(int3(bx, by, bz), b);

        const int gx0 = bx * 8;
        const int gx1 = std::min(gx0 + 7, res - 1);
        const int gy0 = std::max(0, res - 8 - bz * 8);
        const int gy1 = std::min(res - 1, res - 1 - bz * 8);
        const int gz0 = by * 8;
        const int gz1 = std::min(gz0 + 7, res - 1);
        if (gx0 > gx1 || gy0 > gy1 || gz0 > gz1) {
          continue;
        }
        const int tx0 = std::max(0, int(std::floor(float(gx0) * dx_x * inv_tile_w)));
        const int tx1 = std::max(tx0, int(std::floor(float(gx1 + 1) * dx_x * inv_tile_w)));
        const int ty0 = std::max(0, int(std::floor(float(gy0) * dx_y * inv_tile_w)));
        const int ty1 = std::max(ty0, int(std::floor(float(gy1 + 1) * dx_y * inv_tile_w)));
        const int tz0 = std::max(0, int(std::floor(float(gz0) * dx_z * inv_tile_w)));
        const int tz1 = std::max(tz0, int(std::floor(float(gz1 + 1) * dx_z * inv_tile_w)));
        for (int tz = tz0; tz <= tz1; ++tz) {
          for (int ty = ty0; ty <= ty1; ++ty) {
            for (int tx = tx0; tx <= tx1; ++tx) {
              const int3 tc(tx, ty, tz);
              if (!iso_tile_map.contains(tc)) {
                iso_tile_map.add_new(tc, int(iso_tiles.size()));
                iso_tiles.append(tc);
              }
            }
          }
        }
      }

      fv_num_tiles = int32_t(iso_tiles.size());
      const size_t nvox = size_t(fv_num_tiles) * 512u;
      fv_tile_coords.resize(size_t(fv_num_tiles) * 3u);
      fv_vel_x.assign(nvox, 0.0f);
      fv_vel_y.assign(nvox, 0.0f);
      fv_vel_z.assign(nvox, 0.0f);
      fv_pressure.assign(nvox, 0.0f);
      fv_density.assign(nvox, 0.0f);
      fv_temperature.assign(nvox, 0.0f);
      fv_flame.assign(nvox, 0.0f);

      const float inv_dx_x = 1.0f / dx_x;
      const float inv_dx_y = 1.0f / dx_y;
      const float inv_dx_z = 1.0f / dx_z;
      threading::parallel_for(IndexRange(fv_num_tiles), 32, [&](const IndexRange range) {
        for (const int t_idx : range) {
          const int3 tc = iso_tiles[t_idx];
          fv_tile_coords[size_t(t_idx) * 3 + 0] = tc.x;
          fv_tile_coords[size_t(t_idx) * 3 + 1] = tc.y;
          fv_tile_coords[size_t(t_idx) * 3 + 2] = tc.z;
          const size_t dst_base = size_t(t_idx) << 9u;
          for (int lz = 0; lz < 8; ++lz) {
            const float wz = (float(tc.z * 8 + lz) + 0.5f) * dx_iso;
            const int gz = int(std::floor(wz * inv_dx_z));
            if (gz < 0 || gz >= res) {
              continue;
            }
            for (int ly = 0; ly < 8; ++ly) {
              const float wy = (float(tc.y * 8 + ly) + 0.5f) * dx_iso;
              const int gy = int(std::floor(wy * inv_dx_y));
              if (gy < 0 || gy >= res) {
                continue;
              }
              const int uz = res - 1 - gy;
              const int bz = uz >> 3;
              const int by = gz >> 3;
              for (int lx = 0; lx < 8; ++lx) {
                const float wx = (float(tc.x * 8 + lx) + 0.5f) * dx_iso;
                const int gx = int(std::floor(wx * inv_dx_x));
                if (gx < 0 || gx >= res) {
                  continue;
                }
                const int *b_ptr = gte_brick_map.lookup_ptr(int3(gx >> 3, by, bz));
                if (b_ptr == nullptr) {
                  continue;
                }
                const size_t loc = size_t((gx & 7) | ((gz & 7) << 3) | ((uz & 7) << 6));
                const size_t idx = size_t(*b_ptr) * 512u * 4u + loc * 4u;
                const size_t dst = dst_base | size_t(lx | (ly << 3) | (lz << 6));
                const float d = half_to_float(raw_s_fp16[idx + 0]);
                const float t = half_to_float(raw_s_fp16[idx + 1]);
                const float fl = half_to_float(raw_s_fp16[idx + 2]);
                const float vx = half_to_float(raw_v_fp16[idx + 0]) * sz.x;
                const float vy = -half_to_float(raw_v_fp16[idx + 2]) * sz.y;
                const float vz = half_to_float(raw_v_fp16[idx + 1]) * sz.z;
                fv_density[dst] = d;
                fv_temperature[dst] = t;
                fv_flame[dst] = fl;
                fv_vel_x[dst] = vx;
                fv_vel_y[dst] = vy;
                fv_vel_z[dst] = vz;
                fv_pressure[dst] = 0.5f * 1.225f * (vx * vx + vy * vy + vz * vz);
              }
            }
          }
        }
      });
    }

    host_fv_built = true;
    return fv_num_tiles > 0;
  }

  coupling::MultiCudaFieldView build_host_field_view_locked() const
  {
    coupling::MultiCudaFieldView fv{};
    if (fv_num_tiles <= 0) {
      return fv;
    }
    fv.valid = true;
    fv.on_device = false;
    fv.device_id = 0;
    fv.num_tiles = fv_num_tiles;
    fv.dx = fv_dx;
    fv.origin = fv_origin;
    std::copy_n(fv_bounds, 6, fv.bounds);
    fv.fluid_density = 1.225f;
    fv.vel_is_mac_staggered = false;
    fv.tile_coords = fv_tile_coords.data();
    fv.vel_x = fv_vel_x.data();
    fv.vel_y = fv_vel_y.data();
    fv.vel_z = fv_vel_z.data();
    fv.pressure = fv_pressure.data();
    fv.density = fv_density.data();
    fv.temperature = fv_temperature.data();
    fv.flame = fv_flame.data();
    return fv;
  }

  /** Lazily materialize ONLY the requested channel (`0=density, 1=temp, 2=flame, 3=vel, 4=fuel`)
   * using parallel direct OpenVDB 8x8x8 LeafNode buffer writes (10x faster than single-threaded
   * `setValue` across all channels). */
  void ensure_channel_loaded(const int channel_idx)
  {
    if (channel_idx < 0 || channel_idx > 4) {
      return;
    }
    std::lock_guard<std::mutex> guard(lock);
    if (loaded_channel[channel_idx]) {
      return;
    }
    loaded_channel[channel_idx] = true;
    auto tf = make_transform();

    if (channel_idx != 3) {
      openvdb::FloatGrid::Ptr grid = openvdb::FloatGrid::create(0.0f);
      grid->setTransform(tf);
      grid->setGridClass(openvdb::GRID_FOG_VOLUME);
      grid->setName(channel_idx == 0 ? "density" :
                    (channel_idx == 1 ? "temperature" :
                                        (channel_idx == 2 ? "flame" : "fuel")));

      const float thresh = (channel_idx == 1) ? 1.0e-3f : 1.0e-4f;
      const int raw_comp = (channel_idx == 4) ? 3 : channel_idx;
      if (!state && has_host_snapshot && snap_pages > 0 && snap_res > 0) {
        const int res = snap_res;
        const int pages = snap_pages;
        if ((res & 7) == 0) {
          using LeafT = openvdb::FloatTree::LeafNodeType;
          auto &tree = grid->tree();
          std::vector<LeafT *> leaves(pages, nullptr);
          for (int b = 0; b < pages; ++b) {
            const int bx = snap_origins[b * 3 + 0] * 8;
            const int by = snap_origins[b * 3 + 1] * 8;
            const int bz = snap_origins[b * 3 + 2] * 8;
            leaves[b] = tree.touchLeaf(openvdb::Coord(bx, res - 8 - bz, by));
          }
          threading::parallel_for(IndexRange(pages), 64, [&](const IndexRange range) {
            for (const int b : range) {
              LeafT *leaf = leaves[b];
              const size_t base = size_t(b) * 512;
              for (int loc = 0; loc < 512; ++loc) {
                const uint32_t packed = snap_s[base + loc];
                float val = 0.0f;
                if (channel_idx == 0) {
                  const float r = float(packed & 0x3FFu) * (1.0f / 1023.0f);
                  val = r * r * 16.0f;
                }
                else if (channel_idx == 1) {
                  const float r = float((packed >> 10) & 0x3FFu) * (1.0f / 1023.0f);
                  val = r * r * 16.0f;
                }
                else if (channel_idx == 2) {
                  const float r = float((packed >> 20) & 0xFFu) * (1.0f / 255.0f);
                  val = r * r * 12.0f;
                }
                else {
                  const float r = float((packed >> 28) & 0xFu) * (1.0f / 15.0f);
                  val = r * r * 8.0f;
                }
                if (val <= thresh) {
                  continue;
                }
                const int lx = loc & 7;
                const int ly = (loc >> 3) & 7;
                const int lz = loc >> 6;
                const openvdb::Index off = LeafT::coordToOffset(openvdb::Coord(lx, 7 - lz, ly));
                leaf->setValueOn(off, val);
              }
            }
          });
        }
        else {
          auto acc = grid->getAccessor();
          for (int b = 0; b < pages; ++b) {
            const int bx = snap_origins[b * 3 + 0] * 8;
            const int by = snap_origins[b * 3 + 1] * 8;
            const int bz = snap_origins[b * 3 + 2] * 8;
            const size_t base = size_t(b) * 512;
            for (int loc = 0; loc < 512; ++loc) {
              const uint32_t packed = snap_s[base + loc];
              float val = 0.0f;
              if (channel_idx == 0) {
                const float r = float(packed & 0x3FFu) * (1.0f / 1023.0f);
                val = r * r * 16.0f;
              }
              else if (channel_idx == 1) {
                const float r = float((packed >> 10) & 0x3FFu) * (1.0f / 1023.0f);
                val = r * r * 16.0f;
              }
              else if (channel_idx == 2) {
                const float r = float((packed >> 20) & 0xFFu) * (1.0f / 255.0f);
                val = r * r * 12.0f;
              }
              else {
                const float r = float((packed >> 28) & 0xFu) * (1.0f / 15.0f);
                val = r * r * 8.0f;
              }
              if (val > thresh) {
                const int gx = bx + (loc & 7);
                const int gy = by + ((loc >> 3) & 7);
                const int gz = bz + (loc >> 6);
                acc.setValue(openvdb::Coord(gx, res - 1 - gz, gy), val);
              }
            }
          }
        }
      }
      else {
        ensure_raw_readback_locked();
        const int res = raw_res;
        const int pages = raw_pages;
        if (pages > 0 && res > 0) {
          if ((res & 7) == 0) {
            using LeafT = openvdb::FloatTree::LeafNodeType;
            auto &tree = grid->tree();
            std::vector<LeafT *> leaves(pages, nullptr);
            for (int b = 0; b < pages; ++b) {
              const int bx = raw_origins[b * 3 + 0] * 8;
              const int by = raw_origins[b * 3 + 1] * 8;
              const int bz = raw_origins[b * 3 + 2] * 8;
              leaves[b] = tree.touchLeaf(openvdb::Coord(bx, res - 8 - bz, by));
            }
            threading::parallel_for(IndexRange(pages), 64, [&](const IndexRange range) {
              for (const int b : range) {
                LeafT *leaf = leaves[b];
                const size_t base = size_t(b) * 512 * 4;
                for (int loc = 0; loc < 512; ++loc) {
                  const float val = half_to_float(raw_s_fp16[base + size_t(loc) * 4 + raw_comp]);
                  if (val <= thresh) {
                    continue;
                  }
                  const int lx = loc & 7;
                  const int ly = (loc >> 3) & 7;
                  const int lz = loc >> 6;
                  const openvdb::Index off = LeafT::coordToOffset(openvdb::Coord(lx, 7 - lz, ly));
                  leaf->setValueOn(off, val);
                }
              }
            });
          }
          else {
            auto acc = grid->getAccessor();
            for (int b = 0; b < pages; ++b) {
              const int bx = raw_origins[b * 3 + 0] * 8;
              const int by = raw_origins[b * 3 + 1] * 8;
              const int bz = raw_origins[b * 3 + 2] * 8;
              const size_t base = size_t(b) * 512 * 4;
              for (int loc = 0; loc < 512; ++loc) {
                const float val = half_to_float(raw_s_fp16[base + size_t(loc) * 4 + raw_comp]);
                if (val > thresh) {
                  const int gx = bx + (loc & 7);
                  const int gy = by + ((loc >> 3) & 7);
                  const int gz = bz + (loc >> 6);
                  acc.setValue(openvdb::Coord(gx, res - 1 - gz, gy), val);
                }
              }
            }
          }
        }
      }

      if (channel_idx == 0) {
        density_grid = std::move(grid);
      }
      else if (channel_idx == 1) {
        temp_grid = std::move(grid);
      }
      else if (channel_idx == 2) {
        flame_grid = std::move(grid);
      }
      else {
        fuel_grid = std::move(grid);
      }
      return;
    }

    /* Channel 3: Velocity (Vec3SGrid). */
    vel_grid = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.0f));
    vel_grid->setTransform(tf);
    vel_grid->setGridClass(openvdb::GRID_UNKNOWN);
    vel_grid->setName("vel");
    ensure_raw_readback_locked();
    const int res = raw_res;
    const int pages = raw_pages;
    if (pages <= 0 || res <= 0) {
      return;
    }
    const float3 sz = math::max(domain_max - domain_min, float3(1.0e-4f));
    if ((res & 7) == 0) {
      using LeafT = openvdb::Vec3STree::LeafNodeType;
      auto &tree = vel_grid->tree();
      std::vector<LeafT *> leaves(pages, nullptr);
      for (int b = 0; b < pages; ++b) {
        const int bx = raw_origins[b * 3 + 0] * 8;
        const int by = raw_origins[b * 3 + 1] * 8;
        const int bz = raw_origins[b * 3 + 2] * 8;
        leaves[b] = tree.touchLeaf(openvdb::Coord(bx, res - 8 - bz, by));
      }
      threading::parallel_for(IndexRange(pages), 64, [&](const IndexRange range) {
        for (const int b : range) {
          LeafT *leaf = leaves[b];
          const size_t base = size_t(b) * 512 * 4;
          for (int loc = 0; loc < 512; ++loc) {
            const size_t idx = base + size_t(loc) * 4;
            const float d = half_to_float(raw_s_fp16[idx + 0]);
            const float t = half_to_float(raw_s_fp16[idx + 1]);
            const float fl = half_to_float(raw_s_fp16[idx + 2]);
            const float fu = half_to_float(raw_s_fp16[idx + 3]);
            if (d <= 1.0e-4f && t <= 1.0e-3f && fl <= 1.0e-4f && fu <= 1.0e-4f) {
              continue;
            }
            const float vx = half_to_float(raw_v_fp16[idx + 0]) * sz.x;
            const float vy = half_to_float(raw_v_fp16[idx + 1]) * sz.z;
            const float vz = half_to_float(raw_v_fp16[idx + 2]) * sz.y;
            const int lx = loc & 7;
            const int ly = (loc >> 3) & 7;
            const int lz = loc >> 6;
            const openvdb::Index off = LeafT::coordToOffset(openvdb::Coord(lx, 7 - lz, ly));
            leaf->setValueOn(off, openvdb::Vec3s(vx, -vz, vy));
          }
        }
      });
    }
    else {
      auto v_acc = vel_grid->getAccessor();
      for (int b = 0; b < pages; ++b) {
        const int bx = raw_origins[b * 3 + 0] * 8;
        const int by = raw_origins[b * 3 + 1] * 8;
        const int bz = raw_origins[b * 3 + 2] * 8;
        const size_t base = size_t(b) * 512 * 4;
        for (int loc = 0; loc < 512; ++loc) {
          const size_t idx = base + size_t(loc) * 4;
          const float d = half_to_float(raw_s_fp16[idx + 0]);
          const float t = half_to_float(raw_s_fp16[idx + 1]);
          const float fl = half_to_float(raw_s_fp16[idx + 2]);
          const float fu = half_to_float(raw_s_fp16[idx + 3]);
          if (d <= 1.0e-4f && t <= 1.0e-3f && fl <= 1.0e-4f && fu <= 1.0e-4f) {
            continue;
          }
          const int gx = bx + (loc & 7);
          const int gy = by + ((loc >> 3) & 7);
          const int gz = bz + (loc >> 6);
          const float vx = half_to_float(raw_v_fp16[idx + 0]) * sz.x;
          const float vy = half_to_float(raw_v_fp16[idx + 1]) * sz.z;
          const float vz = half_to_float(raw_v_fp16[idx + 2]) * sz.y;
          v_acc.setValue(openvdb::Coord(gx, res - 1 - gz, gy), openvdb::Vec3s(vx, -vz, vy));
        }
      }
    }
  }
};

class PyroBrickPoolDisplaySource final : public bke::volume_grid::VolumeGpuDisplaySource,
                                         public bke::volume_grid::VolumeLeafStatsProvider {
 private:
  std::shared_ptr<BrickReadbackCache> cache_;
  int channel_idx_ = 0;

 public:
  PyroBrickPoolDisplaySource(std::shared_ptr<BrickReadbackCache> cache, const int channel_idx = 0)
      : cache_(std::move(cache)), channel_idx_(channel_idx)
  {
  }

  bool leaf_stats(bke::volume_grid::VolumeLeafStats &r_stats) const override
  {
#ifdef _WIN32
    if (!cache_ || channel_idx_ < 0 || channel_idx_ >= 5) {
      return false;
    }
    std::lock_guard<std::mutex> guard(cache_->lock);
    if (!cache_->state || cache_->raw_fetched || cache_->loaded_channel[channel_idx_]) {
      return false;
    }
    if (!cache_->have_leaf_stats) {
      /* The simulation owns a reference to the loaded module for its lifetime. */
      static const auto query = reinterpret_cast<brickfx::QueryLeafStats>(
          GetProcAddress(GetModuleHandleW(L"gte_pyro_pool.dll"), "gte_brick_leaf_stats_v1"));
      if (!query || !query(cache_->state.get(), cache_->leaf_stats)) {
        return false;
      }
      cache_->have_leaf_stats = true;
    }
    const auto &s = cache_->leaf_stats[channel_idx_];
    r_stats.count = int64_t(s.count);
    std::copy_n(s.lo, 3, r_stats.min);
    std::copy_n(s.hi, 3, r_stats.max);
    return true;
#else
    UNUSED_VARS(r_stats);
    return false;
#endif
  }

  bool get_desc(bke::volume_grid::VolumeGpuDisplayDesc &r_desc) const override
  {
    if (!cache_) {
      return false;
    }
    std::lock_guard<std::mutex> guard(cache_->lock);
    if (!cache_->state && !cache_->has_host_snapshot) {
      return false;
    }
    const int res = std::max(cache_->resolution, 1);
    r_desc.resolution[0] = res;
    r_desc.resolution[1] = res;
    r_desc.resolution[2] = res;
    r_desc.channels = 1;
    r_desc.bounds_min[0] = cache_->domain_min.x;
    r_desc.bounds_min[1] = cache_->domain_min.y;
    r_desc.bounds_min[2] = cache_->domain_min.z;
    r_desc.bounds_max[0] = cache_->domain_max.x;
    r_desc.bounds_max[1] = cache_->domain_max.y;
    r_desc.bounds_max[2] = cache_->domain_max.z;
    r_desc.snapshot_id = 0;
    r_desc.is_empty = false;

    const float3 sz = math::max(cache_->domain_max - cache_->domain_min, float3(1.0e-4f));
    float4x4 t2o = float4x4::identity();
    t2o[0][0] = sz.x;
    t2o[1][1] = sz.y;
    t2o[2][2] = sz.z;
    t2o[3][0] = cache_->domain_min.x;
    t2o[3][1] = cache_->domain_min.y;
    t2o[3][2] = cache_->domain_min.z;
    std::memcpy(r_desc.texture_to_object, t2o.ptr(), sizeof(r_desc.texture_to_object));
    return true;
  }

  bool copy_to_gl_pbo(int64_t /*gl_pbo_handle*/, size_t /*byte_size*/) const override
  {
    return false;
  }

  bool copy_to_mapped_pbo(void * /*mapped_ptr*/, size_t /*byte_size*/) const override
  {
    return false;
  }

  const void *brick_pool_handle() const override
  {
    if (!cache_) {
      return nullptr;
    }
    return cache_->ensure_display_handle();
  }

  std::shared_ptr<void> live_sim_state(const int expected_res) const
  {
    if (!cache_) {
      return nullptr;
    }
    return cache_->get_live_sim_state(expected_res);
  }

  const std::shared_ptr<BrickReadbackCache> &cache() const
  {
    return cache_;
  }

  bool get_brick_domain(float r_domain_min[3],
                        float r_domain_max[3],
                        int &r_resolution,
                        float &r_detail) const override
  {
    if (!cache_) {
      return false;
    }
    std::lock_guard<std::mutex> guard(cache_->lock);
    if (!cache_->state && !cache_->has_host_snapshot) {
      return false;
    }
    r_domain_min[0] = cache_->domain_min.x;
    r_domain_min[1] = cache_->domain_min.y;
    r_domain_min[2] = cache_->domain_min.z;
    r_domain_max[0] = cache_->domain_max.x;
    r_domain_max[1] = cache_->domain_max.y;
    r_domain_max[2] = cache_->domain_max.z;
    r_resolution = cache_->resolution;
    r_detail = cache_->detail;
    return true;
  }

  int brick_channel_index() const override
  {
    return channel_idx_;
  }

  bool sample_points_gpu(const int interpolation,
                         const float *positions_xyz,
                         const int count,
                         float *r_values) const override
  {
    if (!cache_ || !cache_->api || !cache_->api->sample_points || !positions_xyz || !r_values ||
        count <= 0)
    {
      return false;
    }
    const void *handle = cache_->ensure_display_handle();
    if (!handle) {
      return false;
    }
    const float dmin[3] = {cache_->domain_min.x, cache_->domain_min.y, cache_->domain_min.z};
    const float dmax[3] = {cache_->domain_max.x, cache_->domain_max.y, cache_->domain_max.z};
    return cache_->api->sample_points(
               handle, channel_idx_, interpolation, dmin, dmax, positions_xyz, count, r_values) !=
           0;
  }

  bool scatter_points_gpu(const int mode,
                          const float density_or_threshold,
                          const float spacing_xyz[3],
                          const int seed,
                          const int max_points,
                          std::vector<float> &r_positions_xyz) const override
  {
    if (!cache_ || !cache_->api || !cache_->api->scatter_points || channel_idx_ < 0 ||
        channel_idx_ == 3 || channel_idx_ > 4 || max_points <= 0)
    {
      return false;
    }
    const void *handle = cache_->ensure_display_handle();
    if (!handle) {
      return false;
    }
    const float dmin[3] = {cache_->domain_min.x, cache_->domain_min.y, cache_->domain_min.z};
    const float dmax[3] = {cache_->domain_max.x, cache_->domain_max.y, cache_->domain_max.z};
    /* Use uninitialized buffer to avoid zero-filling 24 MB per grid before GPU D2H copy. */
    std::unique_ptr<float[], FreeDeleter> tmp_pos = alloc_uninit<float>(size_t(max_points) * 3);
    if (!tmp_pos) {
      r_positions_xyz.clear();
      return false;
    }
    int out_count = 0;
    if (!cache_->api->scatter_points(handle,
                                     channel_idx_,
                                     mode,
                                     density_or_threshold,
                                     spacing_xyz,
                                     seed,
                                     dmin,
                                     dmax,
                                     max_points,
                                     tmp_pos.get(),
                                     &out_count))
    {
      r_positions_xyz.clear();
      return false;
    }
    const size_t n_floats = size_t(std::max(out_count, 0)) * 3;
    r_positions_xyz.assign(tmp_pos.get(), tmp_pos.get() + n_floats);
    return true;
  }
};

static void add_brick_lazy_scalar_grid(Volume &volume,
                                       const StringRef grid_name,
                                       const std::shared_ptr<BrickReadbackCache> &cache,
                                       const int channel_idx)
{
  openvdb::FloatGrid::Ptr meta = openvdb::FloatGrid::create(0.0f);
  meta->setTransform(cache->make_transform());
  meta->setGridClass(openvdb::GRID_FOG_VOLUME);
  meta->setName(std::string(grid_name));
  meta->insertMeta("bikini_pyro_sim", openvdb::BoolMetadata(true));

  auto lazy_fn = [cache, channel_idx]() -> bke::volume_grid::LazyLoadedGrid {
    cache->ensure_channel_loaded(channel_idx);
    bke::volume_grid::LazyLoadedGrid out;
    if (channel_idx == 0) {
      out.grid = cache->density_grid;
    }
    else if (channel_idx == 1) {
      out.grid = cache->temp_grid;
    }
    else if (channel_idx == 2) {
      out.grid = cache->flame_grid;
    }
    else {
      out.grid = cache->fuel_grid;
    }
    return out;
  };
  bke::GVolumeGrid vol_grid(
      MEM_new<bke::VolumeGridData>(__func__, std::move(lazy_fn), std::move(meta)));
  vol_grid->set_gpu_display_source(
      std::make_shared<PyroBrickPoolDisplaySource>(cache, channel_idx));
  if (const bke::VolumeGridData *existing = BKE_volume_grid_find(&volume, grid_name)) {
    BKE_volume_grid_remove(&volume, existing);
  }
  const bke::VolumeGridData *gd = vol_grid.release();
  BKE_volume_grid_add(&volume, *gd);
}

static void add_brick_lazy_velocity_grid(Volume &volume,
                                         const StringRef grid_name,
                                         const std::shared_ptr<BrickReadbackCache> &cache)
{
  openvdb::Vec3SGrid::Ptr meta = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.0f));
  meta->setTransform(cache->make_transform());
  meta->setGridClass(openvdb::GRID_UNKNOWN);
  meta->setName(std::string(grid_name));

  auto lazy_fn = [cache]() -> bke::volume_grid::LazyLoadedGrid {
    cache->ensure_channel_loaded(3);
    bke::volume_grid::LazyLoadedGrid out;
    out.grid = cache->vel_grid;
    return out;
  };
  bke::GVolumeGrid vol_grid(
      MEM_new<bke::VolumeGridData>(__func__, std::move(lazy_fn), std::move(meta)));
  vol_grid->set_gpu_display_source(std::make_shared<PyroBrickPoolDisplaySource>(cache, 3));
  if (const bke::VolumeGridData *existing = BKE_volume_grid_find(&volume, grid_name)) {
    BKE_volume_grid_remove(&volume, existing);
  }
  const bke::VolumeGridData *gd = vol_grid.release();
  BKE_volume_grid_add(&volume, *gd);
}

class AsyncSnapshotWorker {
 private:
  std::mutex mtx_;
  std::condition_variable cv_work_;
  std::condition_variable cv_space_;
  std::deque<std::shared_ptr<BrickReadbackCache>> queue_;
  std::thread worker_;
  bool running_ = false;
  bool stop_ = false;

  void run_loop()
  {
    for (;;) {
      std::shared_ptr<BrickReadbackCache> item;
      {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_work_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
        if (stop_ && queue_.empty()) {
          return;
        }
        item = std::move(queue_.front());
        queue_.pop_front();
        cv_space_.notify_all();
      }
      if (item) {
        item->evict_gpu_state();
      }
    }
  }

 public:
  void enqueue(std::shared_ptr<BrickReadbackCache> item)
  {
    if (!item) {
      return;
    }
    std::unique_lock<std::mutex> lk(mtx_);
    if (!running_) {
      stop_ = false;
      running_ = true;
      worker_ = std::thread([this]() { run_loop(); });
    }
    /* Bound in-flight eviction queue to 1 frame so 6 GiB GPUs never spill into WDDM shared RAM
     * while still overlapping D2H snapshot copies with the next GPU solve step. */
    cv_space_.wait(lk, [&]() { return stop_ || queue_.size() < 1; });
    if (stop_) {
      lk.unlock();
      item->release_gpu_state_without_snapshot();
      return;
    }
    queue_.push_back(std::move(item));
    cv_work_.notify_one();
  }

  void stop_and_clear()
  {
    std::thread to_join;
    std::deque<std::shared_ptr<BrickReadbackCache>> dropped;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      if (!running_) {
        return;
      }
      stop_ = true;
      dropped.swap(queue_);
      cv_work_.notify_all();
      cv_space_.notify_all();
      to_join = std::move(worker_);
      running_ = false;
    }
    for (auto &item : dropped) {
      if (item) {
        item->release_gpu_state_without_snapshot();
      }
    }
    if (to_join.joinable()) {
      to_join.join();
    }
  }

  ~AsyncSnapshotWorker()
  {
    stop_and_clear();
  }
};

static AsyncSnapshotWorker &snapshot_worker()
{
  static AsyncSnapshotWorker w;
  return w;
}
#endif

/* Convert Blender Z-up local position to GTE Y-up normalized [0,1]^3 coordinates. */
static float3 world_to_gte_norm(const float3 &p, const float3 &bmin, const float3 &bmax)
{
  const float3 sz = math::max(bmax - bmin, float3(1.0e-4f));
  return float3((p.x - bmin.x) / sz.x, (p.z - bmin.z) / sz.z, (bmax.y - p.y) / sz.y);
}

static float3 dir_to_gte(const float3 &v)
{
  return float3(v.x, v.z, -v.y);
}

struct HostColliderBvh {
  std::vector<brickfx::ColliderBvhNode> nodes;
  std::vector<brickfx::ColliderTri> tris;
  brickfx::ColliderMesh desc{};
};

struct CachedColliderEntry {
  uint64_t hash = 0;
  std::shared_ptr<const HostColliderBvh> bvh;
};

static std::mutex &collider_bvh_cache_mutex()
{
  static std::mutex m;
  return m;
}

static std::deque<CachedColliderEntry> &collider_bvh_cache()
{
  static std::deque<CachedColliderEntry> cache;
  return cache;
}

static uint64_t hash_static_collider(const Span<float3> pos,
                                     const int64_t tri_count,
                                     const float3 &bmin,
                                     const float3 &bmax,
                                     const int res,
                                     const float solid_offset,
                                     const float friction)
{
  uint64_t h = 14695981039346656037ULL;
  auto mix_u64 = [&](const uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
  auto mix_bytes = [&](const void *ptr, const size_t nbytes) {
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    size_t i = 0;
    for (; i + 8 <= nbytes; i += 8) {
      uint64_t word = 0;
      std::memcpy(&word, p + i, 8);
      mix_u64(word);
    }
    for (; i < nbytes; ++i) {
      h = (h ^ uint64_t(p[i])) * 1099511628211ULL;
    }
  };
  const int64_t vcount = pos.size();
  mix_u64(uint64_t(vcount));
  mix_u64(uint64_t(tri_count));
  mix_u64(uint64_t(res));
  mix_bytes(&bmin, sizeof(bmin));
  mix_bytes(&bmax, sizeof(bmax));
  mix_bytes(&solid_offset, sizeof(solid_offset));
  mix_bytes(&friction, sizeof(friction));
  if (!pos.is_empty()) {
    mix_bytes(pos.data(), size_t(pos.size()) * sizeof(float3));
  }
  return h ? h : 1ULL;
}

static int build_bvh_recursive(std::vector<brickfx::ColliderTri> &tris,
                               std::vector<brickfx::ColliderBvhNode> &nodes,
                               const int start,
                               const int end)
{
  const int node_idx = int(nodes.size());
  nodes.push_back({});
  float bmin[3] = {1.0e30f, 1.0e30f, 1.0e30f};
  float bmax[3] = {-1.0e30f, -1.0e30f, -1.0e30f};
  float cmin[3] = {1.0e30f, 1.0e30f, 1.0e30f};
  float cmax[3] = {-1.0e30f, -1.0e30f, -1.0e30f};
  for (int i = start; i < end; ++i) {
    const auto &t = tris[i];
    for (int a = 0; a < 3; ++a) {
      bmin[a] = std::min(bmin[a], t.bmin[a]);
      bmax[a] = std::max(bmax[a], t.bmax[a]);
      const float c = 0.5f * (t.bmin[a] + t.bmax[a]);
      cmin[a] = std::min(cmin[a], c);
      cmax[a] = std::max(cmax[a], c);
    }
  }
  const int count = end - start;
  if (count <= 4) {
    auto &nd = nodes[node_idx];
    std::copy_n(bmin, 3, nd.bmin);
    std::copy_n(bmax, 3, nd.bmax);
    nd.left = -(start + 1);
    nd.right = count;
    return node_idx;
  }
  int axis = 0;
  float best_ext = cmax[0] - cmin[0];
  if (cmax[1] - cmin[1] > best_ext) {
    axis = 1;
    best_ext = cmax[1] - cmin[1];
  }
  if (cmax[2] - cmin[2] > best_ext) {
    axis = 2;
  }
  const int mid = start + count / 2;
  std::nth_element(tris.begin() + start,
                   tris.begin() + mid,
                   tris.begin() + end,
                   [axis](const brickfx::ColliderTri &a, const brickfx::ColliderTri &b) {
                     return (a.bmin[axis] + a.bmax[axis]) < (b.bmin[axis] + b.bmax[axis]);
                   });
  const int left_idx = build_bvh_recursive(tris, nodes, start, mid);
  const int right_idx = build_bvh_recursive(tris, nodes, mid, end);
  auto &nd = nodes[node_idx];
  std::copy_n(bmin, 3, nd.bmin);
  std::copy_n(bmax, 3, nd.bmax);
  nd.left = left_idx;
  nd.right = right_idx;
  return node_idx;
}

static std::shared_ptr<const HostColliderBvh> build_host_collider_bvh(
    const PyroColliderInput &in,
    const float3 &bmin,
    const float3 &bmax,
    const int res,
    const float vox,
    const float dt_frame)
{
  if (!in.enabled || in.mesh == nullptr || in.mesh->verts_num <= 0 || in.mesh->faces_num <= 0) {
    return nullptr;
  }
  const Mesh &mesh = *in.mesh;
  const Span<float3> pos = mesh.vert_positions();
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<int3> corner_tris = mesh.corner_tris();
  if (corner_tris.is_empty()) {
    return nullptr;
  }
  const float3 dom_sz = math::max(bmax - bmin, float3(1.0e-4f));
  const float fres = float(res);

  std::vector<float3> v_vel;
  float3 avg_vel(0.0f);
  constexpr float max_v_gte = 8.0f;
  const auto clamp_gte_vel = [](float3 vg) -> float3 {
    const float len2 = math::length_squared(vg);
    if (len2 > max_v_gte * max_v_gte) {
      vg *= (max_v_gte / std::sqrt(len2));
    }
    return vg;
  };
  bool is_animated = (in.motion_mode == PyroCollisionMotionMode::Animated);
  if (in.motion_mode != PyroCollisionMotionMode::Static && dt_frame > 1.0e-6f) {
    if (in.previous_mesh != nullptr && in.previous_mesh->verts_num == mesh.verts_num) {
      const Span<float3> prev = in.previous_mesh->vert_positions();
      const float inv_dt = 1.0f / dt_frame;
      float max_v2 = 0.0f;
      v_vel.assign(pos.size(), float3(0.0f));
      for (const int64_t i : pos.index_range()) {
        const float3 vw = (pos[i] - prev[i]) * inv_dt;
        const float3 vg = clamp_gte_vel(float3(vw.x / dom_sz.x, vw.z / dom_sz.z, -vw.y / dom_sz.y));
        v_vel[i] = vg;
        avg_vel += vg;
        max_v2 = std::max(max_v2, math::length_squared(vg));
      }
      avg_vel /= float(std::max<int64_t>(1, pos.size()));
      if (max_v2 > 1.0e-10f) {
        is_animated = true;
      }
      else {
        v_vel.clear();
      }
    }
    else {
      const bke::AttributeAccessor attrs = mesh.attributes();
      if (const bke::GAttributeReader vel_r = attrs.lookup("velocity", bke::AttrDomain::Point)) {
        if (vel_r.varray.type().is<float3>()) {
          const VArray<float3> va = vel_r.varray.typed<float3>();
          v_vel.assign(pos.size(), float3(0.0f));
          for (const int64_t i : pos.index_range()) {
            const float3 vw = va[i];
            const float3 vg = clamp_gte_vel(
                float3(vw.x / dom_sz.x, vw.z / dom_sz.z, -vw.y / dom_sz.y));
            v_vel[i] = vg;
            avg_vel += vg;
          }
          avg_vel /= float(std::max<int64_t>(1, pos.size()));
          is_animated = true;
        }
      }
    }
  }

  /* Static collider fast path: reuse cached Host BVH when mesh geometry & domain match. */
  uint64_t static_hash = 0;
  if (!is_animated && v_vel.empty()) {
    static_hash = hash_static_collider(
        pos, corner_tris.size(), bmin, bmax, res, in.solid_offset, in.friction);
    std::lock_guard<std::mutex> guard(collider_bvh_cache_mutex());
    for (const CachedColliderEntry &e : collider_bvh_cache()) {
      if (e.hash == static_hash && e.bvh) {
        return e.bvh;
      }
    }
  }

  auto out = std::make_shared<HostColliderBvh>();
  std::vector<float3> v_grid(pos.size());
  threading::parallel_for(pos.index_range(), 4096, [&](const IndexRange range) {
    for (const int64_t i : range) {
      v_grid[i] = world_to_gte_norm(pos[i], bmin, bmax) * fres;
    }
  });

  const int64_t n_tris = corner_tris.size();
  out->tris.resize(size_t(n_tris));
  const bool has_vel = !v_vel.empty();
  threading::parallel_for(IndexRange(n_tris), 2048, [&](const IndexRange range) {
    for (const int64_t t : range) {
      const int3 ct = corner_tris[t];
      const int i0 = corner_verts[ct.x];
      const int i1 = corner_verts[ct.y];
      const int i2 = corner_verts[ct.z];
      const float3 p0 = v_grid[i0];
      const float3 p1 = v_grid[i1];
      const float3 p2 = v_grid[i2];
      const float3 tmin = math::min(p0, math::min(p1, p2));
      const float3 tmax = math::max(p0, math::max(p1, p2));
      brickfx::ColliderTri tr{};
      tr.v0[0] = p0.x; tr.v0[1] = p0.y; tr.v0[2] = p0.z;
      tr.v1[0] = p1.x; tr.v1[1] = p1.y; tr.v1[2] = p1.z;
      tr.v2[0] = p2.x; tr.v2[1] = p2.y; tr.v2[2] = p2.z;
      if (has_vel) {
        tr.vel0[0] = v_vel[i0].x; tr.vel0[1] = v_vel[i0].y; tr.vel0[2] = v_vel[i0].z;
        tr.vel1[0] = v_vel[i1].x; tr.vel1[1] = v_vel[i1].y; tr.vel1[2] = v_vel[i1].z;
        tr.vel2[0] = v_vel[i2].x; tr.vel2[1] = v_vel[i2].y; tr.vel2[2] = v_vel[i2].z;
      }
      tr.bmin[0] = tmin.x; tr.bmin[1] = tmin.y; tr.bmin[2] = tmin.z;
      tr.bmax[0] = tmax.x; tr.bmax[1] = tmax.y; tr.bmax[2] = tmax.z;
      out->tris[size_t(t)] = tr;
    }
  });
  out->nodes.clear();
  out->nodes.reserve(out->tris.size());
  build_bvh_recursive(out->tris, out->nodes, 0, int(out->tris.size()));

  out->desc.nodes = out->nodes.data();
  out->desc.node_count = int(out->nodes.size());
  out->desc.tris = out->tris.data();
  out->desc.tri_count = int(out->tris.size());
  if (!out->nodes.empty()) {
    std::copy_n(out->nodes[0].bmin, 3, out->desc.bmin);
    std::copy_n(out->nodes[0].bmax, 3, out->desc.bmax);
  }
  out->desc.avg_vel[0] = avg_vel.x;
  out->desc.avg_vel[1] = avg_vel.y;
  out->desc.avg_vel[2] = avg_vel.z;
  out->desc.solid_offset = in.solid_offset / std::max(vox, 1.0e-4f);
  out->desc.friction = std::clamp(in.friction, 0.0f, 1.0f);
  out->desc.animated = is_animated ? 1 : 0;

  if (static_hash != 0) {
    std::lock_guard<std::mutex> guard(collider_bvh_cache_mutex());
    auto &cache = collider_bvh_cache();
    cache.push_back({static_hash, out});
    while (cache.size() > 8) {
      cache.pop_front();
    }
  }
  return out;
}

}  // namespace

void pyro_brick_pool_reset_cache_key(const uint64_t cache_key)
{
  if (cache_key == 0) {
    return;
  }
  std::lock_guard<std::mutex> guard(brick_session_mutex());
  brick_session_map().remove(cache_key);
}

void pyro_brick_pool_free_all()
{
#ifdef WITH_OPENVDB
  snapshot_worker().stop_and_clear();
#endif
  {
    std::lock_guard<std::mutex> guard(brick_session_mutex());
    brick_session_map().clear();
  }
  {
    std::lock_guard<std::mutex> rguard(restored_ring_mutex());
    restored_display_ring().clear();
  }
  {
    std::lock_guard<std::mutex> cguard(collider_bvh_cache_mutex());
    collider_bvh_cache().clear();
  }
}

bool pyro_brick_pool_step(const PyroSolverSettings &settings,
                          const float delta_time,
                          const int frame_index,
                          const Volume *in_state_vol,
                          const Span<PyroSourceInput> sources,
                          const PyroCombustionSettings *combustion,
                          const Span<PyroShapingSettings> shapings,
                          const Span<PyroColliderInput> colliders,
                          Volume *out_state_vol,
                          PyroSolverStats &r_stats)
{
  const brickfx::Api *api = load_brick_pool_api();
  if (!api || !out_state_vol) {
    return false;
  }

  const auto t0 = std::chrono::steady_clock::now();

  const float3 bmin = math::min(settings.domain_min, settings.domain_max);
  const float3 bmax = math::max(settings.domain_min, settings.domain_max);
  const float3 dom_sz = math::max(bmax - bmin, float3(1.0e-4f));
  const float max_dim = std::max({dom_sz.x, dom_sz.y, dom_sz.z});
  const float vox = std::max(settings.voxel_size, 1.0e-4f);
  const int res = std::clamp(int(std::round(max_dim / vox)), 32, 1024);

  const float dt_frame = std::max(0.0f, delta_time * settings.time_scale);
  const int substeps = std::clamp(settings.min_substeps, 1, 32);
  const float frame_dt = (frame_index <= 1 && delta_time <= 0.0f) ?
                             std::max(0.0f, settings.time_scale) / 24.0f : dt_frame;
  const float3 extent(dom_sz.x, dom_sz.z, dom_sz.y);
  brickfx::StepStats telemetry{};
  brickfx::Step step{};
  step.resolution = res;
  step.frame = std::max(1, frame_index);
  step.ground = 0;
  if (settings.ground_collision) {
    const float gnorm = (settings.ground_height - bmin.z) / dom_sz.z;
    step.ground = std::clamp(int(std::round(gnorm * float(res))), 1, res - 1);
  }
  int gte_walls = 0;
  if (settings.closed_bounds_mask & PYRO_BOUND_NEG_X) gte_walls |= (1 << 0);
  if (settings.closed_bounds_mask & PYRO_BOUND_POS_X) gte_walls |= (1 << 1);
  if (settings.closed_bounds_mask & PYRO_BOUND_NEG_Z) gte_walls |= (1 << 2);
  if (settings.closed_bounds_mask & PYRO_BOUND_POS_Z) gte_walls |= (1 << 3);
  if (settings.closed_bounds_mask & PYRO_BOUND_POS_Y) gte_walls |= (1 << 4);
  if (settings.closed_bounds_mask & PYRO_BOUND_NEG_Y) gte_walls |= (1 << 5);
  step.walls = gte_walls;
  step.substeps = substeps;
  /* Map Pressure Iterations: explicit small values (1..8) set V-cycles directly;
   * legacy large values (e.g. default 150) use 4 fast MG V-cycles across all frames. */
  if (settings.pressure_max_iterations <= 8) {
    step.cycles = std::max(1, settings.pressure_max_iterations);
  }
  else {
    step.cycles = 4;
  }
  step.advect = settings.do_advect ? 1 : 0;
  step.project = settings.do_project ? 1 : 0;
  step.correct = (settings.advection_method == PyroAdvectionMethod::MacCormack) ? 1 : 0;
  step.dt = frame_dt / float(substeps);
  step.max_substeps = std::clamp(settings.max_substeps, substeps, 32);
  step.cfl = settings.cfl_number;
  step.time = settings.simulation_time;
  step.stats = &telemetry;
  step.advect_reflect = settings.advect_reflect ? 1 : 0;
  step.tile_padding = std::clamp(settings.tile_padding, 0, 4);
  std::copy_n(&extent.x, 3, step.extent);
  step.vort = 0.0f;
  step.drag = 0.0f;
  step.fade = 0.0f;
  step.cool = 0.0f;

  std::vector<brickfx::Command> commands;
  std::vector<brickfx::ExternalPoint> ext_points;

  float effective_detail = 0.0f;
  bool has_burst = false;

  for (const PyroSourceInput &s : sources) {
    if (!s.enabled) {
      continue;
    }
    if (!s.continuous && !s.is_first_step && s.shape != PyroShapeType::Burst) {
      continue;
    }
    if (s.shape == PyroShapeType::Burst) {
      has_burst = true;
      effective_detail = std::max(effective_detail, s.burst_micro_detail);
      const float3 orig_g = world_to_gte_norm(s.burst_origin, bmin, bmax);
      const float age = float(step.frame - s.burst_start_frame);
      const float angle = s.burst_tilt * 0.01745329252f;
      const float spread = std::max(0.0f, s.burst_spread) *
                           (s.burst_preset == 1 ? 0.6f : (s.burst_preset == 2 ? 1.38f : 1.0f));
      brickfx::Command cmd{brickfx::BURST, {}};
      const float p[26] = {
          orig_g.x,
          orig_g.y,
          orig_g.z,
          age,
          float(s.burst_duration),
          float(s.burst_seed),
          float(s.burst_preset),
          float(s.burst_fragments),
          s.burst_scale,
          angle,
          spread,
          s.burst_impulse,
          s.burst_smoke,
          s.burst_fire,
          s.burst_breakup,
          s.burst_afterburn,
          float(s.burst_preset == 4 ? 1 : s.burst_centers),
          float(s.burst_stagger),
          s.burst_center_spread,
          float(s.burst_trail_count),
          float(s.burst_trail_life),
          s.burst_trail_smoke,
          s.burst_flame_life,
          s.burst_burn_expansion,
          s.burst_shredding,
          s.burst_micro_detail,
      };
      std::copy_n(p, 26, cmd.p);
      cmd.p[26] = frame_dt;
      cmd.p[27] = max_dim;
      commands.push_back(cmd);
    }
    else if (s.shape == PyroShapeType::PointCloud && s.pointcloud != nullptr &&
             s.pointcloud->totpoint > 0)
    {
      const PointCloud &pc = *s.pointcloud;
      const Span<float3> positions = pc.positions();
      const bke::AttributeAccessor attrs = pc.attributes();
      const VArray<float> rad_arr = *attrs.lookup_or_default<float>(
          "radius", bke::AttrDomain::Point, 0.0f);
      const VArray<float> pscale_arr = *attrs.lookup_or_default<float>(
          "pscale", bke::AttrDomain::Point, 0.0f);
      const VArray<float> dens_arr = *attrs.lookup_or_default<float>(
          "density", bke::AttrDomain::Point, 1.0f);
      const VArray<float> temp_arr = *attrs.lookup_or_default<float>(
          "temperature", bke::AttrDomain::Point, 1.0f);
      const VArray<float> fuel_arr = *attrs.lookup_or_default<float>(
          "fuel", bke::AttrDomain::Point, 1.0f);
      const VArray<float> flame_arr = *attrs.lookup_or_default<float>(
          "flame", bke::AttrDomain::Point, 1.0f);
      const VArray<float3> vel_arr = *attrs.lookup_or_default<float3>(
          "velocity", bke::AttrDomain::Point, float3(0.0f));

      const float default_r = std::max(s.radius.x, vox * 2.5f);
      const float inv_max = 1.0f / max_dim;
      ext_points.reserve(ext_points.size() + size_t(pc.totpoint));
      for (int i = 0; i < pc.totpoint; ++i) {
        const float3 pn = world_to_gte_norm(positions[i], bmin, bmax);
        if (pn.x < -0.1f || pn.x > 1.1f || pn.y < -0.1f || pn.y > 1.1f || pn.z < -0.1f ||
            pn.z > 1.1f)
        {
          continue;
        }
        float r_world = pscale_arr[i] > 1.0e-5f ? pscale_arr[i] :
                        (rad_arr[i] > 1.0e-5f ? rad_arr[i] : default_r);
        const float r_norm = std::max(r_world * inv_max, 2.0f / float(res));
        const float3 v_world = vel_arr[i] + s.velocity;
        const float3 v_norm = dir_to_gte(v_world) / extent;
        brickfx::ExternalPoint ep{};
        ep.pos[0] = pn.x;
        ep.pos[1] = pn.y;
        ep.pos[2] = pn.z;
        ep.pos[3] = r_norm;
        ep.src[0] = std::max(0.0f, dens_arr[i] * s.density * 3.0f);
        ep.src[1] = std::max(0.0f, temp_arr[i] * s.temperature);
        ep.src[2] = std::max(0.0f, fuel_arr[i] * s.fuel);
        ep.flame = std::max(0.0f, flame_arr[i] * s.flame);
        ep.src[3] = 1.0f;
        ep.vel[0] = v_norm.x;
        ep.vel[1] = v_norm.y;
        ep.vel[2] = v_norm.z;
        ep.vel[3] = s.divergence;
        ext_points.push_back(ep);
      }
    }
    else if (s.shape == PyroShapeType::Mesh && s.mesh != nullptr && s.mesh->verts_num > 0) {
      const Span<float3> verts = s.mesh->vert_positions();
      const float inv_max = 1.0f / max_dim;
      const float r_norm = std::max(vox * 3.0f * inv_max, 2.0f / float(res));
      const float3 v_norm = dir_to_gte(s.velocity) / extent;
      const int stride = std::max(1, int(verts.size() / 4096));
      for (int i = 0; i < verts.size(); i += stride) {
        const float3 pn = world_to_gte_norm(verts[i], bmin, bmax);
        brickfx::ExternalPoint ep{};
        ep.pos[0] = pn.x;
        ep.pos[1] = pn.y;
        ep.pos[2] = pn.z;
        ep.pos[3] = r_norm;
        ep.src[0] = std::max(0.0f, s.density * 3.0f);
        ep.src[1] = std::max(0.0f, s.temperature);
        ep.src[2] = std::max(0.0f, s.fuel);
        ep.flame = std::max(0.0f, s.flame);
        ep.src[3] = 1.0f;
        ep.vel[0] = v_norm.x;
        ep.vel[1] = v_norm.y;
        ep.vel[2] = v_norm.z;
        ep.vel[3] = s.divergence;
        ext_points.push_back(ep);
      }
    }
    else if (s.shape == PyroShapeType::Sphere || s.shape == PyroShapeType::Box) {
      /* Parametric Sphere / Box -> EMIT command. */
      const float3 cn = world_to_gte_norm(s.center, bmin, bmax);
      const float3 rn = float3(s.radius.x / dom_sz.x, s.radius.z / dom_sz.z, s.radius.y / dom_sz.y);
      const float3 vn = dir_to_gte(s.velocity) / extent;
      brickfx::Command cmd{brickfx::EMIT, {}};
      cmd.p[0] = cn.x;
      cmd.p[1] = cn.y;
      cmd.p[2] = cn.z;
      cmd.p[3] = std::max(rn.x, 2.0f / float(res));
      cmd.p[4] = std::max(rn.y, 2.0f / float(res));
      cmd.p[5] = std::max(rn.z, 2.0f / float(res));
      cmd.p[8] = 1.0f; /* amount / weight */
      cmd.p[9] = s.density;
      cmd.p[10] = s.temperature;
      cmd.p[11] = s.fuel;
      cmd.p[12] = s.flame;
      cmd.p[13] = s.divergence;
      cmd.p[14] = vn.x;
      cmd.p[15] = vn.y;
      cmd.p[16] = vn.z;
      commands.push_back(cmd);
    }
#ifdef WITH_OPENVDB
    else if (s.shape == PyroShapeType::Volume && s.volume != nullptr) {
      const bke::VolumeGridData *d_gd = BKE_volume_grid_find(s.volume, "density");
      const bke::VolumeGridData *t_gd = BKE_volume_grid_find(s.volume, "temperature");
      const bke::VolumeGridData *fu_gd = BKE_volume_grid_find(s.volume, "fuel");
      const bke::VolumeGridData *f_gd = BKE_volume_grid_find(s.volume, "flame");
      const bke::VolumeGridData *v_gd = BKE_volume_grid_find(s.volume, "vel");
      const bke::VolumeGridData *primary_gd = d_gd ? d_gd :
                                              (t_gd ? t_gd : (fu_gd ? fu_gd : f_gd));
      if (primary_gd != nullptr) {
        bke::VolumeTreeAccessToken tok_p, tok_d, tok_t, tok_fu, tok_f, tok_v;
        const openvdb::GridBase &base_p = primary_gd->grid(tok_p);
        if (base_p.isType<openvdb::FloatGrid>()) {
          const auto &p_vdb = static_cast<const openvdb::FloatGrid &>(base_p);
          const auto *d_vdb = (d_gd && d_gd->grid(tok_d).isType<openvdb::FloatGrid>()) ?
                                  &static_cast<const openvdb::FloatGrid &>(d_gd->grid(tok_d)) :
                                  nullptr;
          const auto *t_vdb = (t_gd && t_gd->grid(tok_t).isType<openvdb::FloatGrid>()) ?
                                  &static_cast<const openvdb::FloatGrid &>(t_gd->grid(tok_t)) :
                                  nullptr;
          const auto *fu_vdb = (fu_gd && fu_gd->grid(tok_fu).isType<openvdb::FloatGrid>()) ?
                                   &static_cast<const openvdb::FloatGrid &>(fu_gd->grid(tok_fu)) :
                                   nullptr;
          const auto *f_vdb = (f_gd && f_gd->grid(tok_f).isType<openvdb::FloatGrid>()) ?
                                  &static_cast<const openvdb::FloatGrid &>(f_gd->grid(tok_f)) :
                                  nullptr;
          const auto *v_vdb = (v_gd && v_gd->grid(tok_v).isType<openvdb::Vec3fGrid>()) ?
                                  &static_cast<const openvdb::Vec3fGrid &>(v_gd->grid(tok_v)) :
                                  nullptr;
          const int64_t active_n = int64_t(p_vdb.activeVoxelCount());
          const int64_t stride = std::max<int64_t>(1, active_n / 65536);
          const float inv_max = 1.0f / max_dim;
          const float r_norm = std::max(vox * 1.35f * inv_max, 2.0f / float(res));
          int64_t idx = 0;
          for (auto it = p_vdb.cbeginValueOn(); it; ++it, ++idx) {
            if ((idx % stride) != 0) {
              continue;
            }
            const openvdb::Vec3d wpos = p_vdb.indexToWorld(it.getCoord());
            const float3 wp(float(wpos.x()), float(wpos.y()), float(wpos.z()));
            const float3 pn = world_to_gte_norm(wp, bmin, bmax);
            if (pn.x < -0.1f || pn.x > 1.1f || pn.y < -0.1f || pn.y > 1.1f || pn.z < -0.1f ||
                pn.z > 1.1f)
            {
              continue;
            }
            const float d_val = d_vdb ?
                                    d_vdb->getConstAccessor().getValue(
                                        d_vdb->transform().worldToIndexCellCentered(wpos)) :
                                    0.0f;
            const float t_val = t_vdb ?
                                    t_vdb->getConstAccessor().getValue(
                                        t_vdb->transform().worldToIndexCellCentered(wpos)) :
                                    0.0f;
            const float fu_val = fu_vdb ?
                                     fu_vdb->getConstAccessor().getValue(
                                         fu_vdb->transform().worldToIndexCellCentered(wpos)) :
                                     0.0f;
            const float fl_val = f_vdb ?
                                     f_vdb->getConstAccessor().getValue(
                                         f_vdb->transform().worldToIndexCellCentered(wpos)) :
                                     0.0f;
            float3 vel_val = s.velocity;
            if (v_vdb != nullptr) {
              const openvdb::Vec3f vv = v_vdb->getConstAccessor().getValue(
                  v_vdb->transform().worldToIndexCellCentered(wpos));
              vel_val += float3(vv.x(), vv.y(), vv.z());
            }
            const float3 v_norm = dir_to_gte(vel_val) / extent;
            brickfx::ExternalPoint ep{};
            ep.pos[0] = pn.x;
            ep.pos[1] = pn.y;
            ep.pos[2] = pn.z;
            ep.pos[3] = r_norm;
            ep.src[0] = std::max(0.0f, d_val * s.density * 3.0f);
            ep.src[1] = std::max(0.0f, t_val * s.temperature);
            ep.src[2] = std::max(0.0f, fu_val * s.fuel);
            ep.flame = std::max(0.0f, fl_val * s.flame);
            ep.src[3] = 1.0f;
            ep.vel[0] = v_norm.x;
            ep.vel[1] = v_norm.y;
            ep.vel[2] = v_norm.z;
            ep.vel[3] = s.divergence;
            ext_points.push_back(ep);
          }
        }
      }
    }
#endif
  }

  float ambient_temp = 0.0f;
  if (combustion != nullptr && combustion->enabled) {
    ambient_temp = combustion->ambient_temp;
    brickfx::Command cmd{brickfx::BURN, {}};
    cmd.p[0] = combustion->ignition_temp;
    cmd.p[1] = combustion->burn_rate;
    cmd.p[2] = combustion->smoke_emit;
    cmd.p[3] = combustion->heat_emit;
    cmd.p[4] = combustion->expansion_rate;
    cmd.p[5] = combustion->flame_decay;
    cmd.p[7] = combustion->burn_efficiency;
    cmd.p[8] = combustion->fuel_inefficiency;
    cmd.p[9] = combustion->flame_emit;
    cmd.p[10] = combustion->cooling_rate;
    cmd.p[11] = combustion->ambient_temp;
    cmd.p[6] = frame_dt;
    commands.push_back(cmd);
  }

  for (const PyroShapingSettings &sh : shapings) {
    if (sh.enable_buoyancy) {
      const float3 up_g = dir_to_gte(sh.up_axis);
      brickfx::Command cmd{brickfx::BUOY, {}};
      cmd.p[0] = sh.buoyancy_lift;
      cmd.p[1] = sh.density_weight;
      cmd.p[2] = ambient_temp;
      cmd.p[3] = up_g.x;
      cmd.p[4] = up_g.y;
      cmd.p[5] = up_g.z;
      cmd.p[6] = frame_dt;
      cmd.p[7] = sh.thermal_roll;
      cmd.p[8] = sh.thermal_radius;
      commands.push_back(cmd);
    }
    if (sh.enable_vorticity) {
      step.vort += sh.vorticity;
    }
    if (sh.enable_turbulence && sh.turbulence_strength > 0.0f) {
      const int ctrl = (sh.turbulence_influence_density > 0.0f) ? 1 :
                       ((sh.turbulence_influence_temp > 0.0f) ? 2 : 0);
      brickfx::Command cmd{brickfx::TURB, {}};
      cmd.p[0] = sh.turbulence_strength;
      cmd.p[1] = sh.turbulence_scale;
      cmd.p[2] = float(sh.turbulence_octaves);
      cmd.p[3] = sh.turbulence_roughness;
      cmd.p[4] = settings.simulation_time * sh.turbulence_speed;
      cmd.p[5] = float(ctrl);
      cmd.p[7] = sh.turbulence_influence_density;
      cmd.p[8] = sh.turbulence_influence_temp;
      cmd.p[9] = sh.turbulence_speed;
      cmd.p[6] = frame_dt;
      commands.push_back(cmd);
    }
    if (sh.enable_disturbance) {
      brickfx::Command cmd{brickfx::DIST, {}};
      cmd.p[0] = sh.disturbance_strength;
      cmd.p[1] = sh.disturbance_scale;
      cmd.p[2] = sh.disturbance_rotate_only ? 1.0f : 0.0f;
      cmd.p[3] = 2.5f;
      cmd.p[4] = sh.disturbance_density_edge ? 3.0f : 0.0f;
      cmd.p[5] = frame_dt;
      cmd.p[6] = float(std::clamp(sh.disturbance_octaves, 1, 5));
      cmd.p[7] = std::max(0.0f, sh.disturbance_threshold);
      cmd.p[8] = std::max(0.0f, sh.shredding);
      cmd.p[9] = 1.0f; /* explicit shredding override */
      cmd.p[10] = std::max(0.0f, sh.micro_detail);
      commands.push_back(cmd);
    }
    if (!has_burst && sh.micro_detail > 0.0f) {
      effective_detail = std::max(effective_detail, sh.micro_detail);
    }
    if (sh.enable_dissipation) {
      step.fade += sh.density_dissipation;
      step.cool += sh.temperature_dissipation;
      step.drag += sh.velocity_dissipation;
      step.flame_loss += sh.flame_dissipation;
      step.fuel_loss += sh.fuel_dissipation;
    }
  }
  if (!has_burst && effective_detail <= 0.0f) {
    effective_detail = 1.0f;
  }

#ifdef WITH_OPENVDB
  if (settings.force_upload_from_volume && in_state_vol != nullptr) {
    /* Re-ingest modified OpenVDB grids (e.g. from a Pre-Solve Physics Custom Effector) back into
     * GPU BrickPool as external points so user edits take effect immediately. */
    const bke::VolumeGridData *d_gd = BKE_volume_grid_find(in_state_vol, "density");
    const bke::VolumeGridData *t_gd = BKE_volume_grid_find(in_state_vol, "temperature");
    const bke::VolumeGridData *fu_gd = BKE_volume_grid_find(in_state_vol, "fuel");
    const bke::VolumeGridData *f_gd = BKE_volume_grid_find(in_state_vol, "flame");
    const bke::VolumeGridData *v_gd = BKE_volume_grid_find(in_state_vol, "vel");
    const bke::VolumeGridData *primary_gd = d_gd ? d_gd :
                                            (t_gd ? t_gd : (f_gd ? f_gd : fu_gd));
    if (primary_gd != nullptr) {
      bke::VolumeTreeAccessToken tok_p, tok_d, tok_t, tok_fu, tok_f, tok_v;
      const openvdb::GridBase &base_p = primary_gd->grid(tok_p);
      if (base_p.isType<openvdb::FloatGrid>()) {
        const auto &p_vdb = static_cast<const openvdb::FloatGrid &>(base_p);
        const auto *d_vdb = (d_gd && d_gd->grid(tok_d).isType<openvdb::FloatGrid>()) ?
                                &static_cast<const openvdb::FloatGrid &>(d_gd->grid(tok_d)) :
                                nullptr;
        const auto *t_vdb = (t_gd && t_gd->grid(tok_t).isType<openvdb::FloatGrid>()) ?
                                &static_cast<const openvdb::FloatGrid &>(t_gd->grid(tok_t)) :
                                nullptr;
        const auto *fu_vdb = (fu_gd && fu_gd->grid(tok_fu).isType<openvdb::FloatGrid>()) ?
                                 &static_cast<const openvdb::FloatGrid &>(fu_gd->grid(tok_fu)) :
                                 nullptr;
        const auto *f_vdb = (f_gd && f_gd->grid(tok_f).isType<openvdb::FloatGrid>()) ?
                                &static_cast<const openvdb::FloatGrid &>(f_gd->grid(tok_f)) :
                                nullptr;
        const auto *v_vdb = (v_gd && v_gd->grid(tok_v).isType<openvdb::Vec3fGrid>()) ?
                                &static_cast<const openvdb::Vec3fGrid &>(v_gd->grid(tok_v)) :
                                nullptr;

        const int64_t active_n = int64_t(p_vdb.activeVoxelCount());
        const int64_t stride = std::max<int64_t>(1, active_n / 131072);
        const float inv_max = 1.0f / max_dim;
        const float r_norm = std::max(vox * 1.25f * inv_max, 2.0f / float(res));
        int64_t idx = 0;
        for (auto it = p_vdb.cbeginValueOn(); it; ++it, ++idx) {
          if ((idx % stride) != 0) {
            continue;
          }
          const openvdb::Coord ijk = it.getCoord();
          const openvdb::Vec3d wpos = p_vdb.indexToWorld(ijk);
          const float3 wp(float(wpos.x()), float(wpos.y()), float(wpos.z()));
          const float3 pn = world_to_gte_norm(wp, bmin, bmax);
          if (pn.x < -0.1f || pn.x > 1.1f || pn.y < -0.1f || pn.y > 1.1f || pn.z < -0.1f ||
              pn.z > 1.1f)
          {
            continue;
          }
          const float d_val =
              d_vdb ? d_vdb->getConstAccessor().getValue(
                          d_vdb->transform().worldToIndexCellCentered(wpos)) :
                      0.0f;
          const float t_val =
              t_vdb ? t_vdb->getConstAccessor().getValue(
                          t_vdb->transform().worldToIndexCellCentered(wpos)) :
                      0.0f;
          const float fu_val =
              fu_vdb ? fu_vdb->getConstAccessor().getValue(
                           fu_vdb->transform().worldToIndexCellCentered(wpos)) :
                       0.0f;
          const float fl_val =
              f_vdb ? f_vdb->getConstAccessor().getValue(
                          f_vdb->transform().worldToIndexCellCentered(wpos)) :
                      0.0f;
          float3 vel_val(0.0f);
          if (v_vdb != nullptr) {
            const openvdb::Vec3f vv = v_vdb->getConstAccessor().getValue(
                v_vdb->transform().worldToIndexCellCentered(wpos));
            vel_val = float3(vv.x(), vv.y(), vv.z());
          }
          const float3 v_norm = dir_to_gte(vel_val) / extent;
          brickfx::ExternalPoint ep{};
          ep.pos[0] = pn.x;
          ep.pos[1] = pn.y;
          ep.pos[2] = pn.z;
          ep.pos[3] = r_norm;
          ep.src[0] = std::max(0.0f, d_val);
          ep.src[1] = std::max(0.0f, t_val);
          ep.src[2] = std::max(0.0f, fu_val);
          ep.flame = std::max(0.0f, fl_val);
          ep.src[3] = 1.0f;
          ep.vel[0] = v_norm.x;
          ep.vel[1] = v_norm.y;
          ep.vel[2] = v_norm.z;
          ep.vel[3] = 0.0f;
          ext_points.push_back(ep);
        }
      }
    }
  }
#endif

  std::shared_ptr<void> prior_state;
  const int step_frame = std::max(1, frame_index);
  if (settings.reset_cache || settings.force_upload_from_volume) {
    std::lock_guard<std::mutex> guard(brick_session_mutex());
    brick_session_map().remove(settings.cache_key);
  }
  else if (step_frame > 1) {
#ifdef WITH_OPENVDB
    /* Resolve exact Frame (N-1) GPU state directly from `in_state_vol` so repeated
     * same-frame depsgraph re-evaluations (e.g. interactively dragging an animated collider
     * in the 3D Viewport) are strictly idempotent and NEVER step forward from Frame N! */
    if (in_state_vol != nullptr) {
      if (const bke::VolumeGridData *d_grid = BKE_volume_grid_find(in_state_vol, "density")) {
        if (const std::shared_ptr<const bke::volume_grid::VolumeGpuDisplaySource> disp =
                d_grid->gpu_display_source())
        {
          if (const auto *src = dynamic_cast<const PyroBrickPoolDisplaySource *>(
                  disp->unwrap_base_source()))
          {
            prior_state = src->live_sim_state(res);
          }
        }
      }
    }
#endif
    if (!prior_state) {
      std::lock_guard<std::mutex> guard(brick_session_mutex());
      if (const BrickPoolSession *sess = brick_session_map().lookup_ptr(settings.cache_key)) {
        if (sess->resolution == res && sess->last_frame == step_frame - 1) {
          prior_state = sess->state;
        }
      }
    }
  }

  std::vector<std::shared_ptr<const HostColliderBvh>> built_colliders;
  std::vector<brickfx::ColliderMesh> collider_descs;
  if (!colliders.is_empty()) {
    built_colliders.reserve(size_t(colliders.size()));
    collider_descs.reserve(size_t(colliders.size()));
    for (const PyroColliderInput &c : colliders) {
      if (auto bvh = build_host_collider_bvh(c, bmin, bmax, res, vox, dt_frame)) {
        collider_descs.push_back(bvh->desc);
        built_colliders.push_back(std::move(bvh));
      }
    }
  }

  /* Evict any live ring entry older than Frame (step_frame - 1) BEFORE allocating `new_state`
   * so peak live VRAM stays strictly <= 2 full simulation volumes on 6 GiB GPUs! */
  std::vector<std::shared_ptr<BrickReadbackCache>> pre_evict;
  {
    std::lock_guard<std::mutex> guard(brick_session_mutex());
    if (BrickPoolSession *sess = brick_session_map().lookup_ptr(settings.cache_key)) {
      while (!sess->live_ring.empty() && sess->live_ring.front().frame_index < step_frame - 1) {
        if (auto old = sess->live_ring.front().cache.lock()) {
          pre_evict.push_back(std::move(old));
        }
        sess->live_ring.pop_front();
      }
    }
  }
#ifdef WITH_OPENVDB
  for (auto &old : pre_evict) {
    snapshot_worker().enqueue(std::move(old));
  }
#endif

  void *solved_raw = api->solve_full(prior_state.get(),
                                     &step,
                                     commands.data(),
                                     int(commands.size()),
                                     ext_points.empty() ? nullptr : ext_points.data(),
                                     int(ext_points.size()),
                                     collider_descs.empty() ? nullptr : collider_descs.data(),
                                     int(collider_descs.size()));
  if (!solved_raw) {
    return false;
  }

  std::shared_ptr<void> new_state(solved_raw, [api](void *p) {
    if (p) {
      api->release(p);
    }
  });

#ifdef WITH_OPENVDB
  auto cache = std::make_shared<BrickReadbackCache>();
  cache->api = api;
  cache->state = new_state;
  cache->domain_min = bmin;
  cache->domain_max = bmax;
  cache->resolution = res;
  cache->detail = effective_detail;

  add_brick_lazy_scalar_grid(*out_state_vol, "density", cache, 0);
  add_brick_lazy_scalar_grid(*out_state_vol, "temperature", cache, 1);
  if (settings.export_fuel_flame_grids) {
    add_brick_lazy_scalar_grid(*out_state_vol, "flame", cache, 2);
    add_brick_lazy_scalar_grid(*out_state_vol, "fuel", cache, 4);
  }
  if (settings.export_vel_grid) {
    add_brick_lazy_velocity_grid(*out_state_vol, "vel", cache);
  }
#endif

  std::vector<std::shared_ptr<BrickReadbackCache>> to_evict_async;
  {
    /* Keep a lean 2-frame live VRAM ring (Frame N-1 + Frame N) so both same-frame interactive
     * collider dragging stays strictly idempotent AND 512^3 fits comfortably inside 6 GiB VRAM. */
    size_t max_ring = 2;
    if (const char *env = std::getenv("GN_PYRO_BRICK_RING_SIZE")) {
      max_ring = size_t(std::clamp(std::atoi(env), 1, 32));
    }
    std::lock_guard<std::mutex> guard(brick_session_mutex());
    BrickPoolSession &sess = brick_session_map().lookup_or_add_default(settings.cache_key);
    sess.state = new_state;
    sess.resolution = res;
    sess.last_frame = step_frame;
    sess.domain_min = bmin;
    sess.domain_max = bmax;
#ifdef WITH_OPENVDB
    sess.last_coupling_cache = cache;
    /* If this frame is being re-evaluated (e.g. moving an animated collider on Frame N),
     * replace the prior Frame N entry in-place and drop its obsolete GPU state immediately
     * without evicting Frame N-1 or wasting a snapshot copy. */
    bool replaced = false;
    for (LiveRingEntry &entry : sess.live_ring) {
      if (entry.frame_index == step_frame) {
        if (auto old_same = entry.cache.lock()) {
          old_same->release_gpu_state_without_snapshot();
        }
        entry.cache = cache;
        replaced = true;
        break;
      }
    }
    if (!replaced) {
      sess.live_ring.push_back({step_frame, cache});
    }
    while (sess.live_ring.size() > max_ring) {
      if (auto old = sess.live_ring.front().cache.lock()) {
        to_evict_async.push_back(std::move(old));
      }
      sess.live_ring.pop_front();
    }
#endif
  }
#ifdef WITH_OPENVDB
  for (auto &old : to_evict_async) {
    snapshot_worker().enqueue(std::move(old));
  }
#endif

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  int info_res = res, info_pages = 0;
  float info_det = effective_detail;
  if (api->get_info && api->get_info(new_state.get(), &info_res, &info_pages, &info_det)) {
    r_stats.active_tiles = info_pages;
    r_stats.active_voxels = info_pages * 512;
  }
  r_stats.grid_x = res;
  r_stats.grid_y = res;
  r_stats.grid_z = res;
  r_stats.internal_substeps = telemetry.substeps;
  r_stats.active_voxels = telemetry.active;
  r_stats.pressure_iterations = telemetry.cycles;
  r_stats.pressure_relative_residual = telemetry.residual;
  r_stats.pressure_converged = telemetry.residual < 0.02f;
  r_stats.max_speed = telemetry.speed;
  r_stats.max_density = telemetry.density;
  r_stats.max_temperature = telemetry.temperature;
  r_stats.vram_bytes_allocated = double(telemetry.bytes);
  r_stats.gpu_used = true;
  r_stats.gpu_fallback = false;
  r_stats.total_ms = elapsed_ms;
  return true;
}

bool pyro_brick_pool_extract_coupling_outputs(const Volume &out_state_vol,
                                              const PyroSolverSettings & /*settings*/,
                                              const PyroCouplingInputs *coupling_in,
                                              PyroCouplingOutputs *coupling_out)
{
  if (coupling_out == nullptr) {
    return true;
  }
  coupling_out->rbd_blast_wrenches.clear();
  coupling_out->field_view = coupling::MultiCudaFieldView{};

  const bool want_fv = (coupling_in != nullptr && coupling_in->want_field_view);
  const bool want_rbd = (coupling_in != nullptr && coupling_in->num_rbd_bodies > 0 &&
                         coupling_in->rbd_body_coms != nullptr);
  if (!want_fv && !want_rbd) {
    /* Zero GPU->CPU brick readback when no solver consumes field view or RBD aerodynamic wrenches. */
    return true;
  }

#ifdef WITH_OPENVDB
  std::shared_ptr<BrickReadbackCache> cache;
  if (const bke::VolumeGridData *d_grid = BKE_volume_grid_find(&out_state_vol, "density")) {
    if (const std::shared_ptr<const bke::volume_grid::VolumeGpuDisplaySource> disp =
            d_grid->gpu_display_source())
    {
      if (const auto *src = dynamic_cast<const PyroBrickPoolDisplaySource *>(
              disp->unwrap_base_source()))
      {
        cache = src->cache();
      }
    }
  }
  if (!cache) {
    return false;
  }

  coupling::MultiCudaFieldView host_fv{};
  {
    std::lock_guard<std::mutex> guard(cache->lock);
    if (!cache->ensure_host_field_view_locked()) {
      return true;
    }
    host_fv = cache->build_host_field_view_locked();
  }

  if (want_rbd && host_fv.valid) {
    coupling::compute_rbd_blast_wrenches_on_cpu(host_fv,
                                                coupling_in->rbd_body_coms,
                                                coupling_in->rbd_body_extents,
                                                coupling_in->rbd_body_vels,
                                                coupling_in->num_rbd_bodies,
                                                coupling_in->blast_scale,
                                                coupling_in->drag_coeff,
                                                coupling_out->rbd_blast_wrenches);
  }
  if (want_fv && host_fv.valid) {
    coupling_out->field_view = host_fv;
  }
  return true;
#else
  (void)out_state_vol;
  return false;
#endif
}

}  // namespace blender::geometry
