/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <mutex>
#include "BLI_implicit_sharing_ptr.hh"
#include <vector>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "BLI_index_range.hh"
#include "BLI_map.hh"
#include "BLI_math_base.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_stack.hh"
#include "BLI_task.hh"
#include "BLI_ustring.hh"

#include "DNA_node_types.h"

#include "BKE_node.hh"
#include "BKE_node_runtime.hh"

#include "COM_utilities.hh"

#include "GPU_capabilities.hh"
#include "GPU_compute.hh"
#include "GPU_context.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"
#include "GPU_texture.hh"

#include "NOD_image_pyro_volume3d.hh"
#include "NOD_image_sim_zone.hh"

#include "GEO_pyro_bricks.hh"
#include "GEO_pyro_solver.hh"

#include "pyro_brick_pool.h"
#ifdef _WIN32
#  include <windows.h>
#  undef min
#  undef max
#endif
namespace blender::nodes::pyro3d {

/* Immutable frame references permit fan-out and timeline resets. The CUDA
 * side owns the compact simulation pages, Blender only holds an opaque handle. */
#ifdef GTE_PYRO_VK
extern "C" bool gte_vk_export(gpu::Texture *, uint64_t *, uint64_t *, void *, uint64_t *, uint64_t *);
extern "C" bool gte_vk_handoff(gpu::Texture *, uint64_t, uint64_t, bool);
extern "C" void gte_vk_retire(uint64_t, void *, void (*)(void *));
struct SharedFrameImage {
  const brickfx::Api *api;
  gpu::Texture *texture = nullptr;
  void *image = nullptr;
  uint64_t external_timeline = 0;
  mutable uint64_t last_signal = 0;
  SharedFrameImage(const brickfx::Api *driver, const int2 size, gpu::TextureFormat format)
      : api(driver)
  {
    texture = GPU_texture_create_2d("GTE Pyro External", size.x, size.y, 1, format,
                                    GPU_TEXTURE_USAGE_GENERAL | GPU_TEXTURE_USAGE_MEMORY_EXPORT,
                                    nullptr);
    uint64_t handle = 0, bytes = 0;
    unsigned char uuid[16] = {};
    uint64_t nt = 0;
    if (texture && gte_vk_export(texture, &handle, &bytes, uuid, &external_timeline, &nt)) {
      image = api->map_image(handle, bytes, uuid, size.x, size.y,
                             format == gpu::TextureFormat::SFLOAT_16_16_16_16 ? 16 : 32, nt);
      CloseHandle(HANDLE(nt));
      CloseHandle(HANDLE(handle));
    }
  }
  ~SharedFrameImage()
  {
    if (external_timeline) gte_vk_retire(external_timeline, image, api->unmap_image);
    if (texture) GPU_texture_free(texture);
  }
  bool render(const void *state, const brickfx::Camera &cam) const
  {
    if (!image || !gte_vk_handoff(texture, external_timeline, last_signal + 1, false)) return false;
    /* Pair odd (Vulkan released) and even (CUDA completed) generations.
     * Never queue a GPU wait if CUDA rejected the corresponding signal. */
    if (!api->draw(state, &cam, nullptr, nullptr, nullptr, image, last_signal + 1)) return false;
    last_signal += 2;
    return gte_vk_handoff(texture, external_timeline, last_signal, true);
  }
  SharedFrameImage(const SharedFrameImage &) = delete;
};
struct OutputCache {
  ImplicitSharingPtr<ImplicitSharedValue<SharedFrameImage>> entry;
  std::mutex lock;
};
#endif
struct BrickFrame {
#ifdef GTE_PYRO_VK
  std::shared_ptr<OutputCache> cache = std::make_shared<OutputCache>();
#endif
  const brickfx::Api *api = nullptr;
  std::shared_ptr<void> state;
  std::vector<brickfx::Command> commands;
};

static const brickfx::Api *brick_backend()
{
#ifdef _WIN32
  static const brickfx::Api *api = []() -> const brickfx::Api * {
    if (std::getenv("GTE_PYRO3D_LEGACY") || std::getenv("GTE_PYRO3D_DENSE")) {
      return nullptr;
    }
    wchar_t buf[32768];
    DWORD n = GetModuleFileNameW(nullptr, buf, 32768);
    if (!n || n >= 32768) { return nullptr; }
    std::wstring path(buf, n);
    path.resize(path.find_last_of(L"\\/") + 1);
    path += L"gte_pyro_pool.dll";
    HMODULE mod = LoadLibraryExW(path.c_str(), nullptr,
      LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!mod) { return nullptr; }
    auto load = reinterpret_cast<brickfx::Load>(GetProcAddress(mod, "gte_bricks"));
    const auto *a = load ? load(brickfx::version) : nullptr;
    return a && a->version == brickfx::version ? a : nullptr;
  }();
  return api;
#else
  return nullptr;
#endif
}

using namespace blender::compositor;

/* --------------------------------------------------------------------
 * Pool, Multigrid Pyramid, Light Scratch & Session Caches
 * -------------------------------------------------------------------- */

namespace {

static bool g_pool_shutting_down = false;

struct PyroPerfFrameStats {
  bool active = false;
  bool any_work = false;
  int3 sim_res = int3(0);
  int sim_vres = 0;
  double emit_forces_ms = 0.0;
  double adapt_bounds_ms = 0.0;
  double vorticity_ms = 0.0;
  double mg_pcg_ms = 0.0;
  double mg_div_ms = 0.0;
  double mg_rbgs_ms = 0.0;
  double mg_res_rest_prol_ms = 0.0;
  double mg_pcg_ops_ms = 0.0;
  double mg_grad_ms = 0.0;
  double advect_scalars_ms = 0.0;
  double advect_vel_ms = 0.0;
  double pyro_light_ms = 0.0;
  double light_brick_ms = 0.0;
  double light_prep_ms = 0.0;
  double light_scatter_ms = 0.0;
  double light_shadow_ms = 0.0;
  double light_raymarch_ms = 0.0;
  double frame_sync_ms = 0.0;
  std::chrono::steady_clock::time_point cook_t0{};
};

static thread_local PyroPerfFrameStats g_perf_stats;

static bool read_perf_env()
{
  const char *e = std::getenv("GTE_PYRO3D_LOG_PERF");
  return (e != nullptr && e[0] != '\0' && e[0] != '0');
}

struct PerfScoped {
  double *target = nullptr;
  bool sync_gpu = false;
  std::chrono::steady_clock::time_point t0{};

  PerfScoped(double *dst, const bool gpu_sync = true) : target(dst), sync_gpu(gpu_sync)
  {
    if (g_perf_stats.active && target != nullptr) {
      if (sync_gpu && GPU_context_active_get() != nullptr) {
        GPU_finish();
      }
      t0 = std::chrono::steady_clock::now();
    }
  }
  ~PerfScoped()
  {
    if (g_perf_stats.active && target != nullptr) {
      if (sync_gpu && GPU_context_active_get() != nullptr) {
        GPU_finish();
      }
      *target += std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0)
                     .count();
      g_perf_stats.any_work = true;
    }
  }
};

struct Tex3DPoolKey {
  int3 res = int3(0);
  int fmt = 0;

  uint64_t hash() const
  {
    return get_default_hash(res.x, res.y, res.z, fmt);
  }

  friend bool operator==(const Tex3DPoolKey &a, const Tex3DPoolKey &b)
  {
    return a.res == b.res && a.fmt == b.fmt;
  }
};

struct MGLevel3DGPU {
  int3 size = int3(0);
  gpu::Texture *p_a = nullptr;
  gpu::Texture *rhs = nullptr;
  gpu::Texture *res = nullptr;
};

struct MGPyramid3DGPU {
  int3 base_res = int3(0);
  Vector<MGLevel3DGPU> levels;
  gpu::Texture *pcg_x = nullptr;
  gpu::Texture *pcg_p = nullptr;
  gpu::StorageBuf *pcg_partial = nullptr;
  gpu::StorageBuf *pcg_scalars = nullptr;
  gpu::StorageBuf *ind_full = nullptr;
  gpu::StorageBuf *ind_rbgs = nullptr;
  gpu::StorageBuf *ind_dot0 = nullptr;
  gpu::StorageBuf *ind_dot1 = nullptr;
  int pcg_num_partials = 0;
  int3 warm_origin = int3(INT_MIN);
  int warm_dir = 0;
  bool warm_valid = false;

  ~MGPyramid3DGPU()
  {
    free_textures();
  }

  void free_textures()
  {
    const bool has_ctx = (GPU_context_active_get() != nullptr);
    for (MGLevel3DGPU &lvl : levels) {
      if (has_ctx) {
        if (lvl.p_a) {
          GPU_texture_free(lvl.p_a);
        }
        if (lvl.rhs) {
          GPU_texture_free(lvl.rhs);
        }
        if (lvl.res) {
          GPU_texture_free(lvl.res);
        }
      }
      lvl.p_a = lvl.rhs = lvl.res = nullptr;
    }
    levels.clear();
    if (has_ctx) {
      if (pcg_x) {
        GPU_texture_free(pcg_x);
      }
      if (pcg_p) {
        GPU_texture_free(pcg_p);
      }
      if (pcg_partial) {
        GPU_storagebuf_free(pcg_partial);
      }
      if (pcg_scalars) {
        GPU_storagebuf_free(pcg_scalars);
      }
      if (ind_full) {
        GPU_storagebuf_free(ind_full);
      }
      if (ind_rbgs) {
        GPU_storagebuf_free(ind_rbgs);
      }
      if (ind_dot0) {
        GPU_storagebuf_free(ind_dot0);
      }
      if (ind_dot1) {
        GPU_storagebuf_free(ind_dot1);
      }
    }
    pcg_x = pcg_p = nullptr;
    pcg_partial = pcg_scalars = nullptr;
    ind_full = ind_rbgs = ind_dot0 = ind_dot1 = nullptr;
    pcg_num_partials = 0;
    warm_origin = int3(INT_MIN);
    warm_dir = 0;
    warm_valid = false;
  }
};

struct LightScratch3DGPU {
  int3 full_res = int3(0);
  int3 half_res = int3(0);
  int3 shadow_res = int3(0);
  gpu::Texture *scatter_src = nullptr;
  gpu::Texture *scatter_a = nullptr;
  gpu::Texture *shadow = nullptr;
  gpu::Texture *brick_max = nullptr;

  ~LightScratch3DGPU()
  {
    free_textures();
  }

  void free_textures()
  {
    if (GPU_context_active_get() != nullptr) {
      if (scatter_src) {
        GPU_texture_free(scatter_src);
      }
      if (scatter_a) {
        GPU_texture_free(scatter_a);
      }
      if (shadow) {
        GPU_texture_free(shadow);
      }
      if (brick_max) {
        GPU_texture_free(brick_max);
      }
    }
    scatter_src = scatter_a = shadow = brick_max = nullptr;
    full_res = int3(0);
    half_res = int3(0);
  }
};

struct Int3Key {
  int3 res = int3(0);

  uint64_t hash() const
  {
    return get_default_hash(res.x, res.y, res.z);
  }

  friend bool operator==(const Int3Key &a, const Int3Key &b)
  {
    return a.res == b.res;
  }
};

struct LightCache2DGPU {
  PyroVolumeDataPtr vol_ref;
  uint64_t params_hash = 0;
  int2 size = int2(0);
  gpu::Texture *col_tex = nullptr;
  gpu::Texture *a_tex = nullptr;
  gpu::Texture *em_tex = nullptr;

  void free_textures()
  {
    const bool has_ctx = (GPU_context_active_get() != nullptr);
    if (has_ctx) {
      if (col_tex) {
        GPU_texture_free(col_tex);
      }
      if (a_tex) {
        GPU_texture_free(a_tex);
      }
      if (em_tex) {
        GPU_texture_free(em_tex);
      }
    }
    col_tex = a_tex = em_tex = nullptr;
    vol_ref.reset();
    params_hash = 0;
    size = int2(0);
  }
};

/* Buffers are per compositor runtime. Never expose a previous frame's
 * occupancy to a new simulation, including another tree at the same frame. */
struct PyroBrickDispatch {
  gpu::StorageBuf *seeds = nullptr;
  gpu::StorageBuf *flags = nullptr;
  gpu::StorageBuf *list = nullptr;
  gpu::StorageBuf *full = nullptr;
  gpu::StorageBuf *half = nullptr;
  gpu::StorageBuf *small = nullptr;
  gpu::StorageBuf *coarse = nullptr;
  gpu::StorageBuf *reduce = nullptr;
  uint64_t lighting_id = 0;
  gpu::StorageBuf *dense = nullptr;
  int seed_capacity = 0;
  int tile_capacity = 0;
  bool collect = false;
  bool ready = false;
  bool active = false;
  int3 old_res = int3(0);
  int3 old_origin = int3(0);

  void release()
  {
    for (gpu::StorageBuf *buf : {seeds, flags, list, full, half, small, coarse, reduce, dense}) {
      if (buf) {
        GPU_storagebuf_free(buf);
      }
    }
    *this = {};
  }

  gpu::StorageBuf *dense_buffer()
  {
    if (!dense) {
      const uint32_t data[4] = {0xffffffffu, 0u, 0u, 0u};
      dense = GPU_storagebuf_create_ex(sizeof(data), data, GPU_USAGE_STATIC, "pyro_dense");
    }
    return dense;
  }

  bool reserve_seeds(const int count)
  {
    if (seeds && count <= seed_capacity) {
      return true;
    }
    if (seeds) {
      GPU_storagebuf_free(seeds);
    }
    seed_capacity = ((count + 65535) / 65536) * 65536;
    seeds = GPU_storagebuf_create_ex(size_t(seed_capacity) * 4, nullptr, GPU_USAGE_DYNAMIC, "pyro_brick_seed");
    return seeds != nullptr;
  }

  bool reserve_tiles(const int count)
  {
    if (count > tile_capacity || !list || !flags) {
      if (list) {
        GPU_storagebuf_free(list);
      }
      if (flags) {
        GPU_storagebuf_free(flags);
      }
      tile_capacity = ((count + 8191) / 8192) * 8192;
      list = GPU_storagebuf_create_ex(size_t(tile_capacity + 4) * 4, nullptr, GPU_USAGE_DYNAMIC, "pyro_blocks");
      flags = GPU_storagebuf_create_ex(size_t(tile_capacity) * 4, nullptr, GPU_USAGE_DYNAMIC, "pyro_block_mask");
    }
    if (!full) {
      full = GPU_storagebuf_create_ex(16, nullptr, GPU_USAGE_DYNAMIC, "pyro_full_args");
    }
    if (!half) {
      half = GPU_storagebuf_create_ex(16, nullptr, GPU_USAGE_DYNAMIC, "pyro_half_args");
    }
    if (!small) {
      small = GPU_storagebuf_create_ex(16, nullptr, GPU_USAGE_DYNAMIC, "pyro_light_args");
    }
    if (!coarse) {
      coarse = GPU_storagebuf_create_ex(16, nullptr, GPU_USAGE_DYNAMIC, "pyro_coarse_args");
    }
    if (!reduce) {
      reduce = GPU_storagebuf_create_ex(16, nullptr, GPU_USAGE_DYNAMIC, "pyro_reduce_args");
    }
    return list && flags && full && half && small && coarse && reduce;
  }
};

struct Pyro3DRuntimeCache {
  PyroBrickDispatch bricks;
  Map<Tex3DPoolKey, Vector<gpu::Texture *>> tex_pool;
  Map<Tex3DPoolKey, gpu::Texture *> zero_textures;
  Map<Int3Key, std::unique_ptr<MGPyramid3DGPU>> mg_pyramids;
  Map<Int3Key, std::unique_ptr<LightScratch3DGPU>> light_scratches;
  Map<image_sim_zone::SimZoneKey, Pyro3DSimSession> sessions;
  LightCache2DGPU light_cache;
  gpu::StorageBuf *bounds_ssbo[2] = {nullptr, nullptr};
  int bounds_write_idx = 0;
  bool bounds_pending = false;
  bool bounds_on_host = false;
  int bounds_frame = 0;
  uint32_t bounds_host[8] = {};
  int3 bounds_pending_res = int3(0);
  int3 bounds_pending_origin = int3(0);
  int bounds_pending_vres = 0;
  int pooled_count = 0;
  size_t pooled_bytes = 0;
  size_t pool_budget = 256ULL << 20;
  int3 pool_res = int3(0);
  bool keep_scratch = false;
  gpu::Texture *curl_tile = nullptr;
  gpu::Texture *hat_tile = nullptr;
};

static gpu::TextureFormat vel_fmt_for_grid(const int3 res, const bool half_velocity)
{
  static const bool force_fp16 = (std::getenv("GTE_PYRO3D_VEL_FP16") != nullptr &&
                                  std::getenv("GTE_PYRO3D_VEL_FP16")[0] != '0');
  if (force_fp16 || half_velocity) {
    return gpu::TextureFormat::SFLOAT_16_16_16_16;
  }
  const int64_t total_vox = int64_t(std::max(res.x, 1)) * int64_t(std::max(res.y, 1)) *
                            int64_t(std::max(res.z, 1));
  return (total_vox <= 48000000LL) ? gpu::TextureFormat::SFLOAT_32_32_32_32 :
                                     gpu::TextureFormat::SFLOAT_16_16_16_16;
}

static gpu::Shader *get_vel_shader(Context &context,
                                   const char *base_name,
                                   const gpu::TextureFormat vel_fmt)
{
  if (vel_fmt == gpu::TextureFormat::SFLOAT_32_32_32_32) {
    std::string f32_name = std::string(base_name) + "_f32";
    if (gpu::Shader *sh = context.get_shader(f32_name.c_str())) {
      return sh;
    }
  }
  return context.get_shader(base_name);
}

static int fmt_channels(const gpu::TextureFormat fmt)
{
  return (fmt == gpu::TextureFormat::SFLOAT_16 || fmt == gpu::TextureFormat::SFLOAT_32) ? 1 : 4;
}

static size_t tex3d_byte_size(const int3 res, const gpu::TextureFormat fmt)
{
  const size_t vox = size_t(std::max(res.x, 1)) * size_t(std::max(res.y, 1)) *
                     size_t(std::max(res.z, 1));
  size_t bpp = 2;
  switch (fmt) {
    case gpu::TextureFormat::SFLOAT_16:
      bpp = 2;
      break;
    case gpu::TextureFormat::SFLOAT_32:
      bpp = 4;
      break;
    case gpu::TextureFormat::SFLOAT_16_16_16_16:
      bpp = 8;
      break;
    case gpu::TextureFormat::SFLOAT_32_32_32_32:
      bpp = 16;
      break;
    default:
      bpp = 4;
      break;
  }
  return vox * bpp;
}

static Pyro3DRuntimeCache *&runtime_cache_ptr()
{
  static Pyro3DRuntimeCache *cache = nullptr;
  return cache;
}

static Pyro3DRuntimeCache &runtime_cache()
{
  Pyro3DRuntimeCache *&c = runtime_cache_ptr();
  if (c == nullptr) {
    c = new Pyro3DRuntimeCache();
    g_pool_shutting_down = false;
  }
  return *c;
}

static void pyro_image_barrier()
{
  GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
}

static void pyro_ssbo_barrier()
{
  GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_COMMAND);
}

static void pyro_tex_readback_barrier()
{
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);
}

static void pyro_barrier()
{
  GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH |
                     GPU_BARRIER_TEXTURE_UPDATE);
}

static void drain_idle_tex3d_pool()
{
  Pyro3DRuntimeCache *rc = runtime_cache_ptr();
  if (rc == nullptr || GPU_context_active_get() == nullptr) {
    return;
  }
  for (Vector<gpu::Texture *> &bucket : rc->tex_pool.values()) {
    for (gpu::Texture *t : bucket) {
      if (t != nullptr) {
        GPU_texture_free(t);
      }
    }
    bucket.clear();
  }
  rc->tex_pool.clear();
  rc->pooled_count = 0;
  rc->pooled_bytes = 0;
}

/* Keep active simulation fields and scratches hot across passes. Query free
 * VRAM unconditionally (both Fast Multigrid FP16 and default MG-PCG FP32) and
 * account for already-resident Pyro3D pool/scratch memory so cached frames do
 * not trigger eviction ping-pong. */
static bool plan_working_set(const int3 res, const bool half_velocity)
{
  Pyro3DRuntimeCache &rc = runtime_cache();
  const int64_t vox = int64_t(res.x) * res.y * res.z;
  static const bool enabled = std::getenv("GTE_PYRO3D_SMALL_POOL") == nullptr;
  int total_kb = 0, free_kb = 0;
  if (enabled && GPU_mem_stats_supported()) {
    GPU_mem_stats_get(&total_kb, &free_kb);
  }
  const size_t free_bytes = size_t(std::max(free_kb, 0)) << 10;
  const size_t total_bytes = size_t(std::max(total_kb, 0)) << 10;
  const size_t reserve = std::max<size_t>(768ULL << 20, total_bytes / 5);
  size_t resident_scratch = 0;
  if (free_kb > 0 || total_kb > 0) {
    const Int3Key res_key{res};
    if (rc.pool_res == res) {
      resident_scratch += rc.pooled_bytes;
    }
    if (const std::unique_ptr<MGPyramid3DGPU> *mgp = rc.mg_pyramids.lookup_ptr(res_key);
        mgp && *mgp)
    {
      for (const MGLevel3DGPU &lvl : (*mgp)->levels) {
        const size_t lsz = tex3d_byte_size(lvl.size, gpu::TextureFormat::SFLOAT_32);
        resident_scratch += (lvl.p_a ? lsz : 0) + (lvl.rhs ? lsz : 0) + (lvl.res ? lsz : 0);
      }
      const size_t fsz = tex3d_byte_size(res, gpu::TextureFormat::SFLOAT_32);
      resident_scratch += ((*mgp)->pcg_x ? fsz : 0) + ((*mgp)->pcg_p ? fsz : 0);
    }
    if (const std::unique_ptr<LightScratch3DGPU> *lsp = rc.light_scratches.lookup_ptr(res_key);
        lsp && *lsp)
    {
      const size_t hsz = tex3d_byte_size((*lsp)->half_res, gpu::TextureFormat::SFLOAT_16_16_16_16);
      const size_t ssz = tex3d_byte_size((*lsp)->shadow_res, gpu::TextureFormat::SFLOAT_16_16_16_16);
      resident_scratch += ((*lsp)->scatter_src ? hsz : 0) + ((*lsp)->scatter_a ? hsz : 0) +
                          ((*lsp)->shadow ? ssz : 0);
    }
  }
  const size_t avail_bytes = free_bytes + resident_scratch;
  const size_t room = avail_bytes > reserve ? avail_bytes - reserve : 0;
  const size_t scratch_b_per_vox = half_velocity ? 56 : 72;
  const size_t total_b_per_vox = half_velocity ? 164 : 196;
  const size_t pool_b_per_vox = half_velocity ? 42 : 56;
  rc.pool_res = res;
  rc.keep_scratch = enabled && (vox > 0) && (free_kb > 0 || total_kb > 0) &&
                    room > size_t(vox) * scratch_b_per_vox &&
                    (total_bytes == 0 || total_bytes > size_t(vox) * total_b_per_vox);
  const size_t max_budget = std::max<size_t>(256ULL << 20, std::min<size_t>(2048ULL << 20, room / 2));
  rc.pool_budget = rc.keep_scratch ?
                       std::clamp<size_t>(size_t(vox) * pool_b_per_vox, 256ULL << 20, max_budget) :
                       (256ULL << 20);
  if (rc.pooled_bytes > rc.pool_budget) {
    drain_idle_tex3d_pool();
  }
  static const bool log_memory = std::getenv("GTE_PYRO3D_LOG_MEMORY") != nullptr;
  if (log_memory) {
    std::fprintf(stderr,
                 "[Pyro3D VRAM] free=%d total=%d pool=%zu cap=%zu keep=%d vox=%lld\n",
                 free_kb / 1024, total_kb / 1024, rc.pooled_bytes >> 20,
                 rc.pool_budget >> 20, int(rc.keep_scratch), (long long)vox);
  }
  return rc.keep_scratch;
}

static gpu::Texture *create_tex3d_internal(const int3 res,
                                         const gpu::TextureFormat fmt,
                                         const bool clear_zero,
                                         const char *label)
{
  gpu::Texture *tex = GPU_texture_create_3d(
      label, res.x, res.y, res.z, 1, fmt, GPU_TEXTURE_USAGE_GENERAL, nullptr);
  if (tex == nullptr) {
    drain_idle_tex3d_pool();
    GPU_flush();
    GPU_finish();
    GPU_render_step(true);
    GPU_flush();
    tex = GPU_texture_create_3d(
        label, res.x, res.y, res.z, 1, fmt, GPU_TEXTURE_USAGE_GENERAL, nullptr);
  }
  if (tex != nullptr) {
    GPU_texture_filter_mode(tex, true);
    GPU_texture_extend_mode(tex, GPU_SAMPLER_EXTEND_MODE_EXTEND);
    if (clear_zero) {
      const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      GPU_texture_clear(tex, GPU_DATA_FLOAT, zero);
      pyro_image_barrier();
    }
  }
  return tex;
}

static gpu::Texture *acquire_pooled_tex3d(const int3 res,
                                          const gpu::TextureFormat fmt,
                                          const bool clear_zero)
{
  Pyro3DRuntimeCache &rc = runtime_cache();
  const Tex3DPoolKey key{res, int(fmt)};
  if (Vector<gpu::Texture *> *bucket = rc.tex_pool.lookup_ptr(key);
      bucket != nullptr && !bucket->is_empty())
  {
    gpu::Texture *tex = bucket->pop_last();
    rc.pooled_count = std::max(0, rc.pooled_count - 1);
    const size_t sz = tex3d_byte_size(res, fmt);
    rc.pooled_bytes = (rc.pooled_bytes >= sz) ? (rc.pooled_bytes - sz) : 0;
    if (tex != nullptr) {
      GPU_texture_filter_mode(tex, true);
      GPU_texture_extend_mode(tex, GPU_SAMPLER_EXTEND_MODE_EXTEND);
      if (clear_zero) {
        const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        GPU_texture_clear(tex, GPU_DATA_FLOAT, zero);
        pyro_image_barrier();
      }
      return tex;
    }
  }
  return create_tex3d_internal(res, fmt, clear_zero, "pyro3d_pool");
}

static void recycle_or_free_tex3d(gpu::Texture *tex, const int3 res, const gpu::TextureFormat fmt)
{
  if (tex == nullptr) {
    return;
  }
  if (g_pool_shutting_down || runtime_cache_ptr() == nullptr ||
      GPU_context_active_get() == nullptr)
  {
    if (GPU_context_active_get() != nullptr) {
      GPU_texture_free(tex);
    }
    return;
  }
  Pyro3DRuntimeCache &rc = *runtime_cache_ptr();
  const size_t sz = tex3d_byte_size(res, fmt);
  const bool large_field = rc.keep_scratch && rc.pool_res == res;
  if (rc.pooled_count >= 16 || (!large_field && sz >= (96ULL << 20)) ||
      rc.pooled_bytes + sz > rc.pool_budget)
  {
    GPU_texture_free(tex);
    /* Immediately reclaim heavy 3D VkImages in Vulkan only under tight VRAM pressure
     * so VMA never stacks stale >64MB allocations without stalling pooled reuse. */
    if (!rc.keep_scratch && sz >= 64ULL * 1024ULL * 1024ULL) {
      GPU_flush();
      GPU_render_step(true);
      GPU_flush();
    }
    return;
  }
  const Tex3DPoolKey key{res, int(fmt)};
  rc.tex_pool.lookup_or_add_default(key).append(tex);
  rc.pooled_count++;
  rc.pooled_bytes += sz;
}

static void evict_unused_resolutions(const int3 keep_res)
{
  Pyro3DRuntimeCache *rc = runtime_cache_ptr();
  if (rc == nullptr || GPU_context_active_get() == nullptr) {
    return;
  }
  Vector<int3> active_res;
  if (keep_res.x > 0 && keep_res.y > 0 && keep_res.z > 0) {
    active_res.append(keep_res);
  }
  for (const Pyro3DSimSession &s : rc->sessions.values()) {
    if (s.committed && !s.committed->is_empty()) {
      active_res.append_non_duplicates(s.committed->res);
    }
    if (s.input_snapshot && !s.input_snapshot->is_empty()) {
      active_res.append_non_duplicates(s.input_snapshot->res);
    }
  }
  auto is_active = [&](const int3 r) { return active_res.contains(r); };

  Vector<Tex3DPoolKey> pool_drop;
  for (auto item : rc->tex_pool.items()) {
    if (!is_active(item.key.res)) {
      for (gpu::Texture *t : item.value) {
        if (t != nullptr) {
          GPU_texture_free(t);
        }
        rc->pooled_count = std::max(0, rc->pooled_count - 1);
        const size_t sz = tex3d_byte_size(item.key.res, gpu::TextureFormat(item.key.fmt));
        rc->pooled_bytes = (rc->pooled_bytes >= sz) ? (rc->pooled_bytes - sz) : 0;
      }
      pool_drop.append(item.key);
    }
  }
  bool evicted = false;
  for (const Tex3DPoolKey &k : pool_drop) {
    rc->tex_pool.remove(k);
    evicted = true;
  }

  Vector<Tex3DPoolKey> zero_drop;
  for (auto item : rc->zero_textures.items()) {
    if (!is_active(item.key.res)) {
      if (!evicted) {
        GPU_flush();
        evicted = true;
      }
      if (item.value != nullptr) {
        GPU_texture_free(item.value);
      }
      zero_drop.append(item.key);
    }
  }
  for (const Tex3DPoolKey &k : zero_drop) {
    rc->zero_textures.remove(k);
  }

  /* Transient solver & lighting scratches only ever serve the current active resolution. */
  Vector<Int3Key> mg_drop;
  for (const Int3Key &k : rc->mg_pyramids.keys()) {
    if (k.res != keep_res) {
      mg_drop.append(k);
    }
  }
  if (!mg_drop.is_empty() && !evicted) {
    GPU_flush();
    evicted = true;
  }
  for (const Int3Key &k : mg_drop) {
    rc->mg_pyramids.remove(k);
  }

  Vector<Int3Key> ls_drop;
  for (const Int3Key &k : rc->light_scratches.keys()) {
    if (k.res != keep_res) {
      ls_drop.append(k);
    }
  }
  if (!ls_drop.is_empty() && !evicted) {
    GPU_flush();
    evicted = true;
  }
  for (const Int3Key &k : ls_drop) {
    rc->light_scratches.remove(k);
  }
  if (evicted) {
    GPU_render_step(true);
    GPU_flush();
  }
}

static void drop_mg_pyramids()
{
  Pyro3DRuntimeCache *rc = runtime_cache_ptr();
  if (rc == nullptr || rc->mg_pyramids.is_empty() || GPU_context_active_get() == nullptr) {
    return;
  }
  GPU_flush();
  rc->mg_pyramids.clear();
  GPU_render_step(true);
  GPU_flush();
}

static void drop_light_scratches()
{
  Pyro3DRuntimeCache *rc = runtime_cache_ptr();
  if (rc == nullptr || rc->light_scratches.is_empty() || GPU_context_active_get() == nullptr) {
    return;
  }
  GPU_flush();
  rc->light_scratches.clear();
  GPU_render_step(true);
  GPU_flush();
}

static gpu::StorageBuf *get_bounds_ssbo(const int idx)
{
  Pyro3DRuntimeCache &rc = runtime_cache();
  const int slot = idx & 1;
  if (rc.bounds_ssbo[slot] == nullptr) {
    rc.bounds_ssbo[slot] = GPU_storagebuf_create_ex(
        32, nullptr, GPU_USAGE_DYNAMIC, "pyro3d_bounds_ssbo");
  }
  return rc.bounds_ssbo[slot];
}

static gpu::Texture *get_zero_tex3d(const int3 res, const gpu::TextureFormat fmt)
{
  Pyro3DRuntimeCache &rc = runtime_cache();
  const Tex3DPoolKey key{res, int(fmt)};
  gpu::Texture *&z = rc.zero_textures.lookup_or_add(key, nullptr);
  if (z == nullptr) {
    z = create_tex3d_internal(res, fmt, true, "pyro3d_zero");
  }
  return z;
}

static MGPyramid3DGPU &get_mg_pyramid(const int3 res)
{
  Pyro3DRuntimeCache &rc = runtime_cache();
  const Int3Key key{res};
  std::unique_ptr<MGPyramid3DGPU> *existing = rc.mg_pyramids.lookup_ptr(key);
  if (!existing || !(*existing) || (*existing)->base_res != res ||
      (*existing)->levels.is_empty())
  {
    evict_unused_resolutions(res);
    std::unique_ptr<MGPyramid3DGPU> &ptr = rc.mg_pyramids.lookup_or_add_default(key);
    ptr = std::make_unique<MGPyramid3DGPU>();
    ptr->base_res = res;
    int3 cur = res;
    for (int l = 0; l < 10; l++) {
      MGLevel3DGPU lvl;
      lvl.size = cur;
      lvl.p_a = create_tex3d_internal(cur, gpu::TextureFormat::SFLOAT_32, true, "pyro3d_mg_pa");
      lvl.rhs = create_tex3d_internal(cur, gpu::TextureFormat::SFLOAT_32, true, "pyro3d_mg_rhs");
      lvl.res = create_tex3d_internal(cur, gpu::TextureFormat::SFLOAT_32, true, "pyro3d_mg_res");
      if (!lvl.p_a || !lvl.rhs || !lvl.res) {
        if (lvl.p_a) {
          GPU_texture_free(lvl.p_a);
        }
        if (lvl.rhs) {
          GPU_texture_free(lvl.rhs);
        }
        if (lvl.res) {
          GPU_texture_free(lvl.res);
        }
        break;
      }
      ptr->levels.append(lvl);
      const int min_d = std::min({cur.x, cur.y, cur.z});
      const int max_d = std::max({cur.x, cur.y, cur.z});
      if (min_d <= 3 || max_d <= 6 || ptr->levels.size() >= 10) {
        break;
      }
      cur = int3(std::max((cur.x + 1) / 2, 2),
                 std::max((cur.y + 1) / 2, 2),
                 std::max((cur.z + 1) / 2, 2));
    }
    const int gx = (res.x + 7) / 8;
    const int gy = (res.y + 7) / 8;
    const int gz = (res.z + 7) / 8;
    ptr->pcg_num_partials = std::max(gx * gy * gz, 1);
    ptr->pcg_partial = GPU_storagebuf_create_ex(size_t(ptr->pcg_num_partials) * sizeof(float),
                                                nullptr,
                                                GPU_USAGE_DYNAMIC,
                                                "pyro3d_pcg_partial");
    ptr->pcg_scalars = GPU_storagebuf_create_ex(
        16 * sizeof(float), nullptr, GPU_USAGE_DYNAMIC, "pyro3d_pcg_scalars");
    ptr->ind_full = GPU_storagebuf_create_ex(16, nullptr, GPU_USAGE_DYNAMIC, "pyro3d_ind_full");
    ptr->ind_rbgs = GPU_storagebuf_create_ex(16, nullptr, GPU_USAGE_DYNAMIC, "pyro3d_ind_rbgs");
    ptr->ind_dot0 = GPU_storagebuf_create_ex(16, nullptr, GPU_USAGE_DYNAMIC, "pyro3d_ind_dot0");
    ptr->ind_dot1 = GPU_storagebuf_create_ex(16, nullptr, GPU_USAGE_DYNAMIC, "pyro3d_ind_dot1");
    if (ptr->pcg_partial) {
      GPU_storagebuf_clear_to_zero(ptr->pcg_partial);
    }
    if (ptr->pcg_scalars) {
      GPU_storagebuf_clear_to_zero(ptr->pcg_scalars);
    }
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_BUFFER_UPDATE);
    return *ptr;
  }
  return *(*existing);
}

static LightScratch3DGPU &get_light_scratch(const int3 full_res)
{
  const int3 hres(std::max(full_res.x / 2, 8),
                  std::max(full_res.y / 2, 8),
                  std::max(full_res.z / 2, 8));
  const int64_t total_vox = int64_t(full_res.x) * full_res.y * full_res.z;
  const int3 sres = (total_vox < 2000000LL) ? full_res : hres;
  Pyro3DRuntimeCache &rc = runtime_cache();
  const Int3Key key{full_res};
  std::unique_ptr<LightScratch3DGPU> *existing = rc.light_scratches.lookup_ptr(key);
  if (!existing || !(*existing) || (*existing)->full_res != full_res ||
      (*existing)->half_res != hres || (*existing)->shadow_res != sres ||
      (*existing)->scatter_src == nullptr ||
      (*existing)->shadow == nullptr || (*existing)->brick_max == nullptr)
  {
    evict_unused_resolutions(full_res);
    std::unique_ptr<LightScratch3DGPU> &ptr = rc.light_scratches.lookup_or_add_default(key);
    ptr = std::make_unique<LightScratch3DGPU>();
    ptr->full_res = full_res;
    ptr->half_res = hres;
    ptr->shadow_res = sres;
    ptr->scatter_src = create_tex3d_internal(
        hres, gpu::TextureFormat::SFLOAT_16_16_16_16, true, "pyro3d_lsrc");
    ptr->scatter_a = create_tex3d_internal(
        hres, gpu::TextureFormat::SFLOAT_16_16_16_16, true, "pyro3d_lsca");
    ptr->shadow = create_tex3d_internal(
        sres, gpu::TextureFormat::SFLOAT_16_16_16_16, true, "pyro3d_lshad");
    ptr->brick_max = create_tex3d_internal(
        int3(24, 24, 24), gpu::TextureFormat::SFLOAT_16, true, "pyro3d_brick");
    if (ptr->brick_max) {
      GPU_texture_filter_mode(ptr->brick_max, false);
    }
    return *ptr;
  }
  return *(*existing);
}

static void bind_tex(gpu::Shader *sh, const char *name, gpu::Texture *tex)
{
  const int unit = GPU_shader_get_sampler_binding(sh, name);
  if (unit >= 0 && tex != nullptr) {
    GPU_texture_bind(tex, unit);
  }
}

static void bind_img(gpu::Shader *sh, const char *name, gpu::Texture *tex)
{
  const int unit = GPU_shader_get_sampler_binding(sh, name);
  if (unit >= 0 && tex != nullptr) {
    GPU_texture_image_bind(tex, unit);
  }
}

static void build_bricks(Context &context, const int3 res, const int3 origin, const float dt_voxels)
{
  PyroBrickDispatch &b = runtime_cache().bricks;
  if (!b.ready) {
    return;
  }
  const int3 old = (b.old_res + 3) / 4;
  const int3 grid = (res + 7) / 8;
  const int count = grid.x * grid.y * grid.z;
  const int seeds = old.x * old.y * old.z;
  if (count > 32 * 65535 || math::reduce_max(grid) > 1024 || !b.reserve_tiles(count)) {
    return;
  }
  gpu::Shader *sh = context.get_shader("compositor_pyro3d_blocks");
  if (!sh) {
    return;
  }
  const uint32_t full_args[4] = {128u, 0u, 1u, 0u};
  const uint32_t half_args[4] = {64u, 0u, 1u, 0u};
  GPU_storagebuf_update(b.full, full_args);
  GPU_storagebuf_update(b.half, half_args);
  const uint32_t small_args[4] = {16u, 0u, 1u, 0u};
  GPU_storagebuf_update(b.small, small_args);
  const uint32_t coarse_args[4] = {2u, 0u, 1u, 0u};
  GPU_storagebuf_update(b.coarse, coarse_args);
  const uint32_t reduce_args[4] = {256u, 0u, 1u, 0u};
  GPU_storagebuf_update(b.reduce, reduce_args);
  GPU_storagebuf_clear_to_zero(b.list);
  GPU_storagebuf_clear_to_zero(b.flags);
  GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_BUFFER_UPDATE);
  GPU_shader_bind(sh);
  auto bind = [&](const char *name, gpu::StorageBuf *buf) {
    GPU_storagebuf_bind(buf, GPU_shader_get_ssbo_binding(sh, name));
  };
  bind("brick_seed", b.seeds);
  bind("brick_flags", b.flags);
  bind("block_list", b.list);
  bind("full_args", b.full);
  bind("half_args", b.half);
  bind("small_args", b.small);
  bind("coarse_args", b.coarse);
  bind("reduce_args", b.reduce);
  auto set_shape = [&](const char *name, const int3 dims, const int w) {
    const int values[4] = {dims.x, dims.y, dims.z, w};
    GPU_shader_uniform_int_ex(sh, GPU_shader_get_uniform(sh, name), 4, 1, values);
  };
  set_shape("old_shape", old, seeds);
  set_shape("new_shape", grid, count);
  GPU_shader_uniform_1f(sh, "dt_voxels", dt_voxels);
  for (int phase = 0; phase < 2; phase++) {
    set_shape("offset_mode", b.old_origin - origin, phase);
    const uint groups = uint(((phase == 0 ? seeds : count) + 127) / 128);
    GPU_compute_dispatch(sh, std::min(groups, 1024u), (groups + 1023u) / 1024u, 1u);
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_COMMAND | GPU_BARRIER_BUFFER_UPDATE);
  }
  for (gpu::StorageBuf *buf : {b.seeds, b.flags, b.list, b.full, b.half, b.small, b.coarse, b.reduce}) {
    GPU_storagebuf_unbind(buf);
  }
  GPU_shader_unbind();
  b.active = true;
  ++b.lighting_id;
  static const bool audit = std::getenv("GTE_PYRO3D_LOG_BLOCKS") != nullptr;
  if (audit) {
    Vector<uint32_t> words;
    words.resize(b.tile_capacity + 4);
    GPU_storagebuf_read(b.list, words.data());
    uint32_t args[4] = {};
    GPU_storagebuf_read(b.full, args);
    std::fprintf(stderr,
                 "[BRICKS] frame=%d tiles=%u total=%d groups=%u dense=%d pct=%.3f\n",
                 context.get_frame_number(), words[0], count, args[0] * args[1], count * 4,
                 100.0 * words[0] / count);
  }
}

/* A dense sentinel permits the same compiled shader to be used by standalone
 * nodes, small grids, and coarse multigrid levels. */
static bool dispatch_bricks(gpu::Shader *sh, const bool sparse, const bool half, const int level = 0)
{
  PyroBrickDispatch &b = runtime_cache().bricks;
  const bool use = sparse && b.active;
  gpu::StorageBuf *list = use ? b.list : b.dense_buffer();
  GPU_storagebuf_bind(list, GPU_shader_get_ssbo_binding(sh, "pyro_blocks"));
  if (use) {
    GPU_compute_dispatch_indirect(sh, level == 2 ? b.coarse :
                                      level == 1 ? b.small : (half ? b.half : b.full));
  }
  return use;
}

static void unbind_bricks(const bool sparse)
{
  PyroBrickDispatch &b = runtime_cache().bricks;
  GPU_storagebuf_unbind(sparse ? b.list : b.dense);
}

static void dispatch3d(gpu::Shader *sh, const int3 size)
{
  GPU_compute_dispatch(sh,
                       uint((size.x + 7) / 8),
                       uint((size.y + 3) / 4),
                       uint((size.z + 3) / 4));
  GPU_texture_unbind_all();
  GPU_texture_image_unbind_all();
  GPU_shader_unbind();
  pyro_image_barrier();
}

static bool owns_bricks(const PyroVolumeData &v)
{
  return v.lighting_brick_id != 0 && v.lighting_brick_id == runtime_cache().bricks.lighting_id;
}

static void dispatch_field(gpu::Shader *sh, const int3 size, const bool sparse = true, const bool reuse = false)
{
  auto &b = runtime_cache().bricks;
  const bool active = b.active;
  b.active = active || reuse;
  const bool used = dispatch_bricks(sh, sparse, false);
  b.active = active;
  if (!used) {
    GPU_compute_dispatch(sh, uint((size.x + 7) / 8), uint((size.y + 3) / 4), uint((size.z + 3) / 4));
  }
  unbind_bricks(used);
  GPU_texture_unbind_all();
  GPU_texture_image_unbind_all();
  GPU_shader_unbind();
  pyro_image_barrier();
}

/* Both fields live in simulation coordinates and are independent of the
 * moving active box. Generate once on-device, never stage through the CPU. */
static bool ensure_noise_tiles(Context &context, const bool need_hat)
{
  static const bool enabled = std::getenv("GTE_PYRO3D_ANALYTIC_NOISE") == nullptr;
  if (!enabled) {
    return false;
  }
  auto build = [&](gpu::Texture *&tile, const int side, const char *shader) -> bool {
    if (tile) {
      return true;
    }
    gpu::Shader *sh = context.get_shader(shader);
    if (!sh) {
      return false;
    }
    tile = create_tex3d_internal(int3(side), gpu::TextureFormat::SFLOAT_16_16_16_16, false, shader);
    if (!tile) {
      return false;
    }
    GPU_texture_extend_mode(tile, GPU_SAMPLER_EXTEND_MODE_REPEAT);
    GPU_shader_bind(sh);
    bind_img(sh, "tile_img", tile);
    dispatch3d(sh, int3(side));
    return true;
  };
  Pyro3DRuntimeCache &rc = runtime_cache();
  return build(rc.curl_tile, 128, "compositor_pyro3d_curl_tile") &&
         (!need_hat || build(rc.hat_tile, 32, "compositor_pyro3d_hat_tile"));
}

static gpu::Texture *tex_or_zero(const PyroField3DPtr &f,
                                 const int3 res,
                                 const gpu::TextureFormat fmt)
{
  if (f && f->res == res) {
    if (gpu::Texture *t = f->ensure_gpu()) {
      return t;
    }
  }
  return get_zero_tex3d(res, fmt);
}

static PyroField3D *new_gpu_field_raw(const int3 res,
                                      const gpu::TextureFormat fmt,
                                      const bool clear_zero)
{
  PyroField3D *f = new PyroField3D();
  f->res = res;
  f->gpu_fmt = fmt;
  f->channels = fmt_channels(fmt);
  f->gpu_tex = acquire_pooled_tex3d(res, fmt, clear_zero || runtime_cache().bricks.active);
  return f;
}

static PyroField3D *new_cpu_field_raw(const int3 res, const int channels, const bool clear_zero)
{
  PyroField3D *f = new PyroField3D();
  f->res = res;
  f->channels = channels;
  f->gpu_fmt = (channels == 1) ? gpu::TextureFormat::SFLOAT_16 :
                                 gpu::TextureFormat::SFLOAT_32_32_32_32;
  const int64_t n = int64_t(res.x) * res.y * res.z * channels;
  f->cpu_data.reinitialize(n);
  if (clear_zero) {
    f->cpu_data.fill(0.0f);
  }
  return f;
}

struct FieldMut {
  PyroField3D *ptr = nullptr;
  FieldMut() = default;
  explicit FieldMut(PyroField3D *p) : ptr(p) {}
  ~FieldMut()
  {
    if (ptr != nullptr) {
      PyroField3DPtr drop(ptr);
      ptr = nullptr;
    }
  }
  FieldMut(const FieldMut &) = delete;
  FieldMut &operator=(const FieldMut &) = delete;
  FieldMut(FieldMut &&o) noexcept : ptr(o.ptr)
  {
    o.ptr = nullptr;
  }
  FieldMut &operator=(FieldMut &&o) noexcept
  {
    if (this != &o) {
      if (ptr != nullptr) {
        PyroField3DPtr drop(ptr);
      }
      ptr = o.ptr;
      o.ptr = nullptr;
    }
    return *this;
  }
  PyroField3D *operator->() const
  {
    return ptr;
  }
  operator PyroField3DPtr() &&
  {
    PyroField3D *r = ptr;
    ptr = nullptr;
    return PyroField3DPtr(r);
  }
  explicit operator bool() const
  {
    return ptr != nullptr;
  }
};

struct VolMut {
  PyroVolumeData *ptr = nullptr;
  VolMut() = default;
  explicit VolMut(PyroVolumeData *p) : ptr(p) {}
  ~VolMut()
  {
    if (ptr != nullptr) {
      PyroVolumeDataPtr drop(ptr);
      ptr = nullptr;
    }
  }
  VolMut(const VolMut &) = delete;
  VolMut &operator=(const VolMut &) = delete;
  VolMut(VolMut &&o) noexcept : ptr(o.ptr)
  {
    o.ptr = nullptr;
  }
  VolMut &operator=(VolMut &&o) noexcept
  {
    if (this != &o) {
      if (ptr != nullptr) {
        PyroVolumeDataPtr drop(ptr);
      }
      ptr = o.ptr;
      o.ptr = nullptr;
    }
    return *this;
  }
  PyroVolumeData *operator->() const
  {
    return ptr;
  }
  const PyroVolumeData &ref() const
  {
    return *ptr;
  }
  operator PyroVolumeDataPtr() &&
  {
    PyroVolumeData *r = ptr;
    ptr = nullptr;
    return PyroVolumeDataPtr(r);
  }
};

static VolMut clone_vol_mut(const PyroVolumeData &src)
{
  PyroVolumeData *v = new PyroVolumeData(src.virtual_res, src.grid_origin, src.res);
  v->ground_collision = src.ground_collision;
  v->ground_height = src.ground_height;
  v->boundary_mode = src.boundary_mode;
  v->in_sim_zone = src.in_sim_zone;
  v->half_velocity = src.half_velocity;
  v->brick_frame = src.brick_frame;
  v->lighting_brick_id = src.lighting_brick_id;
  v->pending_combustion = src.pending_combustion;
  v->sparse_session_key = src.sparse_session_key;
  v->sim_virtual_res = src.sim_virtual_res;
  v->sparse_display_dirty = src.sparse_display_dirty;
  v->sparse_read_only = src.sparse_read_only;
  v->density = src.density;
  v->temperature = src.temperature;
  v->fuel = src.fuel;
  v->flame = src.flame;
  v->velocity = src.velocity;
  v->divergence = src.divergence;
  return VolMut(v);
}

static void dispatch_2d(gpu::Shader *sh, const int2 size)
{
  GPU_compute_dispatch(sh, uint((size.x + 15) / 16), uint((size.y + 15) / 16), 1u);
  GPU_texture_unbind_all();
  GPU_texture_image_unbind_all();
  GPU_shader_unbind();
  pyro_image_barrier();
}

}  // namespace

/* --------------------------------------------------------------------
 * PyroField3D & Bundle Helpers
 * -------------------------------------------------------------------- */

ImplicitSharingPtr<PyroField3D> PyroField3D::create_gpu(const int3 res,
                                                        const gpu::TextureFormat fmt,
                                                        const bool clear_zero)
{
  PyroField3D *f = new PyroField3D();
  f->res = res;
  f->gpu_fmt = fmt;
  f->channels = fmt_channels(fmt);
  f->gpu_tex = acquire_pooled_tex3d(res, fmt, clear_zero);
  return ImplicitSharingPtr<PyroField3D>(f);
}

ImplicitSharingPtr<PyroField3D> PyroField3D::create_cpu(const int3 res,
                                                        const int channels,
                                                        const bool clear_zero)
{
  PyroField3D *f = new PyroField3D();
  f->res = res;
  f->channels = channels;
  f->gpu_fmt = (channels == 1) ? gpu::TextureFormat::SFLOAT_16 :
                                 gpu::TextureFormat::SFLOAT_32_32_32_32;
  const int64_t n = int64_t(res.x) * res.y * res.z * channels;
  if (clear_zero) {
    f->cpu_data.reinitialize(n);
    f->cpu_data.fill(0.0f);
  }
  else {
    f->cpu_data.reinitialize(n);
  }
  return ImplicitSharingPtr<PyroField3D>(f);
}

gpu::Texture *PyroField3D::ensure_gpu() const
{
  if (gpu_tex != nullptr) {
    return gpu_tex;
  }
  if (!cpu_data.is_empty() && GPU_context_active_get() != nullptr) {
    gpu::Texture *tex = acquire_pooled_tex3d(res, gpu_fmt, false);
    if (tex != nullptr) {
      GPU_texture_update(tex, GPU_DATA_FLOAT, cpu_data.data());
      pyro_image_barrier();
      const_cast<PyroField3D *>(this)->gpu_tex = tex;
      return tex;
    }
  }
  return nullptr;
}

Span<float> PyroField3D::ensure_cpu() const
{
  if (!cpu_data.is_empty()) {
    return cpu_data;
  }
  if (gpu_tex != nullptr && GPU_context_active_get() != nullptr) {
    pyro_tex_readback_barrier();
    const int64_t n = int64_t(res.x) * res.y * res.z * channels;
    cpu_data.reinitialize(n);
    if (channels == 1 || channels == 4) {
      GPU_texture_read(gpu_tex, GPU_DATA_FLOAT, 0, cpu_data.data());
    }
    else {
      cpu_data.fill(0.0f);
    }
    return cpu_data;
  }
  return {};
}

void PyroField3D::delete_self()
{
  if (gpu_tex != nullptr) {
    recycle_or_free_tex3d(gpu_tex, res, gpu_fmt);
    gpu_tex = nullptr;
  }
  cpu_data.clear_and_shrink();
  delete this;
}

PyroVolumeDataPtr create_volume(const int3 res,
                                const bool ground_collision,
                                const float ground_height,
                                const int boundary_mode)
{
  const int vres = std::max({res.x, res.y, res.z, 16});
  PyroVolumeData *v = new PyroVolumeData(vres, int3(0, 0, 0), int3(0, 0, 0));
  v->ground_collision = ground_collision;
  v->ground_height = ground_height;
  v->boundary_mode = boundary_mode;
  return PyroVolumeDataPtr(v);
}

ImplicitSharingPtr<PyroVolumeData> clone_volume_mutable(const PyroVolumeData &src)
{
  PyroVolumeData *v = new PyroVolumeData(src.virtual_res, src.grid_origin, src.res);
  v->ground_collision = src.ground_collision;
  v->ground_height = src.ground_height;
  v->boundary_mode = src.boundary_mode;
  v->in_sim_zone = src.in_sim_zone;
  v->half_velocity = src.half_velocity;
  v->brick_frame = src.brick_frame;
  v->lighting_brick_id = src.lighting_brick_id;
  v->pending_combustion = src.pending_combustion;
  v->sparse_session_key = src.sparse_session_key;
  v->sim_virtual_res = src.sim_virtual_res;
  v->sparse_display_dirty = src.sparse_display_dirty;
  v->sparse_read_only = src.sparse_read_only;
  v->density = src.density;
  v->temperature = src.temperature;
  v->fuel = src.fuel;
  v->flame = src.flame;
  v->velocity = src.velocity;
  v->divergence = src.divergence;
  return ImplicitSharingPtr<PyroVolumeData>(v);
}

static nodes::BundleKey pyro_volume_bundle_key()
{
  return *nodes::BundleKey::from_ustr("pyro_volume_3d"_ustr);
}

PyroVolumeDataPtr extract_volume(const Result &bundle_result)
{
  if (!bundle_result.is_allocated() || bundle_result.type() != ResultType::Bundle) {
    return nullptr;
  }
  const nodes::BundlePtr &bundle = bundle_result.get_single_value<nodes::BundlePtr>();
  if (!bundle) {
    return nullptr;
  }
  return bundle->lookup<PyroVolumeDataPtr>(pyro_volume_bundle_key()).value_or(nullptr);
}

void store_volume(Context & /*context*/,
                  Result &out_bundle_result,
                  const PyroVolumeDataPtr &volume)
{
  if (!out_bundle_result.should_compute()) {
    return;
  }
  nodes::BundlePtr bundle = nodes::Bundle::create();
  if (volume) {
    const_cast<nodes::Bundle *>(bundle.get())->add(pyro_volume_bundle_key(), volume);
  }
  out_bundle_result.allocate_single_value();
  out_bundle_result.set_single_value(std::move(bundle));
}

/* --------------------------------------------------------------------
 * Session Persistence & Lifecycle
 * -------------------------------------------------------------------- */

Pyro3DSimSession &lookup_or_add_session(const uint session_uid, const int32_t output_node_id)
{
  return runtime_cache().sessions.lookup_or_add_default(
      image_sim_zone::SimZoneKey{session_uid, output_node_id});
}

Pyro3DSimSession *lookup_session_ptr(const uint session_uid, const int32_t output_node_id)
{
  if (runtime_cache_ptr() == nullptr) {
    return nullptr;
  }
  return runtime_cache().sessions.lookup_ptr(
      image_sim_zone::SimZoneKey{session_uid, output_node_id});
}

void prepare_cook()
{
  if (runtime_cache_ptr() == nullptr) {
    return;
  }
  for (Pyro3DSimSession &s : runtime_cache().sessions.values()) {
    s.input_frame = INT_MIN;
    s.input_snapshot.reset();
  }
}

/* -------------------------------------------------------------------- */
/* Shared bf_geometry 8x8x8 Sparse CUDA/CPU Bridge Helpers              */
/* -------------------------------------------------------------------- */

static inline bool use_shared_sparse_pyro()
{
  return std::getenv("BIKINI_GTE_PYRO_SHARED_SPARSE") != nullptr &&
         std::getenv("BIKINI_GTE_PYRO_LEGACY_GLSL") == nullptr;
}

static inline bool is_simzone_sparse_key(const uint64_t k)
{
  return (k & 0x8000000000000000ULL) != 0ULL;
}

static uint64_t alloc_standalone_sparse_key()
{
  static std::atomic<uint64_t> s_ring{0};
  const uint64_t slot = s_ring.fetch_add(1ULL, std::memory_order_relaxed) & 31ULL;
  const uint64_t key = 0x4000000000000000ULL | slot;
  geometry::pyro_solver_reset_cache_key(key);
  return key;
}

static geometry::PyroCompactVolumeDesc make_gte_sparse_desc(const PyroVolumeData &v,
                                                            const int vres_override = 0)
{
  geometry::PyroCompactVolumeDesc d;
  d.virtual_res = (vres_override >= 16) ? vres_override :
                                          std::max({v.sim_virtual_res, v.virtual_res, 16});
  d.grid_origin = v.grid_origin;
  d.active_res = v.res;
  d.ground_collision = v.ground_collision;
  d.ground_height = v.ground_height;
  d.boundary_mode = v.boundary_mode;
  return d;
}

static geometry::PyroCompactFieldsHost extract_seed_compact_from_vol(const PyroVolumeData &v);

static uint64_t resolve_mutable_sparse_key(const PyroVolumeData &in_vol,
                                           geometry::PyroCompactFieldsHost &r_seed,
                                           const bool use_gpu)
{
  if (in_vol.sparse_session_key != 0ULL && !in_vol.sparse_read_only) {
    r_seed = extract_seed_compact_from_vol(in_vol);
    return in_vol.sparse_session_key;
  }
  const uint64_t new_key = alloc_standalone_sparse_key();
  if (in_vol.sparse_session_key != 0ULL) {
    const geometry::PyroCompactVolumeDesc in_desc = make_gte_sparse_desc(in_vol);
    if (geometry::pyro_gte_export_display(
            in_vol.sparse_session_key, in_desc, r_seed, true, use_gpu))
    {
      return new_key;
    }
  }
  r_seed = extract_seed_compact_from_vol(in_vol);
  return new_key;
}

static geometry::PyroCompactFieldsHost extract_seed_compact_from_vol(const PyroVolumeData &v)
{
  geometry::PyroCompactFieldsHost seed;
  if (v.sparse_display_dirty || v.res.x <= 0 || v.res.y <= 0 || v.res.z <= 0) {
    return seed;
  }
  if (!v.density && !v.temperature && !v.flame && !v.fuel && !v.velocity) {
    return seed;
  }
  seed.virtual_res = std::max(v.virtual_res, 16);
  seed.grid_origin = v.grid_origin;
  seed.active_res = v.res;
  const int64_t nv = int64_t(v.res.x) * v.res.y * v.res.z;

  auto copy_scalar = [&](const PyroField3DPtr &f, Vector<float> &dst) {
    if (!f || f->res != v.res) {
      return;
    }
    const Span<float> sp = f->ensure_cpu();
    if (sp.size() >= nv) {
      dst.resize(nv);
      std::memcpy(dst.data(), sp.data(), size_t(nv) * sizeof(float));
    }
  };
  copy_scalar(v.density, seed.density);
  copy_scalar(v.temperature, seed.temperature);
  copy_scalar(v.flame, seed.flame);
  copy_scalar(v.fuel, seed.fuel);
  if (v.velocity && v.velocity->res == v.res) {
    const Span<float> sp = v.velocity->ensure_cpu();
    const int ch = std::max(v.velocity->channels, 1);
    if (sp.size() >= nv * ch && ch >= 3) {
      seed.velocity.resize(nv * 3);
      for (int64_t i = 0; i < nv; ++i) {
        seed.velocity[i * 3 + 0] = sp[i * ch + 0];
        seed.velocity[i * 3 + 1] = sp[i * ch + 1];
        seed.velocity[i * 3 + 2] = sp[i * ch + 2];
      }
    }
  }
  return seed;
}

static PyroField3DPtr make_field1_from_vector(const int3 res, const Vector<float> &src)
{
  if (res.x <= 0 || res.y <= 0 || res.z <= 0 || src.is_empty()) {
    return nullptr;
  }
  auto f = PyroField3D::create_cpu(res, 1, false);
  const int64_t nv = int64_t(res.x) * res.y * res.z;
  const_cast<PyroField3D *>(f.get())->cpu_data.resize(nv);
  std::memcpy(const_cast<PyroField3D *>(f.get())->cpu_data.data(),
              src.data(),
              size_t(std::min<int64_t>(nv, src.size())) * sizeof(float));
  return PyroField3DPtr(f);
}

static PyroField3DPtr make_field4_from_vec3(const int3 res, const Vector<float> &src3)
{
  if (res.x <= 0 || res.y <= 0 || res.z <= 0 || src3.is_empty()) {
    return nullptr;
  }
  auto f = PyroField3D::create_cpu(res, 4, false);
  const int64_t nv = int64_t(res.x) * res.y * res.z;
  Vector<float> &dst = const_cast<PyroField3D *>(f.get())->cpu_data;
  dst.resize(nv * 4);
  if (src3.size() >= nv * 3) {
    for (int64_t i = 0; i < nv; ++i) {
      dst[i * 4 + 0] = src3[i * 3 + 0];
      dst[i * 4 + 1] = src3[i * 3 + 1];
      dst[i * 4 + 2] = src3[i * 3 + 2];
      dst[i * 4 + 3] = 0.0f;
    }
  }
  return PyroField3DPtr(f);
}

static void apply_compact_fields_to_vol(const int sim_vres,
                                        const geometry::PyroCompactFieldsHost &cmp,
                                        PyroVolumeData *out)
{
  out->sim_virtual_res = sim_vres;
  out->virtual_res = std::max(cmp.virtual_res, 16);
  out->grid_origin = cmp.grid_origin;
  out->res = cmp.active_res;
  out->sparse_display_dirty = false;
  if (cmp.active_res.x <= 0 || cmp.active_res.y <= 0 || cmp.active_res.z <= 0) {
    out->density.reset();
    out->temperature.reset();
    out->flame.reset();
    out->fuel.reset();
    out->velocity.reset();
    return;
  }
  out->density = make_field1_from_vector(cmp.active_res, cmp.density);
  out->temperature = make_field1_from_vector(cmp.active_res, cmp.temperature);
  out->flame = make_field1_from_vector(cmp.active_res, cmp.flame);
  if (!cmp.fuel.is_empty()) {
    out->fuel = make_field1_from_vector(cmp.active_res, cmp.fuel);
  }
  if (!cmp.velocity.is_empty()) {
    out->velocity = make_field4_from_vec3(cmp.active_res, cmp.velocity);
  }
}

static PyroVolumeDataPtr materialize_sparse_display_vol(Context &context,
                                                        const PyroVolumeData &in_vol)
{
  if (in_vol.sparse_session_key == 0 || !in_vol.sparse_display_dirty) {
    return nullptr;
  }
  const geometry::PyroCompactVolumeDesc desc = make_gte_sparse_desc(in_vol);
  geometry::PyroCompactFieldsHost cmp;
  if (!geometry::pyro_gte_export_display(
          in_vol.sparse_session_key, desc, cmp, false, context.use_gpu()))
  {
    return nullptr;
  }
  VolMut out = clone_vol_mut(in_vol);
  apply_compact_fields_to_vol(desc.virtual_res, cmp, out.ptr);
  return std::move(out);
}

void reset_zone(const uint session_uid, const int32_t output_node_id)
{
  if (runtime_cache_ptr() == nullptr) {
    return;
  }
  const image_sim_zone::SimZoneKey key{session_uid, output_node_id};
  if (Pyro3DSimSession *s = runtime_cache().sessions.lookup_ptr(key)) {
    s->committed.reset();
    s->input_snapshot.reset();
    s->solved_frames.clear();
    s->last_solved = INT_MIN;
    s->input_frame = INT_MIN;
    runtime_cache().sessions.remove(key);
    evict_unused_resolutions(int3(0));
  }
  if (output_node_id != 0) {
    const uint64_t gte_key = 0x8000000000000000ULL | (uint64_t(session_uid) << 32) |
                             uint32_t(output_node_id);
    geometry::pyro_solver_reset_cache_key(gte_key);
  }
}

void prune_caches(const int3 keep_res)
{
  evict_unused_resolutions(keep_res);
}

void free_session_caches()
{
  Pyro3DRuntimeCache *&rc = runtime_cache_ptr();
  if (rc == nullptr) {
    return;
  }
  g_pool_shutting_down = true;
  const bool has_ctx = (GPU_context_active_get() != nullptr);

  rc->sessions.clear();
  if (has_ctx) {
    rc->bricks.release();
  }
  if (has_ctx && rc->curl_tile) {
    GPU_texture_free(rc->curl_tile);
  }
  if (has_ctx && rc->hat_tile) {
    GPU_texture_free(rc->hat_tile);
  }
  for (Vector<gpu::Texture *> &bucket : rc->tex_pool.values()) {
    if (has_ctx) {
      for (gpu::Texture *t : bucket) {
        if (t != nullptr) {
          GPU_texture_free(t);
        }
      }
    }
    bucket.clear();
  }
  rc->tex_pool.clear();
  rc->pooled_count = 0;
  rc->pooled_bytes = 0;

  for (gpu::Texture *t : rc->zero_textures.values()) {
    if (has_ctx && t != nullptr) {
      GPU_texture_free(t);
    }
  }
  rc->zero_textures.clear();

  rc->mg_pyramids.clear();
  rc->light_scratches.clear();
  rc->light_cache.free_textures();
  for (int i = 0; i < 2; i++) {
    if (rc->bounds_ssbo[i] != nullptr) {
      if (has_ctx) {
        GPU_storagebuf_free(rc->bounds_ssbo[i]);
      }
      rc->bounds_ssbo[i] = nullptr;
    }
  }
  rc->bounds_pending = false;
  geometry::pyro_solver_free_session_caches();

  delete rc;
  rc = nullptr;
}

bool should_hold_solved_frame(const uint session_uid,
                              const int32_t output_node_id,
                              const int frame,
                              const Scene &scene)
{
  if (output_node_id == 0) {
    return false;
  }
  const int start_frame = image_sim_zone::scene_sim_start_frame(scene);
  if (frame <= start_frame) {
    return false;
  }
  const Pyro3DSimSession *s = lookup_session_ptr(session_uid, output_node_id);
  return s != nullptr && s->last_solved == frame && s->committed;
}

/* --------------------------------------------------------------------
 * CPU Math Helpers (Fallback when GTE_FORCE_CPU=1)
 * -------------------------------------------------------------------- */

namespace {

inline size_t vidx(const int x, const int y, const int z, const int3 res)
{
  return (size_t(z) * size_t(res.y) + size_t(y)) * size_t(res.x) + size_t(x);
}

inline float cpu_smoothstep(const float edge0, const float edge1, const float x)
{
  const float denom = edge1 - edge0;
  if (std::abs(denom) < 1e-12f) {
    return (x >= edge1) ? 1.0f : 0.0f;
  }
  const float t = math::clamp((x - edge0) / denom, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

inline float cpu_hash31(const int3 p, const float seed)
{
  uint n = uint(p.x) * 374761393u + uint(p.y) * 668265263u + uint(p.z) * 2147483647u +
           uint(int(seed * 131.0f)) * 1597334677u;
  n = (n ^ (n >> 13u)) * 1274126177u;
  n = n ^ (n >> 16u);
  return float(n & 0x00FFFFFFu) / 16777215.0f;
}

inline float cpu_noise3(const float3 p, const float seed)
{
  const int3 i(int(std::floor(p.x)), int(std::floor(p.y)), int(std::floor(p.z)));
  const float3 f(p.x - float(i.x), p.y - float(i.y), p.z - float(i.z));
  const float3 u(f.x * f.x * (3.0f - 2.0f * f.x),
                 f.y * f.y * (3.0f - 2.0f * f.y),
                 f.z * f.z * (3.0f - 2.0f * f.z));
  const auto h = [&](int dx, int dy, int dz) { return cpu_hash31(i + int3(dx, dy, dz), seed); };
  const float nx00 = math::interpolate(h(0, 0, 0), h(1, 0, 0), u.x);
  const float nx10 = math::interpolate(h(0, 1, 0), h(1, 1, 0), u.x);
  const float nx01 = math::interpolate(h(0, 0, 1), h(1, 0, 1), u.x);
  const float nx11 = math::interpolate(h(0, 1, 1), h(1, 1, 1), u.x);
  return math::interpolate(math::interpolate(nx00, nx10, u.y),
                           math::interpolate(nx01, nx11, u.y),
                           u.z) *
             2.0f -
         1.0f;
}

inline float cpu_fbm3(float3 p, const float seed)
{
  float sum = 0.0f;
  float amp = 0.55f;
  for (int i = 0; i < 3; i++) {
    sum += amp * cpu_noise3(p, seed + float(i) * 19.3f);
    p = p * 2.07f + float3(13.7f, 29.1f, 47.3f);
    amp *= 0.5f;
  }
  return sum;
}

inline float3 cpu_turb_potential(const float3 p)
{
  return float3(cpu_noise3(p + float3(17.3f, 0.0f, 0.0f), 0.0f),
                cpu_noise3(p + float3(0.0f, 43.1f, 0.0f), 0.0f),
                cpu_noise3(p + float3(0.0f, 0.0f, 71.7f), 0.0f));
}

inline float3 cpu_turb_curl(const float3 p)
{
  constexpr float e = 0.08f;
  const float3 px1 = cpu_turb_potential(p + float3(e, 0.0f, 0.0f));
  const float3 px0 = cpu_turb_potential(p - float3(e, 0.0f, 0.0f));
  const float3 py1 = cpu_turb_potential(p + float3(0.0f, e, 0.0f));
  const float3 py0 = cpu_turb_potential(p - float3(0.0f, e, 0.0f));
  const float3 pz1 = cpu_turb_potential(p + float3(0.0f, 0.0f, e));
  const float3 pz0 = cpu_turb_potential(p - float3(0.0f, 0.0f, e));
  const float inv2e = 1.0f / (2.0f * e);
  return float3((py1.z - py0.z - (pz1.y - pz0.y)) * inv2e,
                (pz1.x - pz0.x - (px1.z - px0.z)) * inv2e,
                (px1.y - px0.y - (py1.x - py0.x)) * inv2e);
}

inline bool cpu_out_open(const float3 p, const int bmode, const int wmask)
{
  if (bmode == 0) {
    return p.x < 0.0f || p.x > 1.0f || p.y < 0.0f || p.y > 1.0f || p.z < 0.0f || p.z > 1.0f;
  }
  if (p.x < 0.0f && (wmask & 1) == 0) {
    return true;
  }
  if (p.x > 1.0f && (wmask & 2) == 0) {
    return true;
  }
  if (p.y < 0.0f && (wmask & 4) == 0) {
    return true;
  }
  if (p.y > 1.0f && (wmask & 8) == 0) {
    return true;
  }
  if (p.z < 0.0f && (wmask & 16) == 0) {
    return true;
  }
  if (p.z > 1.0f && (wmask & 32) == 0) {
    return true;
  }
  return false;
}

inline float cpu_sample_scalar(
    Span<float> data, const int3 res, const float3 p, const int bmode, const int wmask = 63)
{
  if (data.is_empty() || cpu_out_open(p, bmode, wmask)) {
    return 0.0f;
  }
  const float fx = math::clamp(p.x * float(res.x) - 0.5f, 0.0f, float(res.x - 1));
  const float fy = math::clamp(p.y * float(res.y) - 0.5f, 0.0f, float(res.y - 1));
  const float fz = math::clamp(p.z * float(res.z) - 0.5f, 0.0f, float(res.z - 1));
  const int x0 = int(std::floor(fx));
  const int y0 = int(std::floor(fy));
  const int z0 = int(std::floor(fz));
  const int x1 = std::min(x0 + 1, res.x - 1);
  const int y1 = std::min(y0 + 1, res.y - 1);
  const int z1 = std::min(z0 + 1, res.z - 1);
  const float tx = fx - float(x0);
  const float ty = fy - float(y0);
  const float tz = fz - float(z0);
  const auto at = [&](int x, int y, int z) { return data[vidx(x, y, z, res)]; };
  const float c00 = math::interpolate(at(x0, y0, z0), at(x1, y0, z0), tx);
  const float c10 = math::interpolate(at(x0, y1, z0), at(x1, y1, z0), tx);
  const float c01 = math::interpolate(at(x0, y0, z1), at(x1, y0, z1), tx);
  const float c11 = math::interpolate(at(x0, y1, z1), at(x1, y1, z1), tx);
  return math::interpolate(math::interpolate(c00, c10, ty), math::interpolate(c01, c11, ty), tz);
}

inline float3 cpu_clamp_domain_p(
    float3 p, const int bmode, const int wmask, const int gv, const int3 res)
{
  const float ground_face_y = (gv > 0) ? (float(gv) / float(std::max(res.y, 1))) : -1.0f;
  if (gv > 0 && p.y < ground_face_y) {
    p.y = ground_face_y;
  }
  if (bmode != 0) {
    if ((wmask & 1) != 0) {
      p.x = std::max(p.x, 0.0f);
    }
    if ((wmask & 2) != 0) {
      p.x = std::min(p.x, 1.0f);
    }
    if ((wmask & 4) != 0) {
      p.y = std::max(p.y, 0.0f);
    }
    if ((wmask & 8) != 0) {
      p.y = std::min(p.y, 1.0f);
    }
    if ((wmask & 16) != 0) {
      p.z = std::max(p.z, 0.0f);
    }
    if ((wmask & 32) != 0) {
      p.z = std::min(p.z, 1.0f);
    }
  }
  return p;
}

inline float cpu_sample_vel_comp(Span<float> data, const int3 res, const float3 p, const int comp)
{
  const float fx = math::clamp(p.x * float(res.x) - 0.5f, 0.0f, float(std::max(res.x - 1, 0)));
  const float fy = math::clamp(p.y * float(res.y) - 0.5f, 0.0f, float(std::max(res.y - 1, 0)));
  const float fz = math::clamp(p.z * float(res.z) - 0.5f, 0.0f, float(std::max(res.z - 1, 0)));
  const int x0 = int(std::floor(fx));
  const int y0 = int(std::floor(fy));
  const int z0 = int(std::floor(fz));
  const int x1 = std::min(x0 + 1, std::max(res.x - 1, 0));
  const int y1 = std::min(y0 + 1, std::max(res.y - 1, 0));
  const int z1 = std::min(z0 + 1, std::max(res.z - 1, 0));
  const float tx = fx - float(x0);
  const float ty = fy - float(y0);
  const float tz = fz - float(z0);
  const auto at = [&](int x, int y, int z) -> float {
    return data[vidx(x, y, z, res) * 4 + comp];
  };
  const float c00 = math::interpolate(at(x0, y0, z0), at(x1, y0, z0), tx);
  const float c10 = math::interpolate(at(x0, y1, z0), at(x1, y1, z0), tx);
  const float c01 = math::interpolate(at(x0, y0, z1), at(x1, y0, z1), tx);
  const float c11 = math::interpolate(at(x0, y1, z1), at(x1, y1, z1), tx);
  return math::interpolate(math::interpolate(c00, c10, ty), math::interpolate(c01, c11, ty), tz);
}

inline float3 cpu_sample_vel(Span<float> data,
                             const int3 res,
                             const float3 p_in,
                             const int bmode,
                             const int wmask = 63,
                             const int gv = 0)
{
  if (data.is_empty()) {
    return float3(0.0f);
  }
  const float3 inv_sz(1.0f / float(std::max(res.x, 1)),
                      1.0f / float(std::max(res.y, 1)),
                      1.0f / float(std::max(res.z, 1)));
  float3 p = cpu_clamp_domain_p(p_in, bmode, wmask, gv, res);
  const float3 half_v = 0.5f * inv_sz;
  const float ground_center_y = (gv > 0) ? ((float(gv) + 0.5f) * inv_sz.y) : -1.0f;
  float3 px(math::clamp(p.x + half_v.x, half_v.x, 1.0f - half_v.x),
            math::clamp(p.y, half_v.y, 1.0f - half_v.y),
            math::clamp(p.z, half_v.z, 1.0f - half_v.z));
  float3 py(math::clamp(p.x, half_v.x, 1.0f - half_v.x),
            math::clamp(p.y + half_v.y, half_v.y, 1.0f - half_v.y),
            math::clamp(p.z, half_v.z, 1.0f - half_v.z));
  float3 pz(math::clamp(p.x, half_v.x, 1.0f - half_v.x),
            math::clamp(p.y, half_v.y, 1.0f - half_v.y),
            math::clamp(p.z + half_v.z, half_v.z, 1.0f - half_v.z));
  if (gv > 0) {
    px.y = std::max(px.y, ground_center_y);
    pz.y = std::max(pz.y, ground_center_y);
  }
  return float3(cpu_sample_vel_comp(data, res, px, 0),
                cpu_sample_vel_comp(data, res, py, 1),
                cpu_sample_vel_comp(data, res, pz, 2));
}

inline float3 cpu_blackbody(float t)
{
  float k = std::max(t, 0.0f);
  if (k > 3.5f) {
    k = 3.5f + std::log(1.0f + (k - 3.5f)) * 1.15f;
  }
  const float3 c0(0.0f, 0.0f, 0.0f);
  const float3 c1(1.10f, 0.05f, 0.0f);
  const float3 c2(5.40f, 0.88f, 0.0f);
  const float3 c3(17.50f, 9.80f, 0.015f);
  const float3 c4(54.00f, 44.50f, 3.60f);
  const float3 c5(155.00f, 146.00f, 76.00f);
  if (k < 0.45f) {
    return math::interpolate(c0, c1, k / 0.45f);
  }
  if (k < 1.10f) {
    return math::interpolate(c1, c2, (k - 0.45f) / 0.65f);
  }
  if (k < 2.00f) {
    return math::interpolate(c2, c3, (k - 1.10f) / 0.90f);
  }
  if (k < 3.20f) {
    return math::interpolate(c3, c4, (k - 2.00f) / 1.20f);
  }
  return math::interpolate(c4, c5, math::clamp((k - 3.20f) / 2.20f, 0.0f, 1.0f));
}

/* --------------------------------------------------------------------
 * Dynamic Tight-AABB Sparse Active Bounds Helpers
 * -------------------------------------------------------------------- */

static void snap_bounds(const int virtual_res,
                        const int3 raw_min,
                        const int3 raw_max,
                        int3 &r_origin,
                        int3 &r_res)
{
  const int vres = std::max(virtual_res, 16);
  if (vres <= 48) {
    r_origin = int3(0, 0, 0);
    r_res = int3(vres, vres, vres);
    return;
  }
  const int snap = 16;
  const int min_dim = std::min(32, vres);
  for (int a = 0; a < 3; a++) {
    int lo = std::clamp(raw_min[a], 0, vres);
    int hi = std::clamp(raw_max[a], 0, vres);
    if (hi <= lo) {
      lo = std::clamp(vres / 2 - min_dim / 2, 0, vres - min_dim);
      hi = lo + min_dim;
    }
    lo = (lo / snap) * snap;
    hi = std::min(((hi + snap - 1) / snap) * snap, vres);
    if (hi - lo < min_dim) {
      const int need = min_dim - (hi - lo);
      const int add_hi = std::min(need, vres - hi);
      hi += add_hi;
      const int add_lo = std::min(need - add_hi, lo);
      lo -= add_lo;
      lo = (lo / snap) * snap;
      hi = std::min(((hi + snap - 1) / snap) * snap, vres);
    }
    r_origin[a] = lo;
    r_res[a] = std::max(hi - lo, 16);
  }
}

static VolMut resize_volume_3d(Context &context,
                               const PyroVolumeData &src,
                               const int3 new_origin,
                               const int3 new_res)
{
  VolMut dst(new PyroVolumeData(src.virtual_res, new_origin, new_res));
  dst->ground_collision = src.ground_collision;
  dst->ground_height = src.ground_height;
  dst->boundary_mode = src.boundary_mode;
  dst->in_sim_zone = src.in_sim_zone;
  dst->half_velocity = src.half_velocity;
  dst->pending_combustion = src.pending_combustion;

  if (src.is_empty()) {
    return dst;
  }
  if (src.grid_origin == new_origin && src.res == new_res) {
    dst->density = src.density;
    dst->temperature = src.temperature;
    dst->fuel = src.fuel;
    dst->flame = src.flame;
    dst->velocity = src.velocity;
    dst->divergence = src.divergence;
    return dst;
  }

  const int3 delta = new_origin - src.grid_origin;
  const gpu::TextureFormat vel_fmt = vel_fmt_for_grid(new_res, src.half_velocity);

  if (context.use_gpu()) {
    gpu::Shader *cp_s = context.get_shader("compositor_pyro3d_resize_copy_scalar");
    gpu::Shader *cp_v = get_vel_shader(context, "compositor_pyro3d_resize_copy_vec4", vel_fmt);
    if (cp_s && cp_v) {
      auto copy_scalar = [&](const PyroField3DPtr &f) -> PyroField3DPtr {
        if (!f || f->res != src.res) {
          return nullptr;
        }
        gpu::Texture *src_tex = f->ensure_gpu();
        if (!src_tex) {
          return nullptr;
        }
        FieldMut out_f(new_gpu_field_raw(new_res, gpu::TextureFormat::SFLOAT_16, false));
        if (!out_f->gpu_tex) {
          return nullptr;
        }
        GPU_shader_bind(cp_s);
        GPU_shader_uniform_1i(cp_s, "delta_x", delta.x);
        GPU_shader_uniform_1i(cp_s, "delta_y", delta.y);
        GPU_shader_uniform_1i(cp_s, "delta_z", delta.z);
        bind_tex(cp_s, "src_tx", src_tex);
        bind_img(cp_s, "dst_img", out_f->gpu_tex);
        dispatch3d(cp_s, new_res);
        return std::move(out_f);
      };
      auto copy_vec4 = [&](const PyroField3DPtr &f) -> PyroField3DPtr {
        if (!f || f->res != src.res) {
          return nullptr;
        }
        gpu::Texture *src_tex = f->ensure_gpu();
        if (!src_tex) {
          return nullptr;
        }
        FieldMut out_f(new_gpu_field_raw(new_res, vel_fmt, false));
        if (!out_f->gpu_tex) {
          return nullptr;
        }
        GPU_shader_bind(cp_v);
        GPU_shader_uniform_1i(cp_v, "delta_x", delta.x);
        GPU_shader_uniform_1i(cp_v, "delta_y", delta.y);
        GPU_shader_uniform_1i(cp_v, "delta_z", delta.z);
        bind_tex(cp_v, "src_tx", src_tex);
        bind_img(cp_v, "dst_img", out_f->gpu_tex);
        dispatch3d(cp_v, new_res);
        return std::move(out_f);
      };

      dst->density = copy_scalar(src.density);
      dst->temperature = copy_scalar(src.temperature);
      dst->fuel = copy_scalar(src.fuel);
      dst->flame = copy_scalar(src.flame);
      dst->divergence = copy_scalar(src.divergence);
      dst->velocity = copy_vec4(src.velocity);
      return dst;
    }
  }

  /* CPU fallback lossless integer voxel copy */
  auto copy_cpu = [&](const PyroField3DPtr &f, const int channels) -> PyroField3DPtr {
    if (!f || f->res != src.res) {
      return nullptr;
    }
    const Span<float> s_data = f->ensure_cpu();
    if (s_data.is_empty()) {
      return nullptr;
    }
    FieldMut out_f(new_cpu_field_raw(new_res, channels, true));
    const int3 overlap_min = math::max(int3(0), -delta);
    const int3 overlap_max = math::min(new_res, src.res - delta);
    if (overlap_min.x < overlap_max.x && overlap_min.y < overlap_max.y &&
        overlap_min.z < overlap_max.z)
    {
      threading::parallel_for(IndexRange(overlap_min.z, overlap_max.z - overlap_min.z),
                              1,
                              [&](const IndexRange zr) {
                                for (const int z : zr) {
                                  const int sz = z + delta.z;
                                  for (int y = overlap_min.y; y < overlap_max.y; y++) {
                                    const int sy = y + delta.y;
                                    const size_t dst_row = vidx(overlap_min.x, y, z, new_res) *
                                                           channels;
                                    const size_t src_row =
                                        vidx(overlap_min.x + delta.x, sy, sz, src.res) * channels;
                                    const size_t len = size_t(overlap_max.x - overlap_min.x) *
                                                       channels;
                                    std::memcpy(&out_f->cpu_data[dst_row],
                                                &s_data[src_row],
                                                len * sizeof(float));
                                  }
                                }
                              });
    }
    return std::move(out_f);
  };

  dst->density = copy_cpu(src.density, 1);
  dst->temperature = copy_cpu(src.temperature, 1);
  dst->fuel = copy_cpu(src.fuel, 1);
  dst->flame = copy_cpu(src.flame, 1);
  dst->divergence = copy_cpu(src.divergence, 1);
  dst->velocity = copy_cpu(src.velocity, 4);
  return dst;
}

static void adapt_active_bounds_3d(Context &context, VolMut &cur, const float dt)
{
  if (cur->is_empty() || cur->virtual_res <= 48) {
    return;
  }

  const int vres = cur->virtual_res;
  const int3 res = cur->res;
  int3 local_min(res);
  int3 local_max(0);
  float max_speed = 0.0f;
  uint32_t active_count = 0;

  if (context.use_gpu()) {
    gpu::Shader *br_sh = context.get_shader("compositor_pyro3d_bounds_reduce");
    Pyro3DRuntimeCache &rc = runtime_cache();
    const int write_slot = rc.bounds_write_idx & 1;
    const int read_slot = write_slot ^ 1;
    gpu::StorageBuf *write_ssbo = get_bounds_ssbo(write_slot);
    if (br_sh && write_ssbo) {
      /* Allow 1-frame-lagged async bounds readback even when divergence is present
       * (emitter bounds are already expanded conservatively on CPU in emit_3d).
       * A seek, resize, or previously empty box still forces synchronous readback. */
      static const bool force_sync = std::getenv("GTE_PYRO3D_SYNC_BOUNDS") != nullptr;
      const int frame = context.get_frame_number();
      const bool have_prev = !force_sync && rc.bounds_pending &&
                             rc.bounds_ssbo[read_slot] != nullptr && rc.bounds_frame == frame - 1 &&
                             rc.bounds_pending_res == res && rc.bounds_pending_vres == vres &&
                             rc.bounds_pending_origin == cur->grid_origin;

      /* Dispatch current frame's reduction into write_ssbo and queue async host sync. */
      const uint32_t init[8] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0u, 0u, 0u, 0u};
      GPU_storagebuf_update(write_ssbo, init);
      GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

      PyroBrickDispatch &b = rc.bricks;
      const int3 dims = (res + 3) / 4;
      b.ready = b.collect && b.reserve_seeds(dims.x * dims.y * dims.z);
      b.old_origin = cur->grid_origin;
      b.old_res = res;
      gpu::StorageBuf *seeds = b.ready ? b.seeds : b.dense_buffer();
      const bool reuse = b.ready && cur->lighting_brick_id != 0 &&
                         cur->lighting_brick_id == b.lighting_id &&
                         (res.x % 8 == 0 && res.y % 8 == 0 && res.z % 8 == 0);
      if (reuse) {
        GPU_storagebuf_clear_to_zero(seeds);
        GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_BUFFER_UPDATE);
      }
      GPU_shader_bind(br_sh);
      gpu::StorageBuf *prev_list = reuse ? b.list : b.dense_buffer();
      GPU_storagebuf_bind(prev_list, GPU_shader_get_ssbo_binding(br_sh, "pyro_blocks"));
      GPU_shader_uniform_1i(br_sh, "write_seeds", int(b.ready));
      GPU_storagebuf_bind(seeds, GPU_shader_get_ssbo_binding(br_sh, "brick_seed"));
      bind_tex(br_sh, "density_tx", tex_or_zero(cur->density, res, gpu::TextureFormat::SFLOAT_16));
      bind_tex(br_sh,
               "temperature_tx",
               tex_or_zero(cur->temperature, res, gpu::TextureFormat::SFLOAT_16));
      bind_tex(br_sh, "fuel_tx", tex_or_zero(cur->fuel, res, gpu::TextureFormat::SFLOAT_16));
      bind_tex(br_sh, "flame_tx", tex_or_zero(cur->flame, res, gpu::TextureFormat::SFLOAT_16));
      bind_tex(br_sh,
               "velocity_tx",
               tex_or_zero(cur->velocity, res, vel_fmt_for_grid(res, cur->half_velocity)));
      bind_tex(br_sh, "div_tx", tex_or_zero(cur->divergence, res, gpu::TextureFormat::SFLOAT_16));
      GPU_storagebuf_bind(write_ssbo, GPU_shader_get_ssbo_binding(br_sh, "bounds_buf"));
      if (reuse) {
        GPU_compute_dispatch_indirect(br_sh, b.reduce);
      }
      else {
        GPU_compute_dispatch(br_sh, uint(dims.x), uint(dims.y), uint(dims.z));
      }
      GPU_storagebuf_unbind(prev_list);
      GPU_storagebuf_unbind(seeds);
      GPU_storagebuf_unbind(write_ssbo);
      GPU_texture_unbind_all();
      GPU_shader_unbind();
      GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_BUFFER_UPDATE);
      GPU_storagebuf_sync_to_host(write_ssbo);

      /* Vulkan retains a pending staging copy until read(). Consume it even
       * if the grid changed, or its stale bounds will survive slot reuse. A
       * synchronous first read is already on the host, so never read it twice. */
      uint32_t out_buf[8] = {};
      if (rc.bounds_pending && !rc.bounds_on_host && rc.bounds_ssbo[read_slot]) {
        GPU_storagebuf_read(rc.bounds_ssbo[read_slot], rc.bounds_host);
      }
      const bool can_use_prev = have_prev && rc.bounds_host[7] > 0u;
      if (can_use_prev) {
        std::memcpy(out_buf, rc.bounds_host, sizeof(out_buf));
      }
      else {
        GPU_storagebuf_read(write_ssbo, out_buf);
        std::memcpy(rc.bounds_host, out_buf, sizeof(out_buf));
      }
      rc.bounds_on_host = !can_use_prev;
      rc.bounds_frame = frame;
      rc.bounds_write_idx = read_slot;
      rc.bounds_pending = true;
      rc.bounds_pending_res = res;
      rc.bounds_pending_origin = cur->grid_origin;
      rc.bounds_pending_vres = vres;

      active_count = out_buf[7];
      if (active_count > 0u) {
        local_min = int3(int(out_buf[0]), int(out_buf[1]), int(out_buf[2]));
        local_max = int3(int(out_buf[3]) + 1, int(out_buf[4]) + 1, int(out_buf[5]) + 1);
        std::memcpy(&max_speed, &out_buf[6], sizeof(float));
        if (!std::isfinite(max_speed) || max_speed < 0.0f) {
          max_speed = 0.0f;
        }
        /* Conservative 1-frame extra CFL margin when using 1-frame-lagged async readback. */
        if (can_use_prev) {
          max_speed *= 1.5f;
        }
      }
    }
    else {
      return;
    }
  }
  else {
    const Span<float> d_in = cur->density ? cur->density->ensure_cpu() : Span<float>();
    const Span<float> t_in = cur->temperature ? cur->temperature->ensure_cpu() : Span<float>();
    const Span<float> f_in = cur->fuel ? cur->fuel->ensure_cpu() : Span<float>();
    const Span<float> fl_in = cur->flame ? cur->flame->ensure_cpu() : Span<float>();
    const Span<float> div_in = cur->divergence ? cur->divergence->ensure_cpu() : Span<float>();
    const Span<float> v_in = cur->velocity ? cur->velocity->ensure_cpu() : Span<float>();
    for (int z = 0; z < res.z; z++) {
      for (int y = 0; y < res.y; y++) {
        for (int x = 0; x < res.x; x++) {
          const size_t i = vidx(x, y, z, res);
          const float d = d_in.is_empty() ? 0.0f : d_in[i];
          const float t = t_in.is_empty() ? 0.0f : t_in[i];
          const float f = f_in.is_empty() ? 0.0f : f_in[i];
          const float fl = fl_in.is_empty() ? 0.0f : fl_in[i];
          const float dv = div_in.is_empty() ? 0.0f : div_in[i];
          if (d > 6.0e-4f || t > 0.04f || f > 4.0e-4f || fl > 4.0e-4f || std::abs(dv) > 4.0e-3f)
          {
            active_count++;
            local_min = math::min(local_min, int3(x, y, z));
            local_max = math::max(local_max, int3(x + 1, y + 1, z + 1));
            if (!v_in.is_empty()) {
              const float3 v(v_in[i * 4], v_in[i * 4 + 1], v_in[i * 4 + 2]);
              const float spd = math::length(v);
              if (std::isfinite(spd)) {
                max_speed = std::max(max_speed, spd);
              }
            }
          }
        }
      }
    }
  }

  if (active_count == 0u) {
    cur->res = int3(0, 0, 0);
    cur->grid_origin = int3(0, 0, 0);
    cur->density.reset();
    cur->temperature.reset();
    cur->fuel.reset();
    cur->flame.reset();
    cur->velocity.reset();
    cur->divergence.reset();
    if (context.use_gpu()) {
      evict_unused_resolutions(int3(0));
    }
    return;
  }

  const int cfl_vox = int(std::ceil(max_speed * std::max(dt, 0.0f) * float(vres)));
  const int max_pad = (vres >= 384) ? 20 : 28;
  const int pad = std::clamp(cfl_vox + 8, 8, max_pad);
  const int danger_dist = std::clamp(std::max(5, cfl_vox + 4), 5, 20);

  bool need_expand = false;
  for (int a = 0; a < 3; a++) {
    if (cur->grid_origin[a] > 0 && local_min[a] < danger_dist) {
      need_expand = true;
    }
    if (cur->grid_origin[a] + res[a] < vres && (res[a] - local_max[a]) < danger_dist) {
      need_expand = true;
    }
  }

  const int3 g_min = cur->grid_origin + local_min;
  const int3 g_max = cur->grid_origin + local_max;
  int3 tgt_origin(0);
  int3 tgt_res(vres);
  snap_bounds(vres, g_min - int3(pad), g_max + int3(pad), tgt_origin, tgt_res);

  if (std::getenv("GTE_PYRO3D_LOG_BOUNDS") != nullptr) {
    std::fprintf(stderr,
                 "[Pyro3D ADAPT] cur=(%d,%d,%d)+(%d,%d,%d) lmin=(%d,%d,%d) lmax=(%d,%d,%d) "
                 "max_spd=%.3f cfl=%d pad=%d danger=%d expand=%d -> tgt=(%d,%d,%d)+(%d,%d,%d)\n",
                 cur->grid_origin.x,
                 cur->grid_origin.y,
                 cur->grid_origin.z,
                 res.x,
                 res.y,
                 res.z,
                 local_min.x,
                 local_min.y,
                 local_min.z,
                 local_max.x,
                 local_max.y,
                 local_max.z,
                 max_speed,
                 cfl_vox,
                 pad,
                 danger_dist,
                 int(need_expand),
                 tgt_origin.x,
                 tgt_origin.y,
                 tgt_origin.z,
                 tgt_res.x,
                 tgt_res.y,
                 tgt_res.z);
  }

  const int64_t cur_vox = int64_t(res.x) * res.y * res.z;
  const int64_t tgt_vox = int64_t(tgt_res.x) * tgt_res.y * tgt_res.z;
  const bool need_shrink = (!need_expand) && (cur_vox > 64LL * 64LL * 64LL) &&
                           (tgt_vox * 100LL < cur_vox * 65LL);

  if ((need_expand || need_shrink) && (tgt_origin != cur->grid_origin || tgt_res != res)) {
    if (context.use_gpu() && (cur_vox >= 24000000LL || tgt_vox >= 24000000LL)) {
      drop_mg_pyramids();
      drop_light_scratches();
      drain_idle_tex3d_pool();
      GPU_flush();
      GPU_render_step(true);
      GPU_flush();
    }
    cur = resize_volume_3d(context, cur.ref(), tgt_origin, tgt_res);
    if (context.use_gpu()) {
      evict_unused_resolutions(cur->res);
    }
  }
}

}  // namespace

/* --------------------------------------------------------------------
 * Emit 3D
 * -------------------------------------------------------------------- */

static PyroVolumeDataPtr queue_op(const PyroVolumeData &src, const brickfx::Command &op)
{
  VolMut out = clone_vol_mut(src);
  out->brick_frame = src.brick_frame ? std::make_shared<BrickFrame>(*src.brick_frame) :
                                        std::make_shared<BrickFrame>();
  out->brick_frame->api = brick_backend();
  out->brick_frame->commands.push_back(op);
  out->res = int3(src.virtual_res);
  out->grid_origin = int3(0);
  return std::move(out);
}

PyroVolumeDataPtr queue_burst(Context &ctx, const PyroVolumeData *src, const float *args)
{
  if (!src || !ctx.use_gpu() || !src->in_sim_zone || !src->half_velocity ||
      src->is_hold_passthrough || (!src->brick_frame && !src->is_empty()) ||
      use_shared_sparse_pyro() || !brick_backend()) {
    return nullptr;
  }
  brickfx::Command op{brickfx::BURST, {}};
  std::copy_n(args, 32, op.p);
  return queue_op(*src, op);
}

static void draw_pool(const PyroVolumeData &vol, const Domain &domain,
                      brickfx::Camera &cam, Result *color, Result *alpha, Result *emission)
{
  cam.w = domain.data_size.x;
  cam.h = domain.data_size.y;
  auto &frame = *vol.brick_frame;
#ifdef GTE_PYRO_VK
  if (frame.state && !cam.slice && color && color->should_compute() &&
      (!alpha || !alpha->should_compute()) && (!emission || !emission->should_compute()) &&
      GPU_backend_get_type() == GPU_BACKEND_VULKAN && !std::getenv("GTE_POOL_STAGING") &&
      gte_vk_export(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr)) {
    std::lock_guard<std::mutex> guard(frame.cache->lock);
    auto &slot = frame.cache->entry;
    const auto format = color->get_gpu_texture_format();
    if (format == gpu::TextureFormat::SFLOAT_16_16_16_16 ||
        format == gpu::TextureFormat::SFLOAT_32_32_32_32) {
      if (!slot || !slot->is_mutable() || !slot->data.image ||
          GPU_texture_format(slot->data.texture) != format ||
          GPU_texture_width(slot->data.texture) != cam.w ||
          GPU_texture_height(slot->data.texture) != cam.h) {
        slot = ImplicitSharingPtr<ImplicitSharedValue<SharedFrameImage>>(
            new ImplicitSharedValue<SharedFrameImage>(frame.api, domain.data_size, format));
      }
      if (slot && slot->data.render(frame.state.get(), cam)) {
        color->share_data(slot->data.texture, slot);
        pyro_barrier();
        return;
      }
      slot = nullptr;
    }
  }
#endif
  if (std::getenv("GTE_POOL_LOG")) {
    std::fprintf(stderr, "[Interop] staged backend=%s slice=%d\n", GPU_backend_get_name(), cam.slice);
  }
  const size_t pixels = size_t(cam.w) * cam.h;
  thread_local std::vector<float> staging;
  Result *outputs[] = {color, alpha, emission};
  float *data[3] = {};
  size_t count = 0;
  for (int j=0; j<3; j++) {
    if (outputs[j] && outputs[j]->should_compute()) {
      count += pixels * (j == 1 || cam.slice ? 1 : 4);
    }
  }
  staging.resize(count);
  count = 0;
  for (int j=0; j<3; j++) {
    if (outputs[j] && outputs[j]->should_compute()) {
      data[j] = staging.data()+count;
      count += pixels * (j == 1 || cam.slice ? 1 : 4);
    }
  }
  if (!frame.state || !frame.api->draw(frame.state.get(), &cam, data[0], data[1], data[2], nullptr, 0)) {
    std::fill(staging.begin(), staging.end(), 0.0f);
  }
  for (int j=0; j<3; j++) {
    if (data[j]) {
      outputs[j]->allocate_texture(domain, true);
      GPU_texture_update(*outputs[j], GPU_DATA_FLOAT, data[j]);
    }
  }
  pyro_barrier();
}

PyroVolumeDataPtr emit_3d(Context &context,
                          const PyroVolumeData *in_vol,
                          const int3 default_res,
                          const int shape,
                          const float3 center,
                          const float3 radius,
                          const int mode,
                          const float amount,
                          const float dens_scale,
                          const float temp_scale,
                          const float fuel_scale,
                          const float div_scale,
                          const float radial_burst,
                          const float3 src_vel,
                          const float vel_noise,
                          const float noise_scale,
                          const float noise_amp,
                          const float noise_seed,
                          const float4 trail,
                          const Span<BurstJet> jets)
{
  if (in_vol && in_vol->brick_frame && !in_vol->is_hold_passthrough) {
    return queue_op(*in_vol, {brickfx::EMIT, {center.x,center.y,center.z,radius.x,radius.y,radius.z,
        float(shape),float(mode),amount,dens_scale,temp_scale,fuel_scale,div_scale,radial_burst,
        src_vel.x,src_vel.y,src_vel.z,vel_noise,noise_scale,noise_amp,noise_seed,trail.x,trail.y,trail.z,trail.w}});
  }
  if (in_vol != nullptr && in_vol->is_hold_passthrough) {
    return clone_vol_mut(*in_vol);
  }
  const int vres = (in_vol != nullptr && std::max(in_vol->sim_virtual_res, in_vol->virtual_res) >= 16) ?
                       std::max(in_vol->sim_virtual_res, in_vol->virtual_res) :
                       std::max({default_res.x, default_res.y, default_res.z, 16});

  /* Preserve the individual operation on the CPU. The GPU combines the
   * complete fan into a single pass and performs a single box update. */
  if (!jets.is_empty() && (!context.use_gpu() || use_shared_sparse_pyro() ||
                           !get_vel_shader(context, "compositor_pyro3d_emit", gpu::TextureFormat::SFLOAT_16_16_16_16))) {
    PyroVolumeDataPtr result;
    for (const BurstJet &j : jets) {
      result = emit_3d(context, result ? result.get() : in_vol, default_res, int(j.tip_shape.w),
                       j.tip_shape.xyz(), j.radius_mode.xyz(), int(j.radius_mode.w), 1.0f,
                       j.fields.x, j.fields.y, j.fields.z, j.fields.w, j.velocity.w,
                       j.velocity.xyz(), j.noise.w, j.noise.x, j.noise.y, j.noise.z, j.root_scale);
    }
    return result;
  }

  if (use_shared_sparse_pyro()) {
    VolMut out = (in_vol != nullptr) ?
                     clone_vol_mut(*in_vol) :
                     clone_vol_mut(*create_volume(int3(vres, vres, vres)));
    out->sim_virtual_res = vres;
    out->virtual_res = vres;
    if (amount <= 1e-6f && (mode == 0 || mode == 3)) {
      return std::move(out);
    }
    const geometry::PyroCompactVolumeDesc desc = make_gte_sparse_desc(out.ref(), vres);
    geometry::PyroCompactFieldsHost seed;
    const uint64_t skey = (in_vol != nullptr) ?
                              resolve_mutable_sparse_key(*in_vol, seed, context.use_gpu()) :
                              alloc_standalone_sparse_key();
    const bool simzone = is_simzone_sparse_key(skey);
    out->sparse_session_key = skey;
    out->sparse_read_only = !simzone;
    geometry::PyroGteOpParams gp{};
    gp.dt = 1.0f;
    gp.emit_shape = (shape == 1) ? 1 : 0;
    gp.emit_mode = mode;
    gp.emit_center = center;
    gp.emit_radius = float3(
        std::max(radius.x, 1e-4f), std::max(radius.y, 1e-4f), std::max(radius.z, 1e-4f));
    gp.emit_density = amount * dens_scale;
    gp.emit_temp = amount * temp_scale;
    gp.emit_fuel = amount * fuel_scale;
    gp.emit_vel = src_vel * amount;
    gp.emit_radial_vel = radial_burst * amount;
    gp.emit_noise_amp = noise_amp;
    gp.emit_noise_freq = noise_scale;
    gp.emit_noise_seed = noise_seed;
    gp.emit_falloff = 0.35f;

    geometry::PyroCompactFieldsHost cmp;
    geometry::PyroSolverStats st{};
    const bool do_export = !simzone;
    if (geometry::pyro_gte_execute_op(
            skey,
            geometry::PyroGteOpType::Emit,
            gp,
            desc,
            (seed.active_res.x > 0) ? &seed : nullptr,
            do_export ? &cmp : nullptr,
            do_export,
            !simzone,
            context.use_gpu(),
            &st))
    {
      if (do_export) {
        apply_compact_fields_to_vol(vres, cmp, out.ptr);
      }
      else {
        out->sparse_display_dirty = true;
        if (st.active_tiles > 0) {
          out->res = int3(vres, vres, vres);
        }
      }
      return std::move(out);
    }
  }

  if (amount <= 1e-6f && (mode == 0 || mode == 3)) {
    if (in_vol != nullptr) {
      return clone_vol_mut(*in_vol);
    }
    return create_volume(int3(vres, vres, vres));
  }

  const float3 rad(
      std::max(radius.x, 1e-4f), std::max(radius.y, 1e-4f), std::max(radius.z, 1e-4f));
  const float extent = 1.0f + std::abs(noise_amp) + 0.24f;
  const int pad = (vres <= 48) ? vres : 16;
  /* Include the entire swept cone, even if its base lies outside the current
   * adaptive box. Both endpoints are expressed in world-domain coordinates. */
  const float3 base = (shape == 4) ? float3(trail.x, trail.y, trail.z) : center;
  const float3 tail_rad = (shape == 4) ? rad * trail.w : rad;
  float3 lower = math::min(center - rad * extent, base - tail_rad * extent);
  float3 upper = math::max(center + rad * extent, base + tail_rad * extent);
  for (const BurstJet &j : jets) {
    const float3 tip = j.tip_shape.xyz();
    const float3 root = j.tip_shape.w == 4.0f ? j.root_scale.xyz() : tip;
    const float3 ext = j.radius_mode.xyz() * (1.24f + std::abs(j.noise.y));
    lower = math::min(lower, math::min(tip, root) - ext);
    upper = math::max(upper, math::max(tip, root) + ext);
  }
  const int3 safe_min(
      std::clamp(int(std::floor(lower.x * vres)) - 2, 0, vres),
      std::clamp(int(std::floor(lower.y * vres)) - 2, 0, vres),
      std::clamp(int(std::floor(lower.z * vres)) - 2, 0, vres));
  const int3 safe_max(
      std::clamp(int(std::ceil(upper.x * vres)) + 2, 0, vres),
      std::clamp(int(std::ceil(upper.y * vres)) + 2, 0, vres),
      std::clamp(int(std::ceil(upper.z * vres)) + 2, 0, vres));
  const int3 emit_min(
      std::clamp(int(std::floor(lower.x * vres)) - pad, 0, vres),
      std::clamp(int(std::floor(lower.y * vres)) - pad, 0, vres),
      std::clamp(int(std::floor(lower.z * vres)) - pad, 0, vres));
  const int3 emit_max(
      std::clamp(int(std::ceil(upper.x * vres)) + pad, 0, vres),
      std::clamp(int(std::ceil(upper.y * vres)) + pad, 0, vres),
      std::clamp(int(std::ceil(upper.z * vres)) + pad, 0, vres));

  VolMut out;
  if (in_vol == nullptr || in_vol->is_empty()) {
    int3 tgt_origin(0);
    int3 tgt_res(vres);
    snap_bounds(vres, emit_min, emit_max, tgt_origin, tgt_res);
    PyroVolumeData *v = new PyroVolumeData(vres, tgt_origin, tgt_res);
    if (in_vol != nullptr) {
      v->ground_collision = in_vol->ground_collision;
      v->ground_height = in_vol->ground_height;
      v->boundary_mode = in_vol->boundary_mode;
      v->half_velocity = in_vol->half_velocity;
    }
    out = VolMut(v);
  }
  else {
    const int3 cur_min = in_vol->grid_origin;
    const int3 cur_max = in_vol->grid_origin + in_vol->res;
    const bool outside = (safe_min.x < cur_min.x || safe_min.y < cur_min.y || safe_min.z < cur_min.z ||
                          safe_max.x > cur_max.x || safe_max.y > cur_max.y || safe_max.z > cur_max.z);
    if (outside) {
      int3 tgt_origin(0);
      int3 tgt_res(vres);
      snap_bounds(vres, math::min(cur_min, emit_min), math::max(cur_max, emit_max), tgt_origin, tgt_res);
      out = resize_volume_3d(context, *in_vol, tgt_origin, tgt_res);
      if (context.use_gpu()) {
        evict_unused_resolutions(out->res);
      }
    }
    else {
      out = clone_vol_mut(*in_vol);
    }
  }

  out->lighting_brick_id = 0;
  const PyroVolumeData &src = out.ref();
  const int3 res = src.res;
  const float4 oiv = src.origin_inv_vres();
  const gpu::TextureFormat vel_fmt = vel_fmt_for_grid(res, src.half_velocity);

  if (context.use_gpu()) {
    if (gpu::Shader *sh = get_vel_shader(context, "compositor_pyro3d_emit", vel_fmt)) {
      PerfScoped _p(&g_perf_stats.emit_forces_ms);
      FieldMut d_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
      FieldMut t_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
      FieldMut f_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
      FieldMut v_out(new_gpu_field_raw(res, vel_fmt, false));
      FieldMut div_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
      if (d_out->gpu_tex && t_out->gpu_tex && f_out->gpu_tex && v_out->gpu_tex && div_out->gpu_tex)
      {
        GPU_shader_bind(sh);
        const float cs[4] = {center.x, center.y, center.z, float(shape)};
        const float rm[4] = {rad.x, rad.y, rad.z, float(mode)};
        const float sc[4] = {
            amount * dens_scale, amount * temp_scale, amount * fuel_scale, amount * div_scale};
        const float vs[4] = {
            amount * src_vel.x, amount * src_vel.y, amount * src_vel.z, amount * radial_burst};
        const float np[4] = {noise_scale, noise_amp, noise_seed, amount * vel_noise};
        const float oiv_a[4] = {oiv.x, oiv.y, oiv.z, oiv.w};
        GPU_shader_uniform_4fv(sh, "center_shape", cs);
        GPU_shader_uniform_4fv(sh, "radius_mode", rm);
        GPU_shader_uniform_4fv(sh, "trail_start_scale", trail);
        GPU_shader_uniform_4fv(sh, "scale_d_t_f_div", sc);
        GPU_shader_uniform_4fv(sh, "vel_src_burst", vs);
        GPU_shader_uniform_4fv(sh, "noise_params", np);
        GPU_shader_uniform_4fv(sh, "origin_inv_vres", oiv_a);

        bind_tex(sh, "density_tx", tex_or_zero(src.density, res, gpu::TextureFormat::SFLOAT_16));
        bind_tex(
            sh, "temperature_tx", tex_or_zero(src.temperature, res, gpu::TextureFormat::SFLOAT_16));
        bind_tex(sh, "fuel_tx", tex_or_zero(src.fuel, res, gpu::TextureFormat::SFLOAT_16));
        bind_tex(
            sh, "velocity_tx", tex_or_zero(src.velocity, res, vel_fmt));
        bind_tex(sh, "div_tx", tex_or_zero(src.divergence, res, gpu::TextureFormat::SFLOAT_16));

        bind_img(sh, "density_img", d_out->gpu_tex);
        bind_img(sh, "temperature_img", t_out->gpu_tex);
        bind_img(sh, "fuel_img", f_out->gpu_tex);
        bind_img(sh, "velocity_img", v_out->gpu_tex);
        bind_img(sh, "div_img", div_out->gpu_tex);

        static_assert(sizeof(BurstJet) == sizeof(float4) * 6);
        /* Parameterize each point by its jet and a stable fraction of that jet's
         * travel. Changes in width and tip animate a deterministic cloud without a
         * persistent particle cache. Only overlapping 8^3 tiles receive point IDs.
         * Layout in float4 units: jets, ranges, point records, packed indices. */
        std::vector<float4> source_data;
        if (!jets.is_empty()) {
          const int3 tiles = (res + int3(7)) / 8;
          const int first = int(jets.size()) * 6;
          const int blocks = tiles.x * tiles.y * tiles.z;
          source_data.resize(first + blocks, float4(0));
          std::memcpy(source_data.data(), jets.data(), jets.size_in_bytes());
          struct Hit { int tile, point; };
          std::vector<Hit> hits;
          for (const BurstJet &j : jets) {
            if (j.tip_shape.w != 4.0f) {
              continue;
            }
            uint32_t rng = uint32_t(j.noise.z) ^ 0x48fe12d7u;
            auto rand_unit = [&]() {
              rng = 1664525u * rng + 1013904223u;
              return float(rng >> 8) / 16777216.0f;
            };
            const float3 root = j.root_scale.xyz();
            const float3 delta = j.tip_shape.xyz() - root;
            const float breakup = std::min(j.noise.y, 2.2f);
            for (int k = 0; k < 112; k++) {
              const float u = k < 84 ? (float(k) + rand_unit()) / 84.0f : 0.84f + rand_unit() * 0.16f;
              const float3 scatter = float3(rand_unit(), rand_unit(), rand_unit()) * 2.0f - 1.0f;
              const float3 drift = scatter / std::max(1.0f, math::length(scatter));
              const float r = j.radius_mode.x * (0.66f + 0.34f * u);
              const float3 pos = root + delta * u + drift * (r * (0.28f + 0.34f * breakup));
              const float h = std::max(1.65f * oiv.w, r * (0.43f + 0.42f * rand_unit()));
              const float3 coord = (pos - oiv.xyz()) / oiv.w;
              int3 lo, hi;
              for (int a = 0; a < 3; a++) {
                lo[a] = std::max(0, int(std::floor((coord[a] - h / oiv.w) / 8.0f)));
                hi[a] = std::min(tiles[a] - 1, int(std::floor((coord[a] + h / oiv.w) / 8.0f)));
              }
              const int point = int(source_data.size());
              const float amount = (0.6f + 0.8f * rand_unit()) * (0.13f + 0.87f * u);
              source_data.emplace_back(pos, 1.0f / (h * h));
              source_data.push_back(j.fields * amount);
              source_data.emplace_back(j.velocity.xyz() + drift * (j.noise.w * 0.66f), amount);
              for (int z = lo.z; z <= hi.z; z++) {
                for (int y = lo.y; y <= hi.y; y++) {
                  for (int x = lo.x; x <= hi.x; x++) {
                    const int tile = first + (z * tiles.y + y) * tiles.x + x;
                    hits.push_back({tile, point});
                    source_data[tile].y += 1.0f;
                  }
                }
              }
            }
          }
          int cursor = 0;
          for (int t = first; t < first + blocks; t++) {
            source_data[t].x = float(cursor);
            source_data[t].z = float(source_data.size());
            cursor += int(source_data[t].y);
          }
          const int start = int(source_data.size());
          source_data.resize(start + (cursor + 3) / 4, float4(0));
          for (const Hit &hit : hits) {
            float4 &range = source_data[hit.tile];
            const int idx = int(range.x + range.w);
            range.w += 1.0f;
            source_data[start + idx / 4][idx % 4] = float(hit.point);
          }
        }
        gpu::StorageBuf *payload = jets.is_empty() ? runtime_cache().bricks.dense_buffer() :
            GPU_storagebuf_create_ex(source_data.size() * sizeof(float4), source_data.data(), GPU_USAGE_DYNAMIC, "pyro_burst");
        if (!payload) {
          return std::move(out);
        }
        GPU_shader_uniform_1i(sh, "jet_count", int(jets.size()));
        GPU_storagebuf_bind(payload, GPU_shader_get_ssbo_binding(sh, "jet_data"));
        dispatch3d(sh, res);
        GPU_storagebuf_unbind(payload);
        if (!jets.is_empty()) {
          GPU_storagebuf_free(payload);
        }


        out->density = std::move(d_out);
        out->temperature = std::move(t_out);
        out->fuel = std::move(f_out);
        out->velocity = std::move(v_out);
        out->divergence = std::move(div_out);
        return std::move(out);
      }
    }
  }

  /* CPU fallback */
  FieldMut d_out(new_cpu_field_raw(res, 1, false));
  FieldMut t_out(new_cpu_field_raw(res, 1, false));
  FieldMut f_out(new_cpu_field_raw(res, 1, false));
  FieldMut v_out(new_cpu_field_raw(res, 4, false));
  FieldMut div_out(new_cpu_field_raw(res, 1, false));

  const Span<float> d_in = src.density ? src.density->ensure_cpu() : Span<float>();
  const Span<float> t_in = src.temperature ? src.temperature->ensure_cpu() : Span<float>();
  const Span<float> f_in = src.fuel ? src.fuel->ensure_cpu() : Span<float>();
  const Span<float> v_in = src.velocity ? src.velocity->ensure_cpu() : Span<float>();
  const Span<float> div_in = src.divergence ? src.divergence->ensure_cpu() : Span<float>();

  const float n_scale = std::max(noise_scale, 0.1f);
  const float3 bmin(oiv.x, oiv.y, oiv.z);
  const float inv_v = oiv.w;

  threading::parallel_for(IndexRange(res.z), 1, [&](const IndexRange z_range) {
    for (const int z : z_range) {
      for (int y = 0; y < res.y; y++) {
        for (int x = 0; x < res.x; x++) {
          const size_t i = vidx(x, y, z, res);
          const float old_d = d_in.is_empty() ? 0.0f : d_in[i];
          const float old_t = t_in.is_empty() ? 0.0f : t_in[i];
          const float old_f = f_in.is_empty() ? 0.0f : f_in[i];
          const float old_div = div_in.is_empty() ? 0.0f : div_in[i];
          const float3 old_v = v_in.is_empty() ?
                                   float3(0.0f) :
                                   float3(v_in[i * 4], v_in[i * 4 + 1], v_in[i * 4 + 2]);

          const float3 pos = bmin + float3((float(x) + 0.5f) * inv_v,
                                           (float(y) + 0.5f) * inv_v,
                                           (float(z) + 0.5f) * inv_v);
          float3 axis_point = center;
          float along = 1.0f;
          if (shape == 4) {
            const float3 axis = (center - base) / rad;
            const float len2 = math::dot(axis, axis);
            if (len2 > 1e-8f) {
              along = std::clamp(math::dot((pos - base) / rad, axis) / len2, 0.0f, 1.0f);
              axis_point = math::interpolate(base, center, along);
            }
          }
          const float3 rel = (pos - axis_point) / rad;
          float dist = 0.0f;
          if (shape == 0) {
            dist = math::length(rel);
          }
          else if (shape == 1) {
            dist = math::length(rel);
            if (rel.y < -0.12f) {
              dist = std::max(dist, 1.0f + (-0.12f - rel.y) * 4.0f);
            }
          }
          else if (shape == 4) {
            dist = math::length(rel) / math::interpolate(trail.w, 1.0f, along);
          }
          else if (shape == 2) {
            dist = std::max({std::abs(rel.x), std::abs(rel.y), std::abs(rel.z)});
          }
          else {
            dist = std::max(math::length(float2(rel.x, rel.z)), std::abs(rel.y));
          }

          float mask = 0.0f;
          float n_val = 0.0f;
          if (dist <= 1.0f + std::abs(noise_amp) + 0.15f) {
            n_val = cpu_fbm3(pos * n_scale, noise_seed);
            const float dp = dist - noise_amp * n_val;
            mask = cpu_smoothstep(1.0f, 0.22f, dp);
            if (shape == 4) {
              mask *= 0.15f + 0.85f * along;
            }
          }

          if (mask <= 1e-5f) {
            d_out->cpu_data[i] = old_d;
            t_out->cpu_data[i] = old_t;
            f_out->cpu_data[i] = old_f;
            div_out->cpu_data[i] = old_div;
            v_out->cpu_data[i * 4] = old_v.x;
            v_out->cpu_data[i * 4 + 1] = old_v.y;
            v_out->cpu_data[i * 4 + 2] = old_v.z;
            v_out->cpu_data[i * 4 + 3] = 0.0f;
            continue;
          }

          const float tex_var = math::clamp(0.65f + 0.65f * n_val, 0.15f, 1.6f);
          const float emit_m = mask * tex_var;
          const float d_add = amount * dens_scale * emit_m;
          const float t_add = amount * temp_scale * emit_m;
          const float f_add = amount * fuel_scale * emit_m;
          const float div_add = amount * div_scale * mask;

          const float3 off = pos - axis_point;
          const float olen = math::length(off);
          const float3 rdir = (olen > 1e-5f) ? (off / olen) : float3(0.0f);
          const float3 np_pos = pos * (n_scale * 1.15f);
          const float3 vn(cpu_noise3(np_pos + float3(31.7f, 0.0f, 0.0f), noise_seed + 3.7f),
                          cpu_noise3(np_pos + float3(0.0f, 57.3f, 0.0f), noise_seed + 10.8f),
                          cpu_noise3(np_pos + float3(0.0f, 0.0f, 89.9f), noise_seed + 21.0f));
          const float3 v_src = (src_vel * amount + rdir * (radial_burst * amount) +
                                vn * (vel_noise * amount)) *
                               mask;

          float od = old_d, ot = old_t, of = old_f, odiv = old_div;
          float3 ov = old_v;
          if (mode == 0) {
            od = std::max(old_d + d_add, 0.0f);
            ot = std::max(old_t + t_add, 0.0f);
            of = std::max(old_f + f_add, 0.0f);
            odiv = old_div + div_add;
            ov = old_v + v_src;
          }
          else if (mode == 3) {
            od = std::max(old_d + d_add, 0.0f);
            ot = std::max(old_t, t_add);
            of = std::max(old_f, f_add);
            odiv = old_div + div_add;
            ov = old_v + v_src;
          }
          else if (mode == 1) {
            od = std::max(old_d, d_add);
            ot = std::max(old_t, t_add);
            of = std::max(old_f, f_add);
            odiv = (std::abs(div_add) > std::abs(old_div)) ? div_add : old_div;
            ov = math::interpolate(old_v, v_src, mask);
          }
          else {
            od = std::max(math::interpolate(old_d, amount * dens_scale * tex_var, mask), 0.0f);
            ot = std::max(math::interpolate(old_t, amount * temp_scale * tex_var, mask), 0.0f);
            of = std::max(math::interpolate(old_f, amount * fuel_scale * tex_var, mask), 0.0f);
            odiv = math::interpolate(old_div, amount * div_scale, mask);
            ov = math::interpolate(
                old_v, src_vel * amount + rdir * (radial_burst * amount) + vn * (vel_noise * amount), mask);
          }

          d_out->cpu_data[i] = od;
          t_out->cpu_data[i] = ot;
          f_out->cpu_data[i] = of;
          div_out->cpu_data[i] = odiv;
          v_out->cpu_data[i * 4] = ov.x;
          v_out->cpu_data[i * 4 + 1] = ov.y;
          v_out->cpu_data[i * 4 + 2] = ov.z;
          v_out->cpu_data[i * 4 + 3] = 0.0f;
        }
      }
    }
  });

  out->density = std::move(d_out);
  out->temperature = std::move(t_out);
  out->fuel = std::move(f_out);
  out->velocity = std::move(v_out);
  out->divergence = std::move(div_out);
  return std::move(out);
}

/* --------------------------------------------------------------------
 * Combustion 3D
 * -------------------------------------------------------------------- */

PyroVolumeDataPtr combustion_3d(Context &context,
                                const PyroVolumeData &in_vol,
                                const float ignition_temp,
                                const float burn_rate,
                                const float smoke_emit,
                                const float heat_emit,
                                const float expansion,
                                const float flame_decay,
                                const float dt)
{
  if (in_vol.brick_frame) { return queue_op(in_vol, {brickfx::BURN, {ignition_temp,burn_rate,smoke_emit,heat_emit,expansion,flame_decay,dt}}); }
  const int3 res = in_vol.res;
  VolMut out = clone_vol_mut(in_vol);
  if (in_vol.is_empty() || dt <= 0.0f) {
    return std::move(out);
  }

  /* Inside a GLSL/CPU SimZone, defer combustion into step_solver_3d's substep loop so the moving
   * reaction front tracks advected fuel/temperature on every substep and conserves total burn and
   * expansion across N=1/2/4/8 substeps. Set GTE_PYRO3D_PREBURN_ONCE=1 to A/B legacy pre-burn. */
  static const bool preburn_once = (std::getenv("GTE_PYRO3D_PREBURN_ONCE") != nullptr &&
                                    std::getenv("GTE_PYRO3D_PREBURN_ONCE")[0] != '0');
  if (in_vol.in_sim_zone && !use_shared_sparse_pyro() && !preburn_once) {
    out->pending_combustion.active = true;
    out->pending_combustion.ignition_temp = ignition_temp;
    out->pending_combustion.burn_rate = burn_rate;
    out->pending_combustion.smoke_emit = smoke_emit;
    out->pending_combustion.heat_emit = heat_emit;
    out->pending_combustion.expansion = expansion;
    out->pending_combustion.flame_decay = flame_decay;
    return std::move(out);
  }

  if (use_shared_sparse_pyro()) {
    geometry::PyroCompactFieldsHost seed;
    const uint64_t skey = resolve_mutable_sparse_key(in_vol, seed, context.use_gpu());
    const bool simzone = is_simzone_sparse_key(skey);
    out->sparse_session_key = skey;
    out->sparse_read_only = !simzone;
    const geometry::PyroCompactVolumeDesc desc = make_gte_sparse_desc(in_vol);
    geometry::PyroGteOpParams gp{};
    gp.dt = dt;
    gp.comb_ignition_temp = ignition_temp;
    gp.comb_burn_rate = burn_rate;
    gp.comb_smoke_emit = smoke_emit;
    gp.comb_heat_emit = heat_emit;
    gp.comb_expansion = expansion;
    gp.comb_flame_decay = flame_decay;
    geometry::PyroCompactFieldsHost cmp;
    if (geometry::pyro_gte_execute_op(skey,
                                      geometry::PyroGteOpType::Combustion,
                                      gp,
                                      desc,
                                      (seed.active_res.x > 0) ? &seed : nullptr,
                                      !simzone ? &cmp : nullptr,
                                      !simzone,
                                      !simzone,
                                      context.use_gpu(),
                                      nullptr))
    {
      if (!simzone) {
        apply_compact_fields_to_vol(desc.virtual_res, cmp, out.ptr);
      }
      else {
        out->sparse_display_dirty = true;
      }
      return std::move(out);
    }
  }

  if (context.use_gpu()) {
    if (gpu::Shader *sh = context.get_shader("compositor_pyro3d_combustion")) {
      PerfScoped _p(&g_perf_stats.emit_forces_ms);
      FieldMut d_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
      FieldMut t_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
      FieldMut f_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
      FieldMut fl_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
      FieldMut div_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
      if (d_out->gpu_tex && t_out->gpu_tex && f_out->gpu_tex && fl_out->gpu_tex &&
          div_out->gpu_tex)
      {
        GPU_shader_bind(sh);
        const float bp[4] = {ignition_temp, burn_rate, smoke_emit, heat_emit};
        const float ep[4] = {expansion, flame_decay, dt, 0.0f};
        GPU_shader_uniform_4fv(sh, "burn_params", bp);
        GPU_shader_uniform_4fv(sh, "expand_params", ep);

        bind_tex(
            sh, "density_tx", tex_or_zero(in_vol.density, res, gpu::TextureFormat::SFLOAT_16));
        bind_tex(sh,
                 "temperature_tx",
                 tex_or_zero(in_vol.temperature, res, gpu::TextureFormat::SFLOAT_16));
        bind_tex(sh, "fuel_tx", tex_or_zero(in_vol.fuel, res, gpu::TextureFormat::SFLOAT_16));
        bind_tex(sh, "flame_tx", tex_or_zero(in_vol.flame, res, gpu::TextureFormat::SFLOAT_16));
        bind_tex(sh, "div_tx", tex_or_zero(in_vol.divergence, res, gpu::TextureFormat::SFLOAT_16));

        bind_img(sh, "density_img", d_out->gpu_tex);
        bind_img(sh, "temperature_img", t_out->gpu_tex);
        bind_img(sh, "fuel_img", f_out->gpu_tex);
        bind_img(sh, "flame_img", fl_out->gpu_tex);
        bind_img(sh, "div_img", div_out->gpu_tex);

        dispatch_field(sh, res);

        out->density = std::move(d_out);
        out->temperature = std::move(t_out);
        out->fuel = std::move(f_out);
        out->flame = std::move(fl_out);
        out->divergence = std::move(div_out);
        return std::move(out);
      }
    }
  }

  /* CPU fallback */
  FieldMut d_out(new_cpu_field_raw(res, 1, false));
  FieldMut t_out(new_cpu_field_raw(res, 1, false));
  FieldMut f_out(new_cpu_field_raw(res, 1, false));
  FieldMut fl_out(new_cpu_field_raw(res, 1, false));
  FieldMut div_out(new_cpu_field_raw(res, 1, false));

  const Span<float> d_in = in_vol.density ? in_vol.density->ensure_cpu() : Span<float>();
  const Span<float> t_in = in_vol.temperature ? in_vol.temperature->ensure_cpu() : Span<float>();
  const Span<float> f_in = in_vol.fuel ? in_vol.fuel->ensure_cpu() : Span<float>();
  const Span<float> fl_in = in_vol.flame ? in_vol.flame->ensure_cpu() : Span<float>();
  const Span<float> div_in = in_vol.divergence ? in_vol.divergence->ensure_cpu() : Span<float>();

  const float safe_dt = std::max(dt, 1e-5f);
  const float burn_frac = 1.0f - std::exp(-std::max(burn_rate, 0.0f) * safe_dt);
  const float f_decay = std::exp(-std::max(flame_decay, 0.0f) * safe_dt);
  const int64_t total = int64_t(res.x) * res.y * res.z;

  threading::parallel_for(IndexRange(total), 4096, [&](const IndexRange r) {
    for (const int64_t i : r) {
      float dens = d_in.is_empty() ? 0.0f : std::max(d_in[i], 0.0f);
      float temp = t_in.is_empty() ? 0.0f : std::max(t_in[i], 0.0f);
      float fuel = f_in.is_empty() ? 0.0f : std::max(f_in[i], 0.0f);
      float flame = fl_in.is_empty() ? 0.0f : std::max(fl_in[i], 0.0f);
      float div = div_in.is_empty() ? 0.0f : div_in[i];

      float burned = 0.0f;
      if (fuel > 1e-5f && temp >= ignition_temp * 0.85f) {
        const float gate = cpu_smoothstep(ignition_temp * 0.85f, ignition_temp + 0.25f, temp);
        burned = fuel * burn_frac * gate;
        fuel = std::max(fuel - burned, 0.0f);
        dens += burned * std::max(smoke_emit, 0.0f);
        temp += burned * std::max(heat_emit, 0.0f);
        div += (burned / safe_dt) * expansion * 0.15f;
      }
      flame = std::max(flame * f_decay, (burned / safe_dt) * 0.18f);

      d_out->cpu_data[i] = dens;
      t_out->cpu_data[i] = temp;
      f_out->cpu_data[i] = fuel;
      fl_out->cpu_data[i] = flame;
      div_out->cpu_data[i] = div;
    }
  });

  out->density = std::move(d_out);
  out->temperature = std::move(t_out);
  out->fuel = std::move(f_out);
  out->flame = std::move(fl_out);
  out->divergence = std::move(div_out);
  return std::move(out);
}

/* --------------------------------------------------------------------
 * Buoyancy 3D
 * -------------------------------------------------------------------- */

PyroVolumeDataPtr buoyancy_3d(Context &context,
                              const PyroVolumeData &in_vol,
                              const float buoyancy,
                              const float gravity,
                              const float ambient_temp,
                              const float3 dir_in,
                              const float dt)
{
  if (in_vol.brick_frame) { return queue_op(in_vol, {brickfx::BUOY, {buoyancy,gravity,ambient_temp,dir_in.x,dir_in.y,dir_in.z,dt}}); }
  const int3 res = in_vol.res;
  VolMut out = clone_vol_mut(in_vol);
  if (in_vol.is_empty() || dt <= 0.0f ||
      (std::abs(buoyancy) <= 1e-7f && std::abs(gravity) <= 1e-7f))
  {
    return std::move(out);
  }

  const float dlen = math::length(dir_in);
  const float3 dir = (dlen > 1e-6f) ? (dir_in / dlen) : float3(0.0f, 1.0f, 0.0f);

  if (use_shared_sparse_pyro()) {
    geometry::PyroCompactFieldsHost seed;
    const uint64_t skey = resolve_mutable_sparse_key(in_vol, seed, context.use_gpu());
    const bool simzone = is_simzone_sparse_key(skey);
    out->sparse_session_key = skey;
    out->sparse_read_only = !simzone;
    const geometry::PyroCompactVolumeDesc desc = make_gte_sparse_desc(in_vol);
    geometry::PyroGteOpParams gp{};
    gp.dt = dt;
    gp.buoy_lift = buoyancy;
    gp.buoy_smoke_weight = gravity;
    gp.buoy_ambient_temp = ambient_temp;
    gp.buoy_dir = dir;
    geometry::PyroCompactFieldsHost cmp;
    if (geometry::pyro_gte_execute_op(skey,
                                      geometry::PyroGteOpType::Buoyancy,
                                      gp,
                                      desc,
                                      (seed.active_res.x > 0) ? &seed : nullptr,
                                      !simzone ? &cmp : nullptr,
                                      !simzone,
                                      !simzone,
                                      context.use_gpu(),
                                      nullptr))
    {
      if (!simzone) {
        apply_compact_fields_to_vol(desc.virtual_res, cmp, out.ptr);
      }
      else {
        out->sparse_display_dirty = true;
      }
      return std::move(out);
    }
  }

  const gpu::TextureFormat vel_fmt = vel_fmt_for_grid(res, in_vol.half_velocity);
  if (context.use_gpu()) {
    if (gpu::Shader *sh = get_vel_shader(context, "compositor_pyro3d_buoyancy", vel_fmt)) {
      PerfScoped _p(&g_perf_stats.emit_forces_ms);
      FieldMut v_out(new_gpu_field_raw(res, vel_fmt, owns_bricks(in_vol)));
      if (v_out->gpu_tex) {
        GPU_shader_bind(sh);
        const float ddt[4] = {dir.x, dir.y, dir.z, dt};
        const float fp[4] = {buoyancy, gravity, ambient_temp, 0.0f};
        GPU_shader_uniform_4fv(sh, "dir_dt", ddt);
        GPU_shader_uniform_4fv(sh, "force_params", fp);
        bind_tex(sh,
                 "velocity_tx",
                 tex_or_zero(in_vol.velocity, res, vel_fmt));
        bind_tex(sh, "density_tx", tex_or_zero(in_vol.density, res, gpu::TextureFormat::SFLOAT_16));
        bind_tex(
            sh, "temperature_tx", tex_or_zero(in_vol.temperature, res, gpu::TextureFormat::SFLOAT_16));
        bind_img(sh, "velocity_img", v_out->gpu_tex);
        dispatch_field(sh, res, true, owns_bricks(in_vol));
        out->velocity = std::move(v_out);
        return std::move(out);
      }
    }
  }

  /* CPU fallback */
  FieldMut v_out(new_cpu_field_raw(res, 4, false));
  const Span<float> v_in = in_vol.velocity ? in_vol.velocity->ensure_cpu() : Span<float>();
  const Span<float> d_in = in_vol.density ? in_vol.density->ensure_cpu() : Span<float>();
  const Span<float> t_in = in_vol.temperature ? in_vol.temperature->ensure_cpu() : Span<float>();
  const int64_t total = int64_t(res.x) * res.y * res.z;

  threading::parallel_for(IndexRange(total), 4096, [&](const IndexRange r) {
    for (const int64_t i : r) {
      float3 v = v_in.is_empty() ? float3(0.0f) :
                                   float3(v_in[i * 4], v_in[i * 4 + 1], v_in[i * 4 + 2]);
      const float dens = d_in.is_empty() ? 0.0f : std::max(d_in[i], 0.0f);
      const float temp = t_in.is_empty() ? 0.0f : std::max(t_in[i], 0.0f);
      const float accel = buoyancy * std::max(temp - ambient_temp, 0.0f) - gravity * dens;
      v += dir * (accel * dt);
      v_out->cpu_data[i * 4] = v.x;
      v_out->cpu_data[i * 4 + 1] = v.y;
      v_out->cpu_data[i * 4 + 2] = v.z;
      v_out->cpu_data[i * 4 + 3] = 0.0f;
    }
  });
  out->velocity = std::move(v_out);
  return std::move(out);
}

/* --------------------------------------------------------------------
 * Turbulence 3D
 * -------------------------------------------------------------------- */

PyroVolumeDataPtr turbulence_3d(Context &context,
                                const PyroVolumeData &in_vol,
                                const float strength,
                                const float scale,
                                const int octaves,
                                const float roughness,
                                const float time,
                                const int control_mode,
                                const float dt)
{
  if (in_vol.brick_frame) { return queue_op(in_vol, {brickfx::TURB, {strength,scale,float(octaves),roughness,time,float(control_mode),dt}}); }
  const int3 res = in_vol.res;
  VolMut out = clone_vol_mut(in_vol);
  if (in_vol.is_empty() || dt <= 0.0f || std::abs(strength) <= 1e-7f) {
    return std::move(out);
  }

  if (use_shared_sparse_pyro()) {
    geometry::PyroCompactFieldsHost seed;
    const uint64_t skey = resolve_mutable_sparse_key(in_vol, seed, context.use_gpu());
    const bool simzone = is_simzone_sparse_key(skey);
    out->sparse_session_key = skey;
    out->sparse_read_only = !simzone;
    const geometry::PyroCompactVolumeDesc desc = make_gte_sparse_desc(in_vol);
    geometry::PyroGteOpParams gp{};
    gp.dt = dt;
    gp.sim_time = time;
    gp.turb_strength = strength;
    gp.turb_scale = scale;
    gp.turb_octaves = std::clamp(octaves, 1, 6);
    gp.turb_roughness = roughness;
    gp.turb_speed = 1.0f;
    gp.turb_influence_density = (control_mode == 1) ? 0.25f : 0.0f;
    gp.turb_influence_temp = (control_mode == 2) ? 0.5f : 0.0f;
    geometry::PyroCompactFieldsHost cmp;
    if (geometry::pyro_gte_execute_op(skey,
                                      geometry::PyroGteOpType::Turbulence,
                                      gp,
                                      desc,
                                      (seed.active_res.x > 0) ? &seed : nullptr,
                                      !simzone ? &cmp : nullptr,
                                      !simzone,
                                      !simzone,
                                      context.use_gpu(),
                                      nullptr))
    {
      if (!simzone) {
        apply_compact_fields_to_vol(desc.virtual_res, cmp, out.ptr);
      }
      else {
        out->sparse_display_dirty = true;
      }
      return std::move(out);
    }
  }

  const PyroField3DPtr ctrl_field = (control_mode == 1) ? in_vol.density :
                                    (control_mode == 2) ? in_vol.temperature :
                                                          nullptr;
  const float4 oiv = in_vol.origin_inv_vres();

  const gpu::TextureFormat vel_fmt = vel_fmt_for_grid(res, in_vol.half_velocity);
  if (context.use_gpu()) {
    const bool tiled = in_vol.half_velocity && ensure_noise_tiles(context, false);
    gpu::Shader *tile_sh = tiled ? context.get_shader("compositor_pyro3d_turbulence_tile") : nullptr;
    if (gpu::Shader *sh = tile_sh ? tile_sh :
                                   get_vel_shader(context, "compositor_pyro3d_turbulence", vel_fmt))
    {
      PerfScoped _p(&g_perf_stats.emit_forces_ms);
      FieldMut v_out(new_gpu_field_raw(res, vel_fmt, owns_bricks(in_vol)));
      if (v_out->gpu_tex) {
        GPU_shader_bind(sh);
        if (tile_sh) {
          bind_tex(sh, "curl_tile_tx", runtime_cache().curl_tile);
        }
        const float tp[4] = {strength * dt, scale, roughness, time};
        const float oiv_a[4] = {oiv.x, oiv.y, oiv.z, oiv.w};
        GPU_shader_uniform_4fv(sh, "turb_params", tp);
        GPU_shader_uniform_4fv(sh, "origin_inv_vres", oiv_a);
        GPU_shader_uniform_1i(sh, "octaves", std::clamp(octaves, 1, 6));
        GPU_shader_uniform_1i(sh, "control_mode", control_mode);
        bind_tex(sh,
                 "velocity_tx",
                 tex_or_zero(in_vol.velocity, res, vel_fmt));
        bind_tex(sh, "control_tx", tex_or_zero(ctrl_field, res, gpu::TextureFormat::SFLOAT_16));
        bind_img(sh, "velocity_img", v_out->gpu_tex);
        dispatch_field(sh, res, true, owns_bricks(in_vol));
        out->velocity = std::move(v_out);
        return std::move(out);
      }
    }
  }

  /* CPU fallback */
  FieldMut v_out(new_cpu_field_raw(res, 4, false));
  const Span<float> v_in = in_vol.velocity ? in_vol.velocity->ensure_cpu() : Span<float>();
  const Span<float> c_in = ctrl_field ? ctrl_field->ensure_cpu() : Span<float>();
  const int oct = std::clamp(octaves, 1, 6);
  const float rgh = std::max(math::clamp(roughness, 0.0f, 1.0f), 0.1f);
  const float sc = std::max(scale, 0.05f);
  const float3 bmin(oiv.x, oiv.y, oiv.z);
  const float inv_v = oiv.w;

  threading::parallel_for(IndexRange(res.z), 1, [&](const IndexRange zr) {
    for (const int z : zr) {
      for (int y = 0; y < res.y; y++) {
        for (int x = 0; x < res.x; x++) {
          const size_t i = vidx(x, y, z, res);
          float3 v = v_in.is_empty() ? float3(0.0f) :
                                       float3(v_in[i * 4], v_in[i * 4 + 1], v_in[i * 4 + 2]);
          const float ctrl = (control_mode == 0) ?
                                 1.0f :
                                 (c_in.is_empty() ? 0.0f : math::clamp(c_in[i], 0.0f, 2.0f));
          if (ctrl > 1e-4f) {
            const float3 pos = bmin + float3((float(x) + 0.5f) * inv_v,
                                             (float(y) + 0.5f) * inv_v,
                                             (float(z) + 0.5f) * inv_v);
            float3 p = pos * sc + float3(0.0f, -time * 0.65f, time * 0.37f);
            float3 curl_acc(0.0f);
            float amp = 1.0f, norm_sum = 0.0f;
            for (int o = 0; o < oct; o++) {
              curl_acc += cpu_turb_curl(p) * amp;
              norm_sum += amp;
              p = p * 2.03f + float3(11.3f, 23.7f, 37.9f);
              amp *= rgh;
            }
            if (norm_sum > 1e-5f) {
              curl_acc /= norm_sum;
            }
            v += curl_acc * (strength * dt * ctrl * 0.35f);
          }
          v_out->cpu_data[i * 4] = v.x;
          v_out->cpu_data[i * 4 + 1] = v.y;
          v_out->cpu_data[i * 4 + 2] = v.z;
          v_out->cpu_data[i * 4 + 3] = 0.0f;
        }
      }
    }
  });
  out->velocity = std::move(v_out);
  return std::move(out);
}

/* --------------------------------------------------------------------
 * Disturbance 3D (gasDisturb2.cl rotateTo)
 * -------------------------------------------------------------------- */

PyroVolumeDataPtr disturbance_3d(Context &context,
                                 const PyroVolumeData &in_vol,
                                 const float strength,
                                 const float scale,
                                 const bool rotate_only,
                                 const float seed,
                                 const int control_mode,
                                 const float dt)
{
  if (in_vol.brick_frame) { return queue_op(in_vol, {brickfx::DIST, {strength,scale,float(rotate_only),seed,float(control_mode),dt}}); }
  const int3 res = in_vol.res;
  VolMut out = clone_vol_mut(in_vol);
  if (in_vol.is_empty() || dt <= 0.0f || std::abs(strength) <= 1e-7f) {
    return std::move(out);
  }

  if (use_shared_sparse_pyro()) {
    geometry::PyroCompactFieldsHost seed_c;
    const uint64_t skey = resolve_mutable_sparse_key(in_vol, seed_c, context.use_gpu());
    const bool simzone = is_simzone_sparse_key(skey);
    out->sparse_session_key = skey;
    out->sparse_read_only = !simzone;
    const geometry::PyroCompactVolumeDesc desc = make_gte_sparse_desc(in_vol);
    geometry::PyroGteOpParams gp{};
    gp.dt = dt;
    gp.sim_time = seed;
    gp.dist_strength = strength;
    gp.dist_scale = scale;
    gp.dist_rotate_only = rotate_only;
    gp.dist_threshold = (control_mode != 0) ? 0.01f : 0.0f;
    gp.dist_octaves = 2;
    geometry::PyroCompactFieldsHost cmp;
    if (geometry::pyro_gte_execute_op(skey,
                                      geometry::PyroGteOpType::Disturbance,
                                      gp,
                                      desc,
                                      (seed_c.active_res.x > 0) ? &seed_c : nullptr,
                                      !simzone ? &cmp : nullptr,
                                      !simzone,
                                      !simzone,
                                      context.use_gpu(),
                                      nullptr))
    {
      if (!simzone) {
        apply_compact_fields_to_vol(desc.virtual_res, cmp, out.ptr);
      }
      else {
        out->sparse_display_dirty = true;
      }
      return std::move(out);
    }
  }

  const PyroField3DPtr ctrl_field = (control_mode == 1 || control_mode == 3) ? in_vol.density :
                                    (control_mode == 2) ? in_vol.temperature :
                                                          nullptr;
  const float4 oiv = in_vol.origin_inv_vres();

  const gpu::TextureFormat vel_fmt = vel_fmt_for_grid(res, in_vol.half_velocity);
  if (context.use_gpu()) {
    const bool tiled = in_vol.half_velocity && ensure_noise_tiles(context, true);
    gpu::Shader *tile_sh = tiled ? context.get_shader("compositor_pyro3d_disturbance_tile") : nullptr;
    if (gpu::Shader *sh = tile_sh ? tile_sh :
                                   get_vel_shader(context, "compositor_pyro3d_disturbance", vel_fmt))
    {
      PerfScoped _p(&g_perf_stats.emit_forces_ms);
      FieldMut v_out(new_gpu_field_raw(res, vel_fmt, owns_bricks(in_vol)));
      if (v_out->gpu_tex) {
        GPU_shader_bind(sh);
        if (tile_sh) {
          bind_tex(sh, "curl_tile_tx", runtime_cache().curl_tile);
          bind_tex(sh, "hat_tile_tx", runtime_cache().hat_tile);
        }
        const float dp[4] = {strength, scale, seed, dt};
        const float oiv_a[4] = {oiv.x, oiv.y, oiv.z, oiv.w};
        GPU_shader_uniform_4fv(sh, "disturb_params", dp);
        GPU_shader_uniform_4fv(sh, "origin_inv_vres", oiv_a);
        GPU_shader_uniform_1i(sh, "rotate_only", rotate_only ? 1 : 0);
        GPU_shader_uniform_1i(sh, "control_mode", control_mode);
        bind_tex(sh,
                 "velocity_tx",
                 tex_or_zero(in_vol.velocity, res, vel_fmt));
        bind_tex(sh, "control_tx", tex_or_zero(ctrl_field, res, gpu::TextureFormat::SFLOAT_16));
        bind_img(sh, "velocity_img", v_out->gpu_tex);
        dispatch_field(sh, res, true, owns_bricks(in_vol));
        out->velocity = std::move(v_out);
        return std::move(out);
      }
    }
  }

  /* CPU fallback */
  FieldMut v_out(new_cpu_field_raw(res, 4, false));
  const Span<float> v_in = in_vol.velocity ? in_vol.velocity->ensure_cpu() : Span<float>();
  const Span<float> c_in = ctrl_field ? ctrl_field->ensure_cpu() : Span<float>();
  const float sc = std::max(scale, 0.1f);
  const float3 bmin(oiv.x, oiv.y, oiv.z);
  const float inv_v = oiv.w;

  threading::parallel_for(IndexRange(res.z), 1, [&](const IndexRange zr) {
    for (const int z : zr) {
      for (int y = 0; y < res.y; y++) {
        for (int x = 0; x < res.x; x++) {
          const size_t i = vidx(x, y, z, res);
          float3 v = v_in.is_empty() ? float3(0.0f) :
                                       float3(v_in[i * 4], v_in[i * 4 + 1], v_in[i * 4 + 2]);
          const float ctrl = (control_mode == 0) ?
                                 1.0f :
                                 (c_in.is_empty() ? 0.0f : math::clamp(c_in[i], 0.0f, 2.0f));
          if (ctrl > 1e-4f) {
            const float3 pos = bmin + float3((float(x) + 0.5f) * inv_v,
                                             (float(y) + 0.5f) * inv_v,
                                             (float(z) + 0.5f) * inv_v);
            const float3 p = pos * sc;
            float3 j(cpu_noise3(p + float3(13.1f, 0.0f, 0.0f), seed),
                     cpu_noise3(p + float3(0.0f, 29.7f, 0.0f), seed + 5.3f),
                     cpu_noise3(p + float3(0.0f, 0.0f, 53.9f), seed + 11.7f));
            const float jlen = math::length(j);
            const float3 hat = (jlen > 1e-5f) ? (j / jlen) : float3(0.0f, 1.0f, 0.0f);
            if (rotate_only) {
              const float spd = math::length(v);
              if (spd > 1e-5f) {
                const float blend = math::clamp(strength * ctrl * dt * 0.45f, 0.0f, 0.85f);
                const float3 rot = math::normalize(math::interpolate(v / spd, hat, blend));
                v = rot * spd;
              }
            }
            else {
              v += hat * (strength * ctrl * dt);
            }
          }
          v_out->cpu_data[i * 4] = v.x;
          v_out->cpu_data[i * 4 + 1] = v.y;
          v_out->cpu_data[i * 4 + 2] = v.z;
          v_out->cpu_data[i * 4 + 3] = 0.0f;
        }
      }
    }
  });
  out->velocity = std::move(v_out);
  return std::move(out);
}

/* --------------------------------------------------------------------
 * Dissipate 3D
 * -------------------------------------------------------------------- */

PyroVolumeDataPtr dissipate_3d(Context &context,
                               const PyroVolumeData &in_vol,
                               const int target_field,
                               const float rate,
                               const int control_mode,
                               const float ctrl_min,
                               const float ctrl_max,
                               const bool invert_ctrl,
                               const float min_val,
                               const float dt)
{
  if (in_vol.brick_frame) { return queue_op(in_vol, {brickfx::FADE, {float(target_field),rate,float(control_mode),ctrl_min,ctrl_max,float(invert_ctrl),min_val,dt}}); }
  const int3 res = in_vol.res;
  VolMut out = clone_vol_mut(in_vol);
  if (in_vol.is_empty() || dt <= 0.0f || rate <= 1e-7f) {
    return std::move(out);
  }

  if (use_shared_sparse_pyro()) {
    geometry::PyroCompactFieldsHost seed;
    const uint64_t skey = resolve_mutable_sparse_key(in_vol, seed, context.use_gpu());
    const bool simzone = is_simzone_sparse_key(skey);
    out->sparse_session_key = skey;
    out->sparse_read_only = !simzone;
    const geometry::PyroCompactVolumeDesc desc = make_gte_sparse_desc(in_vol);
    geometry::PyroGteOpParams gp{};
    gp.dt = dt;
    gp.field_dissipation = (target_field == 0) ? rate : 0.0f;
    gp.temp_cooling = (target_field == 1) ? rate : 0.0f;
    gp.fuel_dissipation = (target_field == 2) ? rate : 0.0f;
    gp.flame_dissipation = (target_field == 3) ? rate : 0.0f;
    gp.vel_dissipation = 0.0f;
    geometry::PyroCompactFieldsHost cmp;
    if (geometry::pyro_gte_execute_op(skey,
                                      geometry::PyroGteOpType::Dissipate,
                                      gp,
                                      desc,
                                      (seed.active_res.x > 0) ? &seed : nullptr,
                                      !simzone ? &cmp : nullptr,
                                      !simzone,
                                      !simzone,
                                      context.use_gpu(),
                                      nullptr))
    {
      if (!simzone) {
        apply_compact_fields_to_vol(desc.virtual_res, cmp, out.ptr);
      }
      else {
        out->sparse_display_dirty = true;
      }
      return std::move(out);
    }
  }

  PyroField3DPtr src_f = (target_field == 0) ? in_vol.density :
                         (target_field == 1) ? in_vol.temperature :
                         (target_field == 2) ? in_vol.fuel :
                                               in_vol.flame;
  if (!src_f) {
    return std::move(out);
  }
  const PyroField3DPtr ctrl_f = (control_mode == 1) ? in_vol.density :
                                (control_mode == 2) ? in_vol.temperature :
                                (control_mode == 3) ? in_vol.fuel :
                                                      nullptr;

  PyroField3DPtr dst_f;
  if (context.use_gpu()) {
    if (gpu::Shader *sh = context.get_shader("compositor_pyro3d_dissipate")) {
      PerfScoped _p(&g_perf_stats.emit_forces_ms);
      FieldMut out_f(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, owns_bricks(in_vol)));
      if (out_f->gpu_tex) {
        GPU_shader_bind(sh);
        const float dp[4] = {rate, dt, ctrl_min, ctrl_max};
        GPU_shader_uniform_4fv(sh, "diss_params", dp);
        GPU_shader_uniform_1f(sh, "min_value", min_val);
        GPU_shader_uniform_1i(sh, "invert_ctrl", invert_ctrl ? 1 : 0);
        GPU_shader_uniform_1i(sh, "use_ctrl", (control_mode != 0) ? 1 : 0);
        bind_tex(sh, "field_tx", tex_or_zero(src_f, res, gpu::TextureFormat::SFLOAT_16));
        bind_tex(sh, "control_tx", tex_or_zero(ctrl_f, res, gpu::TextureFormat::SFLOAT_16));
        bind_img(sh, "field_img", out_f->gpu_tex);
        dispatch_field(sh, res, true, owns_bricks(in_vol));
        dst_f = std::move(out_f);
      }
    }
  }
  if (!dst_f) {
    FieldMut out_f(new_cpu_field_raw(res, 1, false));
    const Span<float> s_in = src_f->ensure_cpu();
    const Span<float> c_in = ctrl_f ? ctrl_f->ensure_cpu() : Span<float>();
    const float cmax = std::max(ctrl_max, ctrl_min + 1e-5f);
    const int64_t total = int64_t(res.x) * res.y * res.z;
    threading::parallel_for(IndexRange(total), 4096, [&](const IndexRange r) {
      for (const int64_t i : r) {
        float ctrl = 1.0f;
        if (control_mode != 0) {
          const float raw = c_in.is_empty() ? 0.0f : c_in[i];
          ctrl = cpu_smoothstep(ctrl_min, cmax, raw);
          if (invert_ctrl) {
            ctrl = 1.0f - ctrl;
          }
        }
        const float factor = std::pow(math::clamp(1.0f - rate * ctrl, 0.0001f, 1.0f), dt);
        out_f->cpu_data[i] = std::max(s_in[i] * factor, min_val);
      }
    });
    dst_f = std::move(out_f);
  }

  if (target_field == 0) {
    out->density = dst_f;
  }
  else if (target_field == 1) {
    out->temperature = dst_f;
  }
  else if (target_field == 2) {
    out->fuel = dst_f;
  }
  else {
    out->flame = dst_f;
  }
  return std::move(out);
}

/* --------------------------------------------------------------------
 * Shared GPU Advection & Multigrid Helpers
 * -------------------------------------------------------------------- */

namespace {

static PyroField3DPtr advect_scalar_gpu(Context &context,
                                        const int3 res,
                                        const int virtual_res,
                                        gpu::Texture *src_tex,
                                        gpu::Texture *vel_tex,
                                        const float dt,
                                        const float dissipation,
                                        const bool maccormack,
                                        const int boundary_mode,
                                        const int ground_voxels,
                                        const int wall_mask,
                                        FieldMut *scratch_hat = nullptr,
                                        FieldMut * /*scratch_back*/ = nullptr)
{
  gpu::Shader *sl_sh = context.get_shader("compositor_pyro3d_advect_sl_scalar");
  gpu::Shader *mc_sh = context.get_shader("compositor_pyro3d_advect_maccormack_scalar");
  if (!sl_sh) {
    return nullptr;
  }

  FieldMut dst(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
  if (!src_tex || !vel_tex || !dst->gpu_tex) {
    return nullptr;
  }

  const float vres_f = float(std::max(virtual_res, 1));
  const float inv_vres = 1.0f / vres_f;
  const float3 vel_scale(vres_f / float(std::max(res.x, 1)),
                         vres_f / float(std::max(res.y, 1)),
                         vres_f / float(std::max(res.z, 1)));

  auto run_sl = [&](gpu::Texture *in_tx, gpu::Texture *out_img, const float step_dt, const float diss) {
    if (!in_tx || !out_img) {
      return;
    }
    GPU_shader_bind(sl_sh);
    const float vsd[4] = {vel_scale.x, vel_scale.y, vel_scale.z, step_dt};
    GPU_shader_uniform_4fv(sl_sh, "vel_scale_dt", vsd);
    GPU_shader_uniform_1f(sl_sh, "dissipation", diss);
    GPU_shader_uniform_1i(sl_sh, "boundary_mode", boundary_mode);
    GPU_shader_uniform_1i(sl_sh, "ground_voxels", ground_voxels);
    GPU_shader_uniform_1i(sl_sh, "wall_mask", wall_mask);
    GPU_shader_uniform_1f(sl_sh, "inv_vres", inv_vres);
    bind_tex(sl_sh, "field_tx", in_tx);
    bind_tex(sl_sh, "velocity_tx", vel_tex);
    bind_img(sl_sh, "out_img", out_img);
    dispatch_field(sl_sh, res);
  };

  if (maccormack && mc_sh != nullptr) {
    FieldMut local_hat;
    FieldMut &phi_hat = (scratch_hat != nullptr) ? *scratch_hat : local_hat;
    if (!phi_hat || phi_hat->res != res || !phi_hat->gpu_tex) {
      phi_hat = FieldMut(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
    }
    if (phi_hat->gpu_tex) {
      run_sl(src_tex, phi_hat->gpu_tex, dt, 1.0f);

      GPU_shader_bind(mc_sh);
      const float vsd[4] = {vel_scale.x, vel_scale.y, vel_scale.z, dt};
      GPU_shader_uniform_4fv(mc_sh, "vel_scale_dt", vsd);
      GPU_shader_uniform_1f(mc_sh, "dissipation", dissipation);
      GPU_shader_uniform_1i(mc_sh, "boundary_mode", boundary_mode);
      GPU_shader_uniform_1i(mc_sh, "ground_voxels", ground_voxels);
      GPU_shader_uniform_1i(mc_sh, "wall_mask", wall_mask);
      GPU_shader_uniform_1f(mc_sh, "inv_vres", inv_vres);
      bind_tex(mc_sh, "phi_src_tx", src_tex);
      bind_tex(mc_sh, "phi_hat_tx", phi_hat->gpu_tex);
      bind_tex(mc_sh, "velocity_tx", vel_tex);
      bind_img(mc_sh, "out_img", dst->gpu_tex);
      dispatch_field(mc_sh, res);
      return std::move(dst);
    }
  }

  run_sl(src_tex, dst->gpu_tex, dt, dissipation);
  return std::move(dst);
}

static bool advect_packed_scalars_gpu(Context &context,
                                      const int3 res,
                                      const int virtual_res,
                                      gpu::Texture *vel_tex,
                                      const float dt,
                                      const float f_mult,
                                      const float t_mult,
                                      const float temp_cool,
                                      const bool maccormack,
                                      const int boundary_mode,
                                      const int ground_voxels,
                                      const int wall_mask,
                                      const bool use_cool,
                                      PyroVolumeData &vol)
{
  gpu::Shader *pack_sh = context.get_shader("compositor_pyro3d_advect_pack4");
  gpu::Shader *sl4_sh = context.get_shader("compositor_pyro3d_advect_sl_vec4");
  gpu::Shader *mc4_sh = context.get_shader("compositor_pyro3d_advect_maccormack_vec4");
  gpu::Shader *unpack_sh = context.get_shader("compositor_pyro3d_advect_unpack4");
  if (!pack_sh || !sl4_sh || !unpack_sh || !vel_tex) {
    return false;
  }

  FieldMut packed_src(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16_16_16_16, false));
  FieldMut packed_dst(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16_16_16_16, false));
  if (!packed_src->gpu_tex || !packed_dst->gpu_tex) {
    return false;
  }

  /* 1. Pack (density, temperature, fuel, flame) -> RGBA16F. */
  GPU_shader_bind(pack_sh);
  bind_tex(pack_sh, "f0_tx", tex_or_zero(vol.density, res, gpu::TextureFormat::SFLOAT_16));
  bind_tex(pack_sh, "f1_tx", tex_or_zero(vol.temperature, res, gpu::TextureFormat::SFLOAT_16));
  bind_tex(pack_sh, "f2_tx", tex_or_zero(vol.fuel, res, gpu::TextureFormat::SFLOAT_16));
  bind_tex(pack_sh, "f3_tx", tex_or_zero(vol.flame, res, gpu::TextureFormat::SFLOAT_16));
  bind_img(pack_sh, "packed_img", packed_src->gpu_tex);
  dispatch_field(pack_sh, res);

  const float vres_f = float(std::max(virtual_res, 1));
  const float inv_vres = 1.0f / vres_f;
  const float3 vel_scale(vres_f / float(std::max(res.x, 1)),
                         vres_f / float(std::max(res.y, 1)),
                         vres_f / float(std::max(res.z, 1)));

  auto run_sl4 = [&](gpu::Texture *in_tx, gpu::Texture *out_img, const float step_dt) {
    GPU_shader_bind(sl4_sh);
    const float vsd[4] = {vel_scale.x, vel_scale.y, vel_scale.z, step_dt};
    GPU_shader_uniform_4fv(sl4_sh, "vel_scale_dt", vsd);
    GPU_shader_uniform_1f(sl4_sh, "dissipation", 1.0f);
    GPU_shader_uniform_1i(sl4_sh, "boundary_mode", boundary_mode);
    GPU_shader_uniform_1i(sl4_sh, "ground_voxels", ground_voxels);
    GPU_shader_uniform_1i(sl4_sh, "wall_mask", wall_mask);
    GPU_shader_uniform_1f(sl4_sh, "inv_vres", inv_vres);
    bind_tex(sl4_sh, "field_tx", in_tx);
    bind_tex(sl4_sh, "velocity_tx", vel_tex);
    bind_img(sl4_sh, "out_img", out_img);
    dispatch_field(sl4_sh, res);
  };

  /* 2. Single RK2 / MacCormack trace across all 4 scalar channels simultaneously. */
  bool advected = false;
  if (maccormack && mc4_sh != nullptr) {
    FieldMut phi_hat(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16_16_16_16, false));
    if (phi_hat->gpu_tex) {
      run_sl4(packed_src->gpu_tex, phi_hat->gpu_tex, dt);

      GPU_shader_bind(mc4_sh);
      const float vsd[4] = {vel_scale.x, vel_scale.y, vel_scale.z, dt};
      GPU_shader_uniform_4fv(mc4_sh, "vel_scale_dt", vsd);
      GPU_shader_uniform_1f(mc4_sh, "dissipation", 1.0f);
      static const bool skip_empty = std::getenv("GTE_PYRO3D_FULL_CORRECTOR") == nullptr;
      GPU_shader_uniform_1i(mc4_sh, "skip_empty", int(vol.half_velocity && skip_empty));
      GPU_shader_uniform_1i(mc4_sh, "boundary_mode", boundary_mode);
      GPU_shader_uniform_1i(mc4_sh, "ground_voxels", ground_voxels);
      GPU_shader_uniform_1i(mc4_sh, "wall_mask", wall_mask);
      GPU_shader_uniform_1f(mc4_sh, "inv_vres", inv_vres);
      bind_tex(mc4_sh, "phi_src_tx", packed_src->gpu_tex);
      bind_tex(mc4_sh, "phi_hat_tx", phi_hat->gpu_tex);
      bind_tex(mc4_sh, "velocity_tx", vel_tex);
      bind_img(mc4_sh, "out_img", packed_dst->gpu_tex);
      dispatch_field(mc4_sh, res);
      advected = true;
    }
  }
  if (!advected) {
    run_sl4(packed_src->gpu_tex, packed_dst->gpu_tex, dt);
  }
  packed_src = FieldMut();

  /* 3. Unpack + fused differential radiative cooling. */
  FieldMut d_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
  FieldMut t_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
  FieldMut fu_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
  FieldMut fl_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
  if (!d_out->gpu_tex || !t_out->gpu_tex || !fu_out->gpu_tex || !fl_out->gpu_tex) {
    return false;
  }

  GPU_shader_bind(unpack_sh);
  const float dp[4] = {f_mult, t_mult, 1.0f, 1.0f};
  const float cp[4] = {temp_cool, dt, inv_vres, use_cool ? 1.0f : 0.0f};
  GPU_shader_uniform_4fv(unpack_sh, "damp_params", dp);
  GPU_shader_uniform_4fv(unpack_sh, "cool_params", cp);
  bind_tex(unpack_sh, "packed_tx", packed_dst->gpu_tex);
  bind_img(unpack_sh, "f0_img", d_out->gpu_tex);
  bind_img(unpack_sh, "f1_img", t_out->gpu_tex);
  bind_img(unpack_sh, "f2_img", fu_out->gpu_tex);
  bind_img(unpack_sh, "f3_img", fl_out->gpu_tex);
  dispatch_field(unpack_sh, res);

  if (vol.density) {
    vol.density = std::move(d_out);
  }
  if (vol.temperature) {
    vol.temperature = std::move(t_out);
  }
  if (vol.fuel) {
    vol.fuel = std::move(fu_out);
  }
  if (vol.flame) {
    vol.flame = std::move(fl_out);
  }
  return true;
}

static PyroField3DPtr advect_rgba_gpu(Context &context,
                                      const int3 res,
                                      const int virtual_res,
                                      const gpu::TextureFormat vel_fmt,
                                      gpu::Texture *src_tex,
                                      gpu::Texture *vel_tex,
                                      const float dt,
                                      const float dissipation,
                                      const bool maccormack,
                                      const int boundary_mode,
                                      const int ground_voxels,
                                      const int wall_mask)
{
  gpu::Shader *sl_sh = get_vel_shader(context, "compositor_pyro3d_advect_sl", vel_fmt);
  gpu::Shader *mc_sh = get_vel_shader(context, "compositor_pyro3d_advect_maccormack", vel_fmt);
  if (!sl_sh) {
    return nullptr;
  }

  FieldMut dst(new_gpu_field_raw(res, vel_fmt, false));
  if (!src_tex || !vel_tex || !dst->gpu_tex) {
    return nullptr;
  }

  const float vres_f = float(std::max(virtual_res, 1));
  const float inv_vres = 1.0f / vres_f;
  const float3 vel_scale(vres_f / float(std::max(res.x, 1)),
                         vres_f / float(std::max(res.y, 1)),
                         vres_f / float(std::max(res.z, 1)));

  auto run_sl = [&](gpu::Texture *in_tx, gpu::Texture *out_img, const float step_dt, const float diss) {
    if (!in_tx || !out_img) {
      return;
    }
    GPU_shader_bind(sl_sh);
    const float vsd[4] = {vel_scale.x, vel_scale.y, vel_scale.z, step_dt};
    GPU_shader_uniform_4fv(sl_sh, "vel_scale_dt", vsd);
    GPU_shader_uniform_1f(sl_sh, "dissipation", diss);
    GPU_shader_uniform_1i(sl_sh, "boundary_mode", boundary_mode);
    GPU_shader_uniform_1i(sl_sh, "ground_voxels", ground_voxels);
    GPU_shader_uniform_1i(sl_sh, "wall_mask", wall_mask);
    GPU_shader_uniform_1f(sl_sh, "inv_vres", inv_vres);
    bind_tex(sl_sh, "field_tx", in_tx);
    bind_tex(sl_sh, "velocity_tx", vel_tex);
    bind_img(sl_sh, "out_img", out_img);
    dispatch_field(sl_sh, res);
  };

  if (maccormack && mc_sh != nullptr) {
    FieldMut phi_hat(new_gpu_field_raw(res, vel_fmt, false));
    if (phi_hat->gpu_tex) {
      run_sl(src_tex, phi_hat->gpu_tex, dt, 1.0f);

      GPU_shader_bind(mc_sh);
      const float vsd[4] = {vel_scale.x, vel_scale.y, vel_scale.z, dt};
      GPU_shader_uniform_4fv(mc_sh, "vel_scale_dt", vsd);
      GPU_shader_uniform_1f(mc_sh, "dissipation", dissipation);
      GPU_shader_uniform_1i(mc_sh, "boundary_mode", boundary_mode);
      GPU_shader_uniform_1i(mc_sh, "ground_voxels", ground_voxels);
      GPU_shader_uniform_1i(mc_sh, "wall_mask", wall_mask);
      GPU_shader_uniform_1f(mc_sh, "inv_vres", inv_vres);
      bind_tex(mc_sh, "phi_src_tx", src_tex);
      bind_tex(mc_sh, "phi_hat_tx", phi_hat->gpu_tex);
      bind_tex(mc_sh, "velocity_tx", vel_tex);
      bind_img(mc_sh, "out_img", dst->gpu_tex);
      dispatch_field(mc_sh, res);
      return std::move(dst);
    }
  }

  run_sl(src_tex, dst->gpu_tex, dt, dissipation);
  return std::move(dst);
}

static bool solve_multigrid_gpu(Context &context,
                                const int3 res,
                                const int virtual_res,
                                const gpu::TextureFormat vel_fmt,
                                gpu::Texture *vel_in,
                                gpu::Texture *div_target,
                                gpu::Texture *vel_out,
                                const int vcycles,
                                const int boundary_mode,
                                const int ground_voxels,
                                const int wall_mask,
                                const int stencil_dir = 0,
                                const int frame_num = -1,
                                const int pass_idx = 0,
                                const int3 grid_origin = int3(0))
{
  gpu::Shader *div_sh = context.get_shader("compositor_pyro3d_mg_div");
  gpu::Shader *rb_sh = context.get_shader("compositor_pyro3d_mg_rbgs");
  gpu::Shader *coarse_sh = context.get_shader("compositor_pyro3d_mg_coarse_solve");
  gpu::Shader *res_sh = context.get_shader("compositor_pyro3d_mg_residual");
  gpu::Shader *rest_sh = context.get_shader("compositor_pyro3d_mg_restrict");
  gpu::Shader *prol_sh = context.get_shader("compositor_pyro3d_mg_prolong");
  gpu::Shader *grad_sh = get_vel_shader(context, "compositor_pyro3d_mg_grad", vel_fmt);
  gpu::Shader *dot_sh = context.get_shader("compositor_pyro3d_mg_pcg_dot");
  gpu::Shader *updp_sh = context.get_shader("compositor_pyro3d_mg_pcg_update_p");
  gpu::Shader *appa_sh = context.get_shader("compositor_pyro3d_mg_pcg_apply_a");
  gpu::Shader *updxr_sh = context.get_shader("compositor_pyro3d_mg_pcg_update_xr");
  if (!div_sh || !rb_sh || !res_sh || !rest_sh || !prol_sh || !grad_sh || !dot_sh || !updp_sh ||
      !appa_sh || !updxr_sh)
  {
    return false;
  }

  MGPyramid3DGPU &mg = get_mg_pyramid(res);
  const int num_levels = mg.levels.size();
  if (num_levels <= 0 || !mg.pcg_partial || !mg.pcg_scalars) {
    return false;
  }
  const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  const char *log_env = std::getenv("GTE_PYRO3D_LOG_DIV");
  const bool log_active = (log_env != nullptr && log_env[0] != '\0' && log_env[0] != '0');
  const bool log_all =
      (log_active && (log_env[0] == '2' || log_env[0] == 'a' || log_env[0] == 'A'));
  const bool should_log =
      log_active && (log_all || frame_num < 0 || frame_num == 0 || frame_num == 1 ||
                     frame_num == 4 || frame_num == 8 || frame_num == 16 || frame_num == 24 ||
                     frame_num == 40);

  const bool closed_neg_x = (boundary_mode != 0) && ((wall_mask & 1) != 0);
  const bool closed_pos_x = (boundary_mode != 0) && ((wall_mask & 2) != 0);
  const bool closed_neg_y = (ground_voxels > 0) ||
                            ((boundary_mode != 0) && ((wall_mask & 4) != 0));
  const bool closed_pos_y = (boundary_mode != 0) && ((wall_mask & 8) != 0);
  const bool closed_neg_z = (boundary_mode != 0) && ((wall_mask & 16) != 0);
  const bool closed_pos_z = (boundary_mode != 0) && ((wall_mask & 32) != 0);
  const bool all_closed = closed_neg_x && closed_pos_x && closed_neg_y && closed_pos_y &&
                          closed_neg_z && closed_pos_z;

  int open_buf_mask0 = 0;
  if (stencil_dir > 0) {
    if (!closed_pos_x && res.x >= 2) {
      open_buf_mask0 |= 1;
    }
    if (!closed_pos_y && res.y >= 2) {
      open_buf_mask0 |= 2;
    }
    if (!closed_pos_z && res.z >= 2) {
      open_buf_mask0 |= 4;
    }
  }
  else if (stencil_dir < 0) {
    if (!closed_neg_x && res.x >= 2) {
      open_buf_mask0 |= 8;
    }
    if (!closed_neg_y && ground_voxels <= 0 && res.y >= 2) {
      open_buf_mask0 |= 16;
    }
    if (!closed_neg_z && res.z >= 2) {
      open_buf_mask0 |= 32;
    }
  }

  const int active_x = std::max(
      res.x - (((open_buf_mask0 & 1) != 0) ? 1 : 0) - (((open_buf_mask0 & 8) != 0) ? 1 : 0), 0);
  const int active_y = std::max(res.y - std::max(ground_voxels, 0) -
                                    (((open_buf_mask0 & 2) != 0) ? 1 : 0) -
                                    (((open_buf_mask0 & 16) != 0) ? 1 : 0),
                                0);
  const int active_z = std::max(
      res.z - (((open_buf_mask0 & 4) != 0) ? 1 : 0) - (((open_buf_mask0 & 32) != 0) ? 1 : 0), 0);
  const int64_t active_fluid_count = int64_t(active_x) * int64_t(active_y) * int64_t(active_z);
  if (active_fluid_count <= 0) {
    GPU_texture_clear(vel_out, GPU_DATA_FLOAT, zero);
    pyro_image_barrier();
    return true;
  }
  const float inv_active_count = 1.0f / float(active_fluid_count);

  auto bind_ssbo = [&](gpu::Shader *sh, const char *name, gpu::StorageBuf *ssbo) {
    const int slot = GPU_shader_get_ssbo_binding(sh, name);
    if (slot >= 0 && ssbo != nullptr) {
      GPU_storagebuf_bind(ssbo, slot);
    }
  };
  auto dispatch3d_ssbo = [&](gpu::Shader *sh,
                             const int3 size,
                             gpu::StorageBuf *ssbo,
                             gpu::StorageBuf *ind_buf = nullptr) {
    if (ind_buf != nullptr) {
      GPU_compute_dispatch_indirect(sh, ind_buf);
    }
    else {
      GPU_compute_dispatch(sh,
                           uint((size.x + 7) / 8),
                           uint((size.y + 3) / 4),
                           uint((size.z + 3) / 4));
    }
    GPU_storagebuf_unbind(ssbo);
    GPU_texture_unbind_all();
    GPU_texture_image_unbind_all();
    GPU_shader_unbind();
    pyro_image_barrier();
  };
  auto dispatch3d_ind = [&](gpu::Shader *sh, const int3 size, gpu::StorageBuf *ind_buf,
                            const bool fine = false, const bool half = false, const int level = 0) {
    const bool field = sh == rb_sh || sh == res_sh || sh == prol_sh || sh == rest_sh;
    if (field) {
      GPU_shader_uniform_1i(sh, "brick_level", level);
    }
    const bool sparse = field && dispatch_bricks(sh, fine, half, level);
    if (!sparse && ind_buf != nullptr) {
      GPU_compute_dispatch_indirect(sh, ind_buf);
    }
    else if (!sparse) {
      GPU_compute_dispatch(sh,
                           uint((size.x + 7) / 8),
                           uint((size.y + 3) / 4),
                           uint((size.z + 3) / 4));
    }
    if (field) {
      unbind_bricks(sparse);
    }
    GPU_texture_unbind_all();
    GPU_texture_image_unbind_all();
    GPU_shader_unbind();
    pyro_image_barrier();
  };
  const int gx_dot = (res.x + 7) / 8;
  const int gy_dot = (res.y + 7) / 8;
  const int gz_dot = (res.z + 7) / 8;
  const uint32_t init_full[4] = {
      uint32_t((res.x + 7) / 8), uint32_t((res.y + 3) / 4), uint32_t((res.z + 3) / 4), 0u};
  const uint32_t init_rbgs[4] = {uint32_t((((res.x + 1) / 2) + 7) / 8),
                                 uint32_t((res.y + 3) / 4),
                                 uint32_t((res.z + 3) / 4),
                                 0u};
  const uint32_t init_dot0[4] = {uint32_t(gx_dot), uint32_t(gy_dot), uint32_t(gz_dot), 0u};
  const uint32_t init_dot1[4] = {1u, 1u, 1u, 0u};
  if (mg.ind_full && mg.ind_rbgs && mg.ind_dot0 && mg.ind_dot1) {
    GPU_storagebuf_update(mg.ind_full, init_full);
    GPU_storagebuf_update(mg.ind_rbgs, init_rbgs);
    GPU_storagebuf_update(mg.ind_dot0, init_dot0);
    GPU_storagebuf_update(mg.ind_dot1, init_dot1);
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_COMMAND |
                       GPU_BARRIER_BUFFER_UPDATE);
  }
  static const float pcg_tol_sq = []() {
    if (const char *e = std::getenv("GTE_PYRO3D_PCG_TOL_SQ")) {
      const float v = float(std::atof(e));
      if (v > 0.0f) {
        return v;
      }
    }
    return 1e-7f;
  }();
  auto gpu_dot = [&](gpu::Texture *a_tx,
                     gpu::Texture *b_tx,
                     const int target_slot,
                     const int iter,
                     const int sum_mode = 0,
                     const bool use_ind = false) {
    GPU_shader_bind(dot_sh);
    GPU_shader_uniform_1i(dot_sh, "num_partials", mg.pcg_num_partials);
    GPU_shader_uniform_1i(dot_sh, "target_slot", target_slot);
    GPU_shader_uniform_1i(dot_sh, "iter", iter);
    GPU_shader_uniform_1i(dot_sh, "sum_mode", sum_mode);
    GPU_shader_uniform_1i(dot_sh, "ground_voxels", ground_voxels);
    GPU_shader_uniform_1i(dot_sh, "open_buf_mask", open_buf_mask0);
    GPU_shader_uniform_1f(dot_sh, "inv_active_count", inv_active_count);
    GPU_shader_uniform_1f(dot_sh, "pcg_tol_sq", pcg_tol_sq);
    bind_tex(dot_sh, "a_tx", a_tx);
    bind_tex(dot_sh, "b_tx", b_tx);
    bind_ssbo(dot_sh, "pcg_partial", mg.pcg_partial);
    bind_ssbo(dot_sh, "pcg_scalars", mg.pcg_scalars);
    bind_ssbo(dot_sh, "ind_full", mg.ind_full);
    bind_ssbo(dot_sh, "ind_rbgs", mg.ind_rbgs);
    bind_ssbo(dot_sh, "ind_dot0", mg.ind_dot0);
    bind_ssbo(dot_sh, "ind_dot1", mg.ind_dot1);

    GPU_shader_uniform_1i(dot_sh, "stage", 0);
    if (use_ind && mg.ind_dot0) {
      GPU_compute_dispatch_indirect(dot_sh, mg.ind_dot0);
    }
    else {
      GPU_compute_dispatch(dot_sh, uint(gx_dot), uint(gy_dot), uint(gz_dot));
    }
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

    GPU_shader_uniform_1i(dot_sh, "stage", 1);
    if (use_ind && mg.ind_dot1) {
      GPU_compute_dispatch_indirect(dot_sh, mg.ind_dot1);
    }
    else {
      GPU_compute_dispatch(dot_sh, 1u, 1u, 1u);
    }

    GPU_storagebuf_unbind(mg.pcg_partial);
    GPU_storagebuf_unbind(mg.pcg_scalars);
    GPU_storagebuf_unbind(mg.ind_full);
    GPU_storagebuf_unbind(mg.ind_rbgs);
    GPU_storagebuf_unbind(mg.ind_dot0);
    GPU_storagebuf_unbind(mg.ind_dot1);
    GPU_texture_unbind_all();
    GPU_shader_unbind();
    pyro_ssbo_barrier();
  };

  auto project_zero_mean = [&](gpu::Texture *img_tex) {
    if (!all_closed) {
      return;
    }
    gpu::Texture *zero_f32 = get_zero_tex3d(res, gpu::TextureFormat::SFLOAT_32);
    gpu_dot(img_tex, zero_f32, 5, 0, 1);
    GPU_shader_bind(updp_sh);
    GPU_shader_uniform_1i(updp_sh, "mode", 1);
    GPU_shader_uniform_1i(updp_sh, "ground_voxels", ground_voxels);
    GPU_shader_uniform_1i(updp_sh, "open_buf_mask", open_buf_mask0);
    bind_tex(updp_sh, "z_tx", zero_f32);
    bind_ssbo(updp_sh, "pcg_scalars", mg.pcg_scalars);
    bind_img(updp_sh, "p_img", img_tex);
    dispatch3d_ssbo(updp_sh, res, mg.pcg_scalars);
  };

  /* Direct geometric multigrid keeps fine-grid divergence and gradient.
   * Closed domains still need the null-space treatment in the PCG solver. */
  const bool direct_mg = vcycles < 0 && !all_closed && num_levels > 1;
  static const bool sparse_pressure = std::getenv("GTE_PYRO3D_BOX_PRESSURE") == nullptr;
  const bool brick_mg = direct_mg && runtime_cache().bricks.active && sparse_pressure &&
                        num_levels >= 3 && (res.x % 8 == 0 && res.y % 8 == 0 && res.z % 8 == 0);
  if (brick_mg) {
    GPU_texture_clear(mg.pcg_x ? mg.pcg_x : mg.levels[0].p_a, GPU_DATA_FLOAT, zero);
    GPU_texture_clear(mg.levels[0].res, GPU_DATA_FLOAT, zero);
    GPU_texture_clear(mg.levels[0].rhs, GPU_DATA_FLOAT, zero);
    for (int level = 1; level <= 2; level++) {
      GPU_texture_clear(mg.levels[level].p_a, GPU_DATA_FLOAT, zero);
      GPU_texture_clear(mg.levels[level].res, GPU_DATA_FLOAT, zero);
      GPU_texture_clear(mg.levels[level].rhs, GPU_DATA_FLOAT, zero);
    }
    pyro_image_barrier();
  }
  /* A direct V-cycle needs only its native fine-grid pressure. Allocate both
   * extra PCG fields only when the Krylov solver actually runs. */
  if (!direct_mg) {
    if (!mg.pcg_x) {
      mg.warm_valid = false;
      mg.pcg_x = create_tex3d_internal(res, gpu::TextureFormat::SFLOAT_32, false, "pyro3d_pcg_x");
    }
    if (!mg.pcg_p) {
      mg.pcg_p = create_tex3d_internal(res, gpu::TextureFormat::SFLOAT_32, false, "pyro3d_pcg_p");
    }
    if (!mg.pcg_x || !mg.pcg_p) {
      return false;
    }
  }
  static const bool cold = std::getenv("GTE_PYRO3D_COLD_MG") != nullptr;
  static const bool filter_enabled = std::getenv("GTE_PYRO3D_POINT_TRANSFER") == nullptr;
  const bool filter_transfer = direct_mg && filter_enabled;
  const int direct_cycles = std::clamp(-vcycles, 1, 8);
  /* 1. Compute SPD RHS (target_div - div_v) at fine level 0 and zero initial PCG state. */
  {
    PerfScoped _p_div(&g_perf_stats.mg_div_ms);
    GPU_shader_bind(div_sh);
    GPU_shader_uniform_1i(div_sh, "boundary_mode", boundary_mode);
    GPU_shader_uniform_1i(div_sh, "ground_voxels", ground_voxels);
    GPU_shader_uniform_1f(div_sh, "cell_h", 1.0f / float(std::max(virtual_res, 1)));
    GPU_shader_uniform_1i(div_sh, "stencil_dir", stencil_dir);
    GPU_shader_uniform_1i(div_sh, "wall_mask", wall_mask);
    GPU_shader_uniform_1i(div_sh, "open_buf_mask", open_buf_mask0);
    bind_tex(div_sh, "velocity_tx", vel_in);
    bind_tex(div_sh, "div_tx", div_target);
    bind_img(div_sh, "rhs_img", mg.levels[0].rhs);
    dispatch_field(div_sh, res, brick_mg);

    if (!direct_mg) {
      GPU_texture_clear(mg.pcg_p, GPU_DATA_FLOAT, zero);
      GPU_storagebuf_clear_to_zero(mg.pcg_scalars);
      GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH |
                         GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_BUFFER_UPDATE);
    }
  }

  const bool use_warm = mg.warm_valid && (mg.warm_origin == grid_origin) &&
                        (mg.warm_dir == stencil_dir) && !all_closed;
  if (!direct_mg && !use_warm) {
    GPU_texture_clear(mg.pcg_x, GPU_DATA_FLOAT, zero);
    pyro_image_barrier();
  }

  struct DivStats {
    double mean_all = 0.0;
    double max_all = 0.0;
    double l2_all = 0.0;
    double mean_int = 0.0;
    double max_int = 0.0;
    double l2_int = 0.0;
    int nan_count = 0;
  };
  const auto is_open_buf_cell = [&](const int x, const int y, const int z) {
    return open_buf_mask0 != 0 &&
           (((open_buf_mask0 & 1) != 0 && x == res.x - 1) ||
            ((open_buf_mask0 & 2) != 0 && y == res.y - 1) ||
            ((open_buf_mask0 & 4) != 0 && z == res.z - 1) ||
            ((open_buf_mask0 & 8) != 0 && x == 0) ||
            ((open_buf_mask0 & 16) != 0 && y == 0) ||
            ((open_buf_mask0 & 32) != 0 && z == 0));
  };
  const int active_x_beg = ((open_buf_mask0 & 8) != 0) ? 1 : 0;
  const int active_y_beg = ((open_buf_mask0 & 16) != 0) ? 1 : 0;
  const int active_z_beg = ((open_buf_mask0 & 32) != 0) ? 1 : 0;
  const int active_x_end = res.x - 1 - (((open_buf_mask0 & 1) != 0) ? 1 : 0);
  const int active_y_end = res.y - 1 - (((open_buf_mask0 & 2) != 0) ? 1 : 0);
  const int active_z_end = res.z - 1 - (((open_buf_mask0 & 4) != 0) ? 1 : 0);

  auto eval_scalar_stats = [&](Span<float> data) -> DivStats {
    DivStats st;
    double sum_abs_all = 0.0, l2_sq_all = 0.0;
    double sum_abs_int = 0.0, l2_sq_int = 0.0;
    int64_t cnt_all = 0, cnt_int = 0;
    for (int z = 0; z < res.z; z++) {
      for (int y = 0; y < res.y; y++) {
        if (ground_voxels > 0 && y < ground_voxels) {
          continue;
        }
        for (int x = 0; x < res.x; x++) {
          if (is_open_buf_cell(x, y, z)) {
            continue;
          }
          const size_t idx = (size_t(z) * size_t(res.y) + size_t(y)) * size_t(res.x) + size_t(x);
          const float v = data[idx];
          if (!std::isfinite(v)) {
            st.nan_count++;
            continue;
          }
          const double av = std::abs(double(v));
          sum_abs_all += av;
          l2_sq_all += av * av;
          st.max_all = std::max(st.max_all, av);
          cnt_all++;

          bool is_interior = true;
          if ((x == active_x_beg && !closed_neg_x) || (x == active_x_end && !closed_pos_x) ||
              (y == active_y_beg && ground_voxels <= 0 && !closed_neg_y) ||
              (y == active_y_end && !closed_pos_y) || (z == active_z_beg && !closed_neg_z) ||
              (z == active_z_end && !closed_pos_z))
          {
            is_interior = false;
          }
          if (is_interior) {
            sum_abs_int += av;
            l2_sq_int += av * av;
            st.max_int = std::max(st.max_int, av);
            cnt_int++;
          }
        }
      }
    }
    st.mean_all = (cnt_all > 0) ? (sum_abs_all / double(cnt_all)) : 0.0;
    st.l2_all = std::sqrt(l2_sq_all);
    st.mean_int = (cnt_int > 0) ? (sum_abs_int / double(cnt_int)) : 0.0;
    st.l2_int = std::sqrt(l2_sq_int);
    return st;
  };

  DivStats stats_before;
  if (should_log) {
    GPU_finish();
    const size_t total = size_t(res.x) * size_t(res.y) * size_t(res.z);
    Vector<float> r_before(total, 0.0f);
    GPU_texture_read(mg.levels[0].rhs, GPU_DATA_FLOAT, 0, r_before.data());
    stats_before = eval_scalar_stats(r_before);
  }

  /* Pure-Neumann closed domain has 1D constant nullspace: project RHS onto range(A). */
  if (all_closed) {
    project_zero_mean(mg.levels[0].rhs);
  }

  /* Pressure warm-start: reuse previous substep's mg.pcg_x and form initial residual
   * r_0 = b - A * x_0 so PCG converges in 2-4 iterations instead of 7-8. */
  if (!direct_mg && use_warm) {
    GPU_shader_bind(appa_sh);
    GPU_shader_uniform_1i(appa_sh, "boundary_mode", boundary_mode);
    GPU_shader_uniform_1i(appa_sh, "ground_voxels", ground_voxels);
    GPU_shader_uniform_1i(appa_sh, "wall_mask", wall_mask);
    GPU_shader_uniform_1i(appa_sh, "open_buf_mask", open_buf_mask0);
    bind_tex(appa_sh, "p_tx", mg.pcg_x);
    bind_img(appa_sh, "ap_img", mg.levels[0].res);
    dispatch3d(appa_sh, res);

    GPU_shader_bind(updp_sh);
    GPU_shader_uniform_1i(updp_sh, "mode", 2);
    GPU_shader_uniform_1i(updp_sh, "ground_voxels", ground_voxels);
    GPU_shader_uniform_1i(updp_sh, "open_buf_mask", open_buf_mask0);
    bind_tex(updp_sh, "z_tx", mg.levels[0].res);
    bind_ssbo(updp_sh, "pcg_scalars", mg.pcg_scalars);
    bind_img(updp_sh, "p_img", mg.levels[0].rhs);
    dispatch3d_ssbo(updp_sh, res, mg.pcg_scalars);
  }

  /* 2. Symmetric RBGS smoother & SPD V-cycle preconditioner (z = M^{-1} r). */
  Vector<int> level_gv(num_levels, 0);
  level_gv[0] = std::max(ground_voxels, 0);
  for (int l = 1; l < num_levels; l++) {
    level_gv[l] = level_gv[l - 1] / 2;
  }

  auto level_bc = [&](const int l, int &r_gv, int &r_bmode, int &r_wmask, int &r_obmask) {
    r_gv = level_gv[l];
    r_bmode = boundary_mode;
    r_wmask = wall_mask;
    r_obmask = (l == 0) ? open_buf_mask0 : 0;
    if (ground_voxels > 0 && r_gv == 0) {
      /* Preserve ONLY the solid ground -Y Neumann BC (bit 4) on coarse levels where
       * ground_voxels shifts to 0 via floor division. */
      r_wmask = (boundary_mode != 0 ? wall_mask : 0) | 4;
      r_bmode = 1;
    }
  };

  static const bool prune = std::getenv("GTE_PYRO3D_FULL_SWEEPS") == nullptr;
  const bool red_only = direct_mg && prune;
  bool red_solved = false;
  /* Select the indirect dispatch args buffer for level `l` when MG-PCG early-out
   * is active: level 0 uses exact fine args, levels >= 1 reuse ind_dot0 (which
   * always covers >= level-1 workgroups and zeroes on convergence), and the
   * single-workgroup coarse solver uses ind_dot1. */
  auto ind_for_level = [&](const int level, const bool rbgs, const bool use_ind) -> gpu::StorageBuf * {
    if (!use_ind) {
      return nullptr;
    }
    if (level == 0) {
      return rbgs ? mg.ind_rbgs : mg.ind_full;
    }
    return mg.ind_dot0;
  };
  auto rbgs_sweep = [&](const int l,
                        const int sweeps,
                        const float omega,
                        const bool reverse,
                        const bool use_ind = false,
                        const bool zero_init = false) {
    PerfScoped _p_rb(&g_perf_stats.mg_rbgs_ms, false);
    MGLevel3DGPU &lvl = mg.levels[l];
    int gv_l = 0, bm_l = 0, wm_l = 0, obm_l = 0;
    level_bc(l, gv_l, bm_l, wm_l, obm_l);
    const int p0 = reverse ? 2 : (zero_init ? 3 : 1);
    const int p1 = reverse ? 1 : 2;
    const int3 launch_sz((lvl.size.x + 1) / 2, lvl.size.y, lvl.size.z);
    gpu::StorageBuf *ind_buf = ind_for_level(l, true, use_ind);

    GPU_shader_bind(rb_sh);
    GPU_shader_uniform_1f(rb_sh, "omega", omega);
    GPU_shader_uniform_1i(rb_sh, "boundary_mode", bm_l);
    GPU_shader_uniform_1i(rb_sh, "ground_voxels", gv_l);
    GPU_shader_uniform_1i(rb_sh, "wall_mask", wm_l);
    GPU_shader_uniform_1i(rb_sh, "open_buf_mask", obm_l);
    GPU_shader_uniform_1i(rb_sh, "brick_level", l);
    bind_tex(rb_sh, "rhs_tx", lvl.rhs);
    bind_img(rb_sh, "pressure_img", lvl.p_a);
    PyroBrickDispatch &bricks = runtime_cache().bricks;
    const bool sparse = brick_mg && bricks.active;
    gpu::StorageBuf *brick_list = sparse ? bricks.list : bricks.dense_buffer();
    GPU_storagebuf_bind(brick_list, GPU_shader_get_ssbo_binding(rb_sh, "pyro_blocks"));
    gpu::StorageBuf *brick_args = (l == 2) ? bricks.coarse :
                                  (l == 1) ? bricks.small : bricks.half;

    for (int s = 0; s < sweeps; s++) {
      const int cur_p0 = (s == 0) ? p0 : (reverse ? 2 : 1);
      for (const int phase : {cur_p0, p1}) {
        /* A reverse unit-weight sweep ends on red. Until black or the RHS
         * changes, a repeated red update on the same fine grid is redundant. */
        if (red_solved && l == 0 && !reverse && s == 0 && phase == 1) {
          continue;
        }
        GPU_shader_uniform_1i(rb_sh, "rb_phase", phase);
        if (sparse) {
          GPU_compute_dispatch_indirect(rb_sh, brick_args);
        }
        else if (ind_buf != nullptr) {
          GPU_compute_dispatch_indirect(rb_sh, ind_buf);
        }
        else {
          GPU_compute_dispatch(rb_sh,
                               uint((launch_sz.x + 7) / 8),
                               uint((launch_sz.y + 3) / 4),
                               uint((launch_sz.z + 3) / 4));
        }
        pyro_image_barrier();
      }
    }

    GPU_storagebuf_unbind(brick_list);
    GPU_texture_unbind_all();
    GPU_texture_image_unbind_all();
    GPU_shader_unbind();
  };

  /* A sudden source impulse invalidates the previous pressure. Let the
   * first projection during ignition start from zero. */
  bool reuse_fine = direct_mg && !brick_mg && use_warm && !cold && frame_num > 4;
  auto vcycle_spd = [&](auto &self, const int l, const bool use_ind) -> void {
    MGLevel3DGPU &lvl = mg.levels[l];
    int gv_l = 0, bm_l = 0, wm_l = 0, obm_l = 0;
    level_bc(l, gv_l, bm_l, wm_l, obm_l);

    if (brick_mg && l == 2) {
      /* Continue solving on the restricted support instead of moving
       * residuals into the unoccupied cells of a dense global grid. */
      rbgs_sweep(l, 1, 1.0f, false, false, true);
      rbgs_sweep(l, 5, 1.39f, false);
      return;
    }
    if (l >= num_levels - 1) {
      if (coarse_sh && lvl.size.x <= 8 && lvl.size.y <= 8 && lvl.size.z <= 8) {
        PerfScoped _p_rb(&g_perf_stats.mg_rbgs_ms, false);
        GPU_shader_bind(coarse_sh);
        GPU_shader_uniform_1f(coarse_sh, "omega", 1.0f);
        GPU_shader_uniform_1i(coarse_sh, "rb_phase", 8);
        GPU_shader_uniform_1i(coarse_sh, "boundary_mode", bm_l);
        GPU_shader_uniform_1i(coarse_sh, "ground_voxels", gv_l);
        GPU_shader_uniform_1i(coarse_sh, "wall_mask", wm_l);
        GPU_shader_uniform_1i(coarse_sh, "open_buf_mask", obm_l);
        bind_tex(coarse_sh, "rhs_tx", lvl.rhs);
        bind_img(coarse_sh, "pressure_img", lvl.p_a);
        if (use_ind && mg.ind_dot1) {
          GPU_compute_dispatch_indirect(coarse_sh, mg.ind_dot1);
        }
        else {
          GPU_compute_dispatch(coarse_sh, 1u, 1u, 1u);
        }
        GPU_texture_unbind_all();
        GPU_texture_image_unbind_all();
        GPU_shader_unbind();
        pyro_image_barrier();
      }
      else if (use_ind) {
        rbgs_sweep(l, 1, 1.0f, false, true, true);
        rbgs_sweep(l, 3, 1.0f, false, true, false);
        rbgs_sweep(l, 4, 1.0f, true, true, false);
      }
      else {
        GPU_texture_clear(lvl.p_a, GPU_DATA_FLOAT, zero);
        pyro_image_barrier();
        rbgs_sweep(l, 4, 1.0f, false);
        rbgs_sweep(l, 4, 1.0f, true);
      }
      return;
    }

    /* Zero-init pre-smooth skips GPU_texture_clear(lvl.p_a) and 7 reads/voxel on red sweep. */
    rbgs_sweep(l, 1, 1.0f, false, use_ind, !(l == 0 && reuse_fine));

    /* Residual */
    {
      PerfScoped _p_rrp(&g_perf_stats.mg_res_rest_prol_ms, false);
      GPU_shader_bind(res_sh);
      GPU_shader_uniform_1i(res_sh, "boundary_mode", bm_l);
      GPU_shader_uniform_1i(res_sh, "ground_voxels", gv_l);
      GPU_shader_uniform_1i(res_sh, "wall_mask", wm_l);
      GPU_shader_uniform_1i(res_sh, "open_buf_mask", obm_l);
      bind_tex(res_sh, "pressure_tx", lvl.p_a);
      bind_tex(res_sh, "rhs_tx", lvl.rhs);
      bind_img(res_sh, "residual_img", lvl.res);
      dispatch3d_ind(res_sh, lvl.size, ind_for_level(l, false, use_ind), brick_mg, false, l);

      /* Restrict -> level l + 1 (0.5 matches 4x4x4 P^T * A_f * P ~= 2 A_c) */
      MGLevel3DGPU &nxt = mg.levels[l + 1];
      GPU_shader_bind(rest_sh);
      GPU_shader_uniform_1f(rest_sh, "rhs_scale", 0.5f);
      GPU_shader_uniform_1i(rest_sh, "boundary_mode", bm_l);
      GPU_shader_uniform_1i(rest_sh, "ground_voxels", gv_l);
      GPU_shader_uniform_1i(rest_sh, "wall_mask", wm_l);
      GPU_shader_uniform_1i(rest_sh, "open_buf_mask", obm_l);
      GPU_shader_uniform_1i(rest_sh, "coarse_gv", level_gv[l + 1]);
      GPU_shader_uniform_1i(rest_sh, "filter_transfer", int(filter_transfer));
      bind_tex(rest_sh, "fine_tx", lvl.res);
      bind_img(rest_sh, "coarse_img", nxt.rhs);
      dispatch3d_ind(rest_sh, nxt.size, ind_for_level(l + 1, false, use_ind), brick_mg, false, l + 1);
    }

    self(self, l + 1, use_ind);

    /* Prolong & correct in-place */
    {
      PerfScoped _p_rrp(&g_perf_stats.mg_res_rest_prol_ms, false);
      MGLevel3DGPU &nxt = mg.levels[l + 1];
      GPU_shader_bind(prol_sh);
      GPU_shader_uniform_1f(prol_sh, "alpha", 1.0f);
      GPU_shader_uniform_1i(prol_sh, "boundary_mode", bm_l);
      GPU_shader_uniform_1i(prol_sh, "ground_voxels", gv_l);
      GPU_shader_uniform_1i(prol_sh, "wall_mask", wm_l);
      GPU_shader_uniform_1i(prol_sh, "open_buf_mask", obm_l);
      GPU_shader_uniform_1i(prol_sh, "coarse_gv", level_gv[l + 1]);
      GPU_shader_uniform_1i(prol_sh, "filter_transfer", int(filter_transfer));
      GPU_shader_uniform_1i(prol_sh, "red_only", int(red_only));
      bind_tex(prol_sh, "coarse_tx", nxt.p_a);
      bind_img(prol_sh, "out_fine_img", lvl.p_a);
      /* The post-smoother overwrites black from red without reading old black.
       * The seven-point stencil has no same-colour dependencies. */
      int3 launch = lvl.size;
      if (red_only) {
        launch.x = (launch.x + 1) / 2;
      }
      dispatch3d_ind(prol_sh, launch, ind_for_level(l, false, use_ind), brick_mg, red_only, l);
    }

    rbgs_sweep(l, 1, 1.0f, true, use_ind);
  };

  /* 3. Zero-stall GPU MG-PCG with device-side residual early-stop via indirect dispatch. */
  const int64_t tdr_vox = int64_t(res.x) * res.y * res.z;
  const int pcg_iters = direct_mg ? 0 : std::clamp(vcycles < 0 ? direct_cycles * 3 + 2 : vcycles, 1, 16);
  if (direct_mg) {
    /* Reuse pressure only on matching grids. Coarse corrections always start at zero. */
    if (mg.pcg_x) {
      std::swap(mg.pcg_x, mg.levels[0].p_a);
    }
    for (int cycle = 0; cycle < direct_cycles; cycle++) {
      vcycle_spd(vcycle_spd, 0, false);
      reuse_fine = true;
      red_solved = red_only;
    }
    /* Finish with a fine-grid red/black relaxation to reduce local residuals. */
    static const bool relax = std::getenv("GTE_PYRO3D_SKIP_RELAX") == nullptr;
    if (brick_mg) {
      red_solved = false;
      rbgs_sweep(0, 1, 1.16f, false);
    }
    else if (relax) {
      rbgs_sweep(0, 1, 1.13f, false);
    }
    if (mg.pcg_x) {
      std::swap(mg.pcg_x, mg.levels[0].p_a);
    }
  }
  for (int iter = 0; iter < pcg_iters; iter++) {
    const bool use_ind_v = (iter >= 2);
    const bool use_ind_step = (iter >= 1);
    vcycle_spd(vcycle_spd, 0, use_ind_v);
    {
      PerfScoped _p_pcg(&g_perf_stats.mg_pcg_ops_ms, false);
      if (all_closed) {
        project_zero_mean(mg.levels[0].p_a);
      }

      gpu_dot(mg.levels[0].rhs, mg.levels[0].p_a, 0, iter, 0, use_ind_v);

      GPU_shader_bind(updp_sh);
      GPU_shader_uniform_1i(updp_sh, "mode", 0);
      GPU_shader_uniform_1i(updp_sh, "ground_voxels", ground_voxels);
      GPU_shader_uniform_1i(updp_sh, "open_buf_mask", open_buf_mask0);
      bind_tex(updp_sh, "z_tx", mg.levels[0].p_a);
      bind_ssbo(updp_sh, "pcg_scalars", mg.pcg_scalars);
      bind_img(updp_sh, "p_img", mg.pcg_p);
      dispatch3d_ssbo(updp_sh, res, mg.pcg_scalars, use_ind_step ? mg.ind_full : nullptr);

      GPU_shader_bind(appa_sh);
      GPU_shader_uniform_1i(appa_sh, "boundary_mode", boundary_mode);
      GPU_shader_uniform_1i(appa_sh, "ground_voxels", ground_voxels);
      GPU_shader_uniform_1i(appa_sh, "wall_mask", wall_mask);
      GPU_shader_uniform_1i(appa_sh, "open_buf_mask", open_buf_mask0);
      bind_tex(appa_sh, "p_tx", mg.pcg_p);
      bind_img(appa_sh, "ap_img", mg.levels[0].res);
      dispatch3d_ind(appa_sh, res, use_ind_step ? mg.ind_full : nullptr);

      gpu_dot(mg.pcg_p, mg.levels[0].res, 2, iter, 0, use_ind_step);

      GPU_shader_bind(updxr_sh);
      bind_tex(updxr_sh, "p_tx", mg.pcg_p);
      bind_tex(updxr_sh, "ap_tx", mg.levels[0].res);
      bind_ssbo(updxr_sh, "pcg_scalars", mg.pcg_scalars);
      bind_img(updxr_sh, "x_img", mg.pcg_x);
      bind_img(updxr_sh, "r_img", mg.levels[0].rhs);
      dispatch3d_ssbo(updxr_sh, res, mg.pcg_scalars, use_ind_step ? mg.ind_full : nullptr);
    }

    if (tdr_vox >= 25000000LL && ((iter & 1) == 1)) {
      GPU_flush();
    }

    if (log_all && (frame_num == 16 || frame_num == 40) && pass_idx == 1) {
      GPU_finish();
      GPU_storagebuf_sync_to_host(mg.pcg_scalars);
      float sc[8] = {};
      GPU_storagebuf_read(mg.pcg_scalars, sc);
      std::fprintf(stderr,
                   "  [PCG it=%d res=%dx%dx%d] rz=%.6e old=%.6e pAp=%.6e beta=%.6e alpha=%.6e\n",
                   iter,
                   res.x,
                   res.y,
                   res.z,
                   sc[0],
                   sc[1],
                   sc[2],
                   sc[3],
                   sc[4]);
    }
  }

  mg.warm_valid = !all_closed;
  mg.warm_origin = grid_origin;
  mg.warm_dir = stencil_dir;

  gpu::Texture *pressure = mg.pcg_x ? mg.pcg_x : mg.levels[0].p_a;
  DivStats stats_pcg;
  double max_p = 0.0;
  int nan_p = 0;
  if (should_log) {
    GPU_finish();
    const size_t total = size_t(res.x) * size_t(res.y) * size_t(res.z);
    if (direct_mg) {
      GPU_shader_bind(appa_sh);
      GPU_shader_uniform_1i(appa_sh, "boundary_mode", boundary_mode);
      GPU_shader_uniform_1i(appa_sh, "ground_voxels", ground_voxels);
      GPU_shader_uniform_1i(appa_sh, "wall_mask", wall_mask);
      GPU_shader_uniform_1i(appa_sh, "open_buf_mask", open_buf_mask0);
      bind_tex(appa_sh, "p_tx", pressure);
      bind_img(appa_sh, "ap_img", mg.levels[0].res);
      dispatch3d(appa_sh, res);
    }
    Vector<float> r_after(total, 0.0f);
    Vector<float> p_vals(total, 0.0f);
    GPU_texture_read(mg.levels[0].rhs, GPU_DATA_FLOAT, 0, r_after.data());
    GPU_texture_read(pressure, GPU_DATA_FLOAT, 0, p_vals.data());
    if (direct_mg) {
      GPU_texture_read(mg.levels[0].res, GPU_DATA_FLOAT, 0, p_vals.data());
      for (size_t i = 0; i < total; i++) {
        r_after[i] -= p_vals[i];
      }
      GPU_texture_read(pressure, GPU_DATA_FLOAT, 0, p_vals.data());
    }
    stats_pcg = eval_scalar_stats(r_after);
    for (size_t i = 0; i < total; i++) {
      if (!std::isfinite(p_vals[i])) {
        nan_p++;
      }
      else {
        max_p = std::max(max_p, std::abs(double(p_vals[i])));
      }
    }
  }

  /* 4. Final pressure gradient subtraction. */
  {
    PerfScoped _p_grad(&g_perf_stats.mg_grad_ms);
    GPU_shader_bind(grad_sh);
    GPU_shader_uniform_1i(grad_sh, "boundary_mode", boundary_mode);
    GPU_shader_uniform_1i(grad_sh, "ground_voxels", ground_voxels);
    GPU_shader_uniform_1i(grad_sh, "stencil_dir", stencil_dir);
    GPU_shader_uniform_1i(grad_sh, "wall_mask", wall_mask);
    bind_tex(grad_sh, "velocity_tx", vel_in);
    bind_tex(grad_sh, "pressure_tx", pressure);
    bind_img(grad_sh, "velocity_img", vel_out);
    gpu::StorageBuf *flags = brick_mg ? runtime_cache().bricks.flags : get_bounds_ssbo(0);
    GPU_storagebuf_bind(flags, GPU_shader_get_ssbo_binding(grad_sh, "active_flags"));
    dispatch_field(grad_sh, res, brick_mg);
    GPU_storagebuf_unbind(flags);
  }

  if (should_log) {
    /* Recompute physical div_target - div(vel_out) on the actual projected velocity field. */
    GPU_shader_bind(div_sh);
    GPU_shader_uniform_1i(div_sh, "boundary_mode", boundary_mode);
    GPU_shader_uniform_1i(div_sh, "ground_voxels", ground_voxels);
    GPU_shader_uniform_1f(div_sh, "cell_h", 1.0f / float(std::max(virtual_res, 1)));
    GPU_shader_uniform_1i(div_sh, "stencil_dir", stencil_dir);
    GPU_shader_uniform_1i(div_sh, "wall_mask", wall_mask);
    GPU_shader_uniform_1i(div_sh, "open_buf_mask", open_buf_mask0);
    bind_tex(div_sh, "velocity_tx", vel_out);
    bind_tex(div_sh, "div_tx", div_target);
    bind_img(div_sh, "rhs_img", mg.levels[0].rhs);
    dispatch_field(div_sh, res, brick_mg);
    GPU_finish();

    const size_t total = size_t(res.x) * size_t(res.y) * size_t(res.z);
    Vector<float> div_after(total, 0.0f);
    Vector<float> vel_vals(total * 4, 0.0f);
    GPU_texture_read(mg.levels[0].rhs, GPU_DATA_FLOAT, 0, div_after.data());
    GPU_texture_read(vel_out, GPU_DATA_FLOAT, 0, vel_vals.data());
    const DivStats stats_phys = eval_scalar_stats(div_after);

    double max_v = 0.0;
    int nan_v = 0;
    for (size_t i = 0; i < total * 4; i++) {
      if (!std::isfinite(vel_vals[i])) {
        nan_v++;
      }
      else {
        max_v = std::max(max_v, std::abs(double(vel_vals[i])));
      }
    }

    const double ratio_pcg = (stats_before.l2_all > 1e-30) ?
                                 (stats_pcg.l2_all / stats_before.l2_all) :
                                 0.0;
    const double ratio_int = (stats_before.l2_int > 1e-30) ?
                                 (stats_phys.l2_int / stats_before.l2_int) :
                                 0.0;
    const double ratio_all = (stats_before.l2_all > 1e-30) ?
                                 (stats_phys.l2_all / stats_before.l2_all) :
                                 0.0;
    std::fprintf(
        stderr,
        "[Pyro3D DIV] f=%d pass=%d res=%dx%dx%d dir=%+d it=%d "
        "before(mean=%.6e max=%.6e l2=%.6e) "
        "after_pcg(mean=%.6e max=%.6e l2_ratio=%.6e) "
        "after_phys_int(mean=%.6e max=%.6e l2_ratio=%.6e) "
        "after_phys_all(mean=%.6e max=%.6e l2_ratio=%.6e) "
        "max_p=%.6e max_v=%.6e nan=(b:%d,r:%d,d:%d,p:%d,v:%d)\n",
        frame_num,
        pass_idx,
        res.x,
        res.y,
        res.z,
        stencil_dir,
        direct_mg ? direct_cycles : pcg_iters,
        stats_before.mean_all,
        stats_before.max_all,
        stats_before.l2_all,
        stats_pcg.mean_all,
        stats_pcg.max_all,
        ratio_pcg,
        stats_phys.mean_int,
        stats_phys.max_int,
        ratio_int,
        stats_phys.mean_all,
        stats_phys.max_all,
        ratio_all,
        max_p,
        max_v,
        stats_before.nan_count,
        stats_pcg.nan_count,
        stats_phys.nan_count,
        nan_p,
        nan_v);
    std::fflush(stderr);
  }
  return true;
}

static void solve_project_cpu(const int3 res,
                              const int virtual_res,
                              Span<float> vel_in,
                              Span<float> div_in,
                              Vector<float> &vel_out,
                              const int iterations,
                              const int boundary_mode,
                              const int ground_voxels,
                              const int wall_mask,
                              const int stencil_dir = +1,
                              const int frame_num = -1,
                              const int pass_idx = 0)
{
  const size_t total = size_t(res.x) * res.y * res.z;
  vel_out.reinitialize(total * 4);
  if (total == 0) {
    return;
  }
  const float cell_h = 1.0f / float(std::max(virtual_res, 1));

  const bool closed_neg_x = (boundary_mode != 0) && ((wall_mask & 1) != 0);
  const bool closed_pos_x = (boundary_mode != 0) && ((wall_mask & 2) != 0);
  const bool closed_neg_y = (ground_voxels > 0) ||
                            ((boundary_mode != 0) && ((wall_mask & 4) != 0));
  const bool closed_pos_y = (boundary_mode != 0) && ((wall_mask & 8) != 0);
  const bool closed_neg_z = (boundary_mode != 0) && ((wall_mask & 16) != 0);
  const bool closed_pos_z = (boundary_mode != 0) && ((wall_mask & 32) != 0);
  const bool all_closed = closed_neg_x && closed_pos_x && closed_neg_y && closed_pos_y &&
                          closed_neg_z && closed_pos_z;

  int open_buf_mask0 = 0;
  if (stencil_dir > 0) {
    if (!closed_pos_x && res.x >= 2) {
      open_buf_mask0 |= 1;
    }
    if (!closed_pos_y && res.y >= 2) {
      open_buf_mask0 |= 2;
    }
    if (!closed_pos_z && res.z >= 2) {
      open_buf_mask0 |= 4;
    }
  }
  else if (stencil_dir < 0) {
    if (!closed_neg_x && res.x >= 2) {
      open_buf_mask0 |= 8;
    }
    if (!closed_neg_y && ground_voxels <= 0 && res.y >= 2) {
      open_buf_mask0 |= 16;
    }
    if (!closed_neg_z && res.z >= 2) {
      open_buf_mask0 |= 32;
    }
  }

  const auto is_solid = [&](const int x,
                            const int y,
                            const int z,
                            const int3 sz,
                            const int bmode,
                            const int gv,
                            const int wmask) {
    if (gv > 0 && y < gv) {
      return true;
    }
    if (bmode != 0) {
      if ((x < 0 && (wmask & 1) != 0) || (x >= sz.x && (wmask & 2) != 0) ||
          (y < 0 && (wmask & 4) != 0) || (y >= sz.y && (wmask & 8) != 0) ||
          (z < 0 && (wmask & 16) != 0) || (z >= sz.z && (wmask & 32) != 0))
      {
        return true;
      }
    }
    return false;
  };
  const auto is_open_buf = [](const int x, const int y, const int z, const int3 sz, const int ob) {
    return ob != 0 &&
           (((ob & 1) != 0 && x == sz.x - 1) || ((ob & 2) != 0 && y == sz.y - 1) ||
            ((ob & 4) != 0 && z == sz.z - 1) || ((ob & 8) != 0 && x == 0) ||
            ((ob & 16) != 0 && y == 0) || ((ob & 32) != 0 && z == 0));
  };

  const int active_x = std::max(
      res.x - (((open_buf_mask0 & 1) != 0) ? 1 : 0) - (((open_buf_mask0 & 8) != 0) ? 1 : 0), 0);
  const int active_y = std::max(res.y - std::max(ground_voxels, 0) -
                                    (((open_buf_mask0 & 2) != 0) ? 1 : 0) -
                                    (((open_buf_mask0 & 16) != 0) ? 1 : 0),
                                0);
  const int active_z = std::max(
      res.z - (((open_buf_mask0 & 4) != 0) ? 1 : 0) - (((open_buf_mask0 & 32) != 0) ? 1 : 0), 0);
  const int64_t active_fluid_count = int64_t(active_x) * int64_t(active_y) * int64_t(active_z);
  if (active_fluid_count <= 0) {
    std::fill(vel_out.begin(), vel_out.end(), 0.0f);
    return;
  }

  const char *log_env = std::getenv("GTE_PYRO3D_LOG_DIV");
  const bool log_active = (log_env != nullptr && log_env[0] != '\0' && log_env[0] != '0');
  const bool log_all =
      (log_active && (log_env[0] == '2' || log_env[0] == 'a' || log_env[0] == 'A'));
  const bool should_log =
      log_active && (log_all || frame_num < 0 || frame_num == 0 || frame_num == 1 ||
                     frame_num == 4 || frame_num == 8 || frame_num == 16 || frame_num == 24 ||
                     frame_num == 40);

  const auto compute_div_rhs = [&](Span<float> v_span, Vector<float> &out_rhs) {
    out_rhs.reinitialize(total);
    std::fill(out_rhs.begin(), out_rhs.end(), 0.0f);
    const auto fetch_v_bc = [&](const int x, const int y, const int z, const float3 vC, const bool compact) {
      if (is_solid(x, y, z, res, boundary_mode, ground_voxels, wall_mask)) {
        return compact ? float3(0.0f) : -vC;
      }
      if (x < 0 || x >= res.x || y < 0 || y >= res.y || z < 0 || z >= res.z) {
        return vC;
      }
      const size_t idx = vidx(x, y, z, res) * 4;
      return float3(v_span[idx], v_span[idx + 1], v_span[idx + 2]);
    };
    threading::parallel_for(IndexRange(res.z), 1, [&](const IndexRange zr) {
      for (const int z : zr) {
        for (int y = 0; y < res.y; y++) {
          for (int x = 0; x < res.x; x++) {
            if ((ground_voxels > 0 && y < ground_voxels) ||
                is_open_buf(x, y, z, res, open_buf_mask0))
            {
              continue;
            }
            const size_t i = vidx(x, y, z, res);
            const float3 vC(v_span[i * 4], v_span[i * 4 + 1], v_span[i * 4 + 2]);
            float div_v = 0.0f;
            if (stencil_dir > 0) {
              float3 vC_face = vC;
              if (is_solid(x - 1, y, z, res, boundary_mode, ground_voxels, wall_mask)) {
                vC_face.x = 0.0f;
              }
              if (is_solid(x, y - 1, z, res, boundary_mode, ground_voxels, wall_mask)) {
                vC_face.y = 0.0f;
              }
              if (is_solid(x, y, z - 1, res, boundary_mode, ground_voxels, wall_mask)) {
                vC_face.z = 0.0f;
              }
              const float3 vR = fetch_v_bc(x + 1, y, z, vC, true);
              const float3 vT = fetch_v_bc(x, y + 1, z, vC, true);
              const float3 vF = fetch_v_bc(x, y, z + 1, vC, true);
              div_v = (vR.x - vC_face.x) + (vT.y - vC_face.y) + (vF.z - vC_face.z);
            }
            else if (stencil_dir < 0) {
              float3 vC_face = vC;
              if (is_solid(x + 1, y, z, res, boundary_mode, ground_voxels, wall_mask)) {
                vC_face.x = 0.0f;
              }
              if (is_solid(x, y + 1, z, res, boundary_mode, ground_voxels, wall_mask)) {
                vC_face.y = 0.0f;
              }
              if (is_solid(x, y, z + 1, res, boundary_mode, ground_voxels, wall_mask)) {
                vC_face.z = 0.0f;
              }
              const float3 vL = fetch_v_bc(x - 1, y, z, vC, true);
              const float3 vB = fetch_v_bc(x, y - 1, z, vC, true);
              const float3 vK = fetch_v_bc(x, y, z - 1, vC, true);
              div_v = (vC_face.x - vL.x) + (vC_face.y - vB.y) + (vC_face.z - vK.z);
            }
            else {
              const float3 vL = fetch_v_bc(x - 1, y, z, vC, false);
              const float3 vR = fetch_v_bc(x + 1, y, z, vC, false);
              const float3 vB = fetch_v_bc(x, y - 1, z, vC, false);
              const float3 vT = fetch_v_bc(x, y + 1, z, vC, false);
              const float3 vK = fetch_v_bc(x, y, z - 1, vC, false);
              const float3 vF = fetch_v_bc(x, y, z + 1, vC, false);
              div_v = 0.5f * ((vR.x - vL.x) + (vT.y - vB.y) + (vF.z - vK.z));
            }
            const float td = div_in.is_empty() ? 0.0f : div_in[i] * cell_h;
            out_rhs[i] = td - div_v;
          }
        }
      }
    });
  };

  struct CPUDivStats {
    double mean_all = 0.0;
    double max_all = 0.0;
    double l2_all = 0.0;
    double mean_int = 0.0;
    double max_int = 0.0;
    double l2_int = 0.0;
    int nan_count = 0;
  };
  const int active_x_beg = ((open_buf_mask0 & 8) != 0) ? 1 : 0;
  const int active_y_beg = ((open_buf_mask0 & 16) != 0) ? 1 : 0;
  const int active_z_beg = ((open_buf_mask0 & 32) != 0) ? 1 : 0;
  const int active_x_end = res.x - 1 - (((open_buf_mask0 & 1) != 0) ? 1 : 0);
  const int active_y_end = res.y - 1 - (((open_buf_mask0 & 2) != 0) ? 1 : 0);
  const int active_z_end = res.z - 1 - (((open_buf_mask0 & 4) != 0) ? 1 : 0);

  const auto eval_stats = [&](Span<float> data) -> CPUDivStats {
    CPUDivStats st;
    double sum_abs_all = 0.0, l2_sq_all = 0.0;
    double sum_abs_int = 0.0, l2_sq_int = 0.0;
    int64_t cnt_all = 0, cnt_int = 0;
    for (int z = 0; z < res.z; z++) {
      for (int y = 0; y < res.y; y++) {
        if (ground_voxels > 0 && y < ground_voxels) {
          continue;
        }
        for (int x = 0; x < res.x; x++) {
          if (is_open_buf(x, y, z, res, open_buf_mask0)) {
            continue;
          }
          const float v = data[vidx(x, y, z, res)];
          if (!std::isfinite(v)) {
            st.nan_count++;
            continue;
          }
          const double av = std::abs(double(v));
          sum_abs_all += av;
          l2_sq_all += av * av;
          st.max_all = std::max(st.max_all, av);
          cnt_all++;
          const bool is_int =
              !((x == active_x_beg && !closed_neg_x) || (x == active_x_end && !closed_pos_x) ||
                (y == active_y_beg && ground_voxels <= 0 && !closed_neg_y) ||
                (y == active_y_end && !closed_pos_y) || (z == active_z_beg && !closed_neg_z) ||
                (z == active_z_end && !closed_pos_z));
          if (is_int) {
            sum_abs_int += av;
            l2_sq_int += av * av;
            st.max_int = std::max(st.max_int, av);
            cnt_int++;
          }
        }
      }
    }
    st.mean_all = (cnt_all > 0) ? (sum_abs_all / double(cnt_all)) : 0.0;
    st.l2_all = std::sqrt(l2_sq_all);
    st.mean_int = (cnt_int > 0) ? (sum_abs_int / double(cnt_int)) : 0.0;
    st.l2_int = std::sqrt(l2_sq_int);
    return st;
  };

  struct CPUMGLevel {
    int3 size = int3(1);
    int gv = 0;
    int bmode = 0;
    int wmask = 63;
    int obmask = 0;
    Vector<float> p;
    Vector<float> rhs;
    Vector<float> res;
  };
  Vector<CPUMGLevel> levels;
  {
    int3 cur = res;
    int cur_gv = std::max(ground_voxels, 0);
    while (true) {
      CPUMGLevel lvl;
      lvl.size = cur;
      lvl.gv = cur_gv;
      lvl.bmode = boundary_mode;
      lvl.wmask = wall_mask;
      lvl.obmask = (levels.is_empty()) ? open_buf_mask0 : 0;
      if (ground_voxels > 0 && cur_gv == 0) {
        lvl.wmask = (boundary_mode != 0 ? wall_mask : 0) | 4;
        lvl.bmode = 1;
      }
      const size_t n = size_t(cur.x) * cur.y * cur.z;
      lvl.p.reinitialize(n);
      lvl.rhs.reinitialize(n);
      lvl.res.reinitialize(n);
      std::fill(lvl.p.begin(), lvl.p.end(), 0.0f);
      std::fill(lvl.rhs.begin(), lvl.rhs.end(), 0.0f);
      std::fill(lvl.res.begin(), lvl.res.end(), 0.0f);
      levels.append(std::move(lvl));
      const int min_d = std::min({cur.x, cur.y, cur.z});
      const int max_d = std::max({cur.x, cur.y, cur.z});
      if (min_d <= 3 || max_d <= 6 || levels.size() >= 10) {
        break;
      }
      cur = int3(std::max((cur.x + 1) / 2, 2),
                 std::max((cur.y + 1) / 2, 2),
                 std::max((cur.z + 1) / 2, 2));
      cur_gv = cur_gv / 2;
    }
  }
  const int num_levels = levels.size();

  compute_div_rhs(vel_in, levels[0].rhs);
  CPUDivStats stats_before;
  if (should_log) {
    stats_before = eval_stats(levels[0].rhs);
  }

  const auto subtract_mean_cpu = [&](Vector<float> &vec) {
    if (!all_closed) {
      return;
    }
    Vector<double> z_sums(res.z, 0.0);
    threading::parallel_for(IndexRange(res.z), 1, [&](const IndexRange zr) {
      for (const int z : zr) {
        double s = 0.0;
        for (int y = std::max(ground_voxels, 0); y < res.y; y++) {
          for (int x = 0; x < res.x; x++) {
            s += double(vec[vidx(x, y, z, res)]);
          }
        }
        z_sums[z] = s;
      }
    });
    double total_s = 0.0;
    for (const double s : z_sums) {
      total_s += s;
    }
    const float mean_v = float(total_s / double(active_fluid_count));
    threading::parallel_for(IndexRange(res.z), 1, [&](const IndexRange zr) {
      for (const int z : zr) {
        for (int y = 0; y < res.y; y++) {
          for (int x = 0; x < res.x; x++) {
            const size_t i = vidx(x, y, z, res);
            if (ground_voxels > 0 && y < ground_voxels) {
              vec[i] = 0.0f;
            }
            else {
              vec[i] -= mean_v;
            }
          }
        }
      }
    });
  };

  if (all_closed) {
    subtract_mean_cpu(levels[0].rhs);
  }

  const auto eval_nbr_cpu = [&](const CPUMGLevel &lvl,
                                Span<float> p_vec,
                                const int nx,
                                const int ny,
                                const int nz,
                                float &out_p,
                                float &out_w) {
    if (lvl.gv > 0 && ny < lvl.gv) {
      return;
    }
    if (nx < 0 || nx >= lvl.size.x || ny < 0 || ny >= lvl.size.y || nz < 0 || nz >= lvl.size.z) {
      if (lvl.bmode != 0) {
        if ((nx < 0 && (lvl.wmask & 1) != 0) || (nx >= lvl.size.x && (lvl.wmask & 2) != 0) ||
            (ny < 0 && (lvl.wmask & 4) != 0) || (ny >= lvl.size.y && (lvl.wmask & 8) != 0) ||
            (nz < 0 && (lvl.wmask & 16) != 0) || (nz >= lvl.size.z && (lvl.wmask & 32) != 0))
        {
          return;
        }
      }
      out_w += 1.0f;
      return;
    }
    out_w += 1.0f;
    if (!is_open_buf(nx, ny, nz, lvl.size, lvl.obmask)) {
      out_p += p_vec[vidx(nx, ny, nz, lvl.size)];
    }
  };

  const auto rbgs_cpu = [&](const int l, const int sweeps, const bool reverse) {
    CPUMGLevel &lvl = levels[l];
    const int3 sz = lvl.size;
    const int p0 = reverse ? 1 : 0;
    const int p1 = reverse ? 0 : 1;
    for (int s = 0; s < sweeps; s++) {
      for (const int phase : {p0, p1}) {
        threading::parallel_for(IndexRange(sz.z), 1, [&](const IndexRange zr) {
          for (const int z : zr) {
            for (int y = 0; y < sz.y; y++) {
              if (lvl.gv > 0 && y < lvl.gv) {
                continue;
              }
              for (int x = 0; x < sz.x; x++) {
                if (((x + y + z) & 1) != phase || is_open_buf(x, y, z, sz, lvl.obmask)) {
                  continue;
                }
                float sum_p = 0.0f, diag = 0.0f;
                eval_nbr_cpu(lvl, lvl.p, x - 1, y, z, sum_p, diag);
                eval_nbr_cpu(lvl, lvl.p, x + 1, y, z, sum_p, diag);
                eval_nbr_cpu(lvl, lvl.p, x, y - 1, z, sum_p, diag);
                eval_nbr_cpu(lvl, lvl.p, x, y + 1, z, sum_p, diag);
                eval_nbr_cpu(lvl, lvl.p, x, y, z - 1, sum_p, diag);
                eval_nbr_cpu(lvl, lvl.p, x, y, z + 1, sum_p, diag);
                const size_t i = vidx(x, y, z, sz);
                lvl.p[i] = (diag > 0.5f) ? ((sum_p + lvl.rhs[i]) / diag) : 0.0f;
              }
            }
          }
        });
      }
    }
  };

  const auto apply_a_cpu = [&](const CPUMGLevel &lvl, Span<float> x_vec, Vector<float> &ap_vec) {
    const int3 sz = lvl.size;
    threading::parallel_for(IndexRange(sz.z), 1, [&](const IndexRange zr) {
      for (const int z : zr) {
        for (int y = 0; y < sz.y; y++) {
          for (int x = 0; x < sz.x; x++) {
            const size_t i = vidx(x, y, z, sz);
            if ((lvl.gv > 0 && y < lvl.gv) || is_open_buf(x, y, z, sz, lvl.obmask)) {
              ap_vec[i] = 0.0f;
              continue;
            }
            float sum_p = 0.0f, diag = 0.0f;
            eval_nbr_cpu(lvl, x_vec, x - 1, y, z, sum_p, diag);
            eval_nbr_cpu(lvl, x_vec, x + 1, y, z, sum_p, diag);
            eval_nbr_cpu(lvl, x_vec, x, y - 1, z, sum_p, diag);
            eval_nbr_cpu(lvl, x_vec, x, y + 1, z, sum_p, diag);
            eval_nbr_cpu(lvl, x_vec, x, y, z - 1, sum_p, diag);
            eval_nbr_cpu(lvl, x_vec, x, y, z + 1, sum_p, diag);
            ap_vec[i] = diag * x_vec[i] - sum_p;
          }
        }
      }
    });
  };

  const auto restrict_cpu = [&](const int l) {
    CPUMGLevel &fin = levels[l];
    CPUMGLevel &crs = levels[l + 1];
    const int3 fine_sz = fin.size;
    const int3 coarse_sz = crs.size;
    const int coarse_gv = crs.gv;
    const bool open_neg_x = (fin.bmode == 0 || (fin.wmask & 1) == 0);
    const bool open_pos_x = (fin.bmode == 0 || (fin.wmask & 2) == 0);
    const bool open_neg_y = (fin.gv <= 0) && (fin.bmode == 0 || (fin.wmask & 4) == 0);
    const bool open_pos_y = (fin.bmode == 0 || (fin.wmask & 8) == 0);
    const bool open_neg_z = (fin.bmode == 0 || (fin.wmask & 16) == 0);
    const bool open_pos_z = (fin.bmode == 0 || (fin.wmask & 32) == 0);
    const int nx_b = ((fin.obmask & 8) != 0) ? 1 : 0;
    const int px_b = ((fin.obmask & 1) != 0) ? (fine_sz.x - 2) : (fine_sz.x - 1);
    const int ny_b = ((fin.obmask & 16) != 0) ? 1 : 0;
    const int py_b = ((fin.obmask & 2) != 0) ? (fine_sz.y - 2) : (fine_sz.y - 1);
    const int nz_b = ((fin.obmask & 32) != 0) ? 1 : 0;
    const int pz_b = ((fin.obmask & 4) != 0) ? (fine_sz.z - 2) : (fine_sz.z - 1);
    const int fy_min = std::max(fin.gv, 0);
    constexpr float w1d[4] = {0.25f, 0.75f, 0.75f, 0.25f};

    threading::parallel_for(IndexRange(coarse_sz.z), 1, [&](const IndexRange zr) {
      for (const int cz : zr) {
        for (int cy = 0; cy < coarse_sz.y; cy++) {
          for (int cx = 0; cx < coarse_sz.x; cx++) {
            const size_t ci = vidx(cx, cy, cz, coarse_sz);
            if (coarse_gv > 0 && cy < coarse_gv) {
              crs.rhs[ci] = 0.0f;
              continue;
            }
            float sum_v = 0.0f;
            for (int dk = 0; dk < 4; dk++) {
              const int dz = dk - 1;
              const int fz = cz * 2 + dz;
              if (fz < 0 || fz >= fine_sz.z ||
                  ((fin.obmask & 4) != 0 && fz == fine_sz.z - 1) ||
                  ((fin.obmask & 32) != 0 && fz == 0))
              {
                continue;
              }
              float wz = w1d[dk];
              if (dz == 0 && cz == 0) {
                wz = 1.0f;
              }
              else if (dz == 1 && cz == coarse_sz.z - 1) {
                wz = 1.0f;
              }
              if (fz == nz_b && open_neg_z) {
                wz *= 0.5f;
              }
              if (fz == pz_b && open_pos_z) {
                wz *= 0.5f;
              }
              for (int dj = 0; dj < 4; dj++) {
                const int dy = dj - 1;
                const int fy = cy * 2 + dy;
                if (fy < fy_min || fy >= fine_sz.y ||
                    ((fin.obmask & 2) != 0 && fy == fine_sz.y - 1) ||
                    ((fin.obmask & 16) != 0 && fy == 0))
                {
                  continue;
                }
                float wy = w1d[dj];
                if (dy == 0 && cy == coarse_gv) {
                  wy = 1.0f;
                }
                else if (dy == 1 && cy == coarse_sz.y - 1) {
                  wy = 1.0f;
                }
                if (fy == ny_b && open_neg_y) {
                  wy *= 0.5f;
                }
                if (fy == py_b && open_pos_y) {
                  wy *= 0.5f;
                }
                for (int di = 0; di < 4; di++) {
                  const int dx = di - 1;
                  const int fx = cx * 2 + dx;
                  if (fx < 0 || fx >= fine_sz.x ||
                      ((fin.obmask & 1) != 0 && fx == fine_sz.x - 1) ||
                      ((fin.obmask & 8) != 0 && fx == 0))
                  {
                    continue;
                  }
                  float wx = w1d[di];
                  if (dx == 0 && cx == 0) {
                    wx = 1.0f;
                  }
                  else if (dx == 1 && cx == coarse_sz.x - 1) {
                    wx = 1.0f;
                  }
                  if (fx == nx_b && open_neg_x) {
                    wx *= 0.5f;
                  }
                  if (fx == px_b && open_pos_x) {
                    wx *= 0.5f;
                  }
                  sum_v += (wx * wy * wz) * fin.res[vidx(fx, fy, fz, fine_sz)];
                }
              }
            }
            crs.rhs[ci] = sum_v * 0.5f;
          }
        }
      }
    });
  };

  const auto prolong_add_cpu = [&](const int l) {
    CPUMGLevel &fin = levels[l];
    const CPUMGLevel &crs = levels[l + 1];
    const int3 sz = fin.size;
    const int3 sz_c = crs.size;
    const int gv_c = (crs.gv > 0) ? std::min(crs.gv, sz_c.y - 1) : 0;
    const bool open_neg_x = (fin.bmode == 0 || (fin.wmask & 1) == 0);
    const bool open_pos_x = (fin.bmode == 0 || (fin.wmask & 2) == 0);
    const bool open_neg_y = (fin.gv <= 0) && (fin.bmode == 0 || (fin.wmask & 4) == 0);
    const bool open_pos_y = (fin.bmode == 0 || (fin.wmask & 8) == 0);
    const bool open_neg_z = (fin.bmode == 0 || (fin.wmask & 16) == 0);
    const bool open_pos_z = (fin.bmode == 0 || (fin.wmask & 32) == 0);
    const int nx_b = ((fin.obmask & 8) != 0) ? 1 : 0;
    const int px_b = ((fin.obmask & 1) != 0) ? (sz.x - 2) : (sz.x - 1);
    const int ny_b = ((fin.obmask & 16) != 0) ? 1 : 0;
    const int py_b = ((fin.obmask & 2) != 0) ? (sz.y - 2) : (sz.y - 1);
    const int nz_b = ((fin.obmask & 32) != 0) ? 1 : 0;
    const int pz_b = ((fin.obmask & 4) != 0) ? (sz.z - 2) : (sz.z - 1);

    threading::parallel_for(IndexRange(sz.z), 1, [&](const IndexRange zr) {
      for (const int z : zr) {
        const float pos_cz = 0.5f * float(z) - 0.25f;
        const int i0z = int(std::floor(pos_cz));
        const float fz = pos_cz - float(i0z);
        const int i0zc = std::clamp(i0z, 0, sz_c.z - 1);
        const int i1zc = std::clamp(i0z + 1, 0, sz_c.z - 1);
        for (int y = 0; y < sz.y; y++) {
          const float pos_cy = 0.5f * float(y) - 0.25f;
          const int i0y = int(std::floor(pos_cy));
          const float fy = pos_cy - float(i0y);
          const int i0yc = std::clamp(i0y, gv_c, sz_c.y - 1);
          const int i1yc = std::clamp(i0y + 1, gv_c, sz_c.y - 1);
          for (int x = 0; x < sz.x; x++) {
            const size_t fi = vidx(x, y, z, sz);
            if ((fin.gv > 0 && y < fin.gv) || is_open_buf(x, y, z, sz, fin.obmask)) {
              fin.p[fi] = 0.0f;
              continue;
            }
            const float pos_cx = 0.5f * float(x) - 0.25f;
            const int i0x = int(std::floor(pos_cx));
            const float fx = pos_cx - float(i0x);
            const int i0xc = std::clamp(i0x, 0, sz_c.x - 1);
            const int i1xc = std::clamp(i0x + 1, 0, sz_c.x - 1);

            const float c000 = crs.p[vidx(i0xc, i0yc, i0zc, sz_c)];
            const float c100 = crs.p[vidx(i1xc, i0yc, i0zc, sz_c)];
            const float c010 = crs.p[vidx(i0xc, i1yc, i0zc, sz_c)];
            const float c110 = crs.p[vidx(i1xc, i1yc, i0zc, sz_c)];
            const float c001 = crs.p[vidx(i0xc, i0yc, i1zc, sz_c)];
            const float c101 = crs.p[vidx(i1xc, i0yc, i1zc, sz_c)];
            const float c011 = crs.p[vidx(i0xc, i1yc, i1zc, sz_c)];
            const float c111 = crs.p[vidx(i1xc, i1yc, i1zc, sz_c)];
            const float cx00 = math::interpolate(c000, c100, fx);
            const float cx10 = math::interpolate(c010, c110, fx);
            const float cx01 = math::interpolate(c001, c101, fx);
            const float cx11 = math::interpolate(c011, c111, fx);
            float coarse_v = math::interpolate(
                math::interpolate(cx00, cx10, fy), math::interpolate(cx01, cx11, fy), fz);

            if (x == nx_b && open_neg_x) {
              coarse_v *= 0.5f;
            }
            if (x == px_b && open_pos_x) {
              coarse_v *= 0.5f;
            }
            if (y == ny_b && open_neg_y) {
              coarse_v *= 0.5f;
            }
            if (y == py_b && open_pos_y) {
              coarse_v *= 0.5f;
            }
            if (z == nz_b && open_neg_z) {
              coarse_v *= 0.5f;
            }
            if (z == pz_b && open_pos_z) {
              coarse_v *= 0.5f;
            }
            fin.p[fi] += coarse_v;
          }
        }
      }
    });
  };

  auto vcycle_cpu = [&](auto &self, const int l) -> void {
    CPUMGLevel &lvl = levels[l];
    std::fill(lvl.p.begin(), lvl.p.end(), 0.0f);
    if (l >= num_levels - 1) {
      rbgs_cpu(l, 4, false);
      rbgs_cpu(l, 4, true);
      return;
    }
    rbgs_cpu(l, 1, false);
    apply_a_cpu(lvl, lvl.p, lvl.res);
    threading::parallel_for(IndexRange(lvl.size.z), 1, [&](const IndexRange zr) {
      for (const int z : zr) {
        for (int y = 0; y < lvl.size.y; y++) {
          for (int x = 0; x < lvl.size.x; x++) {
            const size_t i = vidx(x, y, z, lvl.size);
            if ((lvl.gv > 0 && y < lvl.gv) || is_open_buf(x, y, z, lvl.size, lvl.obmask)) {
              lvl.res[i] = 0.0f;
            }
            else {
              lvl.res[i] = lvl.rhs[i] - lvl.res[i];
            }
          }
        }
      }
    });
    restrict_cpu(l);
    self(self, l + 1);
    prolong_add_cpu(l);
    rbgs_cpu(l, 1, true);
  };

  const auto cpu_dot = [&](Span<float> a_vec, Span<float> b_vec) -> double {
    Vector<double> z_sums(res.z, 0.0);
    threading::parallel_for(IndexRange(res.z), 1, [&](const IndexRange zr) {
      for (const int z : zr) {
        double s = 0.0;
        for (int y = std::max(ground_voxels, 0); y < res.y; y++) {
          for (int x = 0; x < res.x; x++) {
            if (is_open_buf(x, y, z, res, open_buf_mask0)) {
              continue;
            }
            const size_t i = vidx(x, y, z, res);
            s += double(a_vec[i]) * double(b_vec[i]);
          }
        }
        z_sums[z] = s;
      }
    });
    double total_d = 0.0;
    for (const double s : z_sums) {
      total_d += s;
    }
    return total_d;
  };

  Vector<float> pcg_x(total, 0.0f);
  Vector<float> pcg_p(total, 0.0f);
  const int pcg_iters = std::clamp(iterations, 1, 16);
  double old_rz = 0.0;
  for (int iter = 0; iter < pcg_iters; iter++) {
    vcycle_cpu(vcycle_cpu, 0);
    if (all_closed) {
      subtract_mean_cpu(levels[0].p);
    }
    const double rz = cpu_dot(levels[0].rhs, levels[0].p);
    if (rz <= 1e-30) {
      break;
    }
    const float beta = (iter == 0 || old_rz <= 1e-30) ?
                           0.0f :
                           std::clamp(float(rz / old_rz), 0.0f, 1e4f);
    old_rz = rz;

    threading::parallel_for(IndexRange(res.z), 1, [&](const IndexRange zr) {
      for (const int z : zr) {
        for (int y = 0; y < res.y; y++) {
          for (int x = 0; x < res.x; x++) {
            const size_t i = vidx(x, y, z, res);
            if ((ground_voxels > 0 && y < ground_voxels) ||
                is_open_buf(x, y, z, res, open_buf_mask0))
            {
              pcg_p[i] = 0.0f;
            }
            else {
              pcg_p[i] = levels[0].p[i] + beta * pcg_p[i];
            }
          }
        }
      }
    });

    apply_a_cpu(levels[0], pcg_p, levels[0].res);
    const double pAp = cpu_dot(pcg_p, levels[0].res);
    if (pAp <= 1e-30) {
      break;
    }
    const float alpha = std::clamp(float(rz / pAp), 0.0f, 1e6f);

    threading::parallel_for(IndexRange(total), 4096, [&](const IndexRange r_rng) {
      for (const int64_t i : r_rng) {
        pcg_x[i] += alpha * pcg_p[i];
        levels[0].rhs[i] -= alpha * levels[0].res[i];
      }
    });
  }

  CPUDivStats stats_pcg;
  double max_p = 0.0;
  int nan_p = 0;
  if (should_log) {
    stats_pcg = eval_stats(levels[0].rhs);
    for (const float pv : pcg_x) {
      if (!std::isfinite(pv)) {
        nan_p++;
      }
      else {
        max_p = std::max(max_p, std::abs(double(pv)));
      }
    }
  }

  const auto fetch_p_bc = [&](const int x, const int y, const int z, const float pC) -> float {
    if (ground_voxels > 0 && y < ground_voxels) {
      return pC;
    }
    if (x < 0 || x >= res.x || y < 0 || y >= res.y || z < 0 || z >= res.z) {
      if (boundary_mode != 0) {
        if ((x < 0 && (wall_mask & 1) != 0) || (x >= res.x && (wall_mask & 2) != 0) ||
            (y < 0 && (wall_mask & 4) != 0) || (y >= res.y && (wall_mask & 8) != 0) ||
            (z < 0 && (wall_mask & 16) != 0) || (z >= res.z && (wall_mask & 32) != 0))
        {
          return pC;
        }
      }
      return 0.0f;
    }
    return pcg_x[vidx(x, y, z, res)];
  };

  threading::parallel_for(IndexRange(res.z), 1, [&](const IndexRange zr) {
    for (const int z : zr) {
      for (int y = 0; y < res.y; y++) {
        for (int x = 0; x < res.x; x++) {
          const size_t i = vidx(x, y, z, res);
          if (ground_voxels > 0 && y < ground_voxels) {
            vel_out[i * 4] = vel_out[i * 4 + 1] = vel_out[i * 4 + 2] = vel_out[i * 4 + 3] = 0.0f;
            continue;
          }
          float3 v(vel_in[i * 4], vel_in[i * 4 + 1], vel_in[i * 4 + 2]);
          const float pC = pcg_x[i];
          if (stencil_dir > 0) {
            const float pL = fetch_p_bc(x - 1, y, z, pC);
            const float pB = fetch_p_bc(x, y - 1, z, pC);
            const float pK = fetch_p_bc(x, y, z - 1, pC);
            v -= float3(pC - pL, pC - pB, pC - pK);
            if (is_solid(x - 1, y, z, res, boundary_mode, ground_voxels, wall_mask)) {
              v.x = 0.0f;
            }
            if (is_solid(x, y - 1, z, res, boundary_mode, ground_voxels, wall_mask)) {
              v.y = 0.0f;
            }
            if (is_solid(x, y, z - 1, res, boundary_mode, ground_voxels, wall_mask)) {
              v.z = 0.0f;
            }
          }
          else if (stencil_dir < 0) {
            const float pR = fetch_p_bc(x + 1, y, z, pC);
            const float pT = fetch_p_bc(x, y + 1, z, pC);
            const float pF = fetch_p_bc(x, y, z + 1, pC);
            v -= float3(pR - pC, pT - pC, pF - pC);
            if (is_solid(x + 1, y, z, res, boundary_mode, ground_voxels, wall_mask)) {
              v.x = 0.0f;
            }
            if (is_solid(x, y + 1, z, res, boundary_mode, ground_voxels, wall_mask)) {
              v.y = 0.0f;
            }
            if (is_solid(x, y, z + 1, res, boundary_mode, ground_voxels, wall_mask)) {
              v.z = 0.0f;
            }
          }
          else {
            const float gx = 0.5f * (fetch_p_bc(x + 1, y, z, pC) - fetch_p_bc(x - 1, y, z, pC));
            const float gy = 0.5f * (fetch_p_bc(x, y + 1, z, pC) - fetch_p_bc(x, y - 1, z, pC));
            const float gz = 0.5f * (fetch_p_bc(x, y, z + 1, pC) - fetch_p_bc(x, y, z - 1, pC));
            v -= float3(gx, gy, gz);
            if (ground_voxels > 0 && y == ground_voxels) {
              v.y = std::max(v.y, 0.0f);
            }
            if (boundary_mode != 0) {
              if (x == 0 && (wall_mask & 1) != 0) {
                v.x = std::max(v.x, 0.0f);
              }
              if (x == res.x - 1 && (wall_mask & 2) != 0) {
                v.x = std::min(v.x, 0.0f);
              }
              if (y == 0 && (wall_mask & 4) != 0) {
                v.y = std::max(v.y, 0.0f);
              }
              if (y == res.y - 1 && (wall_mask & 8) != 0) {
                v.y = std::min(v.y, 0.0f);
              }
              if (z == 0 && (wall_mask & 16) != 0) {
                v.z = std::max(v.z, 0.0f);
              }
              if (z == res.z - 1 && (wall_mask & 32) != 0) {
                v.z = std::min(v.z, 0.0f);
              }
            }
          }
          vel_out[i * 4] = v.x;
          vel_out[i * 4 + 1] = v.y;
          vel_out[i * 4 + 2] = v.z;
          vel_out[i * 4 + 3] = 0.0f;
        }
      }
    }
  });

  if (should_log) {
    compute_div_rhs(vel_out, levels[0].rhs);
    const CPUDivStats stats_phys = eval_stats(levels[0].rhs);
    double max_v = 0.0;
    int nan_v = 0;
    for (const float vv : vel_out) {
      if (!std::isfinite(vv)) {
        nan_v++;
      }
      else {
        max_v = std::max(max_v, std::abs(double(vv)));
      }
    }
    const double ratio_pcg = (stats_before.l2_all > 1e-30) ?
                                 (stats_pcg.l2_all / stats_before.l2_all) :
                                 0.0;
    const double ratio_int = (stats_before.l2_int > 1e-30) ?
                                 (stats_phys.l2_int / stats_before.l2_int) :
                                 0.0;
    const double ratio_all = (stats_before.l2_all > 1e-30) ?
                                 (stats_phys.l2_all / stats_before.l2_all) :
                                 0.0;
    std::fprintf(
        stderr,
        "[Pyro3D DIV CPU] f=%d pass=%d res=%dx%dx%d dir=%+d it=%d "
        "before(mean=%.6e max=%.6e l2=%.6e) "
        "after_pcg(mean=%.6e max=%.6e l2_ratio=%.6e) "
        "after_phys_int(mean=%.6e max=%.6e l2_ratio=%.6e) "
        "after_phys_all(mean=%.6e max=%.6e l2_ratio=%.6e) "
        "max_p=%.6e max_v=%.6e nan=(b:%d,r:%d,d:%d,p:%d,v:%d)\n",
        frame_num,
        pass_idx,
        res.x,
        res.y,
        res.z,
        stencil_dir,
        pcg_iters,
        stats_before.mean_all,
        stats_before.max_all,
        stats_before.l2_all,
        stats_pcg.mean_all,
        stats_pcg.max_all,
        ratio_pcg,
        stats_phys.mean_int,
        stats_phys.max_int,
        ratio_int,
        stats_phys.mean_all,
        stats_phys.max_all,
        ratio_all,
        max_p,
        max_v,
        stats_before.nan_count,
        stats_pcg.nan_count,
        stats_phys.nan_count,
        nan_p,
        nan_v);
    std::fflush(stderr);
  }
}

}  // namespace

/* --------------------------------------------------------------------
 * Standalone Advect 3D & Full Simulation Step 3D
 * -------------------------------------------------------------------- */

PyroVolumeDataPtr advect_3d(Context &context,
                            const PyroVolumeData &in_vol,
                            const int target_field,
                            const bool maccormack,
                            const int boundary_mode,
                            const float dt,
                            const float dissipation)
{
  if (in_vol.brick_frame) { return queue_op(in_vol, {brickfx::ADVECT, {float(target_field),float(maccormack),float(boundary_mode),dt,dissipation}}); }
  const int3 res = in_vol.res;
  VolMut out = clone_vol_mut(in_vol);
  out->lighting_brick_id = 0;
  if (in_vol.is_empty() || dt <= 0.0f || (!in_vol.velocity && !use_shared_sparse_pyro())) {
    return std::move(out);
  }

  if (use_shared_sparse_pyro()) {
    geometry::PyroCompactFieldsHost seed;
    const uint64_t skey = resolve_mutable_sparse_key(in_vol, seed, context.use_gpu());
    const bool simzone = is_simzone_sparse_key(skey);
    out->sparse_session_key = skey;
    out->sparse_read_only = !simzone;
    out->boundary_mode = boundary_mode;
    const geometry::PyroCompactVolumeDesc desc = make_gte_sparse_desc(out.ref());
    geometry::PyroGteOpParams gp{};
    gp.dt = dt;
    gp.use_maccormack = maccormack;
    geometry::PyroCompactFieldsHost cmp;
    if (geometry::pyro_gte_execute_op(skey,
                                      geometry::PyroGteOpType::Advect,
                                      gp,
                                      desc,
                                      (seed.active_res.x > 0) ? &seed : nullptr,
                                      !simzone ? &cmp : nullptr,
                                      !simzone,
                                      !simzone,
                                      context.use_gpu(),
                                      nullptr))
    {
      if (!simzone) {
        apply_compact_fields_to_vol(desc.virtual_res, cmp, out.ptr);
      }
      else {
        out->sparse_display_dirty = true;
      }
      return std::move(out);
    }
  }

  if (!in_vol.velocity) {
    return std::move(out);
  }

  const int vres = in_vol.virtual_res;
  const int gv = in_vol.local_ground_voxels();
  const int wmask = in_vol.wall_mask();
  const float diss_mult = std::exp(-std::max(dissipation, 0.0f) * dt);
  const gpu::TextureFormat vel_fmt = vel_fmt_for_grid(res, in_vol.half_velocity);

  if (context.use_gpu()) {
    gpu::Texture *vel_tex = tex_or_zero(in_vol.velocity, res, vel_fmt);
    if (vel_tex != nullptr) {
      if (target_field == 1) {
        out->velocity = advect_rgba_gpu(
            context, res, vres, vel_fmt, vel_tex, vel_tex, dt, diss_mult, maccormack, boundary_mode, gv, wmask);
        return std::move(out);
      }

      /* Sequential R16F scalar advection reusing 2 shared R16F scratches (5.3x less VRAM). */
      FieldMut scratch_hat;
      FieldMut scratch_back;
      if ((target_field == 0 || target_field == 2) && in_vol.density) {
        out->density = advect_scalar_gpu(
            context,
            res,
            vres,
            tex_or_zero(in_vol.density, res, gpu::TextureFormat::SFLOAT_16),
            vel_tex,
            dt,
            diss_mult,
            maccormack,
            boundary_mode,
            gv,
            wmask,
            &scratch_hat,
            &scratch_back);
      }
      if ((target_field == 0 || target_field == 3) && in_vol.temperature) {
        out->temperature = advect_scalar_gpu(
            context,
            res,
            vres,
            tex_or_zero(in_vol.temperature, res, gpu::TextureFormat::SFLOAT_16),
            vel_tex,
            dt,
            diss_mult,
            maccormack,
            boundary_mode,
            gv,
            wmask,
            &scratch_hat,
            &scratch_back);
      }
      if ((target_field == 0 || target_field == 4) && in_vol.fuel) {
        out->fuel = advect_scalar_gpu(
            context,
            res,
            vres,
            tex_or_zero(in_vol.fuel, res, gpu::TextureFormat::SFLOAT_16),
            vel_tex,
            dt,
            diss_mult,
            maccormack,
            boundary_mode,
            gv,
            wmask,
            &scratch_hat,
            &scratch_back);
      }
      if ((target_field == 0 || target_field == 5) && in_vol.flame) {
        out->flame = advect_scalar_gpu(
            context,
            res,
            vres,
            tex_or_zero(in_vol.flame, res, gpu::TextureFormat::SFLOAT_16),
            vel_tex,
            dt,
            1.0f,
            maccormack,
            boundary_mode,
            gv,
            wmask,
            &scratch_hat,
            &scratch_back);
      }
      scratch_hat = FieldMut();
      scratch_back = FieldMut();

      if (target_field == 0) {
        out->velocity = advect_rgba_gpu(
            context, res, vres, vel_fmt, vel_tex, vel_tex, dt, 1.0f, maccormack, boundary_mode, gv, wmask);
      }
      return std::move(out);
    }
  }

  /* CPU RK2 fallback */
  const Span<float> v_in = in_vol.velocity->ensure_cpu();
  const Span<float> d_in = in_vol.density ? in_vol.density->ensure_cpu() : Span<float>();
  const Span<float> t_in = in_vol.temperature ? in_vol.temperature->ensure_cpu() : Span<float>();
  const Span<float> f_in = in_vol.fuel ? in_vol.fuel->ensure_cpu() : Span<float>();
  const Span<float> fl_in = in_vol.flame ? in_vol.flame->ensure_cpu() : Span<float>();

  FieldMut v_out((target_field == 0 || target_field == 1) ? new_cpu_field_raw(res, 4, false) :
                                                            nullptr);
  FieldMut d_out((target_field == 0 || target_field == 2) && !d_in.is_empty() ?
                     new_cpu_field_raw(res, 1, false) :
                     nullptr);
  FieldMut t_out((target_field == 0 || target_field == 3) && !t_in.is_empty() ?
                     new_cpu_field_raw(res, 1, false) :
                     nullptr);
  FieldMut f_out((target_field == 0 || target_field == 4) && !f_in.is_empty() ?
                     new_cpu_field_raw(res, 1, false) :
                     nullptr);
  FieldMut fl_out((target_field == 0 || target_field == 5) && !fl_in.is_empty() ?
                      new_cpu_field_raw(res, 1, false) :
                      nullptr);

  const float vres_f = float(std::max(vres, 1));
  const float3 inv_sz(1.0f / float(std::max(res.x, 1)),
                      1.0f / float(std::max(res.y, 1)),
                      1.0f / float(std::max(res.z, 1)));
  const float3 half_v = 0.5f * inv_sz;
  const float3 vel_scale(vres_f * inv_sz.x, vres_f * inv_sz.y, vres_f * inv_sz.z);
  const float ground_center_y = (gv > 0) ? ((float(gv) + 0.5f) * inv_sz.y) : -1.0f;
  const auto trace_rk2_cpu = [&](float3 p, const float hdt, const int nsub) -> float3 {
    for (int s = 0; s < nsub; s++) {
      const float3 va = cpu_sample_vel(v_in, res, p, boundary_mode, wmask, gv) * vel_scale;
      const float3 pm = p - va * (0.5f * hdt);
      const float3 vm = cpu_sample_vel(v_in, res, pm, boundary_mode, wmask, gv) * vel_scale;
      p = cpu_clamp_domain_p(p - vm * hdt, boundary_mode, wmask, gv, res);
    }
    return p;
  };
  const auto sample_mac_comp_cpu = [&](float3 p, const int comp) -> float {
    p = cpu_clamp_domain_p(p, boundary_mode, wmask, gv, res);
    if (comp == 0) {
      float3 s(math::clamp(p.x + half_v.x, half_v.x, 1.0f - half_v.x),
               math::clamp(p.y, half_v.y, 1.0f - half_v.y),
               math::clamp(p.z, half_v.z, 1.0f - half_v.z));
      if (gv > 0) {
        s.y = std::max(s.y, ground_center_y);
      }
      return cpu_sample_vel_comp(v_in, res, s, 0);
    }
    if (comp == 1) {
      const float3 s(math::clamp(p.x, half_v.x, 1.0f - half_v.x),
                     math::clamp(p.y + half_v.y, half_v.y, 1.0f - half_v.y),
                     math::clamp(p.z, half_v.z, 1.0f - half_v.z));
      return cpu_sample_vel_comp(v_in, res, s, 1);
    }
    float3 s(math::clamp(p.x, half_v.x, 1.0f - half_v.x),
             math::clamp(p.y, half_v.y, 1.0f - half_v.y),
             math::clamp(p.z + half_v.z, half_v.z, 1.0f - half_v.z));
    if (gv > 0) {
      s.y = std::max(s.y, ground_center_y);
    }
    return cpu_sample_vel_comp(v_in, res, s, 2);
  };

  threading::parallel_for(IndexRange(res.z), 1, [&](const IndexRange zr) {
    for (const int z : zr) {
      for (int y = 0; y < res.y; y++) {
        for (int x = 0; x < res.x; x++) {
          const size_t i = vidx(x, y, z, res);
          if (gv > 0 && y < gv) {
            if (v_out) {
              v_out->cpu_data[i * 4] = v_out->cpu_data[i * 4 + 1] = v_out->cpu_data[i * 4 + 2] =
                  v_out->cpu_data[i * 4 + 3] = 0.0f;
            }
            if (d_out) {
              d_out->cpu_data[i] = 0.0f;
            }
            if (t_out) {
              t_out->cpu_data[i] = 0.0f;
            }
            if (f_out) {
              f_out->cpu_data[i] = 0.0f;
            }
            if (fl_out) {
              fl_out->cpu_data[i] = 0.0f;
            }
            continue;
          }

          const float3 p_center((float(x) + 0.5f) * inv_sz.x,
                                (float(y) + 0.5f) * inv_sz.y,
                                (float(z) + 0.5f) * inv_sz.z);
          const float3 v0_raw(v_in[i * 4], v_in[i * 4 + 1], v_in[i * 4 + 2]);
          const float3 v0_mac = cpu_sample_vel(v_in, res, p_center, boundary_mode, wmask, gv);
          const float3 v0(std::max(std::abs(v0_raw.x), std::abs(v0_mac.x)),
                          std::max(std::abs(v0_raw.y), std::abs(v0_mac.y)),
                          std::max(std::abs(v0_raw.z), std::abs(v0_mac.z)));
          const float disp = math::length(v0 * std::abs(dt)) * vres_f;
          const int nsub = std::clamp(int(std::ceil(disp / 1.5f)), 1, 8);
          const float hdt = dt / float(nsub);

          if (v_out) {
            const float vel_dmult = (target_field == 1) ? diss_mult : 1.0f;
            float vx_o = 0.0f;
            if (!(x == 0 && boundary_mode != 0 && (wmask & 1) != 0)) {
              const float3 px_start(float(x) * inv_sz.x,
                                    (float(y) + 0.5f) * inv_sz.y,
                                    (float(z) + 0.5f) * inv_sz.z);
              vx_o = sample_mac_comp_cpu(trace_rk2_cpu(px_start, hdt, nsub), 0) * vel_dmult;
            }
            float vy_o = 0.0f;
            if (!((gv > 0 && y == gv) || (y == 0 && boundary_mode != 0 && (wmask & 4) != 0))) {
              const float3 py_start((float(x) + 0.5f) * inv_sz.x,
                                    float(y) * inv_sz.y,
                                    (float(z) + 0.5f) * inv_sz.z);
              vy_o = sample_mac_comp_cpu(trace_rk2_cpu(py_start, hdt, nsub), 1) * vel_dmult;
            }
            float vz_o = 0.0f;
            if (!(z == 0 && boundary_mode != 0 && (wmask & 16) != 0)) {
              const float3 pz_start((float(x) + 0.5f) * inv_sz.x,
                                    (float(y) + 0.5f) * inv_sz.y,
                                    float(z) * inv_sz.z);
              vz_o = sample_mac_comp_cpu(trace_rk2_cpu(pz_start, hdt, nsub), 2) * vel_dmult;
            }
            v_out->cpu_data[i * 4] = vx_o;
            v_out->cpu_data[i * 4 + 1] = vy_o;
            v_out->cpu_data[i * 4 + 2] = vz_o;
            v_out->cpu_data[i * 4 + 3] = 0.0f;
          }

          if (d_out || t_out || f_out || fl_out) {
            const float3 p = trace_rk2_cpu(p_center, hdt, nsub);
            if (d_out) {
              d_out->cpu_data[i] = std::max(
                  cpu_sample_scalar(d_in, res, p, boundary_mode, wmask) * diss_mult, 0.0f);
            }
            if (t_out) {
              t_out->cpu_data[i] = std::max(
                  cpu_sample_scalar(t_in, res, p, boundary_mode, wmask) * diss_mult, 0.0f);
            }
            if (f_out) {
              f_out->cpu_data[i] = std::max(
                  cpu_sample_scalar(f_in, res, p, boundary_mode, wmask) * diss_mult, 0.0f);
            }
            if (fl_out) {
              fl_out->cpu_data[i] = std::max(
                  cpu_sample_scalar(fl_in, res, p, boundary_mode, wmask), 0.0f);
            }
          }
        }
      }
    }
  });

  if (v_out) {
    out->velocity = std::move(v_out);
  }
  if (d_out) {
    out->density = std::move(d_out);
  }
  if (t_out) {
    out->temperature = std::move(t_out);
  }
  if (f_out) {
    out->fuel = std::move(f_out);
  }
  if (fl_out) {
    out->flame = std::move(fl_out);
  }
  return std::move(out);
}

PyroVolumeDataPtr step_solver_3d(Context &context,
                                 const PyroVolumeData &in_vol,
                                 const bool advect,
                                 const bool project,
                                 const bool ground_collision,
                                 const float ground_height,
                                 const int boundary_mode,
                                 const int substeps,
                                 const float dt,
                                 const bool maccormack,
                                 const float vorticity,
                                 const int mg_vcycles,
                                 const float vel_diss,
                                 const float field_diss,
                                 const float temp_cool)
{
  VolMut cur = clone_vol_mut(in_vol);
  cur->ground_collision = ground_collision;
  cur->ground_height = ground_height;
  cur->boundary_mode = boundary_mode;

  const int nsub = std::clamp(substeps, 1, 8);
  const float sub_dt = std::max(dt, 0.0f) / float(nsub);

  if (cur->brick_frame) {
    const BrickFrame &src = *in_vol.brick_frame;
    brickfx::Step step{in_vol.virtual_res, context.get_frame_number(),
      ground_collision ? int(ground_height*in_vol.virtual_res) : 0,
      boundary_mode, nsub, std::clamp(std::abs(mg_vcycles),1,8), int(advect), int(project),
      int(maccormack && !std::getenv("GTE_PYRO3D_LOW_ORDER")), sub_dt, vorticity,
      vel_diss, field_diss, temp_cool};
    void *solved = src.api->solve(src.state.get(), &step, src.commands.data(), int(src.commands.size()));
    if (solved) {
      cur->brick_frame = std::make_shared<BrickFrame>();
      cur->brick_frame->api = src.api;
#ifdef GTE_PYRO_VK
      cur->brick_frame->cache = src.cache;
#endif
      cur->brick_frame->state = std::shared_ptr<void>(solved, src.api->release);
    }
    else {
      std::fprintf(stderr, "[Pyro pool] step failed at %d, retaining prior frame\\n", step.frame);
      cur->brick_frame = std::make_shared<BrickFrame>(src);
      cur->brick_frame->commands.clear();
    }
    cur->in_sim_zone = false;
    return std::move(cur);
  }
  if (sub_dt <= 1e-6f || cur->is_empty()) {
    cur->divergence.reset();
    if (use_shared_sparse_pyro() && cur->sparse_display_dirty && cur->sparse_session_key != 0ULL) {
      if (PyroVolumeDataPtr mat = materialize_sparse_display_vol(context, cur.ref())) {
        return mat;
      }
    }
    return std::move(cur);
  }

  if (use_shared_sparse_pyro()) {
    geometry::PyroCompactFieldsHost seed_data;
    const uint64_t skey = resolve_mutable_sparse_key(in_vol, seed_data, context.use_gpu());
    cur->sparse_session_key = skey;
    cur->sparse_read_only = !is_simzone_sparse_key(skey);
    const geometry::PyroCompactVolumeDesc desc = make_gte_sparse_desc(cur.ref());
    geometry::PyroGteOpParams gp{};
    gp.dt = std::max(dt, 0.0f);
    gp.substeps = nsub;
    gp.do_advect = advect;
    gp.do_project = project;
    gp.use_maccormack = maccormack;
    gp.vorticity = vorticity;
    gp.proj_iters = std::max(std::abs(mg_vcycles), 1);
    gp.vel_dissipation = vel_diss;
    gp.field_dissipation = field_diss;
    gp.temp_cooling = temp_cool;

    geometry::PyroCompactFieldsHost cmp;
    geometry::PyroSolverStats st{};
    const bool export_fv = (desc.virtual_res <= 128) || !is_simzone_sparse_key(skey);
    if (geometry::pyro_gte_execute_op(skey,
                                      geometry::PyroGteOpType::StepSolver,
                                      gp,
                                      desc,
                                      (seed_data.active_res.x > 0) ? &seed_data : nullptr,
                                      &cmp,
                                      true,
                                      export_fv,
                                      context.use_gpu(),
                                      &st))
    {
      apply_compact_fields_to_vol(desc.virtual_res, cmp, cur.ptr);
      return std::move(cur);
    }
  }

  struct BrickScope {
    PyroBrickDispatch *b;
    ~BrickScope()
    {
      if (b) {
        b->collect = b->ready = b->active = false;
      }
    }
  } scope{context.use_gpu() ? &runtime_cache().bricks : nullptr};
  if (scope.b) {
    static const bool blocks = std::getenv("GTE_PYRO3D_DENSE") == nullptr;
    scope.b->ready = scope.b->active = false;
    scope.b->collect = blocks && mg_vcycles < 0 && cur->virtual_res >= 128;
  }
  /* Dynamically fit sparse tight-AABB active bounds + CFL padding before solving. */
  {
    PerfScoped _p_ab(&g_perf_stats.adapt_bounds_ms, context.use_gpu());
    adapt_active_bounds_3d(context, cur, dt);
  }
  if (cur->is_empty()) {
    cur->divergence.reset();
    return std::move(cur);
  }

  const int3 res = cur->res;
  const int vres = cur->virtual_res;
  const int gv = cur->local_ground_voxels();
  const int wmask = cur->wall_mask();
  const float inv_v = 1.0f / float(std::max(vres, 1));
  cur->half_velocity = mg_vcycles < 0;
  g_perf_stats.sim_res = res;
  g_perf_stats.sim_vres = vres;

  static const bool log_bounds = (std::getenv("GTE_PYRO3D_LOG_BOUNDS") != nullptr);
  if (log_bounds) {
    const double pct = 100.0 * (double(res.x) * res.y * res.z) /
                       std::max(double(vres) * vres * vres, 1.0);
    std::fprintf(stderr,
                 "[Pyro3D] box=(%d,%d,%d) origin=(%d,%d,%d) vres=%d active=%.2f%%\n",
                 res.x,
                 res.y,
                 res.z,
                 cur->grid_origin.x,
                 cur->grid_origin.y,
                 cur->grid_origin.z,
                 vres,
                 pct);
  }

  if (context.use_gpu()) {
    const int64_t total_vox = int64_t(res.x) * res.y * res.z;
    const gpu::TextureFormat vel_fmt = vel_fmt_for_grid(res, cur->half_velocity);
    const bool keep_scratch = plan_working_set(res, cur->half_velocity);
    if (!keep_scratch && total_vox >= 18000000LL) {
      drop_light_scratches();
      drain_idle_tex3d_pool();
    }
    build_bricks(context, res, cur->grid_origin, dt * float(vres));
    static const bool high_order = std::getenv("GTE_PYRO3D_LOW_ORDER") == nullptr;
    const bool vel_mc = maccormack && ((mg_vcycles < 0 && high_order) ||
                                       (nsub >= 2 && total_vox < 18000000LL));
    gpu::Shader *curl_sh = context.get_shader("compositor_pyro3d_vorticity_curl");
    gpu::Shader *conf_sh = get_vel_shader(context, "compositor_pyro3d_vorticity_confine", vel_fmt);
    gpu::Shader *cool_sh = context.get_shader("compositor_pyro3d_cool");

    const PyroField3DPtr fixed_div = cur->divergence;
    const PendingCombustion3D pending_comb = cur->pending_combustion;
    const bool log_p0 = (std::getenv("GTE_PYRO3D_LOG_P0") != nullptr &&
                         std::getenv("GTE_PYRO3D_LOG_P0")[0] != '0');
    const bool do_final_proj = (std::getenv("GTE_PYRO3D_FINAL_PROJ") != nullptr &&
                                std::getenv("GTE_PYRO3D_FINAL_PROJ")[0] != '0');
    const bool legacy_step0_div = (std::getenv("GTE_PYRO3D_LEGACY_STEP0_DIV") != nullptr &&
                                   std::getenv("GTE_PYRO3D_LEGACY_STEP0_DIV")[0] != '0');

    auto log_p0_metrics = [&](const char *stage, const int step_i, gpu::Texture *div_t) {
      if (!log_p0 || !cur->velocity) {
        return;
      }
      GPU_finish();
      const size_t total = size_t(res.x) * size_t(res.y) * size_t(res.z);
      Vector<float> v_buf(total * 4, 0.0f);
      Vector<float> s_buf(total, 0.0f);
      GPU_texture_read(tex_or_zero(cur->velocity, res, vel_fmt), GPU_DATA_FLOAT, 0, v_buf.data());
      if (div_t != nullptr) {
        GPU_texture_read(div_t, GPU_DATA_FLOAT, 0, s_buf.data());
      }
      const double h = 1.0 / double(std::max(vres, 1));
      const double h3 = h * h * h;
      double sum_du = 0.0, sum_s = 0.0, l2_diff = 0.0, l2_s = 0.0, bflux = 0.0;
      int64_t cnt = 0;
      const int y_beg = std::max(gv, 0);
      const int x_end = (boundary_mode == 0 && res.x >= 2) ? (res.x - 1) : res.x;
      const int y_end = (boundary_mode == 0 && res.y >= 2) ? (res.y - 1) : res.y;
      const int z_end = (boundary_mode == 0 && res.z >= 2) ? (res.z - 1) : res.z;
      auto vx_at = [&](int x, int y, int z) -> double {
        return double(v_buf[(size_t(z) * res.y + y) * res.x * 4 + x * 4 + 0]);
      };
      auto vy_at = [&](int x, int y, int z) -> double {
        return double(v_buf[(size_t(z) * res.y + y) * res.x * 4 + x * 4 + 1]);
      };
      auto vz_at = [&](int x, int y, int z) -> double {
        return double(v_buf[(size_t(z) * res.y + y) * res.x * 4 + x * 4 + 2]);
      };
      for (int z = 0; z < z_end; z++) {
        for (int y = y_beg; y < y_end; y++) {
          for (int x = 0; x < x_end; x++) {
            const double vx0 = (x == 0 && boundary_mode != 0 && (wmask & 1) != 0) ? 0.0 : vx_at(x, y, z);
            const double vx1 = (x + 1 < res.x) ? vx_at(x + 1, y, z) : 0.0;
            const double vy0 = (y == y_beg && (gv > 0 || (boundary_mode != 0 && (wmask & 4) != 0))) ? 0.0 : vy_at(x, y, z);
            const double vy1 = (y + 1 < res.y) ? vy_at(x, y + 1, z) : 0.0;
            const double vz0 = (z == 0 && boundary_mode != 0 && (wmask & 16) != 0) ? 0.0 : vz_at(x, y, z);
            const double vz1 = (z + 1 < res.z) ? vz_at(x, y, z + 1) : 0.0;
            const double du = ((vx1 - vx0) + (vy1 - vy0) + (vz1 - vz0)) / h;
            const double s_val = double(s_buf[(size_t(z) * res.y + y) * res.x + x]);
            const double diff = du - s_val;
            sum_du += du;
            sum_s += s_val;
            l2_diff += diff * diff;
            l2_s += s_val * s_val;
            cnt++;
            if (x == 0) {
              bflux -= vx0;
            }
            if (x == x_end - 1) {
              bflux += vx1;
            }
            if (y == y_beg) {
              bflux -= vy0;
            }
            if (y == y_end - 1) {
              bflux += vy1;
            }
            if (z == 0) {
              bflux -= vz0;
            }
            if (z == z_end - 1) {
              bflux += vz1;
            }
          }
        }
      }
      const double sum_s_dt_h3 = sum_s * double(sub_dt) * h3;
      const double bflux_dt = bflux * (h * h) * double(sub_dt);
      std::fprintf(stderr,
                   "[Pyro3D P0] f=%d step=%d/%d stage=%s du_mean=%.6e s_mean=%.6e "
                   "l2_du_s=%.6e l2_s=%.6e sum_S_dt_h3=%.6e bflux_dt=%.6e\n",
                   context.get_frame_number(),
                   step_i,
                   nsub,
                   stage,
                   (cnt > 0) ? (sum_du / double(cnt)) : 0.0,
                   (cnt > 0) ? (sum_s / double(cnt)) : 0.0,
                   std::sqrt(l2_diff),
                   std::sqrt(l2_s),
                   sum_s_dt_h3,
                   bflux_dt);
      std::fflush(stderr);
    };

    for (int step = 0; step < nsub; step++) {
      /* 0. Per-substep combustion following advected fuel/temperature (exact rate S_comb). */
      PyroField3DPtr step_div = (legacy_step0_div && step > 0) ? nullptr : fixed_div;
      if (pending_comb.active) {
        cur->divergence = step_div;
        cur->in_sim_zone = false;
        PyroVolumeDataPtr burned_vol = combustion_3d(context,
                                                     cur.ref(),
                                                     pending_comb.ignition_temp,
                                                     pending_comb.burn_rate,
                                                     pending_comb.smoke_emit,
                                                     pending_comb.heat_emit,
                                                     pending_comb.expansion,
                                                     pending_comb.flame_decay,
                                                     sub_dt);
        if (burned_vol) {
          cur->density = burned_vol->density;
          cur->temperature = burned_vol->temperature;
          cur->fuel = burned_vol->fuel;
          cur->flame = burned_vol->flame;
          step_div = burned_vol->divergence;
        }
      }

      /* 1. Vorticity confinement before pressure solve. */
      if (vorticity > 1e-4f && curl_sh && conf_sh) {
        PerfScoped _p_vort(&g_perf_stats.vorticity_ms);
        FieldMut curl_f(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16_16_16_16, false));
        if (curl_f->gpu_tex) {
          GPU_shader_bind(curl_sh);
          GPU_shader_uniform_1i(curl_sh, "boundary_mode", boundary_mode);
          GPU_shader_uniform_1i(curl_sh, "ground_voxels", gv);
          GPU_shader_uniform_1i(curl_sh, "wall_mask", wmask);
          bind_tex(curl_sh,
                   "velocity_tx",
                   tex_or_zero(cur->velocity, res, vel_fmt));
          bind_img(curl_sh, "curl_img", curl_f->gpu_tex);
          dispatch_field(curl_sh, res);

          FieldMut v_conf(new_gpu_field_raw(res, vel_fmt, false));
          if (v_conf->gpu_tex) {
            GPU_shader_bind(conf_sh);
            const float vort_res_scale = std::pow(float(std::max(vres, 1)) / 96.0f, 0.35f);
            GPU_shader_uniform_1f(conf_sh, "strength_dt", vorticity * sub_dt * vort_res_scale);
            GPU_shader_uniform_1i(conf_sh, "ground_voxels", gv);
            bind_tex(conf_sh,
                     "velocity_tx",
                     tex_or_zero(cur->velocity, res, vel_fmt));
            bind_tex(conf_sh, "curl_tx", curl_f->gpu_tex);
            bind_img(conf_sh, "velocity_img", v_conf->gpu_tex);
            dispatch_field(conf_sh, res);
            curl_f = FieldMut();
            cur->velocity = std::move(v_conf);
          }
        }
      }

      /* 2. Multigrid-PCG Projection (sustained expansion rate S active across ALL substeps). */
      gpu::Texture *div_tex = step_div ?
                                  tex_or_zero(step_div, res, gpu::TextureFormat::SFLOAT_16) :
                                  get_zero_tex3d(res, gpu::TextureFormat::SFLOAT_16);
      if (project) {
        PerfScoped _p_mg(&g_perf_stats.mg_pcg_ms);
        FieldMut v_proj(new_gpu_field_raw(res, vel_fmt, false));
        const int pcg_iters_1 = mg_vcycles < 0 ? mg_vcycles : std::clamp(mg_vcycles * 3 + 2, 4, 12);
        if (v_proj->gpu_tex && div_tex &&
            solve_multigrid_gpu(context,
                                res,
                                vres,
                                vel_fmt,
                                tex_or_zero(cur->velocity, res, vel_fmt),
                                div_tex,
                                v_proj->gpu_tex,
                                pcg_iters_1,
                                boundary_mode,
                                gv,
                                wmask,
                                +1,
                                context.get_frame_number(),
                                step + 1,
                                cur->grid_origin))
        {
          cur->velocity = std::move(v_proj);
        }
        log_p0_metrics("post_proj", step, step_div ? div_tex : nullptr);
      }

      /* 3. Packed RGBA16F scalar advection + fused differential cooling (<= 24M voxels), falling
       * back to sequential R16F above 24M voxels for 6 GB VRAM safety, + velocity advection. */
      if (advect) {
        PyroField3DPtr orig_vel = cur->velocity;
        gpu::Texture *vel_tex = tex_or_zero(orig_vel, res, vel_fmt);
        const float vel_mult = std::exp(-std::max(vel_diss, 0.0f) * sub_dt);
        const float f_mult = std::exp(-std::max(field_diss, 0.0f) * sub_dt);
        const float t_mult = std::exp(-std::max(temp_cool, 0.0f) * sub_dt);

        {
          PerfScoped _p_sc(&g_perf_stats.advect_scalars_ms);
          const bool packed_ok = (keep_scratch || total_vox <= 18000000LL) &&
                                 advect_packed_scalars_gpu(context,
                                                           res,
                                                           vres,
                                                           vel_tex,
                                                           sub_dt,
                                                           f_mult,
                                                           t_mult,
                                                           temp_cool,
                                                           maccormack,
                                                           boundary_mode,
                                                           gv,
                                                           wmask,
                                                           cool_sh != nullptr,
                                                           *cur.ptr);
          if (!packed_ok) {
            FieldMut scratch_hat;
            FieldMut scratch_back;

            if (cur->density) {
              cur->density = advect_scalar_gpu(
                  context,
                  res,
                  vres,
                  tex_or_zero(cur->density, res, gpu::TextureFormat::SFLOAT_16),
                  vel_tex,
                  sub_dt,
                  f_mult,
                  maccormack,
                  boundary_mode,
                  gv,
                  wmask,
                  &scratch_hat,
                  &scratch_back);
            }

            if (cur->temperature) {
              PyroField3DPtr t_adv = advect_scalar_gpu(
                  context,
                  res,
                  vres,
                  tex_or_zero(cur->temperature, res, gpu::TextureFormat::SFLOAT_16),
                  vel_tex,
                  sub_dt,
                  cool_sh ? 1.0f : t_mult,
                  maccormack,
                  boundary_mode,
                  gv,
                  wmask,
                  &scratch_hat,
                  &scratch_back);
              if (t_adv && cool_sh) {
                FieldMut t_cool(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
                if (t_cool->gpu_tex) {
                  GPU_shader_bind(cool_sh);
                  const float cp[4] = {temp_cool, sub_dt, inv_v, 0.0f};
                  GPU_shader_uniform_4fv(cool_sh, "cool_params", cp);
                  bind_tex(cool_sh,
                           "density_tx",
                           tex_or_zero(cur->density, res, gpu::TextureFormat::SFLOAT_16));
                  bind_tex(cool_sh,
                           "temperature_tx",
                           tex_or_zero(t_adv, res, gpu::TextureFormat::SFLOAT_16));
                  bind_img(cool_sh, "temperature_img", t_cool->gpu_tex);
                  dispatch3d(cool_sh, res);
                  t_adv = std::move(t_cool);
                }
              }
              cur->temperature = t_adv;
            }

            if (cur->fuel) {
              cur->fuel = advect_scalar_gpu(
                  context,
                  res,
                  vres,
                  tex_or_zero(cur->fuel, res, gpu::TextureFormat::SFLOAT_16),
                  vel_tex,
                  sub_dt,
                  1.0f,
                  maccormack,
                  boundary_mode,
                  gv,
                  wmask,
                  &scratch_hat,
                  &scratch_back);
            }

            if (cur->flame) {
              cur->flame = advect_scalar_gpu(
                  context,
                  res,
                  vres,
                  tex_or_zero(cur->flame, res, gpu::TextureFormat::SFLOAT_16),
                  vel_tex,
                  sub_dt,
                  1.0f,
                  maccormack,
                  boundary_mode,
                  gv,
                  wmask,
                  &scratch_hat,
                  &scratch_back);
            }
          }
        }

        {
          PerfScoped _p_vel(&g_perf_stats.advect_vel_ms);
          PyroField3DPtr v_adv = advect_rgba_gpu(
              context, res, vres, vel_fmt, vel_tex, vel_tex, sub_dt, vel_mult, vel_mc, boundary_mode, gv, wmask);
          if (v_adv) {
            cur->velocity = v_adv;
          }
        }
        orig_vel.reset();
        log_p0_metrics("post_advect", step, step_div ? div_tex : nullptr);

        if (do_final_proj && project) {
          FieldMut v_proj2(new_gpu_field_raw(res, vel_fmt, false));
          const int pcg_iters_2 = std::clamp(std::abs(mg_vcycles) * 3 + 1, 7, 9);
          if (v_proj2->gpu_tex && div_tex &&
              solve_multigrid_gpu(context,
                                  res,
                                  vres,
                                  vel_fmt,
                                  tex_or_zero(cur->velocity, res, vel_fmt),
                                  div_tex,
                                  v_proj2->gpu_tex,
                                  pcg_iters_2,
                                  boundary_mode,
                                  gv,
                                  wmask,
                                  +1,
                                  context.get_frame_number(),
                                  100 + step))
          {
            cur->velocity = std::move(v_proj2);
          }
          log_p0_metrics("post_final_proj", step, step_div ? div_tex : nullptr);
        }
      }
    }
    if (const char *dump_dir = std::getenv("GTE_PYRO3D_DUMP_SLICE_DIR");
        dump_dir != nullptr && dump_dir[0] != '\0')
    {
      const int fnum = context.get_frame_number();
      const bool match_frame = (fnum == 1 || fnum == 4 || fnum == 8 || fnum == 12 || fnum == 16 ||
                                fnum == 20 || fnum == 24 || fnum == 32 || fnum == 40);
      if (match_frame && cur->velocity && curl_sh) {
        FieldMut curl_dump(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16_16_16_16, false));
        if (curl_dump->gpu_tex) {
          GPU_shader_bind(curl_sh);
          GPU_shader_uniform_1i(curl_sh, "boundary_mode", boundary_mode);
          GPU_shader_uniform_1i(curl_sh, "ground_voxels", gv);
          GPU_shader_uniform_1i(curl_sh, "wall_mask", wmask);
          bind_tex(curl_sh, "velocity_tx", tex_or_zero(cur->velocity, res, vel_fmt));
          bind_img(curl_sh, "curl_img", curl_dump->gpu_tex);
          dispatch_field(curl_sh, res);
          GPU_finish();

          const size_t total = size_t(res.x) * size_t(res.y) * size_t(res.z);
          Vector<float> vel_buf(total * 4, 0.0f);
          Vector<float> curl_buf(total * 4, 0.0f);
          Vector<float> dens_buf(total, 0.0f);
          Vector<float> temp_buf(total, 0.0f);
          GPU_texture_read(tex_or_zero(cur->velocity, res, vel_fmt), GPU_DATA_FLOAT, 0, vel_buf.data());
          GPU_texture_read(curl_dump->gpu_tex, GPU_DATA_FLOAT, 0, curl_buf.data());
          GPU_texture_read(
              tex_or_zero(cur->density, res, gpu::TextureFormat::SFLOAT_16), GPU_DATA_FLOAT, 0, dens_buf.data());
          GPU_texture_read(
              tex_or_zero(cur->temperature, res, gpu::TextureFormat::SFLOAT_16), GPU_DATA_FLOAT, 0, temp_buf.data());

          const int z_mid = std::clamp(vres / 2 - cur->grid_origin.z, 0, res.z - 1);
          const size_t plane = size_t(res.x) * size_t(res.y);
          const size_t z_off = size_t(z_mid) * plane;
          Vector<float> slice_rec(plane * 8, 0.0f);
          for (size_t i = 0; i < plane; i++) {
            const size_t idx = z_off + i;
            slice_rec[i * 8 + 0] = vel_buf[idx * 4 + 0];
            slice_rec[i * 8 + 1] = vel_buf[idx * 4 + 1];
            slice_rec[i * 8 + 2] = vel_buf[idx * 4 + 2];
            slice_rec[i * 8 + 3] = curl_buf[idx * 4 + 0];
            slice_rec[i * 8 + 4] = curl_buf[idx * 4 + 1];
            slice_rec[i * 8 + 5] = curl_buf[idx * 4 + 2];
            slice_rec[i * 8 + 6] = dens_buf[idx];
            slice_rec[i * 8 + 7] = temp_buf[idx];
          }
          char fpath[1024];
          std::snprintf(fpath, sizeof(fpath), "%s/pyro_slice_f%02d.bin", dump_dir, fnum);
          if (FILE *fp = std::fopen(fpath, "wb")) {
            const int32_t hdr[8] = {
                res.x, res.y, res.z, cur->grid_origin.x, cur->grid_origin.y, cur->grid_origin.z, vres, z_mid};
            std::fwrite(hdr, sizeof(int32_t), 8, fp);
            std::fwrite(slice_rec.data(), sizeof(float), slice_rec.size(), fp);
            std::fclose(fp);
          }
        }
      }
    }
    cur->divergence.reset();
    cur->pending_combustion = {};
    cur->in_sim_zone = false;
    const PyroBrickDispatch &completed = runtime_cache().bricks;
    cur->lighting_brick_id = completed.active ? completed.lighting_id : 0;
    return std::move(cur);
  }

  /* CPU Fallback Solver Step */
  const PyroField3DPtr cpu_fixed_div = cur->divergence;
  const PendingCombustion3D cpu_pending_comb = cur->pending_combustion;
  for (int step = 0; step < nsub; step++) {
    PyroField3DPtr step_div = cpu_fixed_div;
    if (cpu_pending_comb.active) {
      cur->divergence = step_div;
      cur->in_sim_zone = false;
      PyroVolumeDataPtr burned_vol = combustion_3d(context,
                                                   cur.ref(),
                                                   cpu_pending_comb.ignition_temp,
                                                   cpu_pending_comb.burn_rate,
                                                   cpu_pending_comb.smoke_emit,
                                                   cpu_pending_comb.heat_emit,
                                                   cpu_pending_comb.expansion,
                                                   cpu_pending_comb.flame_decay,
                                                   sub_dt);
      if (burned_vol) {
        cur->density = burned_vol->density;
        cur->temperature = burned_vol->temperature;
        cur->fuel = burned_vol->fuel;
        cur->flame = burned_vol->flame;
        step_div = burned_vol->divergence;
      }
    }
    if (project && cur->velocity) {
      const Span<float> v_in = cur->velocity->ensure_cpu();
      const Span<float> div_in = step_div ? step_div->ensure_cpu() : Span<float>();
      const int pcg_iters_1 = std::clamp(std::abs(mg_vcycles) * 3 + 1, 7, 9);
      FieldMut v_p(new_cpu_field_raw(res, 4, false));
      solve_project_cpu(res,
                        vres,
                        v_in,
                        div_in,
                        v_p->cpu_data,
                        pcg_iters_1,
                        boundary_mode,
                        gv,
                        wmask,
                        +1,
                        context.get_frame_number(),
                        step + 1);
      cur->velocity = std::move(v_p);
    }
    if (advect && cur->velocity) {
      auto adv_vol = advect_3d(context, cur.ref(), 0, false, boundary_mode, sub_dt, field_diss);
      cur->density = adv_vol->density;
      cur->temperature = adv_vol->temperature;
      cur->fuel = adv_vol->fuel;
      cur->flame = adv_vol->flame;
      cur->velocity = adv_vol->velocity;
      if (vel_diss > 0.0f && cur->velocity) {
        const float vm = std::exp(-vel_diss * sub_dt);
        FieldMut v_d(new_cpu_field_raw(res, 4, false));
        Span<float> src_v = cur->velocity->ensure_cpu();
        for (int64_t k = 0; k < src_v.size(); k++) {
          v_d->cpu_data[k] = src_v[k] * vm;
        }
        cur->velocity = std::move(v_d);
      }
      if (temp_cool > 0.0f && cur->temperature) {
        const float tm = std::exp(-temp_cool * sub_dt);
        FieldMut t_d(new_cpu_field_raw(res, 1, false));
        Span<float> src_t = cur->temperature->ensure_cpu();
        for (int64_t k = 0; k < src_t.size(); k++) {
          t_d->cpu_data[k] = src_t[k] * tm;
        }
        cur->temperature = std::move(t_d);
      }
    }
  }
  cur->divergence.reset();
  cur->pending_combustion = {};
  cur->in_sim_zone = false;
  return std::move(cur);
}

/* --------------------------------------------------------------------
 * Volumetric Scattering, Directional Shadow/AO & Raymarching
 * -------------------------------------------------------------------- */

void render_light_3d(Context &context,
                     const Domain &domain,
                     const PyroVolumeData &in_vol,
                     const float3 light_dir_in,
                     const Color light_col,
                     const float light_int,
                     const Color amb_col,
                     const float amb_int,
                     const Color smoke_col,
                     const float shadow_dens,
                     const float density_scale,
                     const float flame_int,
                     const float temp_scale,
                     const float scatter_glow,
                     const float scatter_radius,
                     const float ao_strength,
                     const float cam_yaw_deg,
                     const float cam_pitch_deg,
                     const float cam_dist,
                     const float cam_fov_deg,
                     const float3 target_offset,
                     const int steps,
                     const float jitter_seed,
                     Result *out_col,
                     Result *out_a,
                     const bool legacy_light_coupled_emission,
                     Result *out_emission)
{
  const bool need_col = (out_col && out_col->should_compute());
  const bool need_a = (out_a && out_a->should_compute());
  const bool need_em = (out_emission && out_emission->should_compute());
  if (!need_col && !need_a && !need_em) {
    return;
  }
  if (in_vol.sparse_display_dirty && in_vol.sparse_session_key != 0ULL) {
    if (PyroVolumeDataPtr mat = materialize_sparse_display_vol(context, in_vol)) {
      render_light_3d(context,
                      domain,
                      *mat,
                      light_dir_in,
                      light_col,
                      light_int,
                      amb_col,
                      amb_int,
                      smoke_col,
                      shadow_dens,
                      density_scale,
                      flame_int,
                      temp_scale,
                      scatter_glow,
                      scatter_radius,
                      ao_strength,
                      cam_yaw_deg,
                      cam_pitch_deg,
                      cam_dist,
                      cam_fov_deg,
                      target_offset,
                      steps,
                      jitter_seed,
                      out_col,
                      out_a,
                      legacy_light_coupled_emission,
                      out_emission);
      return;
    }
  }
  if (in_vol.is_empty()) {
    const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (context.use_gpu()) {
      if (out_col && out_col->should_compute()) {
        out_col->allocate_texture(domain, true);
        GPU_texture_clear(*out_col, GPU_DATA_FLOAT, zero);
      }
      if (out_a && out_a->should_compute()) {
        out_a->allocate_texture(domain, true);
        GPU_texture_clear(*out_a, GPU_DATA_FLOAT, zero);
      }
      if (out_emission && out_emission->should_compute()) {
        out_emission->allocate_texture(domain, true);
        GPU_texture_clear(*out_emission, GPU_DATA_FLOAT, zero);
      }
      pyro_barrier();
    }
    else {
      const int2 size = domain.data_size;
      if (out_col && out_col->should_compute()) {
        out_col->allocate_texture(domain, false, ResultStorageType::CPUImage);
        compositor::parallel_for(
            size, [&](const int2 texel) { out_col->store_pixel(texel, Color(0.0f, 0.0f, 0.0f, 0.0f)); });
      }
      if (out_a && out_a->should_compute()) {
        out_a->allocate_texture(domain, false, ResultStorageType::CPUImage);
        compositor::parallel_for(size, [&](const int2 texel) { out_a->store_pixel(texel, 0.0f); });
      }
      if (out_emission && out_emission->should_compute()) {
        out_emission->allocate_texture(domain, false, ResultStorageType::CPUImage);
        compositor::parallel_for(size, [&](const int2 texel) {
          out_emission->store_pixel(texel, Color(0.0f, 0.0f, 0.0f, 0.0f));
        });
      }
    }
    return;
  }

  const int3 res = in_vol.res;
  const int vres = in_vol.virtual_res;
  const float4 bmin_v = in_vol.origin_inv_vres();
  const float3 bmin(bmin_v.x, bmin_v.y, bmin_v.z);
  const float3 bsize = in_vol.bounds_size();
  const float inv_vres = bmin_v.w;
  const float dlen = math::length(light_dir_in);
  const float3 ldir = (dlen > 1e-6f) ? (light_dir_in / dlen) :
                                       math::normalize(float3(0.65f, 0.75f, 0.45f));

  const float yaw = cam_yaw_deg * (float(M_PI) / 180.0f);
  const float pitch = math::clamp(cam_pitch_deg, -89.0f, 89.0f) * (float(M_PI) / 180.0f);
  const float3 target = float3(0.5f, 0.48f, 0.5f) + target_offset;
  const float3 offset_dir(std::cos(pitch) * std::sin(yaw),
                          std::sin(pitch),
                          std::cos(pitch) * std::cos(yaw));
  const float dist = std::max(cam_dist, 0.5f);
  const float3 cam_pos = target + offset_dir * dist;
  const float3 cam_fwd = math::normalize(target - cam_pos);
  const float3 world_up(0.0f, 1.0f, 0.0f);
  float3 cam_right = math::cross(cam_fwd, world_up);
  if (math::length(cam_right) < 1e-5f) {
    cam_right = float3(1.0f, 0.0f, 0.0f);
  }
  else {
    cam_right = math::normalize(cam_right);
  }
  const float3 cam_up = math::normalize(math::cross(cam_right, cam_fwd));
  const float tan_half_fov = std::tan(
      math::clamp(cam_fov_deg, 5.0f, 150.0f) * 0.5f * (float(M_PI) / 180.0f));
  const float aspect = float(domain.data_size.x) / float(std::max(domain.data_size.y, 1));
  if (in_vol.brick_frame) {
    brickfx::Camera cam{};
    for (int k=0;k<3;k++) {
      cam.pos[k]=cam_pos[k]; cam.forward[k]=cam_fwd[k]; cam.right[k]=cam_right[k];
      cam.up[k]=cam_up[k]; cam.sun[k]=ldir[k];
    }
    cam.light[0]=light_col.r*light_int; cam.light[1]=light_col.g*light_int; cam.light[2]=light_col.b*light_int;
    cam.ambient[0]=amb_col.r*amb_int; cam.ambient[1]=amb_col.g*amb_int; cam.ambient[2]=amb_col.b*amb_int;
    cam.smoke[0]=smoke_col.r; cam.smoke[1]=smoke_col.g; cam.smoke[2]=smoke_col.b;
    cam.fov=tan_half_fov; cam.shadow=shadow_dens; cam.density=density_scale;
    cam.fire=flame_int; cam.temp=temp_scale; cam.scatter=scatter_glow; cam.radius=scatter_radius;
    cam.ao=ao_strength; cam.steps=float(steps); cam.legacy=int(legacy_light_coupled_emission);
    draw_pool(in_vol,domain,cam,out_col,out_a,out_emission);
    return;
  }


  if (context.use_gpu()) {
    const uint64_t lhash_0 = get_default_hash(ldir.x, ldir.y, ldir.z, light_col.r, light_col.g, light_col.b);
    const uint64_t lhash_1 = get_default_hash(lhash_0, light_int, amb_col.r, amb_col.g, amb_col.b, amb_int);
    const uint64_t lhash_2 = get_default_hash(lhash_1, smoke_col.r, smoke_col.g, smoke_col.b, shadow_dens, density_scale);
    const uint64_t lhash_3 = get_default_hash(lhash_2, flame_int, temp_scale, scatter_glow, scatter_radius, ao_strength);
    const uint64_t lhash_4 = get_default_hash(lhash_3, cam_yaw_deg, cam_pitch_deg, cam_dist, cam_fov_deg, steps);
    const uint64_t lhash_5 = get_default_hash(lhash_4, target_offset.x, target_offset.y, target_offset.z, int(legacy_light_coupled_emission));
    const uint64_t lhash = get_default_hash(lhash_5, in_vol.res.x, in_vol.res.y, in_vol.res.z);
    Pyro3DRuntimeCache &rc_lc = runtime_cache();
    if (rc_lc.light_cache.vol_ref.get() == &in_vol &&
        rc_lc.light_cache.params_hash == lhash &&
        rc_lc.light_cache.size == domain.data_size &&
        rc_lc.light_cache.col_tex && rc_lc.light_cache.a_tex && rc_lc.light_cache.em_tex)
    {
      if (out_col && out_col->should_compute()) {
        out_col->allocate_texture(domain, true);
        GPU_texture_copy(*out_col, rc_lc.light_cache.col_tex);
      }
      if (out_a && out_a->should_compute()) {
        out_a->allocate_texture(domain, true);
        GPU_texture_copy(*out_a, rc_lc.light_cache.a_tex);
      }
      if (out_emission && out_emission->should_compute()) {
        out_emission->allocate_texture(domain, true);
        GPU_texture_copy(*out_emission, rc_lc.light_cache.em_tex);
      }
      pyro_barrier();
      return;
    }

    const int64_t light_vox = int64_t(res.x) * res.y * res.z;
    if (rc_lc.pool_res != res) {
      plan_working_set(res, in_vol.half_velocity);
    }
    if (light_vox >= 18000000LL && !(rc_lc.keep_scratch && rc_lc.pool_res == res)) {
      drop_mg_pyramids();
      drain_idle_tex3d_pool();
    }
    gpu::Shader *prep_sh = context.get_shader("compositor_pyro3d_light_prep");
    gpu::Shader *scat_sh = context.get_shader("compositor_pyro3d_light_scatter");
    gpu::Shader *shad_sh = context.get_shader("compositor_pyro3d_light_shadow");
    gpu::Shader *brick_sh = context.get_shader("compositor_pyro3d_brick_max");
    gpu::Shader *ray_sh = context.get_shader("compositor_pyro3d_raymarch");
    if (prep_sh && scat_sh && shad_sh && brick_sh && ray_sh) {
      LightScratch3DGPU &ls = get_light_scratch(res);
      if (ls.scatter_src && ls.scatter_a && ls.shadow && ls.brick_max) {
        PerfScoped _p_light(&g_perf_stats.pyro_light_ms, false);
        PyroBrickDispatch &b = runtime_cache().bricks;
        const bool listed = in_vol.lighting_brick_id != 0 &&
                            in_vol.lighting_brick_id == b.lighting_id &&
                            ls.half_res * 2 == res;
        auto light_dispatch = [&](gpu::Shader *sh, const int3 size) {
          const bool use = listed && size == ls.half_res;
          gpu::StorageBuf *list = use ? b.list : b.dense_buffer();
          GPU_storagebuf_bind(list, GPU_shader_get_ssbo_binding(sh, "pyro_blocks"));
          if (use) {
            GPU_compute_dispatch_indirect(sh, b.small);
          }
          else {
            GPU_compute_dispatch(sh, uint((size.x + 7) / 8), uint((size.y + 3) / 4), uint((size.z + 3) / 4));
          }
          GPU_storagebuf_unbind(list);
          GPU_texture_unbind_all();
          GPU_texture_image_unbind_all();
          GPU_shader_unbind();
          pyro_image_barrier();
        };
        if (listed) {
          const float blank[4] = {};
          GPU_texture_clear(ls.scatter_src, GPU_DATA_FLOAT, blank);
          if (ls.shadow_res == ls.half_res) {
            GPU_texture_clear(ls.shadow, GPU_DATA_FLOAT, blank);
          }
          pyro_image_barrier();
        }
        gpu::Texture *d_tex = tex_or_zero(in_vol.density, res, gpu::TextureFormat::SFLOAT_16);
        gpu::Texture *t_tex = tex_or_zero(in_vol.temperature, res, gpu::TextureFormat::SFLOAT_16);
        gpu::Texture *fl_tex = tex_or_zero(in_vol.flame, res, gpu::TextureFormat::SFLOAT_16);

        /* Pass 0: Padded 24^3 brick-occupancy summary over tight AABB for empty-space skipping. */
        {
          PerfScoped _p_b(&g_perf_stats.light_brick_ms);
          GPU_shader_bind(brick_sh);
          bind_tex(brick_sh, "density_tx", d_tex);
          bind_tex(brick_sh, "temperature_tx", t_tex);
          bind_tex(brick_sh, "flame_tx", fl_tex);
          bind_img(brick_sh, "brick_img", ls.brick_max);
          dispatch3d(brick_sh, int3(24, 24, 24));
        }

        /* Pass 1: Downsampled half-res scatter source (emit RGB + sigma_t). */
        {
          PerfScoped _p_pr(&g_perf_stats.light_prep_ms);
          GPU_shader_bind(prep_sh);
          const float lp[4] = {density_scale, shadow_dens, flame_int, temp_scale};
          GPU_shader_uniform_4fv(prep_sh, "light_prep_params", lp);
          GPU_shader_uniform_1f(prep_sh, "scatter_glow", scatter_glow);
          bind_tex(prep_sh, "density_tx", d_tex);
          bind_tex(prep_sh, "temperature_tx", t_tex);
          bind_tex(prep_sh, "flame_tx", fl_tex);
          bind_img(prep_sh, "scatter_src_img", ls.scatter_src);
          light_dispatch(prep_sh, ls.half_res);
        }

        /* Pass 2: Half-res 3D Eddington Red-Black Gauss-Seidel scatter diffusion. */
        {
          PerfScoped _p_sc(&g_perf_stats.light_scatter_ms);
          if (scatter_glow > 1e-4f) {
            GPU_texture_copy(ls.scatter_a, ls.scatter_src);
            pyro_image_barrier();
            const float rad = std::max(scatter_radius, 0.015f);
            const float vres_half = float(std::max(vres, 1)) * 0.5f;
            GPU_shader_bind(scat_sh);
            GPU_shader_uniform_1f(scat_sh, "scatter_radius", rad);
            GPU_shader_uniform_1f(scat_sh, "omega", 1.0f);
            GPU_shader_uniform_1f(scat_sh, "virtual_res_half", vres_half);
            bind_tex(scat_sh, "src_tx", ls.scatter_src);
            bind_img(scat_sh, "scatter_img", ls.scatter_a);
            gpu::StorageBuf *scat_list = listed ? b.list : b.dense_buffer();
            GPU_storagebuf_bind(scat_list, GPU_shader_get_ssbo_binding(scat_sh, "pyro_blocks"));
            for (int s = 0; s < 6; s++) {
              for (int phase = 1; phase <= 2; phase++) {
                GPU_shader_uniform_1i(scat_sh, "rb_phase", phase);
                if (listed) {
                  GPU_compute_dispatch_indirect(scat_sh, b.small);
                }
                else {
                  GPU_compute_dispatch(scat_sh,
                                       uint((ls.half_res.x + 7) / 8),
                                       uint((ls.half_res.y + 3) / 4),
                                       uint((ls.half_res.z + 3) / 4));
                }
                pyro_image_barrier();
              }
            }
            GPU_storagebuf_unbind(scat_list);
            GPU_texture_unbind_all();
            GPU_texture_image_unbind_all();
            GPU_shader_unbind();
          }
          else {
            const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            GPU_texture_clear(ls.scatter_a, GPU_DATA_FLOAT, zero);
            pyro_image_barrier();
          }
        }

        /* Pass 3: Half-res directional sun shadow + world-space 3D crevice AO (8x leaner/faster). */
        if (light_vox >= 25000000LL) {
          GPU_flush();
        }
        const float sc[4] = {light_col.r, light_col.g, light_col.b, light_int};
        const float ac[4] = {amb_col.r, amb_col.g, amb_col.b, amb_int};
        {
          PerfScoped _p_sh(&g_perf_stats.light_shadow_ms);
          GPU_shader_bind(shad_sh);
          const float sd[4] = {ldir.x, ldir.y, ldir.z, shadow_dens};
          const float bmv[4] = {bmin.x, bmin.y, bmin.z, inv_vres};
          const float bsa[4] = {bsize.x, bsize.y, bsize.z, ao_strength};
          GPU_shader_uniform_4fv(shad_sh, "sun_dir_dens", sd);
          GPU_shader_uniform_4fv(shad_sh, "bounds_min_inv_vres", bmv);
          GPU_shader_uniform_4fv(shad_sh, "bounds_size_ao", bsa);
          bind_tex(shad_sh, "density_tx", d_tex);
          bind_img(shad_sh, "light_shadow_img", ls.shadow);
          light_dispatch(shad_sh, ls.shadow_res);
        }

        /* Pass 4: Tight-AABB 3D Perspective Volumetric Raymarch (crisp hardware trilinear). */
        if (light_vox >= 25000000LL) {
          GPU_flush();
        }
        if (rc_lc.light_cache.size != domain.data_size || !rc_lc.light_cache.col_tex ||
            !rc_lc.light_cache.a_tex || !rc_lc.light_cache.em_tex)
        {
          rc_lc.light_cache.free_textures();
          rc_lc.light_cache.col_tex = GPU_texture_create_2d("pyro3d_lc_col",
                                                            domain.data_size.x,
                                                            domain.data_size.y,
                                                            1,
                                                            gpu::TextureFormat::SFLOAT_16_16_16_16,
                                                            GPU_TEXTURE_USAGE_GENERAL,
                                                            nullptr);
          rc_lc.light_cache.a_tex = GPU_texture_create_2d("pyro3d_lc_a",
                                                          domain.data_size.x,
                                                          domain.data_size.y,
                                                          1,
                                                          gpu::TextureFormat::SFLOAT_16,
                                                          GPU_TEXTURE_USAGE_GENERAL,
                                                          nullptr);
          rc_lc.light_cache.em_tex = GPU_texture_create_2d("pyro3d_lc_em",
                                                           domain.data_size.x,
                                                           domain.data_size.y,
                                                           1,
                                                           gpu::TextureFormat::SFLOAT_16_16_16_16,
                                                           GPU_TEXTURE_USAGE_GENERAL,
                                                           nullptr);
          rc_lc.light_cache.size = domain.data_size;
        }
        if (rc_lc.light_cache.col_tex && rc_lc.light_cache.a_tex && rc_lc.light_cache.em_tex) {
          if (need_col) {
            out_col->allocate_texture(domain, true);
          }
          if (need_a) {
            out_a->allocate_texture(domain, true);
          }
          if (need_em) {
            out_emission->allocate_texture(domain, true);
          }

          {
            PerfScoped _p_rm(&g_perf_stats.light_raymarch_ms);
            GPU_shader_bind(ray_sh);
            const float c0[4] = {cam_pos.x, cam_pos.y, cam_pos.z, tan_half_fov};
            const float c1[4] = {cam_fwd.x, cam_fwd.y, cam_fwd.z, aspect};
            const float c2[4] = {cam_right.x, cam_right.y, cam_right.z, float(steps)};
            const float c3[4] = {cam_up.x, cam_up.y, cam_up.z, inv_vres};
            const float op[4] = {density_scale, flame_int, temp_scale, scatter_glow};
            const float sm[4] = {smoke_col.r, smoke_col.g, smoke_col.b, ao_strength};
            /* Fast multigrid volumes use voxel-bounded integration and hardware
             * filtered light fields, with no reduction of the output size. */
            int ray_diag = in_vol.half_velocity ? 9 : 0;
            if (const char *diag_env = std::getenv("GTE_PYRO3D_RAY_DIAG")) {
              ray_diag = std::atoi(diag_env);
            }
            const float bmp[4] = {bmin.x, bmin.y, bmin.z, float(ray_diag)};
            const float bsp[4] = {
                bsize.x, bsize.y, bsize.z, legacy_light_coupled_emission ? 1.0f : 0.0f};
            GPU_shader_uniform_4fv(ray_sh, "cam_pos_tanfov", c0);
            GPU_shader_uniform_4fv(ray_sh, "cam_fwd_aspect", c1);
            GPU_shader_uniform_4fv(ray_sh, "cam_right_steps", c2);
            GPU_shader_uniform_4fv(ray_sh, "cam_up_inv_vres", c3);
            GPU_shader_uniform_4fv(ray_sh, "optical_params", op);
            GPU_shader_uniform_4fv(ray_sh, "smoke_color", sm);
            GPU_shader_uniform_4fv(ray_sh, "sun_col_int", sc);
            GPU_shader_uniform_4fv(ray_sh, "amb_col_int", ac);
            GPU_shader_uniform_4fv(ray_sh, "bounds_min_pad", bmp);
            GPU_shader_uniform_4fv(ray_sh, "bounds_size_pad", bsp);

            bind_tex(ray_sh, "density_tx", d_tex);
            bind_tex(ray_sh, "temperature_tx", t_tex);
            bind_tex(ray_sh, "flame_tx", fl_tex);
            bind_tex(ray_sh, "scatter_tx", ls.scatter_a);
            bind_tex(ray_sh, "shadow_tx", ls.shadow);
            bind_tex(ray_sh, "brick_tx", ls.brick_max);

            /* Bind linked outputs directly; route unlinked outputs straight into
             * persistent light_cache textures to skip dummy allocations and copies. */
            if (need_col) {
              out_col->bind_as_image(ray_sh, "color_img");
            }
            else {
              bind_img(ray_sh, "color_img", rc_lc.light_cache.col_tex);
            }
            if (need_a) {
              out_a->bind_as_image(ray_sh, "alpha_img");
            }
            else {
              bind_img(ray_sh, "alpha_img", rc_lc.light_cache.a_tex);
            }
            if (need_em) {
              out_emission->bind_as_image(ray_sh, "emission_img");
            }
            else {
              bind_img(ray_sh, "emission_img", rc_lc.light_cache.em_tex);
            }
            dispatch_2d(ray_sh, domain.data_size);
          }

          if (need_col) {
            GPU_texture_copy(rc_lc.light_cache.col_tex, *out_col);
          }
          if (need_a) {
            GPU_texture_copy(rc_lc.light_cache.a_tex, *out_a);
          }
          if (need_em) {
            GPU_texture_copy(rc_lc.light_cache.em_tex, *out_emission);
          }
          const_cast<PyroVolumeData *>(&in_vol)->add_user();
          rc_lc.light_cache.vol_ref = PyroVolumeDataPtr(&in_vol);
          rc_lc.light_cache.params_hash = lhash;
          return;
        }
      }
    }
  }

  /* CPU Fallback 3D Raymarcher */
  const Span<float> d_in = in_vol.density ? in_vol.density->ensure_cpu() : Span<float>();
  const Span<float> t_in = in_vol.temperature ? in_vol.temperature->ensure_cpu() : Span<float>();
  const Span<float> fl_in = in_vol.flame ? in_vol.flame->ensure_cpu() : Span<float>();

  if (out_col && out_col->should_compute()) {
    out_col->allocate_texture(domain, false, ResultStorageType::CPUImage);
  }
  if (out_a && out_a->should_compute()) {
    out_a->allocate_texture(domain, false, ResultStorageType::CPUImage);
  }
  if (out_emission && out_emission->should_compute()) {
    out_emission->allocate_texture(domain, false, ResultStorageType::CPUImage);
  }

  const int2 size = domain.data_size;
  const int nsteps = std::clamp(steps, 8, 512);
  const float3 bmax = bmin + bsize;
  const float3 inv_bsize(1.0f / std::max(bsize.x, 1e-5f),
                         1.0f / std::max(bsize.y, 1e-5f),
                         1.0f / std::max(bsize.z, 1e-5f));
  const float3 soot(
      std::max(smoke_col.r, 0.0f), std::max(smoke_col.g, 0.0f), std::max(smoke_col.b, 0.0f));
  const float3 lcol(light_col.r * light_int, light_col.g * light_int, light_col.b * light_int);
  const float3 acol(amb_col.r * amb_int, amb_col.g * amb_int, amb_col.b * amb_int);

  compositor::parallel_for(size, [&](const int2 texel) {
    const float2 uv((float(texel.x) + 0.5f) / size.x, (float(texel.y) + 0.5f) / size.y);
    const float2 ndc = uv * 2.0f - 1.0f;
    float3 rdir = math::normalize(cam_fwd + cam_right * (ndc.x * aspect * tan_half_fov) +
                                  cam_up * (ndc.y * tan_half_fov));
    rdir.x = (std::abs(rdir.x) < 1e-6f) ? ((rdir.x >= 0.0f) ? 1e-6f : -1e-6f) : rdir.x;
    rdir.y = (std::abs(rdir.y) < 1e-6f) ? ((rdir.y >= 0.0f) ? 1e-6f : -1e-6f) : rdir.y;
    rdir.z = (std::abs(rdir.z) < 1e-6f) ? ((rdir.z >= 0.0f) ? 1e-6f : -1e-6f) : rdir.z;

    const float3 inv(1.0f / rdir.x, 1.0f / rdir.y, 1.0f / rdir.z);
    const float3 t0v = (bmin - cam_pos) * inv;
    const float3 t1v = (bmax - cam_pos) * inv;
    const float3 tmin = math::min(t0v, t1v);
    const float3 tmax = math::max(t0v, t1v);
    const float t_near = std::max({tmin.x, tmin.y, tmin.z, 0.0f});
    const float t_far = std::min({tmax.x, tmax.y, tmax.z});

    float3 accum(0.0f);
    float3 accum_emiss(0.0f);
    float T = 1.0f;

    if (t_far > t_near) {
      const float ds_user = (t_far - t_near) / float(nsteps);
      const float ds = std::clamp(std::min(ds_user, 0.5f * inv_vres), 3e-4f, 0.03f);
      const int march_steps = std::min(int(std::ceil((t_far - t_near) / ds)), 4096);
      uint jh = uint(texel.x) * 1973u + uint(texel.y) * 9277u +
                uint(int(jitter_seed * 127.0f)) * 26699u;
      jh = (jh ^ (jh >> 13u)) * 1274126177u;
      const float jit = float((jh ^ (jh >> 16u)) & 0x00FFFFFFu) / 16777215.0f;
      float t = t_near + ds * jit;

      for (int i = 0; i < march_steps; i++) {
        const float3 p_world = cam_pos + rdir * t;
        t += ds;
        const float3 p = (p_world - bmin) * inv_bsize;
        const float dens = std::max(cpu_sample_scalar(d_in, res, p, 0), 0.0f);
        const float temp = std::max(cpu_sample_scalar(t_in, res, p, 0), 0.0f);
        const float flm = std::max(cpu_sample_scalar(fl_in, res, p, 0), 0.0f);
        if (dens < 5e-4f && temp < 0.05f && flm < 1e-4f) {
          continue;
        }
        const float dens_f = dens * cpu_smoothstep(0.0005f, 0.008f, dens);
        const float sigma = dens_f * std::max(density_scale, 0.0f);
        const float alpha_step = 1.0f - std::exp(-sigma * ds);
        const float slice_att = (sigma > 1e-5f) ? (alpha_step / sigma) : ds;

        if (alpha_step > 1e-5f) {
          float opt = 0.0f;
          for (int k = 1; k <= 6; k++) {
            const float3 sp = (p_world + ldir * (0.08f * k) - bmin) * inv_bsize;
            opt += std::max(cpu_sample_scalar(d_in, res, sp, 0), 0.0f) * 0.08f;
          }
          const float sun_vis = std::exp(-opt * shadow_dens);
          const float fire_glow = std::max(flm, std::max(temp - 0.55f, 0.0f) * 0.45f) *
                                  scatter_glow * 0.18f;
          const float3 scat = cpu_blackbody(temp * temp_scale) * fire_glow;
          const float3 smoke_lit = soot * (lcol * sun_vis + acol);
          accum += (smoke_lit + scat * 0.5f) * (T * alpha_step);
        }
        const float temp_gate = cpu_smoothstep(0.62f, 1.55f, temp);
        const float fire_raw = std::max(flm * 1.50f,
                                        std::max(temp - 0.62f, 0.0f) * 0.82f * temp_gate);
        const float fire = fire_raw / (1.0f + 0.28f * fire_raw);
        if (fire > 1e-4f && flame_int > 1e-5f) {
          const float3 em_step = cpu_blackbody(temp * temp_scale) * (fire * flame_int * T * slice_att);
          accum += em_step;
          accum_emiss += em_step;
        }
        T *= (1.0f - alpha_step);
        if (T < 0.004f) {
          T = 0.0f;
          break;
        }
      }
    }

    const float a = math::clamp(1.0f - T, 0.0f, 1.0f);
    if (out_col && out_col->should_compute()) {
      out_col->store_pixel(texel, Color(accum.x, accum.y, accum.z, a));
    }
    if (out_a && out_a->should_compute()) {
      out_a->store_pixel(texel, a);
    }
    if (out_emission && out_emission->should_compute()) {
      out_emission->store_pixel(texel, Color(accum_emiss.x, accum_emiss.y, accum_emiss.z, a));
    }
  });
}

void render_preview_slice_3d(Context &context,
                             const Domain &domain,
                             const PyroVolumeData &in_vol,
                             const float slice_z,
                             Result *out_d,
                             Result *out_t,
                             Result *out_fl)
{
  if (in_vol.brick_frame) {
    brickfx::Camera cam{};
    cam.slice=1; cam.z=slice_z;
    draw_pool(in_vol,domain,cam,out_d,out_t,out_fl);
    return;
  }
  if (in_vol.sparse_display_dirty && in_vol.sparse_session_key != 0ULL) {
    if (PyroVolumeDataPtr mat = materialize_sparse_display_vol(context, in_vol)) {
      render_preview_slice_3d(context, domain, *mat, slice_z, out_d, out_t, out_fl);
      return;
    }
  }
  const int flags = ((out_d && out_d->should_compute()) ? 1 : 0) |
                    ((out_t && out_t->should_compute()) ? 2 : 0) |
                    ((out_fl && out_fl->should_compute()) ? 4 : 0);
  if (flags == 0) {
    return;
  }

  if (in_vol.is_empty()) {
    const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (context.use_gpu()) {
      if (flags & 1) {
        out_d->allocate_texture(domain, true);
        GPU_texture_clear(*out_d, GPU_DATA_FLOAT, zero);
      }
      if (flags & 2) {
        out_t->allocate_texture(domain, true);
        GPU_texture_clear(*out_t, GPU_DATA_FLOAT, zero);
      }
      if (flags & 4) {
        out_fl->allocate_texture(domain, true);
        GPU_texture_clear(*out_fl, GPU_DATA_FLOAT, zero);
      }
      pyro_barrier();
    }
    else {
      const int2 size = domain.data_size;
      if (flags & 1) {
        out_d->allocate_texture(domain, false, ResultStorageType::CPUImage);
        compositor::parallel_for(size, [&](const int2 texel) { out_d->store_pixel(texel, 0.0f); });
      }
      if (flags & 2) {
        out_t->allocate_texture(domain, false, ResultStorageType::CPUImage);
        compositor::parallel_for(size, [&](const int2 texel) { out_t->store_pixel(texel, 0.0f); });
      }
      if (flags & 4) {
        out_fl->allocate_texture(domain, false, ResultStorageType::CPUImage);
        compositor::parallel_for(size, [&](const int2 texel) { out_fl->store_pixel(texel, 0.0f); });
      }
    }
    return;
  }

  const int3 res = in_vol.res;
  const float3 bmin = in_vol.bounds_min();
  const float3 bsize = in_vol.bounds_size();
  if (context.use_gpu()) {
    if (gpu::Shader *sh = context.get_shader("compositor_pyro3d_preview_slice")) {
      Result dum_d = context.create_result(ResultType::Float);
      Result dum_t = context.create_result(ResultType::Float);
      Result dum_f = context.create_result(ResultType::Float);
      dum_d.set_reference_count(1);
      dum_t.set_reference_count(1);
      dum_f.set_reference_count(1);
      Result &rd = (out_d && out_d->should_compute()) ? *out_d : dum_d;
      Result &rt = (out_t && out_t->should_compute()) ? *out_t : dum_t;
      Result &rf = (out_fl && out_fl->should_compute()) ? *out_fl : dum_f;
      rd.allocate_texture(domain, true);
      rt.allocate_texture(domain, true);
      rf.allocate_texture(domain, true);

      GPU_shader_bind(sh);
      GPU_shader_uniform_1f(sh, "slice_z", slice_z);
      GPU_shader_uniform_1i(sh, "compute_flags", flags);
      const float bmp[4] = {bmin.x, bmin.y, bmin.z, 0.0f};
      const float bsp[4] = {bsize.x, bsize.y, bsize.z, 0.0f};
      GPU_shader_uniform_4fv(sh, "bounds_min_pad", bmp);
      GPU_shader_uniform_4fv(sh, "bounds_size_pad", bsp);
      bind_tex(sh, "density_tx", tex_or_zero(in_vol.density, res, gpu::TextureFormat::SFLOAT_16));
      bind_tex(
          sh, "temperature_tx", tex_or_zero(in_vol.temperature, res, gpu::TextureFormat::SFLOAT_16));
      bind_tex(sh, "flame_tx", tex_or_zero(in_vol.flame, res, gpu::TextureFormat::SFLOAT_16));
      rd.bind_as_image(sh, "density_img");
      rt.bind_as_image(sh, "temperature_img");
      rf.bind_as_image(sh, "flame_img");
      dispatch_2d(sh, domain.data_size);

      if (dum_d.is_allocated()) {
        dum_d.release();
      }
      if (dum_t.is_allocated()) {
        dum_t.release();
      }
      if (dum_f.is_allocated()) {
        dum_f.release();
      }
      return;
    }
  }

  /* CPU Fallback */
  const Span<float> d_in = in_vol.density ? in_vol.density->ensure_cpu() : Span<float>();
  const Span<float> t_in = in_vol.temperature ? in_vol.temperature->ensure_cpu() : Span<float>();
  const Span<float> fl_in = in_vol.flame ? in_vol.flame->ensure_cpu() : Span<float>();

  if (flags & 1) {
    out_d->allocate_texture(domain, false, ResultStorageType::CPUImage);
  }
  if (flags & 2) {
    out_t->allocate_texture(domain, false, ResultStorageType::CPUImage);
  }
  if (flags & 4) {
    out_fl->allocate_texture(domain, false, ResultStorageType::CPUImage);
  }

  const int2 size = domain.data_size;
  const float3 inv_bsize(1.0f / std::max(bsize.x, 1e-5f),
                         1.0f / std::max(bsize.y, 1e-5f),
                         1.0f / std::max(bsize.z, 1e-5f));
  compositor::parallel_for(size, [&](const int2 texel) {
    const float2 uv((float(texel.x) + 0.5f) / size.x, (float(texel.y) + 0.5f) / size.y);
    float md = 0.0f, mt = 0.0f, mfl = 0.0f;
    if (slice_z >= 0.0f) {
      const float3 uvw(uv.x, uv.y, math::clamp(slice_z, 0.0f, 1.0f));
      const float3 p = (uvw - bmin) * inv_bsize;
      if (flags & 1) {
        md = cpu_sample_scalar(d_in, res, p, 0);
      }
      if (flags & 2) {
        mt = cpu_sample_scalar(t_in, res, p, 0);
      }
      if (flags & 4) {
        mfl = cpu_sample_scalar(fl_in, res, p, 0);
      }
    }
    else {
      for (int k = 0; k < 24; k++) {
        const float3 uvw(uv.x, uv.y, (float(k) + 0.5f) / 24.0f);
        const float3 p = (uvw - bmin) * inv_bsize;
        if (flags & 1) {
          md = std::max(md, cpu_sample_scalar(d_in, res, p, 0));
        }
        if (flags & 2) {
          mt = std::max(mt, cpu_sample_scalar(t_in, res, p, 0));
        }
        if (flags & 4) {
          mfl = std::max(mfl, cpu_sample_scalar(fl_in, res, p, 0));
        }
      }
    }
    if (flags & 1) {
      out_d->store_pixel(texel, md);
    }
    if (flags & 2) {
      out_t->store_pixel(texel, mt);
    }
    if (flags & 4) {
      out_fl->store_pixel(texel, mfl);
    }
  });
}

bool perf_log_enabled()
{
  return g_perf_stats.active;
}

void perf_begin_cook()
{
  g_perf_stats = PyroPerfFrameStats{};
  g_perf_stats.active = read_perf_env();
  if (g_perf_stats.active) {
    g_perf_stats.cook_t0 = std::chrono::steady_clock::now();
  }
}

void perf_record_frame_sync(const double ms)
{
  if (g_perf_stats.active) {
    g_perf_stats.frame_sync_ms += ms;
  }
}

void perf_end_cook(const int frame)
{
  if (!g_perf_stats.active || !g_perf_stats.any_work) {
    g_perf_stats.active = false;
    return;
  }
  const double total_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - g_perf_stats.cook_t0)
                              .count();
  std::fprintf(
      stderr,
      "[Pyro3D PERF] f=%02d res=%dx%dx%d(v%d) cook=%.2fms | "
      "emit+forces=%.2f adapt_bounds=%.2f vorticity=%.2f mg_pcg=%.2f "
      "[div=%.2f rbgs=%.2f rrp=%.2f pcg=%.2f grad=%.2f] "
      "advect_scalars=%.2f advect_vel=%.2f "
      "pyro_light=%.2f [brick=%.2f prep=%.2f scat=%.2f shad=%.2f ray=%.2f] "
      "frame_sync=%.2f\n",
      frame,
      g_perf_stats.sim_res.x,
      g_perf_stats.sim_res.y,
      g_perf_stats.sim_res.z,
      g_perf_stats.sim_vres,
      total_ms,
      g_perf_stats.emit_forces_ms,
      g_perf_stats.adapt_bounds_ms,
      g_perf_stats.vorticity_ms,
      g_perf_stats.mg_pcg_ms,
      g_perf_stats.mg_div_ms,
      g_perf_stats.mg_rbgs_ms,
      g_perf_stats.mg_res_rest_prol_ms,
      g_perf_stats.mg_pcg_ops_ms,
      g_perf_stats.mg_grad_ms,
      g_perf_stats.advect_scalars_ms,
      g_perf_stats.advect_vel_ms,
      g_perf_stats.pyro_light_ms,
      g_perf_stats.light_brick_ms,
      g_perf_stats.light_prep_ms,
      g_perf_stats.light_scatter_ms,
      g_perf_stats.light_shadow_ms,
      g_perf_stats.light_raymarch_ms,
      g_perf_stats.frame_sync_ms);
  std::fflush(stderr);
  g_perf_stats.active = false;
}

PyroVolumeDataPtr import_sparse_bricks_3d(const uint64_t snapshot_id,
                                          const float4x4 &ob_to_world,
                                          const bool convert_z_up,
                                          const int max_res,
                                          const float padding,
                                          const float dens_scale,
                                          const float temp_scale,
                                          const float flame_scale,
                                          float3 &r_bmin,
                                          float3 &r_bmax,
                                          float &r_voxel)
{
  const brickfx::Api *api = brick_backend();
  if (!api || !api->ingest || snapshot_id == 0) {
    return nullptr;
  }
  struct Ctx {
    const brickfx::Api *api;
    float4x4 ob_to_world;
    float4x4 world_to_ob;
    bool convert_z_up;
    int max_res;
    float padding;
    float dens_scale, temp_scale, flame_scale;
    float3 bmin, bmax;
    float voxel;
    PyroVolumeDataPtr out;
  };
  Ctx ctx{api,
          ob_to_world,
          math::invert(ob_to_world),
          convert_z_up,
          max_res,
          padding,
          dens_scale,
          temp_scale,
          flame_scale,
          float3(0.0f),
          float3(0.0f),
          1.0f / 96.0f,
          nullptr};
  auto consume = [](const geometry::PyroBrickView &v, void *user) -> bool {
    Ctx &c = *static_cast<Ctx *>(user);
    if (v.count <= 0 || v.dx <= 0.0f || v.bounds[0] > v.bounds[3] ||
        v.bounds[1] > v.bounds[4] || v.bounds[2] > v.bounds[5])
    {
      return false;
    }
    const float sx = math::length(
        float3(c.ob_to_world[0][0], c.ob_to_world[0][1], c.ob_to_world[0][2]));
    const float min_vdb_dx = v.dx * std::max(sx, 1e-4f);
    float3 wmin(1.0e30f), wmax(-1.0e30f);
    const float3 p0(v.origin[0] + v.bounds[0] * v.dx,
                    v.origin[1] + v.bounds[1] * v.dx,
                    v.origin[2] + v.bounds[2] * v.dx);
    const float3 p1(v.origin[0] + (v.bounds[3] + 1) * v.dx,
                    v.origin[1] + (v.bounds[4] + 1) * v.dx,
                    v.origin[2] + (v.bounds[5] + 1) * v.dx);
    for (int cz = 0; cz < 2; ++cz) {
      for (int cy = 0; cy < 2; ++cy) {
        for (int cx = 0; cx < 2; ++cx) {
          const float3 pl(cx ? p1.x : p0.x, cy ? p1.y : p0.y, cz ? p1.z : p0.z);
          const float3 pw = math::transform_point(c.ob_to_world, pl);
          wmin = math::min(wmin, pw);
          wmax = math::max(wmax, pw);
        }
      }
    }
    c.bmin = wmin;
    c.bmax = wmax;
    const float3 gmin = c.convert_z_up ? float3(wmin.x, wmin.z, -wmax.y) : wmin;
    const float3 gmax = c.convert_z_up ? float3(wmax.x, wmax.z, -wmin.y) : wmax;
    const float3 gcent = 0.5f * (gmin + gmax);
    const float3 gspan = math::max(gmax - gmin, float3(min_vdb_dx));
    const float max_span = std::max({gspan.x, gspan.y, gspan.z, 1.0e-4f});
    const float scale_to_gte = (1.0f - 2.0f * c.padding) / max_span;
    const float norm_dx = std::max(min_vdb_dx * scale_to_gte, 1.0f / float(c.max_res));
    const int vres = std::clamp(int(std::round(1.0f / norm_dx)), 16, c.max_res);
    c.voxel = 1.0f / float(vres);

    brickfx::Ingest ing{};
    ing.resolution = vres;
    ing.count = v.count;
    ing.convert_z_up = c.convert_z_up ? 1 : 0;
    std::copy_n(v.bounds, 6, ing.bounds);
    std::copy_n(v.origin, 3, ing.origin);
    ing.dx = v.dx;
    ing.scale_to_gte = scale_to_gte;
    ing.gcent[0] = gcent.x;
    ing.gcent[1] = gcent.y;
    ing.gcent[2] = gcent.z;
    ing.dens_scale = c.dens_scale;
    ing.temp_scale = c.temp_scale;
    ing.flame_scale = c.flame_scale;
    std::memcpy(ing.ob_to_world, c.ob_to_world.ptr(), 16 * sizeof(float));
    std::memcpy(ing.world_to_ob, c.world_to_ob.ptr(), 16 * sizeof(float));
    ing.coords = v.coords;
    ing.density = v.density;
    ing.temperature = v.temperature;
    ing.flame = v.flame;
    ing.vx = v.vx;
    ing.vy = v.vy;
    ing.vz = v.vz;

    void *handle = c.api->ingest(&ing);
    if (!handle) {
      return false;
    }
    const float3 nmin = float3(0.5f) + (gmin - gcent) * scale_to_gte;
    const float3 nmax = float3(0.5f) + (gmax - gcent) * scale_to_gte;
    const int3 go(std::clamp(int(std::floor(nmin.x * vres)) - 1, 0, vres - 1),
                  std::clamp(int(std::floor(nmin.y * vres)) - 1, 0, vres - 1),
                  std::clamp(int(std::floor(nmin.z * vres)) - 1, 0, vres - 1));
    const int3 ge(std::clamp(int(std::ceil(nmax.x * vres)) + 1, go.x + 1, vres),
                  std::clamp(int(std::ceil(nmax.y * vres)) + 1, go.y + 1, vres),
                  std::clamp(int(std::ceil(nmax.z * vres)) + 1, go.z + 1, vres));
    const int3 res = math::max(ge - go, int3(1));
    auto *vol = new PyroVolumeData(vres, go, res);
    vol->ground_collision = false;
    vol->boundary_mode = 0;
    vol->brick_frame = std::make_shared<BrickFrame>();
    vol->brick_frame->api = c.api;
    vol->brick_frame->state = std::shared_ptr<void>(handle, c.api->release);
    c.out = PyroVolumeDataPtr(vol);
    return true;
  };
  if (geometry::pyro_visit_bricks(snapshot_id, nullptr, consume, &ctx) && ctx.out) {
    r_bmin = ctx.bmin;
    r_bmax = ctx.bmax;
    r_voxel = ctx.voxel;
    return ctx.out;
  }
  return nullptr;
}

}  // namespace blender::nodes::pyro3d
