/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>
#include <cstring>

#include "BLI_index_range.hh"
#include "BLI_map.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_stack.hh"
#include "BLI_task.hh"
#include "BLI_ustring.hh"

#include "DNA_node_types.h"

#include "BKE_node.hh"
#include "BKE_node_runtime.hh"

#include "COM_utilities.hh"

#include "GPU_compute.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "NOD_image_pyro_volume3d.hh"
#include "NOD_image_sim_zone.hh"

namespace blender::nodes::pyro3d {

using namespace blender::compositor;

/* --------------------------------------------------------------------
 * Pool, Multigrid Pyramid, Light Scratch & Session Caches
 * -------------------------------------------------------------------- */

namespace {

static bool g_pool_shutting_down = false;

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
  gpu::Texture *p_b = nullptr;
  gpu::Texture *rhs = nullptr;
  gpu::Texture *res = nullptr;
};

struct MGPyramid3DGPU {
  int3 base_res = int3(0);
  Vector<MGLevel3DGPU> levels;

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
        if (lvl.p_b) {
          GPU_texture_free(lvl.p_b);
        }
        if (lvl.rhs) {
          GPU_texture_free(lvl.rhs);
        }
        if (lvl.res) {
          GPU_texture_free(lvl.res);
        }
      }
      lvl.p_a = lvl.p_b = lvl.rhs = lvl.res = nullptr;
    }
    levels.clear();
  }
};

struct LightScratch3DGPU {
  int3 full_res = int3(0);
  int3 half_res = int3(0);
  gpu::Texture *scatter_src = nullptr;
  gpu::Texture *scatter_a = nullptr;
  gpu::Texture *scatter_b = nullptr;
  gpu::Texture *shadow = nullptr;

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
      if (scatter_b) {
        GPU_texture_free(scatter_b);
      }
      if (shadow) {
        GPU_texture_free(shadow);
      }
    }
    scatter_src = scatter_a = scatter_b = shadow = nullptr;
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

struct Pyro3DRuntimeCache {
  Map<Tex3DPoolKey, Vector<gpu::Texture *>> tex_pool;
  Map<Tex3DPoolKey, gpu::Texture *> zero_textures;
  Map<Int3Key, std::unique_ptr<MGPyramid3DGPU>> mg_pyramids;
  Map<Int3Key, std::unique_ptr<LightScratch3DGPU>> light_scratches;
  Map<image_sim_zone::SimZoneKey, Pyro3DSimSession> sessions;
  int pooled_count = 0;
};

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

static void pyro_barrier()
{
  GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH |
                     GPU_BARRIER_TEXTURE_UPDATE);
}

static gpu::Texture *create_tex3d_internal(const int3 res,
                                         const gpu::TextureFormat fmt,
                                         const bool clear_zero,
                                         const char *label)
{
  gpu::Texture *tex = GPU_texture_create_3d(
      label, res.x, res.y, res.z, 1, fmt, GPU_TEXTURE_USAGE_GENERAL, nullptr);
  if (tex != nullptr) {
    GPU_texture_filter_mode(tex, true);
    GPU_texture_extend_mode(tex, GPU_SAMPLER_EXTEND_MODE_EXTEND);
    if (clear_zero) {
      const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      GPU_texture_clear(tex, GPU_DATA_FLOAT, zero);
      pyro_barrier();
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
    if (tex != nullptr) {
      GPU_texture_filter_mode(tex, true);
      GPU_texture_extend_mode(tex, GPU_SAMPLER_EXTEND_MODE_EXTEND);
      if (clear_zero) {
        const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        GPU_texture_clear(tex, GPU_DATA_FLOAT, zero);
        pyro_barrier();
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
  if (rc.pooled_count >= 96) {
    GPU_texture_free(tex);
    return;
  }
  const Tex3DPoolKey key{res, int(fmt)};
  rc.tex_pool.lookup_or_add_default(key).append(tex);
  rc.pooled_count++;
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
  std::unique_ptr<MGPyramid3DGPU> &ptr = rc.mg_pyramids.lookup_or_add_default(key);
  if (!ptr || ptr->base_res != res || ptr->levels.is_empty()) {
    ptr = std::make_unique<MGPyramid3DGPU>();
    ptr->base_res = res;
    int3 cur = res;
    for (int l = 0; l < 6; l++) {
      MGLevel3DGPU lvl;
      lvl.size = cur;
      lvl.p_a = create_tex3d_internal(cur, gpu::TextureFormat::SFLOAT_16, true, "pyro3d_mg_pa");
      lvl.p_b = create_tex3d_internal(cur, gpu::TextureFormat::SFLOAT_16, true, "pyro3d_mg_pb");
      lvl.rhs = create_tex3d_internal(cur, gpu::TextureFormat::SFLOAT_16, true, "pyro3d_mg_rhs");
      lvl.res = create_tex3d_internal(cur, gpu::TextureFormat::SFLOAT_16, true, "pyro3d_mg_res");
      ptr->levels.append(lvl);
      const int min_d = std::min({cur.x, cur.y, cur.z});
      if (min_d <= 6 || cur.x <= 8 || cur.y <= 8 || cur.z <= 8) {
        break;
      }
      cur = int3(std::max(cur.x / 2, 4), std::max(cur.y / 2, 4), std::max(cur.z / 2, 4));
    }
  }
  return *ptr;
}

static LightScratch3DGPU &get_light_scratch(const int3 full_res)
{
  const int3 hres(std::max(full_res.x / 2, 8),
                  std::max(full_res.y / 2, 8),
                  std::max(full_res.z / 2, 8));
  Pyro3DRuntimeCache &rc = runtime_cache();
  const Int3Key key{full_res};
  std::unique_ptr<LightScratch3DGPU> &ptr = rc.light_scratches.lookup_or_add_default(key);
  if (!ptr || ptr->full_res != full_res || ptr->half_res != hres || ptr->scatter_src == nullptr ||
      ptr->shadow == nullptr)
  {
    ptr = std::make_unique<LightScratch3DGPU>();
    ptr->full_res = full_res;
    ptr->half_res = hres;
    ptr->scatter_src = create_tex3d_internal(
        hres, gpu::TextureFormat::SFLOAT_16_16_16_16, true, "pyro3d_lsrc");
    ptr->scatter_a = create_tex3d_internal(
        hres, gpu::TextureFormat::SFLOAT_16_16_16_16, true, "pyro3d_lsca");
    ptr->scatter_b = create_tex3d_internal(
        hres, gpu::TextureFormat::SFLOAT_16_16_16_16, true, "pyro3d_lscb");
    ptr->shadow = create_tex3d_internal(
        full_res, gpu::TextureFormat::SFLOAT_16_16_16_16, true, "pyro3d_lshad");
  }
  return *ptr;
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

static void dispatch3d(gpu::Shader *sh, const int3 size)
{
  GPU_compute_dispatch(sh,
                       uint((size.x + 3) / 4),
                       uint((size.y + 3) / 4),
                       uint((size.z + 3) / 4));
  GPU_texture_unbind_all();
  GPU_texture_image_unbind_all();
  GPU_shader_unbind();
  pyro_barrier();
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
  f->channels = (fmt == gpu::TextureFormat::SFLOAT_16) ? 1 : 4;
  f->gpu_tex = acquire_pooled_tex3d(res, fmt, clear_zero);
  return f;
}

static PyroField3D *new_cpu_field_raw(const int3 res, const int channels, const bool clear_zero)
{
  PyroField3D *f = new PyroField3D();
  f->res = res;
  f->channels = channels;
  f->gpu_fmt = (channels == 1) ? gpu::TextureFormat::SFLOAT_16 :
                                 gpu::TextureFormat::SFLOAT_16_16_16_16;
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
  PyroVolumeData *v = new PyroVolumeData(src.res);
  v->ground_collision = src.ground_collision;
  v->ground_height = src.ground_height;
  v->boundary_mode = src.boundary_mode;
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
  pyro_barrier();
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
  f->channels = (fmt == gpu::TextureFormat::SFLOAT_16) ? 1 : 4;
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
                                 gpu::TextureFormat::SFLOAT_16_16_16_16;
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
      pyro_barrier();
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
    pyro_barrier();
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
  PyroVolumeData *v = new PyroVolumeData(res);
  v->ground_collision = ground_collision;
  v->ground_height = ground_height;
  v->boundary_mode = boundary_mode;
  return PyroVolumeDataPtr(v);
}

ImplicitSharingPtr<PyroVolumeData> clone_volume_mutable(const PyroVolumeData &src)
{
  PyroVolumeData *v = new PyroVolumeData(src.res);
  v->ground_collision = src.ground_collision;
  v->ground_height = src.ground_height;
  v->boundary_mode = src.boundary_mode;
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
  }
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

  for (gpu::Texture *t : rc->zero_textures.values()) {
    if (has_ctx && t != nullptr) {
      GPU_texture_free(t);
    }
  }
  rc->zero_textures.clear();

  rc->mg_pyramids.clear();
  rc->light_scratches.clear();

  delete rc;
  rc = nullptr;
}

int resume_frame(const bNodeTree &ntree,
                 const Scene &scene,
                 const int target_frame,
                 const Set<int> *demanded_nodes)
{
  const int start_frame = image_sim_zone::scene_sim_start_frame(scene);
  if (target_frame <= start_frame) {
    return target_frame;
  }
  ntree.ensure_topology_cache();
  const uint uid = ntree.id.session_uid;
  int earliest = target_frame;
  constexpr int k_max_scrub_steps = 64;

  for (const bNode *node : ntree.all_nodes()) {
    if (!node || node->is_muted() || !node->is_type("ImageNodePyroSimOutput"_ustr) ||
        (demanded_nodes != nullptr && !demanded_nodes->contains(node->identifier)))
    {
      continue;
    }
    Pyro3DSimSession *s = lookup_session_ptr(uid, node->identifier);
    if (!s || s->last_solved == INT_MIN || s->last_solved > target_frame) {
      reset_zone(uid, node->identifier);
      const int resume = math::max(start_frame, target_frame - k_max_scrub_steps);
      earliest = math::min(earliest, resume);
    }
    else if (s->last_solved < target_frame) {
      const int resume = math::max(s->last_solved + 1, target_frame - k_max_scrub_steps);
      earliest = math::min(earliest, resume);
    }
  }
  return earliest;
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

inline float cpu_sample_scalar(Span<float> data, const int3 res, const float3 p, const int bmode)
{
  if (data.is_empty()) {
    return 0.0f;
  }
  if (bmode == 0 && (p.x < 0.0f || p.x > 1.0f || p.y < 0.0f || p.y > 1.0f || p.z < 0.0f || p.z > 1.0f))
  {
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

inline float3 cpu_sample_vel(Span<float> data, const int3 res, const float3 p, const int bmode)
{
  if (data.is_empty()) {
    return float3(0.0f);
  }
  if (bmode == 0 && (p.x < 0.0f || p.x > 1.0f || p.y < 0.0f || p.y > 1.0f || p.z < 0.0f || p.z > 1.0f))
  {
    return float3(0.0f);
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
  const auto at = [&](int x, int y, int z) -> float3 {
    const size_t base = vidx(x, y, z, res) * 4;
    return float3(data[base], data[base + 1], data[base + 2]);
  };
  const float3 c00 = math::interpolate(at(x0, y0, z0), at(x1, y0, z0), tx);
  const float3 c10 = math::interpolate(at(x0, y1, z0), at(x1, y1, z0), tx);
  const float3 c01 = math::interpolate(at(x0, y0, z1), at(x1, y0, z1), tx);
  const float3 c11 = math::interpolate(at(x0, y1, z1), at(x1, y1, z1), tx);
  return math::interpolate(math::interpolate(c00, c10, ty), math::interpolate(c01, c11, ty), tz);
}

inline float3 cpu_blackbody(float t)
{
  float k = std::max(t, 0.0f);
  if (k > 3.0f) {
    k = 3.0f + std::log(1.0f + (k - 3.0f)) * 0.90f;
  }
  const float3 c0(0.0f, 0.0f, 0.0f);
  const float3 c1(0.45f, 0.015f, 0.001f);
  const float3 c2(1.65f, 0.28f, 0.015f);
  const float3 c3(3.10f, 1.05f, 0.16f);
  const float3 c4(4.60f, 2.85f, 1.15f);
  const float3 c5(5.80f, 4.95f, 3.60f);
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

}  // namespace

/* --------------------------------------------------------------------
 * Emit 3D
 * -------------------------------------------------------------------- */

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
                          const float noise_seed)
{
  const PyroVolumeData base_empty(default_res);
  const PyroVolumeData &src = (in_vol != nullptr && in_vol->res.x >= 8) ? *in_vol : base_empty;
  const int3 res = src.res;

  VolMut out = clone_vol_mut(src);
  if (amount <= 1e-6f && mode == 0) {
    return std::move(out);
  }

  if (context.use_gpu()) {
    if (gpu::Shader *sh = context.get_shader("compositor_pyro3d_emit")) {
      FieldMut d_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
      FieldMut t_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
      FieldMut f_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
      FieldMut v_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16_16_16_16, false));
      FieldMut div_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));

      GPU_shader_bind(sh);
      const float cs[4] = {center.x, center.y, center.z, float(shape)};
      const float rm[4] = {
          std::max(radius.x, 1e-4f), std::max(radius.y, 1e-4f), std::max(radius.z, 1e-4f), float(mode)};
      const float sc[4] = {
          amount * dens_scale, amount * temp_scale, amount * fuel_scale, amount * div_scale};
      const float vs[4] = {
          amount * src_vel.x, amount * src_vel.y, amount * src_vel.z, amount * radial_burst};
      const float np[4] = {noise_scale, noise_amp, noise_seed, amount * vel_noise};
      GPU_shader_uniform_4fv(sh, "center_shape", cs);
      GPU_shader_uniform_4fv(sh, "radius_mode", rm);
      GPU_shader_uniform_4fv(sh, "scale_d_t_f_div", sc);
      GPU_shader_uniform_4fv(sh, "vel_src_burst", vs);
      GPU_shader_uniform_4fv(sh, "noise_params", np);

      bind_tex(sh, "density_tx", tex_or_zero(src.density, res, gpu::TextureFormat::SFLOAT_16));
      bind_tex(
          sh, "temperature_tx", tex_or_zero(src.temperature, res, gpu::TextureFormat::SFLOAT_16));
      bind_tex(sh, "fuel_tx", tex_or_zero(src.fuel, res, gpu::TextureFormat::SFLOAT_16));
      bind_tex(
          sh, "velocity_tx", tex_or_zero(src.velocity, res, gpu::TextureFormat::SFLOAT_16_16_16_16));
      bind_tex(sh, "div_tx", tex_or_zero(src.divergence, res, gpu::TextureFormat::SFLOAT_16));

      bind_img(sh, "density_img", d_out->gpu_tex);
      bind_img(sh, "temperature_img", t_out->gpu_tex);
      bind_img(sh, "fuel_img", f_out->gpu_tex);
      bind_img(sh, "velocity_img", v_out->gpu_tex);
      bind_img(sh, "div_img", div_out->gpu_tex);

      dispatch3d(sh, res);

      out->density = std::move(d_out);
      out->temperature = std::move(t_out);
      out->fuel = std::move(f_out);
      out->velocity = std::move(v_out);
      out->divergence = std::move(div_out);
      return std::move(out);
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

  const float3 rad(
      std::max(radius.x, 1e-4f), std::max(radius.y, 1e-4f), std::max(radius.z, 1e-4f));
  const float n_scale = std::max(noise_scale, 0.1f);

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

          const float3 pos((float(x) + 0.5f) / res.x,
                           (float(y) + 0.5f) / res.y,
                           (float(z) + 0.5f) / res.z);
          const float3 rel = (pos - center) / rad;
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

          const float3 off = pos - center;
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
  const int3 res = in_vol.res;
  VolMut out = clone_vol_mut(in_vol);
  if (dt <= 0.0f) {
    return std::move(out);
  }

  if (context.use_gpu()) {
    if (gpu::Shader *sh = context.get_shader("compositor_pyro3d_combustion")) {
      FieldMut d_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
      FieldMut t_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
      FieldMut f_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
      FieldMut fl_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
      FieldMut div_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));

      GPU_shader_bind(sh);
      const float bp[4] = {ignition_temp, burn_rate, smoke_emit, heat_emit};
      const float ep[4] = {expansion, flame_decay, dt, 0.0f};
      GPU_shader_uniform_4fv(sh, "burn_params", bp);
      GPU_shader_uniform_4fv(sh, "expand_params", ep);

      bind_tex(sh, "density_tx", tex_or_zero(in_vol.density, res, gpu::TextureFormat::SFLOAT_16));
      bind_tex(
          sh, "temperature_tx", tex_or_zero(in_vol.temperature, res, gpu::TextureFormat::SFLOAT_16));
      bind_tex(sh, "fuel_tx", tex_or_zero(in_vol.fuel, res, gpu::TextureFormat::SFLOAT_16));
      bind_tex(sh, "flame_tx", tex_or_zero(in_vol.flame, res, gpu::TextureFormat::SFLOAT_16));
      bind_tex(sh, "div_tx", tex_or_zero(in_vol.divergence, res, gpu::TextureFormat::SFLOAT_16));

      bind_img(sh, "density_img", d_out->gpu_tex);
      bind_img(sh, "temperature_img", t_out->gpu_tex);
      bind_img(sh, "fuel_img", f_out->gpu_tex);
      bind_img(sh, "flame_img", fl_out->gpu_tex);
      bind_img(sh, "div_img", div_out->gpu_tex);

      dispatch3d(sh, res);

      out->density = std::move(d_out);
      out->temperature = std::move(t_out);
      out->fuel = std::move(f_out);
      out->flame = std::move(fl_out);
      out->divergence = std::move(div_out);
      return std::move(out);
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
  const int3 res = in_vol.res;
  VolMut out = clone_vol_mut(in_vol);
  if (dt <= 0.0f || (std::abs(buoyancy) <= 1e-7f && std::abs(gravity) <= 1e-7f)) {
    return std::move(out);
  }

  const float dlen = math::length(dir_in);
  const float3 dir = (dlen > 1e-6f) ? (dir_in / dlen) : float3(0.0f, 1.0f, 0.0f);

  if (context.use_gpu()) {
    if (gpu::Shader *sh = context.get_shader("compositor_pyro3d_buoyancy")) {
      FieldMut v_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16_16_16_16, false));
      GPU_shader_bind(sh);
      const float ddt[4] = {dir.x, dir.y, dir.z, dt};
      const float fp[4] = {buoyancy, gravity, ambient_temp, 0.0f};
      GPU_shader_uniform_4fv(sh, "dir_dt", ddt);
      GPU_shader_uniform_4fv(sh, "force_params", fp);
      bind_tex(sh,
               "velocity_tx",
               tex_or_zero(in_vol.velocity, res, gpu::TextureFormat::SFLOAT_16_16_16_16));
      bind_tex(sh, "density_tx", tex_or_zero(in_vol.density, res, gpu::TextureFormat::SFLOAT_16));
      bind_tex(
          sh, "temperature_tx", tex_or_zero(in_vol.temperature, res, gpu::TextureFormat::SFLOAT_16));
      bind_img(sh, "velocity_img", v_out->gpu_tex);
      dispatch3d(sh, res);
      out->velocity = std::move(v_out);
      return std::move(out);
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
  const int3 res = in_vol.res;
  VolMut out = clone_vol_mut(in_vol);
  if (dt <= 0.0f || std::abs(strength) <= 1e-7f) {
    return std::move(out);
  }

  const PyroField3DPtr ctrl_field = (control_mode == 1) ? in_vol.density :
                                    (control_mode == 2) ? in_vol.temperature :
                                                          nullptr;

  if (context.use_gpu()) {
    if (gpu::Shader *sh = context.get_shader("compositor_pyro3d_turbulence")) {
      FieldMut v_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16_16_16_16, false));
      GPU_shader_bind(sh);
      const float tp[4] = {strength * dt, scale, roughness, time};
      GPU_shader_uniform_4fv(sh, "turb_params", tp);
      GPU_shader_uniform_1i(sh, "octaves", std::clamp(octaves, 1, 6));
      GPU_shader_uniform_1i(sh, "control_mode", control_mode);
      bind_tex(sh,
               "velocity_tx",
               tex_or_zero(in_vol.velocity, res, gpu::TextureFormat::SFLOAT_16_16_16_16));
      bind_tex(sh, "control_tx", tex_or_zero(ctrl_field, res, gpu::TextureFormat::SFLOAT_16));
      bind_img(sh, "velocity_img", v_out->gpu_tex);
      dispatch3d(sh, res);
      out->velocity = std::move(v_out);
      return std::move(out);
    }
  }

  /* CPU fallback */
  FieldMut v_out(new_cpu_field_raw(res, 4, false));
  const Span<float> v_in = in_vol.velocity ? in_vol.velocity->ensure_cpu() : Span<float>();
  const Span<float> c_in = ctrl_field ? ctrl_field->ensure_cpu() : Span<float>();
  const int oct = std::clamp(octaves, 1, 6);
  const float rgh = std::max(math::clamp(roughness, 0.0f, 1.0f), 0.1f);
  const float sc = std::max(scale, 0.05f);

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
            const float3 pos((float(x) + 0.5f) / res.x,
                             (float(y) + 0.5f) / res.y,
                             (float(z) + 0.5f) / res.z);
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
  const int3 res = in_vol.res;
  VolMut out = clone_vol_mut(in_vol);
  if (dt <= 0.0f || std::abs(strength) <= 1e-7f) {
    return std::move(out);
  }

  const PyroField3DPtr ctrl_field = (control_mode == 1) ? in_vol.density :
                                    (control_mode == 2) ? in_vol.temperature :
                                                          nullptr;

  if (context.use_gpu()) {
    if (gpu::Shader *sh = context.get_shader("compositor_pyro3d_disturbance")) {
      FieldMut v_out(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16_16_16_16, false));
      GPU_shader_bind(sh);
      const float dp[4] = {strength, scale, seed, dt};
      GPU_shader_uniform_4fv(sh, "disturb_params", dp);
      GPU_shader_uniform_1i(sh, "rotate_only", rotate_only ? 1 : 0);
      GPU_shader_uniform_1i(sh, "control_mode", control_mode);
      bind_tex(sh,
               "velocity_tx",
               tex_or_zero(in_vol.velocity, res, gpu::TextureFormat::SFLOAT_16_16_16_16));
      bind_tex(sh, "control_tx", tex_or_zero(ctrl_field, res, gpu::TextureFormat::SFLOAT_16));
      bind_img(sh, "velocity_img", v_out->gpu_tex);
      dispatch3d(sh, res);
      out->velocity = std::move(v_out);
      return std::move(out);
    }
  }

  /* CPU fallback */
  FieldMut v_out(new_cpu_field_raw(res, 4, false));
  const Span<float> v_in = in_vol.velocity ? in_vol.velocity->ensure_cpu() : Span<float>();
  const Span<float> c_in = ctrl_field ? ctrl_field->ensure_cpu() : Span<float>();
  const float sc = std::max(scale, 0.1f);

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
            const float3 pos((float(x) + 0.5f) / res.x,
                             (float(y) + 0.5f) / res.y,
                             (float(z) + 0.5f) / res.z);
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
  const int3 res = in_vol.res;
  VolMut out = clone_vol_mut(in_vol);
  if (dt <= 0.0f || rate <= 1e-7f) {
    return std::move(out);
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
      FieldMut out_f(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
      GPU_shader_bind(sh);
      const float dp[4] = {rate, dt, ctrl_min, ctrl_max};
      GPU_shader_uniform_4fv(sh, "diss_params", dp);
      GPU_shader_uniform_1f(sh, "min_value", min_val);
      GPU_shader_uniform_1i(sh, "invert_ctrl", invert_ctrl ? 1 : 0);
      GPU_shader_uniform_1i(sh, "use_ctrl", (control_mode != 0) ? 1 : 0);
      bind_tex(sh, "field_tx", tex_or_zero(src_f, res, gpu::TextureFormat::SFLOAT_16));
      bind_tex(sh, "control_tx", tex_or_zero(ctrl_f, res, gpu::TextureFormat::SFLOAT_16));
      bind_img(sh, "field_img", out_f->gpu_tex);
      dispatch3d(sh, res);
      dst_f = std::move(out_f);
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

static PyroField3DPtr advect_rgba_gpu(Context &context,
                                                     const int3 res,
                                                     gpu::Texture *src_tex,
                                                     gpu::Texture *vel_tex,
                                                     const float dt,
                                                     const float dissipation,
                                                     const bool maccormack,
                                                     const int boundary_mode,
                                                     const int ground_voxels)
{
  gpu::Shader *sl_sh = context.get_shader("compositor_pyro3d_advect_sl");
  gpu::Shader *mc_sh = context.get_shader("compositor_pyro3d_advect_maccormack");
  if (!sl_sh) {
    return nullptr;
  }

  FieldMut dst(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16_16_16_16, false));

  auto run_sl = [&](gpu::Texture *in_tx, gpu::Texture *out_img, const float step_dt, const float diss) {
    GPU_shader_bind(sl_sh);
    GPU_shader_uniform_1f(sl_sh, "dt", step_dt);
    GPU_shader_uniform_1f(sl_sh, "dissipation", diss);
    GPU_shader_uniform_1i(sl_sh, "boundary_mode", boundary_mode);
    GPU_shader_uniform_1i(sl_sh, "ground_voxels", ground_voxels);
    bind_tex(sl_sh, "field_tx", in_tx);
    bind_tex(sl_sh, "velocity_tx", vel_tex);
    bind_img(sl_sh, "out_img", out_img);
    dispatch3d(sl_sh, res);
  };

  if (maccormack && mc_sh != nullptr) {
    FieldMut phi_hat(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16_16_16_16, false));
    FieldMut phi_back(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16_16_16_16, false));
    run_sl(src_tex, phi_hat->gpu_tex, dt, 1.0f);
    run_sl(phi_hat->gpu_tex, phi_back->gpu_tex, -dt, 1.0f);

    GPU_shader_bind(mc_sh);
    GPU_shader_uniform_1f(mc_sh, "dt", dt);
    GPU_shader_uniform_1f(mc_sh, "dissipation", dissipation);
    GPU_shader_uniform_1i(mc_sh, "boundary_mode", boundary_mode);
    GPU_shader_uniform_1i(mc_sh, "ground_voxels", ground_voxels);
    bind_tex(mc_sh, "phi_src_tx", src_tex);
    bind_tex(mc_sh, "phi_hat_tx", phi_hat->gpu_tex);
    bind_tex(mc_sh, "phi_back_tx", phi_back->gpu_tex);
    bind_tex(mc_sh, "velocity_tx", vel_tex);
    bind_img(mc_sh, "out_img", dst->gpu_tex);
    dispatch3d(mc_sh, res);
    return std::move(dst);
  }

  run_sl(src_tex, dst->gpu_tex, dt, dissipation);
  return std::move(dst);
}

static bool solve_multigrid_gpu(Context &context,
                                const int3 res,
                                gpu::Texture *vel_in,
                                gpu::Texture *div_target,
                                gpu::Texture *vel_out,
                                const int vcycles,
                                const int boundary_mode,
                                const int ground_voxels)
{
  gpu::Shader *div_sh = context.get_shader("compositor_pyro3d_mg_div");
  gpu::Shader *rb_sh = context.get_shader("compositor_pyro3d_mg_rbgs");
  gpu::Shader *res_sh = context.get_shader("compositor_pyro3d_mg_residual");
  gpu::Shader *rest_sh = context.get_shader("compositor_pyro3d_mg_restrict");
  gpu::Shader *prol_sh = context.get_shader("compositor_pyro3d_mg_prolong");
  gpu::Shader *grad_sh = context.get_shader("compositor_pyro3d_mg_grad");
  if (!div_sh || !rb_sh || !res_sh || !rest_sh || !prol_sh || !grad_sh) {
    return false;
  }

  MGPyramid3DGPU &mg = get_mg_pyramid(res);
  const int num_levels = mg.levels.size();
  const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  /* 1. Compute RHS divergence at fine level 0. */
  GPU_shader_bind(div_sh);
  GPU_shader_uniform_1i(div_sh, "boundary_mode", boundary_mode);
  GPU_shader_uniform_1i(div_sh, "ground_voxels", ground_voxels);
  GPU_shader_uniform_1f(div_sh, "cell_h", 1.0f / float(std::max(res.y, 1)));
  bind_tex(div_sh, "velocity_tx", vel_in);
  bind_tex(div_sh, "div_tx", div_target);
  bind_img(div_sh, "rhs_img", mg.levels[0].rhs);
  dispatch3d(div_sh, res);

  GPU_texture_clear(mg.levels[0].p_a, GPU_DATA_FLOAT, zero);
  pyro_barrier();

  auto rbgs_sweep = [&](const int l, const int sweeps, const float omega) {
    MGLevel3DGPU &lvl = mg.levels[l];
    const int gv = (ground_voxels * lvl.size.y) / std::max(res.y, 1);
    for (int s = 0; s < sweeps; s++) {
      for (int phase = 1; phase <= 2; phase++) {
        GPU_shader_bind(rb_sh);
        GPU_shader_uniform_1f(rb_sh, "omega", omega);
        GPU_shader_uniform_1i(rb_sh, "rb_phase", phase);
        GPU_shader_uniform_1i(rb_sh, "boundary_mode", boundary_mode);
        GPU_shader_uniform_1i(rb_sh, "ground_voxels", gv);
        bind_tex(rb_sh, "pressure_tx", lvl.p_a);
        bind_tex(rb_sh, "rhs_tx", lvl.rhs);
        bind_img(rb_sh, "pressure_img", lvl.p_b);
        dispatch3d(rb_sh, lvl.size);
        std::swap(lvl.p_a, lvl.p_b);
      }
    }
  };

  auto vcycle = [&](auto &self, const int l) -> void {
    MGLevel3DGPU &lvl = mg.levels[l];
    const int gv = (ground_voxels * lvl.size.y) / std::max(res.y, 1);
    if (l >= num_levels - 1) {
      GPU_texture_clear(lvl.p_a, GPU_DATA_FLOAT, zero);
      pyro_barrier();
      rbgs_sweep(l, 8, 1.15f);
      return;
    }
    if (l > 0) {
      GPU_texture_clear(lvl.p_a, GPU_DATA_FLOAT, zero);
      pyro_barrier();
    }

    rbgs_sweep(l, 2, 1.1f);

    /* Residual */
    GPU_shader_bind(res_sh);
    GPU_shader_uniform_1i(res_sh, "boundary_mode", boundary_mode);
    GPU_shader_uniform_1i(res_sh, "ground_voxels", gv);
    bind_tex(res_sh, "pressure_tx", lvl.p_a);
    bind_tex(res_sh, "rhs_tx", lvl.rhs);
    bind_img(res_sh, "residual_img", lvl.res);
    dispatch3d(res_sh, lvl.size);

    /* Restrict -> level l + 1 */
    MGLevel3DGPU &nxt = mg.levels[l + 1];
    GPU_shader_bind(rest_sh);
    GPU_shader_uniform_1f(rest_sh, "rhs_scale", 4.0f);
    bind_tex(rest_sh, "fine_tx", lvl.res);
    bind_img(rest_sh, "coarse_img", nxt.rhs);
    dispatch3d(rest_sh, nxt.size);

    self(self, l + 1);

    /* Prolong & correct */
    GPU_shader_bind(prol_sh);
    GPU_shader_uniform_1f(prol_sh, "alpha", 1.0f);
    bind_tex(prol_sh, "fine_tx", lvl.p_a);
    bind_tex(prol_sh, "coarse_tx", nxt.p_a);
    bind_img(prol_sh, "out_fine_img", lvl.p_b);
    dispatch3d(prol_sh, lvl.size);
    std::swap(lvl.p_a, lvl.p_b);

    rbgs_sweep(l, 2, 1.1f);
  };

  const int vc = std::clamp(vcycles, 1, 8);
  for (int c = 0; c < vc; c++) {
    vcycle(vcycle, 0);
  }

  /* Final pressure gradient subtraction. */
  GPU_shader_bind(grad_sh);
  GPU_shader_uniform_1i(grad_sh, "boundary_mode", boundary_mode);
  GPU_shader_uniform_1i(grad_sh, "ground_voxels", ground_voxels);
  bind_tex(grad_sh, "velocity_tx", vel_in);
  bind_tex(grad_sh, "pressure_tx", mg.levels[0].p_a);
  bind_img(grad_sh, "velocity_img", vel_out);
  dispatch3d(grad_sh, res);
  return true;
}

static void solve_project_cpu(const int3 res,
                              Span<float> vel_in,
                              Span<float> div_in,
                              Vector<float> &vel_out,
                              const int iterations,
                              const int boundary_mode,
                              const int ground_voxels)
{
  const size_t total = size_t(res.x) * res.y * res.z;
  Vector<float> rhs(total, 0.0f);
  Vector<float> p(total, 0.0f);
  const float cell_h = 1.0f / float(std::max(res.y, 1));

  const auto is_solid = [&](const int x, const int y, const int z) {
    if (ground_voxels > 0 && y < ground_voxels) {
      return true;
    }
    if (boundary_mode != 0 && (x < 0 || x >= res.x || y < 0 || y >= res.y || z < 0 || z >= res.z)) {
      return true;
    }
    return false;
  };
  const auto fetch_v = [&](const int x, const int y, const int z, const float3 vC) -> float3 {
    if (is_solid(x, y, z)) {
      return -vC;
    }
    if (x < 0 || x >= res.x || y < 0 || y >= res.y || z < 0 || z >= res.z) {
      return vC;
    }
    const size_t i = vidx(x, y, z, res) * 4;
    return float3(vel_in[i], vel_in[i + 1], vel_in[i + 2]);
  };

  threading::parallel_for(IndexRange(res.z), 1, [&](const IndexRange zr) {
    for (const int z : zr) {
      for (int y = 0; y < res.y; y++) {
        for (int x = 0; x < res.x; x++) {
          if (ground_voxels > 0 && y < ground_voxels) {
            continue;
          }
          const size_t i = vidx(x, y, z, res);
          const float3 vC(vel_in[i * 4], vel_in[i * 4 + 1], vel_in[i * 4 + 2]);
          const float3 vL = fetch_v(x - 1, y, z, vC);
          const float3 vR = fetch_v(x + 1, y, z, vC);
          const float3 vB = fetch_v(x, y - 1, z, vC);
          const float3 vT = fetch_v(x, y + 1, z, vC);
          const float3 vK = fetch_v(x, y, z - 1, vC);
          const float3 vF = fetch_v(x, y, z + 1, vC);
          const float div_v = 0.5f * ((vR.x - vL.x) + (vT.y - vB.y) + (vF.z - vK.z));
          const float td = div_in.is_empty() ? 0.0f : div_in[i] * cell_h;
          rhs[i] = div_v - td;
        }
      }
    }
  });

  const int sweeps = std::clamp(iterations * 14, 14, 64);
  for (int it = 0; it < sweeps; it++) {
    for (int phase = 0; phase < 2; phase++) {
      threading::parallel_for(IndexRange(res.z), 1, [&](const IndexRange zr) {
        for (const int z : zr) {
          for (int y = 0; y < res.y; y++) {
            for (int x = 0; x < res.x; x++) {
              if (((x + y + z) & 1) != phase || (ground_voxels > 0 && y < ground_voxels)) {
                continue;
              }
              float sum_p = 0.0f;
              float diag = 6.0f;
              const int dirs[6][3] = {
                  {-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
              for (int d = 0; d < 6; d++) {
                const int nx = x + dirs[d][0];
                const int ny = y + dirs[d][1];
                const int nz = z + dirs[d][2];
                if (is_solid(nx, ny, nz)) {
                  diag -= 1.0f;
                }
                else if (nx >= 0 && nx < res.x && ny >= 0 && ny < res.y && nz >= 0 && nz < res.z) {
                  sum_p += p[vidx(nx, ny, nz, res)];
                }
              }
              const size_t i = vidx(x, y, z, res);
              if (diag > 0.5f) {
                p[i] = (sum_p - rhs[i]) / diag;
              }
            }
          }
        }
      });
    }
  }

  vel_out.reinitialize(total * 4);
  const auto fetch_p = [&](const int x, const int y, const int z, const float pC) {
    if (is_solid(x, y, z)) {
      return pC;
    }
    if (x < 0 || x >= res.x || y < 0 || y >= res.y || z < 0 || z >= res.z) {
      return 0.0f;
    }
    return p[vidx(x, y, z, res)];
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
          const float pC = p[i];
          const float gx = 0.5f * (fetch_p(x + 1, y, z, pC) - fetch_p(x - 1, y, z, pC));
          const float gy = 0.5f * (fetch_p(x, y + 1, z, pC) - fetch_p(x, y - 1, z, pC));
          const float gz = 0.5f * (fetch_p(x, y, z + 1, pC) - fetch_p(x, y, z - 1, pC));
          float3 v(vel_in[i * 4] - gx, vel_in[i * 4 + 1] - gy, vel_in[i * 4 + 2] - gz);
          if (ground_voxels > 0 && y == ground_voxels) {
            v.y = std::max(v.y, 0.0f);
          }
          if (boundary_mode != 0) {
            if (x == 0) {
              v.x = std::max(v.x, 0.0f);
            }
            if (x == res.x - 1) {
              v.x = std::min(v.x, 0.0f);
            }
            if (y == 0) {
              v.y = std::max(v.y, 0.0f);
            }
            if (y == res.y - 1) {
              v.y = std::min(v.y, 0.0f);
            }
            if (z == 0) {
              v.z = std::max(v.z, 0.0f);
            }
            if (z == res.z - 1) {
              v.z = std::min(v.z, 0.0f);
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
  const int3 res = in_vol.res;
  VolMut out = clone_vol_mut(in_vol);
  if (dt <= 0.0f || !in_vol.velocity) {
    return std::move(out);
  }

  const int gv = in_vol.ground_collision ?
                     std::clamp(int(std::round(in_vol.ground_height * res.y)), 0, res.y / 2) :
                     0;
  const float diss_mult = std::exp(-std::max(dissipation, 0.0f) * dt);

  if (context.use_gpu()) {
    gpu::Texture *vel_tex = tex_or_zero(in_vol.velocity, res, gpu::TextureFormat::SFLOAT_16_16_16_16);
    if (target_field == 1) {
      out->velocity = advect_rgba_gpu(
          context, res, vel_tex, vel_tex, dt, diss_mult, maccormack, boundary_mode, gv);
      return std::move(out);
    }
    if (target_field == 0) {
      out->velocity = advect_rgba_gpu(
          context, res, vel_tex, vel_tex, dt, 1.0f, maccormack, boundary_mode, gv);
    }

    gpu::Shader *pack_sh = context.get_shader("compositor_pyro3d_advect_pack4");
    gpu::Shader *unpack_sh = context.get_shader("compositor_pyro3d_advect_unpack4");
    if (pack_sh && unpack_sh) {
      FieldMut packed_src(
          new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16_16_16_16, false));
      GPU_shader_bind(pack_sh);
      bind_tex(pack_sh, "f0_tx", tex_or_zero(in_vol.density, res, gpu::TextureFormat::SFLOAT_16));
      bind_tex(
          pack_sh, "f1_tx", tex_or_zero(in_vol.temperature, res, gpu::TextureFormat::SFLOAT_16));
      bind_tex(pack_sh, "f2_tx", tex_or_zero(in_vol.fuel, res, gpu::TextureFormat::SFLOAT_16));
      bind_tex(pack_sh, "f3_tx", tex_or_zero(in_vol.flame, res, gpu::TextureFormat::SFLOAT_16));
      bind_img(pack_sh, "packed_img", packed_src->gpu_tex);
      dispatch3d(pack_sh, res);

      auto packed_dst = advect_rgba_gpu(
          context, res, packed_src->gpu_tex, vel_tex, dt, 1.0f, maccormack, boundary_mode, gv);
      if (packed_dst) {
        FieldMut d_o(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
        FieldMut t_o(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
        FieldMut f_o(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
        FieldMut fl_o(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));

        GPU_shader_bind(unpack_sh);
        const float damp[4] = {diss_mult, diss_mult, diss_mult, 1.0f};
        GPU_shader_uniform_4fv(unpack_sh, "damp_params", damp);
        bind_tex(unpack_sh, "packed_tx", packed_dst->gpu_tex);
        bind_img(unpack_sh, "f0_img", d_o->gpu_tex);
        bind_img(unpack_sh, "f1_img", t_o->gpu_tex);
        bind_img(unpack_sh, "f2_img", f_o->gpu_tex);
        bind_img(unpack_sh, "f3_img", fl_o->gpu_tex);
        dispatch3d(unpack_sh, res);

        if (target_field == 0 || target_field == 2) {
          out->density = std::move(d_o);
        }
        if (target_field == 0 || target_field == 3) {
          out->temperature = std::move(t_o);
        }
        if (target_field == 0 || target_field == 4) {
          out->fuel = std::move(f_o);
        }
        if (target_field == 0 || target_field == 5) {
          out->flame = std::move(fl_o);
        }
        return std::move(out);
      }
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
  FieldMut d_out((target_field == 0 || target_field == 2) ? new_cpu_field_raw(res, 1, false) :
                                                            nullptr);
  FieldMut t_out((target_field == 0 || target_field == 3) ? new_cpu_field_raw(res, 1, false) :
                                                            nullptr);
  FieldMut f_out((target_field == 0 || target_field == 4) ? new_cpu_field_raw(res, 1, false) :
                                                            nullptr);
  FieldMut fl_out((target_field == 0 || target_field == 5) ? new_cpu_field_raw(res, 1, false) :
                                                             nullptr);

  const float ground_y = (gv > 0) ? ((float(gv) + 0.5f) / float(res.y)) : -1.0f;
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

          float3 p((float(x) + 0.5f) / res.x,
                   (float(y) + 0.5f) / res.y,
                   (float(z) + 0.5f) / res.z);
          const float3 v0(v_in[i * 4], v_in[i * 4 + 1], v_in[i * 4 + 2]);
          const float disp = math::length(float3(v0.x * res.x, v0.y * res.y, v0.z * res.z) * dt);
          const int nsub = std::clamp(int(std::ceil(disp / 1.5f)), 1, 8);
          const float hdt = dt / float(nsub);
          for (int s = 0; s < nsub; s++) {
            const float3 va = cpu_sample_vel(v_in, res, p, boundary_mode);
            const float3 pm = p - va * (0.5f * hdt);
            const float3 vm = cpu_sample_vel(v_in, res, pm, boundary_mode);
            p -= vm * hdt;
            if (gv > 0 && p.y < ground_y) {
              p.y = ground_y;
            }
          }

          if (v_out) {
            const float3 nv = cpu_sample_vel(v_in, res, p, boundary_mode) *
                              ((target_field == 1) ? diss_mult : 1.0f);
            v_out->cpu_data[i * 4] = nv.x;
            v_out->cpu_data[i * 4 + 1] = nv.y;
            v_out->cpu_data[i * 4 + 2] = nv.z;
            v_out->cpu_data[i * 4 + 3] = 0.0f;
          }
          if (d_out) {
            d_out->cpu_data[i] = std::max(cpu_sample_scalar(d_in, res, p, boundary_mode) * diss_mult,
                                          0.0f);
          }
          if (t_out) {
            t_out->cpu_data[i] = std::max(cpu_sample_scalar(t_in, res, p, boundary_mode) * diss_mult,
                                          0.0f);
          }
          if (f_out) {
            f_out->cpu_data[i] = std::max(cpu_sample_scalar(f_in, res, p, boundary_mode) * diss_mult,
                                          0.0f);
          }
          if (fl_out) {
            fl_out->cpu_data[i] = std::max(
                cpu_sample_scalar(fl_in, res, p, boundary_mode) * diss_mult, 0.0f);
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
  const int3 res = in_vol.res;
  VolMut cur = clone_vol_mut(in_vol);
  cur->ground_collision = ground_collision;
  cur->ground_height = ground_height;
  cur->boundary_mode = boundary_mode;

  const int gv = ground_collision ?
                     std::clamp(int(std::round(ground_height * res.y)), 0, res.y / 2) :
                     0;
  const int nsub = std::clamp(substeps, 1, 8);
  const float sub_dt = std::max(dt, 0.0f) / float(nsub);

  if (sub_dt <= 1e-6f) {
    cur->divergence.reset();
    return std::move(cur);
  }

  if (context.use_gpu()) {
    gpu::Shader *curl_sh = context.get_shader("compositor_pyro3d_vorticity_curl");
    gpu::Shader *conf_sh = context.get_shader("compositor_pyro3d_vorticity_confine");
    gpu::Shader *pack_sh = context.get_shader("compositor_pyro3d_advect_pack4");
    gpu::Shader *unpack_sh = context.get_shader("compositor_pyro3d_advect_unpack4");

    for (int step = 0; step < nsub; step++) {
      /* 1. Vorticity confinement before pressure solve. */
      if (vorticity > 1e-4f && curl_sh && conf_sh) {
        FieldMut curl_f(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16_16_16_16, false));
        GPU_shader_bind(curl_sh);
        bind_tex(curl_sh,
                 "velocity_tx",
                 tex_or_zero(cur->velocity, res, gpu::TextureFormat::SFLOAT_16_16_16_16));
        bind_img(curl_sh, "curl_img", curl_f->gpu_tex);
        dispatch3d(curl_sh, res);

        FieldMut v_conf(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16_16_16_16, false));
        GPU_shader_bind(conf_sh);
        GPU_shader_uniform_1f(conf_sh, "strength_dt", vorticity * sub_dt);
        GPU_shader_uniform_1i(conf_sh, "ground_voxels", gv);
        bind_tex(conf_sh,
                 "velocity_tx",
                 tex_or_zero(cur->velocity, res, gpu::TextureFormat::SFLOAT_16_16_16_16));
        bind_tex(conf_sh, "curl_tx", curl_f->gpu_tex);
        bind_img(conf_sh, "velocity_img", v_conf->gpu_tex);
        dispatch3d(conf_sh, res);
        cur->velocity = std::move(v_conf);
      }

      /* 2. Multigrid Projection 1 (incorporating combustion/emit expansion divergence on step 0). */
      if (project) {
        FieldMut v_proj(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16_16_16_16, false));
        gpu::Texture *div_tex = (step == 0) ?
                                    tex_or_zero(cur->divergence, res, gpu::TextureFormat::SFLOAT_16) :
                                    get_zero_tex3d(res, gpu::TextureFormat::SFLOAT_16);
        if (solve_multigrid_gpu(context,
                                res,
                                tex_or_zero(cur->velocity, res, gpu::TextureFormat::SFLOAT_16_16_16_16),
                                div_tex,
                                v_proj->gpu_tex,
                                mg_vcycles,
                                boundary_mode,
                                gv))
        {
          cur->velocity = std::move(v_proj);
        }
      }

      /* 3. Advect velocity + packed scalars (Density, Temperature, Fuel, Flame) & apply cooling. */
      if (advect) {
        gpu::Texture *vel_tex = tex_or_zero(
            cur->velocity, res, gpu::TextureFormat::SFLOAT_16_16_16_16);
        const float vel_mult = std::exp(-std::max(vel_diss, 0.0f) * sub_dt);
        auto v_adv = advect_rgba_gpu(
            context, res, vel_tex, vel_tex, sub_dt, vel_mult, maccormack, boundary_mode, gv);

        if (pack_sh && unpack_sh) {
          FieldMut packed_src(
              new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16_16_16_16, false));
          GPU_shader_bind(pack_sh);
          bind_tex(pack_sh, "f0_tx", tex_or_zero(cur->density, res, gpu::TextureFormat::SFLOAT_16));
          bind_tex(
              pack_sh, "f1_tx", tex_or_zero(cur->temperature, res, gpu::TextureFormat::SFLOAT_16));
          bind_tex(pack_sh, "f2_tx", tex_or_zero(cur->fuel, res, gpu::TextureFormat::SFLOAT_16));
          bind_tex(pack_sh, "f3_tx", tex_or_zero(cur->flame, res, gpu::TextureFormat::SFLOAT_16));
          bind_img(pack_sh, "packed_img", packed_src->gpu_tex);
          dispatch3d(pack_sh, res);

          auto packed_dst = advect_rgba_gpu(context,
                                            res,
                                            packed_src->gpu_tex,
                                            vel_tex,
                                            sub_dt,
                                            1.0f,
                                            maccormack,
                                            boundary_mode,
                                            gv);
          if (packed_dst) {
            FieldMut d_o(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
            FieldMut t_o(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
            FieldMut f_o(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));
            FieldMut fl_o(new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16, false));

            const float f_mult = std::exp(-std::max(field_diss, 0.0f) * sub_dt);
            const float t_mult = std::exp(-std::max(temp_cool, 0.0f) * sub_dt);
            GPU_shader_bind(unpack_sh);
            const float damp[4] = {f_mult, t_mult, 1.0f, 1.0f};
            GPU_shader_uniform_4fv(unpack_sh, "damp_params", damp);
            bind_tex(unpack_sh, "packed_tx", packed_dst->gpu_tex);
            bind_img(unpack_sh, "f0_img", d_o->gpu_tex);
            bind_img(unpack_sh, "f1_img", t_o->gpu_tex);
            bind_img(unpack_sh, "f2_img", f_o->gpu_tex);
            bind_img(unpack_sh, "f3_img", fl_o->gpu_tex);
            dispatch3d(unpack_sh, res);

            cur->density = std::move(d_o);
            cur->temperature = std::move(t_o);
            cur->fuel = std::move(f_o);
            cur->flame = std::move(fl_o);
          }
        }
        if (v_adv) {
          cur->velocity = v_adv;
        }

        /* 4. Post-advect divergence cleanup projection (1 V-cycle). */
        if (project) {
          FieldMut v_proj2(
              new_gpu_field_raw(res, gpu::TextureFormat::SFLOAT_16_16_16_16, false));
          if (solve_multigrid_gpu(context,
                                  res,
                                  tex_or_zero(
                                      cur->velocity, res, gpu::TextureFormat::SFLOAT_16_16_16_16),
                                  get_zero_tex3d(res, gpu::TextureFormat::SFLOAT_16),
                                  v_proj2->gpu_tex,
                                  1,
                                  boundary_mode,
                                  gv))
          {
            cur->velocity = std::move(v_proj2);
          }
        }
      }
    }
    cur->divergence.reset();
    return std::move(cur);
  }

  /* CPU Fallback Solver Step */
  for (int step = 0; step < nsub; step++) {
    if (project && cur->velocity) {
      const Span<float> v_in = cur->velocity->ensure_cpu();
      const Span<float> div_in = (step == 0 && cur->divergence) ? cur->divergence->ensure_cpu() :
                                                                  Span<float>();
      FieldMut v_p(new_cpu_field_raw(res, 4, false));
      solve_project_cpu(res, v_in, div_in, v_p->cpu_data, mg_vcycles, boundary_mode, gv);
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
      if (project && cur->velocity) {
        const Span<float> v_in = cur->velocity->ensure_cpu();
        FieldMut v_p(new_cpu_field_raw(res, 4, false));
        solve_project_cpu(res, v_in, Span<float>(), v_p->cpu_data, 1, boundary_mode, gv);
        cur->velocity = std::move(v_p);
      }
    }
  }
  cur->divergence.reset();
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
                     Result *out_a)
{
  const int3 res = in_vol.res;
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

  if (context.use_gpu()) {
    gpu::Shader *prep_sh = context.get_shader("compositor_pyro3d_light_prep");
    gpu::Shader *scat_sh = context.get_shader("compositor_pyro3d_light_scatter");
    gpu::Shader *shad_sh = context.get_shader("compositor_pyro3d_light_shadow");
    gpu::Shader *ray_sh = context.get_shader("compositor_pyro3d_raymarch");
    if (prep_sh && scat_sh && shad_sh && ray_sh) {
      LightScratch3DGPU &ls = get_light_scratch(res);
      gpu::Texture *d_tex = tex_or_zero(in_vol.density, res, gpu::TextureFormat::SFLOAT_16);
      gpu::Texture *t_tex = tex_or_zero(in_vol.temperature, res, gpu::TextureFormat::SFLOAT_16);
      gpu::Texture *fl_tex = tex_or_zero(in_vol.flame, res, gpu::TextureFormat::SFLOAT_16);

      /* Pass 1: Downsampled half-res scatter source (emit RGB + sigma_t). */
      GPU_shader_bind(prep_sh);
      const float lp[4] = {density_scale, shadow_dens, flame_int, temp_scale};
      GPU_shader_uniform_4fv(prep_sh, "light_prep_params", lp);
      GPU_shader_uniform_1f(prep_sh, "scatter_glow", scatter_glow);
      bind_tex(prep_sh, "density_tx", d_tex);
      bind_tex(prep_sh, "temperature_tx", t_tex);
      bind_tex(prep_sh, "flame_tx", fl_tex);
      bind_img(prep_sh, "scatter_src_img", ls.scatter_src);
      dispatch3d(prep_sh, ls.half_res);

      /* Pass 2: Half-res 3D Eddington Red-Black SOR scatter diffusion (6 sweeps). */
      if (scatter_glow > 1e-4f) {
        GPU_texture_copy(ls.scatter_a, ls.scatter_src);
        pyro_barrier();
        const float rad = std::max(scatter_radius, 0.015f);
        for (int s = 0; s < 5; s++) {
          for (int phase = 1; phase <= 2; phase++) {
            GPU_shader_bind(scat_sh);
            GPU_shader_uniform_1f(scat_sh, "scatter_radius", rad);
            GPU_shader_uniform_1f(scat_sh, "omega", 1.25f);
            GPU_shader_uniform_1i(scat_sh, "rb_phase", phase);
            bind_tex(scat_sh, "scatter_tx", ls.scatter_a);
            bind_tex(scat_sh, "src_tx", ls.scatter_src);
            bind_img(scat_sh, "scatter_img", ls.scatter_b);
            dispatch3d(scat_sh, ls.half_res);
            std::swap(ls.scatter_a, ls.scatter_b);
          }
        }
      }
      else {
        const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        GPU_texture_clear(ls.scatter_a, GPU_DATA_FLOAT, zero);
        pyro_barrier();
      }

      /* Pass 3: Full-res directional sun shadow + 3D crevice ambient occlusion. */
      GPU_shader_bind(shad_sh);
      const float sd[4] = {ldir.x, ldir.y, ldir.z, shadow_dens};
      const float sc[4] = {light_col.r, light_col.g, light_col.b, light_int};
      const float ac[4] = {amb_col.r, amb_col.g, amb_col.b, amb_int};
      GPU_shader_uniform_4fv(shad_sh, "sun_dir_dens", sd);
      GPU_shader_uniform_4fv(shad_sh, "sun_col_int", sc);
      GPU_shader_uniform_4fv(shad_sh, "amb_col_int", ac);
      GPU_shader_uniform_1f(shad_sh, "ao_strength", ao_strength);
      bind_tex(shad_sh, "density_tx", d_tex);
      bind_img(shad_sh, "light_shadow_img", ls.shadow);
      dispatch3d(shad_sh, ls.full_res);

      /* Pass 4: 3D Perspective Volumetric Raymarch. */
      Result dummy_col = context.create_result(ResultType::Color);
      Result dummy_a = context.create_result(ResultType::Float);
      dummy_col.set_reference_count(1);
      dummy_a.set_reference_count(1);
      Result &dst_col = (out_col && out_col->should_compute()) ? *out_col : dummy_col;
      Result &dst_a = (out_a && out_a->should_compute()) ? *out_a : dummy_a;
      dst_col.allocate_texture(domain, true);
      dst_a.allocate_texture(domain, true);

      GPU_shader_bind(ray_sh);
      const float c0[4] = {cam_pos.x, cam_pos.y, cam_pos.z, tan_half_fov};
      const float c1[4] = {cam_fwd.x, cam_fwd.y, cam_fwd.z, aspect};
      const float c2[4] = {cam_right.x, cam_right.y, cam_right.z, float(steps)};
      const float c3[4] = {cam_up.x, cam_up.y, cam_up.z, jitter_seed};
      const float op[4] = {density_scale, flame_int, temp_scale, scatter_glow};
      const float sm[4] = {smoke_col.r, smoke_col.g, smoke_col.b, ao_strength};
      GPU_shader_uniform_4fv(ray_sh, "cam_pos_tanfov", c0);
      GPU_shader_uniform_4fv(ray_sh, "cam_fwd_aspect", c1);
      GPU_shader_uniform_4fv(ray_sh, "cam_right_steps", c2);
      GPU_shader_uniform_4fv(ray_sh, "cam_up_jitter", c3);
      GPU_shader_uniform_4fv(ray_sh, "optical_params", op);
      GPU_shader_uniform_4fv(ray_sh, "smoke_color", sm);

      bind_tex(ray_sh, "density_tx", d_tex);
      bind_tex(ray_sh, "temperature_tx", t_tex);
      bind_tex(ray_sh, "flame_tx", fl_tex);
      bind_tex(ray_sh, "scatter_tx", ls.scatter_a);
      bind_tex(ray_sh, "shadow_tx", ls.shadow);

      dst_col.bind_as_image(ray_sh, "color_img");
      dst_a.bind_as_image(ray_sh, "alpha_img");
      dispatch_2d(ray_sh, domain.data_size);

      if (dummy_col.is_allocated()) {
        dummy_col.release();
      }
      if (dummy_a.is_allocated()) {
        dummy_a.release();
      }
      return;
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

  const int2 size = domain.data_size;
  const int nsteps = std::clamp(steps, 8, 128);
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
    const float3 t0v = (float3(0.0f) - cam_pos) * inv;
    const float3 t1v = (float3(1.0f) - cam_pos) * inv;
    const float3 tmin = math::min(t0v, t1v);
    const float3 tmax = math::max(t0v, t1v);
    const float t_near = std::max({tmin.x, tmin.y, tmin.z, 0.0f});
    const float t_far = std::min({tmax.x, tmax.y, tmax.z});

    float3 accum(0.0f);
    float T = 1.0f;

    if (t_far > t_near) {
      const float ds = (t_far - t_near) / float(nsteps);
      uint jh = uint(texel.x) * 1973u + uint(texel.y) * 9277u +
                uint(int(jitter_seed * 127.0f)) * 26699u;
      jh = (jh ^ (jh >> 13u)) * 1274126177u;
      const float jit = float((jh ^ (jh >> 16u)) & 0x00FFFFFFu) / 16777215.0f;
      float t = t_near + ds * jit;

      for (int i = 0; i < nsteps; i++) {
        const float3 p = cam_pos + rdir * t;
        t += ds;
        const float dens = std::max(cpu_sample_scalar(d_in, res, p, 0), 0.0f);
        const float temp = std::max(cpu_sample_scalar(t_in, res, p, 0), 0.0f);
        const float flm = std::max(cpu_sample_scalar(fl_in, res, p, 0), 0.0f);
        if (dens < 1e-4f && temp < 0.05f && flm < 1e-4f) {
          continue;
        }
        const float sigma = dens * std::max(density_scale, 0.0f);
        const float alpha_step = 1.0f - std::exp(-sigma * ds);
        const float slice_att = (sigma > 1e-5f) ? (alpha_step / sigma) : ds;

        if (alpha_step > 1e-5f) {
          float opt = 0.0f;
          for (int k = 1; k <= 6; k++) {
            opt += std::max(cpu_sample_scalar(d_in, res, p + ldir * (0.08f * k), 0), 0.0f) * 0.08f;
          }
          const float sun_vis = std::exp(-opt * shadow_dens);
          const float fire_glow = std::max(flm, std::max(temp - 0.55f, 0.0f) * 0.45f) *
                                  scatter_glow * 0.18f;
          const float3 scat = cpu_blackbody(temp * temp_scale) * fire_glow;
          const float3 smoke_lit = soot * (lcol * sun_vis + acol);
          accum += (smoke_lit + scat * 0.5f) * (T * alpha_step);
        }
        const float fire = std::max(flm, std::max(temp - 0.62f, 0.0f) * 0.42f);
        if (fire > 1e-4f && flame_int > 1e-5f) {
          accum += cpu_blackbody(temp * temp_scale) * (fire * flame_int * T * slice_att);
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
  const int flags = ((out_d && out_d->should_compute()) ? 1 : 0) |
                    ((out_t && out_t->should_compute()) ? 2 : 0) |
                    ((out_fl && out_fl->should_compute()) ? 4 : 0);
  if (flags == 0) {
    return;
  }

  const int3 res = in_vol.res;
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
  compositor::parallel_for(size, [&](const int2 texel) {
    const float2 uv((float(texel.x) + 0.5f) / size.x, (float(texel.y) + 0.5f) / size.y);
    float md = 0.0f, mt = 0.0f, mfl = 0.0f;
    if (slice_z >= 0.0f) {
      const float3 uvw(uv.x, uv.y, math::clamp(slice_z, 0.0f, 1.0f));
      if (flags & 1) {
        md = cpu_sample_scalar(d_in, res, uvw, 0);
      }
      if (flags & 2) {
        mt = cpu_sample_scalar(t_in, res, uvw, 0);
      }
      if (flags & 4) {
        mfl = cpu_sample_scalar(fl_in, res, uvw, 0);
      }
    }
    else {
      for (int k = 0; k < 24; k++) {
        const float3 uvw(uv.x, uv.y, (float(k) + 0.5f) / 24.0f);
        if (flags & 1) {
          md = std::max(md, cpu_sample_scalar(d_in, res, uvw, 0));
        }
        if (flags & 2) {
          mt = std::max(mt, cpu_sample_scalar(t_in, res, uvw, 0));
        }
        if (flags & 4) {
          mfl = std::max(mfl, cpu_sample_scalar(fl_in, res, uvw, 0));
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

}  // namespace blender::nodes::pyro3d
