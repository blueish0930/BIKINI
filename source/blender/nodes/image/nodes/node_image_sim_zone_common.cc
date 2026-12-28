/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_set.hh"
#include "BLI_stack.hh"
#include "BLI_string_ref.hh"
#include "BLI_task.hh"

#include "DNA_node_types.h"
#include "DNA_scene_types.h"

#include "BKE_context.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_report.hh"
#include "BKE_screen.hh"

#include "ED_node.hh"
#include "ED_screen.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "GPU_context.hh"
#include "GPU_compute.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"
#include "GPU_texture.hh"

#include "COM_bundle_item.hh"
#include "COM_domain.hh"
#include "COM_undefined_node_operation.hh"
#include "COM_utilities.hh"

#include "NOD_geometry_nodes_bundle.hh"
#include "NOD_image_pyro_volume3d.hh"
#include "NOD_image_sim_zone.hh"

namespace blender::nodes::image_sim_zone {

using namespace blender::compositor;

static Map<SimZoneKey, SimZoneCache> *&sim_zone_caches_ptr()
{
  /* Heap-allocated so static dtor never runs after GPU_exit(); freed on session teardown. */
  static Map<SimZoneKey, SimZoneCache> *caches = nullptr;
  return caches;
}
static Map<SimZoneKey, SimZoneCache> &sim_zone_caches()
{
  Map<SimZoneKey, SimZoneCache> *&caches = sim_zone_caches_ptr();
  if (caches == nullptr) {
    caches = new Map<SimZoneKey, SimZoneCache>();
  }
  return *caches;
}

struct MGLevelGPU {
  int2 size = int2(0);
  gpu::Texture *p_a = nullptr;
  gpu::Texture *p_b = nullptr;
  gpu::Texture *rhs = nullptr;
  gpu::Texture *res = nullptr;
  gpu::Texture *weights = nullptr;
};

struct MGScratchKey {
  int2 base_size = int2(0);
  int scalar_fmt = 0;
  int weights_fmt = 0;

  uint64_t hash() const
  {
    return get_default_hash(base_size.x, base_size.y, scalar_fmt, weights_fmt);
  }

  friend bool operator==(const MGScratchKey &a, const MGScratchKey &b)
  {
    return a.base_size == b.base_size && a.scalar_fmt == b.scalar_fmt &&
           a.weights_fmt == b.weights_fmt;
  }
};

struct MGPyramidGPU {
  int2 base_size = int2(0);
  gpu::TextureFormat scalar_fmt = gpu::TextureFormat::SFLOAT_32;
  gpu::TextureFormat weights_fmt = gpu::TextureFormat::SFLOAT_32_32_32_32;
  bool weights_valid = false;
  bool last_obs_single = false;
  float last_obs_val = -1.0f;
  int last_boundary_mode = -1;
  float last_axisymmetry = -1.0f;
  float last_axis_x = -1.0f;
  Vector<MGLevelGPU> levels;

  /* Persistent FP32 GPU-resident MG-PCG workspace (zero per-frame allocations, zero CPU sync). */
  gpu::Texture *pcg_x_a = nullptr;
  gpu::Texture *pcg_x_b = nullptr;
  gpu::Texture *pcg_r_a = nullptr;
  gpu::Texture *pcg_r_b = nullptr;
  gpu::Texture *pcg_p_a = nullptr;
  gpu::Texture *pcg_p_b = nullptr;
  gpu::Texture *pcg_ap = nullptr;
  gpu::Texture *pcg_div = nullptr;
  gpu::StorageBuf *pcg_partial = nullptr;
  gpu::StorageBuf *pcg_scalars = nullptr;
  int pcg_num_partials = 0;

  MGPyramidGPU() = default;
  ~MGPyramidGPU()
  {
    free_textures();
  }
  MGPyramidGPU(const MGPyramidGPU &) = delete;
  MGPyramidGPU &operator=(const MGPyramidGPU &) = delete;
  MGPyramidGPU(MGPyramidGPU &&other) noexcept
      : base_size(other.base_size),
        scalar_fmt(other.scalar_fmt),
        weights_fmt(other.weights_fmt),
        weights_valid(other.weights_valid),
        last_obs_single(other.last_obs_single),
        last_obs_val(other.last_obs_val),
        last_boundary_mode(other.last_boundary_mode),
        last_axisymmetry(other.last_axisymmetry),
        last_axis_x(other.last_axis_x),
        levels(std::move(other.levels)),
        pcg_x_a(other.pcg_x_a),
        pcg_x_b(other.pcg_x_b),
        pcg_r_a(other.pcg_r_a),
        pcg_r_b(other.pcg_r_b),
        pcg_p_a(other.pcg_p_a),
        pcg_p_b(other.pcg_p_b),
        pcg_ap(other.pcg_ap),
        pcg_div(other.pcg_div),
        pcg_partial(other.pcg_partial),
        pcg_scalars(other.pcg_scalars),
        pcg_num_partials(other.pcg_num_partials)
  {
    other.levels.clear();
    other.weights_valid = false;
    other.pcg_x_a = other.pcg_x_b = other.pcg_r_a = other.pcg_r_b = nullptr;
    other.pcg_p_a = other.pcg_p_b = other.pcg_ap = other.pcg_div = nullptr;
    other.pcg_partial = other.pcg_scalars = nullptr;
    other.pcg_num_partials = 0;
  }
  MGPyramidGPU &operator=(MGPyramidGPU &&other) noexcept
  {
    if (this != &other) {
      free_textures();
      base_size = other.base_size;
      scalar_fmt = other.scalar_fmt;
      weights_fmt = other.weights_fmt;
      weights_valid = other.weights_valid;
      last_obs_single = other.last_obs_single;
      last_obs_val = other.last_obs_val;
      last_boundary_mode = other.last_boundary_mode;
      last_axisymmetry = other.last_axisymmetry;
      last_axis_x = other.last_axis_x;
      levels = std::move(other.levels);
      pcg_x_a = other.pcg_x_a;
      pcg_x_b = other.pcg_x_b;
      pcg_r_a = other.pcg_r_a;
      pcg_r_b = other.pcg_r_b;
      pcg_p_a = other.pcg_p_a;
      pcg_p_b = other.pcg_p_b;
      pcg_ap = other.pcg_ap;
      pcg_div = other.pcg_div;
      pcg_partial = other.pcg_partial;
      pcg_scalars = other.pcg_scalars;
      pcg_num_partials = other.pcg_num_partials;
      other.levels.clear();
      other.weights_valid = false;
      other.pcg_x_a = other.pcg_x_b = other.pcg_r_a = other.pcg_r_b = nullptr;
      other.pcg_p_a = other.pcg_p_b = other.pcg_ap = other.pcg_div = nullptr;
      other.pcg_partial = other.pcg_scalars = nullptr;
      other.pcg_num_partials = 0;
    }
    return *this;
  }

  void free_textures()
  {
    const bool has_ctx = (GPU_context_active_get() != nullptr);
    for (MGLevelGPU &lvl : levels) {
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
        if (lvl.weights) {
          GPU_texture_free(lvl.weights);
        }
      }
      lvl.p_a = nullptr;
      lvl.p_b = nullptr;
      lvl.rhs = nullptr;
      lvl.res = nullptr;
      lvl.weights = nullptr;
    }
    levels.clear();
    if (has_ctx) {
      auto free_tex = [](gpu::Texture *&t) {
        if (t) {
          GPU_texture_free(t);
          t = nullptr;
        }
      };
      free_tex(pcg_x_a);
      free_tex(pcg_x_b);
      free_tex(pcg_r_a);
      free_tex(pcg_r_b);
      free_tex(pcg_p_a);
      free_tex(pcg_p_b);
      free_tex(pcg_ap);
      free_tex(pcg_div);
      if (pcg_partial) {
        GPU_storagebuf_free(pcg_partial);
        pcg_partial = nullptr;
      }
      if (pcg_scalars) {
        GPU_storagebuf_free(pcg_scalars);
        pcg_scalars = nullptr;
      }
    }
    else {
      pcg_x_a = pcg_x_b = pcg_r_a = pcg_r_b = nullptr;
      pcg_p_a = pcg_p_b = pcg_ap = pcg_div = nullptr;
      pcg_partial = pcg_scalars = nullptr;
    }
    pcg_num_partials = 0;
    base_size = int2(0);
    weights_valid = false;
  }
};

static Map<uint64_t, MGPyramidGPU> *&zone_mg_pyramids_ptr()
{
  static Map<uint64_t, MGPyramidGPU> *pyramids = nullptr;
  return pyramids;
}
static Map<uint64_t, MGPyramidGPU> &zone_mg_pyramids()
{
  Map<uint64_t, MGPyramidGPU> *&pyramids = zone_mg_pyramids_ptr();
  if (pyramids == nullptr) {
    pyramids = new Map<uint64_t, MGPyramidGPU>();
  }
  return *pyramids;
}

static Map<MGScratchKey, MGPyramidGPU> *&scratch_mg_pyramids_ptr()
{
  static Map<MGScratchKey, MGPyramidGPU> *pyramids = nullptr;
  return pyramids;
}
static Map<MGScratchKey, MGPyramidGPU> &scratch_mg_pyramids()
{
  Map<MGScratchKey, MGPyramidGPU> *&pyramids = scratch_mg_pyramids_ptr();
  if (pyramids == nullptr) {
    pyramids = new Map<MGScratchKey, MGPyramidGPU>();
  }
  return *pyramids;
}

struct SimSingleTexKey {
  int slot_id = 0;
  int fmt = 0;

  uint64_t hash() const
  {
    return get_default_hash(slot_id, fmt);
  }

  friend bool operator==(const SimSingleTexKey &a, const SimSingleTexKey &b)
  {
    return a.slot_id == b.slot_id && a.fmt == b.fmt;
  }
};

struct SimSingleTexEntry {
  gpu::Texture *tex = nullptr;
  float4 last_val = float4(0.0f);
  bool initialized = false;
};

static Map<SimSingleTexKey, SimSingleTexEntry> *&sim_single_tex_cache_ptr()
{
  static Map<SimSingleTexKey, SimSingleTexEntry> *cache = nullptr;
  return cache;
}
static Map<SimSingleTexKey, SimSingleTexEntry> &sim_single_tex_cache()
{
  Map<SimSingleTexKey, SimSingleTexEntry> *&cache = sim_single_tex_cache_ptr();
  if (cache == nullptr) {
    cache = new Map<SimSingleTexKey, SimSingleTexEntry>();
  }
  return *cache;
}

static void sim_free_single_tex_cache()
{
  if (Map<SimSingleTexKey, SimSingleTexEntry> *&cache = sim_single_tex_cache_ptr();
      cache != nullptr)
  {
    const bool has_ctx = (GPU_context_active_get() != nullptr);
    for (SimSingleTexEntry &entry : cache->values()) {
      if (entry.tex != nullptr) {
        if (has_ctx) {
          GPU_texture_free(entry.tex);
        }
        entry.tex = nullptr;
      }
      entry.initialized = false;
    }
    cache->clear();
    delete cache;
    cache = nullptr;
  }
}

static gpu::Texture *sim_bind_result_tex(Context &context,
                                         gpu::Shader *sh,
                                         const char *sampler_name,
                                         const Result *res,
                                         const ResultType fallback_type,
                                         const int slot_id)
{
  if (res != nullptr && res->is_allocated() && !res->is_single_value() && res->is_stored_on_gpu())
  {
    res->bind_as_texture(sh, sampler_name);
    return nullptr;
  }

  float4 val(0.0f);
  ResultType rtype = fallback_type;
  if (res != nullptr && res->is_allocated()) {
    rtype = res->type();
    if (res->is_single_value()) {
      switch (rtype) {
        case ResultType::Float:
          val.x = res->get_single_value_default<float>();
          break;
        case ResultType::Float2: {
          const float2 v = res->get_single_value_default<float2>();
          val.x = v.x;
          val.y = v.y;
          break;
        }
        case ResultType::Float3: {
          const float3 v = res->get_single_value_default<float3>();
          val.x = v.x;
          val.y = v.y;
          val.z = v.z;
          break;
        }
        case ResultType::Float4:
          val = res->get_single_value_default<float4>();
          break;
        case ResultType::Color: {
          const Color c = res->get_single_value_default<Color>();
          val = float4(c.r, c.g, c.b, c.a);
          break;
        }
        default:
          break;
      }
    }
  }
  const gpu::TextureFormat fmt = Result::gpu_texture_format(rtype, context.get_precision());
  SimSingleTexEntry &entry = sim_single_tex_cache().lookup_or_add_default(
      SimSingleTexKey{slot_id, int(fmt)});
  if (entry.tex == nullptr) {
    entry.tex = GPU_texture_create_2d(
        "sim_single_1x1", 1, 1, 1, fmt, GPU_TEXTURE_USAGE_GENERAL, nullptr);
    entry.initialized = false;
  }
  if (entry.tex != nullptr && (!entry.initialized || entry.last_val != val)) {
    GPU_texture_update(entry.tex, GPU_DATA_FLOAT, &val);
    GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_TEXTURE_FETCH);
    entry.last_val = val;
    entry.initialized = true;
  }
  if (entry.tex != nullptr) {
    GPU_texture_bind(entry.tex, GPU_shader_get_sampler_binding(sh, sampler_name));
  }
  return entry.tex;
}

static inline void sim_unbind_result_tex(const Result *res, gpu::Texture *sv_tex)
{
  if (sv_tex != nullptr) {
    GPU_texture_unbind(sv_tex);
  }
  else if (res != nullptr && res->is_allocated() && !res->is_single_value() &&
           res->is_stored_on_gpu())
  {
    res->unbind_as_texture();
  }
}

static void mg_free_all_pyramids_gpu()
{
  sim_free_single_tex_cache();
  if (Map<uint64_t, MGPyramidGPU> *&pyrs = zone_mg_pyramids_ptr(); pyrs != nullptr) {
    for (MGPyramidGPU &pyr : pyrs->values()) {
      pyr.free_textures();
    }
    pyrs->clear();
    delete pyrs;
    pyrs = nullptr;
  }
  if (Map<MGScratchKey, MGPyramidGPU> *&pyrs = scratch_mg_pyramids_ptr(); pyrs != nullptr) {
    for (MGPyramidGPU &pyr : pyrs->values()) {
      pyr.free_textures();
    }
    pyrs->clear();
    delete pyrs;
    pyrs = nullptr;
  }
}

static void mg_free_zone_pyramid_gpu(const uint64_t key)
{
  if (zone_mg_pyramids_ptr() == nullptr) {
    return;
  }
  if (MGPyramidGPU *pyr = zone_mg_pyramids().lookup_ptr(key)) {
    pyr->free_textures();
    zone_mg_pyramids().remove(key);
  }
}

static int result_element_bytes(const ResultType type)
{
  switch (type) {
    case ResultType::Float:
      return int(sizeof(float));
    case ResultType::Float2:
      return int(sizeof(float) * 2);
    case ResultType::Float3:
      return int(sizeof(float) * 3);
    case ResultType::Color:
    case ResultType::Float4:
      return int(sizeof(float) * 4);
    default:
      return 0;
  }
}

static bool type_is_cacheable(const ResultType type)
{
  return ELEM(type,
              ResultType::Float,
              ResultType::Float2,
              ResultType::Float3,
              ResultType::Float4,
              ResultType::Color);
}

void clear_cache(SimZoneCache &cache)
{
  for (SimFieldPayload &p : cache.input_snapshot.values()) {
    p.clear();
  }
  cache.input_snapshot.clear();
  for (SimFieldPayload &p : cache.feedback.values()) {
    p.clear();
  }
  cache.feedback.clear();
  cache.solved_frames.clear();
  cache.last_solved = INT_MIN;
  cache.input_frame = INT_MIN;
  cache.eval_resolution = int2(0);
}

void prepare_cook()
{
  pyro3d::prepare_cook();
  if (sim_zone_caches_ptr() == nullptr) {
    return;
  }
  for (SimZoneCache &cache : sim_zone_caches().values()) {
    cache.input_frame = INT_MIN;
    for (SimFieldPayload &p : cache.input_snapshot.values()) {
      p.clear();
    }
    cache.input_snapshot.clear();
  }
}

void free_session_caches()
{
  pyro3d::free_session_caches();
  if (Map<SimZoneKey, SimZoneCache> *&caches = sim_zone_caches_ptr(); caches != nullptr) {
    for (SimZoneCache &cache : caches->values()) {
      clear_cache(cache);
    }
    caches->clear();
    delete caches;
    caches = nullptr;
  }
  mg_free_all_pyramids_gpu();
}

static void reset_instance(const uint session_uid, const int32_t output_node_id)
{
  pyro3d::reset_zone(session_uid, output_node_id);
  const SimZoneKey key{session_uid, output_node_id};
  if (SimZoneCache *cache = sim_zone_caches().lookup_ptr(key)) {
    clear_cache(*cache);
    sim_zone_caches().remove(key);
  }
  mg_free_zone_pyramid_gpu(zone_mg_cache_key(session_uid, output_node_id));
}

void reset_zone(const uint session_uid, const int32_t output_node_id)
{
  compositor::image_process_foreach_instance_uid(
      session_uid, [&](const uint uid) { reset_instance(uid, output_node_id); });
}

bool should_hold_solved_frame(const uint session_uid,
                              const int32_t output_node_id,
                              const int frame,
                              const Scene &scene,
                              const int2 expected_resolution)
{
  if (output_node_id == 0) {
    return false;
  }
  const int start_frame = scene_sim_start_frame(scene);
  if (frame <= start_frame) {
    return false;
  }
  const SimZoneCache *cache = lookup_cache_ptr(session_uid, output_node_id);
  if (cache == nullptr || cache->last_solved != frame || cache->feedback.is_empty()) {
    return false;
  }
  if (expected_resolution.x > 0 && expected_resolution.y > 0 && cache->eval_resolution.x > 0 &&
      cache->eval_resolution != expected_resolution)
  {
    return false;
  }
  return true;
}

bool emit_cached_feedback_socket(NodeOperation &op,
                                 const uint session_uid,
                                 const int32_t output_node_id,
                                 const char *socket_id)
{
  if (!op.has_result(socket_id)) {
    return false;
  }
  Result &out_result = op.get_result(socket_id);
  if (!out_result.should_compute()) {
    return true;
  }
  if (const SimZoneCache *cache = lookup_cache_ptr(session_uid, output_node_id)) {
    if (const SimFieldPayload *fb = cache->feedback.lookup_ptr(std::string(socket_id))) {
      if (!fb->empty() && load_payload(op.context(), *fb, out_result)) {
        return true;
      }
    }
  }
  return false;
}

SimZoneCache &lookup_or_add_cache(const uint session_uid, const int32_t output_node_id)
{
  return sim_zone_caches().lookup_or_add_default(SimZoneKey{session_uid, output_node_id});
}

SimZoneCache *lookup_cache_ptr(const uint session_uid, const int32_t output_node_id)
{
  return sim_zone_caches().lookup_ptr(SimZoneKey{session_uid, output_node_id});
}

float scene_fps(const Scene &scene)
{
  const float base = scene.r.frs_sec_base != 0 ? float(scene.r.frs_sec_base) : 1.0f;
  return math::max(float(scene.r.frs_sec) / base, 1e-6f);
}

int scene_sim_start_frame(const Scene &scene)
{
  return (scene.r.flag & SCER_PRV_RANGE) ? scene.r.psfra : scene.r.sfra;
}

uint node_tree_session_uid(const bNode &node)
{
  /* Shared GTE groups have distinct simulation histories in each calling tree. */
  if (const uint root_uid = compositor::image_process_cook_tree_session_uid()) {
    return root_uid;
  }
  if (node.runtime != nullptr && node.runtime->owner_tree != nullptr) {
    return node.runtime->owner_tree->id.session_uid;
  }
  return compositor::image_process_cook_tree_session_uid();
}

bool capture_result(Context &context, Result &input, SimFieldPayload &payload)
{
  if (!type_is_cacheable(input.type())) {
    return false;
  }

  if (input.is_single_value()) {
    payload.clear();
    const int elem = result_element_bytes(input.type());
    if (elem <= 0) {
      return false;
    }
    payload.type = input.type();
    payload.is_single = true;
    payload.size = int2(1);
    payload.bytes.reinitialize(elem);
    switch (input.type()) {
      case ResultType::Float: {
        const float v = input.get_single_value_default<float>();
        std::memcpy(payload.bytes.data(), &v, sizeof(float));
        break;
      }
      case ResultType::Float2: {
        const float2 v = input.get_single_value_default<float2>();
        std::memcpy(payload.bytes.data(), &v, sizeof(float2));
        break;
      }
      case ResultType::Float3: {
        const float3 v = input.get_single_value_default<float3>();
        std::memcpy(payload.bytes.data(), &v, sizeof(float3));
        break;
      }
      case ResultType::Float4: {
        const float4 v = input.get_single_value_default<float4>();
        std::memcpy(payload.bytes.data(), &v, sizeof(float4));
        break;
      }
      case ResultType::Color: {
        const Color c = input.get_single_value_default<Color>();
        std::memcpy(payload.bytes.data(), &c, sizeof(Color));
        break;
      }
      default:
        payload.clear();
        return false;
    }
    return true;
  }

  if (!input.is_allocated()) {
    return false;
  }

  const int2 sz = input.domain().data_size;
  if (sz.x < 1 || sz.y < 1) {
    return false;
  }

  if (context.use_gpu() && GPU_context_active_get() != nullptr) {
    gpu::Texture *src_tex = nullptr;
    Result uploaded(context, input.type(), input.precision());
    bool owns_uploaded = false;
    if (input.is_stored_on_gpu() && input.gpu_texture() != nullptr) {
      src_tex = input.gpu_texture();
    }
    else if (!input.is_stored_on_gpu() && input.cpu_data().data() != nullptr) {
      uploaded = input.upload_to_gpu(false);
      owns_uploaded = true;
      src_tex = uploaded.gpu_texture();
    }
    if (!src_tex) {
      if (owns_uploaded) {
        uploaded.release();
      }
      return false;
    }

    const gpu::TextureFormat fmt = GPU_texture_format(src_tex);
    const bool reuse = (payload.gpu_tex != nullptr && !payload.is_single && payload.size == sz &&
                        payload.gpu_fmt == fmt && payload.type == input.type());
    if (!reuse) {
      payload.clear();
      payload.gpu_tex = GPU_texture_create_2d(
          "gte_sim_zone_field", sz.x, sz.y, 1, fmt, GPU_TEXTURE_USAGE_GENERAL, nullptr);
      if (!payload.gpu_tex) {
        if (owns_uploaded) {
          uploaded.release();
        }
        return false;
      }
      payload.gpu_fmt = fmt;
    }
    payload.type = input.type();
    payload.size = sz;
    payload.is_single = false;
    payload.bytes.clear();

    GPU_memory_barrier(GPUBarrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_SHADER_IMAGE_ACCESS |
                                  GPU_BARRIER_TEXTURE_FETCH));
    GPU_texture_copy(payload.gpu_tex, src_tex);
    GPU_memory_barrier(GPUBarrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_TEXTURE_FETCH));

    if (owns_uploaded) {
      uploaded.release();
    }
    return true;
  }

  /* CPU fallback: copy raw bytes cleanly without retaining any Context*. */
  if (!input.is_stored_on_gpu() && input.cpu_data().data() != nullptr) {
    payload.clear();
    const int64_t nbytes = input.size_in_bytes();
    if (nbytes <= 0) {
      return false;
    }
    payload.type = input.type();
    payload.size = sz;
    payload.is_single = false;
    payload.bytes.reinitialize(nbytes);
    std::memcpy(payload.bytes.data(), input.cpu_data().data(), size_t(nbytes));
    return true;
  }

  return false;
}

bool load_payload(Context &context, const SimFieldPayload &payload, Result &output)
{
  if (payload.empty() || !type_is_cacheable(payload.type) || output.type() != payload.type) {
    return false;
  }

  if (payload.is_single) {
    output.allocate_single_value();
    switch (payload.type) {
      case ResultType::Float: {
        float v = 0.0f;
        std::memcpy(&v, payload.bytes.data(), sizeof(float));
        output.set_single_value(v);
        break;
      }
      case ResultType::Float2: {
        float2 v(0.0f);
        std::memcpy(&v, payload.bytes.data(), sizeof(float2));
        output.set_single_value(v);
        break;
      }
      case ResultType::Float3: {
        float3 v(0.0f);
        std::memcpy(&v, payload.bytes.data(), sizeof(float3));
        output.set_single_value(v);
        break;
      }
      case ResultType::Float4: {
        float4 v(0.0f);
        std::memcpy(&v, payload.bytes.data(), sizeof(float4));
        output.set_single_value(v);
        break;
      }
      case ResultType::Color: {
        Color c(0.0f, 0.0f, 0.0f, 1.0f);
        std::memcpy(&c, payload.bytes.data(), sizeof(Color));
        output.set_single_value(c);
        break;
      }
      default:
        return false;
    }
    return true;
  }

  const Domain dom(payload.size);
  if (payload.gpu_tex != nullptr && context.use_gpu() && GPU_context_active_get() != nullptr) {
    output.allocate_texture(dom, true, ResultStorageType::GPUImage);
    if (output.is_allocated() && output.gpu_texture() != nullptr) {
      if (GPU_texture_format(output.gpu_texture()) == payload.gpu_fmt) {
        GPU_memory_barrier(GPUBarrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_TEXTURE_FETCH));
        GPU_texture_copy(output.gpu_texture(), payload.gpu_tex);
        GPU_memory_barrier(GPUBarrier(GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_SHADER_IMAGE_ACCESS |
                                      GPU_BARRIER_TEXTURE_FETCH));
        return true;
      }
    }
    return false;
  }

  if (!payload.bytes.is_empty()) {
    output.allocate_texture(dom, false, ResultStorageType::CPUImage);
    if (output.is_allocated() && output.size_in_bytes() == payload.bytes.size()) {
      std::memcpy(
          output.cpu_data_for_write().data(), payload.bytes.data(), size_t(payload.bytes.size()));
      return true;
    }
  }

  return false;
}

void allocate_zero_output(Result &out_result)
{
  out_result.allocate_single_value();
  switch (out_result.type()) {
    case ResultType::Float:
      out_result.set_single_value(0.0f);
      break;
    case ResultType::Int:
      out_result.set_single_value(0);
      break;
    case ResultType::Color:
      out_result.set_single_value(Color(0.0f, 0.0f, 0.0f, 1.0f));
      break;
    case ResultType::Float2:
      out_result.set_single_value(float2(0.0f));
      break;
    case ResultType::Float3:
      out_result.set_single_value(float3(0.0f));
      break;
    case ResultType::Float4:
      out_result.set_single_value(float4(0.0f));
      break;
    case ResultType::Bool:
      out_result.set_single_value(false);
      break;
    case ResultType::Bundle:
      out_result.set_single_value(nodes::Bundle::create());
      break;
    default:
      out_result.allocate_invalid();
      break;
  }
}

bool begin_input_frame(NodeOperation &op,
                       const uint session_uid,
                       const int32_t output_node_id,
                       const int frame)
{
  const int start_frame = scene_sim_start_frame(op.context().get_scene());
  const bool at_start = frame <= start_frame;

  if (output_node_id != 0) {
    if (SimZoneCache *cache = lookup_cache_ptr(session_uid, output_node_id)) {
      const int2 expected_res = op.context().get_compositing_domain().data_size;
      const bool res_mismatch = (expected_res.x > 0 && expected_res.y > 0 &&
                                 cache->eval_resolution.x > 0 &&
                                 cache->eval_resolution != expected_res);
      if (at_start || (cache->last_solved != INT_MIN && frame < cache->last_solved) ||
          res_mismatch)
      {
        clear_cache(*cache);
        if (res_mismatch) {
          mg_free_zone_pyramid_gpu(zone_mg_cache_key(session_uid, output_node_id));
        }
      }
    }
  }

  if (op.has_result("Delta Time")) {
    Result &dt_out = op.get_result("Delta Time");
    if (dt_out.should_compute()) {
      const float fps = scene_fps(op.context().get_scene());
      /* A timeline jump is a single preview step, never a large solver time step. */
      const float dt = 1.0f / fps;
      dt_out.allocate_single_value();
      dt_out.set_single_value(dt);
    }
  }

  return at_start;
}

void emit_stateful_input_socket(NodeOperation &op,
                                const uint session_uid,
                                const int32_t output_node_id,
                                const int frame,
                                const bool at_start,
                                const char *socket_id)
{
  if (!op.has_result(socket_id)) {
    return;
  }
  Result &out_result = op.get_result(socket_id);
  if (!out_result.should_compute()) {
    return;
  }

  bool loaded = false;
  if (output_node_id != 0) {
    SimZoneCache &cache = lookup_or_add_cache(session_uid, output_node_id);
    const std::string item_id(socket_id);

    if (cache.input_frame == frame) {
      if (const SimFieldPayload *snap = cache.input_snapshot.lookup_ptr(item_id)) {
        if (!snap->empty()) {
          loaded = load_payload(op.context(), *snap, out_result);
        }
      }
    }

    if (!loaded && !at_start) {
      if (const SimFieldPayload *fb = cache.feedback.lookup_ptr(item_id)) {
        if (!fb->empty()) {
          loaded = load_payload(op.context(), *fb, out_result);
        }
      }
    }

    if (!loaded && op.has_input(socket_id)) {
      Result &in_result = op.get_input(socket_id);
      if ((in_result.is_allocated() || in_result.is_single_value()) &&
          in_result.type() == out_result.type())
      {
        out_result.share_data(in_result);
        loaded = true;
      }
    }

    if (loaded) {
      SimFieldPayload &snap = cache.input_snapshot.lookup_or_add_default(item_id);
      if (capture_result(op.context(), out_result, snap)) {
        cache.input_frame = frame;
      }
      return;
    }
  }
  else if (op.has_input(socket_id)) {
    Result &in_result = op.get_input(socket_id);
    if ((in_result.is_allocated() || in_result.is_single_value()) &&
        in_result.type() == out_result.type())
    {
      out_result.share_data(in_result);
      return;
    }
  }

  allocate_zero_output(out_result);
}

void emit_external_input_socket(NodeOperation &op, const char *socket_id)
{
  if (!op.has_result(socket_id)) {
    return;
  }
  Result &out_result = op.get_result(socket_id);
  if (!out_result.should_compute()) {
    return;
  }
  if (op.has_input(socket_id)) {
    Result &in_result = op.get_input(socket_id);
    if ((in_result.is_allocated() || in_result.is_single_value()) &&
        in_result.type() == out_result.type())
    {
      out_result.share_data(in_result);
      return;
    }
  }
  allocate_zero_output(out_result);
}

void store_feedback_field(Context &context,
                          const uint session_uid,
                          const int32_t output_node_id,
                          const int frame,
                          const char *socket_id,
                          Result &value)
{
  if (output_node_id == 0) {
    return;
  }
  SimZoneCache &cache = lookup_or_add_cache(session_uid, output_node_id);
  SimFieldPayload &slot = cache.feedback.lookup_or_add_default(std::string(socket_id));
  if (capture_result(context, value, slot)) {
    cache.last_solved = frame;
    cache.solved_frames.add(frame);
    cache.eval_resolution = context.get_compositing_domain().data_size;
  }
}

Vector<int2> get_sim_cached_frame_ranges(const bNodeTree &ntree)
{
  Vector<int> frames;
  const uint uid = ntree.id.session_uid;
  ntree.ensure_topology_cache();
  Set<int> unique_frames;
  for (const bNode *node : ntree.all_nodes()) {
    if (!node || node->is_muted()) {
      continue;
    }
    if (!node->is_type("ImageNodePyroSimOutput"_ustr) &&
        !node->is_type("ImageNodeFlowSimOutput"_ustr) &&
        !node->is_type("ImageNodeReactionDiffusionOutput"_ustr) &&
        !node->is_type("ImageNodeRippleOutput"_ustr))
    {
      continue;
    }
    if (node->is_type("ImageNodePyroSimOutput"_ustr)) {
      if (const pyro3d::Pyro3DSimSession *ps = pyro3d::lookup_session_ptr(uid, node->identifier)) {
        for (const int f : ps->solved_frames) {
          if (unique_frames.add(f)) {
            frames.append(f);
          }
        }
      }
      continue;
    }
    const SimZoneCache *cache = lookup_cache_ptr(uid, node->identifier);
    if (!cache || cache->solved_frames.is_empty()) {
      continue;
    }
    for (const int f : cache->solved_frames) {
      if (unique_frames.add(f)) {
        frames.append(f);
      }
    }
  }
  Vector<int2> ranges;
  if (frames.is_empty()) {
    return ranges;
  }
  std::sort(frames.begin(), frames.end());
  int range_start = frames[0];
  int range_end = frames[0];
  for (int i = 1; i < frames.size(); i++) {
    const int f = frames[i];
    if (f <= range_end + 1) {
      range_end = f;
    }
    else {
      ranges.append(int2(range_start, range_end));
      range_start = f;
      range_end = f;
    }
  }
  ranges.append(int2(range_start, range_end));
  return ranges;
}

void finish_output_frame(const uint session_uid, const int32_t output_node_id)
{
  if (output_node_id == 0) {
    return;
  }
  if (SimZoneCache *cache = lookup_cache_ptr(session_uid, output_node_id)) {
    cache->input_frame = INT_MIN;
    for (SimFieldPayload &p : cache->input_snapshot.values()) {
      p.clear();
    }
    cache->input_snapshot.clear();
  }
}

bool reset_active_zone_poll(bContext *C, const UString input_idname, const UString output_idname)
{
  SpaceNode *snode = CTX_wm_space_node(C);
  if (!snode || !snode->edittree || snode->edittree->type != NTREE_IMAGE) {
    return false;
  }
  const bNode *node = bke::node_get_active(*snode->edittree);
  if (!node) {
    return false;
  }
  return node->is_type(input_idname) || node->is_type(output_idname);
}

wmOperatorStatus reset_active_zone_exec(bContext *C,
                                        wmOperator *op,
                                        const UString input_idname,
                                        const UString output_idname,
                                        const char *zone_label)
{
  SpaceNode *snode = CTX_wm_space_node(C);
  if (!snode || !snode->edittree) {
    return OPERATOR_CANCELLED;
  }
  bNodeTree &ntree = *snode->edittree;
  bNode *node = bke::node_get_active(ntree);
  if (!node) {
    BKE_reportf(op->reports, RPT_ERROR, "No active %s simulation node", zone_label);
    return OPERATOR_CANCELLED;
  }
  int32_t output_id = 0;
  if (node->is_type(output_idname)) {
    output_id = node->identifier;
  }
  else if (node->is_type(input_idname) && node->storage) {
    output_id = static_cast<const NodeImageSimZoneInput *>(node->storage)->output_node_id;
  }
  if (output_id == 0) {
    BKE_reportf(op->reports, RPT_ERROR, "%s zone is not paired", zone_label);
    return OPERATOR_CANCELLED;
  }
  reset_zone(ntree.id.session_uid, output_id);
  {
    ImageProcessTreeDirtyState &dirty = image_process_tree_dirty_state(ntree.id.session_uid);
    dirty.topology_dirty = true;
    dirty.dirty_node_ids.clear();
  }
  WM_event_add_notifier(C, NC_NODE | NA_EDITED, &ntree);
  ED_area_tag_refresh(CTX_wm_area(C));
  BKE_reportf(op->reports, RPT_INFO, "%s simulation cache cleared", zone_label);
  return OPERATOR_FINISHED;
}

namespace {

static void mg_barrier()
{
  GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH |
                     GPU_BARRIER_TEXTURE_UPDATE | GPU_BARRIER_SHADER_STORAGE);
}

static inline void mg_bind_tex(gpu::Shader *sh, const char *name, gpu::Texture *tex)
{
  GPU_texture_bind(tex, GPU_shader_get_sampler_binding(sh, name));
}

static inline void mg_bind_img(gpu::Shader *sh, const char *name, gpu::Texture *tex)
{
  GPU_texture_image_bind(tex, GPU_shader_get_sampler_binding(sh, name));
}

static void mg_smooth_rbgs(gpu::Shader *jac_sh,
                           MGLevelGPU &lvl,
                           const int sweeps,
                           const float omega,
                           const bool reverse = false)
{
  /* A coarse level fits in one workgroup. Keep every red/black half-sweep in
   * order, but exchange FP32 values through shared memory instead of the queue. */
  const bool local = sweeps >= 2 && lvl.size.x <= 16 && lvl.size.y <= 16;
  GPU_shader_bind(jac_sh);
  GPU_shader_uniform_1f(jac_sh, "omega", omega);
  mg_bind_tex(jac_sh, "rhs_tx", lvl.rhs);
  mg_bind_tex(jac_sh, "weights_tx", lvl.weights);
  const int phases = 2 * sweeps;
  for (int i = 0; i < phases; i += local ? phases : 1) {
    const int phase = local ? (reverse ? -phases : phases) :
                              (reverse ? 2 - (i & 1) : 1 + (i & 1));
    GPU_shader_uniform_1i(jac_sh, "rb_phase", phase);
    mg_bind_tex(jac_sh, "pressure_tx", lvl.p_a);
    mg_bind_img(jac_sh, "pressure_img", lvl.p_b);
    compute_dispatch_threads_at_least(jac_sh, lvl.size);
    GPU_texture_image_unbind(lvl.p_b);
    GPU_texture_unbind(lvl.p_a);
    mg_barrier();
    std::swap(lvl.p_a, lvl.p_b);
  }
  GPU_texture_unbind(lvl.rhs);
  GPU_texture_unbind(lvl.weights);
  GPU_shader_unbind();
}

static void mg_compute_residual_gpu(gpu::Shader *res_sh, MGLevelGPU &lvl)
{
  GPU_shader_bind(res_sh);
  mg_bind_tex(res_sh, "pressure_tx", lvl.p_a);
  mg_bind_tex(res_sh, "rhs_tx", lvl.rhs);
  mg_bind_tex(res_sh, "weights_tx", lvl.weights);
  mg_bind_img(res_sh, "residual_img", lvl.res);
  compute_dispatch_threads_at_least(res_sh, lvl.size);
  GPU_texture_image_unbind(lvl.res);
  GPU_texture_unbind(lvl.p_a);
  GPU_texture_unbind(lvl.rhs);
  GPU_texture_unbind(lvl.weights);
  GPU_shader_unbind();
  mg_barrier();
}

static void mg_restrict_gpu(gpu::Shader *rst_sh, MGLevelGPU &fine, MGLevelGPU &coarse)
{
  GPU_shader_bind(rst_sh);
  GPU_shader_uniform_1f(rst_sh, "rhs_scale", 1.0f);
  mg_bind_tex(rst_sh, "fine_tx", fine.res);
  mg_bind_img(rst_sh, "coarse_img", coarse.rhs);
  compute_dispatch_threads_at_least(rst_sh, coarse.size);
  GPU_texture_image_unbind(coarse.rhs);
  GPU_texture_unbind(fine.res);
  GPU_shader_unbind();
  mg_barrier();

  const float zero_f = 0.0f;
  GPU_texture_clear(coarse.p_a, GPU_DATA_FLOAT, &zero_f);
  mg_barrier();
}

static void mg_prolong_gpu(gpu::Shader *prl_sh,
                           MGLevelGPU &fine,
                           const MGLevelGPU &coarse,
                           const float alpha)
{
  GPU_shader_bind(prl_sh);
  GPU_shader_uniform_1f(prl_sh, "alpha", alpha);
  mg_bind_tex(prl_sh, "fine_tx", fine.p_a);
  mg_bind_tex(prl_sh, "coarse_tx", coarse.p_a);
  mg_bind_tex(prl_sh, "weights_tx", fine.weights);
  mg_bind_img(prl_sh, "out_fine_img", fine.p_b);
  compute_dispatch_threads_at_least(prl_sh, fine.size);
  GPU_texture_image_unbind(fine.p_b);
  GPU_texture_unbind(fine.p_a);
  GPU_texture_unbind(coarse.p_a);
  GPU_texture_unbind(fine.weights);
  GPU_shader_unbind();
  mg_barrier();
  std::swap(fine.p_a, fine.p_b);
}

static void mg_vcycle_spd_gpu(Vector<MGLevelGPU> &levels,
                              const int l,
                              gpu::Shader *jac_sh,
                              gpu::Shader *res_sh,
                              gpu::Shader *rst_sh,
                              gpu::Shader *prl_sh)
{
  /* Strictly Symmetric Positive Definite (SPD) Galerkin V-cycle preconditioner M^-1:
   * - Pre-smooth: Red -> Black (omega = 1.0)
   * - Restrict: R = P^T (2x2 sum)
   * - Coarsest: Symmetric RB + BR sweeps
   * - Prolong: P with alpha = 1.0
   * - Post-smooth: Black -> Red (exact transpose of pre-smooth!) */
  if (l >= levels.size() - 1) {
    mg_smooth_rbgs(jac_sh, levels[l], 4, 1.0f, false);
    mg_smooth_rbgs(jac_sh, levels[l], 4, 1.0f, true);
    return;
  }
  mg_smooth_rbgs(jac_sh, levels[l], 2, 1.0f, false);
  mg_compute_residual_gpu(res_sh, levels[l]);
  mg_restrict_gpu(rst_sh, levels[l], levels[l + 1]);
  mg_vcycle_spd_gpu(levels, l + 1, jac_sh, res_sh, rst_sh, prl_sh);
  mg_prolong_gpu(prl_sh, levels[l], levels[l + 1], 1.0f);
  mg_smooth_rbgs(jac_sh, levels[l], 2, 1.0f, true);
}

static gpu::Texture *mg_pcg_solve_gpu(Context &context,
                                      MGPyramidGPU &pyr,
                                      gpu::Texture *div_tex,
                                      gpu::Texture *warm_tex,
                                      const float warm_scale,
                                      const int max_iters,
                                      gpu::Shader *jac_sh,
                                      gpu::Shader *res_sh,
                                      gpu::Shader *rst_sh,
                                      gpu::Shader *prl_sh)
{
  Vector<MGLevelGPU> &levels = pyr.levels;
  const int2 sz = levels[0].size;
  const bool has_pcg =
      (pyr.pcg_x_a != nullptr && pyr.pcg_partial != nullptr && pyr.pcg_scalars != nullptr &&
       GPU_shader_create_info_get("compositor_mg_pcg_init") != nullptr &&
       GPU_shader_create_info_get("compositor_mg_pcg_dot") != nullptr &&
       GPU_shader_create_info_get("compositor_mg_pcg_update_p") != nullptr &&
       GPU_shader_create_info_get("compositor_mg_pcg_apply_a") != nullptr &&
       GPU_shader_create_info_get("compositor_mg_pcg_update_xr") != nullptr);
  if (!has_pcg) {
    /* Fallback to SPD V-cycles directly on levels[0]. */
    const float zero_f = 0.0f;
    GPU_texture_clear(levels[0].p_a, GPU_DATA_FLOAT, &zero_f);
    if (div_tex != levels[0].rhs) {
      GPU_texture_copy(levels[0].rhs, div_tex);
    }
    mg_barrier();
    for (int vc = 0; vc < max_iters; vc++) {
      mg_vcycle_spd_gpu(levels, 0, jac_sh, res_sh, rst_sh, prl_sh);
    }
    return levels[0].p_a;
  }

  gpu::Shader *init_sh = context.get_shader("compositor_mg_pcg_init");
  gpu::Shader *dot_sh = context.get_shader("compositor_mg_pcg_dot");
  gpu::Shader *up_p_sh = context.get_shader("compositor_mg_pcg_update_p");
  gpu::Shader *ap_sh = context.get_shader("compositor_mg_pcg_apply_a");
  gpu::Shader *up_xr_sh = context.get_shader("compositor_mg_pcg_update_xr");

  const int gx = (sz.x + 15) / 16;
  const int gy = (sz.y + 15) / 16;
  const int num_partials = gx * gy;

  GPU_storagebuf_clear_to_zero(pyr.pcg_scalars);
  mg_barrier();

  /* 1. Initialize x0 (optional warm start), r0 = (-div) - A*x0, levels[0].rhs = -r0, p0 = 0. */
  {
    GPU_shader_bind(init_sh);
    GPU_shader_uniform_1i(init_sh, "use_warm", (warm_tex != nullptr) ? 1 : 0);
    GPU_shader_uniform_1f(init_sh, "warm_scale", warm_scale);
    mg_bind_tex(init_sh, "div_tx", div_tex);
    mg_bind_tex(init_sh, "warm_tx", (warm_tex != nullptr) ? warm_tex : div_tex);
    mg_bind_tex(init_sh, "weights_tx", levels[0].weights);
    mg_bind_img(init_sh, "x_img", pyr.pcg_x_a);
    mg_bind_img(init_sh, "r_img", pyr.pcg_r_a);
    mg_bind_img(init_sh, "neg_r_img", levels[0].rhs);
    mg_bind_img(init_sh, "p_img", pyr.pcg_p_a);
    compute_dispatch_threads_at_least(init_sh, sz);
    GPU_texture_image_unbind(pyr.pcg_x_a);
    GPU_texture_image_unbind(pyr.pcg_r_a);
    GPU_texture_image_unbind(levels[0].rhs);
    GPU_texture_image_unbind(pyr.pcg_p_a);
    GPU_texture_unbind(div_tex);
    if (warm_tex != nullptr) {
      GPU_texture_unbind(warm_tex);
    }
    GPU_texture_unbind(levels[0].weights);
    GPU_shader_unbind();
    mg_barrier();
  }

  auto dispatch_dot = [&](gpu::Texture *a_tex,
                          gpu::Texture *b_tex,
                          const int target_slot,
                          const int iter) {
    /* Stage 0: parallel workgroup reduction. */
    GPU_shader_bind(dot_sh);
    GPU_shader_uniform_1i(dot_sh, "stage", 0);
    GPU_shader_uniform_1i(dot_sh, "num_partials", num_partials);
    GPU_shader_uniform_1i(dot_sh, "target_slot", target_slot);
    GPU_shader_uniform_1i(dot_sh, "iter", iter);
    mg_bind_tex(dot_sh, "a_tx", a_tex);
    mg_bind_tex(dot_sh, "b_tx", b_tex);
    GPU_storagebuf_bind(pyr.pcg_partial, GPU_shader_get_ssbo_binding(dot_sh, "pcg_partial"));
    GPU_storagebuf_bind(pyr.pcg_scalars, GPU_shader_get_ssbo_binding(dot_sh, "pcg_scalars"));
    GPU_compute_dispatch(dot_sh, uint(gx), uint(gy), 1u);
    mg_barrier();

    /* Stage 1: single workgroup final reduction + race-free alpha/beta write. */
    GPU_shader_uniform_1i(dot_sh, "stage", 1);
    GPU_compute_dispatch(dot_sh, 1u, 1u, 1u);
    GPU_storagebuf_unbind(pyr.pcg_partial);
    GPU_storagebuf_unbind(pyr.pcg_scalars);
    GPU_texture_unbind(a_tex);
    GPU_texture_unbind(b_tex);
    GPU_shader_unbind();
    mg_barrier();
  };

  const float zero_f = 0.0f;
  for (int it = 0; it < max_iters; it++) {
    /* 2. Preconditioner: solve L z = -r  <=>  A z = r via 1 strictly SPD V-cycle from z=0. */
    GPU_texture_clear(levels[0].p_a, GPU_DATA_FLOAT, &zero_f);
    mg_barrier();
    mg_vcycle_spd_gpu(levels, 0, jac_sh, res_sh, rst_sh, prl_sh);

    /* 3. rz_cur = dot(r, z) and race-free beta = (it == 0) ? 0 : rz_cur / rz_prev. */
    dispatch_dot(pyr.pcg_r_a, levels[0].p_a, 0, it);

    /* 4. p = z + beta * p. */
    {
      GPU_shader_bind(up_p_sh);
      mg_bind_tex(up_p_sh, "z_tx", levels[0].p_a);
      mg_bind_tex(up_p_sh, "p_tx", pyr.pcg_p_a);
      GPU_storagebuf_bind(pyr.pcg_scalars, GPU_shader_get_ssbo_binding(up_p_sh, "pcg_scalars"));
      mg_bind_img(up_p_sh, "p_img", pyr.pcg_p_b);
      compute_dispatch_threads_at_least(up_p_sh, sz);
      GPU_texture_image_unbind(pyr.pcg_p_b);
      GPU_storagebuf_unbind(pyr.pcg_scalars);
      GPU_texture_unbind(levels[0].p_a);
      GPU_texture_unbind(pyr.pcg_p_a);
      GPU_shader_unbind();
      mg_barrier();
      std::swap(pyr.pcg_p_a, pyr.pcg_p_b);
    }

    /* 5. Ap = A * p. */
    {
      GPU_shader_bind(ap_sh);
      mg_bind_tex(ap_sh, "p_tx", pyr.pcg_p_a);
      mg_bind_tex(ap_sh, "weights_tx", levels[0].weights);
      mg_bind_img(ap_sh, "ap_img", pyr.pcg_ap);
      compute_dispatch_threads_at_least(ap_sh, sz);
      GPU_texture_image_unbind(pyr.pcg_ap);
      GPU_texture_unbind(pyr.pcg_p_a);
      GPU_texture_unbind(levels[0].weights);
      GPU_shader_unbind();
      mg_barrier();
    }

    /* 6. pAp = dot(p, Ap) and race-free alpha = rz_cur / pAp. */
    dispatch_dot(pyr.pcg_p_a, pyr.pcg_ap, 2, it);

    /* 7. x += alpha * p; r -= alpha * Ap; levels[0].rhs = -r. */
    {
      GPU_shader_bind(up_xr_sh);
      mg_bind_tex(up_xr_sh, "x_tx", pyr.pcg_x_a);
      mg_bind_tex(up_xr_sh, "r_tx", pyr.pcg_r_a);
      mg_bind_tex(up_xr_sh, "p_tx", pyr.pcg_p_a);
      mg_bind_tex(up_xr_sh, "ap_tx", pyr.pcg_ap);
      GPU_storagebuf_bind(pyr.pcg_scalars, GPU_shader_get_ssbo_binding(up_xr_sh, "pcg_scalars"));
      mg_bind_img(up_xr_sh, "x_img", pyr.pcg_x_b);
      mg_bind_img(up_xr_sh, "r_img", pyr.pcg_r_b);
      mg_bind_img(up_xr_sh, "neg_r_img", levels[0].rhs);
      compute_dispatch_threads_at_least(up_xr_sh, sz);
      GPU_texture_image_unbind(pyr.pcg_x_b);
      GPU_texture_image_unbind(pyr.pcg_r_b);
      GPU_texture_image_unbind(levels[0].rhs);
      GPU_storagebuf_unbind(pyr.pcg_scalars);
      GPU_texture_unbind(pyr.pcg_x_a);
      GPU_texture_unbind(pyr.pcg_r_a);
      GPU_texture_unbind(pyr.pcg_p_a);
      GPU_texture_unbind(pyr.pcg_ap);
      GPU_shader_unbind();
      mg_barrier();
      std::swap(pyr.pcg_x_a, pyr.pcg_x_b);
      std::swap(pyr.pcg_r_a, pyr.pcg_r_b);
    }
  }

  return pyr.pcg_x_a;
}

static MGPyramidGPU &mg_acquire_and_prepare_levels_gpu(Context &context,
                                                       const uint64_t cache_key,
                                                       const int2 base_size,
                                                       const Result *obs_mask,
                                                       const int boundary_mode,
                                                       gpu::Shader *init_w_sh,
                                                       gpu::Shader *coarsen_w_sh,
                                                       const float axisymmetry = 0.0f,
                                                       const float axis_x = 0.5f,
                                                       const bool reuse_weights = false)
{
  /* Always use FP32 (SFLOAT_32 / SFLOAT_32_32_32_32) inside the Poisson MG-PCG pyramid
   * to prevent FP16 gradient cancellation and coarse Galerkin weight loss. */
  const gpu::TextureFormat scalar_fmt = gpu::TextureFormat::SFLOAT_32;
  const gpu::TextureFormat weights_fmt = gpu::TextureFormat::SFLOAT_32_32_32_32;
  MGPyramidGPU &pyr = (cache_key != 0) ?
                          zone_mg_pyramids().lookup_or_add_default(cache_key) :
                          scratch_mg_pyramids().lookup_or_add_default(
                              MGScratchKey{base_size, int(scalar_fmt), int(weights_fmt)});

  if (!pyr.levels.is_empty() && (pyr.base_size != base_size || pyr.scalar_fmt != scalar_fmt ||
                                 pyr.weights_fmt != weights_fmt))
  {
    pyr.free_textures();
  }

  if (pyr.levels.is_empty()) {
    const float zero_f = 0.0f;
    const float zero_f4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int2 cur_sz = base_size;
    for (int l = 0; l < 12; l++) {
      MGLevelGPU lvl;
      lvl.size = cur_sz;
      lvl.p_a = GPU_texture_create_2d(
          "mg_p_a", cur_sz.x, cur_sz.y, 1, scalar_fmt, GPU_TEXTURE_USAGE_GENERAL, nullptr);
      lvl.p_b = GPU_texture_create_2d(
          "mg_p_b", cur_sz.x, cur_sz.y, 1, scalar_fmt, GPU_TEXTURE_USAGE_GENERAL, nullptr);
      lvl.rhs = GPU_texture_create_2d(
          "mg_rhs", cur_sz.x, cur_sz.y, 1, scalar_fmt, GPU_TEXTURE_USAGE_GENERAL, nullptr);
      lvl.res = GPU_texture_create_2d(
          "mg_res", cur_sz.x, cur_sz.y, 1, scalar_fmt, GPU_TEXTURE_USAGE_GENERAL, nullptr);
      lvl.weights = GPU_texture_create_2d(
          "mg_weights", cur_sz.x, cur_sz.y, 1, weights_fmt, GPU_TEXTURE_USAGE_GENERAL, nullptr);
      GPU_texture_clear(lvl.p_a, GPU_DATA_FLOAT, &zero_f);
      GPU_texture_clear(lvl.p_b, GPU_DATA_FLOAT, &zero_f);
      GPU_texture_clear(lvl.rhs, GPU_DATA_FLOAT, &zero_f);
      GPU_texture_clear(lvl.res, GPU_DATA_FLOAT, &zero_f);
      GPU_texture_clear(lvl.weights, GPU_DATA_FLOAT, zero_f4);
      pyr.levels.append(lvl);

      if (cur_sz.x <= 4 || cur_sz.y <= 4) {
        break;
      }
      cur_sz = int2(math::max((cur_sz.x + 1) / 2, 1), math::max((cur_sz.y + 1) / 2, 1));
    }

    auto mk_pcg_tex = [&](const char *name) {
      gpu::Texture *t = GPU_texture_create_2d(
          name, base_size.x, base_size.y, 1, scalar_fmt, GPU_TEXTURE_USAGE_GENERAL, nullptr);
      GPU_texture_clear(t, GPU_DATA_FLOAT, &zero_f);
      return t;
    };
    pyr.pcg_x_a = mk_pcg_tex("mg_pcg_xa");
    pyr.pcg_x_b = mk_pcg_tex("mg_pcg_xb");
    pyr.pcg_r_a = mk_pcg_tex("mg_pcg_ra");
    pyr.pcg_r_b = mk_pcg_tex("mg_pcg_rb");
    pyr.pcg_p_a = mk_pcg_tex("mg_pcg_pa");
    pyr.pcg_p_b = mk_pcg_tex("mg_pcg_pb");
    pyr.pcg_ap = mk_pcg_tex("mg_pcg_ap");
    pyr.pcg_div = mk_pcg_tex("mg_pcg_div");
    const int gx = (base_size.x + 15) / 16;
    const int gy = (base_size.y + 15) / 16;
    pyr.pcg_num_partials = math::max(gx * gy, 1);
    pyr.pcg_partial = GPU_storagebuf_create(size_t(pyr.pcg_num_partials) * sizeof(float));
    pyr.pcg_scalars = GPU_storagebuf_create(8 * sizeof(float));
    GPU_storagebuf_clear_to_zero(pyr.pcg_partial);
    GPU_storagebuf_clear_to_zero(pyr.pcg_scalars);

    pyr.base_size = base_size;
    pyr.scalar_fmt = scalar_fmt;
    pyr.weights_fmt = weights_fmt;
    pyr.weights_valid = false;
    mg_barrier();
  }

  const bool obs_is_single = (obs_mask == nullptr || !obs_mask->is_allocated() ||
                              obs_mask->is_single_value());
  const float obs_val = (obs_mask != nullptr && obs_mask->is_allocated() &&
                         obs_mask->is_single_value()) ?
                            obs_mask->get_single_value_default<float>() :
                            (obs_is_single ? 0.0f : -1.0f);
  const bool can_reuse_weights = pyr.weights_valid &&
                                 pyr.last_boundary_mode == boundary_mode &&
                                 pyr.last_axisymmetry == axisymmetry &&
                                 pyr.last_axis_x == axis_x &&
                                 (reuse_weights || (pyr.last_obs_single && obs_is_single &&
                                                    pyr.last_obs_val == obs_val));
  if (!can_reuse_weights) {
    /* Level 0 exact cut-cell + boundary weights. */
    GPU_shader_bind(init_w_sh);
    GPU_shader_uniform_1i(init_w_sh, "boundary_mode", boundary_mode);
    GPU_shader_uniform_1f(init_w_sh, "axisymmetry", axisymmetry);
    GPU_shader_uniform_1f(init_w_sh, "axis_x", axis_x);
    gpu::Texture *s_o = sim_bind_result_tex(
        context, init_w_sh, "obstacle_tx", obs_mask, ResultType::Float, 0);
    mg_bind_img(init_w_sh, "weights_img", pyr.levels[0].weights);
    compute_dispatch_threads_at_least(init_w_sh, pyr.levels[0].size);
    GPU_texture_image_unbind(pyr.levels[0].weights);
    sim_unbind_result_tex(obs_mask, s_o);
    GPU_shader_unbind();
    mg_barrier();

    /* Exact Galerkin operator coarsening L_c = P^T L_f P across coarse levels. */
    for (int l = 1; l < pyr.levels.size(); l++) {
      GPU_shader_bind(coarsen_w_sh);
      mg_bind_tex(coarsen_w_sh, "fine_weights_tx", pyr.levels[l - 1].weights);
      mg_bind_img(coarsen_w_sh, "coarse_weights_img", pyr.levels[l].weights);
      compute_dispatch_threads_at_least(coarsen_w_sh, pyr.levels[l].size);
      GPU_texture_image_unbind(pyr.levels[l].weights);
      GPU_texture_unbind(pyr.levels[l - 1].weights);
      GPU_shader_unbind();
      mg_barrier();
    }

    pyr.weights_valid = true;
    pyr.last_obs_single = obs_is_single;
    pyr.last_obs_val = obs_val;
    pyr.last_boundary_mode = boundary_mode;
    pyr.last_axisymmetry = axisymmetry;
    pyr.last_axis_x = axis_x;
  }

  return pyr;
}

static void dispatch_advect_sl(gpu::Shader *sl_sh,
                               Context &context,
                               const Result &src,
                               const Result &vel,
                               Result &dst,
                               const float dt,
                               const float diss,
                               const int2 size,
                               const int boundary_mode)
{
  GPU_shader_bind(sl_sh);
  GPU_shader_uniform_1f(sl_sh, "timestep", dt);
  GPU_shader_uniform_1f(sl_sh, "dissipation", diss);
  GPU_shader_uniform_1i(sl_sh, "boundary_mode", boundary_mode);
  gpu::Texture *s_src = sim_bind_result_tex(context, sl_sh, "field_tx", &src, src.type(), 0);
  gpu::Texture *s_vel = sim_bind_result_tex(
      context, sl_sh, "velocity_tx", &vel, ResultType::Float2, 1);
  dst.bind_as_image(sl_sh, "output_img");
  compute_dispatch_threads_at_least(sl_sh, size);
  dst.unbind_as_image();
  sim_unbind_result_tex(&src, s_src);
  sim_unbind_result_tex(&vel, s_vel);
  GPU_shader_unbind();
  mg_barrier();
}

}  // namespace

bool project_velocity_multigrid_gpu(Context &context,
                                    const Domain &domain,
                                    const Result &in_vel,
                                    const Result *extra_div,
                                    const Result *obs_mask,
                                    const Result *obs_vel,
                                    const int total_vcycles,
                                    const int boundary_mode,
                                    Result &out_vel,
                                    Result *out_pressure,
                                    Result *out_div,
                                    const float axisymmetry,
                                    const float axis_x,
                                    const uint64_t mg_cache_key)
{
  if (!context.use_gpu() || domain.data_size.x < 1 || domain.data_size.y < 1 ||
      GPU_shader_create_info_get("compositor_non_divergent_div") == nullptr ||
      GPU_shader_create_info_get("compositor_mg_init_weights") == nullptr ||
      GPU_shader_create_info_get("compositor_mg_coarsen_weights") == nullptr ||
      GPU_shader_create_info_get("compositor_non_divergent_jacobi") == nullptr ||
      GPU_shader_create_info_get("compositor_non_divergent_residual") == nullptr ||
      GPU_shader_create_info_get("compositor_non_divergent_restrict") == nullptr ||
      GPU_shader_create_info_get("compositor_non_divergent_prolong") == nullptr ||
      GPU_shader_create_info_get("compositor_non_divergent_grad") == nullptr)
  {
    return false;
  }

  gpu::Shader *div_sh = context.get_shader("compositor_non_divergent_div");
  gpu::Shader *init_w_sh = context.get_shader("compositor_mg_init_weights");
  gpu::Shader *coarsen_w_sh = context.get_shader("compositor_mg_coarsen_weights");
  gpu::Shader *jac_sh = context.get_shader("compositor_non_divergent_jacobi");
  gpu::Shader *res_sh = context.get_shader("compositor_non_divergent_residual");
  gpu::Shader *rst_sh = context.get_shader("compositor_non_divergent_restrict");
  gpu::Shader *prl_sh = context.get_shader("compositor_non_divergent_prolong");
  gpu::Shader *grd_sh = context.get_shader("compositor_non_divergent_grad");
  if (!div_sh || !init_w_sh || !coarsen_w_sh || !jac_sh || !res_sh || !rst_sh || !prl_sh ||
      !grd_sh)
  {
    return false;
  }

  const int budget = math::clamp(total_vcycles, 1, 16);
  const int outer_iters = (budget >= 2) ? 2 : 1;
  const int inner_pcg_iters = math::max(1, (budget + outer_iters - 1) / outer_iters);

  Result up_vel(context, in_vel.type(), in_vel.precision());
  Result up_obs(context, ResultType::Float, context.get_precision());
  Result up_ovel(context, ResultType::Float2, context.get_precision());
  Result up_ediv(context, ResultType::Float, context.get_precision());
  up_vel.set_reference_count(1);
  up_obs.set_reference_count(1);
  up_ovel.set_reference_count(1);
  up_ediv.set_reference_count(1);

  auto ensure_gpu_or_null = [&](const Result *src, Result &tmp) -> const Result * {
    if (src == nullptr || !src->is_allocated()) {
      return nullptr;
    }
    if (src->is_single_value() || src->is_stored_on_gpu()) {
      return src;
    }
    if (src->cpu_data().data() != nullptr) {
      tmp = src->upload_to_gpu(true);
      return &tmp;
    }
    return nullptr;
  };

  const Result *vel_src = ensure_gpu_or_null(&in_vel, up_vel);
  const Result *obs_src = ensure_gpu_or_null(obs_mask, up_obs);
  const Result *ovel_src = ensure_gpu_or_null(obs_vel, up_ovel);
  const Result *div_src = ensure_gpu_or_null(extra_div, up_ediv);

  const float extra_div_scale = (div_src != nullptr) ?
                                    (1.0f / float(math::max(domain.data_size.y, 1))) :
                                    0.0f;
  const float zero_f = 0.0f;

  MGPyramidGPU &pyr = mg_acquire_and_prepare_levels_gpu(context,
                                                        mg_cache_key,
                                                        domain.data_size,
                                                        obs_src,
                                                        boundary_mode,
                                                        init_w_sh,
                                                        coarsen_w_sh,
                                                        axisymmetry,
                                                        axis_x);
  Vector<MGLevelGPU> &levels = pyr.levels;

  Result vel_a = context.create_result(ResultType::Float2);
  Result vel_b = context.create_result(ResultType::Float2);
  vel_a.set_reference_count(1);
  vel_b.set_reference_count(1);
  vel_a.allocate_texture(domain, true);
  if (outer_iters > 1) {
    vel_b.allocate_texture(domain, true);
  }

  gpu::Texture *p_total_a = nullptr;
  gpu::Texture *p_total_b = nullptr;
  if (out_pressure != nullptr) {
    p_total_a = pyr.pcg_r_b;
    p_total_b = pyr.pcg_p_b;
    GPU_texture_clear(p_total_a, GPU_DATA_FLOAT, &zero_f);
    GPU_texture_clear(p_total_b, GPU_DATA_FLOAT, &zero_f);
    mg_barrier();
  }

  for (int outer = 0; outer < outer_iters; outer++) {
    const Result *cur_vel = (outer == 0) ? vel_src : &vel_a;
    Result &dst_vel = (outer == 0) ? vel_a : vel_b;

    GPU_shader_bind(div_sh);
    GPU_shader_uniform_1i(div_sh, "boundary_mode", boundary_mode);
    GPU_shader_uniform_1f(div_sh, "extra_div_scale", extra_div_scale);
    GPU_shader_uniform_1f(div_sh, "axisymmetry", axisymmetry);
    GPU_shader_uniform_1f(div_sh, "axis_x", axis_x);
    gpu::Texture *s_v0 = sim_bind_result_tex(
        context, div_sh, "velocity_tx", cur_vel, ResultType::Float2, 3);
    gpu::Texture *s_o0 = sim_bind_result_tex(
        context, div_sh, "obstacle_tx", obs_src, ResultType::Float, 0);
    gpu::Texture *s_ov0 = sim_bind_result_tex(
        context, div_sh, "obstacle_vel_tx", ovel_src, ResultType::Float2, 1);
    gpu::Texture *s_ed0 = sim_bind_result_tex(
        context, div_sh, "extra_div_tx", div_src, ResultType::Float, 2);
    mg_bind_img(div_sh, "div_img", pyr.pcg_div);
    compute_dispatch_threads_at_least(div_sh, levels[0].size);
    GPU_texture_image_unbind(pyr.pcg_div);
    sim_unbind_result_tex(cur_vel, s_v0);
    sim_unbind_result_tex(obs_src, s_o0);
    sim_unbind_result_tex(ovel_src, s_ov0);
    sim_unbind_result_tex(div_src, s_ed0);
    GPU_shader_unbind();
    mg_barrier();

    gpu::Texture *p_sol = mg_pcg_solve_gpu(
        context, pyr, pyr.pcg_div, nullptr, 0.0f, inner_pcg_iters, jac_sh, res_sh, rst_sh, prl_sh);

    /* Subtract pressure gradient and enforce obstacle / wall BCs. */
    GPU_shader_bind(grd_sh);
    GPU_shader_uniform_1i(grd_sh, "boundary_mode", boundary_mode);
    gpu::Texture *s_vg = sim_bind_result_tex(
        context, grd_sh, "velocity_tx", cur_vel, ResultType::Float2, 3);
    mg_bind_tex(grd_sh, "pressure_tx", p_sol);
    gpu::Texture *s_og = sim_bind_result_tex(
        context, grd_sh, "obstacle_tx", obs_src, ResultType::Float, 0);
    gpu::Texture *s_ovg = sim_bind_result_tex(
        context, grd_sh, "obstacle_vel_tx", ovel_src, ResultType::Float2, 1);
    dst_vel.bind_as_image(grd_sh, "velocity_img");
    compute_dispatch_threads_at_least(grd_sh, domain.data_size);
    dst_vel.unbind_as_image();
    sim_unbind_result_tex(cur_vel, s_vg);
    GPU_texture_unbind(p_sol);
    sim_unbind_result_tex(obs_src, s_og);
    sim_unbind_result_tex(ovel_src, s_ovg);
    GPU_shader_unbind();
    mg_barrier();

    if (outer > 0) {
      std::swap(vel_a, vel_b);
    }

    if (out_pressure != nullptr) {
      if (outer == 0) {
        GPU_texture_copy(levels[0].res, p_sol);
        mg_barrier();
      }
      else {
        GPU_shader_bind(prl_sh);
        GPU_shader_uniform_1f(prl_sh, "alpha", 1.0f);
        mg_bind_tex(prl_sh, "fine_tx", levels[0].res);
        mg_bind_tex(prl_sh, "coarse_tx", p_sol);
        mg_bind_tex(prl_sh, "weights_tx", levels[0].weights);
        mg_bind_img(prl_sh, "out_fine_img", pyr.pcg_div);
        compute_dispatch_threads_at_least(prl_sh, domain.data_size);
        GPU_texture_image_unbind(pyr.pcg_div);
        GPU_texture_unbind(levels[0].res);
        GPU_texture_unbind(p_sol);
        GPU_texture_unbind(levels[0].weights);
        GPU_shader_unbind();
        mg_barrier();
        GPU_texture_copy(levels[0].res, pyr.pcg_div);
        mg_barrier();
      }
    }
  }

  out_vel.share_data(vel_a);

  if (out_pressure != nullptr &&
      GPU_shader_create_info_get("compositor_sim_resample_float") != nullptr)
  {
    if (gpu::Shader *copy_sh = context.get_shader("compositor_sim_resample_float")) {
      out_pressure->allocate_texture(domain, true);
      GPU_shader_bind(copy_sh);
      GPU_shader_uniform_1f(copy_sh, "value_scale", 1.0f);
      mg_bind_tex(copy_sh, "input_tx", levels[0].res);
      out_pressure->bind_as_image(copy_sh, "output_img");
      compute_dispatch_threads_at_least(copy_sh, domain.data_size);
      out_pressure->unbind_as_image();
      GPU_texture_unbind(levels[0].res);
      GPU_shader_unbind();
      mg_barrier();
    }
  }

  if (out_div != nullptr) {
    GPU_shader_bind(div_sh);
    GPU_shader_uniform_1i(div_sh, "boundary_mode", boundary_mode);
    GPU_shader_uniform_1f(div_sh, "extra_div_scale", 0.0f);
    GPU_shader_uniform_1f(div_sh, "axisymmetry", axisymmetry);
    GPU_shader_uniform_1f(div_sh, "axis_x", axis_x);
    vel_a.bind_as_texture(div_sh, "velocity_tx");
    gpu::Texture *s_od = sim_bind_result_tex(
        context, div_sh, "obstacle_tx", obs_src, ResultType::Float, 0);
    gpu::Texture *s_ovd = sim_bind_result_tex(
        context, div_sh, "obstacle_vel_tx", ovel_src, ResultType::Float2, 1);
    gpu::Texture *s_edd = sim_bind_result_tex(
        context, div_sh, "extra_div_tx", nullptr, ResultType::Float, 2);
    mg_bind_img(div_sh, "div_img", pyr.pcg_div);
    compute_dispatch_threads_at_least(div_sh, domain.data_size);
    GPU_texture_image_unbind(pyr.pcg_div);
    vel_a.unbind_as_texture();
    sim_unbind_result_tex(obs_src, s_od);
    sim_unbind_result_tex(ovel_src, s_ovd);
    sim_unbind_result_tex(nullptr, s_edd);
    GPU_shader_unbind();
    mg_barrier();

    if (gpu::Shader *copy_sh = context.get_shader("compositor_sim_resample_float")) {
      out_div->allocate_texture(domain, true);
      GPU_shader_bind(copy_sh);
      GPU_shader_uniform_1f(copy_sh, "value_scale", 1.0f);
      mg_bind_tex(copy_sh, "input_tx", pyr.pcg_div);
      out_div->bind_as_image(copy_sh, "output_img");
      compute_dispatch_threads_at_least(copy_sh, domain.data_size);
      out_div->unbind_as_image();
      GPU_texture_unbind(pyr.pcg_div);
      GPU_shader_unbind();
      mg_barrier();
    }
  }

  vel_a.release();
  if (vel_b.is_allocated()) {
    vel_b.release();
  }
  UNUSED_VARS(p_total_a, p_total_b);
  if (up_vel.is_allocated()) {
    up_vel.release();
  }
  if (up_obs.is_allocated()) {
    up_obs.release();
  }
  if (up_ovel.is_allocated()) {
    up_ovel.release();
  }
  if (up_ediv.is_allocated()) {
    up_ediv.release();
  }
  return true;
}

bool advect_field_gpu(Context &context,
                      const Domain &domain,
                      const Result &in_field,
                      const Result &vel,
                      const float dt,
                      const float dissipation,
                      const bool use_maccormack,
                      Result &out_field,
                      const int boundary_mode)
{
  const float diss = math::max(dissipation, 0.0f);
  if (in_field.is_single_value()) {
    const float decay = std::exp(-diss * std::abs(dt));
    out_field.allocate_single_value();
    switch (in_field.type()) {
      case ResultType::Float:
        out_field.set_single_value(in_field.get_single_value_default<float>() * decay);
        return true;
      case ResultType::Float2:
        out_field.set_single_value(in_field.get_single_value_default<float2>() * decay);
        return true;
      case ResultType::Color: {
        Color c = in_field.get_single_value_default<Color>();
        c.r *= decay;
        c.g *= decay;
        c.b *= decay;
        out_field.set_single_value(c);
        return true;
      }
      default:
        return false;
    }
  }

  if (!context.use_gpu() || domain.data_size.x < 1 || domain.data_size.y < 1 ||
      GPU_shader_create_info_get("compositor_pyro_advect") == nullptr)
  {
    return false;
  }

  gpu::Shader *sl_sh = context.get_shader("compositor_pyro_advect");
  if (!sl_sh) {
    return false;
  }

  const bool is_color = (in_field.type() == ResultType::Color);
  const bool is_float = (in_field.type() == ResultType::Float);
  const bool is_float2 = (in_field.type() == ResultType::Float2);
  if (!is_color && !is_float && !is_float2) {
    return false;
  }

  gpu::Shader *resample_sh = nullptr;
  if (is_float) {
    if (GPU_shader_create_info_get("compositor_sim_resample_float") == nullptr) {
      return false;
    }
    resample_sh = context.get_shader("compositor_sim_resample_float");
    if (!resample_sh) {
      return false;
    }
  }
  else if (is_float2) {
    if (GPU_shader_create_info_get("compositor_sim_resample_float2") == nullptr) {
      return false;
    }
    resample_sh = context.get_shader("compositor_sim_resample_float2");
    if (!resample_sh) {
      return false;
    }
  }

  gpu::Shader *mc_sh = nullptr;
  if (use_maccormack && GPU_shader_create_info_get("compositor_pyro_advect_maccormack") != nullptr)
  {
    mc_sh = context.get_shader("compositor_pyro_advect_maccormack");
  }

  Result tmp_rgba = context.create_result(ResultType::Color);
  tmp_rgba.set_reference_count(1);
  if (is_color) {
    out_field.allocate_texture(domain, true);
  }
  else {
    tmp_rgba.allocate_texture(domain, true);
  }
  Result &rgba_dst = is_color ? out_field : tmp_rgba;

  if (mc_sh != nullptr) {
    Result phi_hat = context.create_result(ResultType::Color);
    Result phi_hat_back = context.create_result(ResultType::Color);
    phi_hat.set_reference_count(1);
    phi_hat_back.set_reference_count(1);
    phi_hat.allocate_texture(domain, true);
    phi_hat_back.allocate_texture(domain, true);

    dispatch_advect_sl(
        sl_sh, context, in_field, vel, phi_hat, dt, 0.0f, domain.data_size, boundary_mode);
    dispatch_advect_sl(
        sl_sh, context, phi_hat, vel, phi_hat_back, -dt, 0.0f, domain.data_size, boundary_mode);

    GPU_shader_bind(mc_sh);
    GPU_shader_uniform_1f(mc_sh, "timestep", dt);
    GPU_shader_uniform_1f(mc_sh, "dissipation", diss);
    GPU_shader_uniform_1i(mc_sh, "boundary_mode", boundary_mode);
    gpu::Texture *s_field = sim_bind_result_tex(
        context, mc_sh, "field_tx", &in_field, in_field.type(), 0);
    phi_hat.bind_as_texture(mc_sh, "phi_hat_tx");
    phi_hat_back.bind_as_texture(mc_sh, "phi_hat_back_tx");
    gpu::Texture *s_vel = sim_bind_result_tex(
        context, mc_sh, "velocity_tx", &vel, ResultType::Float2, 1);
    rgba_dst.bind_as_image(mc_sh, "output_img");
    compute_dispatch_threads_at_least(mc_sh, domain.data_size);
    rgba_dst.unbind_as_image();
    sim_unbind_result_tex(&in_field, s_field);
    phi_hat.unbind_as_texture();
    phi_hat_back.unbind_as_texture();
    sim_unbind_result_tex(&vel, s_vel);
    GPU_shader_unbind();
    mg_barrier();

    phi_hat.release();
    phi_hat_back.release();
  }
  else {
    dispatch_advect_sl(
        sl_sh, context, in_field, vel, rgba_dst, dt, diss, domain.data_size, boundary_mode);
  }

  if (is_float) {
    out_field.allocate_texture(domain, true);
    GPU_shader_bind(resample_sh);
    GPU_shader_uniform_1f(resample_sh, "value_scale", 1.0f);
    tmp_rgba.bind_as_texture(resample_sh, "input_tx");
    out_field.bind_as_image(resample_sh, "output_img");
    compute_dispatch_threads_at_least(resample_sh, domain.data_size);
    out_field.unbind_as_image();
    tmp_rgba.unbind_as_texture();
    GPU_shader_unbind();
    mg_barrier();
    tmp_rgba.release();
  }
  else if (is_float2) {
    out_field.allocate_texture(domain, true);
    GPU_shader_bind(resample_sh);
    GPU_shader_uniform_2f(resample_sh, "value_scale", 1.0f, 1.0f);
    tmp_rgba.bind_as_texture(resample_sh, "input_tx");
    out_field.bind_as_image(resample_sh, "output_img");
    compute_dispatch_threads_at_least(resample_sh, domain.data_size);
    out_field.unbind_as_image();
    tmp_rgba.unbind_as_texture();
    GPU_shader_unbind();
    mg_barrier();
    tmp_rgba.release();
  }

  return true;
}

bool apply_vorticity_confinement_gpu(Context &context,
                                     const Domain &domain,
                                     const Result &in_vel,
                                     const float vorticity,
                                     const float dt,
                                     Result &out_vel,
                                     const Result *obs_mask)
{
  if (vorticity <= 1e-5f || dt <= 0.0f || in_vel.is_single_value() || !context.use_gpu() ||
      domain.data_size.x < 3 || domain.data_size.y < 3 ||
      GPU_shader_create_info_get("compositor_sim_curl") == nullptr ||
      GPU_shader_create_info_get("compositor_sim_vorticity") == nullptr)
  {
    return false;
  }

  gpu::Shader *curl_sh = context.get_shader("compositor_sim_curl");
  gpu::Shader *vort_sh = context.get_shader("compositor_sim_vorticity");
  if (!curl_sh || !vort_sh) {
    return false;
  }

  Result curl_res = context.create_result(ResultType::Float);
  curl_res.set_reference_count(1);
  curl_res.allocate_texture(domain, true);

  /* Pass 1: Compute scalar 2D vorticity omega = 0.5 * (dv_y/dx - dv_x/dy). */
  GPU_shader_bind(curl_sh);
  gpu::Texture *s_v0 = in_vel.bind_as_texture_or_single_value(curl_sh, "velocity_tx");
  curl_res.bind_as_image(curl_sh, "output_img");
  compute_dispatch_threads_at_least(curl_sh, domain.data_size);
  curl_res.unbind_as_image();
  in_vel.unbind_as_texture_or_single_value(s_v0);
  GPU_shader_unbind();
  mg_barrier();

  /* Optional Pass 1b: Zero curl inside solid obstacles so circular mask staircases never inject
   * high-frequency rim speckles into Kármán wakes. */
  Result masked_curl = context.create_result(ResultType::Float);
  masked_curl.set_reference_count(1);
  Result *curl_for_vort = &curl_res;
  const bool has_obs = (obs_mask != nullptr) &&
                       (!obs_mask->is_single_value() ||
                        obs_mask->get_single_value_default<float>() > 0.5f);
  if (has_obs && GPU_shader_create_info_get("compositor_sim_mask_scalar") != nullptr) {
    if (gpu::Shader *mask_sh = context.get_shader("compositor_sim_mask_scalar")) {
      masked_curl.allocate_texture(domain, true);
      GPU_shader_bind(mask_sh);
      GPU_shader_uniform_1i(mask_sh, "mode", 3); /* mode 3 = smooth halo zero around solid */
      curl_res.bind_as_texture(mask_sh, "input_tx");
      gpu::Texture *s_o = sim_bind_result_tex(
          context, mask_sh, "solid_tx", obs_mask, ResultType::Float, 0);
      gpu::Texture *s_a = sim_bind_result_tex(
          context, mask_sh, "air_tx", nullptr, ResultType::Float, 1);
      masked_curl.bind_as_image(mask_sh, "output_img");
      compute_dispatch_threads_at_least(mask_sh, domain.data_size);
      masked_curl.unbind_as_image();
      curl_res.unbind_as_texture();
      sim_unbind_result_tex(obs_mask, s_o);
      sim_unbind_result_tex(nullptr, s_a);
      GPU_shader_unbind();
      mg_barrier();
      curl_for_vort = &masked_curl;
    }
  }

  /* Pass 2: Apply confinement force f = eps * h * (N x omega) * dt (scaled by 2.5x so user
   * Vorticity 1..4 matches Houdini/Fedkiw crisp multi-turn spirals without high-freq noise). */
  out_vel.allocate_texture(domain, true);
  GPU_shader_bind(vort_sh);
  GPU_shader_uniform_1f(vort_sh, "curl_strength", vorticity * 2.5f);
  GPU_shader_uniform_1f(vort_sh, "timestep", dt);
  gpu::Texture *s_v1 = in_vel.bind_as_texture_or_single_value(vort_sh, "velocity_tx");
  curl_for_vort->bind_as_texture(vort_sh, "curl_tx");
  out_vel.bind_as_image(vort_sh, "output_img");
  compute_dispatch_threads_at_least(vort_sh, domain.data_size);
  out_vel.unbind_as_image();
  in_vel.unbind_as_texture_or_single_value(s_v1);
  curl_for_vort->unbind_as_texture();
  GPU_shader_unbind();
  mg_barrier();

  curl_res.release();
  if (masked_curl.is_allocated()) {
    masked_curl.release();
  }
  return true;
}

/* --------------------------------------------------------------------
 * Shared CPU Multigrid Solver & Staggered MAC Pipeline (GPU + CPU)
 * -------------------------------------------------------------------- */

namespace {

struct CPUMGLevel {
  int2 size;
  std::vector<float> p;
  std::vector<float> rhs;
  std::vector<float> res;
  std::vector<float4> w; /* (wL, wR, wB, wT) */
};

static inline float cpu_obs_weight(const float sC, const float sN)
{
  return (sN >= 0.98f) ? 0.0f : math::clamp(1.0f - math::max(sC, sN), 0.0f, 1.0f);
}

static void cpu_mg_smooth_rbgs(CPUMGLevel &lvl, const int sweeps, const float omega)
{
  const int w = lvl.size.x;
  const int h = lvl.size.y;
  auto idx = [w](int x, int y) { return size_t(y) * size_t(w) + size_t(x); };

  for (int sw = 0; sw < sweeps; sw++) {
    for (int phase = 0; phase < 2; phase++) {
      parallel_for(lvl.size, [&](const int2 texel) {
        if (((texel.x + texel.y) & 1) != phase) {
          return;
        }
        const size_t c = idx(texel.x, texel.y);
        const float4 wt = lvl.w[c];
        const float diag = wt.x + wt.y + wt.z + wt.w;
        if (diag < 1e-4f) {
          lvl.p[c] = 0.0f;
          return;
        }
        float sum_p = 0.0f;
        if (texel.x > 0 && wt.x > 0.0f) {
          sum_p += wt.x * lvl.p[idx(texel.x - 1, texel.y)];
        }
        if (texel.x < w - 1 && wt.y > 0.0f) {
          sum_p += wt.y * lvl.p[idx(texel.x + 1, texel.y)];
        }
        if (texel.y > 0 && wt.z > 0.0f) {
          sum_p += wt.z * lvl.p[idx(texel.x, texel.y - 1)];
        }
        if (texel.y < h - 1 && wt.w > 0.0f) {
          sum_p += wt.w * lvl.p[idx(texel.x, texel.y + 1)];
        }
        const float p_jac = (sum_p - lvl.rhs[c]) / diag;
        lvl.p[c] = math::interpolate(lvl.p[c], p_jac, omega);
      });
    }
  }
}

static inline float cpu_axis_metric(const float x_norm, const float axisym, const float ax_x)
{
  if (axisym <= 1e-5f) {
    return 1.0f;
  }
  const float dx = x_norm - ax_x;
  const float r = std::sqrt(dx * dx + 0.072f * 0.072f);
  const float r_norm = math::clamp(r / 0.25f, 0.28f, 3.0f);
  return math::interpolate(1.0f, r_norm, math::clamp(axisym, 0.0f, 1.0f));
}

static void cpu_mg_build_levels(const int2 base_size,
                                const std::vector<float> &base_obs,
                                const int bmode,
                                std::vector<CPUMGLevel> &levels,
                                const float axisymmetry = 0.0f,
                                const float axis_x = 0.5f)
{
  levels.clear();
  const bool open_x = (bmode == 0 || bmode == 2);
  const bool open_y = (bmode == 0);
  int2 cur = base_size;
  for (int l = 0; l < 12; l++) {
    CPUMGLevel lvl;
    lvl.size = cur;
    const size_t n = size_t(cur.x) * size_t(cur.y);
    lvl.p.assign(n, 0.0f);
    lvl.rhs.assign(n, 0.0f);
    lvl.res.assign(n, 0.0f);
    lvl.w.assign(n, float4(0.0f));
    if (l == 0) {
      const int fw = cur.x;
      const int fh = cur.y;
      auto idx = [fw](int x, int y) { return size_t(y) * size_t(fw) + size_t(x); };
      parallel_for(cur, [&](const int2 t) {
        const size_t c = idx(t.x, t.y);
        const float sC = math::clamp(base_obs[c], 0.0f, 1.0f);
        if (sC >= 0.98f) {
          lvl.w[c] = float4(0.0f);
          return;
        }
        const float wL = (t.x == 0) ? (open_x ? math::clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f) :
                                      cpu_obs_weight(sC, math::clamp(base_obs[idx(t.x - 1, t.y)], 0.0f, 1.0f));
        const float wR = (t.x == fw - 1) ?
                             (open_x ? math::clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f) :
                             cpu_obs_weight(sC, math::clamp(base_obs[idx(t.x + 1, t.y)], 0.0f, 1.0f));
        const float wB = (t.y == 0) ? (open_y ? math::clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f) :
                                      cpu_obs_weight(sC, math::clamp(base_obs[idx(t.x, t.y - 1)], 0.0f, 1.0f));
        const float wT = (t.y == fh - 1) ?
                             (open_y ? math::clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f) :
                             cpu_obs_weight(sC, math::clamp(base_obs[idx(t.x, t.y + 1)], 0.0f, 1.0f));
        const float inv_w = 1.0f / float(math::max(fw, 1));
        const float rL = cpu_axis_metric(float(t.x) * inv_w, axisymmetry, axis_x);
        const float rC = cpu_axis_metric((float(t.x) + 0.5f) * inv_w, axisymmetry, axis_x);
        const float rR = cpu_axis_metric(float(t.x + 1) * inv_w, axisymmetry, axis_x);
        lvl.w[c] = float4(wL * rL, wR * rR, wB * rC, wT * rC);
      });
    }
    else {
      const CPUMGLevel &fine = levels[l - 1];
      const int fw = fine.size.x;
      const int fh = fine.size.y;
      auto fidx = [fw](int x, int y) { return size_t(y) * size_t(fw) + size_t(x); };
      parallel_for(cur, [&](const int2 t) {
        const int x0 = t.x * 2;
        const int x1_raw = x0 + 1;
        const int x1 = math::min(x1_raw, math::max(fw - 1, 0));
        const int y0 = t.y * 2;
        const int y1_raw = y0 + 1;
        const int y1 = math::min(y1_raw, math::max(fh - 1, 0));
        const bool x0_ok = x0 < fw;
        const bool x1_ok = x1_raw < fw;
        const bool y0_ok = y0 < fh;
        const bool y1_ok = y1_raw < fh;
        float cL = 0.0f, cR = 0.0f, cB = 0.0f, cT = 0.0f;
        if (x0_ok) {
          if (y0_ok) { cL += fine.w[fidx(x0, y0)].x; }
          if (y1_ok) { cL += fine.w[fidx(x0, y1_raw)].x; }
        }
        if (x1 < fw) {
          if (y0_ok) { cR += fine.w[fidx(x1, y0)].y; }
          if (y1_ok) { cR += fine.w[fidx(x1, y1_raw)].y; }
        }
        if (y0_ok) {
          if (x0_ok) { cB += fine.w[fidx(x0, y0)].z; }
          if (x1_ok) { cB += fine.w[fidx(x1_raw, y0)].z; }
        }
        if (y1 < fh) {
          if (x0_ok) { cT += fine.w[fidx(x0, y1)].w; }
          if (x1_ok) { cT += fine.w[fidx(x1_raw, y1)].w; }
        }
        lvl.w[size_t(t.y) * size_t(cur.x) + size_t(t.x)] = float4(cL, cR, cB, cT) * 0.5f;
      });
    }
    levels.push_back(std::move(lvl));
    if (cur.x <= 4 || cur.y <= 4) {
      break;
    }
    cur = int2(math::max((cur.x + 1) / 2, 1), math::max((cur.y + 1) / 2, 1));
  }
}

static void cpu_mg_residual_restrict(CPUMGLevel &fine, CPUMGLevel &coarse)
{
  const int fw = fine.size.x;
  const int fh = fine.size.y;
  auto fidx = [fw](int x, int y) { return size_t(y) * size_t(fw) + size_t(x); };

  parallel_for(fine.size, [&](const int2 texel) {
    const size_t c = fidx(texel.x, texel.y);
    const float4 wt = fine.w[c];
    const float diag = wt.x + wt.y + wt.z + wt.w;
    if (diag < 1e-4f) {
      fine.res[c] = 0.0f;
      return;
    }
    float sum_p = 0.0f;
    if (texel.x > 0 && wt.x > 0.0f) {
      sum_p += wt.x * fine.p[fidx(texel.x - 1, texel.y)];
    }
    if (texel.x < fw - 1 && wt.y > 0.0f) {
      sum_p += wt.y * fine.p[fidx(texel.x + 1, texel.y)];
    }
    if (texel.y > 0 && wt.z > 0.0f) {
      sum_p += wt.z * fine.p[fidx(texel.x, texel.y - 1)];
    }
    if (texel.y < fh - 1 && wt.w > 0.0f) {
      sum_p += wt.w * fine.p[fidx(texel.x, texel.y + 1)];
    }
    fine.res[c] = fine.rhs[c] - (sum_p - diag * fine.p[c]);
  });

  parallel_for(coarse.size, [&](const int2 t) {
    static constexpr float w1d[4] = {0.25f, 0.75f, 0.75f, 0.25f};
    float s = 0.0f;
    for (int dj = 0; dj < 4; dj++) {
      const int dy = dj - 1;
      const int fy = t.y * 2 + dy;
      if (fy < 0 || fy >= fh) {
        continue;
      }
      float wy = w1d[dj];
      if (dy == 0 && t.y == 0) {
        wy = 1.0f;
      }
      else if (dy == 1 && t.y == coarse.size.y - 1) {
        wy = 1.0f;
      }
      for (int di = 0; di < 4; di++) {
        const int dx = di - 1;
        const int fx = t.x * 2 + dx;
        if (fx < 0 || fx >= fw) {
          continue;
        }
        float wx = w1d[di];
        if (dx == 0 && t.x == 0) {
          wx = 1.0f;
        }
        else if (dx == 1 && t.x == coarse.size.x - 1) {
          wx = 1.0f;
        }
        s += (wx * wy) * fine.res[fidx(fx, fy)];
      }
    }
    coarse.rhs[size_t(t.y) * size_t(coarse.size.x) + size_t(t.x)] = s;
  });
  std::fill(coarse.p.begin(), coarse.p.end(), 0.0f);
}

static void cpu_mg_prolong_add(CPUMGLevel &fine, const CPUMGLevel &coarse, const float alpha)
{
  const int fw = fine.size.x;
  const int cw = coarse.size.x;
  const int ch = coarse.size.y;
  parallel_for(fine.size, [&](const int2 t) {
    const size_t c = size_t(t.y) * size_t(fw) + size_t(t.x);
    const float4 wt = fine.w[c];
    if (wt.x + wt.y + wt.z + wt.w < 1e-4f) {
      fine.p[c] = 0.0f;
      return;
    }
    const float cx = 0.5f * float(t.x) - 0.25f;
    const float cy = 0.5f * float(t.y) - 0.25f;
    const int x0 = int(std::floor(cx));
    const int y0 = int(std::floor(cy));
    const float fx = cx - float(x0);
    const float fy = cy - float(y0);
    const int x0c = math::clamp(x0, 0, math::max(cw - 1, 0));
    const int x1c = math::clamp(x0 + 1, 0, math::max(cw - 1, 0));
    const int y0c = math::clamp(y0, 0, math::max(ch - 1, 0));
    const int y1c = math::clamp(y0 + 1, 0, math::max(ch - 1, 0));
    const float c00 = coarse.p[size_t(y0c) * size_t(cw) + size_t(x0c)];
    const float c10 = coarse.p[size_t(y0c) * size_t(cw) + size_t(x1c)];
    const float c01 = coarse.p[size_t(y1c) * size_t(cw) + size_t(x0c)];
    const float c11 = coarse.p[size_t(y1c) * size_t(cw) + size_t(x1c)];
    const float cv = math::interpolate(math::interpolate(c00, c10, fx),
                                       math::interpolate(c01, c11, fx),
                                       fy);
    fine.p[c] += alpha * cv;
  });
}

static void cpu_mg_smooth_rbgs_dir(CPUMGLevel &lvl,
                                   const int sweeps,
                                   const float omega,
                                   const bool reverse)
{
  const int w = lvl.size.x;
  const int h = lvl.size.y;
  auto idx = [w](int x, int y) { return size_t(y) * size_t(w) + size_t(x); };
  for (int s = 0; s < sweeps; s++) {
    for (int step = 0; step < 2; step++) {
      const int phase = reverse ? (1 - step) : step;
      parallel_for(lvl.size, [&](const int2 texel) {
        if (((texel.x + texel.y) & 1) != phase) {
          return;
        }
        const size_t c = idx(texel.x, texel.y);
        const float4 wt = lvl.w[c];
        const float diag = wt.x + wt.y + wt.z + wt.w;
        if (diag < 1e-4f) {
          lvl.p[c] = 0.0f;
          return;
        }
        float sum_p = 0.0f;
        if (texel.x > 0 && wt.x > 0.0f) {
          sum_p += wt.x * lvl.p[idx(texel.x - 1, texel.y)];
        }
        if (texel.x < w - 1 && wt.y > 0.0f) {
          sum_p += wt.y * lvl.p[idx(texel.x + 1, texel.y)];
        }
        if (texel.y > 0 && wt.z > 0.0f) {
          sum_p += wt.z * lvl.p[idx(texel.x, texel.y - 1)];
        }
        if (texel.y < h - 1 && wt.w > 0.0f) {
          sum_p += wt.w * lvl.p[idx(texel.x, texel.y + 1)];
        }
        const float p_jac = (sum_p - lvl.rhs[c]) / diag;
        lvl.p[c] = math::interpolate(lvl.p[c], p_jac, omega);
      });
    }
  }
}

static void cpu_mg_vcycle_spd(std::vector<CPUMGLevel> &levels, const int l)
{
  if (l >= int(levels.size()) - 1) {
    cpu_mg_smooth_rbgs_dir(levels[l], 4, 1.0f, false);
    cpu_mg_smooth_rbgs_dir(levels[l], 4, 1.0f, true);
    return;
  }
  cpu_mg_smooth_rbgs_dir(levels[l], 2, 1.0f, false);
  cpu_mg_residual_restrict(levels[l], levels[l + 1]);
  cpu_mg_vcycle_spd(levels, l + 1);
  cpu_mg_prolong_add(levels[l], levels[l + 1], 1.0f);
  cpu_mg_smooth_rbgs_dir(levels[l], 2, 1.0f, true);
}

static void cpu_mg_solve_vcycles(std::vector<CPUMGLevel> &levels,
                                 const int num_iters,
                                 const bool clear_level0 = true)
{
  /* Exact CPU parity with GPU SPD MG-PCG: solve A x = -div where A = -L is SPD. */
  CPUMGLevel &lvl0 = levels[0];
  const int w = lvl0.size.x;
  const int h = lvl0.size.y;
  const size_t n = size_t(w) * size_t(h);
  auto idx = [w](int x, int y) { return size_t(y) * size_t(w) + size_t(x); };

  std::vector<float> div_orig = lvl0.rhs;
  std::vector<float> x(n, 0.0f);
  if (!clear_level0 && lvl0.p.size() == n) {
    x = lvl0.p;
  }
  std::vector<float> r(n, 0.0f);
  std::vector<float> p_dir(n, 0.0f);
  std::vector<float> ap(n, 0.0f);

  auto apply_a = [&](const std::vector<float> &in_v, std::vector<float> &out_v) {
    parallel_for(lvl0.size, [&](const int2 texel) {
      const size_t c = idx(texel.x, texel.y);
      const float4 wt = lvl0.w[c];
      const float diag = wt.x + wt.y + wt.z + wt.w;
      if (diag < 1e-4f) {
        out_v[c] = 0.0f;
        return;
      }
      float sum_v = 0.0f;
      if (texel.x > 0 && wt.x > 0.0f) {
        sum_v += wt.x * in_v[idx(texel.x - 1, texel.y)];
      }
      if (texel.x < w - 1 && wt.y > 0.0f) {
        sum_v += wt.y * in_v[idx(texel.x + 1, texel.y)];
      }
      if (texel.y > 0 && wt.z > 0.0f) {
        sum_v += wt.z * in_v[idx(texel.x, texel.y - 1)];
      }
      if (texel.y < h - 1 && wt.w > 0.0f) {
        sum_v += wt.w * in_v[idx(texel.x, texel.y + 1)];
      }
      out_v[c] = diag * in_v[c] - sum_v;
    });
  };

  if (!clear_level0) {
    parallel_for(lvl0.size, [&](const int2 texel) {
      const size_t c = idx(texel.x, texel.y);
      const float4 wt = lvl0.w[c];
      if (wt.x + wt.y + wt.z + wt.w < 1e-4f) {
        x[c] = 0.0f;
      }
    });
    apply_a(x, ap);
    for (size_t i = 0; i < n; i++) {
      r[i] = (-div_orig[i]) - ap[i];
    }
  }
  else {
    for (size_t i = 0; i < n; i++) {
      const float4 wt = lvl0.w[i];
      r[i] = (wt.x + wt.y + wt.z + wt.w < 1e-4f) ? 0.0f : (-div_orig[i]);
    }
  }

  double rz_prev = 0.0;
  for (int it = 0; it < num_iters; it++) {
    for (size_t i = 0; i < n; i++) {
      lvl0.rhs[i] = -r[i];
      lvl0.p[i] = 0.0f;
    }
    cpu_mg_vcycle_spd(levels, 0);

    double rz_cur = 0.0;
    for (size_t i = 0; i < n; i++) {
      rz_cur += double(r[i]) * double(lvl0.p[i]);
    }
    if (rz_cur <= 1e-24) {
      break;
    }
    const float beta = (it == 0 || rz_prev <= 1e-24) ?
                           0.0f :
                           float(math::clamp(rz_cur / rz_prev, 0.0, 1e4));
    rz_prev = rz_cur;

    for (size_t i = 0; i < n; i++) {
      p_dir[i] = lvl0.p[i] + beta * p_dir[i];
    }
    apply_a(p_dir, ap);

    double pap = 0.0;
    for (size_t i = 0; i < n; i++) {
      pap += double(p_dir[i]) * double(ap[i]);
    }
    if (pap <= 1e-24) {
      break;
    }
    const float alpha = float(math::clamp(rz_cur / pap, 0.0, 1e6));
    for (size_t i = 0; i < n; i++) {
      x[i] += alpha * p_dir[i];
      r[i] -= alpha * ap[i];
    }
  }
  lvl0.p = std::move(x);
  lvl0.rhs = std::move(div_orig);
}

static inline float cpu_bilerp_scalar(const float *buf, const int2 sz, const float px, const float py)
{
  const float cx = math::clamp(px, 0.0f, float(math::max(sz.x - 1, 0)));
  const float cy = math::clamp(py, 0.0f, float(math::max(sz.y - 1, 0)));
  const int x0 = int(std::floor(cx));
  const int y0 = int(std::floor(cy));
  const int x1 = math::min(x0 + 1, math::max(sz.x - 1, 0));
  const int y1 = math::min(y0 + 1, math::max(sz.y - 1, 0));
  const float fx = cx - float(x0);
  const float fy = cy - float(y0);
  auto idx = [sz](int x, int y) { return size_t(y) * size_t(sz.x) + size_t(x); };
  return math::interpolate(
      math::interpolate(buf[idx(x0, y0)], buf[idx(x1, y0)], fx),
      math::interpolate(buf[idx(x0, y1)], buf[idx(x1, y1)], fx),
      fy);
}

static inline float cpu_bilerp_scalar_boundary(const float *buf,
                                               const int2 sz,
                                               const float px,
                                               const float py,
                                               const int bmode)
{
  if (bmode == 0) {
    if (px <= -1.0f || py <= -1.0f || px >= float(sz.x) || py >= float(sz.y)) {
      return 0.0f;
    }
    const int x0 = int(std::floor(px));
    const int y0 = int(std::floor(py));
    const int x1 = x0 + 1;
    const int y1 = y0 + 1;
    const float fx = px - float(x0);
    const float fy = py - float(y0);
    auto tap = [&](int x, int y) {
      return (x >= 0 && x < sz.x && y >= 0 && y < sz.y) ?
                 buf[size_t(y) * size_t(sz.x) + size_t(x)] :
                 0.0f;
    };
    return math::interpolate(math::interpolate(tap(x0, y0), tap(x1, y0), fx),
                             math::interpolate(tap(x0, y1), tap(x1, y1), fx),
                             fy);
  }
  if (bmode == 2) {
    if (px >= float(sz.x)) {
      return 0.0f;
    }
    const float cy = math::clamp(py, 0.0f, float(math::max(sz.y - 1, 0)));
    const float cx = math::max(px, 0.0f);
    const int x0 = int(std::floor(cx));
    const int y0 = int(std::floor(cy));
    const int x1 = x0 + 1;
    const int y1 = math::min(y0 + 1, math::max(sz.y - 1, 0));
    const float fx = cx - float(x0);
    const float fy = cy - float(y0);
    auto tap = [&](int x, int y) {
      return (x < sz.x) ? buf[size_t(y) * size_t(sz.x) + size_t(x)] : 0.0f;
    };
    return math::interpolate(math::interpolate(tap(x0, y0), tap(x1, y0), fx),
                             math::interpolate(tap(x0, y1), tap(x1, y1), fx),
                             fy);
  }
  return cpu_bilerp_scalar(buf, sz, px, py);
}

static inline float4 cpu_bilerp_color(const float4 *buf, const int2 sz, const float px, const float py)
{
  const float cx = math::clamp(px, 0.0f, float(math::max(sz.x - 1, 0)));
  const float cy = math::clamp(py, 0.0f, float(math::max(sz.y - 1, 0)));
  const int x0 = int(std::floor(cx));
  const int y0 = int(std::floor(cy));
  const int x1 = math::min(x0 + 1, math::max(sz.x - 1, 0));
  const int y1 = math::min(y0 + 1, math::max(sz.y - 1, 0));
  const float fx = cx - float(x0);
  const float fy = cy - float(y0);
  auto idx = [sz](int x, int y) { return size_t(y) * size_t(sz.x) + size_t(x); };
  return math::interpolate(
      math::interpolate(buf[idx(x0, y0)], buf[idx(x1, y0)], fx),
      math::interpolate(buf[idx(x0, y1)], buf[idx(x1, y1)], fx),
      fy);
}

static inline float4 cpu_bilerp_color_boundary(const float4 *buf,
                                               const int2 sz,
                                               const float px,
                                               const float py,
                                               const int bmode)
{
  if (bmode == 0) {
    if (px <= -1.0f || py <= -1.0f || px >= float(sz.x) || py >= float(sz.y)) {
      return float4(0.0f);
    }
    const int x0 = int(std::floor(px));
    const int y0 = int(std::floor(py));
    const int x1 = x0 + 1;
    const int y1 = y0 + 1;
    const float fx = px - float(x0);
    const float fy = py - float(y0);
    auto tap = [&](int x, int y) {
      return (x >= 0 && x < sz.x && y >= 0 && y < sz.y) ?
                 buf[size_t(y) * size_t(sz.x) + size_t(x)] :
                 float4(0.0f);
    };
    return math::interpolate(math::interpolate(tap(x0, y0), tap(x1, y0), fx),
                             math::interpolate(tap(x0, y1), tap(x1, y1), fx),
                             fy);
  }
  if (bmode == 2) {
    if (px >= float(sz.x)) {
      return float4(0.0f);
    }
    const float cy = math::clamp(py, 0.0f, float(math::max(sz.y - 1, 0)));
    const float cx = math::max(px, 0.0f);
    const int x0 = int(std::floor(cx));
    const int y0 = int(std::floor(cy));
    const int x1 = x0 + 1;
    const int y1 = math::min(y0 + 1, math::max(sz.y - 1, 0));
    const float fx = cx - float(x0);
    const float fy = cy - float(y0);
    auto tap = [&](int x, int y) {
      return (x < sz.x) ? buf[size_t(y) * size_t(sz.x) + size_t(x)] : float4(0.0f);
    };
    return math::interpolate(math::interpolate(tap(x0, y0), tap(x1, y0), fx),
                             math::interpolate(tap(x0, y1), tap(x1, y1), fx),
                             fy);
  }
  return cpu_bilerp_color(buf, sz, px, py);
}

static inline float2 cpu_sample_mac_vel(
    const float *u_buf, const int2 u_sz, const float *v_buf, const int2 v_sz, const float2 pos_cell)
{
  const float ux = cpu_bilerp_scalar(u_buf, u_sz, pos_cell.x, pos_cell.y - 0.5f);
  const float vy = cpu_bilerp_scalar(v_buf, v_sz, pos_cell.x - 0.5f, pos_cell.y);
  return float2(math::clamp(ux, -10.0f, 10.0f), math::clamp(vy, -10.0f, 10.0f));
}

static inline float2 cpu_trace_rk2_cell(const float *u_buf,
                                        const int2 u_sz,
                                        const float *v_buf,
                                        const int2 v_sz,
                                        const float2 start_cell,
                                        const float dt,
                                        const float cell_h)
{
  const float2 v0 = cpu_sample_mac_vel(u_buf, u_sz, v_buf, v_sz, start_cell);
  const float pix_dist = math::length(v0) * std::abs(dt) * cell_h;
  const int steps = math::clamp(int(std::ceil(pix_dist / 1.5f)), 1, 16);
  const float sub_dt = dt / float(steps);
  float2 cur = start_cell;
  for (int i = 0; i < steps; i++) {
    const float2 v = (i == 0) ? v0 : cpu_sample_mac_vel(u_buf, u_sz, v_buf, v_sz, cur);
    const float2 mid = cur - 0.5f * sub_dt * v * cell_h;
    const float2 vm = cpu_sample_mac_vel(u_buf, u_sz, v_buf, v_sz, mid);
    cur -= sub_dt * vm * cell_h;
  }
  return cur;
}

static inline float2 cpu_sample_mac_vel_uv(const float *u_buf,
                                           const int2 u_sz,
                                           const float *v_buf,
                                           const int2 v_sz,
                                           const float2 uv,
                                           const int2 sim_sz)
{
  const float2 pos_cell(uv.x * float(sim_sz.x), uv.y * float(sim_sz.y));
  return cpu_sample_mac_vel(u_buf, u_sz, v_buf, v_sz, pos_cell);
}

static inline float2 cpu_trace_rk2_uv(const float *u_buf,
                                      const int2 u_sz,
                                      const float *v_buf,
                                      const int2 v_sz,
                                      const float2 start_uv,
                                      const float dt,
                                      const int2 sim_sz,
                                      const int2 out_size)
{
  const float2 uv_scale(float(out_size.y) / float(math::max(out_size.x, 1)), 1.0f);
  const float2 v0 = cpu_sample_mac_vel_uv(u_buf, u_sz, v_buf, v_sz, start_uv, sim_sz);
  const float pix_dist = math::length(v0) * std::abs(dt) * float(out_size.y);
  const int steps = math::clamp(int(std::ceil(pix_dist / 1.5f)), 1, 16);
  const float sub_dt = dt / float(steps);
  float2 cur_uv = start_uv;
  for (int i = 0; i < steps; i++) {
    const float2 v = (i == 0) ? v0 : cpu_sample_mac_vel_uv(u_buf, u_sz, v_buf, v_sz, cur_uv, sim_sz);
    const float2 mid_uv = cur_uv - 0.5f * sub_dt * v * uv_scale;
    const float2 vm = cpu_sample_mac_vel_uv(u_buf, u_sz, v_buf, v_sz, mid_uv, sim_sz);
    cur_uv -= sub_dt * vm * uv_scale;
  }
  return cur_uv;
}

static bool mac_advect_face_gpu_pass(Context &context,
                                     gpu::Shader *sl_sh,
                                     gpu::Shader *mc_sh,
                                     const Result &src_face,
                                     const Result &u_tx,
                                     const Result &v_tx,
                                     const Result *obs_mask,
                                     const Result *obs_vel,
                                     const int axis,
                                     const float dt,
                                     const float damping,
                                     const bool use_maccormack,
                                     const int boundary_mode,
                                     const int2 face_size,
                                     Result &out_face)
{
  out_face.allocate_texture(Domain(face_size), true);

  auto run_sl = [&](const Result &in_f, Result &dst_f, const float step_dt, const float step_diss) {
    GPU_shader_bind(sl_sh);
    GPU_shader_uniform_1i(sl_sh, "axis", axis);
    GPU_shader_uniform_1f(sl_sh, "timestep", step_dt);
    GPU_shader_uniform_1f(sl_sh, "dissipation", step_diss);
    GPU_shader_uniform_1i(sl_sh, "boundary_mode", boundary_mode);
    in_f.bind_as_texture(sl_sh, "field_face_tx");
    u_tx.bind_as_texture(sl_sh, "u_tx");
    v_tx.bind_as_texture(sl_sh, "v_tx");
    gpu::Texture *s_obs = sim_bind_result_tex(
        context, sl_sh, "obstacle_tx", obs_mask, ResultType::Float, 1);
    gpu::Texture *s_ovel = sim_bind_result_tex(
        context, sl_sh, "obstacle_vel_tx", obs_vel, ResultType::Float2, 2);
    dst_f.bind_as_image(sl_sh, "out_face_img");
    compute_dispatch_threads_at_least(sl_sh, face_size);
    dst_f.unbind_as_image();
    in_f.unbind_as_texture();
    u_tx.unbind_as_texture();
    v_tx.unbind_as_texture();
    sim_unbind_result_tex(obs_mask, s_obs);
    sim_unbind_result_tex(obs_vel, s_ovel);
    GPU_shader_unbind();
    mg_barrier();
  };

  if (use_maccormack && mc_sh != nullptr) {
    Result phi_hat = context.create_result(ResultType::Float);
    Result phi_hat_back = context.create_result(ResultType::Float);
    phi_hat.set_reference_count(1);
    phi_hat_back.set_reference_count(1);
    phi_hat.allocate_texture(Domain(face_size), true);
    phi_hat_back.allocate_texture(Domain(face_size), true);

    run_sl(src_face, phi_hat, dt, 0.0f);
    run_sl(phi_hat, phi_hat_back, -dt, 0.0f);

    GPU_shader_bind(mc_sh);
    GPU_shader_uniform_1i(mc_sh, "axis", axis);
    GPU_shader_uniform_1f(mc_sh, "timestep", dt);
    GPU_shader_uniform_1f(mc_sh, "dissipation", damping);
    GPU_shader_uniform_1i(mc_sh, "boundary_mode", boundary_mode);
    src_face.bind_as_texture(mc_sh, "field_face_tx");
    phi_hat.bind_as_texture(mc_sh, "phi_hat_tx");
    phi_hat_back.bind_as_texture(mc_sh, "phi_hat_back_tx");
    u_tx.bind_as_texture(mc_sh, "u_tx");
    v_tx.bind_as_texture(mc_sh, "v_tx");
    gpu::Texture *s_obs = sim_bind_result_tex(
        context, mc_sh, "obstacle_tx", obs_mask, ResultType::Float, 1);
    gpu::Texture *s_ovel = sim_bind_result_tex(
        context, mc_sh, "obstacle_vel_tx", obs_vel, ResultType::Float2, 2);
    out_face.bind_as_image(mc_sh, "out_face_img");
    compute_dispatch_threads_at_least(mc_sh, face_size);
    out_face.unbind_as_image();
    src_face.unbind_as_texture();
    phi_hat.unbind_as_texture();
    phi_hat_back.unbind_as_texture();
    u_tx.unbind_as_texture();
    v_tx.unbind_as_texture();
    sim_unbind_result_tex(obs_mask, s_obs);
    sim_unbind_result_tex(obs_vel, s_ovel);
    GPU_shader_unbind();
    mg_barrier();

    phi_hat.release();
    phi_hat_back.release();
  }
  else {
    run_sl(src_face, out_face, dt, damping);
  }
  return true;
}

}  // namespace

void project_velocity_multigrid_cpu(Context &context,
                                    const Domain &domain,
                                    const Result &in_vel,
                                    const Result *extra_div,
                                    const Result *obs_mask,
                                    const Result *obs_vel,
                                    const int total_vcycles,
                                    const int boundary_mode,
                                    Result &out_vel,
                                    Result *out_pressure,
                                    Result *out_div,
                                    const float axisymmetry,
                                    const float axis_x)
{
  const int2 size = domain.data_size;
  if (size.x < 1 || size.y < 1) {
    return;
  }

  CPUResultView v_vel(context, in_vel);
  std::optional<CPUResultView> v_ovel;
  if (obs_vel) { v_ovel.emplace(context, *obs_vel); }
  std::optional<CPUResultView> v_obs;
  if (obs_mask) { v_obs.emplace(context, *obs_mask); }
  std::optional<CPUResultView> v_ext;
  if (extra_div) { v_ext.emplace(context, *extra_div); }

  const int budget = math::clamp(total_vcycles, 1, 16);
  const int outer_iters = (budget >= 2) ? 2 : 1;
  const int inner_pcg_iters = math::max(1, (budget + outer_iters - 1) / outer_iters);
  const float extra_div_scale = (extra_div != nullptr) ? (1.0f / float(math::max(size.y, 1))) : 0.0f;
  const bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  const bool open_y = (boundary_mode == 0);
  const size_t n = size_t(size.x) * size_t(size.y);
  auto idx = [size](int x, int y) { return size_t(y) * size_t(size.x) + size_t(x); };

  std::vector<float2> vel(n, float2(0.0f));
  std::vector<float2> ovel(n, float2(0.0f));
  std::vector<float> obs(n, 0.0f);
  std::vector<float> extra_arr(n, 0.0f);
  std::vector<float> p_total(n, 0.0f);

  parallel_for(size, [&](const int2 t) {
    const size_t c = idx(t.x, t.y);
    vel[c] = v_vel.get().load_pixel_extended<float2, true>(t);
    ovel[c] = v_ovel ? v_ovel->get().load_pixel_extended<float2, true>(t) : float2(0.0f);
    obs[c] = v_obs ? math::clamp(v_obs->get().load_pixel_extended<float, true>(t), 0.0f, 1.0f) :
                     0.0f;
    extra_arr[c] = v_ext ? v_ext->get().load_pixel_extended<float, true>(t) * extra_div_scale :
                           0.0f;
  });

  std::vector<CPUMGLevel> levels;
  cpu_mg_build_levels(size, obs, boundary_mode, levels, axisymmetry, axis_x);

  auto compute_rhs = [&](const float e_scale, std::vector<float> &dst_rhs) {
    parallel_for(size, [&](const int2 texel) {
      const size_t c = idx(texel.x, texel.y);
      const float sC = obs[c];
      if (sC >= 0.98f) {
        dst_rhs[c] = 0.0f;
        return;
      }
      const float2 vC = vel[c];
      const float2 ovC = ovel[c];
      float fL, wL = 0.0f;
      if (texel.x == 0) {
        if (open_x) {
          wL = math::clamp(1.0f - sC, 0.0f, 1.0f);
          fL = wL * vC.x + (1.0f - wL) * ovC.x;
        }
        else {
          fL = 0.0f;
        }
      }
      else {
        const size_t l = idx(texel.x - 1, texel.y);
        wL = cpu_obs_weight(sC, obs[l]);
        fL = wL * 0.5f * (vel[l].x + vC.x) + (1.0f - wL) * 0.5f * (ovC.x + ovel[l].x);
      }

      float fR, wR = 0.0f;
      if (texel.x == size.x - 1) {
        if (open_x) {
          wR = math::clamp(1.0f - sC, 0.0f, 1.0f);
          fR = wR * vC.x + (1.0f - wR) * ovC.x;
        }
        else {
          fR = 0.0f;
        }
      }
      else {
        const size_t r = idx(texel.x + 1, texel.y);
        wR = cpu_obs_weight(sC, obs[r]);
        fR = wR * 0.5f * (vC.x + vel[r].x) + (1.0f - wR) * 0.5f * (ovC.x + ovel[r].x);
      }

      float fB, wB = 0.0f;
      if (texel.y == 0) {
        if (open_y) {
          wB = math::clamp(1.0f - sC, 0.0f, 1.0f);
          fB = wB * vC.y + (1.0f - wB) * ovC.y;
        }
        else {
          fB = 0.0f;
        }
      }
      else {
        const size_t b = idx(texel.x, texel.y - 1);
        wB = cpu_obs_weight(sC, obs[b]);
        fB = wB * 0.5f * (vel[b].y + vC.y) + (1.0f - wB) * 0.5f * (ovC.y + ovel[b].y);
      }

      float fT, wT = 0.0f;
      if (texel.y == size.y - 1) {
        if (open_y) {
          wT = math::clamp(1.0f - sC, 0.0f, 1.0f);
          fT = wT * vC.y + (1.0f - wT) * ovC.y;
        }
        else {
          fT = 0.0f;
        }
      }
      else {
        const size_t t = idx(texel.x, texel.y + 1);
        wT = cpu_obs_weight(sC, obs[t]);
        fT = wT * 0.5f * (vC.y + vel[t].y) + (1.0f - wT) * 0.5f * (ovC.y + ovel[t].y);
      }

      if (wL + wR + wB + wT < 1e-4f) {
        dst_rhs[c] = 0.0f;
        return;
      }
      const float inv_w = 1.0f / float(math::max(size.x, 1));
      const float rL = cpu_axis_metric(float(texel.x) * inv_w, axisymmetry, axis_x);
      const float rC = cpu_axis_metric((float(texel.x) + 0.5f) * inv_w, axisymmetry, axis_x);
      const float rR = cpu_axis_metric(float(texel.x + 1) * inv_w, axisymmetry, axis_x);
      dst_rhs[c] = (rR * fR - rL * fL) + rC * ((fT - fB) - extra_arr[c] * e_scale);
    });
  };

  for (int outer = 0; outer < outer_iters; outer++) {
    compute_rhs(1.0f, levels[0].rhs);
    cpu_mg_solve_vcycles(levels, inner_pcg_iters);
    const std::vector<float> &p0 = levels[0].p;

    parallel_for(size, [&](const int2 texel) {
      const size_t c = idx(texel.x, texel.y);
      p_total[c] += p0[c];
      const float sC = obs[c];
      const float2 ovC = ovel[c];
      if (sC >= 0.98f) {
        vel[c] = ovC;
        return;
      }
      const float pC = p0[c];
      float pL, wL, pR, wR, pB, wB, pT, wT;
      if (texel.x == 0) {
        wL = open_x ? math::clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f;
        pL = open_x ? 0.0f : pC;
      }
      else {
        const size_t l = idx(texel.x - 1, texel.y);
        wL = cpu_obs_weight(sC, obs[l]);
        pL = (wL > 0.0f) ? p0[l] : pC;
      }
      if (texel.x == size.x - 1) {
        wR = open_x ? math::clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f;
        pR = open_x ? 0.0f : pC;
      }
      else {
        const size_t r = idx(texel.x + 1, texel.y);
        wR = cpu_obs_weight(sC, obs[r]);
        pR = (wR > 0.0f) ? p0[r] : pC;
      }
      if (texel.y == 0) {
        wB = open_y ? math::clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f;
        pB = open_y ? 0.0f : pC;
      }
      else {
        const size_t b = idx(texel.x, texel.y - 1);
        wB = cpu_obs_weight(sC, obs[b]);
        pB = (wB > 0.0f) ? p0[b] : pC;
      }
      if (texel.y == size.y - 1) {
        wT = open_y ? math::clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f;
        pT = open_y ? 0.0f : pC;
      }
      else {
        const size_t t = idx(texel.x, texel.y + 1);
        wT = cpu_obs_weight(sC, obs[t]);
        pT = (wT > 0.0f) ? p0[t] : pC;
      }

      const float wx = wL + wR;
      const float wy = wB + wT;
      const float gx = (wx > 1e-4f) ? ((wR * (pR - pC) + wL * (pC - pL)) / math::max(wx, 1.0f)) :
                                      0.0f;
      const float gy = (wy > 1e-4f) ? ((wT * (pT - pC) + wB * (pC - pB)) / math::max(wy, 1.0f)) :
                                      0.0f;
      vel[c] -= float2(gx, gy);
      if (wx <= 1e-4f) {
        vel[c].x = ovC.x;
      }
      if (wy <= 1e-4f) {
        vel[c].y = ovC.y;
      }
      if (!open_x) {
        if (texel.x == 0 && vel[c].x < 0.0f) {
          vel[c].x = 0.0f;
        }
        if (texel.x == size.x - 1 && vel[c].x > 0.0f) {
          vel[c].x = 0.0f;
        }
      }
      if (!open_y) {
        if (texel.y == 0 && vel[c].y < 0.0f) {
          vel[c].y = 0.0f;
        }
        if (texel.y == size.y - 1 && vel[c].y > 0.0f) {
          vel[c].y = 0.0f;
        }
      }
    });
  }

  out_vel.allocate_texture(domain, false, ResultStorageType::CPUImage);
  parallel_for(size, [&](const int2 t) { out_vel.store_pixel(t, vel[idx(t.x, t.y)]); });
  if (out_pressure != nullptr) {
    out_pressure->allocate_texture(domain, false, ResultStorageType::CPUImage);
    parallel_for(size, [&](const int2 t) { out_pressure->store_pixel(t, p_total[idx(t.x, t.y)]); });
  }
  if (out_div != nullptr) {
    compute_rhs(0.0f, levels[0].rhs);
    out_div->allocate_texture(domain, false, ResultStorageType::CPUImage);
    parallel_for(size, [&](const int2 t) { out_div->store_pixel(t, levels[0].rhs[idx(t.x, t.y)]); });
  }
}

bool mac_from_collocated_gpu(Context &context,
                             const Domain &domain,
                             const Result &v_new,
                             const Result *base_u,
                             const Result *base_v,
                             const Result *v_ref,
                             const int boundary_mode,
                             Result &out_u,
                             Result &out_v)
{
  if (!context.use_gpu() || domain.data_size.x < 1 || domain.data_size.y < 1 ||
      GPU_shader_create_info_get("compositor_mac_from_collocated") == nullptr)
  {
    return false;
  }
  gpu::Shader *sh = context.get_shader("compositor_mac_from_collocated");
  if (!sh) {
    return false;
  }

  const int2 u_sz(domain.data_size.x + 1, domain.data_size.y);
  const int2 v_sz(domain.data_size.x, domain.data_size.y + 1);
  const bool add_mode = (base_u != nullptr && base_v != nullptr && v_ref != nullptr &&
                         base_u->is_allocated() && base_v->is_allocated() &&
                         base_u->domain().data_size == u_sz &&
                         base_v->domain().data_size == v_sz &&
                         (v_ref->is_allocated() || v_ref->is_single_value()));

  const Result *vref_src = (v_ref != nullptr &&
                            (v_ref->is_allocated() || v_ref->is_single_value())) ?
                               v_ref :
                               nullptr;

  out_u.allocate_texture(Domain(u_sz), true);
  out_v.allocate_texture(Domain(v_sz), true);

  auto dispatch_axis = [&](const int axis, const Result *base_face, Result &dst_face, const int2 sz) {
    GPU_shader_bind(sh);
    GPU_shader_uniform_1i(sh, "axis", axis);
    GPU_shader_uniform_1i(sh, "add_mode", add_mode ? 1 : 0);
    GPU_shader_uniform_1i(sh, "boundary_mode", boundary_mode);
    gpu::Texture *s_b = sim_bind_result_tex(
        context, sh, "base_face_tx", base_face, ResultType::Float, 0);
    gpu::Texture *s_n = sim_bind_result_tex(
        context, sh, "v_new_tx", &v_new, ResultType::Float2, 1);
    gpu::Texture *s_r = sim_bind_result_tex(
        context, sh, "v_ref_tx", vref_src, ResultType::Float2, 2);
    dst_face.bind_as_image(sh, "out_face_img");
    compute_dispatch_threads_at_least(sh, sz);
    dst_face.unbind_as_image();
    sim_unbind_result_tex(base_face, s_b);
    sim_unbind_result_tex(&v_new, s_n);
    sim_unbind_result_tex(vref_src, s_r);
    GPU_shader_unbind();
    mg_barrier();
  };

  dispatch_axis(0, add_mode ? base_u : nullptr, out_u, u_sz);
  dispatch_axis(1, add_mode ? base_v : nullptr, out_v, v_sz);
  return true;
}

bool mac_to_collocated_gpu(Context &context,
                           const Domain &domain,
                           const Result &in_u,
                           const Result &in_v,
                           Result &out_vel)
{
  if (!context.use_gpu() || domain.data_size.x < 1 || domain.data_size.y < 1 ||
      GPU_shader_create_info_get("compositor_mac_to_collocated") == nullptr)
  {
    return false;
  }
  gpu::Shader *sh = context.get_shader("compositor_mac_to_collocated");
  if (!sh) {
    return false;
  }
  out_vel.allocate_texture(domain, true);
  GPU_shader_bind(sh);
  in_u.bind_as_texture(sh, "u_tx");
  in_v.bind_as_texture(sh, "v_tx");
  out_vel.bind_as_image(sh, "velocity_img");
  compute_dispatch_threads_at_least(sh, domain.data_size);
  out_vel.unbind_as_image();
  in_u.unbind_as_texture();
  in_v.unbind_as_texture();
  GPU_shader_unbind();
  mg_barrier();
  return true;
}

bool project_velocity_mac_gpu(Context &context,
                              const Domain &domain,
                              const Result &in_u,
                              const Result &in_v,
                              const Result *extra_div,
                              const Result *obs_mask,
                              const Result *obs_vel,
                              const int total_vcycles,
                              const int boundary_mode,
                              Result &out_u,
                              Result &out_v,
                              const float axisymmetry,
                              const float axis_x,
                              const Result *warm_p,
                              Result *out_p,
                              const uint64_t mg_cache_key,
                              const bool reuse_weights)
{
  if (!context.use_gpu() || domain.data_size.x < 1 || domain.data_size.y < 1 ||
      GPU_shader_create_info_get("compositor_mac_div") == nullptr ||
      GPU_shader_create_info_get("compositor_mac_grad") == nullptr ||
      GPU_shader_create_info_get("compositor_mg_init_weights") == nullptr ||
      GPU_shader_create_info_get("compositor_mg_coarsen_weights") == nullptr ||
      GPU_shader_create_info_get("compositor_non_divergent_jacobi") == nullptr ||
      GPU_shader_create_info_get("compositor_non_divergent_residual") == nullptr ||
      GPU_shader_create_info_get("compositor_non_divergent_restrict") == nullptr ||
      GPU_shader_create_info_get("compositor_non_divergent_prolong") == nullptr)
  {
    return false;
  }

  gpu::Shader *div_sh = context.get_shader("compositor_mac_div");
  gpu::Shader *grd_sh = context.get_shader("compositor_mac_grad");
  gpu::Shader *init_w_sh = context.get_shader("compositor_mg_init_weights");
  gpu::Shader *coarsen_w_sh = context.get_shader("compositor_mg_coarsen_weights");
  gpu::Shader *jac_sh = context.get_shader("compositor_non_divergent_jacobi");
  gpu::Shader *res_sh = context.get_shader("compositor_non_divergent_residual");
  gpu::Shader *rst_sh = context.get_shader("compositor_non_divergent_restrict");
  gpu::Shader *prl_sh = context.get_shader("compositor_non_divergent_prolong");
  if (!div_sh || !grd_sh || !init_w_sh || !coarsen_w_sh || !jac_sh || !res_sh || !rst_sh ||
      !prl_sh)
  {
    return false;
  }

  const int budget = math::clamp(total_vcycles, 1, 16);

  const Result *div_src = (extra_div != nullptr &&
                           (extra_div->is_allocated() || extra_div->is_single_value())) ?
                              extra_div :
                              nullptr;
  const Result *obs_src = (obs_mask != nullptr &&
                           (obs_mask->is_allocated() || obs_mask->is_single_value())) ?
                              obs_mask :
                              nullptr;
  const Result *ovel_src = (obs_vel != nullptr &&
                            (obs_vel->is_allocated() || obs_vel->is_single_value())) ?
                               obs_vel :
                               nullptr;

  const float extra_div_scale = (div_src != nullptr) ?
                                    (1.0f / float(math::max(domain.data_size.y, 1))) :
                                    0.0f;

  MGPyramidGPU &pyr = mg_acquire_and_prepare_levels_gpu(context,
                                                        mg_cache_key,
                                                        domain.data_size,
                                                        obs_src,
                                                        boundary_mode,
                                                        init_w_sh,
                                                        coarsen_w_sh,
                                                        axisymmetry,
                                                        axis_x,
                                                        reuse_weights);
  Vector<MGLevelGPU> &levels = pyr.levels;

  /* Compute exact MAC divergence RHS into FP32 pcg_div. */
  GPU_shader_bind(div_sh);
  GPU_shader_uniform_1i(div_sh, "boundary_mode", boundary_mode);
  GPU_shader_uniform_1f(div_sh, "extra_div_scale", extra_div_scale);
  GPU_shader_uniform_1f(div_sh, "axisymmetry", axisymmetry);
  GPU_shader_uniform_1f(div_sh, "axis_x", axis_x);
  in_u.bind_as_texture(div_sh, "u_tx");
  in_v.bind_as_texture(div_sh, "v_tx");
  gpu::Texture *s_o0 = sim_bind_result_tex(
      context, div_sh, "obstacle_tx", obs_src, ResultType::Float, 0);
  gpu::Texture *s_ov0 = sim_bind_result_tex(
      context, div_sh, "obstacle_vel_tx", ovel_src, ResultType::Float2, 1);
  gpu::Texture *s_ed0 = sim_bind_result_tex(
      context, div_sh, "extra_div_tx", div_src, ResultType::Float, 2);
  mg_bind_img(div_sh, "div_img", pyr.pcg_div);
  compute_dispatch_threads_at_least(div_sh, levels[0].size);
  GPU_texture_image_unbind(pyr.pcg_div);
  in_u.unbind_as_texture();
  in_v.unbind_as_texture();
  sim_unbind_result_tex(obs_src, s_o0);
  sim_unbind_result_tex(ovel_src, s_ov0);
  sim_unbind_result_tex(div_src, s_ed0);
  GPU_shader_unbind();
  mg_barrier();

  /* Solve exact MAC Poisson system in FP32 via GPU-resident SPD MG-PCG with warm-start. */
  gpu::Texture *warm_tex =
      (warm_p != nullptr && warm_p->is_allocated() && !warm_p->is_single_value() &&
       warm_p->is_stored_on_gpu() && warm_p->domain().data_size == domain.data_size) ?
          warm_p->gpu_texture() :
          nullptr;
  gpu::Texture *p_sol = mg_pcg_solve_gpu(
      context, pyr, pyr.pcg_div, warm_tex, 0.8f, budget, jac_sh, res_sh, rst_sh, prl_sh);

  /* Update staggered u/v faces cleanly (avoiding double Batty weight attenuation on cut rims). */
  const int2 u_sz(domain.data_size.x + 1, domain.data_size.y);
  const int2 v_sz(domain.data_size.x, domain.data_size.y + 1);
  out_u.allocate_texture(Domain(u_sz), true);
  out_v.allocate_texture(Domain(v_sz), true);

  auto apply_grad = [&](const int axis, const Result &in_face, Result &dst_face, const int2 sz) {
    GPU_shader_bind(grd_sh);
    GPU_shader_uniform_1i(grd_sh, "axis", axis);
    GPU_shader_uniform_1i(grd_sh, "boundary_mode", boundary_mode);
    in_face.bind_as_texture(grd_sh, "face_tx");
    mg_bind_tex(grd_sh, "pressure_tx", p_sol);
    gpu::Texture *s_og = sim_bind_result_tex(
        context, grd_sh, "obstacle_tx", obs_src, ResultType::Float, 0);
    gpu::Texture *s_ovg = sim_bind_result_tex(
        context, grd_sh, "obstacle_vel_tx", ovel_src, ResultType::Float2, 1);
    dst_face.bind_as_image(grd_sh, "out_face_img");
    compute_dispatch_threads_at_least(grd_sh, sz);
    dst_face.unbind_as_image();
    in_face.unbind_as_texture();
    GPU_texture_unbind(p_sol);
    sim_unbind_result_tex(obs_src, s_og);
    sim_unbind_result_tex(ovel_src, s_ovg);
    GPU_shader_unbind();
    mg_barrier();
  };

  apply_grad(0, in_u, out_u, u_sz);
  apply_grad(1, in_v, out_v, v_sz);

  if (out_p != nullptr && GPU_shader_create_info_get("compositor_sim_resample_float") != nullptr) {
    if (gpu::Shader *copy_sh = context.get_shader("compositor_sim_resample_float")) {
      if (out_p->is_allocated()) {
        out_p->release();
      }
      out_p->allocate_texture(domain, true);
      GPU_shader_bind(copy_sh);
      GPU_shader_uniform_1f(copy_sh, "value_scale", 1.0f);
      mg_bind_tex(copy_sh, "input_tx", p_sol);
      out_p->bind_as_image(copy_sh, "output_img");
      compute_dispatch_threads_at_least(copy_sh, domain.data_size);
      out_p->unbind_as_image();
      GPU_texture_unbind(p_sol);
      GPU_shader_unbind();
      mg_barrier();
    }
  }

  return true;
}

bool apply_viscosity_mac_gpu(Context &context,
                             const Domain &domain,
                             const Result &in_u,
                             const Result &in_v,
                             const float viscosity,
                             const float dt,
                             const int boundary_mode,
                             const Result *obs_mask,
                             const Result *obs_vel,
                             Result &out_u,
                             Result &out_v)
{
  const float gamma = math::clamp(
      viscosity * dt * float(domain.data_size.y) * float(domain.data_size.y) * 2.5e-5f,
      0.0f,
      20.0f);
  if (gamma <= 1e-6f || !context.use_gpu() || domain.data_size.x < 1 || domain.data_size.y < 1 ||
      GPU_shader_create_info_get("compositor_mac_viscosity") == nullptr)
  {
    return false;
  }
  gpu::Shader *visc_sh = context.get_shader("compositor_mac_viscosity");
  if (!visc_sh) {
    return false;
  }

  const Result *obs_src = (obs_mask != nullptr &&
                           (obs_mask->is_allocated() || obs_mask->is_single_value())) ?
                              obs_mask :
                              nullptr;
  const Result *ovel_src = (obs_vel != nullptr &&
                            (obs_vel->is_allocated() || obs_vel->is_single_value())) ?
                               obs_vel :
                               nullptr;

  const int2 u_sz(domain.data_size.x + 1, domain.data_size.y);
  const int2 v_sz(domain.data_size.x, domain.data_size.y + 1);
  const int jacobi_iters = 6;

  auto diffuse_axis = [&](const int axis, const Result &orig_face, Result &dst_face, const int2 sz) {
    Result ping = context.create_result(ResultType::Float);
    Result pong = context.create_result(ResultType::Float);
    ping.set_reference_count(1);
    pong.set_reference_count(1);
    ping.allocate_texture(Domain(sz), true);
    pong.allocate_texture(Domain(sz), true);

    const Result *cur = &orig_face;
    Result *next = &ping;
    for (int it = 0; it < jacobi_iters; it++) {
      Result &target = (it == jacobi_iters - 1) ? dst_face : *next;
      if (it == jacobi_iters - 1) {
        target.allocate_texture(Domain(sz), true);
      }
      GPU_shader_bind(visc_sh);
      GPU_shader_uniform_1i(visc_sh, "axis", axis);
      GPU_shader_uniform_1i(visc_sh, "boundary_mode", boundary_mode);
      GPU_shader_uniform_1f(visc_sh, "visc_coeff", gamma);
      orig_face.bind_as_texture(visc_sh, "orig_face_tx");
      cur->bind_as_texture(visc_sh, "cur_face_tx");
      gpu::Texture *so = sim_bind_result_tex(
          context, visc_sh, "obstacle_tx", obs_src, ResultType::Float, 0);
      gpu::Texture *sov = sim_bind_result_tex(
          context, visc_sh, "obstacle_vel_tx", ovel_src, ResultType::Float2, 1);
      target.bind_as_image(visc_sh, "out_face_img");
      compute_dispatch_threads_at_least(visc_sh, sz);
      target.unbind_as_image();
      orig_face.unbind_as_texture();
      cur->unbind_as_texture();
      sim_unbind_result_tex(obs_src, so);
      sim_unbind_result_tex(ovel_src, sov);
      GPU_shader_unbind();
      mg_barrier();
      cur = &target;
      next = (cur == &ping) ? &pong : &ping;
    }
    ping.release();
    pong.release();
  };

  diffuse_axis(0, in_u, out_u, u_sz);
  diffuse_axis(1, in_v, out_v, v_sz);
  return true;
}

bool advect_field_mac_gpu(Context &context,
                          const Domain &domain,
                          const Result &in_field,
                          const Result &in_u,
                          const Result &in_v,
                          const float dt,
                          const float dissipation,
                          const bool use_maccormack,
                          Result &out_field,
                          const int boundary_mode,
                          const Result *obs_mask)
{
  const float diss = math::max(dissipation, 0.0f);
  if (in_field.is_single_value()) {
    const float decay = std::exp(-diss * std::abs(dt));
    out_field.allocate_single_value();
    switch (in_field.type()) {
      case ResultType::Float:
        out_field.set_single_value(in_field.get_single_value_default<float>() * decay);
        return true;
      case ResultType::Float2:
        out_field.set_single_value(in_field.get_single_value_default<float2>() * decay);
        return true;
      case ResultType::Color: {
        Color c = in_field.get_single_value_default<Color>();
        c.r *= decay;
        c.g *= decay;
        c.b *= decay;
        out_field.set_single_value(c);
        return true;
      }
      default:
        return false;
    }
  }

  if (!context.use_gpu() || domain.data_size.x < 1 || domain.data_size.y < 1 ||
      GPU_shader_create_info_get("compositor_mac_advect_color") == nullptr)
  {
    return false;
  }

  gpu::Shader *sl_sh = context.get_shader("compositor_mac_advect_color");
  if (!sl_sh) {
    return false;
  }

  const bool is_color = (in_field.type() == ResultType::Color);
  const bool is_float = (in_field.type() == ResultType::Float);
  const bool is_float2 = (in_field.type() == ResultType::Float2);
  if (!is_color && !is_float && !is_float2) {
    return false;
  }

  gpu::Shader *resample_sh = nullptr;
  if (is_float) {
    if (GPU_shader_create_info_get("compositor_sim_resample_float") == nullptr) {
      return false;
    }
    resample_sh = context.get_shader("compositor_sim_resample_float");
    if (!resample_sh) {
      return false;
    }
  }
  else if (is_float2) {
    if (GPU_shader_create_info_get("compositor_sim_resample_float2") == nullptr) {
      return false;
    }
    resample_sh = context.get_shader("compositor_sim_resample_float2");
    if (!resample_sh) {
      return false;
    }
  }

  gpu::Shader *mc_sh = nullptr;
  if (use_maccormack && GPU_shader_create_info_get("compositor_mac_maccormack_color") != nullptr) {
    mc_sh = context.get_shader("compositor_mac_maccormack_color");
  }

  Result tmp_rgba = context.create_result(ResultType::Color);
  tmp_rgba.set_reference_count(1);
  if (is_color) {
    out_field.allocate_texture(domain, true);
  }
  else {
    tmp_rgba.allocate_texture(domain, true);
  }
  Result &rgba_dst = is_color ? out_field : tmp_rgba;

  auto run_sl = [&](const Result &src_res, Result &dst_res, const float step_dt, const float step_diss) {
    GPU_shader_bind(sl_sh);
    GPU_shader_uniform_1f(sl_sh, "timestep", step_dt);
    GPU_shader_uniform_1f(sl_sh, "dissipation", step_diss);
    GPU_shader_uniform_1i(sl_sh, "boundary_mode", boundary_mode);
    gpu::Texture *s_src = sim_bind_result_tex(
        context, sl_sh, "field_tx", &src_res, src_res.type(), 0);
    in_u.bind_as_texture(sl_sh, "u_tx");
    in_v.bind_as_texture(sl_sh, "v_tx");
    gpu::Texture *s_obs = sim_bind_result_tex(
        context, sl_sh, "obstacle_tx", obs_mask, ResultType::Float, 1);
    dst_res.bind_as_image(sl_sh, "output_img");
    compute_dispatch_threads_at_least(sl_sh, domain.data_size);
    dst_res.unbind_as_image();
    sim_unbind_result_tex(&src_res, s_src);
    in_u.unbind_as_texture();
    in_v.unbind_as_texture();
    sim_unbind_result_tex(obs_mask, s_obs);
    GPU_shader_unbind();
    mg_barrier();
  };

  if (mc_sh != nullptr) {
    Result phi_hat = context.create_result(ResultType::Color);
    Result phi_hat_back = context.create_result(ResultType::Color);
    phi_hat.set_reference_count(1);
    phi_hat_back.set_reference_count(1);
    phi_hat.allocate_texture(domain, true);
    phi_hat_back.allocate_texture(domain, true);

    run_sl(in_field, phi_hat, dt, 0.0f);
    run_sl(phi_hat, phi_hat_back, -dt, 0.0f);

    GPU_shader_bind(mc_sh);
    GPU_shader_uniform_1f(mc_sh, "timestep", dt);
    GPU_shader_uniform_1f(mc_sh, "dissipation", diss);
    GPU_shader_uniform_1i(mc_sh, "boundary_mode", boundary_mode);
    gpu::Texture *s_field = sim_bind_result_tex(
        context, mc_sh, "field_tx", &in_field, in_field.type(), 0);
    phi_hat.bind_as_texture(mc_sh, "phi_hat_tx");
    phi_hat_back.bind_as_texture(mc_sh, "phi_hat_back_tx");
    in_u.bind_as_texture(mc_sh, "u_tx");
    in_v.bind_as_texture(mc_sh, "v_tx");
    gpu::Texture *s_obs = sim_bind_result_tex(
        context, mc_sh, "obstacle_tx", obs_mask, ResultType::Float, 1);
    rgba_dst.bind_as_image(mc_sh, "output_img");
    compute_dispatch_threads_at_least(mc_sh, domain.data_size);
    rgba_dst.unbind_as_image();
    sim_unbind_result_tex(&in_field, s_field);
    phi_hat.unbind_as_texture();
    phi_hat_back.unbind_as_texture();
    in_u.unbind_as_texture();
    in_v.unbind_as_texture();
    sim_unbind_result_tex(obs_mask, s_obs);
    GPU_shader_unbind();
    mg_barrier();

    phi_hat.release();
    phi_hat_back.release();
  }
  else {
    run_sl(in_field, rgba_dst, dt, diss);
  }

  if (is_float) {
    out_field.allocate_texture(domain, true);
    GPU_shader_bind(resample_sh);
    GPU_shader_uniform_1f(resample_sh, "value_scale", 1.0f);
    tmp_rgba.bind_as_texture(resample_sh, "input_tx");
    out_field.bind_as_image(resample_sh, "output_img");
    compute_dispatch_threads_at_least(resample_sh, domain.data_size);
    out_field.unbind_as_image();
    tmp_rgba.unbind_as_texture();
    GPU_shader_unbind();
    mg_barrier();
    tmp_rgba.release();
  }
  else if (is_float2) {
    out_field.allocate_texture(domain, true);
    GPU_shader_bind(resample_sh);
    GPU_shader_uniform_2f(resample_sh, "value_scale", 1.0f, 1.0f);
    tmp_rgba.bind_as_texture(resample_sh, "input_tx");
    out_field.bind_as_image(resample_sh, "output_img");
    compute_dispatch_threads_at_least(resample_sh, domain.data_size);
    out_field.unbind_as_image();
    tmp_rgba.unbind_as_texture();
    GPU_shader_unbind();
    mg_barrier();
    tmp_rgba.release();
  }

  return true;
}

bool advect_velocity_mac_gpu(Context &context,
                             const Domain &domain,
                             const Result &in_u,
                             const Result &in_v,
                             const float dt,
                             const float damping,
                             const bool use_maccormack,
                             const int boundary_mode,
                             Result &out_u,
                             Result &out_v,
                             const Result *obs_mask,
                             const Result *obs_vel,
                             const Result *advect_u,
                             const Result *advect_v)
{
  if (!context.use_gpu() || domain.data_size.x < 1 || domain.data_size.y < 1 ||
      GPU_shader_create_info_get("compositor_mac_advect_face") == nullptr)
  {
    return false;
  }
  gpu::Shader *sl_sh = context.get_shader("compositor_mac_advect_face");
  if (!sl_sh) {
    return false;
  }
  gpu::Shader *mc_sh = nullptr;
  if (use_maccormack && GPU_shader_create_info_get("compositor_mac_maccormack_face") != nullptr) {
    mc_sh = context.get_shader("compositor_mac_maccormack_face");
  }

  const Result &vel_u = (advect_u != nullptr) ? *advect_u : in_u;
  const Result &vel_v = (advect_v != nullptr) ? *advect_v : in_v;
  const float damp = math::max(damping, 0.0f);
  const int2 u_sz(domain.data_size.x + 1, domain.data_size.y);
  const int2 v_sz(domain.data_size.x, domain.data_size.y + 1);
  if (!mac_advect_face_gpu_pass(context,
                                sl_sh,
                                mc_sh,
                                in_u,
                                vel_u,
                                vel_v,
                                obs_mask,
                                obs_vel,
                                0,
                                dt,
                                damp,
                                use_maccormack,
                                boundary_mode,
                                u_sz,
                                out_u))
  {
    return false;
  }
  if (!mac_advect_face_gpu_pass(context,
                                sl_sh,
                                mc_sh,
                                in_v,
                                vel_u,
                                vel_v,
                                obs_mask,
                                obs_vel,
                                1,
                                dt,
                                damp,
                                use_maccormack,
                                boundary_mode,
                                v_sz,
                                out_v))
  {
    return false;
  }
  return true;
}

bool reflect_velocity_mac_gpu(Context &context,
                              const Domain &domain,
                              const Result &mid_u,
                              const Result &mid_v,
                              const Result &half_u,
                              const Result &half_v,
                              const int boundary_mode,
                              const Result *obs_mask,
                              Result &out_u,
                              Result &out_v)
{
  if (!context.use_gpu() || domain.data_size.x < 1 || domain.data_size.y < 1 ||
      GPU_shader_create_info_get("compositor_mac_reflect") == nullptr)
  {
    return false;
  }
  gpu::Shader *sh = context.get_shader("compositor_mac_reflect");
  if (!sh) {
    return false;
  }

  auto run_axis = [&](const int axis,
                      const Result &m_f,
                      const Result &h_f,
                      const int2 f_sz,
                      Result &dst_f) {
    dst_f.allocate_texture(Domain(f_sz), true);
    GPU_shader_bind(sh);
    GPU_shader_uniform_1i(sh, "axis", axis);
    GPU_shader_uniform_1i(sh, "boundary_mode", boundary_mode);
    m_f.bind_as_texture(sh, "mid_face_tx");
    h_f.bind_as_texture(sh, "half_face_tx");
    gpu::Texture *s_obs = sim_bind_result_tex(
        context, sh, "obstacle_tx", obs_mask, ResultType::Float, 1);
    dst_f.bind_as_image(sh, "out_face_img");
    compute_dispatch_threads_at_least(sh, f_sz);
    dst_f.unbind_as_image();
    m_f.unbind_as_texture();
    h_f.unbind_as_texture();
    sim_unbind_result_tex(obs_mask, s_obs);
    GPU_shader_unbind();
    mg_barrier();
  };

  const int2 u_sz(domain.data_size.x + 1, domain.data_size.y);
  const int2 v_sz(domain.data_size.x, domain.data_size.y + 1);
  run_axis(0, mid_u, half_u, u_sz, out_u);
  run_axis(1, mid_v, half_v, v_sz, out_v);
  return true;
}

bool apply_vorticity_mac_gpu(Context &context,
                             const Domain &domain,
                             const Result &in_u,
                             const Result &in_v,
                             const float vorticity,
                             const float dt,
                             const int boundary_mode,
                             const Result *obs_mask,
                             Result &out_u,
                             Result &out_v)
{
  if (vorticity <= 1e-5f || dt <= 0.0f || !context.use_gpu() || domain.data_size.x < 3 ||
      domain.data_size.y < 3 || GPU_shader_create_info_get("compositor_mac_curl") == nullptr ||
      GPU_shader_create_info_get("compositor_mac_vorticity") == nullptr)
  {
    return false;
  }

  gpu::Shader *curl_sh = context.get_shader("compositor_mac_curl");
  gpu::Shader *vort_sh = context.get_shader("compositor_mac_vorticity");
  if (!curl_sh || !vort_sh) {
    return false;
  }

  const Result *obs_src = (obs_mask != nullptr &&
                           (obs_mask->is_allocated() || obs_mask->is_single_value())) ?
                              obs_mask :
                              nullptr;

  Result curl_res = context.create_result(ResultType::Float);
  curl_res.set_reference_count(1);
  curl_res.allocate_texture(domain, true);

  GPU_shader_bind(curl_sh);
  in_u.bind_as_texture(curl_sh, "u_tx");
  in_v.bind_as_texture(curl_sh, "v_tx");
  gpu::Texture *s_oc = sim_bind_result_tex(
      context, curl_sh, "obstacle_tx", obs_src, ResultType::Float, 0);
  curl_res.bind_as_image(curl_sh, "curl_img");
  compute_dispatch_threads_at_least(curl_sh, domain.data_size);
  curl_res.unbind_as_image();
  in_u.unbind_as_texture();
  in_v.unbind_as_texture();
  sim_unbind_result_tex(obs_src, s_oc);
  GPU_shader_unbind();
  mg_barrier();

  const int2 u_sz(domain.data_size.x + 1, domain.data_size.y);
  const int2 v_sz(domain.data_size.x, domain.data_size.y + 1);
  out_u.allocate_texture(Domain(u_sz), true);
  out_v.allocate_texture(Domain(v_sz), true);

  auto apply_axis = [&](const int axis, const Result &in_face, Result &dst_face, const int2 sz) {
    GPU_shader_bind(vort_sh);
    GPU_shader_uniform_1i(vort_sh, "axis", axis);
    GPU_shader_uniform_1i(vort_sh, "boundary_mode", boundary_mode);
    GPU_shader_uniform_1f(vort_sh, "curl_strength", vorticity * 2.0f);
    GPU_shader_uniform_1f(vort_sh, "timestep", dt);
    in_face.bind_as_texture(vort_sh, "face_tx");
    curl_res.bind_as_texture(vort_sh, "curl_tx");
    gpu::Texture *s_ov = sim_bind_result_tex(
        context, vort_sh, "obstacle_tx", obs_src, ResultType::Float, 0);
    dst_face.bind_as_image(vort_sh, "out_face_img");
    compute_dispatch_threads_at_least(vort_sh, sz);
    dst_face.unbind_as_image();
    in_face.unbind_as_texture();
    curl_res.unbind_as_texture();
    sim_unbind_result_tex(obs_src, s_ov);
    GPU_shader_unbind();
    mg_barrier();
  };

  apply_axis(0, in_u, out_u, u_sz);
  apply_axis(1, in_v, out_v, v_sz);

  curl_res.release();
  return true;
}

bool resample_field_gpu(Context &context,
                        const Domain &dst_domain,
                        const Result &in_field,
                        Result &out_field,
                        const float scale)
{
  if (dst_domain.data_size.x < 1 || dst_domain.data_size.y < 1) {
    return false;
  }
  if (in_field.is_single_value()) {
    out_field.allocate_single_value();
    switch (in_field.type()) {
      case ResultType::Float:
        out_field.set_single_value(in_field.get_single_value_default<float>() * scale);
        return true;
      case ResultType::Float2:
        out_field.set_single_value(in_field.get_single_value_default<float2>() * scale);
        return true;
      case ResultType::Color: {
        Color c = in_field.get_single_value_default<Color>();
        c.r *= scale;
        c.g *= scale;
        c.b *= scale;
        out_field.set_single_value(c);
        return true;
      }
      default:
        return false;
    }
  }
  if (!context.use_gpu() || !in_field.is_allocated()) {
    return false;
  }
  Result uploaded(context, in_field.type(), in_field.precision());
  uploaded.set_reference_count(1);
  const Result *src_ptr = &in_field;
  if (!in_field.is_stored_on_gpu()) {
    if (in_field.cpu_data().data() == nullptr) {
      return false;
    }
    uploaded = in_field.upload_to_gpu(true);
    if (!uploaded.is_allocated() || !uploaded.is_stored_on_gpu()) {
      return false;
    }
    src_ptr = &uploaded;
  }
  BLI_SCOPED_DEFER([&]() {
    if (uploaded.is_allocated()) {
      uploaded.release();
    }
  });
  if (src_ptr->domain().data_size == dst_domain.data_size && math::abs(scale - 1.0f) < 1e-6f) {
    out_field.share_data(*src_ptr);
    return true;
  }
  if (src_ptr->type() == ResultType::Float) {
    if (GPU_shader_create_info_get("compositor_sim_resample_float") == nullptr) {
      return false;
    }
    gpu::Shader *sh = context.get_shader("compositor_sim_resample_float");
    if (!sh) {
      return false;
    }
    out_field.allocate_texture(dst_domain, true);
    GPU_shader_bind(sh);
    GPU_shader_uniform_1f(sh, "value_scale", scale);
    src_ptr->bind_as_texture(sh, "input_tx");
    out_field.bind_as_image(sh, "output_img");
    compute_dispatch_threads_at_least(sh, dst_domain.data_size);
    out_field.unbind_as_image();
    src_ptr->unbind_as_texture();
    GPU_shader_unbind();
    mg_barrier();
    return true;
  }
  if (src_ptr->type() == ResultType::Float2) {
    if (GPU_shader_create_info_get("compositor_sim_resample_float2") == nullptr) {
      return false;
    }
    gpu::Shader *sh = context.get_shader("compositor_sim_resample_float2");
    if (!sh) {
      return false;
    }
    out_field.allocate_texture(dst_domain, true);
    GPU_shader_bind(sh);
    GPU_shader_uniform_2f(sh, "value_scale", scale, scale);
    src_ptr->bind_as_texture(sh, "input_tx");
    out_field.bind_as_image(sh, "output_img");
    compute_dispatch_threads_at_least(sh, dst_domain.data_size);
    out_field.unbind_as_image();
    src_ptr->unbind_as_texture();
    GPU_shader_unbind();
    mg_barrier();
    return true;
  }
  return false;
}

void mac_from_collocated_cpu(Context &context,
                             const Domain &domain,
                             const Result &v_new,
                             const Result *base_u,
                             const Result *base_v,
                             const Result *v_ref,
                             const int boundary_mode,
                             Result &out_u,
                             Result &out_v)
{
  const int w = domain.data_size.x;
  const int h = domain.data_size.y;
  if (w < 1 || h < 1) {
    return;
  }
  const int2 u_sz(w + 1, h);
  const int2 v_sz(w, h + 1);
  const bool add_mode = (base_u != nullptr && base_v != nullptr && v_ref != nullptr &&
                         base_u->is_allocated() && base_v->is_allocated() &&
                         base_u->domain().data_size == u_sz &&
                         base_v->domain().data_size == v_sz &&
                         (v_ref->is_allocated() || v_ref->is_single_value()));
  const bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  const bool open_y = (boundary_mode == 0);

  CPUResultView vv_new(context, v_new);
  std::optional<CPUResultView> v_bu, v_bv, v_vr;
  if (add_mode) {
    v_bu.emplace(context, *base_u);
    v_bv.emplace(context, *base_v);
    v_vr.emplace(context, *v_ref);
  }

  out_u.allocate_texture(Domain(u_sz), false, ResultStorageType::CPUImage);
  out_v.allocate_texture(Domain(v_sz), false, ResultStorageType::CPUImage);

  parallel_for(u_sz, [&](const int2 t) {
    if (!open_x && (t.x == 0 || t.x == w)) {
      out_u.store_pixel(t, 0.0f);
      return;
    }
    const int i0 = math::clamp(t.x - 1, 0, w - 1);
    const int i1 = math::clamp(t.x, 0, w - 1);
    const float u_new = 0.5f * (vv_new.get().load_pixel_extended<float2, true>(int2(i0, t.y)).x +
                                vv_new.get().load_pixel_extended<float2, true>(int2(i1, t.y)).x);
    if (add_mode) {
      const float u_ref = 0.5f * (v_vr->get().load_pixel_extended<float2, true>(int2(i0, t.y)).x +
                                  v_vr->get().load_pixel_extended<float2, true>(int2(i1, t.y)).x);
      out_u.store_pixel(t, v_bu->get().load_pixel_extended<float, true>(t) + (u_new - u_ref));
    }
    else {
      out_u.store_pixel(t, u_new);
    }
  });

  parallel_for(v_sz, [&](const int2 t) {
    if (!open_y && (t.y == 0 || t.y == h)) {
      out_v.store_pixel(t, 0.0f);
      return;
    }
    const int j0 = math::clamp(t.y - 1, 0, h - 1);
    const int j1 = math::clamp(t.y, 0, h - 1);
    const float v_n = 0.5f * (vv_new.get().load_pixel_extended<float2, true>(int2(t.x, j0)).y +
                              vv_new.get().load_pixel_extended<float2, true>(int2(t.x, j1)).y);
    if (add_mode) {
      const float v_r = 0.5f * (v_vr->get().load_pixel_extended<float2, true>(int2(t.x, j0)).y +
                                v_vr->get().load_pixel_extended<float2, true>(int2(t.x, j1)).y);
      out_v.store_pixel(t, v_bv->get().load_pixel_extended<float, true>(t) + (v_n - v_r));
    }
    else {
      out_v.store_pixel(t, v_n);
    }
  });
}

void mac_to_collocated_cpu(Context &context,
                           const Domain &domain,
                           const Result &in_u,
                           const Result &in_v,
                           Result &out_vel)
{
  const int2 size = domain.data_size;
  if (size.x < 1 || size.y < 1) {
    return;
  }
  CPUResultView vu(context, in_u);
  CPUResultView vv(context, in_v);
  out_vel.allocate_texture(domain, false, ResultStorageType::CPUImage);
  parallel_for(size, [&](const int2 t) {
    const float uL = vu.get().load_pixel_extended<float, true>(t);
    const float uR = vu.get().load_pixel_extended<float, true>(int2(t.x + 1, t.y));
    const float vB = vv.get().load_pixel_extended<float, true>(t);
    const float vT = vv.get().load_pixel_extended<float, true>(int2(t.x, t.y + 1));
    out_vel.store_pixel(t, float2(0.5f * (uL + uR), 0.5f * (vB + vT)));
  });
}

void project_velocity_mac_cpu(Context &context,
                              const Domain &domain,
                              const Result &in_u,
                              const Result &in_v,
                              const Result *extra_div,
                              const Result *obs_mask,
                              const Result *obs_vel,
                              const int total_vcycles,
                              const int boundary_mode,
                              Result &out_u,
                              Result &out_v,
                              const float axisymmetry,
                              const float axis_x,
                              const Result *warm_p,
                              Result *out_p)
{
  const int w = domain.data_size.x;
  const int h = domain.data_size.y;
  if (w < 1 || h < 1) {
    return;
  }
  CPUResultView vu(context, in_u);
  CPUResultView vv(context, in_v);
  std::optional<CPUResultView> v_ovel, v_obs, v_ext;
  if (obs_vel) { v_ovel.emplace(context, *obs_vel); }
  if (obs_mask) { v_obs.emplace(context, *obs_mask); }
  if (extra_div) { v_ext.emplace(context, *extra_div); }

  const int budget = math::clamp(total_vcycles, 1, 8);
  const float extra_div_scale = (extra_div != nullptr) ? (1.0f / float(math::max(h, 1))) : 0.0f;
  const bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  const bool open_y = (boundary_mode == 0);
  const size_t n = size_t(w) * size_t(h);
  auto idx = [w](int x, int y) { return size_t(y) * size_t(w) + size_t(x); };

  std::vector<float2> ovel(n, float2(0.0f));
  std::vector<float> obs(n, 0.0f);
  std::vector<float> extra_arr(n, 0.0f);

  parallel_for(domain.data_size, [&](const int2 t) {
    const size_t c = idx(t.x, t.y);
    ovel[c] = v_ovel ? v_ovel->get().load_pixel_extended<float2, true>(t) : float2(0.0f);
    obs[c] = v_obs ? math::clamp(v_obs->get().load_pixel_extended<float, true>(t), 0.0f, 1.0f) :
                     0.0f;
    extra_arr[c] = v_ext ? v_ext->get().load_pixel_extended<float, true>(t) * extra_div_scale :
                           0.0f;
  });

  std::vector<CPUMGLevel> levels;
  cpu_mg_build_levels(domain.data_size, obs, boundary_mode, levels, axisymmetry, axis_x);

  parallel_for(domain.data_size, [&](const int2 t) {
    const size_t c = idx(t.x, t.y);
    const float sC = obs[c];
    if (sC >= 0.98f) {
      levels[0].rhs[c] = 0.0f;
      return;
    }
    const float2 ovC = ovel[c];
    float fL, wL = 0.0f;
    if (t.x == 0) {
      if (open_x) {
        wL = math::clamp(1.0f - sC, 0.0f, 1.0f);
        fL = wL * vu.get().load_pixel_extended<float, true>(int2(0, t.y)) + (1.0f - wL) * ovC.x;
      }
      else {
        fL = 0.0f;
      }
    }
    else {
      const size_t l = idx(t.x - 1, t.y);
      wL = cpu_obs_weight(sC, obs[l]);
      fL = wL * vu.get().load_pixel_extended<float, true>(int2(t.x, t.y)) +
           (1.0f - wL) * 0.5f * (ovC.x + ovel[l].x);
    }

    float fR, wR = 0.0f;
    if (t.x == w - 1) {
      if (open_x) {
        wR = math::clamp(1.0f - sC, 0.0f, 1.0f);
        fR = wR * vu.get().load_pixel_extended<float, true>(int2(w, t.y)) + (1.0f - wR) * ovC.x;
      }
      else {
        fR = 0.0f;
      }
    }
    else {
      const size_t r = idx(t.x + 1, t.y);
      wR = cpu_obs_weight(sC, obs[r]);
      fR = wR * vu.get().load_pixel_extended<float, true>(int2(t.x + 1, t.y)) +
           (1.0f - wR) * 0.5f * (ovC.x + ovel[r].x);
    }

    float fB, wB = 0.0f;
    if (t.y == 0) {
      if (open_y) {
        wB = math::clamp(1.0f - sC, 0.0f, 1.0f);
        fB = wB * vv.get().load_pixel_extended<float, true>(int2(t.x, 0)) + (1.0f - wB) * ovC.y;
      }
      else {
        fB = 0.0f;
      }
    }
    else {
      const size_t b = idx(t.x, t.y - 1);
      wB = cpu_obs_weight(sC, obs[b]);
      fB = wB * vv.get().load_pixel_extended<float, true>(int2(t.x, t.y)) +
           (1.0f - wB) * 0.5f * (ovC.y + ovel[b].y);
    }

    float fT, wT = 0.0f;
    if (t.y == h - 1) {
      if (open_y) {
        wT = math::clamp(1.0f - sC, 0.0f, 1.0f);
        fT = wT * vv.get().load_pixel_extended<float, true>(int2(t.x, h)) + (1.0f - wT) * ovC.y;
      }
      else {
        fT = 0.0f;
      }
    }
    else {
      const size_t top = idx(t.x, t.y + 1);
      wT = cpu_obs_weight(sC, obs[top]);
      fT = wT * vv.get().load_pixel_extended<float, true>(int2(t.x, t.y + 1)) +
           (1.0f - wT) * 0.5f * (ovC.y + ovel[top].y);
    }

    if (wL + wR + wB + wT < 1e-4f) {
      levels[0].rhs[c] = 0.0f;
      return;
    }
    const float inv_w = 1.0f / float(math::max(w, 1));
    const float rL = cpu_axis_metric(float(t.x) * inv_w, axisymmetry, axis_x);
    const float rC = cpu_axis_metric((float(t.x) + 0.5f) * inv_w, axisymmetry, axis_x);
    const float rR = cpu_axis_metric(float(t.x + 1) * inv_w, axisymmetry, axis_x);
    levels[0].rhs[c] = (rR * fR - rL * fL) + rC * ((fT - fB) - extra_arr[c]);
  });

  bool has_warm_p = false;
  if (warm_p != nullptr && warm_p->is_allocated() && !warm_p->is_single_value() &&
      warm_p->domain().data_size == domain.data_size)
  {
    CPUResultView vp(context, *warm_p);
    parallel_for(domain.data_size, [&](const int2 t) {
      levels[0].p[idx(t.x, t.y)] = 0.8f * vp.get().load_pixel_extended<float, true>(t);
    });
    has_warm_p = true;
  }

  cpu_mg_solve_vcycles(levels, budget, !has_warm_p);
  const std::vector<float> &p0 = levels[0].p;

  const int2 u_sz(w + 1, h);
  const int2 v_sz(w, h + 1);
  out_u.allocate_texture(Domain(u_sz), false, ResultStorageType::CPUImage);
  out_v.allocate_texture(Domain(v_sz), false, ResultStorageType::CPUImage);

  parallel_for(u_sz, [&](const int2 t) {
    if (!open_x && (t.x == 0 || t.x == w)) {
      out_u.store_pixel(t, 0.0f);
      return;
    }
    const float u_in = vu.get().load_pixel_extended<float, true>(t);
    float wt = 0.0f, ov = 0.0f, pdiff = 0.0f;
    if (t.x == 0) {
      const size_t cr = idx(0, t.y);
      const float sR = obs[cr];
      wt = (sR >= 0.98f) ? 0.0f : math::clamp(1.0f - sR, 0.0f, 1.0f);
      ov = ovel[cr].x;
      pdiff = p0[cr];
    }
    else if (t.x == w) {
      const size_t cl = idx(w - 1, t.y);
      const float sL = obs[cl];
      wt = (sL >= 0.98f) ? 0.0f : math::clamp(1.0f - sL, 0.0f, 1.0f);
      ov = ovel[cl].x;
      pdiff = -p0[cl];
    }
    else {
      const size_t cl = idx(t.x - 1, t.y);
      const size_t cr = idx(t.x, t.y);
      wt = (obs[cl] >= 0.98f || obs[cr] >= 0.98f) ?
               0.0f :
               math::clamp(1.0f - math::max(obs[cl], obs[cr]), 0.0f, 1.0f);
      ov = 0.5f * (ovel[cl].x + ovel[cr].x);
      pdiff = p0[cr] - p0[cl];
    }
    const float face_u = (wt > 1e-4f) ? (u_in - pdiff) : ov;
    out_u.store_pixel(t, face_u);
  });

  parallel_for(v_sz, [&](const int2 t) {
    if (!open_y && (t.y == 0 || t.y == h)) {
      out_v.store_pixel(t, 0.0f);
      return;
    }
    const float v_in = vv.get().load_pixel_extended<float, true>(t);
    float wt = 0.0f, ov = 0.0f, pdiff = 0.0f;
    if (t.y == 0) {
      const size_t ct = idx(t.x, 0);
      const float sT = obs[ct];
      wt = (sT >= 0.98f) ? 0.0f : math::clamp(1.0f - sT, 0.0f, 1.0f);
      ov = ovel[ct].y;
      pdiff = p0[ct];
    }
    else if (t.y == h) {
      const size_t cb = idx(t.x, h - 1);
      const float sB = obs[cb];
      wt = (sB >= 0.98f) ? 0.0f : math::clamp(1.0f - sB, 0.0f, 1.0f);
      ov = ovel[cb].y;
      pdiff = -p0[cb];
    }
    else {
      const size_t cb = idx(t.x, t.y - 1);
      const size_t ct = idx(t.x, t.y);
      wt = (obs[cb] >= 0.98f || obs[ct] >= 0.98f) ?
               0.0f :
               math::clamp(1.0f - math::max(obs[cb], obs[ct]), 0.0f, 1.0f);
      ov = 0.5f * (ovel[cb].y + ovel[ct].y);
      pdiff = p0[ct] - p0[cb];
    }
    const float face_v = (wt > 1e-4f) ? (v_in - pdiff) : ov;
    out_v.store_pixel(t, face_v);
  });

  if (out_p != nullptr) {
    if (out_p->is_allocated()) {
      out_p->release();
    }
    out_p->allocate_texture(domain, false, ResultStorageType::CPUImage);
    parallel_for(domain.data_size, [&](const int2 t) { out_p->store_pixel(t, p0[idx(t.x, t.y)]); });
  }
}

void apply_viscosity_mac_cpu(Context &context,
                             const Domain &domain,
                             const Result &in_u,
                             const Result &in_v,
                             const float viscosity,
                             const float dt,
                             const int boundary_mode,
                             const Result *obs_mask,
                             const Result *obs_vel,
                             Result &out_u,
                             Result &out_v)
{
  const int w = domain.data_size.x;
  const int h = domain.data_size.y;
  if (w < 1 || h < 1) {
    return;
  }
  const int2 u_sz(w + 1, h);
  const int2 v_sz(w, h + 1);
  CPUResultView vu(context, in_u);
  CPUResultView vv(context, in_v);

  const float gamma = math::clamp(viscosity * dt * float(h) * float(h) * 2.5e-5f, 0.0f, 20.0f);
  if (gamma <= 1e-6f) {
    out_u.allocate_texture(Domain(u_sz), false, ResultStorageType::CPUImage);
    out_v.allocate_texture(Domain(v_sz), false, ResultStorageType::CPUImage);
    parallel_for(u_sz, [&](const int2 t) {
      out_u.store_pixel(t, vu.get().load_pixel_extended<float, true>(t));
    });
    parallel_for(v_sz, [&](const int2 t) {
      out_v.store_pixel(t, vv.get().load_pixel_extended<float, true>(t));
    });
    return;
  }

  std::optional<CPUResultView> v_obs, v_ovel;
  if (obs_mask) { v_obs.emplace(context, *obs_mask); }
  if (obs_vel) { v_ovel.emplace(context, *obs_vel); }
  const size_t nc = size_t(w) * size_t(h);
  std::vector<float> obs(nc, 0.0f);
  std::vector<float2> ovel(nc, float2(0.0f));
  parallel_for(domain.data_size, [&](const int2 t) {
    const size_t c = size_t(t.y) * size_t(w) + size_t(t.x);
    obs[c] = v_obs ? math::clamp(v_obs->get().load_pixel_extended<float, true>(t), 0.0f, 1.0f) :
                     0.0f;
    ovel[c] = v_ovel ? v_ovel->get().load_pixel_extended<float2, true>(t) : float2(0.0f);
  });

  const bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  const bool open_y = (boundary_mode == 0);
  const int jacobi_iters = 6;

  auto diffuse_axis = [&](const int axis, const CPUResultView &src_view, const int2 sz, Result &dst) {
    std::vector<float> orig(size_t(sz.x) * size_t(sz.y), 0.0f);
    parallel_for(sz, [&](const int2 t) {
      orig[size_t(t.y) * size_t(sz.x) + size_t(t.x)] = src_view.get().load_pixel_extended<float, true>(t);
    });
    std::vector<float> cur = orig;
    std::vector<float> nxt(orig.size(), 0.0f);
    auto fidx = [sz](int x, int y) {
      const int cx = math::clamp(x, 0, sz.x - 1);
      const int cy = math::clamp(y, 0, sz.y - 1);
      return size_t(cy) * size_t(sz.x) + size_t(cx);
    };
    for (int it = 0; it < jacobi_iters; it++) {
      parallel_for(sz, [&](const int2 t) {
        const size_t fi = size_t(t.y) * size_t(sz.x) + size_t(t.x);
        if (axis == 0 && !open_x && (t.x == 0 || t.x == sz.x - 1)) {
          nxt[fi] = 0.0f;
          return;
        }
        if (axis != 0 && !open_y && (t.y == 0 || t.y == sz.y - 1)) {
          nxt[fi] = 0.0f;
          return;
        }
        float s_here = 0.0f, ov_here = 0.0f;
        if (axis == 0) {
          const int j = math::clamp(t.y, 0, h - 1);
          const int i0 = math::clamp(t.x - 1, 0, w - 1);
          const int i1 = math::clamp(t.x, 0, w - 1);
          const size_t c0 = size_t(j) * size_t(w) + size_t(i0);
          const size_t c1 = size_t(j) * size_t(w) + size_t(i1);
          s_here = math::max(obs[c0], obs[c1]);
          ov_here = 0.5f * (ovel[c0].x + ovel[c1].x);
        }
        else {
          const int i = math::clamp(t.x, 0, w - 1);
          const int j0 = math::clamp(t.y - 1, 0, h - 1);
          const int j1 = math::clamp(t.y, 0, h - 1);
          const size_t c0 = size_t(j0) * size_t(w) + size_t(i);
          const size_t c1 = size_t(j1) * size_t(w) + size_t(i);
          s_here = math::max(obs[c0], obs[c1]);
          ov_here = 0.5f * (ovel[c0].y + ovel[c1].y);
        }
        if (s_here >= 0.98f) {
          nxt[fi] = ov_here;
          return;
        }
        const float sum_n = cur[fidx(t.x - 1, t.y)] + cur[fidx(t.x + 1, t.y)] +
                            cur[fidx(t.x, t.y - 1)] + cur[fidx(t.x, t.y + 1)];
        nxt[fi] = (orig[fi] + gamma * sum_n) / (1.0f + 4.0f * gamma);
      });
      cur.swap(nxt);
    }
    dst.allocate_texture(Domain(sz), false, ResultStorageType::CPUImage);
    parallel_for(sz, [&](const int2 t) {
      dst.store_pixel(t, cur[size_t(t.y) * size_t(sz.x) + size_t(t.x)]);
    });
  };

  diffuse_axis(0, vu, u_sz, out_u);
  diffuse_axis(1, vv, v_sz, out_v);
}

void advect_field_mac_cpu(Context &context,
                          const Domain &domain,
                          const Result &in_field,
                          const Result &in_u,
                          const Result &in_v,
                          const float dt,
                          const float dissipation,
                          const bool use_maccormack,
                          Result &out_field,
                          const int boundary_mode)
{
  const float diss = math::max(dissipation, 0.0f);
  if (in_field.is_single_value()) {
    const float decay = std::exp(-diss * std::abs(dt));
    out_field.allocate_single_value();
    switch (in_field.type()) {
      case ResultType::Float:
        out_field.set_single_value(in_field.get_single_value_default<float>() * decay);
        return;
      case ResultType::Float2:
        out_field.set_single_value(in_field.get_single_value_default<float2>() * decay);
        return;
      case ResultType::Color: {
        Color c = in_field.get_single_value_default<Color>();
        c.r *= decay;
        c.g *= decay;
        c.b *= decay;
        out_field.set_single_value(c);
        return;
      }
      default:
        return;
    }
  }

  const int2 size = domain.data_size;
  if (size.x < 1 || size.y < 1) {
    return;
  }
  CPUResultView v_field(context, in_field);
  CPUResultView vu(context, in_u);
  CPUResultView vv(context, in_v);
  const int2 u_sz = vu.get().domain().data_size;
  const int2 v_sz = vv.get().domain().data_size;
  const int2 sim_sz(math::max(u_sz.x - 1, 1), math::max(u_sz.y, 1));
  const size_t n = size_t(size.x) * size_t(size.y);

  std::vector<float> u_buf(size_t(u_sz.x) * size_t(u_sz.y), 0.0f);
  std::vector<float> v_buf(size_t(v_sz.x) * size_t(v_sz.y), 0.0f);
  parallel_for(u_sz, [&](const int2 t) {
    u_buf[size_t(t.y) * size_t(u_sz.x) + size_t(t.x)] = vu.get().load_pixel_extended<float, true>(t);
  });
  parallel_for(v_sz, [&](const int2 t) {
    v_buf[size_t(t.y) * size_t(v_sz.x) + size_t(t.x)] = vv.get().load_pixel_extended<float, true>(t);
  });

  std::vector<float4> src_buf(n, float4(0.0f));
  parallel_for(size, [&](const int2 t) {
    const size_t c = size_t(t.y) * size_t(size.x) + size_t(t.x);
    if (in_field.type() == ResultType::Float) {
      src_buf[c] = float4(v_field.get().load_pixel_extended<float, true>(t), 0.0f, 0.0f, 1.0f);
    }
    else if (in_field.type() == ResultType::Float2) {
      const float2 fv = v_field.get().load_pixel_extended<float2, true>(t);
      src_buf[c] = float4(fv.x, fv.y, 0.0f, 1.0f);
    }
    else {
      const Color col = v_field.get().load_pixel_extended<Color, true>(t);
      src_buf[c] = float4(col.r, col.g, col.b, col.a);
    }
  });

  std::vector<float4> dst_buf(n, float4(0.0f));
  auto run_sl_buf = [&](const std::vector<float4> &src,
                        std::vector<float4> &dst,
                        const float step_dt,
                        const float step_diss) {
    const float decay = std::exp(-math::max(step_diss, 0.0f) * std::abs(step_dt));
    parallel_for(size, [&](const int2 t) {
      const float2 uv((float(t.x) + 0.5f) / float(size.x), (float(t.y) + 0.5f) / float(size.y));
      const float2 src_uv = cpu_trace_rk2_uv(
          u_buf.data(), u_sz, v_buf.data(), v_sz, uv, step_dt, sim_sz, size);
      const float2 src_cell(src_uv.x * float(size.x), src_uv.y * float(size.y));
      float4 val = cpu_bilerp_color_boundary(
          src.data(), size, src_cell.x - 0.5f, src_cell.y - 0.5f, boundary_mode);
      val.x *= decay;
      val.y *= decay;
      val.z *= decay;
      dst[size_t(t.y) * size_t(size.x) + size_t(t.x)] = val;
    });
  };

  if (use_maccormack) {
    std::vector<float4> phi_hat(n, float4(0.0f));
    std::vector<float4> phi_back(n, float4(0.0f));
    run_sl_buf(src_buf, phi_hat, dt, 0.0f);
    run_sl_buf(phi_hat, phi_back, -dt, 0.0f);
    const float decay = std::exp(-diss * std::abs(dt));
    const float2 margin(1.5f / float(math::max(size.x, 1)), 1.5f / float(math::max(size.y, 1)));
    parallel_for(size, [&](const int2 t) {
      const size_t c = size_t(t.y) * size_t(size.x) + size_t(t.x);
      const float4 ph = phi_hat[c];
      const float4 corr = ph + 0.5f * (src_buf[c] - phi_back[c]);
      const float2 uv((float(t.x) + 0.5f) / float(size.x), (float(t.y) + 0.5f) / float(size.y));
      const float2 src_uv = cpu_trace_rk2_uv(
          u_buf.data(), u_sz, v_buf.data(), v_sz, uv, dt, sim_sz, size);
      const float2 fwd_uv = cpu_trace_rk2_uv(
          u_buf.data(), u_sz, v_buf.data(), v_sz, uv, -dt, sim_sz, size);
      const float2 src_cell(src_uv.x * float(size.x), src_uv.y * float(size.y));
      const bool near_open = (boundary_mode != 1) &&
                             (src_uv.x < margin.x || src_uv.x > 1.0f - margin.x ||
                              fwd_uv.x < margin.x || fwd_uv.x > 1.0f - margin.x ||
                              (boundary_mode == 0 &&
                               (src_uv.y < margin.y || src_uv.y > 1.0f - margin.y ||
                                fwd_uv.y < margin.y || fwd_uv.y > 1.0f - margin.y)));
      float4 res;
      if (near_open || src_uv.x < 0.0f || src_uv.x > 1.0f || src_uv.y < 0.0f || src_uv.y > 1.0f ||
          fwd_uv.x < 0.0f || fwd_uv.x > 1.0f || fwd_uv.y < 0.0f || fwd_uv.y > 1.0f)
      {
        res = ph;
      }
      else {
        const float cx = math::clamp(src_cell.x - 0.5f, 0.0f, float(size.x - 1));
        const float cy = math::clamp(src_cell.y - 0.5f, 0.0f, float(size.y - 1));
        const int x0 = int(std::floor(cx));
        const int y0 = int(std::floor(cy));
        const int x1 = math::min(x0 + 1, size.x - 1);
        const int y1 = math::min(y0 + 1, size.y - 1);
        auto cidx = [size](int x, int y) { return size_t(y) * size_t(size.x) + size_t(x); };
        const float4 n00 = src_buf[cidx(x0, y0)];
        const float4 n10 = src_buf[cidx(x1, y0)];
        const float4 n01 = src_buf[cidx(x0, y1)];
        const float4 n11 = src_buf[cidx(x1, y1)];
        const float4 vmin = math::min(math::min(n00, n10), math::min(n01, n11));
        const float4 vmax = math::max(math::max(n00, n10), math::max(n01, n11));
        res = math::clamp(corr, vmin, vmax);
      }
      res.x *= decay;
      res.y *= decay;
      res.z *= decay;
      dst_buf[c] = res;
    });
  }
  else {
    run_sl_buf(src_buf, dst_buf, dt, diss);
  }

  out_field.allocate_texture(domain, false, ResultStorageType::CPUImage);
  parallel_for(size, [&](const int2 t) {
    const float4 v = dst_buf[size_t(t.y) * size_t(size.x) + size_t(t.x)];
    if (in_field.type() == ResultType::Float) {
      out_field.store_pixel(t, v.x);
    }
    else if (in_field.type() == ResultType::Float2) {
      out_field.store_pixel(t, float2(v.x, v.y));
    }
    else {
      out_field.store_pixel(t, Color(v.x, v.y, v.z, v.w));
    }
  });
}

void advect_velocity_mac_cpu(Context &context,
                             const Domain &domain,
                             const Result &in_u,
                             const Result &in_v,
                             const float dt,
                             const float damping,
                             const bool use_maccormack,
                             const int boundary_mode,
                             Result &out_u,
                             Result &out_v)
{
  const int w = domain.data_size.x;
  const int h = domain.data_size.y;
  if (w < 1 || h < 1) {
    return;
  }
  const int2 u_sz(w + 1, h);
  const int2 v_sz(w, h + 1);
  const bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  const bool open_y = (boundary_mode == 0);
  const float damp = math::max(damping, 0.0f);

  CPUResultView vu(context, in_u);
  CPUResultView vv(context, in_v);

  std::vector<float> u_buf(size_t(u_sz.x) * size_t(u_sz.y), 0.0f);
  std::vector<float> v_buf(size_t(v_sz.x) * size_t(v_sz.y), 0.0f);
  parallel_for(u_sz, [&](const int2 t) {
    u_buf[size_t(t.y) * size_t(u_sz.x) + size_t(t.x)] = vu.get().load_pixel_extended<float, true>(t);
  });
  parallel_for(v_sz, [&](const int2 t) {
    v_buf[size_t(t.y) * size_t(v_sz.x) + size_t(t.x)] = vv.get().load_pixel_extended<float, true>(t);
  });

  auto advect_axis = [&](const std::vector<float> &src,
                         const int2 f_sz,
                         const int axis,
                         Result &dst_res) {
    auto run_sl = [&](const std::vector<float> &f_src,
                      std::vector<float> &f_dst,
                      const float step_dt,
                      const float step_diss) {
      const float decay = std::exp(-math::max(step_diss, 0.0f) * std::abs(step_dt));
      parallel_for(f_sz, [&](const int2 t) {
        const size_t c = size_t(t.y) * size_t(f_sz.x) + size_t(t.x);
        if ((axis == 0 && !open_x && (t.x == 0 || t.x == f_sz.x - 1)) ||
            (axis != 0 && !open_y && (t.y == 0 || t.y == f_sz.y - 1)))
        {
          f_dst[c] = 0.0f;
          return;
        }
        const float2 start_cell = (axis == 0) ? float2(float(t.x), float(t.y) + 0.5f) :
                                                float2(float(t.x) + 0.5f, float(t.y));
        const float2 src_cell = cpu_trace_rk2_cell(
            u_buf.data(), u_sz, v_buf.data(), v_sz, start_cell, step_dt, float(h));
        const float2 fpos = (axis == 0) ? float2(src_cell.x, src_cell.y - 0.5f) :
                                          float2(src_cell.x - 0.5f, src_cell.y);
        f_dst[c] = cpu_bilerp_scalar_boundary(f_src.data(), f_sz, fpos.x, fpos.y, boundary_mode) *
                   decay;
      });
    };

    const size_t nf = size_t(f_sz.x) * size_t(f_sz.y);
    std::vector<float> final_buf(nf, 0.0f);
    if (use_maccormack) {
      std::vector<float> phi_hat(nf, 0.0f);
      std::vector<float> phi_back(nf, 0.0f);
      run_sl(src, phi_hat, dt, 0.0f);
      run_sl(phi_hat, phi_back, -dt, 0.0f);
      const float decay = std::exp(-damp * std::abs(dt));
      parallel_for(f_sz, [&](const int2 t) {
        const size_t c = size_t(t.y) * size_t(f_sz.x) + size_t(t.x);
        if ((axis == 0 && !open_x && (t.x == 0 || t.x == f_sz.x - 1)) ||
            (axis != 0 && !open_y && (t.y == 0 || t.y == f_sz.y - 1)))
        {
          final_buf[c] = 0.0f;
          return;
        }
        const float ph = phi_hat[c];
        const float corr = ph + 0.5f * (src[c] - phi_back[c]);
        const float2 start_cell = (axis == 0) ? float2(float(t.x), float(t.y) + 0.5f) :
                                                float2(float(t.x) + 0.5f, float(t.y));
        const float2 src_cell = cpu_trace_rk2_cell(
            u_buf.data(), u_sz, v_buf.data(), v_sz, start_cell, dt, float(h));
        const float2 fwd_cell = cpu_trace_rk2_cell(
            u_buf.data(), u_sz, v_buf.data(), v_sz, start_cell, -dt, float(h));
        const float2 fpos = (axis == 0) ? float2(src_cell.x, src_cell.y - 0.5f) :
                                          float2(src_cell.x - 0.5f, src_cell.y);
        const float2 fwd_fpos = (axis == 0) ? float2(fwd_cell.x, fwd_cell.y - 0.5f) :
                                              float2(fwd_cell.x - 0.5f, fwd_cell.y);
        auto is_open_or_oob = [&](const float2 p) {
          const bool open_b = (boundary_mode != 1) &&
                              (p.x < 1.5f || p.x > float(f_sz.x) - 2.5f ||
                               (boundary_mode == 0 &&
                                (p.y < 1.5f || p.y > float(f_sz.y) - 2.5f)));
          return open_b || p.x < 0.0f || p.x > float(f_sz.x - 1) || p.y < 0.0f ||
                 p.y > float(f_sz.y - 1);
        };
        float val;
        if (is_open_or_oob(fpos) || is_open_or_oob(fwd_fpos)) {
          val = ph;
        }
        else {
          const int x0 = int(std::floor(fpos.x));
          const int y0 = int(std::floor(fpos.y));
          const int x1 = math::min(x0 + 1, f_sz.x - 1);
          const int y1 = math::min(y0 + 1, f_sz.y - 1);
          auto fidx = [f_sz](int x, int y) { return size_t(y) * size_t(f_sz.x) + size_t(x); };
          const float n00 = src[fidx(x0, y0)];
          const float n10 = src[fidx(x1, y0)];
          const float n01 = src[fidx(x0, y1)];
          const float n11 = src[fidx(x1, y1)];
          const float vmin = math::min(math::min(n00, n10), math::min(n01, n11));
          const float vmax = math::max(math::max(n00, n10), math::max(n01, n11));
          val = math::clamp(corr, vmin, vmax);
        }
        final_buf[c] = val * decay;
      });
    }
    else {
      run_sl(src, final_buf, dt, damp);
    }

    dst_res.allocate_texture(Domain(f_sz), false, ResultStorageType::CPUImage);
    parallel_for(f_sz, [&](const int2 t) {
      dst_res.store_pixel(t, final_buf[size_t(t.y) * size_t(f_sz.x) + size_t(t.x)]);
    });
  };

  advect_axis(u_buf, u_sz, 0, out_u);
  advect_axis(v_buf, v_sz, 1, out_v);
}

void apply_vorticity_mac_cpu(Context &context,
                             const Domain &domain,
                             const Result &in_u,
                             const Result &in_v,
                             const float vorticity,
                             const float dt,
                             const int boundary_mode,
                             const Result *obs_mask,
                             Result &out_u,
                             Result &out_v)
{
  const int w = domain.data_size.x;
  const int h = domain.data_size.y;
  const int2 u_sz(w + 1, h);
  const int2 v_sz(w, h + 1);
  CPUResultView vu(context, in_u);
  CPUResultView vv(context, in_v);
  std::optional<CPUResultView> v_obs;
  if (obs_mask) { v_obs.emplace(context, *obs_mask); }

  out_u.allocate_texture(Domain(u_sz), false, ResultStorageType::CPUImage);
  out_v.allocate_texture(Domain(v_sz), false, ResultStorageType::CPUImage);
  if (vorticity <= 1e-5f || dt <= 0.0f || w < 3 || h < 3) {
    parallel_for(u_sz, [&](const int2 t) { out_u.store_pixel(t, vu.get().load_pixel_extended<float, true>(t)); });
    parallel_for(v_sz, [&](const int2 t) { out_v.store_pixel(t, vv.get().load_pixel_extended<float, true>(t)); });
    return;
  }

  auto smoothstep_f = [](const float e0, const float e1, const float x) {
    const float t = math::clamp((x - e0) / math::max(e1 - e0, 1e-6f), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
  };
  const size_t n = size_t(w) * size_t(h);
  std::vector<float> obs(n, 0.0f);
  std::vector<float> curl(n, 0.0f);
  auto idx = [w](int x, int y) { return size_t(y) * size_t(w) + size_t(x); };

  parallel_for(domain.data_size, [&](const int2 t) {
    const float sC = v_obs ? math::clamp(v_obs->get().load_pixel_extended<float, true>(t), 0.0f, 1.0f) :
                             0.0f;
    obs[idx(t.x, t.y)] = sC;
    const int xl = math::max(t.x - 1, 0);
    const int xr = math::min(t.x + 1, w - 1);
    const int yb = math::max(t.y - 1, 0);
    const int yt = math::min(t.y + 1, h - 1);
    const float vL = 0.5f * (vv.get().load_pixel_extended<float, true>(int2(xl, t.y)) +
                             vv.get().load_pixel_extended<float, true>(int2(xl, t.y + 1)));
    const float vR = 0.5f * (vv.get().load_pixel_extended<float, true>(int2(xr, t.y)) +
                             vv.get().load_pixel_extended<float, true>(int2(xr, t.y + 1)));
    const float uB = 0.5f * (vu.get().load_pixel_extended<float, true>(int2(t.x, yb)) +
                             vu.get().load_pixel_extended<float, true>(int2(t.x + 1, yb)));
    const float uT = 0.5f * (vu.get().load_pixel_extended<float, true>(int2(t.x, yt)) +
                             vu.get().load_pixel_extended<float, true>(int2(t.x + 1, yt)));
    const float mask = 1.0f - smoothstep_f(0.05f, 0.55f, sC);
    curl[idx(t.x, t.y)] = 0.5f * ((vR - vL) - (uT - uB)) * mask;
  });

  auto load_c = [&](int x, int y) {
    return curl[idx(math::clamp(x, 0, w - 1), math::clamp(y, 0, h - 1))];
  };
  auto load_ac = [&](int x, int y) { return std::abs(load_c(x, y)); };
  auto load_o = [&](int x, int y) {
    return obs[idx(math::clamp(x, 0, w - 1), math::clamp(y, 0, h - 1))];
  };

  const float curl_str = vorticity * 2.0f;
  const float h_scale = float(math::max(h, 32));
  const float eps_g = 0.25f / (h_scale * h_scale);
  const bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  const bool open_y = (boundary_mode == 0);

  parallel_for(u_sz, [&](const int2 t) {
    if (!open_x && (t.x == 0 || t.x == w)) {
      out_u.store_pixel(t, 0.0f);
      return;
    }
    const float gx = load_ac(t.x, t.y) - load_ac(t.x - 1, t.y);
    const float gy = 0.25f * ((load_ac(t.x - 1, t.y + 1) + load_ac(t.x, t.y + 1)) -
                              (load_ac(t.x - 1, t.y - 1) + load_ac(t.x, t.y - 1)));
    const float gl = math::length(float2(gx, gy));
    const float ny = (gl > 1e-7f) ? (gy / (gl + eps_g)) : 0.0f;
    const float omega_f = 0.5f * (load_c(t.x - 1, t.y) + load_c(t.x, t.y));
    float force = curl_str * ny * omega_f;
    const float s_face = math::max(load_o(t.x - 1, t.y), load_o(t.x, t.y));
    force *= (1.0f - smoothstep_f(0.15f, 0.70f, s_face));
    const float ed = float(math::min(math::min(t.x, w - t.x), math::min(t.y, h - 1 - t.y)));
    force *= smoothstep_f(0.0f, 3.0f, ed);
    out_u.store_pixel(t, math::clamp(vu.get().load_pixel_extended<float, true>(t) + force * dt, -80.0f, 80.0f));
  });

  parallel_for(v_sz, [&](const int2 t) {
    if (!open_y && (t.y == 0 || t.y == h)) {
      out_v.store_pixel(t, 0.0f);
      return;
    }
    const float gy = load_ac(t.x, t.y) - load_ac(t.x, t.y - 1);
    const float gx = 0.25f * ((load_ac(t.x + 1, t.y - 1) + load_ac(t.x + 1, t.y)) -
                              (load_ac(t.x - 1, t.y - 1) + load_ac(t.x - 1, t.y)));
    const float gl = math::length(float2(gx, gy));
    const float nx = (gl > 1e-7f) ? (gx / (gl + eps_g)) : 0.0f;
    const float omega_f = 0.5f * (load_c(t.x, t.y - 1) + load_c(t.x, t.y));
    float force = -curl_str * nx * omega_f;
    const float s_face = math::max(load_o(t.x, t.y - 1), load_o(t.x, t.y));
    force *= (1.0f - smoothstep_f(0.15f, 0.70f, s_face));
    const float ed = float(math::min(math::min(t.x, w - 1 - t.x), math::min(t.y, h - t.y)));
    force *= smoothstep_f(0.0f, 3.0f, ed);
    out_v.store_pixel(t, math::clamp(vv.get().load_pixel_extended<float, true>(t) + force * dt, -80.0f, 80.0f));
  });
}

void resample_field_cpu(Context &context,
                        const Domain &dst_domain,
                        const Result &in_field,
                        Result &out_field,
                        const float scale)
{
  const int2 dst_sz = dst_domain.data_size;
  if (dst_sz.x < 1 || dst_sz.y < 1) {
    return;
  }
  if (in_field.is_single_value()) {
    out_field.allocate_single_value();
    switch (in_field.type()) {
      case ResultType::Float:
        out_field.set_single_value(in_field.get_single_value_default<float>() * scale);
        return;
      case ResultType::Float2:
        out_field.set_single_value(in_field.get_single_value_default<float2>() * scale);
        return;
      case ResultType::Color: {
        Color c = in_field.get_single_value_default<Color>();
        c.r *= scale;
        c.g *= scale;
        c.b *= scale;
        out_field.set_single_value(c);
        return;
      }
      default:
        return;
    }
  }
  if (!in_field.is_allocated()) {
    return;
  }

  CPUResultView v_in(context, in_field);
  const Result &src = v_in.get();
  const int2 src_sz = src.domain().data_size;
  if (src_sz.x < 1 || src_sz.y < 1) {
    return;
  }

  out_field.allocate_texture(dst_domain, false, ResultStorageType::CPUImage);
  if (in_field.type() == ResultType::Float) {
    parallel_for(dst_sz, [&](const int2 t) {
      const float2 uv((float(t.x) + 0.5f) / float(dst_sz.x), (float(t.y) + 0.5f) / float(dst_sz.y));
      const float px = math::clamp(uv.x * float(src_sz.x) - 0.5f, 0.0f, float(math::max(src_sz.x - 1, 0)));
      const float py = math::clamp(uv.y * float(src_sz.y) - 0.5f, 0.0f, float(math::max(src_sz.y - 1, 0)));
      const int x0 = int(std::floor(px));
      const int y0 = int(std::floor(py));
      const int x1 = math::min(x0 + 1, src_sz.x - 1);
      const int y1 = math::min(y0 + 1, src_sz.y - 1);
      const float fx = px - float(x0);
      const float fy = py - float(y0);
      const float a = src.load_pixel_extended<float, true>(int2(x0, y0));
      const float b = src.load_pixel_extended<float, true>(int2(x1, y0));
      const float c = src.load_pixel_extended<float, true>(int2(x0, y1));
      const float d = src.load_pixel_extended<float, true>(int2(x1, y1));
      const float v = math::interpolate(math::interpolate(a, b, fx), math::interpolate(c, d, fx), fy);
      out_field.store_pixel(t, v * scale);
    });
    return;
  }
  if (in_field.type() == ResultType::Float2) {
    parallel_for(dst_sz, [&](const int2 t) {
      const float2 uv((float(t.x) + 0.5f) / float(dst_sz.x), (float(t.y) + 0.5f) / float(dst_sz.y));
      const float px = math::clamp(uv.x * float(src_sz.x) - 0.5f, 0.0f, float(math::max(src_sz.x - 1, 0)));
      const float py = math::clamp(uv.y * float(src_sz.y) - 0.5f, 0.0f, float(math::max(src_sz.y - 1, 0)));
      const int x0 = int(std::floor(px));
      const int y0 = int(std::floor(py));
      const int x1 = math::min(x0 + 1, src_sz.x - 1);
      const int y1 = math::min(y0 + 1, src_sz.y - 1);
      const float fx = px - float(x0);
      const float fy = py - float(y0);
      const float2 a = src.load_pixel_extended<float2, true>(int2(x0, y0));
      const float2 b = src.load_pixel_extended<float2, true>(int2(x1, y0));
      const float2 c = src.load_pixel_extended<float2, true>(int2(x0, y1));
      const float2 d = src.load_pixel_extended<float2, true>(int2(x1, y1));
      const float2 v = math::interpolate(math::interpolate(a, b, fx), math::interpolate(c, d, fx), fy);
      out_field.store_pixel(t, v * scale);
    });
    return;
  }
  if (in_field.type() == ResultType::Color) {
    parallel_for(dst_sz, [&](const int2 t) {
      const float2 uv((float(t.x) + 0.5f) / float(dst_sz.x), (float(t.y) + 0.5f) / float(dst_sz.y));
      const float px = math::clamp(uv.x * float(src_sz.x) - 0.5f, 0.0f, float(math::max(src_sz.x - 1, 0)));
      const float py = math::clamp(uv.y * float(src_sz.y) - 0.5f, 0.0f, float(math::max(src_sz.y - 1, 0)));
      const int x0 = int(std::floor(px));
      const int y0 = int(std::floor(py));
      const int x1 = math::min(x0 + 1, src_sz.x - 1);
      const int y1 = math::min(y0 + 1, src_sz.y - 1);
      const float fx = px - float(x0);
      const float fy = py - float(y0);
      const Color a = src.load_pixel_extended<Color, true>(int2(x0, y0));
      const Color b = src.load_pixel_extended<Color, true>(int2(x1, y0));
      const Color c = src.load_pixel_extended<Color, true>(int2(x0, y1));
      const Color d = src.load_pixel_extended<Color, true>(int2(x1, y1));
      const float4 fa(a.r, a.g, a.b, a.a);
      const float4 fb(b.r, b.g, b.b, b.a);
      const float4 fc(c.r, c.g, c.b, c.a);
      const float4 fd(d.r, d.g, d.b, d.a);
      const float4 v = math::interpolate(math::interpolate(fa, fb, fx), math::interpolate(fc, fd, fx), fy);
      out_field.store_pixel(t, Color(v.x * scale, v.y * scale, v.z * scale, v.w));
    });
  }
}

namespace {

std::optional<Result> lookup_bundle_item(Context &ctx,
                                         const Result &bundle_in,
                                         const StringRef name)
{
  if (bundle_in.type() != ResultType::Bundle || !bundle_in.is_allocated()) {
    return std::nullopt;
  }
  const BundlePtr bundle = bundle_in.get_single_value<BundlePtr>();
  if (!bundle) {
    return std::nullopt;
  }
  const std::optional<BundleKey> key = BundleKey::from_str(name);
  if (!key) {
    return std::nullopt;
  }
  const BundleItemValue *item = bundle->lookup(*key);
  if (!item) {
    return std::nullopt;
  }
  Result r = BundleItem::get_result(ctx, *item);
  if (!r.is_allocated()) {
    r.release();
    return std::nullopt;
  }
  return r;
}

inline float2 cpu_rotate_vec2(const float2 v, const float angle)
{
  const float c = std::cos(angle);
  const float s = std::sin(angle);
  return float2(v.x * c - v.y * s, v.x * s + v.y * c);
}

inline float cpu_fetch_uv_nearest_f(const Result &res, const float2 uv)
{
  const int2 sz = res.domain().data_size;
  if (sz.x < 1 || sz.y < 1) {
    return 0.0f;
  }
  const int2 q(math::clamp(int(std::floor(math::clamp(uv.x, 0.0f, 1.0f) * float(sz.x))), 0, sz.x - 1),
               math::clamp(int(std::floor(math::clamp(uv.y, 0.0f, 1.0f) * float(sz.y))), 0, sz.y - 1));
  return res.load_pixel_extended<float, true>(q);
}

inline float3 cpu_fetch_uv_nearest_f3(const Result &res, const float2 uv)
{
  const int2 sz = res.domain().data_size;
  if (sz.x < 1 || sz.y < 1) {
    return float3(0.0f);
  }
  const int2 q(math::clamp(int(std::floor(math::clamp(uv.x, 0.0f, 1.0f) * float(sz.x))), 0, sz.x - 1),
               math::clamp(int(std::floor(math::clamp(uv.y, 0.0f, 1.0f) * float(sz.y))), 0, sz.y - 1));
  return res.load_pixel_extended<float3, true>(q);
}

template<typename LoadFn>
inline float4 cpu_sample_masked_rgba(
    const int2 sz, const Result &mask_res, const float2 uv, const float4 fallback_v, LoadFn &&load_fn)
{
  if (sz.x < 1 || sz.y < 1) {
    return fallback_v;
  }
  const int2 msz = mask_res.domain().data_size;
  const float cuv_x = math::clamp(uv.x, 0.0f, 1.0f);
  const float cuv_y = math::clamp(uv.y, 0.0f, 1.0f);
  const float px = math::clamp(cuv_x * float(sz.x) - 0.5f, 0.0f, float(math::max(sz.x - 1, 0)));
  const float py = math::clamp(cuv_y * float(sz.y) - 0.5f, 0.0f, float(math::max(sz.y - 1, 0)));
  const int i0x = int(std::floor(px));
  const int i0y = int(std::floor(py));
  const int i1x = math::min(i0x + 1, math::max(sz.x - 1, 0));
  const int i1y = math::min(i0y + 1, math::max(sz.y - 1, 0));
  const float fx = px - float(i0x);
  const float fy = py - float(i0y);

  const int2 taps[4] = {int2(i0x, i0y), int2(i1x, i0y), int2(i0x, i1y), int2(i1x, i1y)};
  const float wts[4] = {(1.0f - fx) * (1.0f - fy), fx * (1.0f - fy), (1.0f - fx) * fy, fx * fy};
  float4 sum_v(0.0f);
  float sum_w = 0.0f;
  for (int k = 0; k < 4; k++) {
    const int2 t = taps[k];
    const float2 tuv((float(t.x) + 0.5f) / float(sz.x), (float(t.y) + 0.5f) / float(sz.y));
    const int2 mt(math::clamp(int(std::floor(tuv.x * float(msz.x))), 0, math::max(msz.x - 1, 0)),
                  math::clamp(int(std::floor(tuv.y * float(msz.y))), 0, math::max(msz.y - 1, 0)));
    if (mask_res.load_pixel_extended<float, true>(mt) > 0.5f) {
      sum_v += load_fn(t) * wts[k];
      sum_w += wts[k];
    }
  }
  return (sum_w > 1e-5f) ? (sum_v / sum_w) : fallback_v;
}

inline float4 cpu_read_result_rgba(const Result &res, const int2 t)
{
  switch (res.type()) {
    case ResultType::Float:
      return float4(res.load_pixel_extended<float, true>(t), 0.0f, 0.0f, 1.0f);
    case ResultType::Float2: {
      const float2 v = res.load_pixel_extended<float2, true>(t);
      return float4(v.x, v.y, 0.0f, 1.0f);
    }
    case ResultType::Color: {
      const Color c = res.load_pixel_extended<Color, true>(t);
      return float4(c.r, c.g, c.b, c.a);
    }
    default:
      return float4(0.0f);
  }
}

inline void cpu_store_result_rgba(Result &res, const int2 t, const float4 val)
{
  switch (res.type()) {
    case ResultType::Float:
      res.store_pixel(t, val.x);
      break;
    case ResultType::Float2:
      res.store_pixel(t, float2(val.x, val.y));
      break;
    case ResultType::Color:
      res.store_pixel(t, Color(val.x, val.y, val.z, val.w));
      break;
    default:
      break;
  }
}

inline void cpu_step_uv_across_seam(const AdjacencyMaps &adj,
                                    const float2 cur_uv,
                                    const float2 delta_uv,
                                    const int bmode,
                                    float2 &out_uv,
                                    float &out_rot_delta)
{
  out_uv = cur_uv;
  out_rot_delta = 0.0f;
  float2 next_uv = cur_uv + delta_uv;
  if (next_uv.x < 0.0f || next_uv.x > 1.0f || next_uv.y < 0.0f || next_uv.y > 1.0f) {
    next_uv = math::clamp(next_uv, float2(0.0f), float2(1.0f));
    if (bmode == 1) {
      out_uv = next_uv;
      return;
    }
  }
  if (cpu_fetch_uv_nearest_f(adj.mask, next_uv) > 0.5f) {
    out_uv = next_uv;
    return;
  }
  const float seam = cpu_fetch_uv_nearest_f(adj.seam_mask, next_uv);
  if (seam > 0.75f) {
    const float3 p3 = cpu_fetch_uv_nearest_f3(adj.adj_uv, next_uv);
    out_uv = math::clamp(float2(p3.x, p3.y), float2(0.0f), float2(1.0f));
    out_rot_delta = cpu_fetch_uv_nearest_f(adj.seam_angle, next_uv);
    return;
  }
  if (seam > 0.25f) {
    const float3 p3 = cpu_fetch_uv_nearest_f3(adj.adj_uv, next_uv);
    out_uv = math::clamp(float2(p3.x, p3.y), float2(0.0f), float2(1.0f));
    return;
  }
  out_uv = cur_uv;
}

inline float2 cpu_trace_adj_rk2(const AdjacencyMaps &adj,
                                const Result &vel,
                                const float2 start_uv,
                                const float dt,
                                const int2 out_size,
                                const int bmode,
                                float &total_rot)
{
  total_rot = 0.0f;
  const int2 vsz = vel.is_single_value() ? int2(1) : vel.domain().data_size;
  auto sample_vel = [&](const float2 uv) -> float2 {
    if (vel.is_single_value()) {
      return math::clamp(vel.get_single_value_default<float2>(), float2(-10.0f), float2(10.0f));
    }
    const float4 v4 = cpu_sample_masked_rgba(
        vsz, adj.mask, uv, float4(0.0f), [&](const int2 t) { return cpu_read_result_rgba(vel, t); });
    return math::clamp(float2(v4.x, v4.y), float2(-10.0f), float2(10.0f));
  };

  const float2 uv_scale(float(out_size.y) / float(math::max(out_size.x, 1)), 1.0f);
  const float2 v0 = sample_vel(start_uv);
  const float pix_dist = math::length(v0) * std::abs(dt) * float(out_size.y);
  const int steps = math::clamp(int(std::ceil(pix_dist)), 1, 24);
  const float sub_dt = dt / float(steps);
  float2 cur_uv = start_uv;

  for (int i = 0; i < steps; i++) {
    const float2 v1 = (i == 0) ? v0 : sample_vel(cur_uv);
    float2 mid_uv;
    float rot_mid = 0.0f;
    cpu_step_uv_across_seam(
        adj, cur_uv, -0.5f * sub_dt * v1 * uv_scale, bmode, mid_uv, rot_mid);
    const float2 vm_local = sample_vel(mid_uv);
    const float2 vm_in_cur = cpu_rotate_vec2(vm_local, -rot_mid);
    float2 next_uv;
    float rot_step = 0.0f;
    cpu_step_uv_across_seam(
        adj, cur_uv, -sub_dt * vm_in_cur * uv_scale, bmode, next_uv, rot_step);
    cur_uv = next_uv;
    total_rot += rot_step;
  }
  return cur_uv;
}

}  // namespace

AdjacencyMaps extract_adjacency_maps(Context &context,
                                     const Result *bundle_in,
                                     const bool upload_for_gpu)
{
  AdjacencyMaps maps(context);
  if (bundle_in == nullptr || bundle_in->type() != ResultType::Bundle ||
      !bundle_in->is_allocated())
  {
    return maps;
  }

  auto assign_map = [&](const StringRef key_str, Result &dst, const ResultType expected) -> bool {
    std::optional<Result> loaded = lookup_bundle_item(context, *bundle_in, key_str);
    if (!loaded || loaded->type() != expected || !loaded->is_allocated() ||
        loaded->is_single_value())
    {
      if (loaded) {
        loaded->release();
      }
      return false;
    }
    if (upload_for_gpu && context.use_gpu() && !loaded->is_stored_on_gpu()) {
      Result up = loaded->upload_to_gpu(false);
      dst.share_data(up);
      up.release();
    }
    else if (!upload_for_gpu && loaded->is_stored_on_gpu()) {
      Result dl = loaded->download_to_cpu();
      dst.share_data(dl);
      dl.release();
    }
    else {
      dst.share_data(*loaded);
    }
    loaded->release();
    return dst.is_allocated() && dst.domain().data_size.x >= 1 && dst.domain().data_size.y >= 1;
  };

  if (!assign_map("AdjacencyUV", maps.adj_uv, ResultType::Float3) ||
      !assign_map("Mask", maps.mask, ResultType::Float) ||
      !assign_map("SeamMask", maps.seam_mask, ResultType::Float) ||
      !assign_map("SeamAngle", maps.seam_angle, ResultType::Float))
  {
    maps.release();
    return maps;
  }

  maps.valid = true;
  return maps;
}

bool adj_advect_field_gpu(Context &context,
                          const Domain &domain,
                          const Result &in_field,
                          const Result &vel,
                          const AdjacencyMaps &adj,
                          const float dt,
                          const float dissipation,
                          const bool is_vector,
                          const bool use_maccormack,
                          const int boundary_mode,
                          Result &out_field)
{
  const float diss = math::max(dissipation, 0.0f);
  if (in_field.is_single_value()) {
    const float decay = std::exp(-diss * std::abs(dt));
    out_field.allocate_single_value();
    switch (in_field.type()) {
      case ResultType::Float:
        out_field.set_single_value(in_field.get_single_value_default<float>() * decay);
        return true;
      case ResultType::Float2:
        out_field.set_single_value(in_field.get_single_value_default<float2>() * decay);
        return true;
      case ResultType::Color: {
        Color c = in_field.get_single_value_default<Color>();
        c.r *= decay;
        c.g *= decay;
        c.b *= decay;
        out_field.set_single_value(c);
        return true;
      }
      default:
        return false;
    }
  }

  if (!adj.valid || !context.use_gpu() || domain.data_size.x < 1 || domain.data_size.y < 1 ||
      GPU_shader_create_info_get("compositor_adj_advect") == nullptr)
  {
    return false;
  }
  gpu::Shader *sl_sh = context.get_shader("compositor_adj_advect");
  if (!sl_sh) {
    return false;
  }

  const bool is_color = (in_field.type() == ResultType::Color);
  const bool is_float = (in_field.type() == ResultType::Float);
  const bool is_float2 = (in_field.type() == ResultType::Float2);
  if (!is_color && !is_float && !is_float2) {
    return false;
  }

  gpu::Shader *resample_sh = nullptr;
  if (is_float) {
    if (GPU_shader_create_info_get("compositor_sim_resample_float") == nullptr) {
      return false;
    }
    resample_sh = context.get_shader("compositor_sim_resample_float");
    if (!resample_sh) {
      return false;
    }
  }
  else if (is_float2) {
    if (GPU_shader_create_info_get("compositor_sim_resample_float2") == nullptr) {
      return false;
    }
    resample_sh = context.get_shader("compositor_sim_resample_float2");
    if (!resample_sh) {
      return false;
    }
  }

  gpu::Shader *mc_sh = nullptr;
  if (use_maccormack && GPU_shader_create_info_get("compositor_adj_maccormack") != nullptr) {
    mc_sh = context.get_shader("compositor_adj_maccormack");
  }

  Result tmp_rgba = context.create_result(ResultType::Color);
  tmp_rgba.set_reference_count(1);
  if (is_color) {
    out_field.allocate_texture(domain, false);
  }
  else {
    tmp_rgba.allocate_texture(domain, false);
  }
  Result &rgba_dst = is_color ? out_field : tmp_rgba;

  auto run_sl = [&](const Result &src, Result &dst, const float step_dt, const float step_diss) {
    GPU_shader_bind(sl_sh);
    GPU_shader_uniform_1f(sl_sh, "timestep", step_dt);
    GPU_shader_uniform_1f(sl_sh, "dissipation", step_diss);
    GPU_shader_uniform_1i(sl_sh, "is_vector", is_vector ? 1 : 0);
    GPU_shader_uniform_1i(sl_sh, "boundary_mode", boundary_mode);
    gpu::Texture *sf = src.bind_as_texture_or_single_value(sl_sh, "field_tx");
    gpu::Texture *sv = vel.bind_as_texture_or_single_value(sl_sh, "velocity_tx");
    adj.adj_uv.bind_as_texture(sl_sh, "adjacency_tx");
    adj.mask.bind_as_texture(sl_sh, "mask_tx");
    adj.seam_mask.bind_as_texture(sl_sh, "seam_mask_tx");
    adj.seam_angle.bind_as_texture(sl_sh, "seam_angle_tx");
    dst.bind_as_image(sl_sh, "output_img");
    compute_dispatch_threads_at_least(sl_sh, domain.data_size);
    dst.unbind_as_image();
    src.unbind_as_texture_or_single_value(sf);
    vel.unbind_as_texture_or_single_value(sv);
    adj.adj_uv.unbind_as_texture();
    adj.mask.unbind_as_texture();
    adj.seam_mask.unbind_as_texture();
    adj.seam_angle.unbind_as_texture();
    GPU_shader_unbind();
    mg_barrier();
  };

  if (mc_sh != nullptr) {
    Result phi_hat = context.create_result(ResultType::Color);
    Result phi_hat_back = context.create_result(ResultType::Color);
    phi_hat.set_reference_count(1);
    phi_hat_back.set_reference_count(1);
    phi_hat.allocate_texture(domain, false);
    phi_hat_back.allocate_texture(domain, false);

    run_sl(in_field, phi_hat, dt, 0.0f);
    run_sl(phi_hat, phi_hat_back, -dt, 0.0f);

    GPU_shader_bind(mc_sh);
    GPU_shader_uniform_1f(mc_sh, "timestep", dt);
    GPU_shader_uniform_1f(mc_sh, "dissipation", diss);
    GPU_shader_uniform_1i(mc_sh, "is_vector", is_vector ? 1 : 0);
    GPU_shader_uniform_1i(mc_sh, "boundary_mode", boundary_mode);
    gpu::Texture *sf = in_field.bind_as_texture_or_single_value(mc_sh, "field_tx");
    phi_hat.bind_as_texture(mc_sh, "phi_hat_tx");
    phi_hat_back.bind_as_texture(mc_sh, "phi_hat_back_tx");
    gpu::Texture *sv = vel.bind_as_texture_or_single_value(mc_sh, "velocity_tx");
    adj.adj_uv.bind_as_texture(mc_sh, "adjacency_tx");
    adj.mask.bind_as_texture(mc_sh, "mask_tx");
    adj.seam_mask.bind_as_texture(mc_sh, "seam_mask_tx");
    adj.seam_angle.bind_as_texture(mc_sh, "seam_angle_tx");
    rgba_dst.bind_as_image(mc_sh, "output_img");
    compute_dispatch_threads_at_least(mc_sh, domain.data_size);
    rgba_dst.unbind_as_image();
    in_field.unbind_as_texture_or_single_value(sf);
    phi_hat.unbind_as_texture();
    phi_hat_back.unbind_as_texture();
    vel.unbind_as_texture_or_single_value(sv);
    adj.adj_uv.unbind_as_texture();
    adj.mask.unbind_as_texture();
    adj.seam_mask.unbind_as_texture();
    adj.seam_angle.unbind_as_texture();
    GPU_shader_unbind();
    mg_barrier();

    phi_hat.release();
    phi_hat_back.release();
  }
  else {
    run_sl(in_field, rgba_dst, dt, diss);
  }

  if (is_float || is_float2) {
    out_field.allocate_texture(domain, false);
    GPU_shader_bind(resample_sh);
    if (is_float) {
      GPU_shader_uniform_1f(resample_sh, "value_scale", 1.0f);
    }
    else {
      GPU_shader_uniform_2f(resample_sh, "value_scale", 1.0f, 1.0f);
    }
    tmp_rgba.bind_as_texture(resample_sh, "input_tx");
    out_field.bind_as_image(resample_sh, "output_img");
    compute_dispatch_threads_at_least(resample_sh, domain.data_size);
    out_field.unbind_as_image();
    tmp_rgba.unbind_as_texture();
    GPU_shader_unbind();
    mg_barrier();
    tmp_rgba.release();
  }

  return true;
}

bool adj_project_velocity_gpu(Context &context,
                              const Domain &domain,
                              const Result &in_vel,
                              const Result *extra_div,
                              const Result *obs_mask,
                              const Result *obs_vel,
                              const AdjacencyMaps &adj,
                              const int total_vcycles,
                              const int boundary_mode,
                              Result &out_vel)
{
  if (!adj.valid || !context.use_gpu() || domain.data_size.x < 1 || domain.data_size.y < 1 ||
      GPU_shader_create_info_get("compositor_adj_div") == nullptr ||
      GPU_shader_create_info_get("compositor_adj_jacobi") == nullptr ||
      GPU_shader_create_info_get("compositor_adj_grad") == nullptr)
  {
    return false;
  }

  gpu::Shader *div_sh = context.get_shader("compositor_adj_div");
  gpu::Shader *jac_sh = context.get_shader("compositor_adj_jacobi");
  gpu::Shader *grd_sh = context.get_shader("compositor_adj_grad");
  if (!div_sh || !jac_sh || !grd_sh) {
    return false;
  }

  Result zero_f = context.create_result(ResultType::Float);
  zero_f.set_reference_count(1);
  zero_f.allocate_single_value();
  zero_f.set_single_value(0.0f);
  Result zero_v = context.create_result(ResultType::Float2);
  zero_v.set_reference_count(1);
  zero_v.allocate_single_value();
  zero_v.set_single_value(float2(0.0f));

  const Result &div_src = (extra_div && (extra_div->is_allocated() || extra_div->is_single_value())) ?
                              *extra_div :
                              zero_f;
  const Result &obs_src = (obs_mask && (obs_mask->is_allocated() || obs_mask->is_single_value())) ?
                              *obs_mask :
                              zero_f;
  const Result &ovel_src = (obs_vel && (obs_vel->is_allocated() || obs_vel->is_single_value())) ?
                               *obs_vel :
                               zero_v;
  const float extra_div_scale = (extra_div != nullptr) ?
                                    (1.0f / float(math::max(domain.data_size.y, 1))) :
                                    0.0f;

  Result rhs = context.create_result(ResultType::Float);
  Result p_a = context.create_result(ResultType::Float);
  Result p_b = context.create_result(ResultType::Float);
  rhs.set_reference_count(1);
  p_a.set_reference_count(1);
  p_b.set_reference_count(1);
  rhs.allocate_texture(domain, false);
  p_a.allocate_texture(domain, false);
  p_b.allocate_texture(domain, false);

  const float zf = 0.0f;
  GPU_texture_clear(p_a.gpu_texture(), GPU_DATA_FLOAT, &zf);
  GPU_texture_clear(p_b.gpu_texture(), GPU_DATA_FLOAT, &zf);
  mg_barrier();

  GPU_shader_bind(div_sh);
  GPU_shader_uniform_1i(div_sh, "boundary_mode", boundary_mode);
  GPU_shader_uniform_1f(div_sh, "extra_div_scale", extra_div_scale);
  gpu::Texture *sv = in_vel.bind_as_texture_or_single_value(div_sh, "velocity_tx");
  gpu::Texture *so = obs_src.bind_as_texture_or_single_value(div_sh, "obstacle_tx");
  gpu::Texture *sov = ovel_src.bind_as_texture_or_single_value(div_sh, "obstacle_vel_tx");
  gpu::Texture *sed = div_src.bind_as_texture_or_single_value(div_sh, "extra_div_tx");
  adj.adj_uv.bind_as_texture(div_sh, "adjacency_tx");
  adj.mask.bind_as_texture(div_sh, "mask_tx");
  adj.seam_mask.bind_as_texture(div_sh, "seam_mask_tx");
  adj.seam_angle.bind_as_texture(div_sh, "seam_angle_tx");
  rhs.bind_as_image(div_sh, "div_img");
  compute_dispatch_threads_at_least(div_sh, domain.data_size);
  rhs.unbind_as_image();
  in_vel.unbind_as_texture_or_single_value(sv);
  obs_src.unbind_as_texture_or_single_value(so);
  ovel_src.unbind_as_texture_or_single_value(sov);
  div_src.unbind_as_texture_or_single_value(sed);
  adj.adj_uv.unbind_as_texture();
  adj.mask.unbind_as_texture();
  adj.seam_mask.unbind_as_texture();
  adj.seam_angle.unbind_as_texture();
  GPU_shader_unbind();
  mg_barrier();

  const int jacobi_iters = math::clamp(total_vcycles * 5, 24, 96);
  Result *p_src = &p_a;
  Result *p_dst = &p_b;
  for (int it = 0; it < jacobi_iters; it++) {
    GPU_shader_bind(jac_sh);
    GPU_shader_uniform_1f(jac_sh, "omega", 0.85f);
    GPU_shader_uniform_1i(jac_sh, "boundary_mode", boundary_mode);
    p_src->bind_as_texture(jac_sh, "pressure_tx");
    rhs.bind_as_texture(jac_sh, "rhs_tx");
    gpu::Texture *soj = obs_src.bind_as_texture_or_single_value(jac_sh, "obstacle_tx");
    adj.adj_uv.bind_as_texture(jac_sh, "adjacency_tx");
    adj.mask.bind_as_texture(jac_sh, "mask_tx");
    adj.seam_mask.bind_as_texture(jac_sh, "seam_mask_tx");
    p_dst->bind_as_image(jac_sh, "pressure_img");
    compute_dispatch_threads_at_least(jac_sh, domain.data_size);
    p_dst->unbind_as_image();
    p_src->unbind_as_texture();
    rhs.unbind_as_texture();
    obs_src.unbind_as_texture_or_single_value(soj);
    adj.adj_uv.unbind_as_texture();
    adj.mask.unbind_as_texture();
    adj.seam_mask.unbind_as_texture();
    GPU_shader_unbind();
    mg_barrier();
    std::swap(p_src, p_dst);
  }

  out_vel.allocate_texture(domain, false);
  GPU_shader_bind(grd_sh);
  GPU_shader_uniform_1i(grd_sh, "boundary_mode", boundary_mode);
  gpu::Texture *svg = in_vel.bind_as_texture_or_single_value(grd_sh, "velocity_tx");
  p_src->bind_as_texture(grd_sh, "pressure_tx");
  gpu::Texture *sog = obs_src.bind_as_texture_or_single_value(grd_sh, "obstacle_tx");
  gpu::Texture *sovg = ovel_src.bind_as_texture_or_single_value(grd_sh, "obstacle_vel_tx");
  adj.adj_uv.bind_as_texture(grd_sh, "adjacency_tx");
  adj.mask.bind_as_texture(grd_sh, "mask_tx");
  adj.seam_mask.bind_as_texture(grd_sh, "seam_mask_tx");
  out_vel.bind_as_image(grd_sh, "velocity_img");
  compute_dispatch_threads_at_least(grd_sh, domain.data_size);
  out_vel.unbind_as_image();
  in_vel.unbind_as_texture_or_single_value(svg);
  p_src->unbind_as_texture();
  obs_src.unbind_as_texture_or_single_value(sog);
  ovel_src.unbind_as_texture_or_single_value(sovg);
  adj.adj_uv.unbind_as_texture();
  adj.mask.unbind_as_texture();
  adj.seam_mask.unbind_as_texture();
  GPU_shader_unbind();
  mg_barrier();

  rhs.release();
  p_a.release();
  p_b.release();
  zero_f.release();
  zero_v.release();
  return true;
}

bool adj_apply_vorticity_gpu(Context &context,
                             const Domain &domain,
                             const Result &in_vel,
                             const Result *obs_mask,
                             const AdjacencyMaps &adj,
                             const float vorticity,
                             const float dt,
                             Result &out_vel)
{
  if (!adj.valid || vorticity <= 1e-5f || dt <= 0.0f || !context.use_gpu() ||
      domain.data_size.x < 3 || domain.data_size.y < 3 ||
      GPU_shader_create_info_get("compositor_adj_curl") == nullptr ||
      GPU_shader_create_info_get("compositor_adj_vorticity") == nullptr)
  {
    return false;
  }

  gpu::Shader *curl_sh = context.get_shader("compositor_adj_curl");
  gpu::Shader *vort_sh = context.get_shader("compositor_adj_vorticity");
  if (!curl_sh || !vort_sh) {
    return false;
  }

  Result zero_f = context.create_result(ResultType::Float);
  zero_f.set_reference_count(1);
  zero_f.allocate_single_value();
  zero_f.set_single_value(0.0f);
  const Result &obs_src = (obs_mask && (obs_mask->is_allocated() || obs_mask->is_single_value())) ?
                              *obs_mask :
                              zero_f;

  Result curl_res = context.create_result(ResultType::Float);
  curl_res.set_reference_count(1);
  curl_res.allocate_texture(domain, true);

  GPU_shader_bind(curl_sh);
  gpu::Texture *svc = in_vel.bind_as_texture_or_single_value(curl_sh, "velocity_tx");
  gpu::Texture *soc = obs_src.bind_as_texture_or_single_value(curl_sh, "obstacle_tx");
  adj.adj_uv.bind_as_texture(curl_sh, "adjacency_tx");
  adj.mask.bind_as_texture(curl_sh, "mask_tx");
  adj.seam_mask.bind_as_texture(curl_sh, "seam_mask_tx");
  adj.seam_angle.bind_as_texture(curl_sh, "seam_angle_tx");
  curl_res.bind_as_image(curl_sh, "curl_img");
  compute_dispatch_threads_at_least(curl_sh, domain.data_size);
  curl_res.unbind_as_image();
  in_vel.unbind_as_texture_or_single_value(svc);
  obs_src.unbind_as_texture_or_single_value(soc);
  adj.adj_uv.unbind_as_texture();
  adj.mask.unbind_as_texture();
  adj.seam_mask.unbind_as_texture();
  adj.seam_angle.unbind_as_texture();
  GPU_shader_unbind();
  mg_barrier();

  out_vel.allocate_texture(domain, false);
  GPU_shader_bind(vort_sh);
  GPU_shader_uniform_1f(vort_sh, "curl_strength", vorticity * 2.5f);
  GPU_shader_uniform_1f(vort_sh, "timestep", dt);
  gpu::Texture *svv = in_vel.bind_as_texture_or_single_value(vort_sh, "velocity_tx");
  curl_res.bind_as_texture(vort_sh, "curl_tx");
  gpu::Texture *sov = obs_src.bind_as_texture_or_single_value(vort_sh, "obstacle_tx");
  adj.adj_uv.bind_as_texture(vort_sh, "adjacency_tx");
  adj.mask.bind_as_texture(vort_sh, "mask_tx");
  adj.seam_mask.bind_as_texture(vort_sh, "seam_mask_tx");
  out_vel.bind_as_image(vort_sh, "velocity_img");
  compute_dispatch_threads_at_least(vort_sh, domain.data_size);
  out_vel.unbind_as_image();
  in_vel.unbind_as_texture_or_single_value(svv);
  curl_res.unbind_as_texture();
  obs_src.unbind_as_texture_or_single_value(sov);
  adj.adj_uv.unbind_as_texture();
  adj.mask.unbind_as_texture();
  adj.seam_mask.unbind_as_texture();
  GPU_shader_unbind();
  mg_barrier();

  curl_res.release();
  zero_f.release();
  return true;
}

bool adj_apply_viscosity_gpu(Context &context,
                             const Domain &domain,
                             const Result &in_vel,
                             const Result *obs_mask,
                             const Result *obs_vel,
                             const AdjacencyMaps &adj,
                             const float viscosity,
                             const float dt,
                             Result &out_vel)
{
  const float gamma = math::clamp(
      viscosity * dt * float(domain.data_size.y) * float(domain.data_size.y) * 2.5e-5f,
      0.0f,
      20.0f);
  if (!adj.valid || gamma <= 1e-6f || !context.use_gpu() || domain.data_size.x < 1 ||
      domain.data_size.y < 1 || GPU_shader_create_info_get("compositor_adj_viscosity") == nullptr)
  {
    return false;
  }

  gpu::Shader *visc_sh = context.get_shader("compositor_adj_viscosity");
  if (!visc_sh) {
    return false;
  }

  Result zero_f = context.create_result(ResultType::Float);
  zero_f.set_reference_count(1);
  zero_f.allocate_single_value();
  zero_f.set_single_value(0.0f);
  Result zero_v = context.create_result(ResultType::Float2);
  zero_v.set_reference_count(1);
  zero_v.allocate_single_value();
  zero_v.set_single_value(float2(0.0f));
  const Result &obs_src = (obs_mask && (obs_mask->is_allocated() || obs_mask->is_single_value())) ?
                              *obs_mask :
                              zero_f;
  const Result &ovel_src = (obs_vel && (obs_vel->is_allocated() || obs_vel->is_single_value())) ?
                               *obs_vel :
                               zero_v;

  const int jacobi_iters = 10;
  Result ping = context.create_result(ResultType::Float2);
  Result pong = context.create_result(ResultType::Float2);
  ping.set_reference_count(1);
  pong.set_reference_count(1);
  ping.allocate_texture(domain, false);
  pong.allocate_texture(domain, false);

  const Result *cur = &in_vel;
  Result *next = &ping;
  for (int it = 0; it < jacobi_iters; it++) {
    Result &target = (it == jacobi_iters - 1) ? out_vel : *next;
    if (it == jacobi_iters - 1) {
      target.allocate_texture(domain, false);
    }
    GPU_shader_bind(visc_sh);
    GPU_shader_uniform_1f(visc_sh, "visc_coeff", gamma);
    gpu::Texture *s_orig = in_vel.bind_as_texture_or_single_value(visc_sh, "orig_vel_tx");
    gpu::Texture *s_cur = cur->bind_as_texture_or_single_value(visc_sh, "cur_vel_tx");
    gpu::Texture *s_o = obs_src.bind_as_texture_or_single_value(visc_sh, "obstacle_tx");
    gpu::Texture *s_ov = ovel_src.bind_as_texture_or_single_value(visc_sh, "obstacle_vel_tx");
    adj.adj_uv.bind_as_texture(visc_sh, "adjacency_tx");
    adj.mask.bind_as_texture(visc_sh, "mask_tx");
    adj.seam_mask.bind_as_texture(visc_sh, "seam_mask_tx");
    adj.seam_angle.bind_as_texture(visc_sh, "seam_angle_tx");
    target.bind_as_image(visc_sh, "velocity_img");
    compute_dispatch_threads_at_least(visc_sh, domain.data_size);
    target.unbind_as_image();
    in_vel.unbind_as_texture_or_single_value(s_orig);
    cur->unbind_as_texture_or_single_value(s_cur);
    obs_src.unbind_as_texture_or_single_value(s_o);
    ovel_src.unbind_as_texture_or_single_value(s_ov);
    adj.adj_uv.unbind_as_texture();
    adj.mask.unbind_as_texture();
    adj.seam_mask.unbind_as_texture();
    adj.seam_angle.unbind_as_texture();
    GPU_shader_unbind();
    mg_barrier();
    cur = &target;
    next = (cur == &ping) ? &pong : &ping;
  }

  ping.release();
  pong.release();
  zero_f.release();
  zero_v.release();
  return true;
}

bool adj_extrapolate_field_gpu(Context &context,
                               const Domain &domain,
                               const Result &in_field,
                               const AdjacencyMaps &adj,
                               const bool is_vector,
                               Result &out_field)
{
  if (in_field.is_single_value()) {
    out_field.allocate_single_value();
    switch (in_field.type()) {
      case ResultType::Float:
        out_field.set_single_value(in_field.get_single_value_default<float>());
        return true;
      case ResultType::Float2:
        out_field.set_single_value(in_field.get_single_value_default<float2>());
        return true;
      case ResultType::Color:
        out_field.set_single_value(in_field.get_single_value_default<Color>());
        return true;
      default:
        return false;
    }
  }

  if (!adj.valid || !context.use_gpu() || domain.data_size.x < 1 || domain.data_size.y < 1 ||
      GPU_shader_create_info_get("compositor_adj_extrapolate_sim") == nullptr)
  {
    return false;
  }
  gpu::Shader *ex_sh = context.get_shader("compositor_adj_extrapolate_sim");
  if (!ex_sh) {
    return false;
  }

  const bool is_color = (in_field.type() == ResultType::Color);
  const bool is_float = (in_field.type() == ResultType::Float);
  const bool is_float2 = (in_field.type() == ResultType::Float2);
  if (!is_color && !is_float && !is_float2) {
    return false;
  }

  gpu::Shader *resample_sh = nullptr;
  if (is_float) {
    resample_sh = context.get_shader("compositor_sim_resample_float");
    if (!resample_sh) {
      return false;
    }
  }
  else if (is_float2) {
    resample_sh = context.get_shader("compositor_sim_resample_float2");
    if (!resample_sh) {
      return false;
    }
  }

  Result tmp_rgba = context.create_result(ResultType::Color);
  tmp_rgba.set_reference_count(1);
  if (is_color) {
    out_field.allocate_texture(domain, false);
  }
  else {
    tmp_rgba.allocate_texture(domain, false);
  }
  Result &rgba_dst = is_color ? out_field : tmp_rgba;

  GPU_shader_bind(ex_sh);
  GPU_shader_uniform_1i(ex_sh, "is_vector", is_vector ? 1 : 0);
  gpu::Texture *sf = in_field.bind_as_texture_or_single_value(ex_sh, "field_tx");
  adj.adj_uv.bind_as_texture(ex_sh, "adjacency_tx");
  adj.mask.bind_as_texture(ex_sh, "mask_tx");
  adj.seam_mask.bind_as_texture(ex_sh, "seam_mask_tx");
  adj.seam_angle.bind_as_texture(ex_sh, "seam_angle_tx");
  rgba_dst.bind_as_image(ex_sh, "output_img");
  compute_dispatch_threads_at_least(ex_sh, domain.data_size);
  rgba_dst.unbind_as_image();
  in_field.unbind_as_texture_or_single_value(sf);
  adj.adj_uv.unbind_as_texture();
  adj.mask.unbind_as_texture();
  adj.seam_mask.unbind_as_texture();
  adj.seam_angle.unbind_as_texture();
  GPU_shader_unbind();
  mg_barrier();

  if (is_float || is_float2) {
    out_field.allocate_texture(domain, false);
    GPU_shader_bind(resample_sh);
    if (is_float) {
      GPU_shader_uniform_1f(resample_sh, "value_scale", 1.0f);
    }
    else {
      GPU_shader_uniform_2f(resample_sh, "value_scale", 1.0f, 1.0f);
    }
    tmp_rgba.bind_as_texture(resample_sh, "input_tx");
    out_field.bind_as_image(resample_sh, "output_img");
    compute_dispatch_threads_at_least(resample_sh, domain.data_size);
    out_field.unbind_as_image();
    tmp_rgba.unbind_as_texture();
    GPU_shader_unbind();
    mg_barrier();
    tmp_rgba.release();
  }

  return true;
}

void adj_advect_field_cpu(Context &context,
                          const Domain &domain,
                          const Result &in_field,
                          const Result &vel,
                          const AdjacencyMaps &adj,
                          const float dt,
                          const float dissipation,
                          const bool is_vector,
                          const bool use_maccormack,
                          const int boundary_mode,
                          Result &out_field)
{
  const float diss = math::max(dissipation, 0.0f);
  if (in_field.is_single_value()) {
    const float decay = std::exp(-diss * std::abs(dt));
    out_field.allocate_single_value();
    switch (in_field.type()) {
      case ResultType::Float:
        out_field.set_single_value(in_field.get_single_value_default<float>() * decay);
        return;
      case ResultType::Float2:
        out_field.set_single_value(in_field.get_single_value_default<float2>() * decay);
        return;
      case ResultType::Color: {
        Color c = in_field.get_single_value_default<Color>();
        c.r *= decay;
        c.g *= decay;
        c.b *= decay;
        out_field.set_single_value(c);
        return;
      }
      default:
        return;
    }
  }

  const int2 sz = domain.data_size;
  if (sz.x < 1 || sz.y < 1 || !adj.valid) {
    out_field.share_data(in_field);
    return;
  }

  CPUResultView vf(context, in_field);
  CPUResultView vv(context, vel);
  const size_t n = size_t(sz.x) * size_t(sz.y);
  auto idx = [sz](int x, int y) { return size_t(y) * size_t(sz.x) + size_t(x); };

  auto run_sl_buf = [&](const std::vector<float4> &src_buf,
                        std::vector<float4> &dst_buf,
                        const float step_dt,
                        const float step_diss) {
    const float decay = std::exp(-math::max(step_diss, 0.0f) * std::abs(step_dt));
    parallel_for(sz, [&](const int2 texel) {
      const size_t c = idx(texel.x, texel.y);
      const float2 uv((float(texel.x) + 0.5f) / float(sz.x), (float(texel.y) + 0.5f) / float(sz.y));
      if (cpu_fetch_uv_nearest_f(adj.mask, uv) <= 0.5f) {
        dst_buf[c] = src_buf[c];
        return;
      }
      float total_rot = 0.0f;
      const float2 src_uv = cpu_trace_adj_rk2(
          adj, vv.get(), uv, step_dt, sz, boundary_mode, total_rot);
      float4 val = cpu_sample_masked_rgba(
          sz, adj.mask, src_uv, src_buf[c], [&](const int2 t) { return src_buf[idx(t.x, t.y)]; });
      if (is_vector) {
        const float2 rv = cpu_rotate_vec2(float2(val.x, val.y), -total_rot) * decay;
        val = float4(rv.x, rv.y, val.z, val.w);
      }
      else {
        val.x *= decay;
        val.y *= decay;
        val.z *= decay;
      }
      dst_buf[c] = val;
    });
  };

  std::vector<float4> src_buf(n, float4(0.0f));
  parallel_for(sz, [&](const int2 t) {
    src_buf[idx(t.x, t.y)] = cpu_read_result_rgba(vf.get(), t);
  });

  std::vector<float4> out_buf(n, float4(0.0f));
  if (use_maccormack) {
    std::vector<float4> phi_hat(n, float4(0.0f));
    std::vector<float4> phi_back(n, float4(0.0f));
    run_sl_buf(src_buf, phi_hat, dt, 0.0f);
    run_sl_buf(phi_hat, phi_back, -dt, 0.0f);
    const float decay = std::exp(-diss * std::abs(dt));

    parallel_for(sz, [&](const int2 texel) {
      const size_t c = idx(texel.x, texel.y);
      const float2 uv((float(texel.x) + 0.5f) / float(sz.x), (float(texel.y) + 0.5f) / float(sz.y));
      float4 res;
      if (cpu_fetch_uv_nearest_f(adj.mask, uv) <= 0.5f) {
        res = phi_hat[c];
      }
      else {
        float total_rot = 0.0f;
        const float2 src_uv = cpu_trace_adj_rk2(
            adj, vv.get(), uv, dt, sz, boundary_mode, total_rot);
        if (std::abs(total_rot) > 1e-4f || cpu_fetch_uv_nearest_f(adj.mask, src_uv) <= 0.5f) {
          res = phi_hat[c];
        }
        else {
          const float4 corr = phi_hat[c] + 0.5f * (src_buf[c] - phi_back[c]);
          const float sx = math::clamp(src_uv.x * float(sz.x) - 0.5f, 0.0f, float(sz.x - 1));
          const float sy = math::clamp(src_uv.y * float(sz.y) - 0.5f, 0.0f, float(sz.y - 1));
          const int x0 = int(std::floor(sx));
          const int y0 = int(std::floor(sy));
          const int x1 = math::min(x0 + 1, sz.x - 1);
          const int y1 = math::min(y0 + 1, sz.y - 1);
          const float4 n00 = src_buf[idx(x0, y0)];
          const float4 n10 = src_buf[idx(x1, y0)];
          const float4 n01 = src_buf[idx(x0, y1)];
          const float4 n11 = src_buf[idx(x1, y1)];
          const float4 vmin = math::min(math::min(n00, n10), math::min(n01, n11));
          const float4 vmax = math::max(math::max(n00, n10), math::max(n01, n11));
          if (is_vector) {
            res = float4(
                math::clamp(corr.x, vmin.x, vmax.x),
                math::clamp(corr.y, vmin.y, vmax.y),
                phi_hat[c].z,
                phi_hat[c].w);
          }
          else {
            res = math::clamp(corr, vmin, vmax);
          }
        }
      }
      if (is_vector) {
        res.x *= decay;
        res.y *= decay;
      }
      else {
        res.x *= decay;
        res.y *= decay;
        res.z *= decay;
      }
      out_buf[c] = res;
    });
  }
  else {
    run_sl_buf(src_buf, out_buf, dt, diss);
  }

  out_field.allocate_texture(domain, false, ResultStorageType::CPUImage);
  parallel_for(sz, [&](const int2 t) { cpu_store_result_rgba(out_field, t, out_buf[idx(t.x, t.y)]); });
}

void adj_project_velocity_cpu(Context &context,
                              const Domain &domain,
                              const Result &in_vel,
                              const Result *extra_div,
                              const Result *obs_mask,
                              const Result *obs_vel,
                              const AdjacencyMaps &adj,
                              const int total_vcycles,
                              const int boundary_mode,
                              Result &out_vel)
{
  const int2 sz = domain.data_size;
  if (sz.x < 1 || sz.y < 1 || !adj.valid) {
    out_vel.share_data(in_vel);
    return;
  }

  CPUResultView vv(context, in_vel);
  std::optional<CPUResultView> vo, vov, ved;
  if (obs_mask) { vo.emplace(context, *obs_mask); }
  if (obs_vel) { vov.emplace(context, *obs_vel); }
  if (extra_div) { ved.emplace(context, *extra_div); }

  const size_t n = size_t(sz.x) * size_t(sz.y);
  auto idx = [sz](int x, int y) { return size_t(y) * size_t(sz.x) + size_t(x); };
  const float extra_div_scale = (extra_div != nullptr) ? (1.0f / float(math::max(sz.y, 1))) : 0.0f;
  const bool open_x = (boundary_mode == 0 || boundary_mode == 2);
  const bool open_y = (boundary_mode == 0);

  std::vector<float2> vel(n, float2(0.0f)), ovel(n, float2(0.0f));
  std::vector<float> obs(n, 0.0f), extra(n, 0.0f), rhs(n, 0.0f), p_a(n, 0.0f), p_b(n, 0.0f);
  std::vector<bool> inside(n, false);

  parallel_for(sz, [&](const int2 t) {
    const size_t c = idx(t.x, t.y);
    const float2 uv((float(t.x) + 0.5f) / float(sz.x), (float(t.y) + 0.5f) / float(sz.y));
    inside[c] = cpu_fetch_uv_nearest_f(adj.mask, uv) > 0.5f;
    vel[c] = vv.get().load_pixel_extended<float2, true>(t);
    ovel[c] = vov ? vov->get().load_pixel_extended<float2, true>(t) : float2(0.0f);
    obs[c] = vo ? math::clamp(vo->get().load_pixel_extended<float, true>(t), 0.0f, 1.0f) : 0.0f;
    extra[c] = ved ? ved->get().load_pixel_extended<float, true>(t) * extra_div_scale : 0.0f;
  });

  const int2 dirs[4] = {int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1)};

  parallel_for(sz, [&](const int2 t) {
    const size_t c = idx(t.x, t.y);
    const float sC = obs[c];
    if (!inside[c] || sC >= 0.98f) {
      rhs[c] = 0.0f;
      return;
    }
    float fluxes[4], weights[4];
    for (int k = 0; k < 4; k++) {
      const int2 tN = t + dirs[k];
      const bool is_x = (k < 2);
      const bool open_dir = is_x ? open_x : open_y;
      const float vC_c = is_x ? vel[c].x : vel[c].y;
      const float ovC_c = is_x ? ovel[c].x : ovel[c].y;
      if (tN.x < 0 || tN.x >= sz.x || tN.y < 0 || tN.y >= sz.y) {
        weights[k] = open_dir ? math::clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f;
        fluxes[k] = open_dir ? (weights[k] * vC_c + (1.0f - weights[k]) * ovC_c) : 0.0f;
        continue;
      }
      const size_t cn = idx(tN.x, tN.y);
      if (inside[cn]) {
        const float w = cpu_obs_weight(sC, obs[cn]);
        weights[k] = w;
        fluxes[k] = w * 0.5f * (vC_c + (is_x ? vel[cn].x : vel[cn].y)) +
                    (1.0f - w) * 0.5f * (ovC_c + (is_x ? ovel[cn].x : ovel[cn].y));
        continue;
      }
      const float2 n_uv((float(tN.x) + 0.5f) / float(sz.x), (float(tN.y) + 0.5f) / float(sz.y));
      if (cpu_fetch_uv_nearest_f(adj.seam_mask, n_uv) > 0.75f) {
        const float3 p3 = cpu_fetch_uv_nearest_f3(adj.adj_uv, n_uv);
        const float2 p_uv = math::clamp(float2(p3.x, p3.y), float2(0.0f), float2(1.0f));
        const float seam_ang = cpu_fetch_uv_nearest_f(adj.seam_angle, n_uv);
        const float sN = math::clamp(
            cpu_sample_masked_rgba(sz, adj.mask, p_uv, float4(0.0f), [&](const int2 pt) {
              return float4(obs[idx(pt.x, pt.y)], 0.0f, 0.0f, 1.0f);
            }).x,
            0.0f,
            1.0f);
        const float w = cpu_obs_weight(sC, sN);
        const float4 vN4 = cpu_sample_masked_rgba(
            sz, adj.mask, p_uv, float4(0.0f), [&](const int2 pt) {
              const float2 pv = vel[idx(pt.x, pt.y)];
              return float4(pv.x, pv.y, 0.0f, 1.0f);
            });
        const float4 ovN4 = cpu_sample_masked_rgba(
            sz, adj.mask, p_uv, float4(0.0f), [&](const int2 pt) {
              const float2 pov = ovel[idx(pt.x, pt.y)];
              return float4(pov.x, pov.y, 0.0f, 1.0f);
            });
        const float2 vN = cpu_rotate_vec2(float2(vN4.x, vN4.y), -seam_ang);
        const float2 ovN = cpu_rotate_vec2(float2(ovN4.x, ovN4.y), -seam_ang);
        weights[k] = w;
        fluxes[k] = w * 0.5f * (vC_c + (is_x ? vN.x : vN.y)) +
                    (1.0f - w) * 0.5f * (ovC_c + (is_x ? ovN.x : ovN.y));
      }
      else {
        weights[k] = open_dir ? math::clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f;
        fluxes[k] = open_dir ? (weights[k] * vC_c + (1.0f - weights[k]) * ovC_c) : 0.0f;
      }
    }
    if (weights[0] + weights[1] + weights[2] + weights[3] < 1e-4f) {
      rhs[c] = 0.0f;
    }
    else {
      rhs[c] = (fluxes[1] - fluxes[0]) + (fluxes[3] - fluxes[2]) - extra[c];
    }
  });

  const int jacobi_iters = math::clamp(total_vcycles * 5, 24, 96);
  std::vector<float> *p_src = &p_a;
  std::vector<float> *p_dst = &p_b;
  for (int it = 0; it < jacobi_iters; it++) {
    parallel_for(sz, [&](const int2 t) {
      const size_t c = idx(t.x, t.y);
      const float sC = obs[c];
      if (!inside[c] || sC >= 0.98f) {
        (*p_dst)[c] = 0.0f;
        return;
      }
      const float pC = (*p_src)[c];
      float sum_wp = 0.0f, diag = 0.0f;
      for (int k = 0; k < 4; k++) {
        const int2 tN = t + dirs[k];
        const bool open_dir = (k < 2) ? open_x : open_y;
        if (tN.x < 0 || tN.x >= sz.x || tN.y < 0 || tN.y >= sz.y) {
          if (open_dir) { diag += math::clamp(1.0f - sC, 0.0f, 1.0f); }
          continue;
        }
        const size_t cn = idx(tN.x, tN.y);
        if (inside[cn]) {
          const float w = cpu_obs_weight(sC, obs[cn]);
          diag += w;
          if (w > 0.0f) { sum_wp += w * (*p_src)[cn]; }
          continue;
        }
        const float2 n_uv((float(tN.x) + 0.5f) / float(sz.x), (float(tN.y) + 0.5f) / float(sz.y));
        if (cpu_fetch_uv_nearest_f(adj.seam_mask, n_uv) > 0.75f) {
          const float3 p3 = cpu_fetch_uv_nearest_f3(adj.adj_uv, n_uv);
          const float2 p_uv = math::clamp(float2(p3.x, p3.y), float2(0.0f), float2(1.0f));
          const float sN = math::clamp(
              cpu_sample_masked_rgba(sz, adj.mask, p_uv, float4(0.0f), [&](const int2 pt) {
                return float4(obs[idx(pt.x, pt.y)], 0.0f, 0.0f, 1.0f);
              }).x,
              0.0f,
              1.0f);
          const float w = cpu_obs_weight(sC, sN);
          diag += w;
          if (w > 0.0f) {
            const float p_adj = cpu_sample_masked_rgba(sz, adj.mask, p_uv, float4(pC), [&](const int2 pt) {
                                  return float4((*p_src)[idx(pt.x, pt.y)], 0.0f, 0.0f, 1.0f);
                                }).x;
            sum_wp += w * p_adj;
          }
        }
        else if (open_dir) {
          diag += math::clamp(1.0f - sC, 0.0f, 1.0f);
        }
      }
      if (diag < 1e-4f) {
        (*p_dst)[c] = 0.0f;
        return;
      }
      const float p_jac = (sum_wp - rhs[c]) / diag;
      (*p_dst)[c] = math::interpolate(pC, p_jac, 0.85f);
    });
    std::swap(p_src, p_dst);
  }

  out_vel.allocate_texture(domain, false, ResultStorageType::CPUImage);
  parallel_for(sz, [&](const int2 t) {
    const size_t c = idx(t.x, t.y);
    if (!inside[c]) {
      out_vel.store_pixel(t, float2(0.0f));
      return;
    }
    const float sC = obs[c];
    if (sC >= 0.98f) {
      out_vel.store_pixel(t, ovel[c]);
      return;
    }
    const float pC = (*p_src)[c];
    float pN[4], wN[4];
    for (int k = 0; k < 4; k++) {
      const int2 tN = t + dirs[k];
      const bool open_dir = (k < 2) ? open_x : open_y;
      if (tN.x < 0 || tN.x >= sz.x || tN.y < 0 || tN.y >= sz.y) {
        wN[k] = open_dir ? math::clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f;
        pN[k] = open_dir ? 0.0f : pC;
        continue;
      }
      const size_t cn = idx(tN.x, tN.y);
      if (inside[cn]) {
        const float w = cpu_obs_weight(sC, obs[cn]);
        wN[k] = w;
        pN[k] = (w > 0.0f) ? (*p_src)[cn] : pC;
        continue;
      }
      const float2 n_uv((float(tN.x) + 0.5f) / float(sz.x), (float(tN.y) + 0.5f) / float(sz.y));
      if (cpu_fetch_uv_nearest_f(adj.seam_mask, n_uv) > 0.75f) {
        const float3 p3 = cpu_fetch_uv_nearest_f3(adj.adj_uv, n_uv);
        const float2 p_uv = math::clamp(float2(p3.x, p3.y), float2(0.0f), float2(1.0f));
        const float sN = math::clamp(
            cpu_sample_masked_rgba(sz, adj.mask, p_uv, float4(0.0f), [&](const int2 pt) {
              return float4(obs[idx(pt.x, pt.y)], 0.0f, 0.0f, 1.0f);
            }).x,
            0.0f,
            1.0f);
        const float w = cpu_obs_weight(sC, sN);
        wN[k] = w;
        pN[k] = (w > 0.0f) ? cpu_sample_masked_rgba(sz, adj.mask, p_uv, float4(pC), [&](const int2 pt) {
                               return float4((*p_src)[idx(pt.x, pt.y)], 0.0f, 0.0f, 1.0f);
                             }).x :
                             pC;
      }
      else {
        wN[k] = open_dir ? math::clamp(1.0f - sC, 0.0f, 1.0f) : 0.0f;
        pN[k] = open_dir ? 0.0f : pC;
      }
    }
    const float wx = wN[0] + wN[1];
    const float wy = wN[2] + wN[3];
    const float gx = (wx > 1e-4f) ? ((wN[1] * (pN[1] - pC) + wN[0] * (pC - pN[0])) / math::max(wx, 1.0f)) :
                                    0.0f;
    const float gy = (wy > 1e-4f) ? ((wN[3] * (pN[3] - pC) + wN[2] * (pC - pN[2])) / math::max(wy, 1.0f)) :
                                    0.0f;
    float2 v = vel[c] - float2(gx, gy);
    if (wx <= 1e-4f) { v.x = ovel[c].x; }
    if (wy <= 1e-4f) { v.y = ovel[c].y; }
    out_vel.store_pixel(t, v);
  });
}

void adj_apply_vorticity_cpu(Context &context,
                             const Domain &domain,
                             const Result &in_vel,
                             const Result *obs_mask,
                             const AdjacencyMaps &adj,
                             const float vorticity,
                             const float dt,
                             Result &out_vel)
{
  const int2 sz = domain.data_size;
  if (!adj.valid || vorticity <= 1e-5f || dt <= 0.0f || sz.x < 3 || sz.y < 3) {
    out_vel.share_data(in_vel);
    return;
  }
  CPUResultView vv(context, in_vel);
  std::optional<CPUResultView> vo;
  if (obs_mask) { vo.emplace(context, *obs_mask); }
  const size_t n = size_t(sz.x) * size_t(sz.y);
  auto idx = [sz](int x, int y) { return size_t(y) * size_t(sz.x) + size_t(x); };

  std::vector<float2> vel(n, float2(0.0f));
  std::vector<float> obs(n, 0.0f), curl(n, 0.0f);
  std::vector<bool> inside(n, false);
  auto smoothstep_f = [](const float e0, const float e1, const float x) {
    const float t = math::clamp((x - e0) / math::max(e1 - e0, 1e-6f), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
  };

  parallel_for(sz, [&](const int2 t) {
    const size_t c = idx(t.x, t.y);
    const float2 uv((float(t.x) + 0.5f) / float(sz.x), (float(t.y) + 0.5f) / float(sz.y));
    inside[c] = cpu_fetch_uv_nearest_f(adj.mask, uv) > 0.5f;
    vel[c] = vv.get().load_pixel_extended<float2, true>(t);
    obs[c] = vo ? math::clamp(vo->get().load_pixel_extended<float, true>(t), 0.0f, 1.0f) : 0.0f;
  });

  auto load_vel_nbr = [&](const int2 tN, const float2 fallback_v) -> float2 {
    if (tN.x < 0 || tN.x >= sz.x || tN.y < 0 || tN.y >= sz.y) {
      return fallback_v;
    }
    const size_t cn = idx(tN.x, tN.y);
    if (inside[cn]) { return vel[cn]; }
    const float2 n_uv((float(tN.x) + 0.5f) / float(sz.x), (float(tN.y) + 0.5f) / float(sz.y));
    if (cpu_fetch_uv_nearest_f(adj.seam_mask, n_uv) > 0.75f) {
      const float3 p3 = cpu_fetch_uv_nearest_f3(adj.adj_uv, n_uv);
      const float2 p_uv = math::clamp(float2(p3.x, p3.y), float2(0.0f), float2(1.0f));
      const float seam_ang = cpu_fetch_uv_nearest_f(adj.seam_angle, n_uv);
      const float4 v4 = cpu_sample_masked_rgba(sz, adj.mask, p_uv, float4(fallback_v.x, fallback_v.y, 0.0f, 1.0f), [&](const int2 pt) {
        const float2 pv = vel[idx(pt.x, pt.y)];
        return float4(pv.x, pv.y, 0.0f, 1.0f);
      });
      return cpu_rotate_vec2(float2(v4.x, v4.y), -seam_ang);
    }
    return fallback_v;
  };

  parallel_for(sz, [&](const int2 t) {
    const size_t c = idx(t.x, t.y);
    if (!inside[c]) { curl[c] = 0.0f; return; }
    const float2 vC = vel[c];
    const float2 vL = load_vel_nbr(int2(t.x - 1, t.y), vC);
    const float2 vR = load_vel_nbr(int2(t.x + 1, t.y), vC);
    const float2 vB = load_vel_nbr(int2(t.x, t.y - 1), vC);
    const float2 vT = load_vel_nbr(int2(t.x, t.y + 1), vC);
    const float mask = 1.0f - smoothstep_f(0.05f, 0.55f, obs[c]);
    curl[c] = 0.5f * ((vR.y - vL.y) - (vT.x - vB.x)) * mask;
  });

  auto load_curl_nbr = [&](const int2 tN, const float fallback_c) -> float {
    if (tN.x < 0 || tN.x >= sz.x || tN.y < 0 || tN.y >= sz.y) { return fallback_c; }
    const size_t cn = idx(tN.x, tN.y);
    if (inside[cn]) { return curl[cn]; }
    const float2 n_uv((float(tN.x) + 0.5f) / float(sz.x), (float(tN.y) + 0.5f) / float(sz.y));
    if (cpu_fetch_uv_nearest_f(adj.seam_mask, n_uv) > 0.75f) {
      const float3 p3 = cpu_fetch_uv_nearest_f3(adj.adj_uv, n_uv);
      const float2 p_uv = math::clamp(float2(p3.x, p3.y), float2(0.0f), float2(1.0f));
      return cpu_sample_masked_rgba(sz, adj.mask, p_uv, float4(fallback_c), [&](const int2 pt) {
               return float4(curl[idx(pt.x, pt.y)], 0.0f, 0.0f, 1.0f);
             }).x;
    }
    return fallback_c;
  };

  out_vel.allocate_texture(domain, false, ResultStorageType::CPUImage);
  const float curl_str = vorticity * 2.5f;
  const float eps_g = 0.015f / float(math::max(sz.y, 32));
  parallel_for(sz, [&](const int2 t) {
    const size_t c = idx(t.x, t.y);
    if (!inside[c]) { out_vel.store_pixel(t, vel[c]); return; }
    const float cC = curl[c];
    const float acL = std::abs(load_curl_nbr(int2(t.x - 1, t.y), cC));
    const float acR = std::abs(load_curl_nbr(int2(t.x + 1, t.y), cC));
    const float acB = std::abs(load_curl_nbr(int2(t.x, t.y - 1), cC));
    const float acT = std::abs(load_curl_nbr(int2(t.x, t.y + 1), cC));
    const float2 g(0.5f * (acR - acL), 0.5f * (acT - acB));
    const float gl = math::length(g);
    const float2 dir_n = (gl > 1e-7f) ? (g / (gl + eps_g)) : float2(0.0f);
    const float obs_atten = 1.0f - smoothstep_f(0.15f, 0.70f, obs[c]);
    const float2 force = float2(dir_n.y * cC, -dir_n.x * cC) * (curl_str * obs_atten);
    out_vel.store_pixel(t, math::clamp(vel[c] + force * dt, float2(-80.0f), float2(80.0f)));
  });
}

void adj_apply_viscosity_cpu(Context &context,
                             const Domain &domain,
                             const Result &in_vel,
                             const Result *obs_mask,
                             const Result *obs_vel,
                             const AdjacencyMaps &adj,
                             const float viscosity,
                             const float dt,
                             Result &out_vel)
{
  const int2 sz = domain.data_size;
  const float gamma = math::clamp(
      viscosity * dt * float(sz.y) * float(sz.y) * 2.5e-5f, 0.0f, 20.0f);
  if (!adj.valid || gamma <= 1e-6f || sz.x < 1 || sz.y < 1) {
    out_vel.share_data(in_vel);
    return;
  }

  CPUResultView vv(context, in_vel);
  std::optional<CPUResultView> vo, vov;
  if (obs_mask) { vo.emplace(context, *obs_mask); }
  if (obs_vel) { vov.emplace(context, *obs_vel); }
  const size_t n = size_t(sz.x) * size_t(sz.y);
  auto idx = [sz](int x, int y) { return size_t(y) * size_t(sz.x) + size_t(x); };

  std::vector<float2> orig(n, float2(0.0f)), ovel(n, float2(0.0f));
  std::vector<float> obs(n, 0.0f);
  std::vector<bool> inside(n, false);

  parallel_for(sz, [&](const int2 t) {
    const size_t c = idx(t.x, t.y);
    const float2 uv((float(t.x) + 0.5f) / float(sz.x), (float(t.y) + 0.5f) / float(sz.y));
    inside[c] = cpu_fetch_uv_nearest_f(adj.mask, uv) > 0.5f;
    orig[c] = vv.get().load_pixel_extended<float2, true>(t);
    obs[c] = vo ? math::clamp(vo->get().load_pixel_extended<float, true>(t), 0.0f, 1.0f) : 0.0f;
    ovel[c] = vov ? vov->get().load_pixel_extended<float2, true>(t) : float2(0.0f);
  });

  std::vector<float2> cur = orig;
  std::vector<float2> nxt(n, float2(0.0f));
  const int jacobi_iters = 10;

  auto load_nbr = [&](const int2 tN, const float2 fallback_v) -> float2 {
    if (tN.x < 0 || tN.x >= sz.x || tN.y < 0 || tN.y >= sz.y) {
      return fallback_v;
    }
    const size_t cn = idx(tN.x, tN.y);
    if (inside[cn]) {
      return (obs[cn] >= 0.98f) ? ovel[cn] : cur[cn];
    }
    const float2 n_uv((float(tN.x) + 0.5f) / float(sz.x), (float(tN.y) + 0.5f) / float(sz.y));
    if (cpu_fetch_uv_nearest_f(adj.seam_mask, n_uv) > 0.75f) {
      const float3 p3 = cpu_fetch_uv_nearest_f3(adj.adj_uv, n_uv);
      const float2 p_uv = math::clamp(float2(p3.x, p3.y), float2(0.0f), float2(1.0f));
      const float seam_ang = cpu_fetch_uv_nearest_f(adj.seam_angle, n_uv);
      const float sN = math::clamp(
          cpu_sample_masked_rgba(sz, adj.mask, p_uv, float4(0.0f), [&](const int2 pt) {
            return float4(obs[idx(pt.x, pt.y)], 0.0f, 0.0f, 1.0f);
          }).x,
          0.0f,
          1.0f);
      const float4 v4 = (sN >= 0.98f) ?
                            cpu_sample_masked_rgba(
                                sz,
                                adj.mask,
                                p_uv,
                                float4(0.0f),
                                [&](const int2 pt) {
                                  const float2 pov = ovel[idx(pt.x, pt.y)];
                                  return float4(pov.x, pov.y, 0.0f, 1.0f);
                                }) :
                            cpu_sample_masked_rgba(
                                sz,
                                adj.mask,
                                p_uv,
                                float4(fallback_v.x, fallback_v.y, 0.0f, 1.0f),
                                [&](const int2 pt) {
                                  const float2 pv = cur[idx(pt.x, pt.y)];
                                  return float4(pv.x, pv.y, 0.0f, 1.0f);
                                });
      return cpu_rotate_vec2(float2(v4.x, v4.y), -seam_ang);
    }
    return fallback_v;
  };

  for (int it = 0; it < jacobi_iters; it++) {
    parallel_for(sz, [&](const int2 t) {
      const size_t c = idx(t.x, t.y);
      if (!inside[c]) {
        nxt[c] = orig[c];
        return;
      }
      if (obs[c] >= 0.98f) {
        nxt[c] = ovel[c];
        return;
      }
      const float2 vC = cur[c];
      const float2 vL = load_nbr(int2(t.x - 1, t.y), vC);
      const float2 vR = load_nbr(int2(t.x + 1, t.y), vC);
      const float2 vB = load_nbr(int2(t.x, t.y - 1), vC);
      const float2 vT = load_nbr(int2(t.x, t.y + 1), vC);
      nxt[c] = (orig[c] + (vL + vR + vB + vT) * gamma) / (1.0f + 4.0f * gamma);
    });
    cur.swap(nxt);
  }

  out_vel.allocate_texture(domain, false, ResultStorageType::CPUImage);
  parallel_for(sz, [&](const int2 t) { out_vel.store_pixel(t, cur[idx(t.x, t.y)]); });
}

void adj_extrapolate_field_cpu(Context &context,
                               const Domain &domain,
                               const Result &in_field,
                               const AdjacencyMaps &adj,
                               const bool is_vector,
                               Result &out_field)
{
  if (in_field.is_single_value()) {
    out_field.allocate_single_value();
    switch (in_field.type()) {
      case ResultType::Float:
        out_field.set_single_value(in_field.get_single_value_default<float>());
        return;
      case ResultType::Float2:
        out_field.set_single_value(in_field.get_single_value_default<float2>());
        return;
      case ResultType::Color:
        out_field.set_single_value(in_field.get_single_value_default<Color>());
        return;
      default:
        return;
    }
  }

  const int2 sz = domain.data_size;
  if (sz.x < 1 || sz.y < 1 || !adj.valid) {
    out_field.share_data(in_field);
    return;
  }

  CPUResultView vf(context, in_field);
  out_field.allocate_texture(domain, false, ResultStorageType::CPUImage);
  parallel_for(sz, [&](const int2 t) {
    const float2 uv((float(t.x) + 0.5f) / float(sz.x), (float(t.y) + 0.5f) / float(sz.y));
    const float4 cur = cpu_read_result_rgba(vf.get(), t);
    if (cpu_fetch_uv_nearest_f(adj.mask, uv) > 0.5f) {
      cpu_store_result_rgba(out_field, t, cur);
      return;
    }
    const float seam = cpu_fetch_uv_nearest_f(adj.seam_mask, uv);
    if (seam > 0.25f) {
      const float3 p3 = cpu_fetch_uv_nearest_f3(adj.adj_uv, uv);
      const float2 p_uv = math::clamp(float2(p3.x, p3.y), float2(0.0f), float2(1.0f));
      float4 pv = cpu_sample_masked_rgba(
          sz, adj.mask, p_uv, cur, [&](const int2 pt) { return cpu_read_result_rgba(vf.get(), pt); });
      if (is_vector && seam > 0.75f) {
        const float seam_ang = cpu_fetch_uv_nearest_f(adj.seam_angle, uv);
        const float2 rot = cpu_rotate_vec2(float2(pv.x, pv.y), -seam_ang);
        pv.x = rot.x;
        pv.y = rot.y;
      }
      cpu_store_result_rgba(out_field, t, pv);
      return;
    }
    cpu_store_result_rgba(out_field, t, cur);
  });
}

}  // namespace blender::nodes::image_sim_zone
