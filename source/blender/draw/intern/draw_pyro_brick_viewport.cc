/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "draw_pyro_brick_viewport.hh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  undef min
#  undef max
#endif

#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_ustring.hh"

#include "DNA_light_types.h"
#include "DNA_material_types.h"
#include "DNA_node_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"
#include "DNA_volume_types.h"
#include "DNA_world_types.h"

#include "BKE_global.hh"
#include "BKE_layer.hh"
#include "BKE_lib_id.hh"
#include "BKE_material.hh"
#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_volume.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_query.hh"

#include "DRW_render.hh"

#include "GPU_batch.hh"
#include "GPU_capabilities.hh"
#include "GPU_compute.hh"
#include "GPU_context.hh"
#include "GPU_framebuffer.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "draw_view.hh"

#include "../../nodes/image/nodes/pyro_brick_pool.h"

#ifdef _WIN32
extern "C" bool gte_vk_export(blender::gpu::Texture *,
                              uint64_t *,
                              uint64_t *,
                              void *,
                              uint64_t *,
                              uint64_t *);
extern "C" bool gte_vk_export_memory_only(blender::gpu::Texture *,
                                          uint64_t *,
                                          uint64_t *,
                                          void *);
extern "C" bool gte_vk_prepare_general(blender::gpu::Texture *);
extern "C" bool gte_vk_handoff(blender::gpu::Texture *, uint64_t, uint64_t, bool);
extern "C" void gte_vk_retire(uint64_t, void *, void (*)(void *));
#endif
extern "C" uint32_t gte_gl_texture_id(blender::gpu::Texture *);

namespace blender::draw {

namespace {

static const brickfx::Api *load_brick_api()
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
    return (a && a->version == brickfx::version && a->draw_3d) ? a : nullptr;
  }();
  return api;
#else
  return nullptr;
#endif
}

struct RetirePair {
  const brickfx::Api *api = nullptr;
  void *cuda_color = nullptr;
  void *cuda_depth = nullptr;
};

static void unmap_retire_pair(void *ptr)
{
  auto *pair = static_cast<RetirePair *>(ptr);
  if (!pair) {
    return;
  }
  if (pair->cuda_depth && pair->api && pair->api->unmap_depth) {
    pair->api->unmap_depth(pair->cuda_depth);
  }
  if (pair->cuda_color && pair->api && pair->api->unmap_image) {
    pair->api->unmap_image(pair->cuda_color);
  }
  delete pair;
}

struct SharedViewportTarget {
  const brickfx::Api *api = nullptr;
  int w = 0;
  int h = 0;
  gpu::Texture *color_tx = nullptr;
  gpu::Texture *depth_tx = nullptr;
  gpu::FrameBuffer *comp_fb = nullptr;
  void *cuda_color = nullptr;
  void *cuda_depth = nullptr;
  uint64_t external_timeline = 0;
  uint64_t last_signal = 0;
  bool vk_interop = false;
  bool gl_interop = false;

  void release()
  {
    const bool has_ctx = (GPU_context_active_get() != nullptr);
#ifdef _WIN32
    if (vk_interop && external_timeline && api) {
      if (has_ctx) {
        auto *pair = new RetirePair{api, cuda_color, cuda_depth};
        gte_vk_retire(external_timeline, pair, unmap_retire_pair);
        cuda_color = nullptr;
        cuda_depth = nullptr;
      }
      external_timeline = 0;
    }
#endif
    if (gl_interop && api && api->unmap_gl_image) {
      if (cuda_depth) {
        api->unmap_gl_image(cuda_depth);
        cuda_depth = nullptr;
      }
      if (cuda_color) {
        api->unmap_gl_image(cuda_color);
        cuda_color = nullptr;
      }
    }
    if (comp_fb) {
      if (has_ctx) {
        GPU_framebuffer_free(comp_fb);
      }
      comp_fb = nullptr;
    }
    if (color_tx) {
      if (has_ctx) {
        GPU_texture_free(color_tx);
      }
      color_tx = nullptr;
    }
    if (depth_tx) {
      if (has_ctx) {
        GPU_texture_free(depth_tx);
      }
      depth_tx = nullptr;
    }
    w = 0;
    h = 0;
    last_signal = 0;
    vk_interop = false;
    gl_interop = false;
  }

  static int next_pow2_min256(const int v)
  {
    int p = 256;
    while (p < v && p < 8192) {
      p <<= 1;
    }
    return p;
  }

  bool ensure(const brickfx::Api *driver, const int width, const int height)
  {
    if (width <= 0 || height <= 0 || !driver) {
      return false;
    }
#ifdef _WIN32
    const bool want_vk = (GPU_backend_get_type() == GPU_BACKEND_VULKAN &&
                          !std::getenv("GN_PYRO_DISABLE_VK_INTEROP") &&
                          gte_vk_export(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));
#else
    const bool want_vk = false;
#endif
    const bool want_gl = (GPU_backend_get_type() == GPU_BACKEND_OPENGL &&
                          !std::getenv("GN_PYRO_DISABLE_GL_INTEROP") &&
                          driver->map_gl_image != nullptr && driver->draw_3d_gl != nullptr);
    const int alloc_w = (want_vk || want_gl) ? next_pow2_min256(width) : width;
    const int alloc_h = (want_vk || want_gl) ? next_pow2_min256(height) : height;
    if (w >= alloc_w && h >= alloc_h && color_tx != nullptr) {
      return true;
    }
    const int next_w = std::max(w, alloc_w);
    const int next_h = std::max(h, alloc_h);
    release();
    api = driver;
    w = next_w;
    h = next_h;

#ifdef _WIN32
    if (want_vk) {
      color_tx = GPU_texture_create_2d("PyroBrickViewportColor",
                                       w,
                                       h,
                                       1,
                                       gpu::TextureFormat::SFLOAT_16_16_16_16,
                                       GPU_TEXTURE_USAGE_GENERAL | GPU_TEXTURE_USAGE_MEMORY_EXPORT,
                                       nullptr);
      uint64_t handle = 0, bytes = 0, nt = 0;
      unsigned char uuid[16] = {};
      if (color_tx && gte_vk_export(color_tx, &handle, &bytes, uuid, &external_timeline, &nt)) {
        cuda_color = api->map_image(handle, bytes, uuid, w, h, 16, nt);
        CloseHandle(HANDLE(nt));
        CloseHandle(HANDLE(handle));
      }
      if (cuda_color) {
        vk_interop = true;
        depth_tx = GPU_texture_create_2d("PyroBrickViewportDepth",
                                         w,
                                         h,
                                         1,
                                         gpu::TextureFormat::SFLOAT_32,
                                         GPU_TEXTURE_USAGE_GENERAL |
                                             GPU_TEXTURE_USAGE_MEMORY_EXPORT,
                                         nullptr);
        uint64_t dhandle = 0, dbytes = 0;
        unsigned char duuid[16] = {};
        if (depth_tx && api->map_depth &&
            gte_vk_export_memory_only(depth_tx, &dhandle, &dbytes, duuid))
        {
          cuda_depth = api->map_depth(dhandle, dbytes, duuid, w, h);
          CloseHandle(HANDLE(dhandle));
        }
        if (!cuda_depth && depth_tx) {
          GPU_texture_free(depth_tx);
          depth_tx = nullptr;
        }
        return true;
      }
      release();
      api = driver;
      w = width;
      h = height;
    }
#endif
    if (want_gl) {
      color_tx = GPU_texture_create_2d("PyroBrickViewportColorGL",
                                       w,
                                       h,
                                       1,
                                       gpu::TextureFormat::SFLOAT_16_16_16_16,
                                       GPU_TEXTURE_USAGE_GENERAL,
                                       nullptr);
      const uint32_t gl_col_id = color_tx ? gte_gl_texture_id(color_tx) : 0;
      if (gl_col_id != 0) {
        cuda_color = api->map_gl_image(gl_col_id, 16, 0);
      }
      if (cuda_color) {
        gl_interop = true;
        depth_tx = GPU_texture_create_2d("PyroBrickViewportDepthGL",
                                         w,
                                         h,
                                         1,
                                         gpu::TextureFormat::SFLOAT_32,
                                         GPU_TEXTURE_USAGE_GENERAL,
                                         nullptr);
        const uint32_t gl_dep_id = depth_tx ? gte_gl_texture_id(depth_tx) : 0;
        if (gl_dep_id != 0) {
          cuda_depth = api->map_gl_image(gl_dep_id, 32, 1);
        }
        if (!cuda_depth && depth_tx) {
          GPU_texture_free(depth_tx);
          depth_tx = nullptr;
        }
        return true;
      }
      release();
      api = driver;
      w = width;
      h = height;
    }
    /* CPU staging fallback (non-NVIDIA or headless without interop). */
    color_tx = GPU_texture_create_2d("PyroBrickViewportColorCPU",
                                     w,
                                     h,
                                     1,
                                     gpu::TextureFormat::SFLOAT_32_32_32_32,
                                     GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_HOST_READ,
                                     nullptr);
    vk_interop = false;
    gl_interop = false;
    return color_tx != nullptr;
  }

  ~SharedViewportTarget() = default;
};

static SharedViewportTarget &get_shared_target()
{
  static SharedViewportTarget target;
  return target;
}

static gpu::Shader *g_comp_sh = nullptr;
static gpu::Shader *g_dcopy_sh = nullptr;
static gpu::Batch *g_fs_batch = nullptr;

static gpu::Shader *get_composite_shader()
{
  if (!g_comp_sh) {
    g_comp_sh = GPU_shader_create_from_info_name("draw_pyro_composite");
  }
  return g_comp_sh;
}

static gpu::Shader *get_depth_copy_shader()
{
  if (!g_dcopy_sh) {
    g_dcopy_sh = GPU_shader_create_from_info_name("draw_pyro_depth_copy");
  }
  return g_dcopy_sh;
}

static gpu::Batch *get_fullscreen_batch()
{
  if (!g_fs_batch) {
    static GPUVertFormat format = {0};
    if (format.attr_len == 0) {
      GPU_vertformat_attr_add(&format, "dummy", gpu::VertAttrType::SFLOAT_32);
    }
    gpu::VertBuf *vbo = GPU_vertbuf_create_with_format(format);
    GPU_vertbuf_data_alloc(*vbo, 3);
    g_fs_batch = GPU_batch_create_ex(GPU_PRIM_TRIS, vbo, nullptr, GPU_BATCH_OWNS_VBO);
  }
  return g_fs_batch;
}

static void extract_scene_lighting(const Scene *scene,
                                   float3 &r_sun_dir_world,
                                   float3 &r_sun_color,
                                   float3 &r_ambient_color)
{
  /* Defaults matching Burst512.blend cinematic key + cool sky fill. */
  r_sun_dir_world = math::normalize(float3(1.25f, 0.41f, 0.76f));
  r_sun_color = float3(1.0f, 0.96f, 0.90f) * 14.8f;
  r_ambient_color = float3(0.45f, 0.48f, 0.56f) * 0.316f;

  const DRWContext *draw_ctx = DRW_context_get();
  Depsgraph *dg = draw_ctx ? draw_ctx->depsgraph : nullptr;
  if (dg != nullptr) {
    bool found_sun = false;
    DEGObjectIterSettings deg_iter_settings{};
    deg_iter_settings.depsgraph = dg;
    deg_iter_settings.flags = DEG_ITER_OBJECT_FLAG_LINKED_DIRECTLY | DEG_ITER_OBJECT_FLAG_VISIBLE;
    DEG_OBJECT_ITER_BEGIN (&deg_iter_settings, ob) {
      if (ob->type == OB_LAMP && ob->data != nullptr) {
        const Light *la = id_cast<const Light *>(ob->data);
        if (la->type == LA_SUN && la->energy > 1.0e-4f) {
          /* Blender Sun shines along local -Z, so direction TOWARD sun is local +Z. */
          const float4x4 &m = ob->object_to_world();
          float3 to_sun = float3(m[2][0], m[2][1], m[2][2]);
          const float l = math::length(to_sun);
          if (l > 1.0e-5f) {
            r_sun_dir_world = to_sun / l;
          }
          const float intensity = std::clamp(la->energy * 1.75f, 1.0f, 35.0f);
          r_sun_color = float3(la->r, la->g, la->b) * intensity;
          found_sun = true;
          break;
        }
      }
    }
    DEG_OBJECT_ITER_END;
    (void)found_sun;
  }

  if (scene && scene->world) {
    const World *w = scene->world;
    const float3 wcol(w->horr, w->horg, w->horb);
    const float lum = wcol.x * 0.2126f + wcol.y * 0.7152f + wcol.z * 0.0722f;
    if (lum > 0.05f) {
      r_ambient_color = math::max(r_ambient_color, wcol * 0.45f);
    }
  }
}

static bool read_node_float_input(const bNode &node, const UString name, float &r_val)
{
  if (const bNodeSocket *s = bke::node_find_socket(node, SOCK_IN, name)) {
    if (!s->link && s->default_value) {
      r_val = static_cast<const bNodeSocketValueFloat *>(s->default_value)->value;
      return true;
    }
  }
  return false;
}

static bool read_node_rgba_input(const bNode &node, const UString name, float3 &r_col)
{
  if (const bNodeSocket *s = bke::node_find_socket(node, SOCK_IN, name)) {
    if (!s->link && s->default_value) {
      const auto *rgba = static_cast<const bNodeSocketValueRGBA *>(s->default_value);
      r_col = float3(rgba->value[0], rgba->value[1], rgba->value[2]);
      return true;
    }
  }
  return false;
}

static bool read_node_string_input(const bNode &node, const UString name, std::string &r_val)
{
  if (const bNodeSocket *s = bke::node_find_socket(node, SOCK_IN, name)) {
    if (!s->link && s->default_value) {
      const auto *str = static_cast<const bNodeSocketValueString *>(s->default_value);
      r_val = str->value;
      return true;
    }
  }
  return false;
}

static bool extract_material_overrides(Object *ob,
                                       const Volume &volume,
                                       bke::volume_grid::VolumeGpuShadingParams &r_sh)
{
  /* Support both Geometry Nodes `Set Material` (stored on evaluated Volume) and Object slot. */
  const Material *mat = (volume.totcol > 0 && volume.mat != nullptr && volume.mat[0] != nullptr) ?
                            volume.mat[0] :
                            BKE_object_material_get(ob, 1);
  if (!mat || !mat->nodetree) {
    return false;
  }
  for (const bNode *node : mat->nodetree->all_nodes()) {
    if (node->type_legacy == SH_NODE_VOLUME_PRINCIPLED) {
      r_sh.active = true;
      float3 col(0.5f);
      if (read_node_rgba_input(*node, "Color"_ustr, col)) {
        r_sh.smoke_color[0] = std::max(0.0f, col.x);
        r_sh.smoke_color[1] = std::max(0.0f, col.y);
        r_sh.smoke_color[2] = std::max(0.0f, col.z);
      }
      float dens = 1.0f;
      read_node_float_input(*node, "Density"_ustr, dens);
      dens = std::max(0.0f, dens);
      r_sh.enable_smoke = (dens > 1.0e-5f);
      r_sh.density_scale = dens * 16.0f;
      r_sh.shadow_density = dens * 32.0f;
      r_sh.density_min = 0.0f;
      r_sh.density_max = 1.0f;

      float bb = 0.0f;
      read_node_float_input(*node, "Blackbody Intensity"_ustr, bb);
      float em = 0.0f;
      read_node_float_input(*node, "Emission Strength"_ustr, em);
      bb = std::max(0.0f, bb);
      em = std::max(0.0f, em);

      std::string temp_attr;
      read_node_string_input(*node, "Temperature Attribute"_ustr, temp_attr);
      if (temp_attr == "flame") {
        r_sh.fire_source = 0;
      }
      else if (temp_attr == "temperature") {
        r_sh.fire_source = 2;
      }
      else {
        r_sh.fire_source = 2;
      }
      r_sh.fire_range_min = 0.16f;
      r_sh.fire_range_max = 1.81f;
      r_sh.fire_sharpness = 1.30f;

      float temp_k = 1000.0f;
      read_node_float_input(*node, "Temperature"_ustr, temp_k);
      r_sh.fire_temp_scale = std::clamp(temp_k / 1450.0f, 0.25f, 3.5f);

      if (bb > 1.0e-5f) {
        r_sh.enable_fire = true;
        r_sh.fire_color_mode = 0; /* Physical Blackbody */
        r_sh.fire_intensity = bb * 1.65f + em * 0.8f;
      }
      else if (em > 1.0e-5f) {
        r_sh.enable_fire = true;
        r_sh.fire_color_mode = 1; /* Custom Emission Color */
        r_sh.fire_intensity = em * 1.4f;
        float3 ecol(1.0f, 1.0f, 1.0f);
        read_node_rgba_input(*node, "Emission Color"_ustr, ecol);
        for (int i = 0; i < 32; ++i) {
          r_sh.fire_ramp_rgb[i][0] = std::max(0.0f, ecol.x);
          r_sh.fire_ramp_rgb[i][1] = std::max(0.0f, ecol.y);
          r_sh.fire_ramp_rgb[i][2] = std::max(0.0f, ecol.z);
        }
      }
      else {
        r_sh.enable_fire = false;
        r_sh.fire_intensity = 0.0f;
      }

      float aniso = 0.0f;
      read_node_float_input(*node, "Anisotropy"_ustr, aniso);
      r_sh.enable_scatter = r_sh.enable_fire && r_sh.enable_smoke;
      r_sh.scatter_intensity = r_sh.enable_scatter ?
                                   std::clamp(0.85f * (1.0f + 0.55f * aniso), 0.1f, 3.0f) :
                                   0.0f;
      r_sh.scatter_color[0] = 1.0f;
      r_sh.scatter_color[1] = 0.24f;
      r_sh.scatter_color[2] = 0.02f;
      r_sh.scatter_radius = 0.14f;
      return true;
    }
  }
  /* Fallback: standalone Emission or Volume Scatter shader. */
  for (const bNode *node : mat->nodetree->all_nodes()) {
    if (node->type_legacy == SH_NODE_VOLUME_SCATTER) {
      r_sh.active = true;
      float3 col(0.5f);
      if (read_node_rgba_input(*node, "Color"_ustr, col)) {
        r_sh.smoke_color[0] = std::max(0.0f, col.x);
        r_sh.smoke_color[1] = std::max(0.0f, col.y);
        r_sh.smoke_color[2] = std::max(0.0f, col.z);
      }
      float dens = 1.0f;
      read_node_float_input(*node, "Density"_ustr, dens);
      dens = std::max(0.0f, dens);
      r_sh.enable_smoke = (dens > 1.0e-5f);
      r_sh.density_scale = dens * 16.0f;
      r_sh.shadow_density = dens * 32.0f;
      r_sh.enable_fire = false;
      r_sh.fire_intensity = 0.0f;
      r_sh.enable_scatter = false;
      r_sh.scatter_intensity = 0.0f;
      return true;
    }
    if (node->type_legacy == SH_NODE_EMISSION) {
      r_sh.active = true;
      float str = 1.0f;
      read_node_float_input(*node, "Strength"_ustr, str);
      float3 ecol(1.0f, 1.0f, 1.0f);
      read_node_rgba_input(*node, "Color"_ustr, ecol);
      r_sh.enable_smoke = false;
      r_sh.density_scale = 0.0f;
      r_sh.enable_fire = (str > 1.0e-5f);
      r_sh.fire_color_mode = 1;
      r_sh.fire_intensity = std::max(0.0f, str) * 1.4f;
      r_sh.fire_source = 0;
      for (int i = 0; i < 32; ++i) {
        r_sh.fire_ramp_rgb[i][0] = std::max(0.0f, ecol.x);
        r_sh.fire_ramp_rgb[i][1] = std::max(0.0f, ecol.y);
        r_sh.fire_ramp_rgb[i][2] = std::max(0.0f, ecol.z);
      }
      r_sh.enable_scatter = false;
      return true;
    }
  }
  return false;
}

}  // namespace

bool pyro_brick_try_extract(Object *ob, PyroBrickViewportEntry &r_entry, const bool prefer_material)
{
  if (!ob || ob->type != OB_VOLUME || std::getenv("GN_PYRO_DISABLE_DIRECT_RAYMARCH") != nullptr) {
    return false;
  }
  if (load_brick_api() == nullptr) {
    return false;
  }
  Volume &volume = DRW_object_get_data_for_drawing<Volume>(*ob);
  BKE_volume_load(&volume, G.main);
  const bke::VolumeGridData *grid = BKE_volume_grid_find(&volume, "density");
  if (!grid) {
    grid = BKE_volume_grid_active_get_for_read(&volume);
  }
  if (!grid) {
    return false;
  }
  const std::shared_ptr<const bke::volume_grid::VolumeGpuDisplaySource> src =
      grid->gpu_display_source();
  if (!src || src->brick_pool_handle() == nullptr) {
    return false;
  }
  r_entry = PyroBrickViewportEntry{};
  r_entry.source = src;
  r_entry.ob_to_world = ob->object_to_world();
  bke::volume_grid::VolumeGpuShadingParams bake_sh{};
  const bool has_bake = (src->get_shading_params(bake_sh) && bake_sh.active);
  if (prefer_material) {
    bke::volume_grid::VolumeGpuShadingParams mat_sh{};
    if (has_bake) {
      /* Preserve viewport lighting/steps quality from Pyro Lighting while letting the Volume
       * Shader (Principled Volume) control Color, Density, Emission, and Blackbody live. */
      mat_sh.light_scale = bake_sh.light_scale;
      mat_sh.ambient_scale = bake_sh.ambient_scale;
      mat_sh.steps = bake_sh.steps;
    }
    if (extract_material_overrides(ob, volume, mat_sh)) {
      r_entry.has_bake_shading = true;
      r_entry.has_material_override = true;
      r_entry.bake_shading = mat_sh;
      return true;
    }
  }
  if (has_bake) {
    r_entry.has_bake_shading = true;
    r_entry.bake_shading = bake_sh;
  }
  else {
    bke::volume_grid::VolumeGpuShadingParams mat_sh{};
    if (extract_material_overrides(ob, volume, mat_sh)) {
      r_entry.has_bake_shading = true;
      r_entry.has_material_override = true;
      r_entry.bake_shading = mat_sh;
    }
  }
  return true;
}

void pyro_brick_viewport_composite(const Span<PyroBrickViewportEntry> entries,
                                   const View &view,
                                   gpu::Texture *target_color_tx,
                                   gpu::Texture *scene_depth_tx,
                                   const Scene *scene,
                                   const bool alpha_is_transmittance,
                                   const bool reversed_z)
{
  if (entries.is_empty() || !target_color_tx) {
    return;
  }
  const brickfx::Api *api = load_brick_api();
  if (!api) {
    return;
  }
  const int w = GPU_texture_width(target_color_tx);
  const int h = GPU_texture_height(target_color_tx);
  if (w <= 0 || h <= 0) {
    return;
  }

  /* Cap fullscreen raymarch resolution to 1152px max dimension (preserving exact aspect ratio)
   * and bilinearly upscale during composite: keeps 1:1 native detail in normal viewports while
   * cutting 2.5K/4K fullscreen ray count by 4-9x and VRAM by 4x for buttery-smooth playback. */
  constexpr int kMaxRayDim = 1152;
  int rw = w;
  int rh = h;
  const int max_dim = std::max(w, h);
  if (max_dim > kMaxRayDim) {
    const float sc = float(kMaxRayDim) / float(max_dim);
    rw = std::max(64, int(std::round(float(w) * sc)));
    rh = std::max(64, int(std::round(float(h) * sc)));
  }

  SharedViewportTarget &target = get_shared_target();
  if (!target.ensure(api, rw, rh)) {
    return;
  }

  gpu::Shader *comp_sh = get_composite_shader();
  gpu::Batch *fs_batch = get_fullscreen_batch();
  if (!comp_sh || !fs_batch) {
    return;
  }

  /* Save active framebuffer to restore cleanly afterward. */
  gpu::FrameBuffer *prev_fb = GPU_framebuffer_active_get();

  /* Copy & downsample scene depth buffer to uncompressed CUDA-readable R32F storage texture
   * via compute shader (works identically for Vulkan and OpenGL CUDA interop). */
  bool use_depth = false;
  if ((target.vk_interop || target.gl_interop) && target.cuda_depth && target.depth_tx &&
      scene_depth_tx)
  {
    if (gpu::Shader *dcopy_sh = get_depth_copy_shader()) {
      const float d_uv[4] = {float(w) / float(rw), float(h) / float(rh), float(rw), float(rh)};
      GPU_shader_bind(dcopy_sh);
      GPU_shader_uniform_4fv(dcopy_sh, "uv_scale", d_uv);
      GPU_texture_bind_ex(scene_depth_tx, GPUSamplerState::default_sampler(), 0);
      GPU_texture_image_bind(target.depth_tx, 0);
      GPU_compute_dispatch(dcopy_sh, (rw + 15) / 16, (rh + 7) / 8, 1);
      GPU_texture_image_unbind(target.depth_tx);
      GPU_texture_unbind(scene_depth_tx);
      GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS);
      use_depth = true;
    }
  }

  float3 sun_world, sun_color, ambient_color;
  extract_scene_lighting(scene, sun_world, sun_color, ambient_color);

  /* Persistent framebuffer targeting the viewport's color buffer (avoids per-draw alloc/free). */
  if (target.comp_fb == nullptr) {
    target.comp_fb = GPU_framebuffer_create("PyroBrickCompFB");
  }
  gpu::FrameBuffer *comp_fb = target.comp_fb;
  GPUAttachment comp_cfg[2] = {GPU_ATTACHMENT_NONE, GPU_ATTACHMENT_TEXTURE(target_color_tx)};
  GPU_framebuffer_config_array(comp_fb, comp_cfg, 2);

  const float4x4 persinv = view.viewinv() * view.wininv();

  /* Dynamic hot-flash envelope matching Burst512.blend (5.95 -> 4.15 across F6..21). */
  const float frame_f = scene ? float(scene->r.cfra) : 12.0f;
  const float flash_t = std::clamp((frame_f - 6.0f) / 15.0f, 0.0f, 1.0f);
  const float fire_env = 5.95f + (4.15f - 5.95f) * flash_t;

  std::vector<float> cpu_rgba;

  for (const PyroBrickViewportEntry &entry : entries) {
    if (!entry.source) {
      continue;
    }
    const void *brick_handle = entry.source->brick_pool_handle();
    if (!brick_handle) {
      continue;
    }
    float bmin_arr[3] = {}, bmax_arr[3] = {};
    int res = 0;
    float detail = 1.0f;
    if (!entry.source->get_brick_domain(bmin_arr, bmax_arr, res, detail) || res <= 0) {
      continue;
    }
    const float3 bmin(bmin_arr[0], bmin_arr[1], bmin_arr[2]);
    const float3 bmax(bmax_arr[0], bmax_arr[1], bmax_arr[2]);
    const float3 sz = math::max(bmax - bmin, float3(1.0e-4f));

    /* local Z-up -> GTE normalized Y-up [0,1]^3:
     * gx = (lx - bmin.x) / sz.x
     * gy = (lz - bmin.z) / sz.z
     * gz = (bmax.y - ly) / sz.y */
    float4x4 local_to_gte = float4x4::zero();
    local_to_gte[0][0] = 1.0f / sz.x;
    local_to_gte[3][0] = -bmin.x / sz.x;
    local_to_gte[2][1] = 1.0f / sz.z;
    local_to_gte[3][1] = -bmin.z / sz.z;
    local_to_gte[1][2] = -1.0f / sz.y;
    local_to_gte[3][2] = bmax.y / sz.y;
    local_to_gte[3][3] = 1.0f;

    const float4x4 world_to_local = math::invert(entry.ob_to_world);
    const float4x4 ndc_to_domain = local_to_gte * world_to_local * persinv;

    /* Transform sun direction to GTE domain space. */
    const float3 sun_local = math::transform_direction(world_to_local, sun_world);
    float3 sun_gte(sun_local.x / sz.x, sun_local.z / sz.z, -sun_local.y / sz.y);
    const float slen = math::length(sun_gte);
    sun_gte = (slen > 1.0e-6f) ? (sun_gte / slen) : float3(0.8f, 0.5f, -0.3f);

    brickfx::Camera3D cam{};
    cam.w = rw;
    cam.h = rh;
    cam.alpha_is_transmittance = alpha_is_transmittance ? 1 : 0;
    cam.legacy = reversed_z ? 2 : 0;
    std::memcpy(cam.ndc_to_domain, ndc_to_domain.ptr(), sizeof(cam.ndc_to_domain));
    cam.sun[0] = sun_gte.x;
    cam.sun[1] = sun_gte.y;
    cam.sun[2] = sun_gte.z;
    cam.light[0] = sun_color.x;
    cam.light[1] = sun_color.y;
    cam.light[2] = sun_color.z;
    cam.ambient[0] = ambient_color.x;
    cam.ambient[1] = ambient_color.y;
    cam.ambient[2] = ambient_color.z;
    if (entry.has_bake_shading) {
      const bke::volume_grid::VolumeGpuShadingParams &sh = entry.bake_shading;
      cam.light[0] *= sh.light_scale;
      cam.light[1] *= sh.light_scale;
      cam.light[2] *= sh.light_scale;
      cam.ambient[0] *= sh.ambient_scale;
      cam.ambient[1] *= sh.ambient_scale;
      cam.ambient[2] *= sh.ambient_scale;
      cam.smoke[0] = sh.smoke_color[0];
      cam.smoke[1] = sh.smoke_color[1];
      cam.smoke[2] = sh.smoke_color[2];
      cam.density = sh.enable_smoke ? sh.density_scale : 0.0f;
      cam.shadow = sh.enable_smoke ? sh.shadow_density : 0.0f;
      cam.fire = sh.enable_fire ? sh.fire_intensity : 0.0f;
      cam.temp = sh.fire_temp_scale;
      cam.scatter = sh.enable_scatter ? sh.scatter_intensity : 0.0f;
      cam.radius = sh.enable_scatter ? sh.scatter_radius : 0.0f;
      cam.ao = entry.ao;
      cam.steps = sh.steps;
      cam.use_custom_shading = 1;
      cam.fire_source = sh.fire_source;
      cam.fire_color_mode = sh.fire_color_mode;
      cam.density_min = sh.density_min;
      cam.density_max = sh.density_max;
      cam.fire_min = sh.fire_range_min;
      cam.fire_max = sh.fire_range_max;
      cam.fire_sharpness = sh.fire_sharpness;
      cam.scatter_color[0] = sh.scatter_color[0];
      cam.scatter_color[1] = sh.scatter_color[1];
      cam.scatter_color[2] = sh.scatter_color[2];
      std::memcpy(cam.fire_ramp, sh.fire_ramp_rgb, sizeof(cam.fire_ramp));
    }
    else {
      cam.smoke[0] = entry.smoke_color.x;
      cam.smoke[1] = entry.smoke_color.y;
      cam.smoke[2] = entry.smoke_color.z;
      cam.shadow = entry.shadow_density;
      cam.density = entry.density_scale;
      cam.fire = entry.has_material_override ? entry.fire_intensity : fire_env;
      cam.temp = entry.temp_scale;
      cam.scatter = entry.scatter_glow;
      cam.radius = entry.scatter_radius;
      cam.ao = entry.ao;
      cam.steps = entry.steps;
      cam.use_custom_shading = 0;
    }

    bool drawn = false;
#ifdef _WIN32
    if (target.vk_interop && target.cuda_color) {
      if (use_depth && target.depth_tx) {
        gte_vk_prepare_general(target.depth_tx);
      }
      if (gte_vk_handoff(target.color_tx, target.external_timeline, target.last_signal + 1, false))
      {
        if (api->draw_3d(brick_handle,
                         &cam,
                         target.cuda_color,
                         target.last_signal + 1,
                         use_depth ? target.cuda_depth : nullptr,
                         nullptr))
        {
          target.last_signal += 2;
          drawn = gte_vk_handoff(
              target.color_tx, target.external_timeline, target.last_signal, true);
        }
      }
    }
#endif
    if (!drawn && target.gl_interop && target.cuda_color && api->draw_3d_gl) {
      if (api->draw_3d_gl(
              brick_handle, &cam, target.cuda_color, use_depth ? target.cuda_depth : nullptr))
      {
        GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH);
        drawn = true;
      }
    }
    if (!drawn) {
      cpu_rgba.resize(size_t(rw) * size_t(rh) * 4);
      if (api->draw_3d(brick_handle, &cam, nullptr, 0, nullptr, cpu_rgba.data())) {
        GPU_texture_update_sub(
            target.color_tx, GPU_DATA_FLOAT, cpu_rgba.data(), 0, 0, 0, rw, rh, 1);
        drawn = true;
      }
    }

    if (drawn) {
      const float c_uv[4] = {float(rw) / float(w), float(rh) / float(h), float(rw), float(rh)};
      GPU_framebuffer_bind(comp_fb);
      GPU_viewport(0, 0, w, h);
      GPU_depth_test(GPU_DEPTH_NONE);
      GPU_depth_mask(false);
      GPU_face_culling(GPU_CULL_NONE);
      GPU_blend(alpha_is_transmittance ? GPU_BLEND_TRANSPARENCY : GPU_BLEND_ALPHA_PREMULT);
      GPU_shader_bind(comp_sh);
      GPU_shader_uniform_4fv(comp_sh, "uv_scale", c_uv);
      GPU_texture_bind_ex(target.color_tx, GPUSamplerState{GPU_SAMPLER_FILTERING_LINEAR}, 0);
      GPU_batch_set_shader(fs_batch, comp_sh);
      GPU_batch_draw(fs_batch);
      GPU_texture_unbind(target.color_tx);
      GPU_blend(GPU_BLEND_NONE);
    }
  }

  GPUAttachment clear_cfg[2] = {GPU_ATTACHMENT_NONE, GPU_ATTACHMENT_NONE};
  GPU_framebuffer_config_array(comp_fb, clear_cfg, 2);
  if (prev_fb) {
    GPU_framebuffer_bind(prev_fb);
  }
}

void pyro_brick_viewport_free()
{
  get_shared_target().release();
  if (g_fs_batch) {
    GPU_batch_discard(g_fs_batch);
    g_fs_batch = nullptr;
  }
  if (g_comp_sh) {
    GPU_shader_free(g_comp_sh);
    g_comp_sh = nullptr;
  }
  if (g_dcopy_sh) {
    GPU_shader_free(g_dcopy_sh);
    g_dcopy_sh = nullptr;
  }
}

}  // namespace blender::draw
