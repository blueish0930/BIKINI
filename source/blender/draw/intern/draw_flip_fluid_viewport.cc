/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "draw_flip_fluid_viewport.hh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
#include "DNA_pointcloud_types.h"
#include "DNA_scene_types.h"
#include "DNA_world_types.h"

#include "BKE_material.hh"
#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"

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

struct FlipRetirePair {
  void (*unmap_color)(void *) = nullptr;
  void (*unmap_depth)(void *) = nullptr;
  void *cuda_color = nullptr;
  void *cuda_depth = nullptr;
};

static void unmap_flip_retire_pair(void *ptr)
{
  auto *pair = static_cast<FlipRetirePair *>(ptr);
  if (!pair) {
    return;
  }
  if (pair->cuda_depth && pair->unmap_depth) {
    pair->unmap_depth(pair->cuda_depth);
  }
  if (pair->cuda_color && pair->unmap_color) {
    pair->unmap_color(pair->cuda_color);
  }
  delete pair;
}

struct SharedFlipViewportTarget {
  bke::PointCloudGpuInteropOps ops{};
  int w = 0;
  int h = 0;
  gpu::Texture *color_tx = nullptr;
  gpu::Texture *depth_tx = nullptr;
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
    if (vk_interop && external_timeline) {
      if (has_ctx) {
        auto *pair = new FlipRetirePair{
            ops.vk_unmap_color, ops.vk_unmap_depth, cuda_color, cuda_depth};
        gte_vk_retire(external_timeline, pair, unmap_flip_retire_pair);
        cuda_color = nullptr;
        cuda_depth = nullptr;
      }
      external_timeline = 0;
    }
#endif
    if (gl_interop && ops.gl_unmap_image) {
      if (cuda_depth) {
        ops.gl_unmap_image(cuda_depth);
        cuda_depth = nullptr;
      }
      if (cuda_color) {
        ops.gl_unmap_image(cuda_color);
        cuda_color = nullptr;
      }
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

  bool ensure(const bke::PointCloudGpuInteropOps &in_ops, const int width, const int height)
  {
    if (width <= 0 || height <= 0) {
      return false;
    }
#ifdef _WIN32
    const bool want_vk = (GPU_backend_get_type() == GPU_BACKEND_VULKAN &&
                          !std::getenv("BLENDER_FLIP_DISABLE_VK_INTEROP") &&
                          in_ops.vk_map_color != nullptr &&
                          gte_vk_export(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));
#else
    const bool want_vk = false;
#endif
    const bool want_gl = (GPU_backend_get_type() == GPU_BACKEND_OPENGL &&
                          !std::getenv("BLENDER_FLIP_DISABLE_GL_INTEROP") &&
                          in_ops.gl_map_image != nullptr);
    const int alloc_w = (want_vk || want_gl) ? next_pow2_min256(width) : width;
    const int alloc_h = (want_vk || want_gl) ? next_pow2_min256(height) : height;
    if (w >= alloc_w && h >= alloc_h && color_tx != nullptr) {
      return true;
    }
    const int next_w = std::max(w, alloc_w);
    const int next_h = std::max(h, alloc_h);
    release();
    ops = in_ops;
    w = next_w;
    h = next_h;

#ifdef _WIN32
    if (want_vk) {
      color_tx = GPU_texture_create_2d("FlipFluidViewportColor",
                                       w,
                                       h,
                                       1,
                                       gpu::TextureFormat::SFLOAT_16_16_16_16,
                                       GPU_TEXTURE_USAGE_GENERAL | GPU_TEXTURE_USAGE_MEMORY_EXPORT,
                                       nullptr);
      uint64_t handle = 0, bytes = 0, nt = 0;
      unsigned char uuid[16] = {};
      if (color_tx && gte_vk_export(color_tx, &handle, &bytes, uuid, &external_timeline, &nt)) {
        cuda_color = ops.vk_map_color(handle, bytes, uuid, w, h, 16, nt);
        CloseHandle(HANDLE(nt));
        CloseHandle(HANDLE(handle));
      }
      if (cuda_color) {
        vk_interop = true;
        depth_tx = GPU_texture_create_2d("FlipFluidViewportDepth",
                                         w,
                                         h,
                                         1,
                                         gpu::TextureFormat::SFLOAT_32,
                                         GPU_TEXTURE_USAGE_GENERAL |
                                             GPU_TEXTURE_USAGE_MEMORY_EXPORT,
                                         nullptr);
        uint64_t dhandle = 0, dbytes = 0;
        unsigned char duuid[16] = {};
        if (depth_tx && ops.vk_map_depth &&
            gte_vk_export_memory_only(depth_tx, &dhandle, &dbytes, duuid))
        {
          cuda_depth = ops.vk_map_depth(dhandle, dbytes, duuid, w, h);
          CloseHandle(HANDLE(dhandle));
        }
        if (!cuda_depth && depth_tx) {
          GPU_texture_free(depth_tx);
          depth_tx = nullptr;
        }
        return true;
      }
      release();
      ops = in_ops;
      w = width;
      h = height;
    }
#endif
    if (want_gl) {
      color_tx = GPU_texture_create_2d("FlipFluidViewportColorGL",
                                       w,
                                       h,
                                       1,
                                       gpu::TextureFormat::SFLOAT_16_16_16_16,
                                       GPU_TEXTURE_USAGE_GENERAL,
                                       nullptr);
      const uint32_t gl_col_id = color_tx ? gte_gl_texture_id(color_tx) : 0;
      if (gl_col_id != 0) {
        cuda_color = ops.gl_map_image(gl_col_id, 16, 0);
      }
      if (cuda_color) {
        gl_interop = true;
        depth_tx = GPU_texture_create_2d("FlipFluidViewportDepthGL",
                                         w,
                                         h,
                                         1,
                                         gpu::TextureFormat::SFLOAT_32,
                                         GPU_TEXTURE_USAGE_GENERAL,
                                         nullptr);
        const uint32_t gl_dep_id = depth_tx ? gte_gl_texture_id(depth_tx) : 0;
        if (gl_dep_id != 0) {
          cuda_depth = ops.gl_map_image(gl_dep_id, 32, 1);
        }
        if (!cuda_depth && depth_tx) {
          GPU_texture_free(depth_tx);
          depth_tx = nullptr;
        }
        return true;
      }
      release();
      ops = in_ops;
      w = width;
      h = height;
    }
    /* CPU staging fallback. */
    color_tx = GPU_texture_create_2d("FlipFluidViewportColorCPU",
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
};

static SharedFlipViewportTarget &get_shared_flip_target()
{
  static SharedFlipViewportTarget target;
  return target;
}

static gpu::Shader *g_flip_comp_sh = nullptr;
static gpu::Shader *g_flip_dcopy_sh = nullptr;
static gpu::Batch *g_flip_fs_batch = nullptr;
static gpu::FrameBuffer *g_flip_comp_fb = nullptr;
static gpu::Texture *g_flip_comp_fb_tx = nullptr;

static gpu::Shader *get_flip_composite_shader()
{
  if (!g_flip_comp_sh) {
    g_flip_comp_sh = GPU_shader_create_from_info_name("draw_pyro_composite");
  }
  return g_flip_comp_sh;
}

static gpu::Shader *get_flip_depth_copy_shader()
{
  if (!g_flip_dcopy_sh) {
    g_flip_dcopy_sh = GPU_shader_create_from_info_name("draw_pyro_depth_copy");
  }
  return g_flip_dcopy_sh;
}

static gpu::Batch *get_flip_fullscreen_batch()
{
  if (!g_flip_fs_batch) {
    static GPUVertFormat format = {0};
    if (format.attr_len == 0) {
      GPU_vertformat_attr_add(&format, "dummy", gpu::VertAttrType::SFLOAT_32);
    }
    gpu::VertBuf *vbo = GPU_vertbuf_create_with_format(format);
    GPU_vertbuf_data_alloc(*vbo, 3);
    g_flip_fs_batch = GPU_batch_create_ex(GPU_PRIM_TRIS, vbo, nullptr, GPU_BATCH_OWNS_VBO);
  }
  return g_flip_fs_batch;
}

static void extract_flip_scene_lighting(const Scene *scene,
                                        float3 &r_sun_dir_world,
                                        float3 &r_sun_color,
                                        float3 &r_ambient_color)
{
  r_sun_dir_world = math::normalize(float3(0.55f, -0.45f, 0.72f));
  r_sun_color = float3(1.15f, 1.12f, 1.06f);
  r_ambient_color = float3(0.28f, 0.34f, 0.42f);

  const DRWContext *draw_ctx = DRW_context_get();
  Depsgraph *dg = draw_ctx ? draw_ctx->depsgraph : nullptr;
  if (dg != nullptr) {
    bool found_sun = false;
    float best_energy = 0.0f;
    DEGObjectIterSettings deg_iter_settings{};
    deg_iter_settings.depsgraph = dg;
    deg_iter_settings.flags = DEG_ITER_OBJECT_FLAG_LINKED_DIRECTLY | DEG_ITER_OBJECT_FLAG_VISIBLE;
    DEG_OBJECT_ITER_BEGIN (&deg_iter_settings, ob) {
      if (ob->type == OB_LAMP && ob->data != nullptr) {
        const Light *la = id_cast<const Light *>(ob->data);
        if (la->energy <= 1.0e-4f) {
          continue;
        }
        if (la->type == LA_SUN) {
          const float4x4 &m = ob->object_to_world();
          float3 to_sun = float3(m[2][0], m[2][1], m[2][2]);
          const float l = math::length(to_sun);
          if (l > 1.0e-5f) {
            r_sun_dir_world = to_sun / l;
          }
          const float intensity = std::clamp(la->energy * 0.45f, 0.5f, 3.0f);
          r_sun_color = float3(la->r, la->g, la->b) * intensity;
          found_sun = true;
          break;
        }
        if (!found_sun && ELEM(la->type, LA_AREA, LA_SPOT, LA_LOCAL) && la->energy > best_energy) {
          const float4x4 &m = ob->object_to_world();
          float3 dir = (la->type == LA_LOCAL) ? float3(m[3][0], m[3][1], m[3][2]) :
                                                float3(m[2][0], m[2][1], m[2][2]);
          const float l = math::length(dir);
          if (l > 1.0e-5f) {
            r_sun_dir_world = dir / l;
            const float intensity = std::clamp(la->energy * 0.03f, 0.6f, 2.5f);
            r_sun_color = float3(la->r, la->g, la->b) * intensity;
            best_energy = la->energy;
          }
        }
      }
    }
    DEG_OBJECT_ITER_END;
  }

  if (scene && scene->world) {
    const World *w = scene->world;
    const float3 wcol(w->horr, w->horg, w->horb);
    const float lum = wcol.x * 0.2126f + wcol.y * 0.7152f + wcol.z * 0.0722f;
    if (lum > 0.05f) {
      r_ambient_color = math::max(r_ambient_color, wcol * 0.55f);
    }
  }
}

static bool read_flip_node_float(const bNode &node, const UString name, float &r_val)
{
  if (const bNodeSocket *s = bke::node_find_socket(node, SOCK_IN, name)) {
    if (!s->link && s->default_value) {
      r_val = static_cast<const bNodeSocketValueFloat *>(s->default_value)->value;
      return true;
    }
  }
  return false;
}

static bool read_flip_node_rgba(const bNode &node, const UString name, float3 &r_col)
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

static bool extract_flip_material_override(Object *ob,
                                           const PointCloud &pc,
                                           FlipFluidViewportEntry &r_entry)
{
  const Material *mat = (pc.totcol > 0 && pc.mat != nullptr && pc.mat[0] != nullptr) ?
                            pc.mat[0] :
                            BKE_object_material_get(ob, 1);
  if (!mat) {
    return false;
  }
  if (mat->nodetree) {
    for (const bNode *node : mat->nodetree->all_nodes()) {
      if (node->type_legacy == SH_NODE_BSDF_PRINCIPLED) {
        float3 col(0.14f, 0.52f, 0.88f);
        if (read_flip_node_rgba(*node, "Base Color"_ustr, col)) {
          r_entry.base_color = col;
        }
        float rough = 0.08f;
        if (read_flip_node_float(*node, "Roughness"_ustr, rough)) {
          r_entry.roughness = rough;
        }
        float trans = 0.85f;
        if (read_flip_node_float(*node, "Transmission Weight"_ustr, trans)) {
          r_entry.transmission = trans;
        }
        float ior = 1.333f;
        if (read_flip_node_float(*node, "IOR"_ustr, ior)) {
          r_entry.ior = ior;
        }
        r_entry.has_material_override = true;
        return true;
      }
      if (node->type_legacy == SH_NODE_BSDF_GLASS) {
        float3 col(0.75f, 0.90f, 1.0f);
        if (read_flip_node_rgba(*node, "Color"_ustr, col)) {
          r_entry.base_color = col;
        }
        float rough = 0.05f;
        if (read_flip_node_float(*node, "Roughness"_ustr, rough)) {
          r_entry.roughness = rough;
        }
        float ior = 1.333f;
        if (read_flip_node_float(*node, "IOR"_ustr, ior)) {
          r_entry.ior = ior;
        }
        r_entry.transmission = 0.95f;
        r_entry.has_material_override = true;
        return true;
      }
    }
  }
  r_entry.base_color = float3(mat->r, mat->g, mat->b);
  r_entry.roughness = mat->roughness;
  r_entry.has_material_override = true;
  return true;
}

}  // namespace

bool flip_fluid_try_extract(Object *ob,
                            FlipFluidViewportEntry &r_entry,
                            const bool /*prefer_material*/)
{
  if (!ob || ob->type != OB_POINTCLOUD ||
      std::getenv("BLENDER_FLIP_DISABLE_DIRECT_VIEWPORT") != nullptr)
  {
    return false;
  }
  const PointCloud &pc = DRW_object_get_data_for_drawing<PointCloud>(*ob);
  if (!pc.runtime || !pc.runtime->gpu_display_source) {
    return false;
  }
  /* Only hijack drawing when this is a zero-copy GPU-resident FLIP PointCloud (`totpoint == 0`).
   * If CPU points were explicitly built (e.g. modified by downstream CPU GN), let Blender draw them
   * natively so custom CPU edits are always reflected. */
  if (pc.totpoint > 0) {
    return false;
  }
  r_entry = FlipFluidViewportEntry{};
  r_entry.source = pc.runtime->gpu_display_source;
  r_entry.ob_to_world = ob->object_to_world();
  const char *mode_env = std::getenv("BLENDER_FLIP_VIEWPORT_MODE");
  if (mode_env != nullptr && std::strcmp(mode_env, "particles") == 0) {
    r_entry.smooth_surface = false;
  }
  extract_flip_material_override(ob, pc, r_entry);
  return true;
}

void flip_fluid_viewport_composite(const Span<FlipFluidViewportEntry> entries,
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
  const int w = GPU_texture_width(target_color_tx);
  const int h = GPU_texture_height(target_color_tx);
  if (w <= 0 || h <= 0) {
    return;
  }

  constexpr int kMaxDim = 1280;
  int rw = w;
  int rh = h;
  const int max_dim = std::max(w, h);
  if (max_dim > kMaxDim) {
    const float sc = float(kMaxDim) / float(max_dim);
    rw = std::max(64, int(std::round(float(w) * sc)));
    rh = std::max(64, int(std::round(float(h) * sc)));
  }

  bke::PointCloudGpuInteropOps ops{};
  for (const FlipFluidViewportEntry &e : entries) {
    if (e.source) {
      ops = e.source->get_interop_ops();
      break;
    }
  }

  SharedFlipViewportTarget &target = get_shared_flip_target();
  if (!target.ensure(ops, rw, rh)) {
    return;
  }

  gpu::Shader *comp_sh = get_flip_composite_shader();
  gpu::Batch *fs_batch = get_flip_fullscreen_batch();
  if (!comp_sh || !fs_batch) {
    return;
  }

  gpu::FrameBuffer *prev_fb = GPU_framebuffer_active_get();

  /* Copy & downsample scene depth buffer to uncompressed R32F CUDA-readable texture. */
  bool use_depth = false;
  if ((target.vk_interop || target.gl_interop) && target.cuda_depth && target.depth_tx &&
      scene_depth_tx)
  {
    if (gpu::Shader *dcopy_sh = get_flip_depth_copy_shader()) {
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
  extract_flip_scene_lighting(scene, sun_world, sun_color, ambient_color);
  const float3 sun_view = math::normalize(math::transform_direction(view.viewmat(), sun_world));

  if (!g_flip_comp_fb) {
    g_flip_comp_fb = GPU_framebuffer_create("FlipFluidCompFB");
    g_flip_comp_fb_tx = nullptr;
  }
  if (g_flip_comp_fb_tx != target_color_tx) {
    GPUAttachment comp_cfg[2] = {GPU_ATTACHMENT_NONE, GPU_ATTACHMENT_TEXTURE(target_color_tx)};
    GPU_framebuffer_config_array(g_flip_comp_fb, comp_cfg, 2);
    g_flip_comp_fb_tx = target_color_tx;
  }
  gpu::FrameBuffer *comp_fb = g_flip_comp_fb;

  std::vector<float> cpu_rgba;

  for (const FlipFluidViewportEntry &entry : entries) {
    if (!entry.source) {
      continue;
    }
    bke::PointCloudGpuDisplayDesc desc{};
    if (!entry.source->get_desc(desc) || desc.particle_count <= 0) {
      continue;
    }

    const float4x4 ob_to_view = view.viewmat() * entry.ob_to_world;
    const float4x4 &proj = view.winmat();
    const float4x4 &inv_proj = view.wininv();

    bke::PointCloudGpuViewportCamera cam{};
    cam.w = rw;
    cam.h = rh;
    std::memcpy(cam.view_mat, ob_to_view.ptr(), sizeof(cam.view_mat));
    std::memcpy(cam.proj_mat, proj.ptr(), sizeof(cam.proj_mat));
    std::memcpy(cam.inv_proj_mat, inv_proj.ptr(), sizeof(cam.inv_proj_mat));
    cam.sun_dir_view[0] = sun_view.x;
    cam.sun_dir_view[1] = sun_view.y;
    cam.sun_dir_view[2] = sun_view.z;
    cam.sun_color[0] = sun_color.x;
    cam.sun_color[1] = sun_color.y;
    cam.sun_color[2] = sun_color.z;
    cam.ambient_color[0] = ambient_color.x;
    cam.ambient_color[1] = ambient_color.y;
    cam.ambient_color[2] = ambient_color.z;
    cam.base_color[0] = entry.base_color.x;
    cam.base_color[1] = entry.base_color.y;
    cam.base_color[2] = entry.base_color.z;
    cam.roughness = entry.roughness;
    cam.transmission = entry.transmission;
    cam.ior = entry.ior;
    cam.particle_radius = desc.particle_radius;
    cam.viscosity = desc.viscosity;
    cam.has_material_override = entry.has_material_override;
    cam.alpha_is_transmittance = alpha_is_transmittance;
    cam.reversed_z = reversed_z;
    cam.smooth_surface = entry.smooth_surface;

    bool drawn = false;
#ifdef _WIN32
    if (target.vk_interop && target.cuda_color) {
      if (use_depth && target.depth_tx) {
        gte_vk_prepare_general(target.depth_tx);
      }
      if (gte_vk_handoff(target.color_tx, target.external_timeline, target.last_signal + 1, false))
      {
        if (entry.source->draw_viewport_vk(
                cam, target.cuda_color, target.last_signal + 1, use_depth ? target.cuda_depth : nullptr))
        {
          target.last_signal += 2;
          drawn = gte_vk_handoff(
              target.color_tx, target.external_timeline, target.last_signal, true);
        }
      }
    }
#endif
    if (!drawn && target.gl_interop && target.cuda_color) {
      if (entry.source->draw_viewport_gl(
              cam, target.cuda_color, use_depth ? target.cuda_depth : nullptr))
      {
        GPU_memory_barrier(GPU_BARRIER_TEXTURE_FETCH);
        drawn = true;
      }
    }
    if (!drawn) {
      cpu_rgba.resize(size_t(rw) * size_t(rh) * 4);
      if (entry.source->draw_viewport_cpu(cam, cpu_rgba.data())) {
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

  if (prev_fb) {
    GPU_framebuffer_bind(prev_fb);
  }
}

void flip_fluid_viewport_free()
{
  get_shared_flip_target().release();
  if (g_flip_comp_fb) {
    GPU_framebuffer_free(g_flip_comp_fb);
    g_flip_comp_fb = nullptr;
    g_flip_comp_fb_tx = nullptr;
  }
  if (g_flip_fs_batch) {
    GPU_batch_discard(g_flip_fs_batch);
    g_flip_fs_batch = nullptr;
  }
  if (g_flip_comp_sh) {
    GPU_shader_free(g_flip_comp_sh);
    g_flip_comp_sh = nullptr;
  }
  if (g_flip_dcopy_sh) {
    GPU_shader_free(g_flip_dcopy_sh);
    g_flip_dcopy_sh = nullptr;
  }
}

}  // namespace blender::draw
