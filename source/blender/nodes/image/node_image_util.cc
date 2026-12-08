/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* IMAGE_NODES_MVP: image node utilities. */

/** \file
 * \ingroup nodes
 */

#include <optional>

#include "BKE_node.hh"
#include "BKE_node_runtime.hh"

#include "NOD_socket_search_link.hh"

#include "UI_resources.hh"

#include <mutex>
#include <string>

#include "BLI_hash.hh"
#include "BLI_map.hh"

#include "GPU_compute.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"

#include "gpu_shader_create_info.hh"

#include "node_image_util.hh"

namespace blender {

bool img_node_poll_default(const bke::bNodeType * /*ntype*/,
                           const bNodeTree *ntree,
                           const char **r_disabled_hint)
{
  if (!STREQ(ntree->idname, "ImageNodeTree")) {
    *r_disabled_hint = RPT_("Not an image node tree");
    return false;
  }
  return true;
}

static int img_node_ui_icon(const UString &idname)
{
  /* Match the GTE Python add-on's bl_icon where there is a counterpart. */
  if (idname == "ImageNodeViewer"_ustr) {
    return ICON_RESTRICT_VIEW_OFF;
  }
  if (idname == "ImageNodeFileOutput"_ustr) {
    return ICON_OUTPUT;
  }
  if (idname == "ImageNodeBakeImage"_ustr) {
    return ICON_FILE_IMAGE;
  }
  if (idname == "ImageNodePaint"_ustr) {
    return ICON_BRUSH_DATA;
  }
  if (idname == "ImageNodeCameraView"_ustr) {
    return ICON_CAMERA_DATA;
  }
  if (idname == "ImageNodeSceneTime"_ustr || idname == "ImageNodeSceneFrame"_ustr) {
    return ICON_TIME;
  }
  if (idname == "ImageNodeFFT"_ustr) {
    return ICON_IPO_ELASTIC;
  }
  if (idname == "ImageNodeShaderToy"_ustr || idname == "ImageNodeWrangle"_ustr) {
    return ICON_SCRIPT;
  }
  if (idname == "ImageNodePyroSimInput"_ustr || idname == "ImageNodePyroSimOutput"_ustr ||
      idname == "ImageNodeFlowSimInput"_ustr || idname == "ImageNodeFlowSimOutput"_ustr)
  {
    return ICON_MOD_FLUIDSIM;
  }
  if (idname == "ImageNodeReactionDiffusionInput"_ustr ||
      idname == "ImageNodeReactionDiffusionOutput"_ustr ||
      idname == "ImageNodeRippleInput"_ustr || idname == "ImageNodeRippleOutput"_ustr)
  {
    return ICON_MOD_WAVE;
  }
  if (idname == "ImageNodeRasterizeGeometry"_ustr || idname == "ImageNodeGeoSDF"_ustr) {
    return ICON_MESH_DATA;
  }
  if (idname == "ImageNodeImportGeo"_ustr) {
    return ICON_IMPORT;
  }
  if (idname == "ImageNodeImportPoints"_ustr) {
    return ICON_POINTCLOUD_DATA;
  }
  if (idname == "ImageNodePointStamp"_ustr) {
    return ICON_PARTICLE_POINT;
  }
  if (idname == "ImageNodeSDFShape"_ustr) {
    return ICON_MESH_ICOSPHERE;
  }
  if (idname == "ImageNodeFractalPrimitive"_ustr) {
    return ICON_TEXTURE;
  }
  if (idname == "ImageNodeSampleAtPixel"_ustr) {
    return ICON_EYEDROPPER;
  }
  if (idname == "ImageNodeWriteAtPixel"_ustr) {
    return ICON_MOD_DATA_TRANSFER;
  }
  if (idname == "ImageNodeIslandUV"_ustr) {
    return ICON_UV;
  }
  if (idname == "ImageNodeIslandPadding"_ustr) {
    return ICON_MOD_EDGESPLIT;
  }
  if (idname == "ImageNodeHistogram"_ustr) {
    return ICON_SEQ_HISTOGRAM;
  }
  if (idname == "ImageNodeHeightToNormal"_ustr) {
    return ICON_NORMALS_VERTEX;
  }
  if (idname == "ImageNodeNormalToHeight"_ustr) {
    return ICON_NORMALS_FACE;
  }
  if (idname == "ImageNodeDivergence"_ustr) {
    return ICON_FORCE_FORCE;
  }
  if (idname == "ImageNodeGradient"_ustr) {
    return ICON_IPO_LINEAR;
  }
  if (idname == "ImageNodeFlip"_ustr) {
    return ICON_MOD_MIRROR;
  }
  if (idname == "ImageNodeBrightContrast"_ustr) {
    return ICON_IMAGE_RGB;
  }
  return ICON_NODE;
}

void img_node_type_base(bke::bNodeType *ntype,
                        UString idname,
                        const std::optional<int16_t> legacy_type)
{
  bke::node_type_base(*ntype, idname, legacy_type);

  ntype->poll = img_node_poll_default;
  ntype->insert_link = node_insert_link_default;
  ntype->gather_link_search_ops = nodes::search_link_ops_for_basic_node;
  ntype->ui_icon = img_node_ui_icon(idname);
}

static std::mutex &gte_compute_shader_mutex()
{
  static std::mutex mutex;
  return mutex;
}

static Map<uint64_t, gpu::Shader *> &gte_compute_shader_cache()
{
  static Map<uint64_t, gpu::Shader *> cache;
  return cache;
}

gpu::Shader *gte_cached_compute_shader(const StringRef key_str,
                                       const FunctionRef<gpu::Shader *()> build)
{
  const uint64_t key = get_default_hash(key_str);
  std::lock_guard lock(gte_compute_shader_mutex());
  if (gpu::Shader **cached = gte_compute_shader_cache().lookup_ptr(key)) {
    return *cached;
  }
  gpu::Shader *shader = build();
  if (shader != nullptr) {
    gte_compute_shader_cache().add(key, shader);
  }
  return shader;
}

void gte_free_compute_shader_cache()
{
  std::lock_guard lock(gte_compute_shader_mutex());
  for (gpu::Shader *shader : gte_compute_shader_cache().values()) {
    if (shader != nullptr) {
      GPU_shader_free(shader);
    }
  }
  gte_compute_shader_cache().clear();
}

uint32_t gte_gpu_ccl_compact(gpu::StorageBuf *keys_ssbo,
                             gpu::StorageBuf *labels_ssbo,
                             const int2 size,
                             const bool use_diagonals)
{
  if (size.x <= 0 || size.y <= 0) {
    return 0;
  }
  const int gx = (size.x + 15) / 16;
  const int gy = (size.y + 15) / 16;

  gpu::Shader *init_sh = gte_cached_compute_shader("gte_ccl_init", []() -> gpu::Shader * {
    using namespace blender::gpu::shader;
    ShaderCreateInfo info("pyGPU_Shader");
    info.local_group_size(16, 16);
    info.push_constant(Type::int2_t, "sz");
    info.storage_buf(0, Qualifier::read, "uint", "keys[]");
    info.storage_buf(1, Qualifier::write, "uint", "parent[]");
    info.compute_source_generated = R"GLSL(
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= sz.x || p.y >= sz.y) { return; }
  uint idx = uint(p.y * sz.x + p.x);
  parent[idx] = (keys[idx] != 0u) ? idx : 0xFFFFFFFFu;
}
)GLSL";
    return GPU_shader_create_from_info_python(
        reinterpret_cast<const GPUShaderCreateInfo *>(&info));
  });

  const std::string hook_key = use_diagonals ? "gte_ccl_hook_8" : "gte_ccl_hook_4";
  gpu::Shader *hook_sh = gte_cached_compute_shader(hook_key, [&]() -> gpu::Shader * {
    using namespace blender::gpu::shader;
    ShaderCreateInfo info("pyGPU_Shader");
    info.local_group_size(16, 16);
    info.push_constant(Type::int2_t, "sz");
    info.storage_buf(0, Qualifier::read, "uint", "keys[]");
    info.storage_buf(1, Qualifier::read_write, "uint", "parent[]");
    info.storage_buf(2, Qualifier::read_write, "uint", "changed[]");
    std::string src = R"GLSL(
uint find_root(uint x)
{
  while (true) {
    uint p = parent[x];
    if (p == x) { return x; }
    x = p;
  }
}
void try_union(uint a, uint b, uint ka)
{
  if (keys[b] != ka) { return; }
  uint ra = find_root(a);
  uint rb = find_root(b);
  if (ra != rb) {
    uint hi = max(ra, rb);
    uint lo = min(ra, rb);
    atomicMin(parent[hi], lo);
    changed[0] = 1u;
  }
}
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= sz.x || p.y >= sz.y) { return; }
  uint idx = uint(p.y * sz.x + p.x);
  uint k = keys[idx];
  if (k == 0u) { return; }
  if (p.x + 1 < sz.x) { try_union(idx, idx + 1u, k); }
  if (p.y + 1 < sz.y) { try_union(idx, idx + uint(sz.x), k); }
)GLSL";
    if (use_diagonals) {
      src += "  if (p.x + 1 < sz.x && p.y + 1 < sz.y) { try_union(idx, idx + uint(sz.x) + 1u, k); }\n"
             "  if (p.x > 0 && p.y + 1 < sz.y) { try_union(idx, idx + uint(sz.x) - 1u, k); }\n";
    }
    src += "}\n";
    info.compute_source_generated = src;
    return GPU_shader_create_from_info_python(
        reinterpret_cast<const GPUShaderCreateInfo *>(&info));
  });

  gpu::Shader *comp_sh = gte_cached_compute_shader("gte_ccl_compress", []() -> gpu::Shader * {
    using namespace blender::gpu::shader;
    ShaderCreateInfo info("pyGPU_Shader");
    info.local_group_size(16, 16);
    info.push_constant(Type::int2_t, "sz");
    info.storage_buf(0, Qualifier::read_write, "uint", "parent[]");
    info.compute_source_generated = R"GLSL(
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= sz.x || p.y >= sz.y) { return; }
  uint idx = uint(p.y * sz.x + p.x);
  uint r = parent[idx];
  if (r == 0xFFFFFFFFu) { return; }
  while (parent[r] != r) { r = parent[r]; }
  parent[idx] = r;
}
)GLSL";
    return GPU_shader_create_from_info_python(
        reinterpret_cast<const GPUShaderCreateInfo *>(&info));
  });

  gpu::Shader *mark_sh = gte_cached_compute_shader("gte_ccl_mark", []() -> gpu::Shader * {
    using namespace blender::gpu::shader;
    ShaderCreateInfo info("pyGPU_Shader");
    info.local_group_size(16, 16);
    info.push_constant(Type::int2_t, "sz");
    info.storage_buf(0, Qualifier::read, "uint", "parent[]");
    info.storage_buf(1, Qualifier::write, "uint", "compact[]");
    info.storage_buf(2, Qualifier::read_write, "uint", "counter[]");
    info.compute_source_generated = R"GLSL(
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= sz.x || p.y >= sz.y) { return; }
  uint idx = uint(p.y * sz.x + p.x);
  if (parent[idx] == idx) {
    compact[idx] = atomicAdd(counter[0], 1u) + 1u;
  }
}
)GLSL";
    return GPU_shader_create_from_info_python(
        reinterpret_cast<const GPUShaderCreateInfo *>(&info));
  });

  gpu::Shader *remap_sh = gte_cached_compute_shader("gte_ccl_remap", []() -> gpu::Shader * {
    using namespace blender::gpu::shader;
    ShaderCreateInfo info("pyGPU_Shader");
    info.local_group_size(16, 16);
    info.push_constant(Type::int2_t, "sz");
    info.storage_buf(0, Qualifier::read_write, "uint", "parent[]");
    info.storage_buf(1, Qualifier::read, "uint", "compact[]");
    info.compute_source_generated = R"GLSL(
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= sz.x || p.y >= sz.y) { return; }
  uint idx = uint(p.y * sz.x + p.x);
  uint r = parent[idx];
  if (r != 0xFFFFFFFFu) {
    parent[idx] = compact[r] - 1u;
  }
}
)GLSL";
    return GPU_shader_create_from_info_python(
        reinterpret_cast<const GPUShaderCreateInfo *>(&info));
  });

  if (!init_sh || !hook_sh || !comp_sh || !mark_sh || !remap_sh) {
    return 0;
  }

  /* 1. Initialize parent[] from keys[]. */
  GPU_shader_bind(init_sh);
  GPU_shader_uniform_2iv(init_sh, "sz", size);
  GPU_storagebuf_bind(keys_ssbo, 0);
  GPU_storagebuf_bind(labels_ssbo, 1);
  GPU_compute_dispatch(init_sh, gx, gy, 1);
  GPU_storagebuf_unbind(keys_ssbo);
  GPU_storagebuf_unbind(labels_ssbo);
  GPU_shader_unbind();
  GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

  /* 2. Hook + Compress until convergence. */
  gpu::StorageBuf *changed_ssbo = GPU_storagebuf_create_ex(
      sizeof(uint32_t), nullptr, GPU_USAGE_DYNAMIC, "gte_ccl_changed");
  for (int iter = 0; iter < 64; iter++) {
    GPU_storagebuf_clear_to_zero(changed_ssbo);
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

    GPU_shader_bind(hook_sh);
    GPU_shader_uniform_2iv(hook_sh, "sz", size);
    GPU_storagebuf_bind(keys_ssbo, 0);
    GPU_storagebuf_bind(labels_ssbo, 1);
    GPU_storagebuf_bind(changed_ssbo, 2);
    GPU_compute_dispatch(hook_sh, gx, gy, 1);
    GPU_storagebuf_unbind(changed_ssbo);
    GPU_storagebuf_unbind(labels_ssbo);
    GPU_storagebuf_unbind(keys_ssbo);
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

    GPU_shader_bind(comp_sh);
    GPU_shader_uniform_2iv(comp_sh, "sz", size);
    GPU_storagebuf_bind(labels_ssbo, 0);
    GPU_compute_dispatch(comp_sh, gx, gy, 1);
    GPU_storagebuf_unbind(labels_ssbo);
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_BUFFER_UPDATE);

    uint32_t changed_val = 0;
    GPU_storagebuf_read(changed_ssbo, &changed_val);
    if (changed_val == 0u) {
      break;
    }
  }
  GPU_storagebuf_free(changed_ssbo);

  /* 3. Compact root IDs into dense 0..num_regions-1. */
  const size_t n_bytes = size_t(size.x) * size_t(size.y) * sizeof(uint32_t);
  gpu::StorageBuf *compact_ssbo = GPU_storagebuf_create_ex(
      n_bytes, nullptr, GPU_USAGE_DEVICE_ONLY, "gte_ccl_compact");
  gpu::StorageBuf *counter_ssbo = GPU_storagebuf_create_ex(
      sizeof(uint32_t), nullptr, GPU_USAGE_DYNAMIC, "gte_ccl_counter");
  GPU_storagebuf_clear_to_zero(compact_ssbo);
  GPU_storagebuf_clear_to_zero(counter_ssbo);
  GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

  GPU_shader_bind(mark_sh);
  GPU_shader_uniform_2iv(mark_sh, "sz", size);
  GPU_storagebuf_bind(labels_ssbo, 0);
  GPU_storagebuf_bind(compact_ssbo, 1);
  GPU_storagebuf_bind(counter_ssbo, 2);
  GPU_compute_dispatch(mark_sh, gx, gy, 1);
  GPU_storagebuf_unbind(counter_ssbo);
  GPU_storagebuf_unbind(compact_ssbo);
  GPU_storagebuf_unbind(labels_ssbo);
  GPU_shader_unbind();
  GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_BUFFER_UPDATE);

  uint32_t num_regions = 0;
  GPU_storagebuf_read(counter_ssbo, &num_regions);
  GPU_storagebuf_free(counter_ssbo);

  if (num_regions > 0u) {
    GPU_shader_bind(remap_sh);
    GPU_shader_uniform_2iv(remap_sh, "sz", size);
    GPU_storagebuf_bind(labels_ssbo, 0);
    GPU_storagebuf_bind(compact_ssbo, 1);
    GPU_compute_dispatch(remap_sh, gx, gy, 1);
    GPU_storagebuf_unbind(compact_ssbo);
    GPU_storagebuf_unbind(labels_ssbo);
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
  }
  GPU_storagebuf_free(compact_ssbo);
  return num_regions;
}

}  // namespace blender
