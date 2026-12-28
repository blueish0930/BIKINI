/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Image Process: Cache — mirrors Geometry Nodes' Bake node with freely addable multi-socket
 * Input+Output pairs, expanded Animation / Still mode toggle, Bake + Delete Bake controls,
 * Bake Items UIList + Custom Frame Range sidebar, extra info header status, and Timeline purple
 * cache bar integration. */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fmt/format.h>
#include <limits>
#include <mutex>
#include <optional>
#include <string>

#include "BLI_array.hh"
#include "BLI_listbase.hh"
#include "BLI_map.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_set.hh"
#include "BLI_string.hh"
#include "BLI_string_ref.hh"
#include "BLI_string_utf8.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "MEM_guardedalloc.h"

#include "DNA_node_types.h"
#include "DNA_scene_types.h"
#include "DNA_space_types.h"

#include "BKE_context.hh"
#include "BKE_idprop.hh"
#include "BKE_main.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_report.hh"

#include "BLO_read_write.hh"

#include "DRW_engine.hh"

#include "ED_node.hh"
#include "ED_screen.hh"

#include "BLT_translation.hh"
#include "RNA_access.hh"
#include "RNA_define.hh"
#include "RNA_prototypes.hh"
#include "RNA_types.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "COM_domain.hh"
#include "COM_input_descriptor.hh"
#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_undefined_node_operation.hh"
#include "COM_utilities.hh"

#include "GPU_context.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "NOD_image.hh"
#include "NOD_image_cache.hh"
#include "NOD_node_extra_info.hh"
#include "NOD_socket_declarations.hh"
#include "NOD_socket_items_blend.hh"
#include "NOD_socket_items_ops.hh"
#include "NOD_socket_items_ui.hh"
#include "NOD_socket_search_link.hh"

#include "node_image_util.hh"

namespace blender::nodes {

StructRNA **ImageCacheItemsAccessor::item_srna = &RNA_NodeImageCacheItem;

void ImageCacheItemsAccessor::blend_write_item(BlendWriter *writer, const ItemT &item)
{
  writer->write_string(item.name);
}

void ImageCacheItemsAccessor::blend_read_data_item(BlendDataReader *reader, ItemT &item)
{
  BLO_read_string(reader, &item.name);
}

}  // namespace blender::nodes

namespace blender::nodes::node_image_cache_cc {

using namespace blender::compositor;

static constexpr int k_still_frame_key = std::numeric_limits<int>::min();

static ImageCacheBakeMode node_bake_mode(const bNode &node)
{
  if (!(node.custom2 & IMAGE_CACHE_FLAG_PROPS_INIT)) {
    return ImageCacheBakeMode::Still;
  }
  return (node.custom1 == int16_t(ImageCacheBakeMode::Animation)) ?
             ImageCacheBakeMode::Animation :
             ImageCacheBakeMode::Still;
}

static bool node_use_custom_range(const bNode &node)
{
  if (!(node.custom2 & IMAGE_CACHE_FLAG_PROPS_INIT)) {
    return false;
  }
  return (node.custom2 & IMAGE_CACHE_FLAG_CUSTOM_RANGE) != 0;
}

static int node_frame_start(const bNode &node)
{
  if (!(node.custom2 & IMAGE_CACHE_FLAG_PROPS_INIT)) {
    return 1;
  }
  return int(std::lround(node.custom3));
}

static int node_frame_end(const bNode &node)
{
  if (!(node.custom2 & IMAGE_CACHE_FLAG_PROPS_INIT)) {
    return 60;
  }
  return int(std::lround(node.custom4));
}

static int2 resolve_cache_frame_range(const bNode &node, const Scene *scene)
{
  if (node_use_custom_range(node)) {
    const int a = node_frame_start(node);
    const int b = node_frame_end(node);
    return int2(math::min(a, b), math::max(a, b));
  }
  if (scene) {
    return int2(math::min(scene->r.sfra, scene->r.efra), math::max(scene->r.sfra, scene->r.efra));
  }
  return int2(1, 250);
}

static void node_init(bNodeTree * /*ntree*/, bNode *node)
{
  NodeGeometryBake *storage = MEM_new<NodeGeometryBake>(__func__);
  node->storage = storage;
  node->custom1 = int16_t(ImageCacheBakeMode::Still);
  node->custom2 = IMAGE_CACHE_FLAG_PROPS_INIT;
  node->custom3 = 1.0f;
  node->custom4 = 60.0f;
}

static void node_free_storage(bNode *node)
{
  if (!node->storage) {
    return;
  }
  socket_items::destruct_array<ImageCacheItemsAccessor>(*node);
  MEM_delete(static_cast<NodeGeometryBake *>(node->storage));
  node->storage = nullptr;
}

static void node_copy_storage(bNodeTree * /*ntree*/, bNode *dst_node, const bNode *src_node)
{
  if (!src_node->storage) {
    dst_node->storage = nullptr;
    return;
  }
  const auto &src = *static_cast<const NodeGeometryBake *>(src_node->storage);
  auto *dst = MEM_new<NodeGeometryBake>(__func__, dna::shallow_copy(src));
  dst_node->storage = dst;
  socket_items::copy_array<ImageCacheItemsAccessor>(*src_node, *dst_node);
  dst_node->custom1 = src_node->custom1;
  dst_node->custom2 = src_node->custom2;
  dst_node->custom3 = src_node->custom3;
  dst_node->custom4 = src_node->custom4;
}

static void blend_write_storage(const bNodeTree & /*tree*/, const bNode &node, BlendWriter &writer)
{
  if (!node.storage) {
    return;
  }
  socket_items::blend_write<ImageCacheItemsAccessor>(&writer, node);
}

static void blend_read_storage(bNodeTree & /*tree*/, bNode &node, BlendDataReader &reader)
{
  if (!node.storage) {
    return;
  }
  socket_items::blend_read_data<ImageCacheItemsAccessor>(&reader, node);
}

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_default_layout();

  const bNodeTree *ntree = b.tree_or_null();
  const bNode *node = b.node_or_null();
  if (!node) {
    return;
  }
  if (bNode *node_mut = const_cast<bNode *>(node)) {
    if (!node_mut->storage) {
      node_mut->storage = MEM_new<NodeGeometryBake>(__func__);
      auto *storage_mut = static_cast<NodeGeometryBake *>(node_mut->storage);
      /* Upgrade ancient ImageNodeCache without NodeGeometryBake storage by migrating any
       * static "Image" socket (and its links) to Item_0. */
      bool has_legacy_image = false;
      for (bNodeSocket &s : node_mut->inputs) {
        if (StringRef(s.identifier) == "Image") {
          has_legacy_image = true;
          break;
        }
      }
      if (has_legacy_image) {
        NodeGeometryBakeItem *item = socket_items::add_item_with_socket_type_and_name<
            ImageCacheItemsAccessor>(*const_cast<bNodeTree *>(ntree), *node_mut, SOCK_RGBA, "Image");
        if (item) {
          const std::string new_id = ImageCacheItemsAccessor::socket_identifier_for_item(*item);
          for (bNodeSocket &s : node_mut->inputs) {
            if (StringRef(s.identifier) == "Image") {
              STRNCPY_UTF8(s.identifier, new_id.c_str());
              break;
            }
          }
          for (bNodeSocket &s : node_mut->outputs) {
            if (StringRef(s.identifier) == "Image") {
              STRNCPY_UTF8(s.identifier, new_id.c_str());
              break;
            }
          }
        }
      }
      UNUSED_VARS(storage_mut);
    }
    if (!(node_mut->custom2 & IMAGE_CACHE_FLAG_PROPS_INIT)) {
      /* Migrate legacy socket-based Bake Mode / Start Frame / End Frame settings cleanly.
       * Done here rather than blend_read_storage because socket default_value pointers are not
       * relinked yet when blend_read_storage executes inside node_tree_blend_read_data. */
      ImageCacheBakeMode mode = ImageCacheBakeMode::Still;
      int f_start = 1;
      int f_end = 60;
      for (const bNodeSocket &s : node_mut->inputs) {
        if (s.type == SOCK_MENU && StringRef(s.identifier) == "Bake Mode" && s.default_value) {
          /* Legacy enum: 0 = Still, 1 = Animation. */
          const int legacy_val = s.default_value_typed<bNodeSocketValueMenu>()->value;
          mode = (legacy_val == 1) ? ImageCacheBakeMode::Animation : ImageCacheBakeMode::Still;
        }
        else if (s.type == SOCK_INT && StringRef(s.identifier) == "Start Frame" &&
                 s.default_value) {
          f_start = s.default_value_typed<bNodeSocketValueInt>()->value;
        }
        else if (s.type == SOCK_INT && StringRef(s.identifier) == "End Frame" &&
                 s.default_value) {
          f_end = s.default_value_typed<bNodeSocketValueInt>()->value;
        }
      }
      node_mut->custom1 = int16_t(mode);
      node_mut->custom2 = IMAGE_CACHE_FLAG_PROPS_INIT;
      if (f_start != 1 || f_end != 60) {
        node_mut->custom2 |= IMAGE_CACHE_FLAG_CUSTOM_RANGE;
      }
      node_mut->custom3 = float(f_start);
      node_mut->custom4 = float(f_end);
    }
  }
  if (node->storage) {
    const auto &storage = *static_cast<const NodeGeometryBake *>(node->storage);
    for (const int i : IndexRange(storage.items_num)) {
      const NodeGeometryBakeItem &item = storage.items[i];
      const eNodeSocketDatatype socket_type = item.socket_type;
      const UString name(item.name ? item.name : "Image");
      const UString identifier(ImageCacheItemsAccessor::socket_identifier_for_item(item));
      auto &input_decl = b.add_input(socket_type, name, identifier)
                             .structure_type(StructureType::Dynamic)
                             .description("Input data layer to cache and pass through");
      if (ntree) {
        input_decl.socket_name_ptr(
            &ntree->id, *ImageCacheItemsAccessor::item_srna, &item, "name");
      }
      if (socket_type == SOCK_RGBA) {
        input_decl.hide_value();
      }
      input_decl.custom_draw([i](CustomSocketDrawParams &params) {
        socket_items::ui::draw_item_socket_with_remove<ImageCacheItemsAccessor>(params, i);
      });

      auto &output_decl = b.add_output(socket_type, name, identifier)
                              .structure_type(StructureType::Dynamic)
                              .align_with_previous()
                              .description("Cached or pass-through data layer");
      if (socket_type == SOCK_BUNDLE) {
        dynamic_cast<decl::BundleBuilder &>(output_decl).pass_through_input_index(input_decl.index());
      }
    }
  }

  b.add_input<decl::Extend>(""_ustr, "__extend__"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Connect a socket here to add a new cached data item")
      .custom_draw(socket_items::ui::draw_extend_socket_fn<ImageCacheItemsAccessor>());
  b.add_output<decl::Extend>(""_ustr, "__extend__"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Connect a socket here to add a new cached data item")
      .align_with_previous();
}

static void prune_cache_node_items(uint32_t tree_uid,
                                   int32_t node_id,
                                   Span<NodeGeometryBakeItem> items);

static void node_update(bNodeTree *ntree, bNode *node)
{
  if (!ntree || !node || !node->storage) {
    return;
  }
  const auto &storage = *static_cast<const NodeGeometryBake *>(node->storage);
  prune_cache_node_items(
      ntree->id.session_uid, node->identifier, Span(storage.items, storage.items_num));
}

static bool node_insert_link(bke::NodeInsertLinkParams &params)
{
  return socket_items::try_add_item_via_any_extend_socket<ImageCacheItemsAccessor>(
      params.ntree, params.node, params.node, params.link);
}

static const bNodeSocket *node_internally_linked_input(const bNodeTree & /*tree*/,
                                                       const bNode &node,
                                                       const bNodeSocket &output_socket)
{
  return node.input_by_identifier(output_socket.identifier_ustr());
}

static void node_gather_link_searches(GatherLinkSearchOpParams &params)
{
  const eNodeSocketDatatype type = params.other_socket().type;
  if (!ImageCacheItemsAccessor::supports_socket_type(type, params.node_tree().type)) {
    return;
  }
  params.add_item(
      IFACE_("Value"),
      [type](LinkSearchOpParams &params) {
        bNode &node = params.add_node("ImageNodeCache"_ustr);
        socket_items::add_item_with_socket_type_and_name<ImageCacheItemsAccessor>(
            params.node_tree, node, type, params.socket.name);
        params.update_and_connect_available_socket(node, UString(params.socket.name));
      },
      -1);
}

/* -------------------------------------------------------------------- */
/** \name Baked Payload & Store
 * \{ */

struct NodeKey {
  uint32_t tree_uid = 0;
  int32_t node_id = 0;

  uint64_t hash() const
  {
    return get_default_hash(tree_uid, node_id);
  }
  bool operator==(const NodeKey &other) const = default;
};

struct CacheKey {
  uint32_t tree_uid = 0;
  int32_t node_id = 0;
  int item_id = 0;
  int frame = 0;

  uint64_t hash() const
  {
    return get_default_hash(tree_uid, node_id, item_id, frame);
  }
  bool operator==(const CacheKey &other) const = default;
};

struct BakedSocketPayload {
  ResultType type = ResultType::Color;
  ResultPrecision precision = ResultPrecision::Full;
  bool is_single = false;
  Domain domain = Domain(int2(1));
  gpu::Texture *gpu_tex = nullptr;
  Array<uint8_t> cpu_bytes;
  size_t byte_size = 0;

  /* Single-value storage across supported GTE types. */
  Color v_color = Color(0.0f, 0.0f, 0.0f, 1.0f);
  float v_float = 0.0f;
  float2 v_float2 = float2(0.0f);
  float3 v_float3 = float3(0.0f);
  float4 v_float4 = float4(0.0f);
  int v_int = 0;
  bool v_bool = false;
  GeometryPtr v_geo;
  BundlePtr v_bundle;

  void release_gpu()
  {
    if (gpu_tex) {
      if (GPU_context_active_get() != nullptr) {
        GPU_texture_free(gpu_tex);
      }
      gpu_tex = nullptr;
    }
  }
};

static bool result_type_matches_socket(const ResultType rt, const eNodeSocketDatatype st)
{
  switch (st) {
    case SOCK_RGBA:
      return rt == ResultType::Color;
    case SOCK_FLOAT:
      return rt == ResultType::Float;
    case SOCK_VECTOR:
      return ELEM(rt, ResultType::Float2, ResultType::Float3, ResultType::Float4);
    case SOCK_INT:
      return rt == ResultType::Int;
    case SOCK_BOOLEAN:
      return rt == ResultType::Bool;
    case SOCK_GEOMETRY:
      return rt == ResultType::Geometry;
    case SOCK_BUNDLE:
      return rt == ResultType::Bundle;
    default:
      return false;
  }
}

static bool download_gpu_payload_to_cpu_bytes(BakedSocketPayload &p)
{
  if (p.is_single) {
    return true;
  }
  if (!p.cpu_bytes.is_empty()) {
    return true;
  }
  if (!p.gpu_tex || GPU_context_active_get() == nullptr) {
    return false;
  }
  const int2 sz(math::max(GPU_texture_width(p.gpu_tex), 1),
                math::max(GPU_texture_height(p.gpu_tex), 1));
  p.domain.data_size = sz;
  const int64_t n = int64_t(sz.x) * sz.y;
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);

  switch (p.type) {
    case ResultType::Color:
    case ResultType::Float4: {
      p.cpu_bytes.reinitialize(size_t(n) * 4 * sizeof(float));
      GPU_texture_read(p.gpu_tex, GPU_DATA_FLOAT, 0, p.cpu_bytes.data());
      return true;
    }
    case ResultType::Float: {
      p.cpu_bytes.reinitialize(size_t(n) * sizeof(float));
      GPU_texture_read(p.gpu_tex, GPU_DATA_FLOAT, 0, p.cpu_bytes.data());
      return true;
    }
    case ResultType::Float2: {
      p.cpu_bytes.reinitialize(size_t(n) * 2 * sizeof(float));
      GPU_texture_read(p.gpu_tex, GPU_DATA_FLOAT, 0, p.cpu_bytes.data());
      return true;
    }
    case ResultType::Float3: {
      const size_t read_bytes = GPU_texture_read_size_get(p.gpu_tex, GPU_DATA_FLOAT, 0);
      p.cpu_bytes.reinitialize(size_t(n) * 3 * sizeof(float));
      if (read_bytes == size_t(n) * 3 * sizeof(float)) {
        GPU_texture_read(p.gpu_tex, GPU_DATA_FLOAT, 0, p.cpu_bytes.data());
      }
      else {
        Array<float4> tmp(n);
        GPU_texture_read(p.gpu_tex, GPU_DATA_FLOAT, 0, tmp.data());
        float *dst_f = reinterpret_cast<float *>(p.cpu_bytes.data());
        for (int64_t i = 0; i < n; i++) {
          dst_f[i * 3 + 0] = tmp[i].x;
          dst_f[i * 3 + 1] = tmp[i].y;
          dst_f[i * 3 + 2] = tmp[i].z;
        }
      }
      return true;
    }
    case ResultType::Int: {
      p.cpu_bytes.reinitialize(size_t(n) * sizeof(int32_t));
      GPU_texture_read(p.gpu_tex, GPU_DATA_INT, 0, p.cpu_bytes.data());
      return true;
    }
    case ResultType::Bool: {
      Array<int32_t> tmp(n);
      GPU_texture_read(p.gpu_tex, GPU_DATA_INT, 0, tmp.data());
      p.cpu_bytes.reinitialize(size_t(n) * sizeof(bool));
      bool *dst_b = reinterpret_cast<bool *>(p.cpu_bytes.data());
      for (int64_t i = 0; i < n; i++) {
        dst_b[i] = (tmp[i] != 0);
      }
      return true;
    }
    default:
      return false;
  }
}

struct FrameCacheStore {
  std::mutex mutex;
  Map<CacheKey, BakedSocketPayload> entries;
  Set<NodeKey> baked_nodes;
  Set<NodeKey> active_bake_nodes;
  Map<NodeKey, int> still_frames;

  void clear_all()
  {
    std::lock_guard<std::mutex> lock(mutex);
    for (BakedSocketPayload &p : entries.values()) {
      p.release_gpu();
    }
    entries.clear();
    baked_nodes.clear();
    active_bake_nodes.clear();
    still_frames.clear();
  }

  void clear_node(const uint32_t tree_uid, const int32_t node_id)
  {
    std::lock_guard<std::mutex> lock(mutex);
    Vector<CacheKey> to_remove;
    for (const CacheKey &k : entries.keys()) {
      if (k.tree_uid == tree_uid && k.node_id == node_id) {
        to_remove.append(k);
      }
    }
    for (const CacheKey &k : to_remove) {
      if (BakedSocketPayload *p = entries.lookup_ptr(k)) {
        p->release_gpu();
      }
      entries.remove(k);
    }
    const NodeKey nk{tree_uid, node_id};
    baked_nodes.remove(nk);
    active_bake_nodes.remove(nk);
    still_frames.remove(nk);
  }

  void prune_node_items(const uint32_t tree_uid,
                        const int32_t node_id,
                        const Span<NodeGeometryBakeItem> items)
  {
    std::lock_guard<std::mutex> lock(mutex);
    const NodeKey nk{tree_uid, node_id};
    if (!baked_nodes.contains(nk) && !active_bake_nodes.contains(nk)) {
      return;
    }
    Vector<CacheKey> to_remove;
    int remaining = 0;
    for (const auto entry : entries.items()) {
      if (entry.key.tree_uid != tree_uid || entry.key.node_id != node_id) {
        continue;
      }
      const NodeGeometryBakeItem *matched = nullptr;
      for (const NodeGeometryBakeItem &it : items) {
        if (it.identifier == entry.key.item_id) {
          matched = &it;
          break;
        }
      }
      if (!matched || !result_type_matches_socket(entry.value.type, matched->socket_type)) {
        to_remove.append(entry.key);
      }
      else {
        remaining++;
      }
    }
    for (const CacheKey &k : to_remove) {
      if (BakedSocketPayload *p = entries.lookup_ptr(k)) {
        p->release_gpu();
      }
      entries.remove(k);
    }
    if (remaining == 0 && !active_bake_nodes.contains(nk)) {
      baked_nodes.remove(nk);
      still_frames.remove(nk);
    }
  }

  void get_node_stats(const uint32_t tree_uid,
                      const int32_t node_id,
                      bool &r_is_baked,
                      bool &r_is_still,
                      int &r_still_frame,
                      int &r_min_frame,
                      int &r_max_frame,
                      int2 &r_size,
                      size_t &r_bytes)
  {
    std::lock_guard<std::mutex> lock(mutex);
    r_is_baked = false;
    r_is_still = false;
    r_still_frame = still_frames.lookup_default(NodeKey{tree_uid, node_id}, 1);
    r_min_frame = std::numeric_limits<int>::max();
    r_max_frame = std::numeric_limits<int>::min();
    r_size = int2(0);
    r_bytes = 0;
    for (const auto item : entries.items()) {
      if (item.key.tree_uid == tree_uid && item.key.node_id == node_id) {
        r_is_baked = true;
        if (item.key.frame == k_still_frame_key) {
          r_is_still = true;
        }
        else {
          r_min_frame = math::min(r_min_frame, item.key.frame);
          r_max_frame = math::max(r_max_frame, item.key.frame);
        }
        if (!item.value.is_single && r_size.x == 0) {
          r_size = item.value.domain.data_size;
        }
        r_bytes += item.value.byte_size;
      }
    }
  }
};

static FrameCacheStore &cache_store()
{
  static FrameCacheStore *store = new FrameCacheStore();
  return *store;
}

void free_session_caches()
{
  cache_store().clear_all();
}

static void prune_cache_node_items(const uint32_t tree_uid,
                                   const int32_t node_id,
                                   const Span<NodeGeometryBakeItem> items)
{
  cache_store().prune_node_items(tree_uid, node_id, items);
}

static void collect_tree_uids_recursive(const bNodeTree &ntree,
                                        Set<const bNodeTree *> &visited,
                                        Set<uint32_t> &r_uids)
{
  if (!visited.add(&ntree)) {
    return;
  }
  r_uids.add(ntree.id.session_uid);
  ntree.ensure_topology_cache();
  for (const bNode *group : ntree.group_nodes()) {
    if (!group->is_muted() && group->id && GS(group->id->name) == ID_NT) {
      const bNodeTree &child = *reinterpret_cast<const bNodeTree *>(group->id);
      if (child.type == NTREE_IMAGE) {
        collect_tree_uids_recursive(child, visited, r_uids);
      }
    }
  }
}

Vector<int2> get_cache_node_frame_ranges(const bNodeTree &ntree)
{
  Set<const bNodeTree *> visited;
  Set<uint32_t> tree_uids;
  collect_tree_uids_recursive(ntree, visited, tree_uids);
  Vector<int> frames;
  {
    FrameCacheStore &store = cache_store();
    std::lock_guard<std::mutex> lock(store.mutex);
    for (const CacheKey &k : store.entries.keys()) {
      if (tree_uids.contains(k.tree_uid) && k.frame != k_still_frame_key) {
        frames.append(k.frame);
      }
    }
  }
  Vector<int2> ranges;
  if (frames.is_empty()) {
    return ranges;
  }
  std::sort(frames.begin(), frames.end());
  int cur_start = frames[0];
  int cur_end = frames[0];
  for (int i = 1; i < frames.size(); i++) {
    const int f = frames[i];
    if (f <= cur_end + 1) {
      cur_end = math::max(cur_end, f);
    }
    else {
      ranges.append(int2(cur_start, cur_end));
      cur_start = f;
      cur_end = f;
    }
  }
  ranges.append(int2(cur_start, cur_end));
  return ranges;
}

static constexpr char gte_cache_packed_prop[] = "gte_cache_packed";

void cleanup_packed_caches_after_save(Main &bmain)
{
  for (bNodeTree &ntree : bmain.nodetrees) {
    if (ntree.type != NTREE_IMAGE || ID_IS_LINKED(&ntree.id)) {
      continue;
    }
    for (bNode &node : ntree.nodes) {
      if (!node.is_type("ImageNodeCache"_ustr) || !node.system_properties) {
        continue;
      }
      if (IDProperty *packed = IDP_GetPropertyFromGroup_null(node.system_properties,
                                                             gte_cache_packed_prop))
      {
        IDP_FreeFromGroup(node.system_properties, packed);
        if (BLI_listbase_is_empty(&node.system_properties->data.group)) {
          IDP_FreeProperty_ex(node.system_properties, false);
          node.system_properties = nullptr;
        }
      }
    }
  }
}

void pack_caches_for_save(Main &bmain)
{
  cleanup_packed_caches_after_save(bmain);

  bool gpu_enabled = false;
  auto ensure_gpu = [&]() {
    if (!gpu_enabled) {
      DRW_gpu_context_enable();
      gpu_enabled = true;
    }
  };
  BLI_SCOPED_DEFER([&]() {
    if (gpu_enabled) {
      DRW_gpu_context_disable();
    }
  });

  FrameCacheStore &store = cache_store();
  std::lock_guard<std::mutex> lock(store.mutex);

  for (bNodeTree &ntree : bmain.nodetrees) {
    if (ntree.type != NTREE_IMAGE || ID_IS_LINKED(&ntree.id)) {
      continue;
    }
    const uint32_t uid = ntree.id.session_uid;
    for (bNode &node : ntree.nodes) {
      if (!node.is_type("ImageNodeCache"_ustr)) {
        continue;
      }
      const NodeKey nk{uid, node.identifier};
      if (!store.baked_nodes.contains(nk)) {
        continue;
      }

      auto root_grp = bke::idprop::create_group(gte_cache_packed_prop);
      if (const int *still_f = store.still_frames.lookup_ptr(nk)) {
        IDP_AddToGroup(root_grp.get(), bke::idprop::create("still_frame", *still_f).release());
      }
      auto entries_grp = bke::idprop::create_group("entries");
      int idx = 0;

      for (auto entry : store.entries.items()) {
        if (entry.key.tree_uid != uid || entry.key.node_id != node.identifier) {
          continue;
        }
        BakedSocketPayload &p = entry.value;
        if (!ELEM(p.type,
                  ResultType::Color,
                  ResultType::Float,
                  ResultType::Float2,
                  ResultType::Float3,
                  ResultType::Float4,
                  ResultType::Int,
                  ResultType::Bool))
        {
          continue;
        }
        if (!p.is_single && p.cpu_bytes.is_empty() && p.gpu_tex) {
          ensure_gpu();
          if (!download_gpu_payload_to_cpu_bytes(p)) {
            continue;
          }
        }
        if (!p.is_single && p.cpu_bytes.is_empty()) {
          continue;
        }

        auto e_grp = bke::idprop::create_group(std::to_string(idx++));
        IDP_AddToGroup(e_grp.get(), bke::idprop::create("item_id", entry.key.item_id).release());
        IDP_AddToGroup(e_grp.get(), bke::idprop::create("frame", entry.key.frame).release());
        IDP_AddToGroup(e_grp.get(), bke::idprop::create("type", int(p.type)).release());
        IDP_AddToGroup(e_grp.get(), bke::idprop::create("precision", int(p.precision)).release());
        IDP_AddToGroup(e_grp.get(),
                       bke::idprop::create("is_single", p.is_single ? 1 : 0).release());

        if (p.is_single) {
          if (p.type == ResultType::Int) {
            IDP_AddToGroup(e_grp.get(), bke::idprop::create("val_i", p.v_int).release());
          }
          else if (p.type == ResultType::Bool) {
            IDP_AddToGroup(e_grp.get(),
                           bke::idprop::create("val_i", p.v_bool ? 1 : 0).release());
          }
          else {
            float vf[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            if (p.type == ResultType::Color) {
              vf[0] = p.v_color.r;
              vf[1] = p.v_color.g;
              vf[2] = p.v_color.b;
              vf[3] = p.v_color.a;
            }
            else if (p.type == ResultType::Float) {
              vf[0] = p.v_float;
            }
            else if (p.type == ResultType::Float2) {
              vf[0] = p.v_float2.x;
              vf[1] = p.v_float2.y;
            }
            else if (p.type == ResultType::Float3) {
              vf[0] = p.v_float3.x;
              vf[1] = p.v_float3.y;
              vf[2] = p.v_float3.z;
            }
            else if (p.type == ResultType::Float4) {
              vf[0] = p.v_float4.x;
              vf[1] = p.v_float4.y;
              vf[2] = p.v_float4.z;
              vf[3] = p.v_float4.w;
            }
            IDP_AddToGroup(e_grp.get(),
                           bke::idprop::create("val_f", Span<float>(vf, 4)).release());
          }
        }
        else {
          const int2 sz = math::max(p.domain.data_size, int2(1));
          IDP_AddToGroup(e_grp.get(), bke::idprop::create("w", sz.x).release());
          IDP_AddToGroup(e_grp.get(), bke::idprop::create("h", sz.y).release());
          if (p.type == ResultType::Int) {
            const int64_t n = int64_t(p.cpu_bytes.size() / sizeof(int32_t));
            Span<int32_t> ints(reinterpret_cast<const int32_t *>(p.cpu_bytes.data()), n);
            IDP_AddToGroup(e_grp.get(), bke::idprop::create("data_i", ints).release());
          }
          else if (p.type == ResultType::Bool) {
            const int64_t n = int64_t(p.cpu_bytes.size() / sizeof(bool));
            const bool *src_b = reinterpret_cast<const bool *>(p.cpu_bytes.data());
            Array<int32_t> ints(n);
            for (int64_t i = 0; i < n; i++) {
              ints[i] = src_b[i] ? 1 : 0;
            }
            IDP_AddToGroup(e_grp.get(),
                           bke::idprop::create("data_i", ints.as_span()).release());
          }
          else {
            const int64_t n = int64_t(p.cpu_bytes.size() / sizeof(float));
            Span<float> floats(reinterpret_cast<const float *>(p.cpu_bytes.data()), n);
            IDP_AddToGroup(e_grp.get(), bke::idprop::create("data_f", floats).release());
          }
        }
        IDP_AddToGroup(entries_grp.get(), e_grp.release());
      }

      if (idx > 0) {
        IDP_AddToGroup(root_grp.get(), entries_grp.release());
        if (!node.system_properties) {
          node.system_properties = bke::idprop::create_group("System Properties").release();
        }
        IDP_ReplaceInGroup(node.system_properties, root_grp.release());
      }
    }
  }
}

void unpack_caches_after_load(Main &bmain)
{
  FrameCacheStore &store = cache_store();
  std::lock_guard<std::mutex> lock(store.mutex);

  for (bNodeTree &ntree : bmain.nodetrees) {
    if (ntree.type != NTREE_IMAGE || ID_IS_LINKED(&ntree.id)) {
      continue;
    }
    const uint32_t uid = ntree.id.session_uid;
    for (bNode &node : ntree.nodes) {
      if (!node.is_type("ImageNodeCache"_ustr) || !node.system_properties) {
        continue;
      }
      IDProperty *packed = IDP_GetPropertyFromGroup_null(node.system_properties,
                                                         gte_cache_packed_prop);
      if (!packed || packed->type != IDP_GROUP) {
        continue;
      }

      const NodeKey nk{uid, node.identifier};
      if (const IDProperty *still_prop = IDP_GetPropertyFromGroup_null(packed, "still_frame")) {
        if (still_prop->type == IDP_INT) {
          store.still_frames.add_overwrite(nk, IDP_int_get(still_prop));
        }
      }

      const IDProperty *entries = IDP_GetPropertyFromGroup_null(packed, "entries");
      bool any_restored = false;
      if (entries && entries->type == IDP_GROUP) {
        for (IDProperty &e : entries->data.group) {
          if (e.type != IDP_GROUP) {
            continue;
          }
          const IDProperty *p_item = IDP_GetPropertyFromGroup_null(&e, "item_id");
          const IDProperty *p_frame = IDP_GetPropertyFromGroup_null(&e, "frame");
          const IDProperty *p_type = IDP_GetPropertyFromGroup_null(&e, "type");
          const IDProperty *p_prec = IDP_GetPropertyFromGroup_null(&e, "precision");
          const IDProperty *p_single = IDP_GetPropertyFromGroup_null(&e, "is_single");
          if (!p_item || !p_frame || !p_type || !p_prec || !p_single) {
            continue;
          }

          BakedSocketPayload payload;
          payload.type = ResultType(IDP_int_get(p_type));
          payload.precision = ResultPrecision(IDP_int_get(p_prec));
          payload.is_single = IDP_int_get(p_single) != 0;

          if (payload.is_single) {
            if (payload.type == ResultType::Int) {
              const IDProperty *vi = IDP_GetPropertyFromGroup_null(&e, "val_i");
              payload.v_int = vi ? IDP_int_get(vi) : 0;
              payload.byte_size = sizeof(int);
            }
            else if (payload.type == ResultType::Bool) {
              const IDProperty *vi = IDP_GetPropertyFromGroup_null(&e, "val_i");
              payload.v_bool = vi ? (IDP_int_get(vi) != 0) : false;
              payload.byte_size = sizeof(bool);
            }
            else if (const IDProperty *vf = IDP_GetPropertyFromGroup_null(&e, "val_f")) {
              if (vf->type == IDP_ARRAY && vf->subtype == IDP_FLOAT && vf->len >= 4) {
                const float *f = IDP_array_float_get(vf);
                payload.v_color = Color(f[0], f[1], f[2], f[3]);
                payload.v_float = f[0];
                payload.v_float2 = float2(f[0], f[1]);
                payload.v_float3 = float3(f[0], f[1], f[2]);
                payload.v_float4 = float4(f[0], f[1], f[2], f[3]);
                payload.byte_size = 16;
              }
            }
          }
          else {
            const IDProperty *pw = IDP_GetPropertyFromGroup_null(&e, "w");
            const IDProperty *ph = IDP_GetPropertyFromGroup_null(&e, "h");
            if (!pw || !ph) {
              continue;
            }
            const int2 sz(math::max(IDP_int_get(pw), 1), math::max(IDP_int_get(ph), 1));
            payload.domain = Domain(sz);
            if (payload.type == ResultType::Int) {
              const IDProperty *di = IDP_GetPropertyFromGroup_null(&e, "data_i");
              if (!di || di->type != IDP_ARRAY || di->subtype != IDP_INT) {
                continue;
              }
              const size_t nbytes = size_t(di->len) * sizeof(int32_t);
              payload.cpu_bytes.reinitialize(nbytes);
              std::memcpy(payload.cpu_bytes.data(), IDP_array_int_get(di), nbytes);
              payload.byte_size = nbytes;
            }
            else if (payload.type == ResultType::Bool) {
              const IDProperty *di = IDP_GetPropertyFromGroup_null(&e, "data_i");
              if (!di || di->type != IDP_ARRAY || di->subtype != IDP_INT) {
                continue;
              }
              const int *src_i = IDP_array_int_get(di);
              payload.cpu_bytes.reinitialize(size_t(di->len) * sizeof(bool));
              bool *dst_b = reinterpret_cast<bool *>(payload.cpu_bytes.data());
              for (int i = 0; i < di->len; i++) {
                dst_b[i] = (src_i[i] != 0);
              }
              payload.byte_size = payload.cpu_bytes.size();
            }
            else {
              const IDProperty *df = IDP_GetPropertyFromGroup_null(&e, "data_f");
              if (!df || df->type != IDP_ARRAY || df->subtype != IDP_FLOAT) {
                continue;
              }
              const size_t nbytes = size_t(df->len) * sizeof(float);
              payload.cpu_bytes.reinitialize(nbytes);
              std::memcpy(payload.cpu_bytes.data(), IDP_array_float_get(df), nbytes);
              payload.byte_size = nbytes;
            }
          }

          const CacheKey ck{uid, node.identifier, IDP_int_get(p_item), IDP_int_get(p_frame)};
          if (BakedSocketPayload *prev = store.entries.lookup_ptr(ck)) {
            prev->release_gpu();
            store.entries.remove(ck);
          }
          store.entries.add(ck, std::move(payload));
          any_restored = true;
        }
      }
      if (any_restored) {
        store.baked_nodes.add(nk);
      }
      IDP_FreeFromGroup(node.system_properties, packed);
      if (BLI_listbase_is_empty(&node.system_properties->data.group)) {
        IDP_FreeProperty_ex(node.system_properties, false);
        node.system_properties = nullptr;
      }
    }
  }
}

static uint32_t node_tree_uid(const bNode &node)
{
  if (node.runtime && node.runtime->owner_tree) {
    return node.runtime->owner_tree->id.session_uid;
  }
  return 0;
}

bool should_skip_upstream_image_input(const Context & /*context*/,
                                      const bNode &node,
                                      const StringRef input_identifier)
{
  if (!input_identifier.startswith("Item_")) {
    return false;
  }
  int item_id = -1;
  if (node.storage) {
    const auto &storage = *static_cast<const NodeGeometryBake *>(node.storage);
    for (const int i : IndexRange(storage.items_num)) {
      const NodeGeometryBakeItem &item = storage.items[i];
      if (ImageCacheItemsAccessor::socket_identifier_for_item(item) == input_identifier) {
        item_id = item.identifier;
        break;
      }
    }
  }
  if (item_id < 0) {
    return false;
  }

  const uint32_t uid = node_tree_uid(node);
  const NodeKey nk{uid, node.identifier};
  FrameCacheStore &store = cache_store();
  std::lock_guard<std::mutex> lock(store.mutex);
  if (store.active_bake_nodes.contains(nk) || !store.baked_nodes.contains(nk)) {
    return false;
  }
  for (const CacheKey &k : store.entries.keys()) {
    if (k.tree_uid == uid && k.node_id == node.identifier && k.item_id == item_id) {
      return true;
    }
  }
  return false;
}

/* -------------------------------------------------------------------- */
/** \name Operators & UI
 * \{ */

static bNode *find_cache_node_from_context(bContext *C, wmOperator *op, bNodeTree **r_tree)
{
  if (r_tree) {
    *r_tree = nullptr;
  }
  SpaceNode *snode = CTX_wm_space_node(C);
  if (op && snode && snode->edittree && snode->edittree->type == NTREE_IMAGE &&
      RNA_struct_property_is_set(op->ptr, "node_identifier"))
  {
    const int id = RNA_int_get(op->ptr, "node_identifier");
    if (bNode *by_id = snode->edittree->node_by_id(id)) {
      if (by_id->is_type("ImageNodeCache"_ustr)) {
        if (r_tree) {
          *r_tree = snode->edittree;
        }
        return by_id;
      }
    }
  }
  PointerRNA node_ptr = CTX_data_pointer_get_type(C, "node", RNA_Node);
  if (bNode *node = static_cast<bNode *>(node_ptr.data)) {
    if (node->is_type("ImageNodeCache"_ustr)) {
      if (r_tree && node_ptr.owner_id && GS(node_ptr.owner_id->name) == ID_NT) {
        *r_tree = reinterpret_cast<bNodeTree *>(node_ptr.owner_id);
      }
      return node;
    }
  }
  if (snode && snode->edittree && snode->edittree->type == NTREE_IMAGE) {
    bNode *active = bke::node_get_active(*snode->edittree);
    if (active && active->is_type("ImageNodeCache"_ustr)) {
      if (r_tree) {
        *r_tree = snode->edittree;
      }
      return active;
    }
  }
  return nullptr;
}

static int2 resolve_tree_resolution(const bContext *C, const bNodeTree &ntree)
{
  if (ntree.image_resolution[0] > 0 && ntree.image_resolution[1] > 0) {
    return int2(ntree.image_resolution[0], ntree.image_resolution[1]);
  }
  if (const SpaceNode *snode = CTX_wm_space_node(C)) {
    if (snode->image_resolution[0] > 0 && snode->image_resolution[1] > 0) {
      return int2(snode->image_resolution[0], snode->image_resolution[1]);
    }
  }
  if (ntree.runtime && ntree.runtime->image_process_resolution.x > 0 &&
      ntree.runtime->image_process_resolution.y > 0)
  {
    return ntree.runtime->image_process_resolution;
  }
  return int2(1024, 1024);
}

static bool cache_op_poll(bContext *C)
{
  return find_cache_node_from_context(C, nullptr, nullptr) != nullptr;
}

static wmOperatorStatus cache_bake_exec(bContext *C, wmOperator *op)
{
  bNodeTree *ntree = nullptr;
  bNode *node = find_cache_node_from_context(C, op, &ntree);
  Main *bmain = CTX_data_main(C);
  Scene *scene = CTX_data_scene(C);
  if (!node || !ntree || !bmain || !scene) {
    return OPERATOR_CANCELLED;
  }

  const auto *storage = static_cast<const NodeGeometryBake *>(node->storage);
  if (!storage || storage->items_num <= 0) {
    BKE_report(op->reports, RPT_WARNING, "Nothing baked: add at least one item to Cache");
    return OPERATOR_CANCELLED;
  }

  SpaceNode *snode = CTX_wm_space_node(C);
  bNodeTree *root_ntree = (snode && snode->nodetree && snode->nodetree->type == NTREE_IMAGE) ?
                              snode->nodetree :
                              ntree;
  ntree->ensure_topology_cache();
  root_ntree->ensure_topology_cache();

  const uint32_t uid = ntree->id.session_uid;
  const uint32_t root_uid = root_ntree->id.session_uid;
  const NodeKey nk{uid, node->identifier};
  const ImageCacheBakeMode mode = node_bake_mode(*node);
  const int2 res = resolve_tree_resolution(C, *root_ntree);

  cache_store().clear_node(uid, node->identifier);
  {
    FrameCacheStore &store = cache_store();
    std::lock_guard<std::mutex> lock(store.mutex);
    store.active_bake_nodes.add(nk);
    if (mode == ImageCacheBakeMode::Still) {
      store.still_frames.add_overwrite(nk, scene->r.cfra);
    }
  }
  compositor::image_process_set_cache_bake_target(uid, node->identifier);
  BLI_SCOPED_DEFER([&]() {
    compositor::image_process_clear_cache_bake_target();
    FrameCacheStore &store = cache_store();
    std::lock_guard<std::mutex> lock(store.mutex);
    store.active_bake_nodes.remove(nk);
  });

  if (mode == ImageCacheBakeMode::Still) {
    {
      ImageProcessTreeDirtyState &dirty = image_process_tree_dirty_state(root_uid);
      dirty.topology_dirty = true;
      dirty.dirty_node_ids.clear();
    }
    ntreeImageNodesEvaluate(*bmain, *scene, *root_ntree, nullptr, res);

    bool is_baked = false;
    bool is_still = false;
    int still_f = 0;
    int f_min = 0;
    int f_max = 0;
    int2 bsize(0);
    size_t bytes = 0;
    cache_store().get_node_stats(
        uid, node->identifier, is_baked, is_still, still_f, f_min, f_max, bsize, bytes);

    WM_event_add_notifier(C, NC_NODE | NA_EDITED, ntree);
    ED_area_tag_refresh(CTX_wm_area(C));
    if (!is_baked) {
      BKE_report(op->reports, RPT_WARNING, "Nothing baked: add at least one item to Cache");
      return OPERATOR_CANCELLED;
    }
    BKE_reportf(op->reports, RPT_INFO, "Baked Frame %d", still_f);
    return OPERATOR_FINISHED;
  }

  /* Animation mode: explicitly bake [frame_start .. frame_end] with progress bar + ESC cancel. */
  const int2 range = resolve_cache_frame_range(*node, scene);
  const int lo = range.x;
  const int hi = range.y;

  const int baked_count = ntreeImageNodesBakeFrameRange(
      *bmain, *scene, *root_ntree, lo, hi, res, "Baking Cache");

  bool is_baked = false;
  bool is_still = false;
  int still_f = 0;
  int f_min = 0;
  int f_max = 0;
  int2 bsize(0);
  size_t bytes = 0;
  cache_store().get_node_stats(
      uid, node->identifier, is_baked, is_still, still_f, f_min, f_max, bsize, bytes);

  WM_event_add_notifier(C, NC_NODE | NA_EDITED, ntree);
  WM_event_add_notifier(C, NC_ANIMATION | ND_ANIMCHAN, nullptr);
  ED_area_tag_refresh(CTX_wm_area(C));
  if (!is_baked) {
    BKE_report(op->reports, RPT_WARNING, "Nothing baked: add at least one item to Cache");
    return OPERATOR_CANCELLED;
  }
  BKE_reportf(op->reports, RPT_INFO, "Baked %d frame(s) (%d-%d)", baked_count, lo, hi);
  return OPERATOR_FINISHED;
}

static wmOperatorStatus cache_clear_exec(bContext *C, wmOperator *op)
{
  bNodeTree *ntree = nullptr;
  bNode *node = find_cache_node_from_context(C, op, &ntree);
  if (!node || !ntree) {
    return OPERATOR_CANCELLED;
  }
  cache_store().clear_node(ntree->id.session_uid, node->identifier);
  {
    ImageProcessTreeDirtyState &dirty = image_process_tree_dirty_state(ntree->id.session_uid);
    dirty.topology_dirty = true;
    dirty.dirty_node_ids.clear();
  }
  WM_event_add_notifier(C, NC_NODE | NA_EDITED, ntree);
  WM_event_add_notifier(C, NC_ANIMATION | ND_ANIMCHAN, nullptr);
  ED_area_tag_refresh(CTX_wm_area(C));
  BKE_report(op->reports, RPT_INFO, "Deleted Bake");
  return OPERATOR_FINISHED;
}

static void NODE_OT_image_cache_bake(wmOperatorType *ot)
{
  ot->name = "Bake";
  ot->idname = "NODE_OT_image_cache_bake";
  ot->description = "Bake current Still frame or Animation frame range into this Cache node";
  ot->exec = cache_bake_exec;
  ot->poll = cache_op_poll;
  ot->flag = OPTYPE_REGISTER;
  socket_items::ops::add_node_identifier_property(ot);
}

static void NODE_OT_image_cache_clear(wmOperatorType *ot)
{
  ot->name = "Delete Bake";
  ot->idname = "NODE_OT_image_cache_clear";
  ot->description = "Delete baked data and return to live pass-through";
  ot->exec = cache_clear_exec;
  ot->poll = cache_op_poll;
  ot->flag = OPTYPE_REGISTER;
  socket_items::ops::add_node_identifier_property(ot);
}

static std::string get_baked_string(const bool is_still,
                                    const int still_frame,
                                    const int f_min,
                                    const int f_max)
{
  if (is_still) {
    return fmt::format(fmt::runtime(RPT_("Baked Frame {}")), still_frame);
  }
  return fmt::format(fmt::runtime(RPT_("Baked {} - {}")), f_min, f_max);
}

static void node_extra_info(NodeExtraInfoParams &params)
{
  const uint32_t uid = params.tree.id.session_uid;
  bool is_baked = false;
  bool is_still = false;
  int still_frame = 1;
  int f_min = 0;
  int f_max = 0;
  int2 bsize(0);
  size_t bytes = 0;
  cache_store().get_node_stats(
      uid, params.node.identifier, is_baked, is_still, still_frame, f_min, f_max, bsize, bytes);
  if (is_baked) {
    NodeExtraInfoRow row;
    row.text = get_baked_string(is_still, still_frame, f_min, f_max);
    params.rows.append(std::move(row));
  }
}

static void draw_bake_button_row(const bNode *node, const bool is_baked, ui::Layout &layout)
{
  ui::Layout &col = layout.column(true);
  ui::Layout &row = col.row(true);
  {
    PointerRNA op_ptr = row.op("node.image_cache_bake", IFACE_("Bake"), ICON_NONE);
    if (node) {
      RNA_int_set(&op_ptr, "node_identifier", node->identifier);
    }
  }
  {
    ui::Layout &subrow = row.row(true);
    subrow.enabled_set(is_baked);
    PointerRNA op_ptr = subrow.op("node.image_cache_clear", "", ICON_TRASH);
    if (node) {
      RNA_int_set(&op_ptr, "node_identifier", node->identifier);
    }
  }
}

static void node_draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  const uint32_t uid = (ptr->owner_id && GS(ptr->owner_id->name) == ID_NT) ?
                           ptr->owner_id->session_uid :
                           (node ? node_tree_uid(*node) : 0);

  bool is_baked = false;
  bool is_still = false;
  int still_frame = 1;
  int f_min = 0;
  int f_max = 0;
  int2 bsize(0);
  size_t bytes = 0;
  if (node) {
    cache_store().get_node_stats(
        uid, node->identifier, is_baked, is_still, still_frame, f_min, f_max, bsize, bytes);
  }

  ui::Layout &col = layout.column(false);
  {
    ui::Layout &row = col.row(true);
    row.enabled_set(!is_baked);
    row.prop(ptr, "bake_mode", ui::ITEM_R_EXPAND, IFACE_("Mode"), ICON_NONE);
  }
  draw_bake_button_row(node, is_baked, col);
}

static void node_draw_buttons_ex(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  bNodeTree *tree = (ptr->owner_id && GS(ptr->owner_id->name) == ID_NT) ?
                        reinterpret_cast<bNodeTree *>(ptr->owner_id) :
                        nullptr;
  bNode *node = static_cast<bNode *>(ptr->data);
  if (!tree || !node) {
    return;
  }

  if (ui::Layout *panel = layout.panel(C, "bake_items", false, IFACE_("Bake Items"))) {
    socket_items::ui::draw_items_list_with_operators<ImageCacheItemsAccessor>(
        C, panel, *tree, *node);
    socket_items::ui::draw_active_item_props<ImageCacheItemsAccessor>(
        *tree, *node, [&](PointerRNA *item_ptr) {
          panel->use_property_split_set(true);
          panel->use_property_decorate_set(false);
          panel->prop(item_ptr, "socket_type", UI_ITEM_NONE, std::nullopt, ICON_NONE);
        });
  }

  const uint32_t uid = tree->id.session_uid;
  bool is_baked = false;
  bool is_still = false;
  int still_frame = 1;
  int f_min = 0;
  int f_max = 0;
  int2 bsize(0);
  size_t bytes = 0;
  cache_store().get_node_stats(
      uid, node->identifier, is_baked, is_still, still_frame, f_min, f_max, bsize, bytes);

  {
    ui::Layout &col = layout.column(false);
    {
      ui::Layout &row = col.row(true);
      row.enabled_set(!is_baked);
      row.prop(ptr, "bake_mode", ui::ITEM_R_EXPAND, IFACE_("Mode"), ICON_NONE);
    }

    draw_bake_button_row(node, is_baked, col);

    if (is_baked) {
      char size_str[BLI_STR_FORMAT_INT64_BYTE_UNIT_SIZE];
      BLI_str_format_byte_unit(size_str, int64_t(bytes), true);
      const std::string baked_str = get_baked_string(is_still, still_frame, f_min, f_max);
      ui::Layout &row = col.row(true);
      row.label(fmt::format("{} ({})", baked_str, size_str), ICON_NONE);
    }
    else if (node_bake_mode(*node) == ImageCacheBakeMode::Animation) {
      const Scene *scene = CTX_data_scene(C);
      const int2 range = resolve_cache_frame_range(*node, scene);
      ui::Layout &row = col.row(true);
      row.label(fmt::format(fmt::runtime(RPT_("Frames {} - {}")), range.x, range.y), ICON_NONE);
    }
  }

  layout.use_property_split_set(true);
  layout.use_property_decorate_set(false);
  ui::Layout &settings_col = layout.column(false);
  settings_col.enabled_set(!is_baked);
  {
    ui::Layout &col = settings_col.column(true);
    col.prop(ptr,
             "use_custom_simulation_frame_range",
             UI_ITEM_NONE,
             IFACE_("Custom Range"),
             ICON_NONE);
    ui::Layout &subcol = col.column(true);
    subcol.active_set(node_use_custom_range(*node));
    subcol.prop(ptr, "frame_start", UI_ITEM_NONE, IFACE_("Start"), ICON_NONE);
    subcol.prop(ptr, "frame_end", UI_ITEM_NONE, IFACE_("End"), ICON_NONE);
  }
}

/* -------------------------------------------------------------------- */
/** \name Cache Operation
 * \{ */

static size_t gpu_format_bytes_per_pixel(const gpu::TextureFormat fmt)
{
  switch (fmt) {
    case gpu::TextureFormat::SINT_8:
      return 1;
    case gpu::TextureFormat::SFLOAT_16:
    case gpu::TextureFormat::UINT_16:
      return 2;
    case gpu::TextureFormat::SFLOAT_32:
    case gpu::TextureFormat::SINT_32:
    case gpu::TextureFormat::UINT_32:
    case gpu::TextureFormat::SFLOAT_16_16:
    case gpu::TextureFormat::SINT_16_16:
      return 4;
    case gpu::TextureFormat::SFLOAT_16_16_16_16:
    case gpu::TextureFormat::SINT_16_16_16_16:
    case gpu::TextureFormat::SFLOAT_32_32:
    case gpu::TextureFormat::SINT_32_32:
      return 8;
    case gpu::TextureFormat::SFLOAT_32_32_32_32:
    case gpu::TextureFormat::SINT_32_32_32_32:
      return 16;
    default:
      return 8;
  }
}

static BakedSocketPayload capture_result(Context &ctx, const Result &src)
{
  BakedSocketPayload p;
  p.type = src.type();
  p.precision = src.precision();
  p.is_single = src.is_single_value();

  if (p.is_single) {
    switch (p.type) {
      case ResultType::Color:
        p.v_color = src.get_single_value_default<Color>();
        p.byte_size = sizeof(Color);
        break;
      case ResultType::Float:
        p.v_float = src.get_single_value_default<float>();
        p.byte_size = sizeof(float);
        break;
      case ResultType::Float2:
        p.v_float2 = src.get_single_value_default<float2>();
        p.byte_size = sizeof(float2);
        break;
      case ResultType::Float3:
        p.v_float3 = src.get_single_value_default<float3>();
        p.byte_size = sizeof(float3);
        break;
      case ResultType::Float4:
        p.v_float4 = src.get_single_value_default<float4>();
        p.byte_size = sizeof(float4);
        break;
      case ResultType::Int:
        p.v_int = src.get_single_value_default<int>();
        p.byte_size = sizeof(int);
        break;
      case ResultType::Bool:
        p.v_bool = src.get_single_value_default<bool>();
        p.byte_size = sizeof(bool);
        break;
      case ResultType::Geometry:
        p.v_geo = src.get_single_value<GeometryPtr>();
        p.byte_size = sizeof(GeometryPtr);
        break;
      case ResultType::Bundle:
        p.v_bundle = src.get_single_value<BundlePtr>();
        p.byte_size = sizeof(BundlePtr);
        break;
      default:
        break;
    }
    return p;
  }

  p.domain = src.domain();
  if (ctx.use_gpu() && src.is_stored_on_gpu() && src.gpu_texture()) {
    gpu::Texture *src_tex = src.gpu_texture();
    const int2 tex_size(math::max(GPU_texture_width(src_tex), 1),
                        math::max(GPU_texture_height(src_tex), 1));
    p.domain.data_size = tex_size;
    const gpu::TextureFormat fmt = GPU_texture_format(src_tex);
    gpu::Texture *copy_tex = GPU_texture_create_2d(
        "image_node_cache", tex_size.x, tex_size.y, 1, fmt, GPU_TEXTURE_USAGE_GENERAL, nullptr);
    if (copy_tex) {
      GPU_texture_copy(copy_tex, src_tex);
      p.gpu_tex = copy_tex;
      p.byte_size = size_t(tex_size.x) * size_t(tex_size.y) * gpu_format_bytes_per_pixel(fmt);
    }
  }
  else if (src.cpu_data().data()) {
    const size_t nbytes = src.cpu_data().size_in_bytes();
    p.cpu_bytes.reinitialize(nbytes);
    std::memcpy(p.cpu_bytes.data(), src.cpu_data().data(), nbytes);
    p.byte_size = nbytes;
  }
  return p;
}

static bool restore_result(Context &ctx, BakedSocketPayload &p, Result &dst)
{
  if (p.type != dst.type()) {
    return false;
  }
  dst.set_precision(p.precision);
  if (p.is_single) {
    dst.allocate_single_value();
    switch (p.type) {
      case ResultType::Color:
        dst.set_single_value(p.v_color);
        return true;
      case ResultType::Float:
        dst.set_single_value(p.v_float);
        return true;
      case ResultType::Float2:
        dst.set_single_value(p.v_float2);
        return true;
      case ResultType::Float3:
        dst.set_single_value(p.v_float3);
        return true;
      case ResultType::Float4:
        dst.set_single_value(p.v_float4);
        return true;
      case ResultType::Int:
        dst.set_single_value(p.v_int);
        return true;
      case ResultType::Bool:
        dst.set_single_value(p.v_bool);
        return true;
      case ResultType::Geometry:
        dst.set_single_value(p.v_geo);
        return true;
      case ResultType::Bundle:
        dst.set_single_value(p.v_bundle);
        return true;
      default:
        return false;
    }
  }
  if (ctx.use_gpu()) {
    if (!p.gpu_tex && !p.cpu_bytes.is_empty()) {
      const int2 sz = math::max(p.domain.data_size, int2(1));
      const int64_t n = int64_t(sz.x) * sz.y;
      if (p.type == ResultType::Bool) {
        const gpu::TextureFormat fmt = Result::gpu_texture_format(ResultType::Bool, p.precision);
        gpu::Texture *tex = GPU_texture_create_2d(
            "image_node_cache", sz.x, sz.y, 1, fmt, GPU_TEXTURE_USAGE_GENERAL, nullptr);
        if (tex) {
          Array<int32_t> tmp(n);
          const bool *src_b = reinterpret_cast<const bool *>(p.cpu_bytes.data());
          for (int64_t i = 0; i < n; i++) {
            tmp[i] = src_b[i] ? 1 : 0;
          }
          GPU_texture_update(tex, GPU_DATA_INT, tmp.data());
          p.gpu_tex = tex;
        }
      }
      else {
        Result tmp_cpu(ctx, p.type, p.precision);
        tmp_cpu.allocate_texture(p.domain, false, ResultStorageType::CPUImage);
        if (tmp_cpu.cpu_data().size_in_bytes() == p.cpu_bytes.size()) {
          std::memcpy(tmp_cpu.cpu_data_for_write().data(), p.cpu_bytes.data(), p.cpu_bytes.size());
          Result gpu_tmp = tmp_cpu.upload_to_gpu(false);
          if (gpu_tmp.is_stored_on_gpu() && gpu_tmp.gpu_texture()) {
            const gpu::TextureFormat fmt = GPU_texture_format(gpu_tmp.gpu_texture());
            gpu::Texture *copy_tex = GPU_texture_create_2d(
                "image_node_cache", sz.x, sz.y, 1, fmt, GPU_TEXTURE_USAGE_GENERAL, nullptr);
            if (copy_tex) {
              GPU_texture_copy(copy_tex, gpu_tmp.gpu_texture());
              p.gpu_tex = copy_tex;
            }
          }
          gpu_tmp.reset();
        }
        tmp_cpu.reset();
      }
    }
    if (p.gpu_tex) {
      if (GPU_texture_format(p.gpu_tex) == dst.get_gpu_texture_format() &&
          int2(GPU_texture_width(p.gpu_tex), GPU_texture_height(p.gpu_tex)) == p.domain.data_size)
      {
        dst.share_data(p.gpu_tex, nullptr);
        dst.set_transformation(p.domain.transformation);
        return true;
      }
      dst.allocate_texture(p.domain, true, ResultStorageType::GPUImage);
      if (dst.gpu_texture() &&
          GPU_texture_format(dst.gpu_texture()) == GPU_texture_format(p.gpu_tex))
      {
        GPU_texture_copy(dst.gpu_texture(), p.gpu_tex);
        return true;
      }
      dst.reset();
    }
    return false;
  }
  if (p.cpu_bytes.is_empty() && p.gpu_tex && GPU_context_active_get() != nullptr) {
    download_gpu_payload_to_cpu_bytes(p);
  }
  if (!p.cpu_bytes.is_empty()) {
    dst.allocate_texture(p.domain, false, ResultStorageType::CPUImage);
    if (dst.cpu_data().size_in_bytes() == p.cpu_bytes.size()) {
      std::memcpy(dst.cpu_data_for_write().data(), p.cpu_bytes.data(), p.cpu_bytes.size());
      return true;
    }
    dst.reset();
  }
  return false;
}

class CacheOperation : public NodeOperation {
 public:
  CacheOperation(Context &context, const bNode &node) : NodeOperation(context, node)
  {
    if (node.storage) {
      const auto &storage = *static_cast<const NodeGeometryBake *>(node.storage);
      for (int i = 0; i < storage.items_num; i++) {
        const NodeGeometryBakeItem &item = storage.items[i];
        const std::string id = ImageCacheItemsAccessor::socket_identifier_for_item(item);
        if (bke::node_find_socket(const_cast<bNode &>(node), SOCK_IN, UString(id))) {
          InputDescriptor &desc = this->get_input_descriptor(UString(id));
          desc.realization_mode = InputRealizationMode::None;
          if (ELEM(item.socket_type, SOCK_GEOMETRY, SOCK_BUNDLE)) {
            desc.skip_type_conversion = true;
            desc.expects_single_value = true;
          }
        }
      }
    }
  }

  void execute() override
  {
    const bNode &node = this->node();
    const uint32_t tree_uid = node_tree_uid(node);
    const int32_t node_id = node.identifier;
    const NodeKey nk{tree_uid, node_id};

    const ImageCacheBakeMode mode = node_bake_mode(node);
    const int frame = this->context().get_frame_number();
    const int store_frame = (mode == ImageCacheBakeMode::Still) ? k_still_frame_key : frame;

    Vector<NodeGeometryBakeItem> items;
    if (node.storage) {
      const auto &storage = *static_cast<const NodeGeometryBake *>(node.storage);
      for (int i = 0; i < storage.items_num; i++) {
        items.append(storage.items[i]);
      }
    }

    FrameCacheStore &store = cache_store();
    bool is_baking = false;
    bool is_baked = false;
    {
      std::lock_guard<std::mutex> lock(store.mutex);
      is_baking = store.active_bake_nodes.contains(nk);
      is_baked = store.baked_nodes.contains(nk);
    }

    /* 1. Actively baking: pass through and record every item. */
    if (is_baking) {
      for (const NodeGeometryBakeItem &item : items) {
        const std::string id = ImageCacheItemsAccessor::socket_identifier_for_item(item);
        if (!this->has_input(id)) {
          continue;
        }
        const Result &in_r = this->get_input(UString(id));
        if (this->has_result(id) && this->is_result_needed(UString(id))) {
          if (in_r.is_allocated()) {
            this->get_result(UString(id)).share_data(in_r);
          }
          else {
            this->get_result(UString(id)).allocate_invalid();
          }
        }
        if (in_r.is_allocated()) {
          BakedSocketPayload payload = capture_result(this->context(), in_r);
          const CacheKey ck{tree_uid, node_id, item.identifier, store_frame};
          std::lock_guard<std::mutex> lock(store.mutex);
          if (BakedSocketPayload *prev = store.entries.lookup_ptr(ck)) {
            prev->release_gpu();
            store.entries.remove(ck);
          }
          store.entries.add(ck, std::move(payload));
          store.baked_nodes.add(nk);
        }
      }
      return;
    }

    /* 2. Baked: serve stored payloads (clamping to nearest baked frame in Animation mode). */
    if (is_baked) {
      std::lock_guard<std::mutex> lock(store.mutex);
      for (const NodeGeometryBakeItem &item : items) {
        const std::string id = ImageCacheItemsAccessor::socket_identifier_for_item(item);
        if (!this->has_result(id) || !this->is_result_needed(UString(id))) {
          continue;
        }
        Result &out_r = this->get_result(UString(id));
        const CacheKey exact_k{tree_uid, node_id, item.identifier, store_frame};
        BakedSocketPayload *hit = store.entries.lookup_ptr(exact_k);
        if (!hit) {
          int best_dist = std::numeric_limits<int>::max();
          std::optional<CacheKey> best_key;
          for (const auto entry : store.entries.items()) {
            if (entry.key.tree_uid == tree_uid && entry.key.node_id == node_id &&
                entry.key.item_id == item.identifier)
            {
              const int d = (entry.key.frame == k_still_frame_key) ?
                                0 :
                                std::abs(entry.key.frame - frame);
              if (d < best_dist) {
                best_dist = d;
                best_key = entry.key;
              }
            }
          }
          if (best_key.has_value()) {
            hit = store.entries.lookup_ptr(*best_key);
          }
        }
        if (hit && restore_result(this->context(), *hit, out_r)) {
          continue;
        }
        if (this->has_input(id)) {
          const Result &in_r = this->get_input(UString(id));
          if (in_r.is_allocated()) {
            out_r.share_data(in_r);
            continue;
          }
        }
        out_r.allocate_invalid();
      }
      return;
    }

    /* 3. Not baked: live pass-through (zero auto-caching). */
    for (const NodeGeometryBakeItem &item : items) {
      const std::string id = ImageCacheItemsAccessor::socket_identifier_for_item(item);
      if (!this->has_result(id) || !this->is_result_needed(UString(id))) {
        continue;
      }
      Result &out_r = this->get_result(UString(id));
      if (this->has_input(id)) {
        const Result &in_r = this->get_input(UString(id));
        if (in_r.is_allocated()) {
          out_r.share_data(in_r);
          continue;
        }
      }
      out_r.allocate_invalid();
    }
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new CacheOperation(context, node);
}

static void node_operators()
{
  socket_items::ops::make_common_operators<ImageCacheItemsAccessor>();
  WM_operatortype_append(NODE_OT_image_cache_bake);
  WM_operatortype_append(NODE_OT_image_cache_clear);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeCache"_ustr);
  ntype.ui_name = "Cache";
  ntype.ui_description =
      "Cache incoming data (Still snapshot or Animation frame range) so it can be reused without "
      "recomputation";
  ntype.nclass = NODE_CLASS_OP_COLOR;
  ntype.declare = node_declare;
  ntype.updatefunc = node_update;
  ntype.initfunc = node_init;
  ntype.insert_link = node_insert_link;
  ntype.internally_linked_input = node_internally_linked_input;
  ntype.gather_link_search_ops = node_gather_link_searches;
  ntype.draw_buttons = node_draw_buttons;
  ntype.draw_buttons_ex = node_draw_buttons_ex;
  ntype.get_extra_info = node_extra_info;
  ntype.register_operators = node_operators;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_type_storage(ntype, "NodeGeometryBake", node_free_storage, node_copy_storage);
  ntype.blend_write_storage_content = blend_write_storage;
  ntype.blend_data_read_storage_content = blend_read_storage;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_cache_cc
