/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* IMAGE_NODES_MVP: GPU-primary evaluation of ImageNodeTree via compositor backend. */

/** \file
 * \ingroup nodes
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <sstream>
#include "BLI_serialize.hh"

#include "MEM_guardedalloc.h"

#include "BLI_listbase.hh"
#include "BLI_math_base.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_memory_utils.hh"
#include "BLI_set.hh"
#include "BLI_stack.hh"
#include "BLI_string_utf8.hh"
#include "BLI_threads.hh"
#include "BLI_timer.hh"
#include "BLI_vector.hh"

#include "DNA_ID.h"
#include "DNA_image_types.h"
#include "DNA_mesh_types.h"
#include "DNA_node_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"
#include "DNA_screen_types.h"
#include "DNA_space_types.h"
#include "DNA_text_types.h"
#include "DNA_windowmanager_types.h"

#include "BKE_anim_data.hh"
#include "BKE_animsys.hh"
#include "BKE_callbacks.hh"
#include "BKE_compute_context_cache.hh"
#include "BKE_compute_contexts.hh"
#include "BKE_context.hh"
#include "BKE_global.hh"
#include "BKE_idprop.hh"
#include "BKE_image.hh"
#include "BKE_image_render.hh"
#include "BKE_layer.hh"
#include "BKE_lib_id.hh"
#include "BKE_main.hh"
#include "BKE_main_invariants.hh"
#include "BKE_mesh.hh"
#include "BKE_node.hh"
#include "BKE_node_enum.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_object.hh"
#include "BKE_scene.hh"
#include "BKE_workspace.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_query.hh"
#include "DEG_depsgraph_build.hh"

#include "DRW_engine.hh"

#include "GPU_context.hh"
#include "GPU_init_exit.hh"
#include "GPU_state.hh"
#include "GPU_compute_batch.hh"
#include "GPU_texture.hh"
#include "GPU_texture_pool.hh"

#include "IMB_colormanagement.hh"
#include "IMB_imbuf.hh"
#include "IMB_partial_update.hh"

#include "COM_context.hh"
#include "COM_domain.hh"
#include "COM_input_descriptor.hh"
#include "COM_node_group_operation.hh"
#include "COM_node_operation.hh"
#include "COM_realize_on_domain_operation.hh"
#include "COM_result.hh"
#include "COM_simple_operation.hh"
#include "COM_utilities.hh"
#include "COM_static_cache_manager.hh"
#include "COM_undefined_node_operation.hh"

#include "RNA_types.hh"

#include "BLT_translation.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "NOD_eval_log.hh"
#include "NOD_image.hh"
#include "NOD_image_geometry_cache.hh"
#include "NOD_image_points.hh"
#include "NOD_image_preview.hh"
#include "NOD_image_pyro_volume3d.hh"
#include "NOD_image_sim_zone.hh"
#include "node_image_util.hh"

namespace blender {

namespace nodes {

using compositor::Domain;

ImagePreviewMode image_backdrop_mode(const bNodeTree &tree)
{
  if (tree.flag & NTREE_IMAGE_BACKDROP_STRETCH) {
    return ImagePreviewMode::Stretch;
  }
  if (tree.flag & NTREE_IMAGE_BACKDROP_FIT) {
    return ImagePreviewMode::Fit;
  }
  return ImagePreviewMode::CanvasSize;
}

void image_backdrop_mode_set(bNodeTree &tree, const ImagePreviewMode mode)
{
  tree.flag &= ~(NTREE_IMAGE_BACKDROP_STRETCH | NTREE_IMAGE_BACKDROP_FIT);
  if (mode == ImagePreviewMode::Stretch) {
    tree.flag |= NTREE_IMAGE_BACKDROP_STRETCH;
  }
  else if (mode == ImagePreviewMode::Fit) {
    tree.flag |= NTREE_IMAGE_BACKDROP_FIT;
  }
}

Domain image_preview_canvas_input(const Domain &input,
                                  const Domain &canvas,
                                  const ImagePreviewMode mode)
{
  using namespace compositor;
  Domain placed = input;
  if (mode == ImagePreviewMode::CanvasSize) {
    const float2 offset = (float2(input.display_size) - float2(canvas.display_size)) * 0.5f;
    placed.transformation = math::from_location<float3x3>(offset) * input.transformation;
  }
  else {
    float2 scale = float2(canvas.display_size) / float2(input.display_size);
    if (mode == ImagePreviewMode::Fit) {
      scale = float2(math::min(scale.x, scale.y));
    }
    placed.transformation = math::from_scale<float3x3, 2>(scale) * input.transformation;
  }
  placed.realization_options.extension_x = Extension::Clip;
  placed.realization_options.extension_y = Extension::Clip;
  return placed;
}

static constexpr char preview_outline_key[] = "gte:preview_outline";

void image_preview_set_outline(ImBuf &buffer, const Domain *input, const Domain &output)
{
  Vector<float2, 8> polygon{{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
  if (input) {
    const float2 input_origin = float2(input->data_offset) - float2(input->display_size) * 0.5f;
    const float2 output_origin = float2(output.display_size) * 0.5f -
                                 float2(output.data_offset);
    for (float2 &point : polygon) {
      point = (math::transform_point(
                   input->transformation, input_origin + point * float2(input->data_size)) +
               output_origin) /
              float2(output.data_size);
    }
    /* Clip the transformed data window to the output raster before drawing its outline. */
    for (const int axis : {0, 1}) {
      for (const float boundary : {0.0f, 1.0f}) {
        if (polygon.is_empty()) {
          break;
        }
        Vector<float2, 8> clipped;
        float2 previous = polygon.last();
        const auto inside = [&](const float2 point) {
          return boundary == 0.0f ? point[axis] >= boundary : point[axis] <= boundary;
        };
        for (const float2 point : polygon) {
          if (inside(point) != inside(previous)) {
            const float t = (boundary - previous[axis]) / (point[axis] - previous[axis]);
            clipped.append(previous + (point - previous) * t);
          }
          if (inside(point)) {
            clipped.append(point);
          }
          previous = point;
        }
        polygon = std::move(clipped);
      }
    }
  }

  Vector<float, 16> coordinates;
  for (const float2 point : polygon) {
    coordinates.append(point.x);
    coordinates.append(point.y);
  }
  IDProperty *metadata = buffer.metadata_for_write();
  IDP_ReplaceInGroup(
      metadata, bke::idprop::create(preview_outline_key, coordinates.as_span()).release());
}

Span<float> image_preview_outline(const ImBuf &buffer)
{
  const IDProperty *property = IDP_GetPropertyFromGroup_null(buffer.metadata(), preview_outline_key);
  if (property && property->type == IDP_ARRAY && property->subtype == IDP_FLOAT) {
    return Span(IDP_array_float_get(property), property->len);
  }
  return {};
}

}  // namespace nodes

static thread_local Vector<std::string> *active_output_names = nullptr;
static compositor::StaticCacheManager *&image_process_persistent_cache_ptr()
{
  /* Heap-allocated so static dtor never runs after GPU_exit(); freed on session teardown. */
  static compositor::StaticCacheManager *cache = nullptr;
  return cache;
}
static compositor::StaticCacheManager &image_process_persistent_cache()
{
  compositor::StaticCacheManager *&cache = image_process_persistent_cache_ptr();
  if (cache == nullptr) {
    cache = new compositor::StaticCacheManager();
  }
  return *cache;
}
void image_nodes_record_output(const char *image_name)
{
  if (active_output_names && !active_output_names->contains(std::string(image_name))) {
    active_output_names->append(image_name);
  }
}

/* Offscreen camera render hooks; assigned in ED_spacetype_node (editors). */
ImageProcessDrawViewFn image_process_view3d_fn = nullptr;
ImageProcessCameraViewRenderGPUFn image_process_camera_view_render_gpu_fn = nullptr;
ImageProcessOffscreenFreeFn image_process_offscreen_free_fn = nullptr;

static void free_static_frontier_caches();

void image_process_clear_session_caches()
{
  free_static_frontier_caches();
  if (compositor::StaticCacheManager *&cache = image_process_persistent_cache_ptr();
      cache != nullptr)
  {
    cache->free();
    delete cache;
    cache = nullptr;
  }
  nodes::node_image_shadertoy_cc::free_session_caches();
  nodes::node_image_wrangle_cc::free_session_caches();
  free_static_frontier_caches();
  nodes::node_image_fft_cc::free_session_caches();
  nodes::node_image_rasterize_geometry_cc::free_session_caches();
  nodes::node_image_geo_to_adjacency_cc::free_session_caches();
  nodes::node_image_cache_cc::free_session_caches();
  nodes::node_image_ocean_evaluate_cc::free_session_caches();
  nodes::node_image_write_at_pixel_cc::free_session_caches();
  gte_free_compute_shader_cache();
  nodes::image_sim_zone::free_session_caches();
  nodes::image_points::clear_session_geometry_caches();
  nodes::image_geometry_cache::clear_all_caches();
  if (image_process_offscreen_free_fn) {
    image_process_offscreen_free_fn();
  }
}

namespace {

using namespace compositor;

static const ComputeContext *find_image_viewer_context(const bNodeTree &tree,
                                                       const bNodeInstanceKey key,
                                                       const bNodeInstanceKey target,
                                                       const ComputeContext &context,
                                                       bke::ComputeContextCache &cache,
                                                       Set<const bNodeTree *> &parents)
{
  tree.ensure_topology_cache();
  if (key.value == target.value) {
    for (const bNode *viewer : tree.nodes_by_type("ImageNodeViewer"_ustr)) {
      if (viewer->flag & NODE_DO_OUTPUT && !viewer->is_muted()) {
        return &context;
      }
    }
    return nullptr;
  }
  if (!parents.add(&tree)) {
    return nullptr;
  }
  const ComputeContext *found = nullptr;
  for (const bNode *group : tree.group_nodes()) {
    if (!group->id || group->is_muted()) {
      continue;
    }
    const bNodeTree &child = *id_cast<const bNodeTree *>(group->id);
    const ComputeContext &child_context = cache.for_group_node(&context, group->identifier, &tree);
    found = find_image_viewer_context(
        child, bke::node_instance_key(key, &tree, group), target, child_context, cache, parents);
    if (found) {
      break;
    }
  }
  parents.remove(&tree);
  return found;
}

/* IMAGE_NODES_MVP: evaluation context that prefers GPU and captures viewer pixels. */
class ImageNodesContext : public Context {
 private:
  Main &bmain_;
  Scene &scene_;
  bNodeTree &node_tree_;
  int2 resolution_;
  const ComputeContext *active_compute_context_ = nullptr;
  const bool viewer_only_;
  bool gpu_supported_ = true;
  Vector<std::unique_ptr<Result>> owned_inputs_;
  nodes::eval_log::NodesEvalLog *eval_log_ = nullptr;

 public:
  ImageNodesContext(StaticCacheManager &cache_manager,
                    bke::ComputeContextCache &compute_context_cache,
                    Main &bmain,
                    Scene &scene,
                    bNodeTree &node_tree,
                    const int2 resolution,
                    nodes::eval_log::NodesEvalLog *eval_log,
                    const bool viewer_only)
      : Context(cache_manager, compute_context_cache),
        bmain_(bmain),
        scene_(scene),
        node_tree_(node_tree),
        resolution_(math::max(resolution, int2(1))),
        viewer_only_(viewer_only),
        eval_log_(eval_log)
  {
    active_compute_context_ = &compute_context_cache.for_data_block(nullptr, scene.id);
  }

  nodes::eval_log::NodesEvalLog *nodes_evaluation_log() const override
  {
    return eval_log_;
  }

  const Main &get_main() const override
  {
    return bmain_;
  }

  const Scene &get_scene() const override
  {
    return scene_;
  }

  Domain get_compositing_domain() const override
  {
    return Domain(resolution_);
  }

  void set_gpu_supported(const bool supported)
  {
    gpu_supported_ = supported;
  }

  bool use_gpu() const override
  {
    const char *force_cpu = std::getenv("GTE_FORCE_CPU");
    if (force_cpu != nullptr && force_cpu[0] == '1') {
      return false;
    }
    /* GPU-primary path, but never report GPU if the context was dropped (TexturePool::get()
     * would then dereference a null GPUContext at offset ~0x230). */
    return gpu_supported_ && GPU_context_active_get() != nullptr;
  }

  bool is_image_process() const override
  {
    return true;
  }

  SideEffectOutputTypes needed_side_effect_output_types() const override
  {
    const auto viewer = SideEffectOutputTypes::ViewerNode | SideEffectOutputTypes::NodePreviews;
    return viewer_only_ ? viewer : viewer | SideEffectOutputTypes::FileOutputNode;
  }

  const ComputeContext *viewer_compute_context() const override
  {
    return active_compute_context_;
  }

  ResultPrecision get_precision() const override
  {
    return ResultPrecision::Full;
  }

  void write_viewer(const Result &viewer_result) override
  {
    const Domain canvas = this->get_compositing_domain();
    const auto mode = nodes::image_backdrop_mode(node_tree_);
    const Result *result_to_write = &viewer_result;
    SimpleOperation *realization_operation = nullptr;
    Result realize_input = this->create_result(viewer_result.type(), viewer_result.precision());
    std::optional<Domain> placed_input;

    if (!viewer_result.is_single_value() && viewer_result.is_allocated()) {
      placed_input = nodes::image_preview_canvas_input(viewer_result.domain(), canvas, mode);
    }

    if (placed_input && !Domain::is_equal(*placed_input, canvas)) {
      realize_input.share_data(viewer_result);
      Domain &input_domain = realize_input.domain();
      input_domain = *placed_input;
      if (input_domain.realization_options.interpolation != Interpolation::Nearest) {
        /* Remove the realizer's centering correction: the origin alignment already places
         * texel centers correctly when source and canvas have different parity. */
        const int2 parity = int2(input_domain.data_size.x ^ canvas.data_size.x,
                                 input_domain.data_size.y ^ canvas.data_size.y);
        input_domain.transformation = math::translate(
            input_domain.transformation, float2(parity.x & 1, parity.y & 1) * 0.5f);
      }
      const InputDescriptor input_descriptor = {viewer_result.type(),
                                                InputRealizationMode::OperationDomain};
      realization_operation = RealizeOnDomainOperation::construct_if_needed(
          *this, realize_input, input_descriptor, canvas);
      if (realization_operation) {
        realization_operation->map_input_to_result(&realize_input);
        realization_operation->evaluate();
        result_to_write = &realization_operation->get_result();
      }
      else {
        realize_input.reset();
      }
    }

    Image *image = BKE_image_scene_viewer_get(&scene_);
    if (image == nullptr) {
      return;
    }

    const int2 size = canvas.data_size;

    ImageUser image_user = {};
    BLI_thread_lock(LOCK_DRAW_IMAGE);

    void *lock = nullptr;
    ImBuf *image_buffer = BKE_image_acquire_ibuf_gpu(image, &image_user, &lock);
    nodes::image_preview_set_outline(
        *image_buffer, placed_input ? &*placed_input : nullptr, canvas);

    if (int2(image_buffer->x, image_buffer->y) != size) {
      IMB_free_byte_pixels(image_buffer);
      IMB_free_float_pixels(image_buffer);
      IMB_free_gpu_textures(image_buffer);
      image_buffer->x = size.x;
      image_buffer->y = size.y;
    }

    if (this->use_gpu()) {
      /* Drop host float buffer — backdrop draws from GPU texture only. */
      IMB_free_float_pixels(image_buffer);

      const gpu::TextureFormat format =
          (result_to_write->is_allocated() && !result_to_write->is_single_value()) ?
              result_to_write->get_gpu_texture_format() :
              gpu::TextureFormat::SFLOAT_16_16_16_16;

      if (!image_buffer->gpu.texture ||
          GPU_texture_format(image_buffer->gpu.texture) != format)
      {
        gpu::Texture *texture = GPU_texture_create_2d(
            __func__, size.x, size.y, 1, format, GPU_TEXTURE_USAGE_GENERAL, nullptr);
        IMB_assign_gpu_texture(image_buffer, texture);
      }

      if (result_to_write->is_single_value()) {
        Color clear_color(0.0f, 0.0f, 0.0f, 1.0f);
        if (result_to_write->type() == ResultType::Color) {
          clear_color = result_to_write->get_single_value_default<Color>();
        }
        else if (result_to_write->type() == ResultType::Float) {
          const float v = result_to_write->get_single_value_default<float>();
          clear_color = Color(v, v, v, 1.0f);
        }
        GPU_texture_clear(image_buffer->gpu.texture, GPU_DATA_FLOAT, &clear_color);
      }
      else if (result_to_write->is_stored_on_gpu() && result_to_write->gpu_texture() != nullptr) {
        GPU_texture_copy(image_buffer->gpu.texture, *result_to_write);
      }
      else if (result_to_write->is_allocated()) {
        /* CPU-fallback nodes: upload then copy (same as compositor viewer). */
        Result gpu_result = result_to_write->upload_to_gpu(false);
        if (gpu_result.is_stored_on_gpu() && gpu_result.gpu_texture() != nullptr) {
          GPU_texture_copy(image_buffer->gpu.texture, gpu_result);
        }
        gpu_result.reset();
      }
      else {
        const float black[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        GPU_texture_clear(image_buffer->gpu.texture, GPU_DATA_FLOAT, black);
      }
      image_buffer->userflags |= IB_HOST_BUFFER_INVALID;
    }
    else {
      IMB_free_gpu_textures(image_buffer);
      IMB_free_float_pixels(image_buffer);
      IMB_alloc_float_pixels(image_buffer, 4, false);
      float *dst = image_buffer->float_data_for_write();
      const int pixel_count = size.x * size.y;
      std::memset(dst, 0, size_t(pixel_count) * 4 * sizeof(float));
      if (result_to_write->is_single_value() && result_to_write->type() == ResultType::Color) {
        const Color color = result_to_write->get_single_value_default<Color>();
        for (int i = 0; i < pixel_count; i++) {
          dst[i * 4 + 0] = color.r;
          dst[i * 4 + 1] = color.g;
          dst[i * 4 + 2] = color.b;
          dst[i * 4 + 3] = color.a;
        }
      }
      else if (result_to_write->is_allocated() && result_to_write->cpu_data().data() &&
               result_to_write->type() == ResultType::Color)
      {
        const int64_t nbytes = math::min(int64_t(pixel_count) * 4 * int64_t(sizeof(float)),
                                         result_to_write->size_in_bytes());
        std::memcpy(dst, result_to_write->cpu_data().data(), size_t(nbytes));
      }
    }

    if (result_to_write->meta_data().is_non_color_data) {
      /* Non-color / data images skip the scene view transform. */
      image->flag &= ~IMA_VIEW_AS_RENDER;
      IMB_colormanagement_assign_float_colorspace(
          image_buffer,
          IMB_colormanagement_role_colorspace_name_get(COLOR_ROLE_DATA));
    }
    else {
      image->flag |= IMA_VIEW_AS_RENDER;
      const char *to_colorspace = IMB_colormanagement_role_colorspace_name_get(
          COLOR_ROLE_SCENE_LINEAR);
      IMB_colormanagement_assign_float_colorspace(image_buffer, to_colorspace);
    }

    IMB_partial_update_mark_full(image_buffer);
    BKE_image_release_ibuf(image, image_buffer, lock);
    BLI_thread_unlock(LOCK_DRAW_IMAGE);

    if (realization_operation) {
      realization_operation->get_result().reset();
      delete realization_operation;
    }
  }

  /**
   * When cooking a tree that has Group Input interfaces (e.g. editing a node group as the
   * root), map defaults from the interface socket data so Group Input → nodes work.
   * Nested groups get real linked values from GroupNodeOperation instead.
   */
  void fill_interface_input_default(Result &result, const bNodeTreeInterfaceSocket &input_socket)
  {
    using namespace blender::compositor;
    result.allocate_single_value();
    void *data = input_socket.socket_data;
    if (!data) {
      return;
    }
    const ResultType type = get_node_interface_socket_result_type(input_socket);
    switch (type) {
      case ResultType::Float:
        result.set_single_value(static_cast<bNodeSocketValueFloat *>(data)->value);
        break;
      case ResultType::Int:
        result.set_single_value(static_cast<bNodeSocketValueInt *>(data)->value);
        break;
      case ResultType::Bool:
        result.set_single_value(static_cast<bNodeSocketValueBoolean *>(data)->value != 0);
        break;
      case ResultType::String: {
        const auto *value = static_cast<bNodeSocketValueString *>(data);
        result.set_single_value(std::string(value->value ? value->value : ""));
        break;
      }
      case ResultType::Float2: {
        const float *v = static_cast<bNodeSocketValueVector *>(data)->value;
        result.set_single_value(float2(v[0], v[1]));
        break;
      }
      case ResultType::Float3: {
        const float *v = static_cast<bNodeSocketValueVector *>(data)->value;
        result.set_single_value(float3(v[0], v[1], v[2]));
        break;
      }
      case ResultType::Float4: {
        const float *v = static_cast<bNodeSocketValueVector *>(data)->value;
        result.set_single_value(float4(v[0], v[1], v[2], v[3]));
        break;
      }
      case ResultType::Color: {
        const float *v = static_cast<bNodeSocketValueRGBA *>(data)->value;
        result.set_single_value(Color(v[0], v[1], v[2], v[3]));
        break;
      }
      case ResultType::Menu: {
        /* Store a MenuValue, not the raw identifier. Result's single-value variant also
         * contains int32_t, and Menu Switch then std::get<MenuValue> throws. */
        const auto *menu = static_cast<bNodeSocketValueMenu *>(data);
        const bool multi = (menu->runtime_flag & bke::NODE_MENU_MULTI_SELECTION) != 0 ||
                           (input_socket.flag & NODE_INTERFACE_SOCKET_MENU_MULTI_SELECTION) != 0;
        result.set_single_value(nodes::MenuValue(menu->value, multi));
        break;
      }
      default:
        /* Leave zero-initialized single value from allocate_single_value. */
        break;
    }
  }

  void pin_tree_recursive(bNodeTree &tree, Set<bNodeTree *> &visited)
  {
    if (!visited.add(&tree)) {
      return;
    }
    for (bNode &node : tree.nodes) {
      if (node.runtime != nullptr) {
        node.runtime->owner_tree = &tree;
      }
      bke::node_declaration_ensure(tree, node);
      if (node.is_group() && node.id && GS(node.id->name) == ID_NT) {
        bNodeTree &child = *reinterpret_cast<bNodeTree *>(node.id);
        if (child.type == NTREE_IMAGE && !ID_IS_LINKED(&child.id)) {
          pin_tree_recursive(child, visited);
        }
      }
    }
    tree.runtime->topology_cache_mutex.tag_dirty();
    tree.ensure_topology_cache();
    tree.ensure_interface_cache();
    for (bNode &node : tree.nodes) {
      if (node.runtime != nullptr) {
        node.runtime->owner_tree = &tree;
      }
    }
  }

  void evaluate()
  {
    using namespace blender::compositor;
    /* Python `tree.evaluate()` can run before the node tree update flushes. Force a
     * topology rebuild so compositor socket iterators are not stale.
     * Skip during nested TimeShift capture so we never invalidate the outer evaluator's
     * active topology cache on the same thread. */
    Set<bNodeTree *> visited_trees;
    if (compositor::image_process_timeshift_capture_node_id() == 0) {
      this->pin_tree_recursive(node_tree_, visited_trees);
    }
    /* ensure_topology_cache only writes owner_tree for nodes_by_id. Python-added zone
     * nodes can miss that map; pin every ListBase node so pass-through can key caches. */
    const uint previous_cook_uid = compositor::image_process_cook_tree_session_uid();
    BLI_SCOPED_DEFER([&]() {
      compositor::image_process_set_cook_tree_session_uid(previous_cook_uid);
    });
    compositor::image_process_set_cook_tree_session_uid(node_tree_.id.session_uid);
    for (bNode &node : node_tree_.nodes) {
      if (node.runtime != nullptr) {
        node.runtime->owner_tree = &node_tree_;
      }
    }

    const ComputeContext &base_compute_context = *active_compute_context_;
    const bNodeInstanceKey base_key = bke::NODE_INSTANCE_KEY_BASE;
    const bNodeInstanceKey target = node_tree_.active_viewer_key;
    if (target.value != base_key.value && target.value != 0) {
      Set<const bNodeTree *> parents;
      if (const ComputeContext *viewer = find_image_viewer_context(
              node_tree_, base_key, target, base_compute_context, this->compute_context_cache(), parents))
      {
        active_compute_context_ = viewer;
      }
    }
    /* Evaluate viewers and File Output (named Image datablock) nodes. */
    NodeGroupOperation node_group_operation(*this, node_tree_, base_compute_context);

    for (const bNodeTreeInterfaceSocket *input_socket : node_tree_.interface_inputs()) {
      const ResultType type = get_node_interface_socket_result_type(*input_socket);
      auto input_result = std::make_unique<Result>(this->create_result(type, ResultPrecision::Full));
      this->fill_interface_input_default(*input_result, *input_socket);
      node_group_operation.map_input_to_result(UString(input_socket->identifier),
                                               input_result.get());
      owned_inputs_.append(std::move(input_result));
    }

    for (const bNodeTreeInterfaceSocket *output_socket : node_tree_.interface_outputs()) {
      node_group_operation.set_is_result_needed(UString(output_socket->identifier), false);
    }

    /* A pure group does not require a CPU fence between independent image outputs.
     * Reuse the traversal above. Nested writes, readers, captures, linked or unknown
     * groups still need immediate publication in evaluation order. */
    Set<StringRef> outputs;
    const bool batch_outputs = [&]() {
      if (visited_trees.is_empty()) {
        return false;
      }
      for (const bNodeTree *tree : visited_trees) {
        for (const bNode &node : tree->nodes) {
          if (node.is_type("ImageNodeTimeShift"_ustr) || (node.id && GS(node.id->name) == ID_IM)) {
            return false;
          }
          if (node.is_group() &&
              (!node.id || !visited_trees.contains(reinterpret_cast<bNodeTree *>(node.id))))
          {
            return false;
          }
          for (const bNodeSocket &input : node.inputs) {
            if (input.type == SOCK_IMAGE) {
              return false;
            }
          }
          if (node.is_type("ImageNodeFileOutput"_ustr)) {
            const bNodeSocket *name = node.input_by_identifier("Name"_ustr);
            if (tree != &node_tree_ || !name || name->is_directly_linked() ||
                !outputs.add(name->default_value_typed<bNodeSocketValueString>()->value))
            {
              return false;
            }
          }
        }
      }
      return true;
    }();
    gpu::ComputeBatch *previous = gpu::ComputeBatch::active;
    const bool profile = compositor::image_process_profile_gpu && eval_log_;
    auto batch = this->use_gpu() && (profile || (batch_outputs && outputs.size() > 1)) ?
                     gpu::ComputeBatch::create(profile) : nullptr;
    if (batch) {
      batch->allow_readback = batch_outputs && outputs.size() > 1;
    }
    {
      gpu::ComputeBatch::active = batch.get();
      BLI_SCOPED_DEFER([&]() { gpu::ComputeBatch::active = previous; });
      node_group_operation.evaluate();
    }
    if (batch) {
      const auto start = nodes::eval_log::Clock::now();
      batch->finish();
      if (eval_log_) {
        auto &logger = eval_log_->get_local_tree_logger(base_compute_context);
        logger.execution_time += nodes::eval_log::Clock::now() - start;
      }
    }
  }
};

}  // namespace

namespace nodes {

Vector<IndexRange> image_process_cached_frame_ranges()
{
  return compositor::image_process_sim_cached_frame_ranges();
}

Vector<IndexRange> image_process_checkpoint_frame_ranges()
{
  return compositor::image_process_sim_checkpoint_frame_ranges();
}

Vector<int2> get_cached_frames_for_tree(const bNodeTree &ntree)
{
  Vector<int2> intervals;
  for (const int2 &iv : node_image_cache_cc::get_cache_node_frame_ranges(ntree)) {
    if (iv.x <= iv.y) {
      intervals.append(iv);
    }
  }
  for (const int2 &iv : image_sim_zone::get_sim_cached_frame_ranges(ntree)) {
    if (iv.x <= iv.y) {
      intervals.append(iv);
    }
  }
  if (intervals.is_empty()) {
    return intervals;
  }
  std::sort(intervals.begin(), intervals.end(), [](const int2 &a, const int2 &b) {
    return a.x != b.x ? a.x < b.x : a.y < b.y;
  });
  Vector<int2> merged;
  for (const int2 &iv : intervals) {
    if (merged.is_empty() || iv.x > merged.last().y + 1) {
      merged.append(iv);
    }
    else {
      merged.last().y = std::max(merged.last().y, iv.y);
    }
  }
  return merged;
}

}  // namespace nodes

static bool image_node_is_time_dependent_type(const bNode &node)
{
  return node.is_type("GeometryNodeSimulationInput"_ustr) ||
         node.is_type("GeometryNodeSimulationOutput"_ustr) ||
         node.is_type("ImageNodePyroSimInput"_ustr) ||
         node.is_type("ImageNodePyroSimOutput"_ustr) ||
         node.is_type("ImageNodePyroBurstSource"_ustr) ||
         node.is_type("ImageNodePyroDisturbance"_ustr) ||
         node.is_type("ImageNodePyroLight"_ustr) ||
         node.is_type("ImageNodeFlowSimInput"_ustr) ||
         node.is_type("ImageNodeFlowSimOutput"_ustr) ||
         node.is_type("ImageNodeReactionDiffusionInput"_ustr) ||
         node.is_type("ImageNodeReactionDiffusionOutput"_ustr) ||
         node.is_type("ImageNodeRippleInput"_ustr) ||
         node.is_type("ImageNodeRippleOutput"_ustr) ||
         node.is_type("ImageNodeSceneTime"_ustr) ||
         node.is_type("ImageNodeSceneFrame"_ustr) || /* alias of Scene Time */
         node.is_type("ImageNodeTimeShift"_ustr) ||
         node.is_type("ImageNodeCache"_ustr) ||
         node.is_type("ImageNodeShaderToy"_ustr) || /* iTime from Scene Time */
         node.is_type("ImageNodeCameraView"_ustr) || /* per-frame camera offscreen */
         node.is_type("GeometryNodeInputSceneTime"_ustr) ||
         node.is_type("CompositorNodeSceneTime"_ustr) ||
         node.is_type("CompositorNodeTime"_ustr) ||
         node.is_type("CompositorNodeMovieClip"_ustr) ||
         node.is_type("CompositorNodeTrackPos"_ustr) ||
         node.is_type("CompositorNodeStabilize"_ustr) ||
         node.is_type("CompositorNodePlaneTrackDeform"_ustr) ||
         node.is_type("CompositorNodeMovieDistortion"_ustr) ||
         node.is_type("CompositorNodeKeyingScreen"_ustr);
}

static bool image_group_needs_frame(const bNodeTree &ntree, Set<const bNodeTree *> &visited)
{
  if (!visited.add(&ntree)) {
    return false;
  }
  if (BKE_animdata_id_is_animated(&ntree.id)) {
    return true;
  }
  ntree.ensure_topology_cache();
  for (const bNode *node : ntree.all_nodes()) {
    if (node->is_muted()) {
      continue;
    }
    if (image_node_is_time_dependent_type(*node)) {
      return true;
    }
    if ((node->is_group() || node->is_type("ImageNodeImportGeo"_ustr) ||
         node->is_type("ImageNodeImportPoints"_ustr)) &&
        node->id && GS(node->id->name) == ID_NT &&
        image_group_needs_frame(*reinterpret_cast<const bNodeTree *>(node->id), visited))
    {
      return true;
    }
  }
  return false;
}

/** True when walking backward from `terminal` hits a time-dependent node (or animated tree). */
static bool image_terminal_demand_needs_frame(const bNodeTree &ntree, const bNode &terminal)
{
  ntree.ensure_topology_cache();
  if (BKE_animdata_id_is_animated(&ntree.id)) {
    return true;
  }

  Stack<const bNode *> stack;
  Set<const bNode *> visited;
  Set<const bNodeTree *> visited_groups;
  stack.push(&terminal);

  while (!stack.is_empty()) {
    const bNode *node = stack.pop();
    if (!visited.add(node) || node->is_muted()) {
      continue;
    }

    if (image_node_is_time_dependent_type(*node)) {
      return true;
    }

    if ((node->is_group() || node->is_type("ImageNodeImportGeo"_ustr) ||
         node->is_type("ImageNodeImportPoints"_ustr)) &&
        node->id && GS(node->id->name) == ID_NT)
    {
      /* Group bodies and referenced GeometryNodeTrees can contain time dependencies too. */
      const bNodeTree &group = *reinterpret_cast<const bNodeTree *>(node->id);
      if (image_group_needs_frame(group, visited_groups)) {
        return true;
      }
    }

    for (const bNodeSocket *input : node->input_sockets()) {
      if (!input->is_available()) {
        continue;
      }
      for (const bNodeSocket *from : input->logically_linked_sockets()) {
        stack.push(&from->owner_node());
      }
    }
  }

  return false;
}

/**
 * Terminals (Viewer / Image Output) whose demand path needs the scene frame.
 * Used for partial frame cooks so Fluid preview does not re-evaluate independent modules.
 */
Vector<int> ntreeImageNodesFrameCookTerminals(const bNodeTree &ntree)
{
  ntree.ensure_topology_cache();
  Vector<int> ids;
  for (const bNode *node : ntree.all_nodes()) {
    const bool is_viewer = node->is_type("ImageNodeViewer"_ustr) ||
                           node->is_type("CompositorNodeViewer"_ustr);
    const bool is_output = node->is_type("ImageNodeFileOutput"_ustr) ||
                           node->is_type("CompositorNodeOutputFile"_ustr) ||
                           node->is_type("ImageNodeBakeImage"_ustr);
    if (node->is_muted() || (!is_viewer && !is_output) ||
        (is_viewer && (node->flag & NODE_DO_OUTPUT) == 0))
    {
      continue;
    }
    if (image_terminal_demand_needs_frame(ntree, *node)) {
      ids.append(node->identifier);
    }
  }
  return ids;
}

bool image_nodes_eval_timeshift_subgraph(Main &bmain,
                                         Scene &scene,
                                         bNodeTree &ntree,
                                         const int target_frame,
                                         const int2 resolution,
                                         const int capture_node_id)
{
  if (ntree.type != NTREE_IMAGE || capture_node_id == 0) {
    return false;
  }
  const int saved_cfra = scene.r.cfra;
  const int saved_capture = compositor::image_process_timeshift_capture_node_id();
  struct RestoreGuard {
    Scene &sc;
    int cfra;
    int cap;
    ~RestoreGuard()
    {
      sc.r.cfra = cfra;
      compositor::image_process_set_timeshift_capture_node_id(cap);
    }
  } guard{scene, saved_cfra, saved_capture};

  scene.r.cfra = target_frame;
  compositor::image_process_set_timeshift_capture_node_id(capture_node_id);

  compositor::StaticCacheManager &cache_manager = image_process_persistent_cache();
  bke::ComputeContextCache compute_context_cache;
  ImageNodesContext context(cache_manager,
                            compute_context_cache,
                            bmain,
                            scene,
                            ntree,
                            resolution,
                            nullptr,
                            false);
  context.set_gpu_supported(DRW_gpu_context_is_enabled());
  context.evaluate();
  return true;
}

/* -------------------------------------------------------------------- */
/** \name Automatic Static-Subgraph GPU Frontier Cache
 *
 * Memoizes frame-invariant subgraphs feeding into dynamic/simulation nodes across frames.
 * Any static frontier node whose upstream tree content, resolution, and static object state
 * are unchanged skips its entire upstream branch in scheduler.cc and serves its cached
 * GPU-resident textures via zero-copy Result::share_data().
 * \{ */

struct StaticFrontierOutput {
  compositor::ResultType type = compositor::ResultType::Color;
  compositor::ResultPrecision precision = compositor::ResultPrecision::Full;
  compositor::Domain domain = compositor::Domain::identity();
  bool is_single_value = false;
  gpu::Texture *gpu_tex = nullptr;
  gpu::TextureFormat gpu_fmt = gpu::TextureFormat::SFLOAT_32_32_32_32;
  alignas(16) uint8_t single_bytes[64] = {};

  void release()
  {
    if (gpu_tex) {
      GPU_texture_free(gpu_tex);
      gpu_tex = nullptr;
    }
  }
};

struct StaticFrontierKey {
  uint tree_uid = 0;
  int32_t node_id = 0;

  uint64_t hash() const
  {
    return get_default_hash(tree_uid, node_id);
  }
  bool operator==(const StaticFrontierKey &o) const
  {
    return tree_uid == o.tree_uid && node_id == o.node_id;
  }
};

struct StaticFrontierEntry {
  uint64_t signature = 0;
  int2 resolution = int2(0);
  Map<std::string, StaticFrontierOutput> outputs;

  void release()
  {
    for (StaticFrontierOutput &o : outputs.values()) {
      o.release();
    }
    outputs.clear();
  }
};

struct StaticFileOutputPublished {
  uint64_t signature = 0;
  int2 resolution = int2(0);
  uint image_uid = 0;
  std::string image_name;
};

struct StaticFrontierCacheState {
  Map<StaticFrontierKey, StaticFrontierEntry> entries;
  Map<StaticFrontierKey, StaticFileOutputPublished> file_outputs;
};

static StaticFrontierCacheState &static_frontier_cache()
{
  static StaticFrontierCacheState state;
  return state;
}

static void free_static_frontier_caches()
{
  StaticFrontierCacheState &cache = static_frontier_cache();
  for (StaticFrontierEntry &entry : cache.entries.values()) {
    entry.release();
  }
  cache.entries.clear();
  cache.file_outputs.clear();
}

struct ActiveStaticFrontierPlan {
  uint tree_uid = 0;
  uint64_t signature = 0;
  int2 resolution = int2(0);
  Main *bmain = nullptr;
  Set<int32_t> frontier_node_ids;
  Set<int32_t> hit_node_ids;
  Set<int32_t> static_file_output_ids;
  Set<int32_t> hit_file_output_ids;
};

static thread_local const ActiveStaticFrontierPlan *g_active_static_plan = nullptr;

static bool object_is_potentially_animated(const Object *ob)
{
  if (!ob) {
    return false;
  }
  if (BKE_animdata_id_is_animated(&ob->id)) {
    return true;
  }
  if (ob->data && BKE_animdata_id_is_animated(ob->data)) {
    return true;
  }
  if (!BLI_listbase_is_empty(&ob->modifiers) || ob->parent != nullptr ||
      !BLI_listbase_is_empty(&ob->constraints))
  {
    return true;
  }
  return false;
}

static bool image_node_is_intrinsic_dynamic(const bNode &node,
                                            const bke::bNodeTreeZones *zones,
                                            const Scene &scene,
                                            Set<const bNodeTree *> &visited_groups)
{
  if (node.is_muted()) {
    return false;
  }
  if (zones && zones->get_zone_by_node(node.identifier) != nullptr) {
    return true;
  }
  if (image_node_is_time_dependent_type(node)) {
    return true;
  }
  if (node.is_type("ImageNodePaint"_ustr) || node.is_type("CompositorNodeImage"_ustr)) {
    if (node.id && GS(node.id->name) == ID_IM) {
      const Image *ima = reinterpret_cast<const Image *>(node.id);
      if (ELEM(ima->source, IMA_SRC_SEQUENCE, IMA_SRC_MOVIE)) {
        return true;
      }
    }
  }
  if ((node.is_group() || node.is_type("ImageNodeImportGeo"_ustr) ||
       node.is_type("ImageNodeImportPoints"_ustr)) &&
      node.id && GS(node.id->name) == ID_NT)
  {
    const bNodeTree &group = *reinterpret_cast<const bNodeTree *>(node.id);
    if (image_group_needs_frame(group, visited_groups)) {
      return true;
    }
  }
  if (node.is_type("ImageNodeImportGeo"_ustr)) {
    /* Collection mode is conservatively treated as dynamic; pure static Object mode is static. */
    if (node.custom1 == 2 /* Collection */) {
      return true;
    }
    for (const bNodeSocket *s : node.input_sockets()) {
      if (s && s->is_available() && s->type == SOCK_OBJECT && !s->is_directly_linked() &&
          s->default_value)
      {
        const Object *ob = s->default_value_typed<bNodeSocketValueObject>()->value;
        if (object_is_potentially_animated(ob)) {
          return true;
        }
      }
      if (s && s->is_available() && s->type == SOCK_COLLECTION && !s->is_directly_linked() &&
          s->default_value && s->default_value_typed<bNodeSocketValueCollection>()->value != nullptr)
      {
        return true;
      }
    }
  }
  if (node.is_type("ImageNodePyroFromVolume"_ustr) || node.is_type("ImageNodeRasterizeSetup"_ustr))
  {
    for (const bNodeSocket *s : node.input_sockets()) {
      if (s && s->is_available() && s->type == SOCK_OBJECT && !s->is_directly_linked() &&
          s->default_value)
      {
        const Object *ob = s->default_value_typed<bNodeSocketValueObject>()->value;
        if (object_is_potentially_animated(ob)) {
          return true;
        }
      }
    }
    if (node.is_type("ImageNodeRasterizeSetup"_ustr) && scene.camera &&
        object_is_potentially_animated(scene.camera))
    {
      return true;
    }
  }
  return false;
}

static uint64_t compute_static_frontier_signature(const bNodeTree &ntree,
                                                  const Scene &scene,
                                                  const int2 resolution)
{
  uint64_t h = get_default_hash(ntree.id.session_uid, resolution.x, resolution.y);
  h = get_default_hash(h, nodes::image_geometry_cache::compute_node_tree_content_hash(ntree));
  ViewLayer *vl = BKE_view_layer_default_view(&scene);
  const Depsgraph *depsgraph = vl ? BKE_scene_get_depsgraph(&const_cast<Scene &>(scene), vl) :
                                    nullptr;
  for (const bNode *node : ntree.all_nodes()) {
    if (!node || node->is_muted()) {
      continue;
    }
    h = get_default_hash(h, node->custom3, node->custom4);
    /* Hash Wrangle Text datablock lines so live script edits invalidate immediately. */
    if (node->is_type("ImageNodeWrangle"_ustr) && node->id && GS(node->id->name) == ID_TXT) {
      const Text *txt = reinterpret_cast<const Text *>(node->id);
      int line_idx = 0;
      for (const TextLine &tl : txt->lines) {
        if (tl.line) {
          h = get_default_hash(h, line_idx, StringRef(tl.line));
        }
        line_idx++;
      }
    }
    /* Hash referenced Image datablock dimensions/buffer pointer so repaints invalidate. */
    if (node->id && GS(node->id->name) == ID_IM) {
      const Image *ima = reinterpret_cast<const Image *>(node->id);
      h = get_default_hash(h, ima->id.session_uid, ima->source, ima->flag);
    }
    /* Hash static Object transforms + mesh pointer/counts so moving/editing objects invalidates. */
    for (const bNodeSocket *s : node->input_sockets()) {
      if (s && s->is_available() && s->type == SOCK_OBJECT && !s->is_directly_linked() &&
          s->default_value)
      {
        const Object *ob = s->default_value_typed<bNodeSocketValueObject>()->value;
        if (ob) {
          const Object *eval_ob = depsgraph ? DEG_get_evaluated(depsgraph, ob) : ob;
          if (!eval_ob) {
            eval_ob = ob;
          }
          h = get_default_hash(h, eval_ob->id.session_uid);
          const float4x4 &mat = eval_ob->object_to_world();
          for (int c = 0; c < 4; c++) {
            h = get_default_hash(h, mat[c].x, mat[c].y, mat[c].z, mat[c].w);
          }
          if (eval_ob->type == OB_MESH) {
            const Mesh *m = BKE_object_get_evaluated_mesh(eval_ob);
            if (!m) {
              m = BKE_object_get_original_mesh(const_cast<Object *>(eval_ob));
            }
            if (m) {
              h = get_default_hash(h,
                                   m->verts_num,
                                   m->edges_num,
                                   m->faces_num,
                                   m->corners_num,
                                   uintptr_t(m->vert_positions().data()));
            }
          }
        }
      }
    }
  }
  return h;
}

static bool is_terminal_node_type(const bNode &node)
{
  return node.is_type("ImageNodeViewer"_ustr) || node.is_type("CompositorNodeViewer"_ustr) ||
         node.is_type("ImageNodeFileOutput"_ustr) || node.is_type("CompositorNodeOutputFile"_ustr) ||
         node.is_type("ImageNodeBakeImage"_ustr);
}

static bool is_cacheable_frontier_node(const bNode &node)
{
  if (node.is_muted() || node.is_reroute() || node.is_frame() || node.is_group_input() ||
      node.is_group_output() || is_terminal_node_type(node))
  {
    return false;
  }
  if (node.is_type("ImageNodeGeoToAdjacency"_ustr) ||
      node.is_type("ImageNodeRasterizeGeometry"_ustr) ||
      node.is_type("ImageNodeImportGeo"_ustr) || node.is_type("ImageNodeImportPoints"_ustr) ||
      node.is_type("ImageNodeCache"_ustr))
  {
    /* Already have dedicated zero-copy / geometry caches or output Bundles/Geometry. */
    return false;
  }
  for (const bNodeSocket *out : node.output_sockets()) {
    if (!out || !out->is_available() || !out->is_directly_linked()) {
      continue;
    }
    if (!ELEM(out->type, SOCK_RGBA, SOCK_FLOAT, SOCK_VECTOR, SOCK_INT, SOCK_BOOLEAN)) {
      return false;
    }
  }
  return true;
}

static bool image_exists_with_uid(Main *bmain, const uint image_uid)
{
  if (!bmain || image_uid == 0) {
    return false;
  }
  for (Image &ima : bmain->images) {
    if (ima.id.session_uid == image_uid) {
      return true;
    }
  }
  return false;
}

static void build_static_frontier_plan(ActiveStaticFrontierPlan &plan,
                                       Main &bmain,
                                       const Scene &scene,
                                       const bNodeTree &ntree,
                                       const int2 resolution)
{
  plan.tree_uid = ntree.id.session_uid;
  plan.resolution = resolution;
  plan.bmain = &bmain;
  if (BKE_animdata_id_is_animated(&ntree.id) ||
      compositor::image_process_timeshift_capture_node_id() != 0)
  {
    return;
  }

  ntree.ensure_topology_cache();
  const Span<const bNode *> topo_nodes = ntree.toposort_left_to_right();
  const bke::bNodeTreeZones *zones = ntree.zones();
  Set<const bNodeTree *> visited_groups;

  Set<int32_t> dynamic_ids;
  bool any_dynamic = false;
  for (const bNode *node : topo_nodes) {
    if (!node) {
      continue;
    }
    bool dyn = image_node_is_intrinsic_dynamic(*node, zones, scene, visited_groups);
    if (!dyn) {
      for (const bNodeSocket *in : node->input_sockets()) {
        if (!in || !in->is_available()) {
          continue;
        }
        for (const bNodeSocket *from : in->logically_linked_sockets()) {
          if (dynamic_ids.contains(from->owner_node().identifier)) {
            dyn = true;
            break;
          }
        }
        if (dyn) {
          break;
        }
      }
    }
    if (dyn) {
      dynamic_ids.add(node->identifier);
      any_dynamic = true;
    }
  }

  if (!any_dynamic) {
    return;
  }

  plan.signature = compute_static_frontier_signature(ntree, scene, resolution);
  const StaticFrontierCacheState &cache = static_frontier_cache();

  for (const bNode *node : topo_nodes) {
    if (!node || node->is_muted() || dynamic_ids.contains(node->identifier)) {
      continue;
    }
    if (node->is_type("ImageNodeFileOutput"_ustr)) {
      const bNodeSocket *img_in = node->input_by_identifier("Image"_ustr);
      if (img_in && img_in->is_directly_linked()) {
        plan.static_file_output_ids.add(node->identifier);
        const StaticFrontierKey key{plan.tree_uid, node->identifier};
        if (const StaticFileOutputPublished *pub = cache.file_outputs.lookup_ptr(key)) {
          if (pub->signature == plan.signature && pub->resolution == plan.resolution &&
              image_exists_with_uid(&bmain, pub->image_uid))
          {
            plan.hit_file_output_ids.add(node->identifier);
          }
        }
      }
      continue;
    }
    if (!is_cacheable_frontier_node(*node)) {
      continue;
    }
    bool feeds_dynamic = false;
    for (const bNodeSocket *out : node->output_sockets()) {
      if (!out || !out->is_available()) {
        continue;
      }
      for (const bNodeSocket *to : out->logically_linked_sockets()) {
        const bNode &to_node = to->owner_node();
        if (dynamic_ids.contains(to_node.identifier) || is_terminal_node_type(to_node)) {
          feeds_dynamic = true;
          break;
        }
      }
      if (feeds_dynamic) {
        break;
      }
    }
    if (!feeds_dynamic) {
      continue;
    }
    plan.frontier_node_ids.add(node->identifier);
    const StaticFrontierKey key{plan.tree_uid, node->identifier};
    if (const StaticFrontierEntry *entry = cache.entries.lookup_ptr(key)) {
      if (entry->signature == plan.signature && entry->resolution == plan.resolution &&
          !entry->outputs.is_empty())
      {
        plan.hit_node_ids.add(node->identifier);
      }
    }
  }
}

static bool image_process_static_cache_load(const compositor::Context &context,
                                            const bNode &node,
                                            compositor::NodeOperation &operation)
{
  const ActiveStaticFrontierPlan *plan = g_active_static_plan;
  if (!plan || !context.use_gpu() || node.owner_tree().id.session_uid != plan->tree_uid) {
    return false;
  }
  const StaticFrontierKey key{plan->tree_uid, node.identifier};
  StaticFrontierCacheState &cache = static_frontier_cache();

  if (plan->hit_file_output_ids.contains(node.identifier)) {
    if (const StaticFileOutputPublished *pub = cache.file_outputs.lookup_ptr(key)) {
      if (!pub->image_name.empty()) {
        image_nodes_record_output(pub->image_name.c_str());
      }
      return true;
    }
    return false;
  }

  if (!plan->hit_node_ids.contains(node.identifier)) {
    return false;
  }
  const StaticFrontierEntry *entry = cache.entries.lookup_ptr(key);
  if (!entry || entry->signature != plan->signature || entry->resolution != plan->resolution) {
    return false;
  }

  /* Pre-validate every required output socket before mutating any Result. */
  for (const bNodeSocket *out : node.output_sockets()) {
    if (!out || !out->is_available() || !operation.has_result(out->identifier)) {
      continue;
    }
    const compositor::Result &res = operation.get_result(out->identifier_ustr());
    if (!operation.is_result_needed(out->identifier_ustr())) {
      continue;
    }
    const StaticFrontierOutput *co = entry->outputs.lookup_ptr_as(out->identifier);
    if (!co || co->type != res.type() || co->precision != res.precision()) {
      return false;
    }
    if (!co->is_single_value) {
      if (!co->gpu_tex || GPU_texture_format(co->gpu_tex) != res.get_gpu_texture_format()) {
        return false;
      }
    }
  }

  for (const bNodeSocket *out : node.output_sockets()) {
    if (!out || !out->is_available() || !operation.has_result(out->identifier)) {
      continue;
    }
    compositor::Result &res = operation.get_result(out->identifier_ustr());
    if (!operation.is_result_needed(out->identifier_ustr())) {
      continue;
    }
    const StaticFrontierOutput &co = entry->outputs.lookup_as(out->identifier);
    if (co.is_single_value) {
      res.allocate_single_value();
      switch (co.type) {
        case compositor::ResultType::Float: {
          float v = 0.0f;
          std::memcpy(&v, co.single_bytes, sizeof(v));
          res.set_single_value(v);
          break;
        }
        case compositor::ResultType::Int: {
          int v = 0;
          std::memcpy(&v, co.single_bytes, sizeof(v));
          res.set_single_value(v);
          break;
        }
        case compositor::ResultType::Bool: {
          bool v = false;
          std::memcpy(&v, co.single_bytes, sizeof(v));
          res.set_single_value(v);
          break;
        }
        case compositor::ResultType::Float2: {
          float2 v(0.0f);
          std::memcpy(&v, co.single_bytes, sizeof(v));
          res.set_single_value(v);
          break;
        }
        case compositor::ResultType::Float3: {
          float3 v(0.0f);
          std::memcpy(&v, co.single_bytes, sizeof(v));
          res.set_single_value(v);
          break;
        }
        case compositor::ResultType::Float4: {
          float4 v(0.0f);
          std::memcpy(&v, co.single_bytes, sizeof(v));
          res.set_single_value(v);
          break;
        }
        case compositor::ResultType::Color: {
          compositor::Color v(0.0f, 0.0f, 0.0f, 1.0f);
          std::memcpy(&v, co.single_bytes, sizeof(v));
          res.set_single_value(v);
          break;
        }
        default:
          break;
      }
    }
    else {
      res.share_data(co.gpu_tex, nullptr);
      res.set_transformation(co.domain.transformation);
    }
  }
  return true;
}

static void image_process_static_cache_store(const compositor::Context &context,
                                             const bNode &node,
                                             compositor::NodeOperation &operation)
{
  const ActiveStaticFrontierPlan *plan = g_active_static_plan;
  if (!plan || !context.use_gpu() || node.owner_tree().id.session_uid != plan->tree_uid) {
    return;
  }
  const StaticFrontierKey key{plan->tree_uid, node.identifier};
  StaticFrontierCacheState &cache = static_frontier_cache();

  if (plan->static_file_output_ids.contains(node.identifier)) {
    const Image *ima = (node.id && GS(node.id->name) == ID_IM) ?
                           reinterpret_cast<const Image *>(node.id) :
                           nullptr;
    if (!ima && plan->bmain) {
      if (const bNodeSocket *name_sock = node.input_by_identifier("Name"_ustr)) {
        if (!name_sock->is_directly_linked() && name_sock->default_value) {
          const char *name = name_sock->default_value_typed<bNodeSocketValueString>()->value;
          if (name && name[0] != '\0') {
            ima = reinterpret_cast<const Image *>(
                BKE_libblock_find_name(plan->bmain, ID_IM, name));
          }
        }
      }
    }
    if (ima) {
      StaticFileOutputPublished pub;
      pub.signature = plan->signature;
      pub.resolution = plan->resolution;
      pub.image_uid = ima->id.session_uid;
      pub.image_name = ima->id.name + 2;
      cache.file_outputs.add_overwrite(key, std::move(pub));
    }
    return;
  }

  if (!plan->frontier_node_ids.contains(node.identifier)) {
    return;
  }

  StaticFrontierEntry new_entry;
  new_entry.signature = plan->signature;
  new_entry.resolution = plan->resolution;

  bool all_ok = true;
  bool any_output = false;
  for (const bNodeSocket *out : node.output_sockets()) {
    if (!out || !out->is_available() || !operation.has_result(out->identifier)) {
      continue;
    }
    const compositor::Result &res = operation.get_result(out->identifier_ustr());
    if (!operation.is_result_needed(out->identifier_ustr())) {
      continue;
    }
    if (!res.is_allocated()) {
      all_ok = false;
      break;
    }
    StaticFrontierOutput co;
    co.type = res.type();
    co.precision = res.precision();
    co.domain = res.domain();
    if (res.is_single_value()) {
      co.is_single_value = true;
      switch (co.type) {
        case compositor::ResultType::Float: {
          const float v = res.get_single_value<float>();
          std::memcpy(co.single_bytes, &v, sizeof(v));
          break;
        }
        case compositor::ResultType::Int: {
          const int v = res.get_single_value<int>();
          std::memcpy(co.single_bytes, &v, sizeof(v));
          break;
        }
        case compositor::ResultType::Bool: {
          const bool v = res.get_single_value<bool>();
          std::memcpy(co.single_bytes, &v, sizeof(v));
          break;
        }
        case compositor::ResultType::Float2: {
          const float2 v = res.get_single_value<float2>();
          std::memcpy(co.single_bytes, &v, sizeof(v));
          break;
        }
        case compositor::ResultType::Float3: {
          const float3 v = res.get_single_value<float3>();
          std::memcpy(co.single_bytes, &v, sizeof(v));
          break;
        }
        case compositor::ResultType::Float4: {
          const float4 v = res.get_single_value<float4>();
          std::memcpy(co.single_bytes, &v, sizeof(v));
          break;
        }
        case compositor::ResultType::Color: {
          const compositor::Color v = res.get_single_value<compositor::Color>();
          std::memcpy(co.single_bytes, &v, sizeof(v));
          break;
        }
        default:
          all_ok = false;
          break;
      }
      if (!all_ok) {
        break;
      }
    }
    else if (res.is_stored_on_gpu() && res.gpu_texture() != nullptr) {
      gpu::Texture *src = res.gpu_texture();
      const int w = GPU_texture_width(src);
      const int h = GPU_texture_height(src);
      const gpu::TextureFormat fmt = GPU_texture_format(src);
      const eGPUTextureUsage usage = GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_ATTACHMENT;
      gpu::Texture *dst = GPU_texture_create_2d(
          "gte_static_frontier", w, h, 1, fmt, usage, nullptr);
      if (!dst) {
        all_ok = false;
        break;
      }
      GPU_memory_barrier(GPUBarrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_UPDATE));
      GPU_texture_copy(dst, src);
      co.gpu_tex = dst;
      co.gpu_fmt = fmt;
    }
    else {
      all_ok = false;
      break;
    }
    new_entry.outputs.add_overwrite(out->identifier, std::move(co));
    any_output = true;
  }

  if (!all_ok || !any_output) {
    new_entry.release();
    return;
  }

  StaticFrontierEntry &slot = cache.entries.lookup_or_add_default(key);
  slot.release();
  slot = std::move(new_entry);

  /* Bound VRAM usage by capping cached static frontier nodes. */
  if (cache.entries.size() > 64) {
    StaticFrontierKey evict_key{};
    bool found = false;
    for (const auto &item : cache.entries.items()) {
      if (!(item.key == key)) {
        evict_key = item.key;
        found = true;
        break;
      }
    }
    if (found) {
      cache.entries.lookup(evict_key).release();
      cache.entries.remove(evict_key);
    }
  }
}

/** \} */

static bool image_process_input_skip_predicate(const compositor::Context &context,
                                               const bNode &node,
                                               const bNodeSocket &input)
{
  if (const ActiveStaticFrontierPlan *plan = g_active_static_plan;
      plan != nullptr && node.owner_tree().id.session_uid == plan->tree_uid)
  {
    if (plan->hit_node_ids.contains(node.identifier) ||
        plan->hit_file_output_ids.contains(node.identifier))
    {
      return true;
    }
  }
  if (node.is_type("ImageNodeCache"_ustr)) {
    return nodes::node_image_cache_cc::should_skip_upstream_image_input(
        context, node, input.identifier);
  }
  if (StringRef(input.identifier) != "Image") {
    return false;
  }
  if (node.is_type("ImageNodeTimeShift"_ustr)) {
    return nodes::node_image_time_shift_cc::should_skip_upstream_image_input(context, node);
  }
  if (node.is_type("ImageNodePyroSimOutput"_ustr)) {
    const uint session_uid = nodes::image_sim_zone::node_tree_session_uid(node);
    const int32_t output_id = node.identifier;
    const int frame = context.get_frame_number();
    const Scene &scene = context.get_scene();
    if (nodes::pyro3d::should_hold_solved_frame(session_uid, output_id, frame, scene)) {
      if (const nodes::pyro3d::Pyro3DSimSession *s = nodes::pyro3d::lookup_session_ptr(
              session_uid, output_id))
      {
        int res_dim = 96;
        if (const bNodeSocket *rs = node.input_by_identifier("Voxel Resolution"_ustr)) {
          if (!rs->is_directly_linked()) {
            if (const bNodeSocketValueInt *iv = rs->default_value_typed<bNodeSocketValueInt>()) {
              res_dim = iv->value;
            }
          }
          else {
            return false;
          }
        }
        const int3 res = nodes::pyro3d::sanitize_voxel_res(res_dim);
        if (s->committed && s->committed->virtual_res == res.x) {
          return true;
        }
      }
    }
  }
  return false;
}

bool ntreeImageNodesEvaluate(Main &bmain,
                             Scene &scene,
                             bNodeTree &ntree,
                             bool *r_used_gpu,
                             const int2 resolution,
                             const bool profile_gpu,
                             const bool viewer_only)
{
  compositor::image_process_set_input_skip_fn(image_process_input_skip_predicate);
  compositor::image_process_set_static_cache_fns(image_process_static_cache_load,
                                                 image_process_static_cache_store);
  if (ntree.type != NTREE_IMAGE) {
    if (r_used_gpu) {
      *r_used_gpu = false;
    }
    return false;
  }

  /* Keep the last domain when the editor is switched away or its area is closed. */
  ntree.runtime->image_process_resolution = math::max(resolution, int2(1));

  bool used_gpu = false;

  auto cook_once = [&](nodes::eval_log::NodesEvalLog *eval_log) {
    StaticCacheManager &cache_manager = image_process_persistent_cache();
    bke::ComputeContextCache compute_context_cache;
    ImageNodesContext context(cache_manager,
                              compute_context_cache,
                              bmain,
                              scene,
                              ntree,
                              resolution,
                              eval_log,
                              viewer_only);

    DRW_gpu_context_enable();
    const bool gpu_enabled = DRW_gpu_context_is_enabled();
    context.set_gpu_supported(gpu_enabled);

    /* Fresh sim input snapshots each cook so Output→Input feedback is not skipped. */
    nodes::pyro3d::perf_begin_cook();
    compositor::image_process_prepare_cook();
    nodes::image_sim_zone::prepare_cook();

    Vector<std::string> output_names;
    auto *previous_output_names = active_output_names;
    active_output_names = &output_names;
    const bool previous_profile = compositor::image_process_profile_gpu;
    compositor::image_process_profile_gpu = profile_gpu && eval_log;
    ActiveStaticFrontierPlan static_plan;
    const ActiveStaticFrontierPlan *prev_static_plan = g_active_static_plan;
    if (gpu_enabled) {
      build_static_frontier_plan(static_plan, bmain, scene, ntree, resolution);
      if (!static_plan.frontier_node_ids.is_empty() ||
          !static_plan.static_file_output_ids.is_empty())
      {
        g_active_static_plan = &static_plan;
      }
    }
    context.evaluate();
    g_active_static_plan = prev_static_plan;
    compositor::image_process_profile_gpu = previous_profile;
    active_output_names = previous_output_names;
    io::serialize::ArrayValue names;
    for (const std::string &name : output_names) names.append_str(name);
    std::ostringstream names_json;
    io::serialize::JsonFormatter().serialize(names_json, names);
    ntree.runtime->image_output_names_json = names_json.str();
    used_gpu = context.use_gpu();

    /* Preserve compiled compute shaders across different ImageNodeTrees so cooking tree B never
     * evicts and forces recompilation of shaders used by tree A. */
    compositor::CachedShaderContainer saved_shaders;
    std::swap(cache_manager.cached_shaders, saved_shaders);
    cache_manager.reset();
    std::swap(cache_manager.cached_shaders, saved_shaders);
    if (gpu_enabled) {
      const bool perf = nodes::pyro3d::perf_log_enabled();
      const auto sync_t0 = perf ? std::chrono::steady_clock::now() :
                                  std::chrono::steady_clock::time_point{};
      gpu::TexturePool::get().reset();
      GPU_render_step(true);
      GPU_flush();
      static const bool sync_debug = (std::getenv("GTE_PYRO3D_SYNC_DEBUG") != nullptr &&
                                      std::getenv("GTE_PYRO3D_SYNC_DEBUG")[0] != '0');
      if (perf || sync_debug) {
        GPU_finish();
      }
      if (perf) {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - sync_t0)
                              .count();
        nodes::pyro3d::perf_record_frame_sync(ms);
      }
    }
    nodes::pyro3d::perf_end_cook(scene.r.cfra);
    DRW_gpu_context_disable();
  };

  /* Preview advances once at the requested frame. Only an explicit bake owns a frame loop. */
  /* Fresh log for the final (view) cook so timings match the latest evaluation.
   * For partial terminal-filtered cooks, chain the previous log so unaffected Viewers keep
   * their on-node preview thumbnails. */
  auto eval_log = std::make_unique<nodes::eval_log::NodesEvalLog>();
  if ((viewer_only || compositor::image_process_terminal_filter_active()) &&
      ntree.runtime->image_process_eval_log)
  {
    eval_log->set_base_log(std::shared_ptr<nodes::eval_log::NodesEvalLog>(
                               std::move(ntree.runtime->image_process_eval_log)),
                           true);
  }
  cook_once(eval_log.get());

  /* Publish log for Node Editor timing overlay (SN_OVERLAY_SHOW_TIMINGS). */
  ntree.runtime->image_process_eval_log = std::move(eval_log);

  /* Do NOT tag Point Stamp / call BKE_main_ensure_invariants here.
   * That rebuilds context-dependent sockets and can re-enter Image Process cook every frame
   * (severe lag / "memory explosion"). Bundle UI updates when the user Syncs Separate Bundle
   * or when Point Stamp update runs from real graph edits. */

  if (r_used_gpu) {
    *r_used_gpu = used_gpu;
  }

  return true;
}

void ntreeImageNodesInvalidateDirtySimZones(const bNodeTree &ntree, const Span<int32_t> dirty_ids)
{
  if (ntree.type != NTREE_IMAGE || dirty_ids.is_empty()) {
    return;
  }
  ntree.ensure_topology_cache();
  Stack<const bNode *> pending;
  Set<const bNode *> visited;
  for (const int32_t id : dirty_ids) {
    if (const bNode *node = ntree.node_by_id(id)) {
      pending.push(node);
    }
  }
  const uint uid = ntree.id.session_uid;
  bool invalidated_any = false;
  while (!pending.is_empty()) {
    const bNode *node = pending.pop();
    if (!node || !visited.add(node)) {
      continue;
    }
    if (node->is_type("ImageNodePyroSimOutput"_ustr) ||
        node->is_type("ImageNodeFlowSimOutput"_ustr) ||
        node->is_type("ImageNodeReactionDiffusionOutput"_ustr) ||
        node->is_type("ImageNodeRippleOutput"_ustr))
    {
      if (!invalidated_any) {
        DRW_gpu_context_enable();
        invalidated_any = true;
      }
      nodes::image_sim_zone::reset_zone(uid, node->identifier);
      /* Do NOT propagate past a SimOutput into unrelated downstream zones unless linked;
       * still allow chained zones by continuing forward walk. */
    }
    if (node->storage && (node->is_type("ImageNodePyroSimInput"_ustr) ||
                          node->is_type("ImageNodeFlowSimInput"_ustr) ||
                          node->is_type("ImageNodeReactionDiffusionInput"_ustr) ||
                          node->is_type("ImageNodeRippleInput"_ustr)))
    {
      const int out_id = static_cast<const NodeImageSimZoneInput *>(node->storage)->output_node_id;
      if (const bNode *out_node = ntree.node_by_id(out_id)) {
        pending.push(out_node);
      }
    }
    for (const bNodeSocket *output : node->output_sockets()) {
      for (const bNodeSocket *to : output->logically_linked_sockets()) {
        pending.push(&to->owner_node());
      }
    }
    for (const bNodeLink &link : ntree.links) {
      if (link.fromnode == node && link.tonode) {
        pending.push(link.tonode);
      }
    }
  }
  if (invalidated_any) {
    DRW_gpu_context_disable();
  }
}

static void evaluate_node_tree_animdata_recursive(bNodeTree &ntree,
                                                const AnimationEvalContext &anim_ctx,
                                                Set<bNodeTree *> &visited)
{
  if (!visited.add(&ntree)) {
    return;
  }
  if (ntree.adt) {
    BKE_animsys_evaluate_animdata(&ntree.id, ntree.adt, &anim_ctx, ADT_RECALC_ALL, false);
  }
  ntree.ensure_topology_cache();
  for (const bNode *node : ntree.all_nodes()) {
    if (node->is_group() && node->id && GS(node->id->name) == ID_NT) {
      bNodeTree *sub = reinterpret_cast<bNodeTree *>(node->id);
      if (!ID_IS_LINKED(&sub->id)) {
        evaluate_node_tree_animdata_recursive(*sub, anim_ctx, visited);
      }
    }
  }
}

int ntreeImageNodesBakeFrameRange(Main &bmain,
                                  Scene &scene,
                                  bNodeTree &ntree,
                                  const int start_frame,
                                  const int end_frame_in,
                                  const int2 resolution,
                                  const char *label_prefix)
{
  if (ntree.type != NTREE_IMAGE) {
    return 0;
  }
  const int end_frame = std::max(start_frame, end_frame_in);
  const int total_frames = end_frame - start_frame + 1;
  const int saved_cfra = scene.r.cfra;
  const float saved_subframe = scene.r.subframe;
  const bool interactive_ui = !G.background && BLI_thread_is_main();
  const char *prefix = (label_prefix && label_prefix[0]) ? label_prefix : "Baking Cache";

  ViewLayer *vl = scene.view_layers.first();
  Depsgraph *depsgraph = vl ? BKE_scene_ensure_depsgraph(&bmain, &scene, vl) : nullptr;
  if (depsgraph) {
    DEG_graph_relations_update(depsgraph);
  }
  auto step_frame_animation = [&](const int frame, const float subframe) {
    scene.r.cfra = frame;
    scene.r.subframe = subframe;
    BKE_image_editors_update_frame(&bmain, frame);
    if (depsgraph) {
      DEG_evaluate_on_framechange(
          depsgraph, float(frame) + subframe, DEG_EVALUATE_SYNC_WRITEBACK_YES);
    }
    const AnimationEvalContext anim_ctx = BKE_animsys_eval_context_construct(
        depsgraph, float(frame) + subframe);
    Set<bNodeTree *> visited_trees;
    evaluate_node_tree_animdata_recursive(ntree, anim_ctx, visited_trees);
  };

  G.is_break = false;
  bool aborted = false;
  int baked_count = 0;

  BLI_SCOPED_DEFER([&]() {
    step_frame_animation(saved_cfra, saved_subframe);
    if (aborted) {
      G.is_break = false;
    }
    if (interactive_ui) {
      WM_statusbar_progress_clear(&bmain);
      for (wmWindowManager &wm : bmain.wm) {
        for (wmWindow &win : wm.windows) {
          WM_cursor_modal_restore(&win);
        }
      }
      WM_main_add_notifier(NC_ANIMATION | ND_ANIMCHAN, nullptr);
      WM_main_add_notifier(NC_SCENE | ND_FRAME, &scene);
    }
  });

  for (int frame = start_frame; frame <= end_frame; frame++) {
    if (interactive_ui) {
      const float progress = float(frame - start_frame) / float(total_frames);
      char label[128];
      SNPRINTF_UTF8(label, IFACE_("%s Frame %d / %d (ESC to Cancel)"), IFACE_(prefix), frame, end_frame);
      WM_statusbar_progress_set(&bmain, label, progress);
      for (wmWindowManager &wm : bmain.wm) {
        for (wmWindow &win : wm.windows) {
          WM_cursor_time(&win, frame);
        }
      }
      if (WM_event_check_escape()) {
        aborted = true;
        break;
      }
    }
    else if (G.is_break) {
      aborted = true;
      break;
    }

    step_frame_animation(frame, 0.0f);
    ntreeImageNodesEvaluate(bmain, scene, ntree, nullptr, resolution);
    baked_count++;

    if ((interactive_ui && WM_event_check_escape()) || G.is_break) {
      aborted = true;
      break;
    }
  }

  return baked_count;
}

void ntreeImageNodesEvaluateAll(Main &bmain, Scene *scene, const int2 resolution)
{
  if (!scene) {
    scene = static_cast<Scene *>(bmain.scenes.first());
  }
  if (!scene) {
    return;
  }

  /* Image Output pixels live in Image datablocks; evaluation runtime state does not.
   * Re-cook every GPU Texture Editor tree so materials do not go black after reload. */
  for (bNodeTree &ntree : bmain.nodetrees) {
    if (ntree.type != NTREE_IMAGE || ID_IS_LINKED(&ntree.id)) {
      continue;
    }
    ntree.ensure_topology_cache();
    /* Skip empty trees or pure helper node groups with no Image Output. */
    if (ntree.all_nodes().is_empty()) {
      continue;
    }
    bool has_file_output = false;
    for (const bNode *node : ntree.all_nodes()) {
      if (!node->is_muted() && (node->is_type("ImageNodeFileOutput"_ustr) ||
                                node->is_type("CompositorNodeOutputFile"_ustr)))
      {
        has_file_output = true;
        break;
      }
    }
    if (!has_file_output) {
      continue;
    }
    const int2 eval_res = (ntree.image_resolution[0] > 0 && ntree.image_resolution[1] > 0) ?
                              int2(ntree.image_resolution[0], ntree.image_resolution[1]) :
                          (ntree.runtime && ntree.runtime->image_process_resolution.x > 0 &&
                           ntree.runtime->image_process_resolution.y > 0) ?
                              ntree.runtime->image_process_resolution :
                              resolution;
    bool used_gpu = false;
    ntreeImageNodesEvaluate(bmain, *scene, ntree, &used_gpu, eval_res);
  }
}

/* A geometry import can be used by a material even without a visible node editor.
 * Coalesce transforms and evaluate after the depsgraph callback: importing a mesh
 * itself updates the graph. Never retain pointers to IDs across event-loop turns. */
struct PendingImportRefresh {
  uint scene_uid;
  uint tree_uid;
  Set<int> imports;
};

static Vector<PendingImportRefresh> &pending_import_refreshes()
{
  static Vector<PendingImportRefresh> pending;
  return pending;
}

static int2 image_process_tree_eval_resolution(const bNodeTree &tree,
                                               const int2 fallback = int2(512, 512))
{
  if (tree.image_resolution[0] > 0 && tree.image_resolution[1] > 0) {
    return int2(tree.image_resolution[0], tree.image_resolution[1]);
  }
  if (tree.runtime && tree.runtime->image_process_resolution.x > 0 &&
      tree.runtime->image_process_resolution.y > 0)
  {
    return tree.runtime->image_process_resolution;
  }
  return fallback;
}

static bool image_process_tree_has_file_output(const bNodeTree &tree)
{
  for (const bNode &node : tree.nodes) {
    if (!node.is_muted() && node.is_type("ImageNodeFileOutput"_ustr)) {
      return true;
    }
  }
  return false;
}

static thread_local bool g_depsgraph_import_evaluating = false;

static void evaluate_import_outputs(Main &bmain,
                                    Scene &scene,
                                    bNodeTree &tree,
                                    const Set<int> &imports)
{
  if (g_depsgraph_import_evaluating) {
    return;
  }
  tree.ensure_topology_cache();
  Stack<const bNode *> stack;
  Set<const bNode *> seen;
  Vector<int> terminals;
  for (const int id : imports) {
    if (const bNode *node = tree.node_by_id(id)) {
      stack.push(node);
    }
  }
  while (!stack.is_empty()) {
    const bNode *node = stack.pop();
    if (!seen.add(node) || node->is_muted()) {
      continue;
    }
    if (node->is_type("ImageNodeFileOutput"_ustr)) {
      terminals.append(node->identifier);
    }
    for (const bNodeSocket *out : node->output_sockets()) {
      for (const bNodeSocket *in : out->logically_linked_sockets()) {
        stack.push(&in->owner_node());
      }
    }
  }
  if (!terminals.is_empty()) {
    g_depsgraph_import_evaluating = true;
    BLI_SCOPED_DEFER([&]() { g_depsgraph_import_evaluating = false; });
    compositor::image_process_set_terminal_filter(terminals);
    ntreeImageNodesEvaluate(bmain, scene, tree, nullptr, image_process_tree_eval_resolution(tree));
    compositor::image_process_clear_terminal_filter();
  }
}

static double refresh_import_outputs(uintptr_t /*uuid*/, void * /*data*/)
{
  Vector<PendingImportRefresh> pending = std::move(pending_import_refreshes());
  if (!G_MAIN || G.is_rendering) {
    return -1.0;
  }
  for (const PendingImportRefresh &request : pending) {
    Scene *scene = nullptr;
    for (Scene &candidate : G_MAIN->scenes) {
      if (candidate.id.session_uid == request.scene_uid) {
        scene = &candidate;
        break;
      }
    }
    if (!scene) {
      continue;
    }
    for (bNodeTree &tree : G_MAIN->nodetrees) {
      if (tree.id.session_uid != request.tree_uid || tree.type != NTREE_IMAGE ||
          ID_IS_LINKED(&tree.id) || !tree.runtime)
      {
        continue;
      }
      evaluate_import_outputs(*G_MAIN, *scene, tree, request.imports);
    }
  }
  return -1.0;
}

static void image_process_depsgraph_post_cb(Main *bmain,
                                            PointerRNA **pointers,
                                            const int count,
                                            void * /*arg*/)
{
  if (!bmain || count < 2 || !BLI_thread_is_main() || G.is_rendering ||
      g_depsgraph_import_evaluating || compositor::image_process_cache_bake_active())
  {
    return;
  }
  const auto *graph = static_cast<const Depsgraph *>(pointers[1]->data);
  if (!graph || !DEG_is_active(graph) || !DEG_id_type_updated(graph, ID_OB)) {
    return;
  }
  Set<const bNodeTree *> visible;
  if (!G.background) {
    for (wmWindowManager &wm : bmain->wm) {
      for (wmWindow &win : wm.windows) {
        const bScreen *screen = BKE_workspace_active_screen_get(win.workspace_hook);
        if (!screen) {
          continue;
        }
        if (screen->animtimer) {
          return;
        }
        for (const ScrArea &area : screen->areabase) {
          if (area.spacetype == SPACE_NODE) {
            visible.add(reinterpret_cast<const SpaceNode *>(area.spacedata.first())->nodetree);
          }
        }
      }
    }
  }
  Scene *scene = static_cast<Scene *>(pointers[0]->data);
  if (!scene) {
    return;
  }
  const uint scene_uid = scene->id.session_uid;
  for (bNodeTree &tree : bmain->nodetrees) {
    if (tree.type != NTREE_IMAGE || ID_IS_LINKED(&tree.id) || !tree.runtime) {
      continue;
    }
    const bool is_visible = visible.contains(&tree);
    if (!is_visible && !image_process_tree_has_file_output(tree)) {
      continue;
    }
    Set<int> bg_dirty_imports;
    for (const bNode &node : tree.nodes) {
      if (node.is_muted() || !(node.is_type("ImageNodeImportGeo"_ustr) ||
                               node.is_type("ImageNodeImportPoints"_ustr)))
      {
        continue;
      }
      for (const bNodeSocket &socket : node.inputs) {
        if (socket.type != SOCK_OBJECT || !socket.is_available() || !socket.default_value) {
          continue;
        }
        const Object *ob = socket.default_value_typed<bNodeSocketValueObject>()->value;
        const Object *eval = ob ? DEG_get_evaluated(graph, ob) : nullptr;
        if (!eval || !(eval->id.recalc & (ID_RECALC_TRANSFORM | ID_RECALC_GEOMETRY))) {
          continue;
        }
        if (is_visible) {
          ImageProcessTreeDirtyState &dirty = image_process_tree_dirty_state(tree.id.session_uid);
          dirty.dirty_node_ids.add(node.identifier);
          dirty.viewer_preview_only = false;
          WM_main_add_notifier(NC_NODE | NA_EDITED, &tree);
          continue;
        }
        if (G.background) {
          bg_dirty_imports.add(node.identifier);
          continue;
        }
        auto &pending = pending_import_refreshes();
        PendingImportRefresh *request = nullptr;
        for (PendingImportRefresh &item : pending) {
          if (item.scene_uid == scene_uid && item.tree_uid == tree.id.session_uid) {
            request = &item;
            break;
          }
        }
        if (!request) {
          pending.append(PendingImportRefresh{scene_uid, tree.id.session_uid, {}});
          request = &pending.last();
        }
        request->imports.add(node.identifier);
        const uintptr_t key = uintptr_t(&pending);
        if (!BLI_timer_is_registered(key)) {
          BLI_timer_register(key, refresh_import_outputs, nullptr, nullptr, 0.0, false);
        }
      }
    }
    if (G.background && !bg_dirty_imports.is_empty()) {
      evaluate_import_outputs(*bmain, *scene, tree, bg_dirty_imports);
    }
  }
}

/** Drive simulation and animated outputs independently of node-editor visibility. */
static void image_process_frame_change_post_cb(Main *bmain,
                                               PointerRNA **pointers,
                                               const int num_pointers,
                                               void * /*arg*/)
{
  if (!bmain || num_pointers == 0 || !pointers[0] || !pointers[0]->data) {
    return;
  }
  /* Camera/render nodes can update a depsgraph while cooking. Do not re-enter evaluation. */
  static thread_local bool is_evaluating = false;
  if (is_evaluating) {
    return;
  }
  is_evaluating = true;
  Scene &scene = *static_cast<Scene *>(pointers[0]->data);

  /* Collect ImageNodeTrees currently displayed in any open Node Editor so background/inactive
   * trees NEVER overwrite the shared "Viewer Node" backdrop while scrubbing or playing! */
  Set<const bNodeTree *> visible_gte_trees;
  Set<const bNodeTree *> profiled_gte_trees;
  for (wmWindowManager &wm : bmain->wm) {
    for (wmWindow &win : wm.windows) {
      const bScreen *screen = BKE_workspace_active_screen_get(win.workspace_hook);
      if (!screen) {
        continue;
      }
      for (const ScrArea &area : screen->areabase) {
        if (area.spacetype != SPACE_NODE) {
          continue;
        }
        const SpaceNode *snode = reinterpret_cast<const SpaceNode *>(area.spacedata.first());
        if (snode && snode->nodetree && snode->nodetree->type == NTREE_IMAGE) {
          visible_gte_trees.add(snode->nodetree);
          if ((snode->overlay.flag & SN_OVERLAY_SHOW_OVERLAYS) &&
              (snode->overlay.flag & SN_OVERLAY_SHOW_TIMINGS))
          {
            profiled_gte_trees.add(snode->nodetree);
          }
        }
      }
    }
  }

  for (bNodeTree &ntree : bmain->nodetrees) {
    if (ntree.type != NTREE_IMAGE || ID_IS_LINKED(&ntree.id)) {
      continue;
    }
    Vector<int> terminals = ntreeImageNodesFrameCookTerminals(ntree);
    if (terminals.is_empty()) {
      continue;
    }
    if (!visible_gte_trees.contains(&ntree)) {
      /* Inactive/hidden tree: ONLY force-evaluate active (unmuted & linked) Image Output
       * (`ImageNodeFileOutput`) terminals, NEVER Viewers or Simulation Zones alone! */
      Vector<int> output_terminals;
      ntree.ensure_topology_cache();
      for (const int id : terminals) {
        const bNode *node = ntree.node_by_id(id);
        if (node && node->is_type("ImageNodeFileOutput"_ustr) && !node->is_muted()) {
          const bNodeSocket *img_sock = node->input_by_identifier("Image"_ustr);
          if (img_sock && img_sock->is_available() &&
              !img_sock->logically_linked_sockets().is_empty())
          {
            output_terminals.append(id);
          }
        }
      }
      terminals = std::move(output_terminals);
      if (terminals.is_empty()) {
        continue;
      }
    }
    /* Static/independent outputs must keep their pixels, just as in editor frame refresh. */
    compositor::image_process_set_terminal_filter(terminals);
    const int2 frame_res = (ntree.image_resolution[0] > 0 && ntree.image_resolution[1] > 0) ?
                               int2(ntree.image_resolution[0], ntree.image_resolution[1]) :
                           (ntree.runtime && ntree.runtime->image_process_resolution.x > 0 &&
                            ntree.runtime->image_process_resolution.y > 0) ?
                               ntree.runtime->image_process_resolution :
                               int2(512, 512);
    const bool profile_gpu = profiled_gte_trees.contains(&ntree);
    ntreeImageNodesEvaluate(*bmain, scene, ntree, nullptr, frame_res, profile_gpu);
    compositor::image_process_clear_terminal_filter();
  }
  is_evaluating = false;
}

/** Clear per-session GPU/CPU caches that hold raw node/ID/ImBuf pointers across load or undo. */
static void image_process_clear_undo_caches(const bool loading_file)
{
  /* Loading the startup file in background mode must not create an offscreen
   * device just to clear empty caches. CPU session state still needs cleanup. */
  const bool have_gpu = GPU_is_init();
  if (have_gpu) {
    DRW_gpu_context_enable();
  }
  if (loading_file) {
    nodes::node_image_cache_cc::free_session_caches();
  }
  if (compositor::StaticCacheManager *cache = image_process_persistent_cache_ptr()) {
    compositor::CachedShaderContainer saved_shaders;
    std::swap(cache->cached_shaders, saved_shaders);
    cache->free();
    std::swap(cache->cached_shaders, saved_shaders);
  }
  free_static_frontier_caches();
  nodes::node_image_fft_cc::free_session_caches();
  nodes::node_image_rasterize_geometry_cc::free_session_caches();
  nodes::node_image_geo_to_adjacency_cc::free_session_caches();
  nodes::node_image_ocean_evaluate_cc::free_session_caches();
  nodes::node_image_write_at_pixel_cc::free_session_caches();
  gte_free_compute_shader_cache();
  nodes::image_sim_zone::free_session_caches();
  nodes::image_points::clear_session_geometry_caches();
  nodes::image_geometry_cache::clear_all_caches();
  compositor::image_process_clear_zone_caches();
  if (image_process_offscreen_free_fn) {
    image_process_offscreen_free_fn();
  }
  if (have_gpu) {
    GPU_texture_unbind_all();
    GPU_texture_image_unbind_all();
    gpu::TexturePool::get().reset(true);
    GPU_flush();
    GPU_finish();
    GPU_render_step(true);
    GPU_flush();
    DRW_gpu_context_disable();
  }
}

static void image_process_save_pre_cb(Main *bmain,
                                      PointerRNA ** /*pointers*/,
                                      const int /*num_pointers*/,
                                      void * /*arg*/)
{
  if (!bmain) {
    return;
  }
  nodes::node_image_cache_cc::pack_caches_for_save(*bmain);
}

static void image_process_save_post_cb(Main *bmain,
                                       PointerRNA ** /*pointers*/,
                                       const int /*num_pointers*/,
                                       void * /*arg*/)
{
  if (!bmain) {
    return;
  }
  nodes::node_image_cache_cc::cleanup_packed_caches_after_save(*bmain);
}

static void image_process_load_post_cb(Main *bmain,
                                       PointerRNA ** /*pointers*/,
                                       const int /*num_pointers*/,
                                       void * /*arg*/)
{
  if (!bmain) {
    return;
  }
  pending_import_refreshes().clear();
  image_process_clear_undo_caches(true);
  nodes::node_image_cache_cc::unpack_caches_after_load(*bmain);
  /* Loading restores baked data only. Live outputs are evaluated on demand. */
}

/** Undo/redo restores node trees but not Image Output pixel buffers written at cook time.
 * Clear stale session caches first, then recook so Image datablocks do not go empty/black. */
static void image_process_undo_post_cb(Main *bmain,
                                       PointerRNA ** /*pointers*/,
                                       const int /*num_pointers*/,
                                       void * /*arg*/)
{
  if (!bmain) {
    return;
  }
  /* Only drop stale GPU/CPU session caches here. Do NOT synchronously re-evaluate every
   * ImageNodeTree in bmain on Ctrl+Z — open GTE Node Editors already receive NC_WM|ND_UNDO
   * and re-cook only the active edited tree at its editor resolution. */
  image_process_clear_undo_caches(false);
}

void ntreeImageNodesRegisterLoadHooks()
{
  static bCallbackFuncStore store_load = {nullptr};
  if (store_load.func) {
    return;
  }
  store_load.func = image_process_load_post_cb;
  store_load.alloc = 0;
  BKE_callback_add(&store_load, BKE_CB_EVT_LOAD_POST);

  static bCallbackFuncStore store_save_pre = {nullptr};
  store_save_pre.func = image_process_save_pre_cb;
  store_save_pre.alloc = 0;
  BKE_callback_add(&store_save_pre, BKE_CB_EVT_SAVE_PRE);

  static bCallbackFuncStore store_save_post = {nullptr};
  store_save_post.func = image_process_save_post_cb;
  store_save_post.alloc = 0;
  BKE_callback_add(&store_save_post, BKE_CB_EVT_SAVE_POST);

  static bCallbackFuncStore store_save_fail = {nullptr};
  store_save_fail.func = image_process_save_post_cb;
  store_save_fail.alloc = 0;
  BKE_callback_add(&store_save_fail, BKE_CB_EVT_SAVE_POST_FAIL);

  static bCallbackFuncStore store_undo = {nullptr};
  store_undo.func = image_process_undo_post_cb;
  store_undo.alloc = 0;
  BKE_callback_add(&store_undo, BKE_CB_EVT_UNDO_POST);

  static bCallbackFuncStore store_redo = {nullptr};
  store_redo.func = image_process_undo_post_cb;
  store_redo.alloc = 0;
  BKE_callback_add(&store_redo, BKE_CB_EVT_REDO_POST);

  static bCallbackFuncStore store_depsgraph = {nullptr};
  store_depsgraph.func = image_process_depsgraph_post_cb;
  BKE_callback_add(&store_depsgraph, BKE_CB_EVT_DEPSGRAPH_UPDATE_POST);

  static bCallbackFuncStore store_frame_change = {nullptr};
  store_frame_change.func = image_process_frame_change_post_cb;
  store_frame_change.alloc = 0;
  BKE_callback_add(&store_frame_change, BKE_CB_EVT_FRAME_CHANGE_POST);
}

void node_tree_image_default_init(const bContext *C, bNodeTree *ntree)
{
  BLI_assert(ntree != nullptr && ntree->type == NTREE_IMAGE);
  BLI_assert(ntree->nodes.count() == 0);

  ntree->image_resolution[0] = 512;
  ntree->image_resolution[1] = 512;

  /* Default graph: Color → Viewer (backdrop). Prefer Viewer over Image Output so new trees
   * cook immediately without relying on File Output string-socket init. */
  bNode *rgb = bke::node_add_node(C, *ntree, "CompositorNodeRGB"_ustr);
  rgb->location[0] = -200.0f;
  rgb->location[1] = 100.0f;

  bNode *viewer = bke::node_add_node(C, *ntree, "ImageNodeViewer"_ustr);
  viewer->location[0] = 200.0f;
  viewer->location[1] = 100.0f;

  /* ListBase sockets are valid immediately after node_add_node (topology cache may not be). */
  bNodeSocket *rgb_out = static_cast<bNodeSocket *>(rgb->outputs.first());
  bNodeSocket *viewer_in = static_cast<bNodeSocket *>(viewer->inputs.first());
  if (rgb_out && viewer_in) {
    bke::node_add_link(*ntree, *rgb, *rgb_out, *viewer, *viewer_in);
  }

  bke::node_set_active(*ntree, *rgb);
  BKE_ntree_update_after_single_tree_change(*CTX_data_main(C), *ntree);
}

}  // namespace blender
