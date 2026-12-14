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
#include "BLI_vector.hh"

#include "DNA_ID.h"
#include "DNA_node_types.h"
#include "DNA_scene_types.h"
#include "DNA_screen_types.h"
#include "DNA_space_types.h"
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
#include "BKE_main.hh"
#include "BKE_main_invariants.hh"
#include "BKE_node.hh"
#include "BKE_node_enum.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_scene.hh"
#include "BKE_workspace.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_build.hh"

#include "DRW_engine.hh"

#include "GPU_context.hh"
#include "GPU_init_exit.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"
#include "GPU_texture_pool.hh"

#include "IMB_colormanagement.hh"
#include "IMB_imbuf.hh"
#include "IMB_partial_update.hh"

#include "COM_context.hh"
#include "COM_domain.hh"
#include "COM_input_descriptor.hh"
#include "COM_node_group_operation.hh"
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

void image_process_clear_session_caches()
{
  if (compositor::StaticCacheManager *&cache = image_process_persistent_cache_ptr();
      cache != nullptr)
  {
    cache->free();
    delete cache;
    cache = nullptr;
  }
  nodes::node_image_shadertoy_cc::free_session_caches();
  nodes::node_image_wrangle_cc::free_session_caches();
  nodes::node_image_fft_cc::free_session_caches();
  nodes::node_image_rasterize_geometry_cc::free_session_caches();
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

  void write_viewer(Result &viewer_result) override
  {
    const Domain canvas = this->get_compositing_domain();
    const auto mode = nodes::image_backdrop_mode(node_tree_);
    Result *result_to_write = &viewer_result;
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
        realize_input.release();
      }
    }

    Image *image = BKE_image_ensure_viewer(&bmain_, IMA_TYPE_COMPOSITE, "Viewer Node");

    const int2 size = canvas.data_size;

    ImageUser image_user = {nullptr};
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
        gpu_result.release();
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

    if (result_to_write->meta_data.is_non_color_data) {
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
      realization_operation->get_result().release();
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
    if (compositor::image_process_timeshift_capture_node_id() == 0) {
      Set<bNodeTree *> visited_trees;
      this->pin_tree_recursive(node_tree_, visited_trees);
    }
    /* ensure_topology_cache only writes owner_tree for nodes_by_id. Python-added zone
     * nodes can miss that map; pin every ListBase node so pass-through can key caches. */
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
      node_group_operation.map_input_to_result(input_socket->identifier, input_result.get());
      owned_inputs_.append(std::move(input_result));
    }

    for (const bNodeTreeInterfaceSocket *output_socket : node_tree_.interface_outputs()) {
      Result &output_result = node_group_operation.get_result(output_socket->identifier);
      output_result.set_reference_count(0);
    }

    node_group_operation.evaluate();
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

static bool image_node_is_sim_zone_output(const bNode &node)
{
  return node.is_type("ImageNodePyroSimOutput"_ustr) ||
         node.is_type("ImageNodeFlowSimOutput"_ustr) ||
         node.is_type("ImageNodeReactionDiffusionOutput"_ustr) ||
         node.is_type("ImageNodeRippleOutput"_ustr) ||
         node.is_type("GeometryNodeSimulationOutput"_ustr);
}

static bool image_group_has_sim_zone(const bNodeTree &ntree, Set<const bNodeTree *> &visited)
{
  if (!visited.add(&ntree)) {
    return false;
  }
  ntree.ensure_topology_cache();
  for (const bNode *node : ntree.all_nodes()) {
    if (!node || node->is_muted()) {
      continue;
    }
    if (image_node_is_sim_zone_output(*node)) {
      return true;
    }
    if (node->is_group() && node->id && GS(node->id->name) == ID_NT) {
      const bNodeTree &child = *reinterpret_cast<const bNodeTree *>(node->id);
      if (child.type == NTREE_IMAGE && image_group_has_sim_zone(child, visited)) {
        return true;
      }
    }
  }
  return false;
}

static bool image_tree_contains_uid(const bNodeTree &ntree,
                                    const uint target_uid,
                                    Set<const bNodeTree *> &visited)
{
  if (ntree.id.session_uid == target_uid) {
    return true;
  }
  if (!visited.add(&ntree)) {
    return false;
  }
  ntree.ensure_topology_cache();
  for (const bNode *group : ntree.group_nodes()) {
    if (!group->is_muted() && group->id && GS(group->id->name) == ID_NT) {
      const bNodeTree &child = *reinterpret_cast<const bNodeTree *>(group->id);
      if (child.type == NTREE_IMAGE && image_tree_contains_uid(child, target_uid, visited)) {
        return true;
      }
    }
  }
  return false;
}

static Vector<int> image_active_output_terminals(const bNodeTree &ntree, const bool viewer_only)
{
  ntree.ensure_topology_cache();
  Vector<int> ids;
  for (const bNode *node : ntree.all_nodes()) {
    if (!node || node->is_muted()) {
      continue;
    }
    const bool is_viewer = node->is_type("ImageNodeViewer"_ustr) ||
                           node->is_type("CompositorNodeViewer"_ustr);
    const bool is_output = node->is_type("ImageNodeFileOutput"_ustr) ||
                           node->is_type("CompositorNodeOutputFile"_ustr) ||
                           node->is_type("ImageNodeBakeImage"_ustr);
    if (is_viewer && (node->flag & NODE_DO_OUTPUT) != 0) {
      ids.append(node->identifier);
    }
    else if (!viewer_only && is_output) {
      ids.append(node->identifier);
    }
  }
  return ids;
}

/** True ONLY when at least one unmuted Simulation Zone output is demanded by `terminals`. */
static bool image_terminals_demand_sim_zone(const bNodeTree &ntree, const Span<int> terminals)
{
  if (terminals.is_empty()) {
    return false;
  }
  ntree.ensure_topology_cache();
  Stack<const bNode *> stack;
  Set<const bNode *> visited;
  Set<const bNodeTree *> visited_groups;

  for (const int id : terminals) {
    if (const bNode *node = ntree.node_by_id(id)) {
      stack.push(node);
    }
  }

  while (!stack.is_empty()) {
    const bNode *node = stack.pop();
    if (!node || !visited.add(node) || node->is_muted()) {
      continue;
    }
    if (image_node_is_sim_zone_output(*node)) {
      return true;
    }
    if (node->is_group() && node->id && GS(node->id->name) == ID_NT) {
      const bNodeTree &group = *reinterpret_cast<const bNodeTree *>(node->id);
      if (group.type == NTREE_IMAGE && image_group_has_sim_zone(group, visited_groups)) {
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

static bool image_node_is_time_dependent_type(const bNode &node)
{
  return node.is_type("GeometryNodeSimulationInput"_ustr) ||
         node.is_type("GeometryNodeSimulationOutput"_ustr) ||
         node.is_type("ImageNodePyroSimInput"_ustr) ||
         node.is_type("ImageNodePyroSimOutput"_ustr) ||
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

static bool image_process_input_skip_predicate(const compositor::Context &context,
                                               const bNode &node,
                                               const bNodeSocket &input)
{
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
  if (ntree.type != NTREE_IMAGE) {
    if (r_used_gpu) {
      *r_used_gpu = false;
    }
    return false;
  }

  /* Keep the last domain when the editor is switched away or its area is closed. */
  ntree.runtime->image_process_resolution = math::max(resolution, int2(1));

  /* Nested multi-frame sim fill must not re-enter fill logic. */
  static thread_local int sim_fill_depth = 0;

  const int target_frame = scene.r.cfra;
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
    context.evaluate();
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

  /* Multi-frame catch-up (start_frame -> target_frame) is STRICTLY restricted to active,
   * demanded Simulation Zones. Normal non-simulation trees always evaluate only `target_frame`
   * in a single pass with zero catch-up loop or progress bar.
   *
   * NEVER fill while Paint Edit is force-scheduling a single Paint node — fill can re-cook
   * up to 64 frames and blocks Enter Paint. */
  if (sim_fill_depth == 0 && !compositor::image_process_paint_force_schedule_active()) {
    const bool caller_filtered = compositor::image_process_terminal_filter_active();
    Vector<int> active_terminals;
    Span<int> demand_terminals;
    if (caller_filtered) {
      demand_terminals = compositor::image_process_terminal_filter_get();
    }
    else {
      if (compositor::image_process_cache_bake_active()) {
        const uint bake_uid = compositor::image_process_cache_bake_tree_session_uid();
        const int bake_id = compositor::image_process_cache_bake_node_identifier();
        if (bake_uid == ntree.id.session_uid) {
          active_terminals.append(bake_id);
        }
        else {
          /* Include group nodes whose subtree holds the active Cache bake target. */
          for (const bNode *group : ntree.group_nodes()) {
            if (!group->is_muted() && group->id && GS(group->id->name) == ID_NT) {
              const bNodeTree &child = *reinterpret_cast<const bNodeTree *>(group->id);
              Set<const bNodeTree *> visited_sub;
              if (child.type == NTREE_IMAGE &&
                  image_tree_contains_uid(child, bake_uid, visited_sub) &&
                  !active_terminals.contains(group->identifier))
              {
                active_terminals.append(group->identifier);
              }
            }
          }
        }
      }
      else {
        active_terminals = image_active_output_terminals(ntree, viewer_only);
      }
      demand_terminals = active_terminals.as_span();
    }

    if (image_terminals_demand_sim_zone(ntree, demand_terminals)) {
      if (!caller_filtered) {
        compositor::image_process_set_terminal_filter(active_terminals);
      }
      const int resume = nodes::image_sim_zone::sim_resume_frame(
          ntree, scene, target_frame, resolution);
      if (!caller_filtered) {
        compositor::image_process_clear_terminal_filter();
      }
      if (resume < target_frame) {
        bool sim_fill_aborted = false;
        sim_fill_depth++;
        G.is_break = false;

        const int total_steps = std::max(1, target_frame - resume + 1);
        int last_solved_frame = resume - 1;
        const bool interactive_ui = !G.background && BLI_thread_is_main();

        BLI_SCOPED_DEFER([&]() {
          sim_fill_depth--;
          if (interactive_ui) {
            WM_statusbar_progress_clear(&bmain);
            for (wmWindowManager &wm : bmain.wm) {
              for (wmWindow &win : wm.windows) {
                WM_cursor_modal_restore(&win);
              }
            }
          }
        });

        for (int frame = resume; frame < target_frame; frame++) {
          if (interactive_ui) {
            const float progress = float(frame - resume) / float(total_steps);
            char label[128];
            SNPRINTF_UTF8(label, "Simulating Frame %d / %d (ESC to Cancel)", frame, target_frame);
            WM_statusbar_progress_set(&bmain, label, progress);
            for (wmWindowManager &wm : bmain.wm) {
              for (wmWindow &win : wm.windows) {
                WM_cursor_time(&win, frame);
              }
            }
            if (WM_event_check_escape()) {
              sim_fill_aborted = true;
              break;
            }
          }
          else if (G.is_break) {
            sim_fill_aborted = true;
            break;
          }

          scene.r.cfra = frame;
          cook_once(nullptr);
          last_solved_frame = frame;

          if ((interactive_ui && WM_event_check_escape()) || G.is_break) {
            sim_fill_aborted = true;
            break;
          }
        }

        if (sim_fill_aborted) {
          G.is_break = false;
          scene.r.cfra = (last_solved_frame >= resume) ? last_solved_frame : resume;
        }
        else {
          if (interactive_ui) {
            const float progress = float(total_steps - 1) / float(total_steps);
            char label[128];
            SNPRINTF_UTF8(
                label, "Simulating Frame %d / %d (ESC to Cancel)", target_frame, target_frame);
            WM_statusbar_progress_set(&bmain, label, progress);
          }
          scene.r.cfra = target_frame;
        }
        if (interactive_ui) {
          WM_main_add_notifier(NC_SCENE | ND_FRAME, &scene);
        }
      }
    }
  }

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
  nodes::node_image_fft_cc::free_session_caches();
  nodes::node_image_rasterize_geometry_cc::free_session_caches();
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
  image_process_clear_undo_caches(true);
  nodes::node_image_cache_cc::unpack_caches_after_load(*bmain);
  /* Defer heavy cooks slightly: LOAD_POST runs before some depsgraph setup, but our evaluate
   * builds its own GPU context. Still safe to cook Image Outputs for shader reuse. */
  ntreeImageNodesEvaluateAll(*bmain, nullptr, int2(512, 512));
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
