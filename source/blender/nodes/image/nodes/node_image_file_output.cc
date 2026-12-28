/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* IMAGE_NODES: write an evaluated image into a named Blender Image datablock for reuse. */

#include <cstring>
#include <cstdlib>
#include <cstdio>
#include "BKE_node.hh"
#include "GPU_context.hh"

#include "BLI_math_base.hh"
#include "BLI_string_ref.hh"
#include "BLI_threads.hh"

#include "BKE_image.hh"
#include "BKE_image_gpu.hh"
#include "BKE_image_paint_layers.hh"
#include "BKE_lib_id.hh"
#include "BKE_main.hh"

#include "DNA_image_types.h"

#include "DEG_depsgraph.hh"

#include "GPU_state.hh"
#include "GPU_compute_batch.hh"
#include "GPU_texture.hh"

#include "IMB_colormanagement.hh"
#include "IMB_imbuf.hh"
#include "IMB_partial_update.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "COM_input_descriptor.hh"
#include "COM_node_operation.hh"
#include "COM_realize_on_domain_operation.hh"
#include "COM_result.hh"
#include "COM_simple_operation.hh"

#include "node_image_util.hh"
#include "NOD_image.hh"

namespace blender::nodes::node_image_file_output_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .structure_type(StructureType::Dynamic)
      .compositor_realization_mode(CompositorInputRealizationMode::None)
      .description("Image written into the named Image datablock");
  b.add_input<decl::String>("Name"_ustr)
      .default_value("GPU Texture Editor Output")
      .description("Name of the Blender Image datablock to create or update (appears in Image list)");
}

using namespace blender::compositor;

static Color result_single_value_to_color(const Result &result)
{
  switch (result.type()) {
    case ResultType::Color:
      return result.get_single_value_default<Color>();
    case ResultType::Float: {
      const float v = result.get_single_value_default<float>();
      return Color(v, v, v, 1.0f);
    }
    case ResultType::Float2: {
      const float2 v = result.get_single_value_default<float2>();
      return Color(v.x, v.y, 0.0f, 1.0f);
    }
    case ResultType::Float3: {
      const float3 v = result.get_single_value_default<float3>();
      return Color(v.x, v.y, v.z, 1.0f);
    }
    case ResultType::Float4: {
      const float4 v = result.get_single_value_default<float4>();
      return Color(v.x, v.y, v.z, v.w);
    }
    case ResultType::Int: {
      const float v = float(result.get_single_value_default<int>());
      return Color(v, v, v, 1.0f);
    }
    case ResultType::Int2: {
      const int2 v = result.get_single_value_default<int2>();
      return Color(float(v.x), float(v.y), 0.0f, 1.0f);
    }
    case ResultType::Int3: {
      const int3 v = result.get_single_value_default<int3>();
      return Color(float(v.x), float(v.y), float(v.z), 1.0f);
    }
    case ResultType::Bool: {
      const float v = result.get_single_value_default<bool>() ? 1.0f : 0.0f;
      return Color(v, v, v, 1.0f);
    }
    default:
      return Color(0.0f, 0.0f, 0.0f, 1.0f);
  }
}

class FileOutputOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &image_result = this->get_input("Image"_ustr);
    const Result &name_result = this->get_input("Name"_ustr);
    const std::string name = (name_result.type() == ResultType::String) ?
                                 name_result.get_single_value_default<std::string>() :
                                 std::string();
    if (name.empty()) {
      return;
    }

    /* Realize lazy transforms within the input raster dimensions. The editor canvas is
     * solely a preview concern and must not change image output dimensions. */
    const Result *result_to_write = &image_result;
    SimpleOperation *realization_operation = nullptr;
    Result realize_input = this->context().create_result(image_result.type(),
                                                         image_result.precision());
    if (!image_result.is_single_value() && image_result.is_allocated()) {
      const InputDescriptor input_descriptor = {image_result.type(),
                                                InputRealizationMode::OperationDomain};
      realization_operation = RealizeOnDomainOperation::construct_if_needed(
          this->context(),
          image_result,
          input_descriptor,
          Domain(image_result.domain().data_size));
      if (realization_operation) {
        realize_input.share_data(image_result);
        realization_operation->map_input_to_result(&realize_input);
        realization_operation->evaluate();
        result_to_write = &realization_operation->get_result();
      }
    }

    Main &bmain = const_cast<Main &>(this->context().get_main());
    /* A uniform input has no raster. Use a single pixel until the graph sets a resolution. */
    const int2 size = result_to_write->is_single_value() ? int2(1) :
                                                          result_to_write->domain().data_size;
    if (size.x < 1 || size.y < 1) {
      if (realization_operation) {
        realization_operation->get_result().reset();
        delete realization_operation;
      }
      return;
    }

    Image *image = nullptr;
    for (Image *ima = static_cast<Image *>(bmain.images.first()); ima;
         ima = static_cast<Image *>(ima->id.next))
    {
      if (STREQ(ima->id.name + 2, name.c_str())) {
        image = ima;
        break;
      }
    }
    const bool created = image == nullptr;
    if (created) {
      /* Same creation path as bpy.data.images.new — appears in Image lists. */
      const float black[4] = {0.0f, 0.0f, 0.0f, 1.0f};
      image = BKE_image_add_generated(&bmain,
                                      uint(size.x),
                                      uint(size.y),
                                      name.c_str(),
                                      32,
                                      true,
                                      0,
                                      black,
                                      false,
                                      false,
                                      false);
      if (image) {
        /* Keep visible in the Image list even with no external users. */
        id_us_ensure_real(&image->id);
        id_fake_user_set(&image->id);
      }
    }
    if (!image) {
      if (realization_operation) {
        realization_operation->get_result().reset();
        delete realization_operation;
      }
      return;
    }

    id_us_ensure_real(&image->id);
    image_nodes_record_output(image->id.name + 2);

    /* Schedule the copy while the Result is live. Only the ID and size survive the
     * operation. The ImBuf is acquired after the wait, never across GPU submission. */
    bool queued = false;
    // Keep GPU image outputs resident on the GPU (zero synchronous PCIe readback), including
    // previously generated images that Blender converted to IMA_SRC_FILE when packed/saved.
    // Cycles / Python / Save lazily trigger IMB_ensure_host_buffer() when CPU pixels are needed.
    if (ELEM(image->source, IMA_SRC_GENERATED, IMA_SRC_FILE) &&
        !result_to_write->is_single_value() && result_to_write->is_allocated() &&
        result_to_write->type() == ResultType::Color && result_to_write->is_stored_on_gpu() &&
        !std::getenv("GTE_POOL_HOST_IMAGE") && !BKE_image_paint_layers_has_stack(*image))
    {
      publish(bmain, image, size, created, [](float *) {}, result_to_write->gpu_texture());
      queued = true;
    }
    if (!queued && gpu::ComputeBatch::active && !result_to_write->is_single_value() &&
        result_to_write->is_allocated() && result_to_write->type() == ResultType::Color &&
        result_to_write->is_stored_on_gpu())
    {
      GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);
      queued = gpu::ComputeBatch::active->read_rgba(
          result_to_write->gpu_texture(), [&bmain, image, size, created](auto fill) {
            publish(bmain, image, size, created, fill);
          });
    }
    if (!queued) {
      publish(bmain, image, size, created, [&](float *dst) {
        const int pixel_count = size.x * size.y;
        const size_t pixel_bytes = size_t(pixel_count) * 4 * sizeof(float);
        if (result_to_write->is_single_value()) {
          const Color color = result_single_value_to_color(*result_to_write);
          for (int i = 0; i < pixel_count; i++) {
            dst[i * 4 + 0] = color.r;
            dst[i * 4 + 1] = color.g;
            dst[i * 4 + 2] = color.b;
            dst[i * 4 + 3] = color.a;
          }
        }
        else if (result_to_write->is_allocated() && result_to_write->type() == ResultType::Color) {
          if (result_to_write->is_stored_on_gpu()) {
            /* Read the RGBA result straight into the Image buffer. */
            GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);
            GPU_texture_read(*result_to_write, GPU_DATA_FLOAT, 0, dst);
          }
          else {
            std::memcpy(dst, result_to_write->cpu_data().data(), pixel_bytes);
          }
        }
        else {
          std::memset(dst, 0, pixel_bytes);
        }
      });
    }
    if (realization_operation) {
      realization_operation->get_result().reset();
      delete realization_operation;
    }
  }

  static void publish(Main &bmain,
                      Image *image,
                      const int2 size,
                      const bool created,
                      FunctionRef<void(float *)> fill,
                      gpu::Texture *source = nullptr)
  {
    ImageUser image_user = {};
    BLI_thread_lock(LOCK_DRAW_IMAGE);

    void *lock = nullptr;
    ImBuf *image_buffer = source ? BKE_image_acquire_ibuf_gpu(image, &image_user, &lock) :
                                   BKE_image_acquire_ibuf(image, &image_user, &lock);
    if (!image_buffer) {
      BLI_thread_unlock(LOCK_DRAW_IMAGE);
      return;
    }

    if (int2(image_buffer->x, image_buffer->y) != size) {
      IMB_free_byte_pixels(image_buffer);
      IMB_free_float_pixels(image_buffer);
      IMB_free_gpu_textures(image_buffer);
      image_buffer->x = size.x;
      image_buffer->y = size.y;
      /* Keep generation metadata in sync for the Image Editor. */
      if (ImageTile *tile = static_cast<ImageTile *>(image->tiles.first())) {
        tile->gen_x = size.x;
        tile->gen_y = size.y;
      }
    }

    if (source) {
      const auto format = GPU_texture_format(source);
      gpu::Texture *target = image_buffer->gpu.texture;
      if (!target || GPU_texture_format(target) != format || target == source ||
          GPU_texture_width(target) != size.x || GPU_texture_height(target) != size.y) {
        target = GPU_texture_create_2d("GTE Image Output",size.x,size.y,1,format,
                                       GPU_TEXTURE_USAGE_GENERAL,nullptr);
        if (target == nullptr) {
          BKE_image_release_ibuf(image, image_buffer, lock);
          BLI_thread_unlock(LOCK_DRAW_IMAGE);
          return;
        }
        IMB_assign_gpu_texture(image_buffer,target);
      }
      IMB_free_byte_pixels(image_buffer);
      IMB_free_float_pixels(image_buffer);
      image_buffer->channels = 4;
      GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);
      GPU_texture_copy(target,source);
      if (BLI_thread_is_main()) {
        IMB_ensure_gpu_context();
      }
      image_buffer->userflags |= IB_HOST_BUFFER_INVALID;
      if (std::getenv("GTE_POOL_LOG")) {
        std::fprintf(stderr,"[ResidentImage] %dx%d\n",size.x,size.y);
      }
    }
    else {
      if ((!image_buffer->float_data() || image_buffer->channels != 4) &&
          !IMB_alloc_float_pixels(image_buffer, 4, false))
      {
        BKE_image_release_ibuf(image, image_buffer, lock);
        BLI_thread_unlock(LOCK_DRAW_IMAGE);
        return;
      }
      float *dst = image_buffer->float_data_for_write();
      fill(dst);
    }
    image->flag |= IMA_VIEW_AS_RENDER;
    const char *to_colorspace = IMB_colormanagement_role_colorspace_name_get(
        COLOR_ROLE_SCENE_LINEAR);
    IMB_colormanagement_assign_float_colorspace(image_buffer, to_colorspace);

    IMB_mark_dirty(image_buffer);
    if (source) {
      /* GPU texture is already authoritative and up to date; do not mark a full CPU->GPU
       * partial update, or the next EEVEE draw will free and re-upload ibuf->gpu.texture. */
      image_buffer->gpu.partial_update_changeset_id = IMB_partial_update_changeset_id_current();
    }
    else {
      IMB_partial_update_mark_full(image_buffer);
    }
    BKE_image_release_ibuf(image, image_buffer, lock);
    BLI_thread_unlock(LOCK_DRAW_IMAGE);

    /* Drop cached GPU textures so materials / Image Editor / 3D View re-upload
     * from the CPU buffer. Leaving them made other editors show the last cook. */
    if (!source) {
      BKE_image_free_gpu_texture_caches(image);
    }

    /* Shaders sample GPU textures at draw time, so freeing the GPU cache is enough
     * for materials. Geometry nodes / compositor / modifiers evaluate in the
     * depsgraph and depend on GENERIC_DATABLOCK — ID_RECALC_SOURCE alone only
     * tags PARAMETERS. Tag like IMAGE_OT_reload so those consumers recook in the
     * same event cycle (area refresh, then wm_event_do_depsgraph). */
    DEG_id_tag_update(&image->id, 0);
    DEG_id_tag_update(&image->id, ID_RECALC_SOURCE | ID_RECALC_EDITORS);
    WM_main_add_notifier(NC_IMAGE | NA_EDITED, image);
    if (created) {
      WM_main_add_notifier(NC_IMAGE | NA_ADDED, image);
    }
    /* Texture Paint layers / masks that use this Image as a live source keep a
     * composited cache. Invalidate and rebuild those stacks so the 3D view and
     * layer panel match the new pixels. */
    BKE_image_paint_layers_on_source_changed(bmain, *image);
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new FileOutputOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeFileOutput"_ustr);
  ntype.ui_name = "Image Output";
  ntype.ui_description =
      "Write the input into a named Image datablock that appears in the Image list for reuse";
  ntype.nclass = NODE_CLASS_OUTPUT;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  ntype.no_muting = true;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_file_output_cc
