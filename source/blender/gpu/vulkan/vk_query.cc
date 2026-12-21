/* SPDX-FileCopyrightText: 2022 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup gpu
 */

#include "vk_query.hh"
#include "vk_backend.hh"
#include "vk_context.hh"

#include "GPU_debug.hh"
#include "GPU_compute_batch.hh"
#include "vk_texture.hh"
#include "vk_data_conversion.hh"
#include "BLI_vector.hh"

namespace blender::gpu {

VKQueryPool::~VKQueryPool()
{
  VKBackend &backend = VKBackend::get();
  const VKDevice &device = backend.device;

  while (!vk_query_pools_.is_empty()) {
    VkQueryPool vk_query_pool = vk_query_pools_.pop_last();
    device.functions.vkDestroyQueryPool(device.vk_handle(), vk_query_pool, nullptr);
  }
}

uint32_t VKQueryPool::query_index_in_pool() const
{
  return queries_issued_ - (vk_query_pools_.size() - 1) * query_chunk_len_;
}

void VKQueryPool::init(GPUQueryType type)
{
  BLI_assert(vk_query_pools_.is_empty());
  queries_issued_ = 0;
  vk_query_type_ = to_vk_query_type(type);
}

void VKQueryPool::begin_query()
{
  VKBackend &backend = VKBackend::get();
  const VKDevice &device = backend.device;

  uint32_t pool_index = queries_issued_ / query_chunk_len_;
  bool is_new_pool = (queries_issued_ % query_chunk_len_) == 0;

  if (pool_index == vk_query_pools_.size()) {
    BLI_assert(is_new_pool);

    VkQueryPoolCreateInfo create_info = {};
    create_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    create_info.queryType = vk_query_type_;
    create_info.queryCount = query_chunk_len_;

    VkQueryPool vk_query_pool = VK_NULL_HANDLE;
    device.functions.vkCreateQueryPool(device.vk_handle(), &create_info, nullptr, &vk_query_pool);
    vk_query_pools_.append(vk_query_pool);
  }
  BLI_assert(pool_index < vk_query_pools_.size());

  /* When using a new query pool make sure to reset it before first usage. */
  VKContext &context = *VKContext::get();
  VkQueryPool vk_query_pool = vk_query_pools_[pool_index];
  if (is_new_pool) {
    render_graph::VKResetQueryPoolNode::Data reset_query_pool = {};
    reset_query_pool.vk_query_pool = vk_query_pool;
    reset_query_pool.first_query = 0;
    reset_query_pool.query_count = query_chunk_len_;
    context.render_graph().add_node(reset_query_pool);
  }

  render_graph::VKBeginQueryNode::Data begin_query = {};
  begin_query.vk_query_pool = vk_query_pool;
  begin_query.query_index = query_index_in_pool();
  context.render_graph().add_node(begin_query);
}

void VKQueryPool::end_query()
{
  VKContext &context = *VKContext::get();
  render_graph::VKEndQueryNode::Data end_query = {};
  end_query.vk_query_pool = vk_query_pools_.last();
  end_query.query_index = query_index_in_pool();
  context.render_graph().add_node(end_query);
  queries_issued_ += 1;
}

void VKQueryPool::get_occlusion_result(MutableSpan<uint32_t> r_values)
{
  VKContext &context = *VKContext::get();
  /* During selection the frame buffer is still rendering. It needs to finish the render scope to
   * ensure the END_RENDERING node */
  context.rendering_end();
  context.flush_render_graph(RenderGraphFlushFlags::SUBMIT |
                             RenderGraphFlushFlags::WAIT_FOR_COMPLETION |
                             RenderGraphFlushFlags::RENEW_RENDER_GRAPH);

  int queries_left = queries_issued_;
  int pool_index = 0;
  VKBackend &backend = VKBackend::get();
  const VKDevice &device = backend.device;
  while (queries_left) {
    VkQueryPool vk_query_pool = vk_query_pools_[pool_index];
    uint32_t *r_values_chunk = &r_values[pool_index * query_chunk_len_];
    uint32_t values_chunk_size = min_ii(queries_left, query_chunk_len_);
    device.functions.vkGetQueryPoolResults(device.vk_handle(),
                                           vk_query_pool,
                                           0,
                                           values_chunk_size,
                                           values_chunk_size * sizeof(uint32_t),
                                           r_values_chunk,
                                           sizeof(uint32_t),
                                           VK_QUERY_RESULT_WAIT_BIT);

    queries_left = max_ii(queries_left - query_chunk_len_, 0);
    pool_index += 1;
  }
}


/* Use the existing transfer nodes, including the host visibility barrier. Only the
 * wait and format conversion move from each output to the end of the evaluation. */
class VKComputeBatch final : public ComputeBatch {
  struct Transfer {
    VKBuffer buffer;
    TextureFormat format;
    size_t pixels;
    Publish publish;
  };
  struct Interval {
    int start;
    int end;
    Timing callback;
  };
  Vector<std::unique_ptr<Transfer>> transfers_;
  Vector<Interval> intervals_;
  size_t bytes_ = 0;
  static constexpr int capacity = 2048;
  VkQueryPool pool_ = VK_NULL_HANDLE;
  int used_ = 0;
  double period_ = 0;
  uint64_t mask_ = 0;

 public:
  explicit VKComputeBatch(bool profile)
  {
    if (!profile) {
      return;
    }
    const VKDevice &device = VKBackend::get().device;
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device.physical_device_get(), &count, nullptr);
    Array<VkQueueFamilyProperties> props(count);
    vkGetPhysicalDeviceQueueFamilyProperties(device.physical_device_get(), &count, props.data());
    const uint32_t bits = props[device.queue_family_get()].timestampValidBits;
    if (!bits) {
      return;
    }
    mask_ = UINT64_MAX >> (64 - bits);
    period_ = device.physical_device_properties_get().limits.timestampPeriod;
    VkQueryPoolCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = capacity;
    if (device.functions.vkCreateQueryPool(device.vk_handle(), &info, nullptr, &pool_) != VK_SUCCESS) {
      pool_ = VK_NULL_HANDLE;
      return;
    }
    VKContext::get()->render_graph().add_node(
        render_graph::VKResetQueryPoolData{pool_, 0, capacity, false});
  }

  ~VKComputeBatch() override
  {
    finish();
  }

  int timestamp() override
  {
    if (!pool_ || used_ >= capacity) {
      return -1;
    }
    VKContext::get()->render_graph().add_node(
        render_graph::VKResetQueryPoolData{pool_, uint32_t(used_), 0, true});
    return used_++;
  }

  void measure(int start, Timing callback) override
  {
    const int end = timestamp();
    if (end == -1) {
      callback(-1);
      return;
    }
    intervals_.append({start, end, std::move(callback)});
  }

  bool read_rgba(Texture *texture, Publish publish) override
  {
    auto *tex = static_cast<VKTexture *>(texture);
    if (!allow_readback || tex->is_texture_view() || tex->type_get() != GPU_TEXTURE_2D ||
        !ELEM(tex->format_get(), TextureFormat::SFLOAT_32_32_32_32, TextureFormat::SFLOAT_16_16_16_16) ||
        tex->format_get() != tex->device_format_get())
    {
      return false;
    }
    const size_t pixels = size_t(tex->width_get()) * tex->height_get();
    const size_t bytes = pixels * to_bytesize(tex->format_get());
    if (bytes + bytes_ > 64 * 1024 * 1024) {
      return false;
    }
    auto item = std::make_unique<Transfer>();
    if (!item->buffer.create(bytes,
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                             VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                                 VMA_ALLOCATION_CREATE_MAPPED_BIT,
                             0.2f,
                             false,
                             "ComputeBatch::read_rgba") ||
        !item->buffer.is_mapped())
    {
      return false;
    }
    item->format = tex->format_get();
    item->pixels = pixels;
    item->publish = std::move(publish);
    VKContext &context = *VKContext::get();
    context.rendering_end();
    render_graph::VKCopyImageToBufferNode::CreateInfo copy = {};
    copy.vk_image_aspects = VK_IMAGE_ASPECT_COLOR_BIT;
    copy.node_data.src_image = tex->vk_image_handle();
    copy.node_data.dst_buffer = item->buffer.resource();
    copy.node_data.region.imageExtent = {uint32_t(tex->width_get()), uint32_t(tex->height_get()), 1};
    copy.node_data.region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    context.render_graph().add_node(copy);
    context.render_graph().add_node(
        render_graph::VKSynchronizeReadbackNode::CreateInfo{item->buffer.resource()});
    bytes_ += bytes;
    transfers_.append(std::move(item));
    return true;
  }

  void finish() override
  {
    if (!pool_ && transfers_.is_empty()) {
      return;
    }
    VKContext::get()->finish();
    static const bool trace = std::getenv("GTE_TRACE_BATCH") != nullptr;
    if (trace) {
      fprintf(stderr,
              "GTE batch: %d stamps, %lld transfers, %zu bytes\n",
              used_,
              static_cast<long long>(transfers_.size()),
              bytes_);
    }
    if (pool_) {
      const VKDevice &device = VKBackend::get().device;
      Array<uint64_t> ticks(used_);
      const bool ok = used_ && device.functions.vkGetQueryPoolResults(
          device.vk_handle(), pool_, 0, used_, sizeof(uint64_t) * used_, ticks.data(),
          sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS;
      for (const Interval &range : intervals_) {
        const uint64_t elapsed = ok ? (ticks[range.end] - ticks[range.start]) & mask_ : 0;
        range.callback(ok ? int64_t(double(elapsed) * period_) : -1);
      }
      device.functions.vkDestroyQueryPool(device.vk_handle(), pool_, nullptr);
      pool_ = VK_NULL_HANDLE;
      intervals_.clear();
    }
    for (const auto &item : transfers_) {
      item->buffer.invalidate_mapped_memory();
      item->publish([&](float *dst) {
        convert_device_to_host(dst, item->buffer.mapped_memory_get(), item->pixels,
                               GPU_DATA_FLOAT, item->format, item->format);
      });
    }
    transfers_.clear();
    bytes_ = 0;
  }
};

std::unique_ptr<ComputeBatch> vk_compute_batch_create(bool profile)
{
  return std::make_unique<VKComputeBatch>(profile);
}

}  // namespace blender::gpu
