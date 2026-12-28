/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cstring>
#include <string>

#include "BKE_attribute.hh"
#include "BKE_geometry_set.hh"
#include "BKE_pointcloud.hh"
#include "BLI_array.hh"
#include "BLI_math_vector.hh"
#include "BLI_vector.hh"
#include "DNA_pointcloud_types.h"

#include "GPU_compute.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"

#include "COM_context.hh"
#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"
#include "NOD_socket_declarations_geometry.hh"

#include "gpu_shader_create_info.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_regions_cc {

using namespace blender::compositor;

/* Threshold components are numbered by the first qualifying pixel in scan
 * order. */
struct PixelRegion {
  int count = 0;
  double2 sum = double2(0.0);
  int2 min = int2(0);
  int2 max = int2(0);
  float low = 0.0f;
  float high = 0.0f;

  void add(const int2 pixel) {
    sum += double2(pixel);
    if (count == 0) {
      min = max = pixel;
    } else {
      min = math::min(min, pixel);
      max = math::max(max, pixel);
    }
    count++;
  }
};

struct PixelRegions {
  Array<int> labels;
  Vector<PixelRegion> regions;
};

/* An iterative flood keeps the CPU stack bounded even for solid masks. */
template <typename Key, typename Accumulate>
static PixelRegions gather_regions(const int2 size, const Span<Key> keys,
                                   const bool use_diagonals,
                                   const Accumulate &accumulate) {
  constexpr int background = -1;
  PixelRegions result{Array<int>(keys.size(), background), {}};
  Vector<int> queue;
  const int2 offsets[] = {{-1, 0},  {1, 0},  {0, -1}, {0, 1},
                          {-1, -1}, {-1, 1}, {1, -1}, {1, 1}};
  for (const int start : keys.index_range()) {
    if (keys[start] < 0 || result.labels[start] != background) {
      continue;
    }

    const int region_id = int(result.regions.size());
    PixelRegion region;
    result.labels[start] = region_id;
    queue.clear();
    queue.append(start);
    for (int i = 0; i < queue.size(); i++) {
      const int index = queue[i];
      const int2 pixel(index % size.x, index / size.x);
      region.add(pixel);
      accumulate(region, pixel);
      for (const int2 offset :
           Span<int2>(offsets, use_diagonals ? 8 : 4)) {
        const int2 neighbor = pixel + offset;
        if (neighbor.x < 0 || neighbor.x >= size.x || neighbor.y < 0 ||
            neighbor.y >= size.y) {
          continue;
        }
        const int next = neighbor.y * size.x + neighbor.x;
        if (keys[next] == keys[start] && result.labels[next] == background) {
          result.labels[next] = region_id;
          queue.append(next);
        }
      }
    }
    result.regions.append(region);
  }
  return result;
}

static void declare_threshold_inputs(NodeDeclarationBuilder &b) {
  b.add_input<decl::Float>("Mask"_ustr)
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .compositor_realization_mode(CompositorInputRealizationMode::Transforms)
      .description("Scalar mask field thresholded into connected regions");
  b.add_input<decl::Float>("Threshold"_ustr)
      .default_value(0.5f)
      .description("Values above this threshold belong to foreground regions");
  b.add_input<decl::Bool>("Invert"_ustr)
      .description("Select values below the threshold");
  b.add_input<decl::Bool>("Diagonal"_ustr)
      .description("Connect diagonally touching pixels");
}

static PixelRegions threshold_regions(Context &context, const Result &mask,
                                      const Domain &domain,
                                      const float threshold, const bool invert,
                                      const bool diagonal) {
  const int2 size = domain.data_size;
  Array<int8_t> keys(int64_t(size.x) * size.y);
  Result cpu = context.create_result(ResultType::Float);
  const Result *pixels = &mask;
  if (mask.is_stored_on_gpu()) {
    cpu = mask.download_to_cpu();
    pixels = &cpu;
  }
  parallel_for(size, [&](const int2 pixel) {
    const float value = pixels->load_pixel<float, true>(pixel);
    const bool active = invert ? value < threshold : value >= threshold;
    keys[int64_t(pixel.y) * size.x + pixel.x] = active ? 0 : -1;
  });
  if (cpu.is_allocated()) {
    cpu.reset();
  }

  return gather_regions<int8_t>(size, keys, diagonal,
                                [](PixelRegion &, const int2 &) {});
}

static void share_raster(Context &context, Result &destination, Result &cpu) {
  if (context.use_gpu()) {
    Result gpu = cpu.upload_to_gpu(true);
    destination.set_precision(gpu.precision());
    destination.share_data(gpu);
    gpu.reset();
  } else {
    destination.set_precision(cpu.precision());
    destination.share_data(cpu);
  }
  cpu.reset();
}

class MaskRegionsOperation : public NodeOperation {
protected:
  using NodeOperation::NodeOperation;
  Domain source_domain() {
    const Result &mask = get_input("Mask"_ustr);
    return mask.is_single_value() ? context().get_compositing_domain()
                                  : mask.domain();
  }
  PixelRegions regions(const Domain &domain) {
    return threshold_regions(
        context(), get_input("Mask"_ustr), domain,
        get_input("Threshold"_ustr).get_single_value_default<float>(),
        get_input("Invert"_ustr).get_single_value_default<bool>(),
        get_input("Diagonal"_ustr).get_single_value_default<bool>());
  }
};

static gpu::StorageBuf *gpu_mask_to_labels(const Result &mask,
                                           const int2 size,
                                           const float threshold,
                                           const bool invert,
                                           const bool diagonal,
                                           uint32_t &r_num_regions)
{
  const bool is_single = mask.is_single_value();
  const std::string key = is_single ? "reg_mask_key_s" : "reg_mask_key_t";
  gpu::Shader *sh = gte_cached_compute_shader(key, [&]() -> gpu::Shader * {
    using namespace blender::gpu::shader;
    ShaderCreateInfo info("pyGPU_Shader");
    info.local_group_size(16, 16);
    info.push_constant(Type::int2_t, "sz");
    info.push_constant(Type::float_t, "thresh");
    info.push_constant(Type::int_t, "inv_flag");
    if (is_single) {
      info.push_constant(Type::float_t, "val_c");
    }
    else {
      info.sampler(0, ImageType::Float2D, "mask_tx");
    }
    info.storage_buf(0, Qualifier::write, "uint", "keys[]");
    std::string src = "void main()\n{\n"
                      "  ivec2 p = ivec2(gl_GlobalInvocationID.xy);\n"
                      "  if (p.x >= sz.x || p.y >= sz.y) { return; }\n";
    src += is_single ? "  float v = val_c;\n" : "  float v = texelFetch(mask_tx, p, 0).x;\n";
    src += "  bool is_active = (inv_flag != 0) ? (v < thresh) : (v >= thresh);\n"
           "  keys[p.y * sz.x + p.x] = is_active ? 1u : 0u;\n}\n";
    info.compute_source_generated = src;
    return GPU_shader_create_from_info_python(
        reinterpret_cast<const GPUShaderCreateInfo *>(&info));
  });
  if (!sh) {
    r_num_regions = 0;
    return nullptr;
  }

  const size_t n_bytes = size_t(size.x) * size_t(size.y) * sizeof(uint32_t);
  gpu::StorageBuf *keys_ssbo = GPU_storagebuf_create_ex(
      n_bytes, nullptr, GPU_USAGE_DEVICE_ONLY, "reg_mask_keys");
  gpu::StorageBuf *labels_ssbo = GPU_storagebuf_create_ex(
      n_bytes, nullptr, GPU_USAGE_DEVICE_ONLY, "reg_mask_labels");

  GPU_shader_bind(sh);
  GPU_shader_uniform_2iv(sh, "sz", size);
  GPU_shader_uniform_1f(sh, "thresh", threshold);
  GPU_shader_uniform_1i(sh, "inv_flag", invert ? 1 : 0);
  if (is_single) {
    GPU_shader_uniform_1f(sh, "val_c", mask.get_single_value_default<float>());
  }
  else {
    mask.bind_as_texture(sh, "mask_tx");
  }
  GPU_storagebuf_bind(keys_ssbo, 0);
  compute_dispatch_threads_at_least(sh, size);
  GPU_storagebuf_unbind(keys_ssbo);
  if (!is_single) {
    mask.unbind_as_texture();
  }
  GPU_shader_unbind();
  GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

  r_num_regions = gte_gpu_ccl_compact(keys_ssbo, labels_ssbo, size, diagonal);
  GPU_storagebuf_free(keys_ssbo);
  return labels_ssbo;
}

class PointsFromBlobsOperation : public MaskRegionsOperation {
public:
  using MaskRegionsOperation::MaskRegionsOperation;

  bool execute_gpu()
  {
    const Domain domain = source_domain();
    const int2 size = domain.data_size;
    if (size.x <= 0 || size.y <= 0) {
      return false;
    }
    uint32_t num_regions = 0;
    gpu::StorageBuf *labels_ssbo = gpu_mask_to_labels(
        get_input("Mask"_ustr),
        size,
        get_input("Threshold"_ustr).get_single_value_default<float>(),
        get_input("Invert"_ustr).get_single_value_default<bool>(),
        get_input("Diagonal"_ustr).get_single_value_default<bool>(),
        num_regions);
    if (!labels_ssbo) {
      return false;
    }

    bke::GeometrySet geometry;
    if (num_regions > 0u) {
      gpu::Shader *stat_sh = gte_cached_compute_shader("reg_blob_stats", []() -> gpu::Shader * {
        using namespace blender::gpu::shader;
        ShaderCreateInfo info("pyGPU_Shader");
        info.local_group_size(16, 16);
        info.push_constant(Type::int2_t, "sz");
        info.storage_buf(0, Qualifier::read, "uint", "labels[]");
        info.storage_buf(1, Qualifier::read_write, "uint", "stats[]");
        info.compute_source_generated = R"GLSL(
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= sz.x || p.y >= sz.y) { return; }
  uint cid = labels[p.y * sz.x + p.x];
  if (cid == 0xFFFFFFFFu) { return; }
  uint base = cid * 7u;
  atomicAdd(stats[base + 0u], 1u);
  atomicAdd(stats[base + 1u], uint(p.x));
  atomicAdd(stats[base + 2u], uint(p.y));
  atomicMax(stats[base + 3u], ~uint(p.x));
  atomicMax(stats[base + 4u], ~uint(p.y));
  atomicMax(stats[base + 5u], uint(p.x));
  atomicMax(stats[base + 6u], uint(p.y));
}
)GLSL";
        return GPU_shader_create_from_info_python(
            reinterpret_cast<const GPUShaderCreateInfo *>(&info));
      });
      if (!stat_sh) {
        GPU_storagebuf_free(labels_ssbo);
        return false;
      }

      const size_t s_bytes = size_t(num_regions) * 7 * sizeof(uint32_t);
      gpu::StorageBuf *stats_ssbo = GPU_storagebuf_create_ex(
          s_bytes, nullptr, GPU_USAGE_DYNAMIC, "reg_blob_stats");
      GPU_storagebuf_clear_to_zero(stats_ssbo);
      GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

      GPU_shader_bind(stat_sh);
      GPU_shader_uniform_2iv(stat_sh, "sz", size);
      GPU_storagebuf_bind(labels_ssbo, 0);
      GPU_storagebuf_bind(stats_ssbo, 1);
      compute_dispatch_threads_at_least(stat_sh, size);
      GPU_storagebuf_unbind(stats_ssbo);
      GPU_storagebuf_unbind(labels_ssbo);
      GPU_shader_unbind();
      GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_BUFFER_UPDATE);

      Array<uint32_t> host(size_t(num_regions) * 7);
      GPU_storagebuf_read(stats_ssbo, host.data());
      GPU_storagebuf_free(stats_ssbo);

      PointCloud *points = BKE_pointcloud_new_nomain(PointCloudType::Points, int(num_regions));
      geometry.replace_pointcloud(points);
      MutableSpan<float3> positions = points->positions_for_write();
      bke::MutableAttributeAccessor attributes = points->attributes_for_write();
      auto ids = attributes.lookup_or_add_for_write_span<int>("id", bke::AttrDomain::Point);
      auto areas = attributes.lookup_or_add_for_write_span<float>("area", bke::AttrDomain::Point);
      auto bounds = attributes.lookup_or_add_for_write_span<float2>("bounds",
                                                                   bke::AttrDomain::Point);
      const float2 fsize(size);
      for (uint32_t i = 0; i < num_regions; i++) {
        const uint32_t *s = &host[size_t(i) * 7];
        const double cnt = double(math::max(s[0], 1u));
        const float2 center = (float2(float(double(s[1]) / cnt), float(double(s[2]) / cnt)) +
                               0.5f) /
                              fsize;
        const int min_x = int(~s[3]);
        const int min_y = int(~s[4]);
        const int max_x = int(s[5]);
        const int max_y = int(s[6]);
        positions[i] = float3(center, 0.0f);
        ids.span[i] = int(i);
        areas.span[i] = float(s[0]);
        bounds.span[i] = float2(float(max_x - min_x + 1), float(max_y - min_y + 1));
      }
      ids.finish();
      areas.finish();
      bounds.finish();
    }
    GPU_storagebuf_free(labels_ssbo);

    Result &output = get_result("Points"_ustr);
    output.allocate_single_value();
    output.set_single_value(std::make_shared<const bke::GeometrySet>(std::move(geometry)));
    return true;
  }

  void execute() override {
    if (context().use_gpu() && this->execute_gpu()) {
      return;
    }
    const Domain domain = source_domain();
    const PixelRegions found = regions(domain);
    bke::GeometrySet geometry;
    if (!found.regions.is_empty()) {
      PointCloud *points = BKE_pointcloud_new_nomain(PointCloudType::Points,
                                                     int(found.regions.size()));
      geometry.replace_pointcloud(points);
      MutableSpan<float3> positions = points->positions_for_write();
      bke::MutableAttributeAccessor attributes = points->attributes_for_write();
      auto ids = attributes.lookup_or_add_for_write_span<int>(
          "id", bke::AttrDomain::Point);
      auto areas = attributes.lookup_or_add_for_write_span<float>(
          "area", bke::AttrDomain::Point);
      auto bounds = attributes.lookup_or_add_for_write_span<float2>(
          "bounds", bke::AttrDomain::Point);
      const float2 size(domain.data_size);
      for (const int i : found.regions.index_range()) {
        const PixelRegion &region = found.regions[i];
        const float2 center =
            (float2(region.sum / double(region.count)) + 0.5f) / size;
        positions[i] = float3(center, 0.0f);
        ids.span[i] = i;
        areas.span[i] = float(region.count);
        bounds.span[i] = float2(region.max - region.min + 1);
      }
      ids.finish();
      areas.finish();
      bounds.finish();
    }
    Result &output = get_result("Points"_ustr);
    output.allocate_single_value();
    output.set_single_value(
        std::make_shared<const bke::GeometrySet>(std::move(geometry)));
  }
};

class SegmentByConnectivityOperation : public MaskRegionsOperation {
public:
  using MaskRegionsOperation::MaskRegionsOperation;

  bool execute_gpu()
  {
    const Domain domain = source_domain();
    const int2 size = domain.data_size;
    if (size.x <= 0 || size.y <= 0) {
      return false;
    }
    uint32_t num_regions = 0;
    gpu::StorageBuf *labels_ssbo = gpu_mask_to_labels(
        get_input("Mask"_ustr),
        size,
        get_input("Threshold"_ustr).get_single_value_default<float>(),
        get_input("Invert"_ustr).get_single_value_default<bool>(),
        get_input("Diagonal"_ustr).get_single_value_default<bool>(),
        num_regions);
    if (!labels_ssbo) {
      return false;
    }

    Result &out = get_result("ID"_ustr);
    out.set_precision(ResultPrecision::Full);
    out.allocate_texture(domain);
    const gpu::TextureFormat fmt = Result::gpu_texture_format(out.type(), out.precision());
    const std::string key = "reg_seg_out:" + std::to_string(int(fmt));
    gpu::Shader *sh = gte_cached_compute_shader(key, [&]() -> gpu::Shader * {
      using namespace blender::gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(16, 16);
      info.push_constant(Type::int2_t, "sz");
      info.storage_buf(0, Qualifier::read, "uint", "labels[]");
      info.image(0, fmt, Qualifier::write, ImageReadWriteType::Int2D, "out_img");
      info.compute_source_generated = R"GLSL(
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= sz.x || p.y >= sz.y) { return; }
  uint cid = labels[p.y * sz.x + p.x];
  int v = (cid == 0xFFFFFFFFu) ? -1 : int(cid);
  imageStore(out_img, p, ivec4(v));
}
)GLSL";
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    });
    if (!sh) {
      GPU_storagebuf_free(labels_ssbo);
      out.reset();
      return false;
    }

    GPU_shader_bind(sh);
    GPU_shader_uniform_2iv(sh, "sz", size);
    GPU_storagebuf_bind(labels_ssbo, 0);
    out.bind_as_image(sh, "out_img");
    compute_dispatch_threads_at_least(sh, size);
    out.unbind_as_image();
    GPU_storagebuf_unbind(labels_ssbo);
    GPU_shader_unbind();
    GPU_storagebuf_free(labels_ssbo);
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    return true;
  }

  void execute() override {
    if (context().use_gpu() && this->execute_gpu()) {
      return;
    }
    const Domain domain = source_domain();
    const PixelRegions found = regions(domain);
    Result cpu =
        context().create_result(ResultType::Int, ResultPrecision::Full);
    cpu.allocate_texture(domain, false, ResultStorageType::CPUImage);
    cpu.cpu_data_for_write().typed<int>().copy_from(found.labels.as_span());
    share_raster(context(), get_result("ID"_ustr), cpu);
  }
};

class StatisticsByIDOperation : public NodeOperation {
public:
  using NodeOperation::NodeOperation;

  bool execute_gpu()
  {
    const Result &ids = get_input("ID"_ustr);
    const Result &source = get_input("Value"_ustr);
    const Domain domain = ids.is_single_value() ? compute_domain() : ids.domain();
    const int2 size = domain.data_size;
    if (size.x <= 0 || size.y <= 0) {
      return false;
    }

    const bool ids_single = ids.is_single_value();
    const bool val_single = source.is_single_value();
    const std::string k_key = ids_single ? "reg_id_key_s" : "reg_id_key_t";
    gpu::Shader *key_sh = gte_cached_compute_shader(k_key, [&]() -> gpu::Shader * {
      using namespace blender::gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(16, 16);
      info.push_constant(Type::int2_t, "sz");
      if (ids_single) {
        info.push_constant(Type::int_t, "id_c");
      }
      else {
        info.sampler(0, ImageType::Int2D, "id_tx");
      }
      info.storage_buf(0, Qualifier::write, "uint", "keys[]");
      std::string src = "void main()\n{\n"
                        "  ivec2 p = ivec2(gl_GlobalInvocationID.xy);\n"
                        "  if (p.x >= sz.x || p.y >= sz.y) { return; }\n";
      src += ids_single ? "  int id = id_c;\n" : "  int id = texelFetch(id_tx, p, 0).x;\n";
      src += "  keys[p.y * sz.x + p.x] = (id < 0) ? 0u : uint(id) + 1u;\n}\n";
      info.compute_source_generated = src;
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    });
    if (!key_sh) {
      return false;
    }

    const size_t n_bytes = size_t(size.x) * size_t(size.y) * sizeof(uint32_t);
    gpu::StorageBuf *keys_ssbo = GPU_storagebuf_create_ex(
        n_bytes, nullptr, GPU_USAGE_DEVICE_ONLY, "reg_stat_keys");
    gpu::StorageBuf *labels_ssbo = GPU_storagebuf_create_ex(
        n_bytes, nullptr, GPU_USAGE_DEVICE_ONLY, "reg_stat_labels");

    GPU_shader_bind(key_sh);
    GPU_shader_uniform_2iv(key_sh, "sz", size);
    if (ids_single) {
      GPU_shader_uniform_1i(key_sh, "id_c", ids.get_single_value_default<int>());
    }
    else {
      ids.bind_as_texture(key_sh, "id_tx");
    }
    GPU_storagebuf_bind(keys_ssbo, 0);
    compute_dispatch_threads_at_least(key_sh, size);
    GPU_storagebuf_unbind(keys_ssbo);
    if (!ids_single) {
      ids.unbind_as_texture();
    }
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

    const uint32_t num_regions = gte_gpu_ccl_compact(
        keys_ssbo, labels_ssbo, size, get_input("Diagonal"_ustr).get_single_value_default<bool>());
    GPU_storagebuf_free(keys_ssbo);

    gpu::StorageBuf *stats_ssbo = nullptr;
    if (num_regions > 0u) {
      const std::string s_key = val_single ? "reg_stat_acc_s" : "reg_stat_acc_t";
      gpu::Shader *acc_sh = gte_cached_compute_shader(s_key, [&]() -> gpu::Shader * {
        using namespace blender::gpu::shader;
        ShaderCreateInfo info("pyGPU_Shader");
        info.local_group_size(16, 16);
        info.push_constant(Type::int2_t, "sz");
        if (val_single) {
          info.push_constant(Type::float_t, "val_c");
        }
        else {
          info.sampler(0, ImageType::Float2D, "val_tx");
        }
        info.storage_buf(0, Qualifier::read, "uint", "labels[]");
        info.storage_buf(1, Qualifier::read_write, "uint", "stats[]");
        std::string src = R"GLSL(
uint float_to_ordered(float f)
{
  uint u = floatBitsToUint(f == 0.0 ? 0.0 : f);
  return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= sz.x || p.y >= sz.y) { return; }
  uint cid = labels[p.y * sz.x + p.x];
  if (cid == 0xFFFFFFFFu) { return; }
)GLSL";
        src += val_single ? "  float v = val_c;\n" : "  float v = texelFetch(val_tx, p, 0).x;\n";
        src += "  uint base = cid * 3u;\n"
               "  atomicAdd(stats[base + 0u], 1u);\n"
               "  atomicMax(stats[base + 1u], ~float_to_ordered(v));\n"
               "  atomicMax(stats[base + 2u], float_to_ordered(v));\n}\n";
        info.compute_source_generated = src;
        return GPU_shader_create_from_info_python(
            reinterpret_cast<const GPUShaderCreateInfo *>(&info));
      });
      if (!acc_sh) {
        GPU_storagebuf_free(labels_ssbo);
        return false;
      }

      stats_ssbo = GPU_storagebuf_create_ex(
          size_t(num_regions) * 3 * sizeof(uint32_t), nullptr, GPU_USAGE_DEVICE_ONLY, "reg_stats");
      GPU_storagebuf_clear_to_zero(stats_ssbo);
      GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

      GPU_shader_bind(acc_sh);
      GPU_shader_uniform_2iv(acc_sh, "sz", size);
      if (val_single) {
        GPU_shader_uniform_1f(acc_sh, "val_c", source.get_single_value_default<float>());
      }
      else {
        source.bind_as_texture(acc_sh, "val_tx");
      }
      GPU_storagebuf_bind(labels_ssbo, 0);
      GPU_storagebuf_bind(stats_ssbo, 1);
      compute_dispatch_threads_at_least(acc_sh, size);
      GPU_storagebuf_unbind(stats_ssbo);
      GPU_storagebuf_unbind(labels_ssbo);
      if (!val_single) {
        source.unbind_as_texture();
      }
      GPU_shader_unbind();
      GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
    }

    auto write_gpu_out = [&](const StringRef name, const int mode) {
      Result &output = get_result(UString(name));
      if (!this->is_result_needed(UString(name))) {
        return;
      }
      output.set_precision(ResultPrecision::Full);
      output.allocate_texture(domain);
      if (num_regions == 0u || !stats_ssbo) {
        const float4 zero(0.0f);
        GPU_texture_clear(output.gpu_texture(), GPU_DATA_FLOAT, zero);
        return;
      }
      const gpu::TextureFormat fmt = Result::gpu_texture_format(output.type(), output.precision());
      const std::string w_key = "reg_stat_w:" + std::to_string(mode) + ":" +
                                std::to_string(int(fmt));
      gpu::Shader *w_sh = gte_cached_compute_shader(w_key, [&]() -> gpu::Shader * {
        using namespace blender::gpu::shader;
        ShaderCreateInfo info("pyGPU_Shader");
        info.local_group_size(16, 16);
        info.push_constant(Type::int2_t, "sz");
        info.storage_buf(0, Qualifier::read, "uint", "labels[]");
        info.storage_buf(1, Qualifier::read, "uint", "stats[]");
        info.image(0, fmt, Qualifier::write, ImageReadWriteType::Float2D, "out_img");
        std::string src = R"GLSL(
float ordered_to_float(uint o)
{
  uint u = (o & 0x80000000u) != 0u ? (o & 0x7FFFFFFFu) : ~o;
  return uintBitsToFloat(u);
}
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= sz.x || p.y >= sz.y) { return; }
  uint cid = labels[p.y * sz.x + p.x];
  float v = 0.0;
  if (cid != 0xFFFFFFFFu) {
    uint base = cid * 3u;
)GLSL";
        if (mode == 0) {
          src += "    v = float(stats[base + 0u]);\n";
        }
        else if (mode == 1) {
          src += "    v = ordered_to_float(~stats[base + 1u]);\n";
        }
        else {
          src += "    v = ordered_to_float(stats[base + 2u]);\n";
        }
        src += "  }\n  imageStore(out_img, p, vec4(v, v, v, 1.0));\n}\n";
        info.compute_source_generated = src;
        return GPU_shader_create_from_info_python(
            reinterpret_cast<const GPUShaderCreateInfo *>(&info));
      });
      if (!w_sh) {
        return;
      }
      GPU_shader_bind(w_sh);
      GPU_shader_uniform_2iv(w_sh, "sz", size);
      GPU_storagebuf_bind(labels_ssbo, 0);
      GPU_storagebuf_bind(stats_ssbo, 1);
      output.bind_as_image(w_sh, "out_img");
      compute_dispatch_threads_at_least(w_sh, size);
      output.unbind_as_image();
      GPU_storagebuf_unbind(stats_ssbo);
      GPU_storagebuf_unbind(labels_ssbo);
      GPU_shader_unbind();
    };

    write_gpu_out("Area", 0);
    write_gpu_out("Minimum", 1);
    write_gpu_out("Maximum", 2);

    if (stats_ssbo) {
      GPU_storagebuf_free(stats_ssbo);
    }
    GPU_storagebuf_free(labels_ssbo);
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    return true;
  }

  void execute() override {
    if (context().use_gpu() && this->execute_gpu()) {
      return;
    }
    const Result &ids = get_input("ID"_ustr);
    const Result &source = get_input("Value"_ustr);
    const Domain domain =
        ids.is_single_value() ? compute_domain() : ids.domain();
    const int2 size = domain.data_size;

    Result cpu_ids = context().create_result(ResultType::Int);
    Result cpu_values = context().create_result(ResultType::Float);
    const Result *ids_read = &ids;
    const Result *values_read = &source;
    if (ids.is_stored_on_gpu()) {
      cpu_ids = ids.download_to_cpu();
      ids_read = &cpu_ids;
    }
    if (source.is_stored_on_gpu()) {
      cpu_values = source.download_to_cpu();
      values_read = &cpu_values;
    }

    Array<int> keys(int64_t(size.x) * size.y);
    parallel_for(size, [&](const int2 pixel) {
      keys[int64_t(pixel.y) * size.x + pixel.x] =
          ids_read->load_pixel<int, true>(pixel);
    });
    const PixelRegions found = gather_regions<int>(
        size, keys, get_input("Diagonal"_ustr).get_single_value_default<bool>(),
        [&](PixelRegion &region, const int2 &pixel) {
          const float value = values_read->load_pixel<float, true>(pixel);
          region.low = region.count == 1 ? value : math::min(region.low, value);
          region.high =
              region.count == 1 ? value : math::max(region.high, value);
        });

    if (cpu_ids.is_allocated()) {
      cpu_ids.reset();
    }
    if (cpu_values.is_allocated()) {
      cpu_values.reset();
    }

    write("Area", &PixelRegion::count, domain, found);
    write("Minimum", &PixelRegion::low, domain, found);
    write("Maximum", &PixelRegion::high, domain, found);
  }

private:
  template <typename T>
  void write(const StringRef name, const T PixelRegion::*member,
             const Domain &domain, const PixelRegions &found) {
    Result &output = get_result(UString(name));
    if (!this->is_result_needed(UString(name))) {
      return;
    }
    Result cpu =
        context().create_result(ResultType::Float, ResultPrecision::Full);
    cpu.allocate_texture(domain, false, ResultStorageType::CPUImage);
    parallel_for(domain.data_size, [&](const int2 p) {
      const int label = found.labels[int64_t(p.y) * domain.data_size.x + p.x];
      cpu.store_pixel(p,
                      label < 0 ? 0.0f : float(found.regions[label].*member));
    });
    share_raster(context(), output, cpu);
  }
};

static void declare_points(NodeDeclarationBuilder &b) {
  declare_threshold_inputs(b);
  b.add_output<decl::Geometry>("Points"_ustr)
      .description("One point per region in UV coordinates, with ID, area and "
                   "bounds attributes");
}

static void declare_segment(NodeDeclarationBuilder &b) {
  declare_threshold_inputs(b);
  b.add_output<decl::Int>("ID"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Integer region labels in pixel scan order, with -1 for the "
                   "background");
}

static void declare_statistics(NodeDeclarationBuilder &b) {
  b.add_input<decl::Float>("Value"_ustr)
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .compositor_domain_priority(1)
      .description("Scalar field to measure minimum and maximum values per ID region");
  b.add_input<decl::Int>("ID"_ustr)
      .default_value(-1)
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .compositor_domain_priority(0)
      .description("Integer region ID map (negative values are treated as background)");
  b.add_input<decl::Bool>("Diagonal"_ustr)
      .description("Connect diagonally touching pixels");
  b.add_output<decl::Float>("Area"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Number of pixels in the connected region");
  b.add_output<decl::Float>("Minimum"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Minimum Value inside each connected ID region");
  b.add_output<decl::Float>("Maximum"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Maximum Value inside each connected ID region");
}

static void register_points_from_blobs() {
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodePointsFromBlobs"_ustr);
  ntype.ui_name = "Points from Blobs";
  ntype.ui_description =
      "Generate one point at the centroid of each connected mask region";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = declare_points;
  ntype.get_compositor_operation = [](Context &context,
                                      const bNode &node) -> NodeOperation * {
    return new PointsFromBlobsOperation(context, node);
  };
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_points_from_blobs)

static void register_segment_by_connectivity() {
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeSegmentByConnectivity"_ustr);
  ntype.ui_name = "Segment by Connectivity";
  ntype.ui_description = "Label connected mask regions with integer IDs";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = declare_segment;
  ntype.get_compositor_operation = [](Context &context,
                                      const bNode &node) -> NodeOperation * {
    return new SegmentByConnectivityOperation(context, node);
  };
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_segment_by_connectivity)

static void register_statistics_by_id() {
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeStatisticsByID"_ustr);
  ntype.ui_name = "Statistics by ID";
  ntype.ui_description =
      "Measure area, minimum and maximum per connected ID region";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = declare_statistics;
  ntype.get_compositor_operation = [](Context &context,
                                      const bNode &node) -> NodeOperation * {
    return new StatisticsByIDOperation(context, node);
  };
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_statistics_by_id)

} // namespace blender::nodes::node_image_regions_cc
