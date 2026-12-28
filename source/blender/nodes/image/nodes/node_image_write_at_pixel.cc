/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Image Process: Write at Pixel — scatter Color onto compositing domain (no base Image).
 *
 * Atomic Operator (Menu on node body): Sum / Min / Max / Mean.
 * Unwritten pixels are zero. Out-of-bounds writes are ignored.
 * Pixel is Vector2 (PROP_PIXEL); never expand 1D scalars to (v,v).
 */

#include <mutex>
#include <string>

#include "BLI_array.hh"
#include "BLI_hash.hh"
#include "BLI_map.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_string_ref.hh"
#include "BLI_task.hh"

#include "BLT_translation.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "NOD_menu_value.hh"

#include "gpu_shader_create_info.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_write_at_pixel_cc {

enum class AtomicOperator : int8_t {
  Sum = 0,
  Min = 1,
  Max = 2,
  Mean = 3,
};

static const EnumPropertyItem atomic_operator_items[] = {
    {int(AtomicOperator::Sum), "SUM", 0, N_("Sum"), N_("Add conflicting writes")},
    {int(AtomicOperator::Min), "MIN", 0, N_("Min"), N_("Keep the per-channel minimum")},
    {int(AtomicOperator::Max), "MAX", 0, N_("Max"), N_("Keep the per-channel maximum")},
    {int(AtomicOperator::Mean), "MEAN", 0, N_("Mean"), N_("Average conflicting writes")},
    {},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_output<decl::Color>("Value"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Full-frame result; unwritten pixels are zero");

  b.add_input<decl::Menu>("Atomic Operator"_ustr)
      .default_value(AtomicOperator::Sum)
      .static_items(atomic_operator_items)
      .optional_label()
      .description("How multiple writes to the same pixel are combined");

  b.add_input<decl::Vector>("Pixel"_ustr)
      .default_value({0.0f, 0.0f})
      .dimensions(2)
      .subtype(PROP_PIXEL)
      .compositor_realization_mode(CompositorInputRealizationMode::None)
      .structure_type(StructureType::Dynamic)
      .description("Target pixel coordinates (X, Y); floor is used");

  b.add_input<decl::Color>("Value"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .compositor_realization_mode(CompositorInputRealizationMode::None)
      .structure_type(StructureType::Dynamic)
      .description("Color written at each Pixel");
}

using namespace blender::compositor;

static int2 pixel_coord_from_result(const Result &pixel, const int2 src_texel)
{
  switch (pixel.type()) {
    case ResultType::Float2: {
      const float2 v = pixel.load_pixel<float2, true>(src_texel);
      return int2(int(math::floor(v.x)), int(math::floor(v.y)));
    }
    case ResultType::Float3: {
      const float3 v = pixel.load_pixel<float3, true>(src_texel);
      return int2(int(math::floor(v.x)), int(math::floor(v.y)));
    }
    case ResultType::Float4: {
      const float4 v = pixel.load_pixel<float4, true>(src_texel);
      return int2(int(math::floor(v.x)), int(math::floor(v.y)));
    }
    case ResultType::Color: {
      const Color c = pixel.load_pixel<Color, true>(src_texel);
      return int2(int(math::floor(c.r)), int(math::floor(c.g)));
    }
    case ResultType::Int2: {
      return pixel.load_pixel<int2, true>(src_texel);
    }
    case ResultType::Float:
    case ResultType::Int:
      /* True 1D: identity, never (v,v). */
      return src_texel;
    default:
      return src_texel;
  }
}

static Color color_min(const Color &a, const Color &b)
{
  return Color(math::min(a.r, b.r), math::min(a.g, b.g), math::min(a.b, b.b), math::min(a.a, b.a));
}

static Color color_max(const Color &a, const Color &b)
{
  return Color(math::max(a.r, b.r), math::max(a.g, b.g), math::max(a.b, b.b), math::max(a.a, b.a));
}

static std::mutex &write_at_pixel_shader_mutex()
{
  static std::mutex mutex;
  return mutex;
}

static Map<uint64_t, gpu::Shader *> &write_at_pixel_shader_cache()
{
  static Map<uint64_t, gpu::Shader *> cache;
  return cache;
}

void free_session_caches()
{
  std::lock_guard lock(write_at_pixel_shader_mutex());
  for (gpu::Shader *shader : write_at_pixel_shader_cache().values()) {
    if (shader != nullptr) {
      GPU_shader_free(shader);
    }
  }
  write_at_pixel_shader_cache().clear();
}

/* pixel_mode: 0 = single float2 const, 1 = float texture, 2 = int2 texture, 3 = 1D identity.
 * value_mode: 0 = single color const, 1 = float/color texture, 2 = float1 texture, 3 = float2 texture, 4 = float3 texture. */
static gpu::Shader *get_scatter_shader(const int pixel_mode,
                                       const int value_mode,
                                       const AtomicOperator atomic)
{
  const std::string key_str = "wap_scatter:" + std::to_string(pixel_mode) + ":" +
                              std::to_string(value_mode) + ":" + std::to_string(int(atomic));
  const uint64_t key = get_default_hash(StringRef(key_str));
  std::lock_guard lock(write_at_pixel_shader_mutex());
  if (gpu::Shader **cached = write_at_pixel_shader_cache().lookup_ptr(key)) {
    return *cached;
  }

  const int stride = (atomic == AtomicOperator::Mean) ? 5 : 4;
  std::string src;
  if (ELEM(atomic, AtomicOperator::Min, AtomicOperator::Max)) {
    src += "uint wap_float_to_ordered(float f)\n{\n"
           "  uint u = floatBitsToUint(f == 0.0 ? 0.0 : f);\n"
           "  return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);\n"
           "}\n";
  }
  src += "void main()\n{\n"
         "  ivec2 src_texel = ivec2(gl_GlobalInvocationID.xy);\n"
         "  if (src_texel.x >= src_size.x || src_texel.y >= src_size.y) { return; }\n";
  if (pixel_mode == 0) {
    src += "  ivec2 dst = ivec2(floor(px_const.x), floor(px_const.y));\n";
  }
  else if (pixel_mode == 1) {
    src += "  vec2 pv = texelFetch(px_tx, src_texel, 0).xy;\n"
           "  ivec2 dst = ivec2(floor(pv.x), floor(pv.y));\n";
  }
  else if (pixel_mode == 2) {
    src += "  ivec2 dst = texelFetch(px_tx, src_texel, 0).xy;\n";
  }
  else {
    src += "  ivec2 dst = src_texel;\n";
  }
  src += "  if (any(lessThan(dst, ivec2(0))) || any(greaterThanEqual(dst, out_size))) { return; }\n";
  if (value_mode == 0) {
    src += "  vec4 c = val_const;\n";
  }
  else if (value_mode == 2) {
    src += "  float v = texelFetch(val_tx, src_texel, 0).x;\n"
           "  vec4 c = vec4(v, v, v, 1.0);\n";
  }
  else if (value_mode == 3) {
    src += "  vec2 v = texelFetch(val_tx, src_texel, 0).xy;\n"
           "  vec4 c = vec4(v.x, v.y, 0.0, 1.0);\n";
  }
  else if (value_mode == 4) {
    src += "  vec3 v = texelFetch(val_tx, src_texel, 0).xyz;\n"
           "  vec4 c = vec4(v, 1.0);\n";
  }
  else {
    src += "  vec4 c = texelFetch(val_tx, src_texel, 0);\n";
  }
  src += "  int base = (dst.y * out_size.x + dst.x) * " + std::to_string(stride) + ";\n";
  if (ELEM(atomic, AtomicOperator::Sum, AtomicOperator::Mean)) {
    src += "  for (int i = 0; i < 4; i++) {\n"
           "    float add_v = c[i];\n"
           "    if (add_v != 0.0) {\n"
           "      uint old_u = atomic_buf[base + i];\n"
           "      while (true) {\n"
           "        uint new_u = floatBitsToUint(uintBitsToFloat(old_u) + add_v);\n"
           "        uint prev = atomicCompSwap(atomic_buf[base + i], old_u, new_u);\n"
           "        if (prev == old_u) { break; }\n"
           "        old_u = prev;\n"
           "      }\n"
           "    }\n"
           "  }\n";
    if (atomic == AtomicOperator::Mean) {
      src += "  atomicAdd(atomic_buf[base + 4], 1u);\n";
    }
  }
  else if (atomic == AtomicOperator::Max) {
    src += "  for (int i = 0; i < 4; i++) {\n"
           "    atomicMax(atomic_buf[base + i], wap_float_to_ordered(c[i]));\n"
           "  }\n";
  }
  else {
    src += "  for (int i = 0; i < 4; i++) {\n"
           "    atomicMax(atomic_buf[base + i], ~wap_float_to_ordered(c[i]));\n"
           "  }\n";
  }
  src += "}\n";

  using namespace blender::gpu::shader;
  ShaderCreateInfo info("pyGPU_Shader");
  info.local_group_size(16, 16);
  info.push_constant(Type::int2_t, "src_size");
  info.push_constant(Type::int2_t, "out_size");
  int sampler_slot = 0;
  if (pixel_mode == 0) {
    info.push_constant(Type::float2_t, "px_const");
  }
  else if (pixel_mode == 1) {
    info.sampler(sampler_slot++, ImageType::Float2D, "px_tx");
  }
  else if (pixel_mode == 2) {
    info.sampler(sampler_slot++, ImageType::Int2D, "px_tx");
  }
  if (value_mode == 0) {
    info.push_constant(Type::float4_t, "val_const");
  }
  else {
    info.sampler(sampler_slot++, ImageType::Float2D, "val_tx");
  }
  info.storage_buf(0, Qualifier::read_write, "uint", "atomic_buf[]");
  info.compute_source_generated = src;

  gpu::Shader *shader = GPU_shader_create_from_info_python(
      reinterpret_cast<const GPUShaderCreateInfo *>(&info));
  write_at_pixel_shader_cache().add(key, shader);
  return shader;
}

static gpu::Shader *get_resolve_shader(const gpu::TextureFormat format,
                                       const AtomicOperator atomic)
{
  const std::string key_str = "wap_resolve:" + std::to_string(int(format)) + ":" +
                              std::to_string(int(atomic));
  const uint64_t key = get_default_hash(StringRef(key_str));
  std::lock_guard lock(write_at_pixel_shader_mutex());
  if (gpu::Shader **cached = write_at_pixel_shader_cache().lookup_ptr(key)) {
    return *cached;
  }

  const int stride = (atomic == AtomicOperator::Mean) ? 5 : 4;
  std::string src;
  if (ELEM(atomic, AtomicOperator::Min, AtomicOperator::Max)) {
    src += "float wap_ordered_to_float(uint o)\n{\n"
           "  uint u = (o & 0x80000000u) != 0u ? (o & 0x7FFFFFFFu) : ~o;\n"
           "  return uintBitsToFloat(u);\n"
           "}\n";
  }
  src += "void main()\n{\n"
         "  ivec2 texel = ivec2(gl_GlobalInvocationID.xy);\n"
         "  if (texel.x >= out_size.x || texel.y >= out_size.y) { return; }\n"
         "  int base = (texel.y * out_size.x + texel.x) * " +
         std::to_string(stride) + ";\n"
         "  vec4 val = vec4(0.0);\n"
         "  for (int i = 0; i < 4; i++) {\n"
         "    uint o = atomic_buf[base + i];\n";
  if (ELEM(atomic, AtomicOperator::Sum, AtomicOperator::Mean)) {
    src += "    val[i] = uintBitsToFloat(o);\n";
  }
  else if (atomic == AtomicOperator::Max) {
    src += "    val[i] = (o == 0u) ? 0.0 : wap_ordered_to_float(o);\n";
  }
  else {
    src += "    val[i] = (o == 0u) ? 0.0 : wap_ordered_to_float(~o);\n";
  }
  src += "  }\n";
  if (atomic == AtomicOperator::Mean) {
    src += "  uint n = atomic_buf[base + 4];\n"
           "  if (n > 1u) { val /= float(n); }\n";
  }
  src += "  imageStore(out_img, texel, val);\n"
         "}\n";

  using namespace blender::gpu::shader;
  ShaderCreateInfo info("pyGPU_Shader");
  info.local_group_size(16, 16);
  info.push_constant(Type::int2_t, "out_size");
  info.storage_buf(0, Qualifier::read, "uint", "atomic_buf[]");
  info.image(0, format, Qualifier::write, ImageReadWriteType::Float2D, "out_img");
  info.compute_source_generated = src;

  gpu::Shader *shader = GPU_shader_create_from_info_python(
      reinterpret_cast<const GPUShaderCreateInfo *>(&info));
  write_at_pixel_shader_cache().add(key, shader);
  return shader;
}

class WriteAtPixelOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    return this->context().get_compositing_domain();
  }

  bool execute_gpu(const AtomicOperator atomic)
  {
    const Result &pixel_in = this->get_input("Pixel"_ustr);
    const Result &value_in = this->get_input("Value"_ustr);
    Result &output = this->get_result("Value"_ustr);

    int pixel_mode = 0;
    float2 px_const(0.0f);
    if (ELEM(pixel_in.type(), ResultType::Float, ResultType::Int)) {
      pixel_mode = 3;
    }
    else if (pixel_in.is_single_value()) {
      pixel_mode = 0;
      switch (pixel_in.type()) {
        case ResultType::Float2:
          px_const = pixel_in.get_single_value_default<float2>();
          break;
        case ResultType::Float3: {
          const float3 v = pixel_in.get_single_value_default<float3>();
          px_const = float2(v.x, v.y);
          break;
        }
        case ResultType::Float4: {
          const float4 v = pixel_in.get_single_value_default<float4>();
          px_const = float2(v.x, v.y);
          break;
        }
        case ResultType::Color: {
          const Color c = pixel_in.get_single_value_default<Color>();
          px_const = float2(c.r, c.g);
          break;
        }
        case ResultType::Int2: {
          const int2 v = pixel_in.get_single_value_default<int2>();
          px_const = float2(float(v.x), float(v.y));
          break;
        }
        default:
          pixel_mode = 3;
          break;
      }
    }
    else if (pixel_in.type() == ResultType::Int2) {
      pixel_mode = 2;
    }
    else {
      pixel_mode = 1;
    }

    int value_mode = 0;
    float4 val_const(0.0f, 0.0f, 0.0f, 1.0f);
    if (value_in.is_single_value()) {
      value_mode = 0;
      switch (value_in.type()) {
        case ResultType::Color: {
          const Color c = value_in.get_single_value_default<Color>();
          val_const = float4(c.r, c.g, c.b, c.a);
          break;
        }
        case ResultType::Float4:
          val_const = value_in.get_single_value_default<float4>();
          break;
        case ResultType::Float3: {
          const float3 v = value_in.get_single_value_default<float3>();
          val_const = float4(v.x, v.y, v.z, 1.0f);
          break;
        }
        case ResultType::Float2: {
          const float2 v = value_in.get_single_value_default<float2>();
          val_const = float4(v.x, v.y, 0.0f, 1.0f);
          break;
        }
        case ResultType::Float: {
          const float v = value_in.get_single_value_default<float>();
          val_const = float4(v, v, v, 1.0f);
          break;
        }
        default:
          return false;
      }
    }
    else {
      switch (value_in.type()) {
        case ResultType::Color:
        case ResultType::Float4:
          value_mode = 1;
          break;
        case ResultType::Float:
          value_mode = 2;
          break;
        case ResultType::Float2:
          value_mode = 3;
          break;
        case ResultType::Float3:
          value_mode = 4;
          break;
        default:
          return false;
      }
    }

    const Domain out_domain = this->compute_domain();
    const int2 out_size = out_domain.data_size;
    output.allocate_texture(out_domain);

    const gpu::TextureFormat out_fmt = Result::gpu_texture_format(output.type(),
                                                                  output.precision());
    gpu::Shader *scatter_shader = get_scatter_shader(pixel_mode, value_mode, atomic);
    gpu::Shader *resolve_shader = get_resolve_shader(out_fmt, atomic);
    if (!scatter_shader || !resolve_shader) {
      output.reset();
      return false;
    }

    int2 src_size(1, 1);
    if (pixel_in.is_single_value() && value_in.is_single_value()) {
      src_size = int2(1, 1);
    }
    else if (!pixel_in.is_single_value()) {
      src_size = pixel_in.domain().data_size;
    }
    else {
      src_size = value_in.domain().data_size;
    }

    const int stride = (atomic == AtomicOperator::Mean) ? 5 : 4;
    const size_t bytes = size_t(out_size.x) * size_t(out_size.y) * size_t(stride) *
                         sizeof(uint32_t);
    gpu::StorageBuf *ssbo = GPU_storagebuf_create_ex(
        bytes, nullptr, GPU_USAGE_DEVICE_ONLY, "write_at_pixel_atomic");
    GPU_storagebuf_clear_to_zero(ssbo);
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

    GPU_shader_bind(scatter_shader);
    GPU_shader_uniform_2iv(scatter_shader, "src_size", src_size);
    GPU_shader_uniform_2iv(scatter_shader, "out_size", out_size);
    if (pixel_mode == 0) {
      GPU_shader_uniform_2fv(scatter_shader, "px_const", px_const);
    }
    else if (ELEM(pixel_mode, 1, 2)) {
      pixel_in.bind_as_texture(scatter_shader, "px_tx");
    }
    if (value_mode == 0) {
      GPU_shader_uniform_4fv(scatter_shader, "val_const", val_const);
    }
    else {
      value_in.bind_as_texture(scatter_shader, "val_tx");
    }
    GPU_storagebuf_bind(ssbo, 0);
    compute_dispatch_threads_at_least(scatter_shader, src_size);

    GPU_storagebuf_unbind(ssbo);
    if (ELEM(pixel_mode, 1, 2)) {
      pixel_in.unbind_as_texture();
    }
    if (value_mode != 0) {
      value_in.unbind_as_texture();
    }
    GPU_shader_unbind();

    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

    GPU_shader_bind(resolve_shader);
    GPU_shader_uniform_2iv(resolve_shader, "out_size", out_size);
    GPU_storagebuf_bind(ssbo, 0);
    output.bind_as_image(resolve_shader, "out_img");
    compute_dispatch_threads_at_least(resolve_shader, out_size);
    output.unbind_as_image();
    GPU_storagebuf_unbind(ssbo);
    GPU_shader_unbind();

    GPU_storagebuf_free(ssbo);
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    return true;
  }

  void execute() override
  {
    const Result &pixel_in = this->get_input("Pixel"_ustr);
    const Result &value_in = this->get_input("Value"_ustr);
    Result &output = this->get_result("Value"_ustr);

    const AtomicOperator atomic = AtomicOperator(
        this->get_input("Atomic Operator"_ustr).get_single_value_default<MenuValue>().value);

    if (this->context().use_gpu() && this->execute_gpu(atomic)) {
      return;
    }

    Result pixel_cpu_storage = this->context().create_result(ResultType::Float2);
    Result value_cpu_storage = this->context().create_result(ResultType::Color);
    const Result *pixel = &pixel_in;
    const Result *value = &value_in;

    if (this->context().use_gpu()) {
      if (!pixel_in.is_single_value()) {
        pixel_cpu_storage = pixel_in.download_to_cpu();
        pixel = &pixel_cpu_storage;
      }
      if (!value_in.is_single_value()) {
        value_cpu_storage = value_in.download_to_cpu();
        value = &value_cpu_storage;
      }
    }

    const Domain out_domain = this->compute_domain();
    const int2 out_size = out_domain.data_size;
    const int64_t pixel_count = int64_t(out_size.x) * int64_t(out_size.y);

    Result output_cpu = this->context().create_result(ResultType::Color);
    output_cpu.allocate_texture(out_domain, false, ResultStorageType::CPUImage);

    parallel_for(out_size, [&](const int2 texel) {
      output_cpu.store_pixel(texel, Color(0.0f, 0.0f, 0.0f, 0.0f));
    });

    Array<int> write_count(pixel_count, 0);

    auto apply_write = [&](const int2 p, const Color &c) {
      if (p.x < 0 || p.y < 0 || p.x >= out_size.x || p.y >= out_size.y) {
        return;
      }
      const int64_t idx = int64_t(p.y) * int64_t(out_size.x) + int64_t(p.x);
      Color existing = output_cpu.load_pixel<Color>(p);
      switch (atomic) {
        case AtomicOperator::Sum:
          output_cpu.store_pixel(p,
                                 Color(existing.r + c.r,
                                       existing.g + c.g,
                                       existing.b + c.b,
                                       existing.a + c.a));
          write_count[idx] += 1;
          break;
        case AtomicOperator::Min:
          if (write_count[idx] == 0) {
            output_cpu.store_pixel(p, c);
          }
          else {
            output_cpu.store_pixel(p, color_min(existing, c));
          }
          write_count[idx] += 1;
          break;
        case AtomicOperator::Max:
          if (write_count[idx] == 0) {
            output_cpu.store_pixel(p, c);
          }
          else {
            output_cpu.store_pixel(p, color_max(existing, c));
          }
          write_count[idx] += 1;
          break;
        case AtomicOperator::Mean:
          output_cpu.store_pixel(p,
                                 Color(existing.r + c.r,
                                       existing.g + c.g,
                                       existing.b + c.b,
                                       existing.a + c.a));
          write_count[idx] += 1;
          break;
      }
    };

    if (pixel->is_single_value() && value->is_single_value()) {
      apply_write(pixel_coord_from_result(*pixel, int2(0)),
                  value->load_pixel<Color, true>(int2(0)));
    }
    else {
      Domain src_domain = out_domain;
      if (!pixel->is_single_value()) {
        src_domain = pixel->domain();
      }
      else if (!value->is_single_value()) {
        src_domain = value->domain();
      }
      /* Serial scatter for correct atomics (MVP). */
      const int2 src_size = src_domain.data_size;
      for (int y = 0; y < src_size.y; y++) {
        for (int x = 0; x < src_size.x; x++) {
          const int2 src(x, y);
          apply_write(pixel_coord_from_result(*pixel, src),
                      value->load_pixel<Color, true>(src));
        }
      }
    }

    if (atomic == AtomicOperator::Mean) {
      parallel_for(out_size, [&](const int2 texel) {
        const int64_t idx = int64_t(texel.y) * int64_t(out_size.x) + int64_t(texel.x);
        const int n = write_count[idx];
        if (n > 1) {
          Color c = output_cpu.load_pixel<Color>(texel);
          const float inv = 1.0f / float(n);
          output_cpu.store_pixel(texel, Color(c.r * inv, c.g * inv, c.b * inv, c.a * inv));
        }
      });
    }

    if (this->context().use_gpu()) {
      Result output_gpu = output_cpu.upload_to_gpu(true);
      output.share_data(output_gpu);
      output_gpu.reset();
    }
    else {
      output.share_data(output_cpu);
    }
    output_cpu.reset();

    if (this->context().use_gpu()) {
      if (!pixel_in.is_single_value()) {
        pixel_cpu_storage.reset();
      }
      if (!value_in.is_single_value()) {
        value_cpu_storage.reset();
      }
    }
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new WriteAtPixelOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeWriteAtPixel"_ustr, IMG_NODE_WRITE_AT_PIXEL);
  ntype.ui_name = "Write at Pixel";
  ntype.ui_description =
      "Scatter-write colors at pixel coordinates into a zero-initialized image";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_write_at_pixel_cc
