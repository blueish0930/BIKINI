/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * GPU Texture Editor FFT.
 *
 * One complex field packed in Color RG: R = real, G = imaginary, B = 0.
 * 2D DFT is separable: 1D FFT of every row, then 1D FFT of every column.
 * GPU dimensions with factors 2, 3 and 5, up to 4096 per axis, use shared-memory shaders.
 * Other domains, CPU contexts, and shader failures retain the FFTW path.
 *
 * Forward divides by width×height so Inverse (two 1D IFFTs, unnormalized)
 * reconstructs RG. Center Spectrum fftshifts the complex field.
 */

#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#include "BLI_map.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_memory_utils.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#if defined(WITH_FFTW3)
#  include <fftw3.h>
#endif

#include "BLT_translation.hh"

#include "COM_node_operation.hh"
#include "COM_realize_on_domain_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "GPU_capabilities.hh"
#include "GPU_compute.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"

#include "NOD_image.hh"

#include "gpu_shader_create_info.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_fft_cc {

enum class FFTDirection : int {
  Forward = 0,
  Inverse = 1,
};

static const EnumPropertyItem direction_items[] = {
    {int(FFTDirection::Forward),
     "FORWARD",
     0,
     N_("Forward"),
     N_("Spatial RG (real, imag) to frequency RG")},
    {int(FFTDirection::Inverse),
     "INVERSE",
     0,
     N_("Inverse"),
     N_("Frequency RG back to spatial RG")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Complex image: R = real, G = imaginary");
  b.add_output<decl::Color>("Image"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .description("Complex image: R = real, G = imaginary");

  b.add_input<decl::Menu>("Direction"_ustr)
      .default_value(FFTDirection::Forward)
      .static_items(direction_items)
      .optional_label()
      .description("Forward (analysis) or Inverse (synthesis)");
  b.add_input<decl::Bool>("Center Spectrum"_ustr)
      .default_value(true)
      .description("Place DC at the center (fftshift). Use the same setting on Inverse");
}

using namespace blender::compositor;

/* One workgroup transforms a complete row in shared memory, then transposes its
 * output. Two dispatches therefore implement a 2D FFT without a CPU transfer or
 * global-memory butterfly passes. 4096 complex floats use 32 KiB of workgroup
 * shared memory. */
static constexpr int fft_gpu_max_size = 4096;
static constexpr int fft_gpu_group_size = 256;

static std::mutex &shader_cache_mutex()
{
  static std::mutex mutex;
  return mutex;
}

static Map<int, gpu::Shader *> &shader_cache()
{
  static Map<int, gpu::Shader *> cache;
  return cache;
}

struct CachedSpectrum {
  gpu::Texture *texture = nullptr;
  gpu::StorageBuf *fingerprint = nullptr;
  gpu::StorageBuf *state = nullptr;
  gpu::StorageBuf *rows = nullptr;
  gpu::StorageBuf *columns = nullptr;
  int2 size = int2(0);
  bool center = false;
  uint32_t debug_count = 0;
};

static Map<const bNode *, CachedSpectrum> &spectrum_cache()
{
  static Map<const bNode *, CachedSpectrum> cache;
  return cache;
}

static void free_spectrum(CachedSpectrum &entry)
{
  if (entry.texture) { GPU_texture_free(entry.texture); }
  if (entry.fingerprint) { GPU_storagebuf_free(entry.fingerprint); }
  if (entry.state) { GPU_storagebuf_free(entry.state); }
  if (entry.rows) { GPU_storagebuf_free(entry.rows); }
  if (entry.columns) { GPU_storagebuf_free(entry.columns); }
  entry = {};
}

void free_session_caches()
{
  std::lock_guard lock(shader_cache_mutex());
  for (gpu::Shader *shader : shader_cache().values()) {
    if (shader) {
      GPU_shader_free(shader);
    }
  }
  shader_cache().clear();
  for (CachedSpectrum &entry : spectrum_cache().values()) { free_spectrum(entry); }
  spectrum_cache().clear();
}

static gpu::Shader *spectrum_cache_shader(const bool compare)
{
  std::lock_guard lock(shader_cache_mutex());
  const int key = compare ? -4 : -3;
  if (gpu::Shader **shader = shader_cache().lookup_ptr(key)) { return *shader; }
  using namespace gpu::shader;
  ShaderCreateInfo info("pyGPU_Shader");
  info.local_group_size(compare ? 1 : 16, compare ? 1 : 16);
  info.storage_buf(0, Qualifier::read_write, "uint", "fingerprint[]");
  info.push_constant(Type::int2_t, "fft_size");
  if (compare) {
    info.storage_buf(1, Qualifier::read_write, "uint", "cache_state[]");
    info.storage_buf(2, Qualifier::read_write, "uint", "row_command[]");
    info.storage_buf(3, Qualifier::read_write, "uint", "column_command[]");
    info.compute_source_generated = R"GLSL(
void main()
{
  bool changed = cache_state[2]==0u || cache_state[0]!=fingerprint[0] || cache_state[1]!=fingerprint[1];
  row_command[0]=changed ? uint(fft_size.y) : 0u;
  row_command[1]=1u; row_command[2]=1u;
  column_command[0]=changed ? uint(fft_size.x) : 0u;
  column_command[1]=1u; column_command[2]=1u;
  cache_state[0]=fingerprint[0]; cache_state[1]=fingerprint[1]; cache_state[2]=1u;
  if (changed) { cache_state[3]+=1u; }
}
)GLSL";
  }
  else {
    info.sampler(0, ImageType::Float2D, "input_tx");
    info.shared_variable(Type::uint2_t, "hash_values[256]");
    info.compute_source_generated = R"GLSL(
#ifdef CREATE_INFO_RES_SHARED_VARS_pyGPU_Shader
CREATE_INFO_RES_SHARED_VARS_pyGPU_Shader
#endif
#define hashes shared_variable_get(pyGPU_Shader, hash_values)
uint mix_bits(uint v)
{
  v^=v>>16u; v*=0x7feb352du; v^=v>>15u; v*=0x846ca68bu; return v^(v>>16u);
}
void main()
{
  ivec2 p=ivec2(gl_GlobalInvocationID.xy);
  uint lane=gl_LocalInvocationID.y*16u+gl_LocalInvocationID.x;
  uvec2 h=uvec2(0);
  if (all(lessThan(p,fft_size))) {
    uvec2 bits=floatBitsToUint(texelFetch(input_tx,p,0).rg);
    uint index=uint(p.y*fft_size.x+p.x);
    h=uvec2(mix_bits(bits.x^mix_bits(bits.y+index*0x9e3779b9u)),
            mix_bits(bits.y^mix_bits(bits.x+index*0x85ebca6bu+0x27d4eb2fu)));
  }
  hashes[lane]=h;
  barrier();
  for (uint step=128u;step>0u;step>>=1u) {
    if (lane<step) { hashes[lane]^=hashes[lane+step]; }
    barrier();
  }
  if (lane==0u) {
    atomicXor(fingerprint[0],hashes[0].x);
    atomicXor(fingerprint[1],hashes[0].y);
  }
}
)GLSL";
  }
  gpu::Shader *shader = GPU_shader_create_from_info_python(
      reinterpret_cast<const GPUShaderCreateInfo *>(&info));
  shader_cache().add(key, shader);
  return shader;
}

static CachedSpectrum *prepare_spectrum_cache(const bNode &node,
                                               const Result &input,
                                               const int2 size,
                                               const bool center)
{
  gpu::Shader *hash = spectrum_cache_shader(false);
  gpu::Shader *compare = spectrum_cache_shader(true);
  if (!hash || !compare) { return nullptr; }
  auto &cache = spectrum_cache();
  int64_t bytes = 0;
  for (const CachedSpectrum &entry : cache.values()) { bytes += int64_t(entry.size.x)*entry.size.y*16; }
  const CachedSpectrum *previous = cache.lookup_ptr(&node);
  const int64_t old_bytes = previous ? int64_t(previous->size.x)*previous->size.y*16 : 0;
  const int64_t new_bytes = int64_t(size.x)*size.y*16;
  if ((!previous && cache.size()>=16) || bytes-old_bytes+new_bytes>256*1024*1024) {
    for (CachedSpectrum &entry : cache.values()) { free_spectrum(entry); }
    cache.clear();
  }
  CachedSpectrum &entry = cache.lookup_or_add_default(&node);
  if (entry.texture && (entry.size!=size || entry.center!=center)) { free_spectrum(entry); }
  if (!entry.texture) {
    entry.size=size; entry.center=center;
    entry.texture=GPU_texture_create_2d("GTE cached FFT spectrum",size.x,size.y,1,
        gpu::TextureFormat::SFLOAT_32_32_32_32,GPU_TEXTURE_USAGE_GENERAL,nullptr);
    const uint32_t zero[4]={0,0,0,0};
    entry.fingerprint=GPU_storagebuf_create_ex(sizeof(zero),zero,GPU_USAGE_DYNAMIC,"FFT fingerprint");
    entry.state=GPU_storagebuf_create_ex(sizeof(zero),zero,GPU_USAGE_DYNAMIC,"FFT cache state");
    entry.rows=GPU_storagebuf_create_ex(sizeof(zero),zero,GPU_USAGE_DYNAMIC,"FFT row command");
    entry.columns=GPU_storagebuf_create_ex(sizeof(zero),zero,GPU_USAGE_DYNAMIC,"FFT column command");
  }
  GPU_storagebuf_clear_to_zero(entry.fingerprint);
  GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
  GPU_shader_bind(hash);
  GPU_shader_uniform_2iv(hash,"fft_size",size);
  input.bind_as_texture(hash,"input_tx");
  GPU_storagebuf_bind(entry.fingerprint,0);
  compute_dispatch_threads_at_least(hash,size);
  GPU_storagebuf_unbind(entry.fingerprint);
  input.unbind_as_texture();
  GPU_shader_unbind();
  GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
  GPU_shader_bind(compare);
  GPU_shader_uniform_2iv(compare,"fft_size",size);
  GPU_storagebuf_bind(entry.fingerprint,0); GPU_storagebuf_bind(entry.state,1);
  GPU_storagebuf_bind(entry.rows,2); GPU_storagebuf_bind(entry.columns,3);
  GPU_compute_dispatch(compare,1,1,1);
  GPU_storagebuf_unbind(entry.fingerprint); GPU_storagebuf_unbind(entry.state);
  GPU_storagebuf_unbind(entry.rows); GPU_storagebuf_unbind(entry.columns);
  GPU_shader_unbind();
  GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE | GPU_BARRIER_COMMAND);
  return &entry;
}

static bool fft_length_supported(const int length)
{
  if (length < 1 || length > fft_gpu_max_size) {
    return false;
  }
  int remaining = length;
  for (const int radix : {5, 3, 2}) {
    while (remaining % radix == 0) {
      remaining /= radix;
    }
  }
  return remaining == 1;
}

static std::string mixed_radix_shader_source(const int size)
{
  /* Larger radices first: their first stage has no non-trivial twiddles. */
  Vector<int, 12> radices;
  int remaining = size;
  for (const int radix : {5, 3, 2}) {
    while (remaining % radix == 0) {
      radices.append(radix);
      remaining /= radix;
    }
  }
  BLI_assert(remaining == 1);

  std::string source = "#define FFT_STAGES " + std::to_string(radices.size()) + "\n";
  source += R"GLSL(
#ifdef CREATE_INFO_RES_SHARED_VARS_pyGPU_Shader
CREATE_INFO_RES_SHARED_VARS_pyGPU_Shader
#endif
#define fft_data_values shared_variable_get(pyGPU_Shader, fft_data)
int fft_radix(int stage)
{
  switch (stage) {
)GLSL";
  for (const int stage : radices.index_range()) {
    source += "    case " + std::to_string(stage) + ": return " + std::to_string(radices[stage]) +
              ";\n";
  }
  source += R"GLSL(
    default: return 2;
  }
}

vec2 complex_multiply(vec2 a, vec2 b)
{
  return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

vec2 rotate_quarter_turn(vec2 a)
{
  return vec2(-a.y, a.x);
}

void main()
{
  int lane = int(gl_LocalInvocationID.x);
  int row = int(gl_WorkGroupID.x);
  for (int i = lane; i < FFT_SIZE; i += 256) {
    /* Reverse the mixed-radix digits, using the same radix order as the butterfly stages. */
    int index = i;
    int remaining = FFT_SIZE;
    int stride = 1;
    int reversed = 0;
    for (int stage = 0; stage < FFT_STAGES; ++stage) {
      int radix = fft_radix(stage);
      remaining /= radix;
      reversed += (index / remaining) * stride;
      index %= remaining;
      stride *= radix;
    }
    ivec2 p = (ivec2(i, row) + input_shift) % ivec2(FFT_SIZE, row_count);
    if (single_value != 0) {
      p = ivec2(0);
    }
    fft_data_values[reversed] = texelFetch(input_tx, p, 0).rg;
  }
  barrier();

  int stride = 1;
  for (int stage = 0; stage < FFT_STAGES; ++stage) {
    int radix = fft_radix(stage);
    int span = stride * radix;
    for (int j = lane; j < FFT_SIZE / radix; j += 256) {
      int k = j % stride;
      int base = (j / stride) * span + k;
      float angle = fft_sign * 6.283185307179586 * float(k) / float(span);
      vec2 w = vec2(cos(angle), sin(angle));
      vec2 a0 = fft_data_values[base];
      vec2 a1 = complex_multiply(fft_data_values[base + stride], w);
      if (radix == 2) {
        fft_data_values[base] = a0 + a1;
        fft_data_values[base + stride] = a0 - a1;
      }
      else {
        vec2 w2 = complex_multiply(w, w);
        vec2 a2 = complex_multiply(fft_data_values[base + 2 * stride], w2);
        if (radix == 3) {
          vec2 sum = a1 + a2;
          vec2 center = a0 - 0.5 * sum;
          vec2 delta = (fft_sign * 0.866025403784439) * rotate_quarter_turn(a1 - a2);
          fft_data_values[base] = a0 + sum;
          fft_data_values[base + stride] = center + delta;
          fft_data_values[base + 2 * stride] = center - delta;
        }
        else {
          vec2 a3 = complex_multiply(fft_data_values[base + 3 * stride], complex_multiply(w2, w));
          vec2 a4 = complex_multiply(fft_data_values[base + 4 * stride], complex_multiply(w2, w2));
          vec2 sum14 = a1 + a4;
          vec2 sum23 = a2 + a3;
          vec2 delta14 = a1 - a4;
          vec2 delta23 = a2 - a3;
          vec2 c1 = a0 + 0.309016994374947 * sum14 - 0.809016994374947 * sum23;
          vec2 c2 = a0 - 0.809016994374947 * sum14 + 0.309016994374947 * sum23;
          vec2 d1 = fft_sign * rotate_quarter_turn(0.951056516295154 * delta14 +
                                                      0.587785252292473 * delta23);
          vec2 d2 = fft_sign * rotate_quarter_turn(0.587785252292473 * delta14 -
                                                      0.951056516295154 * delta23);
          fft_data_values[base] = a0 + sum14 + sum23;
          fft_data_values[base + stride] = c1 + d1;
          fft_data_values[base + 2 * stride] = c2 + d2;
          fft_data_values[base + 3 * stride] = c2 - d2;
          fft_data_values[base + 4 * stride] = c1 - d1;
        }
      }
    }
    barrier();
    stride = span;
  }

  for (int i = lane; i < FFT_SIZE; i += 256) {
    ivec2 dst = (ivec2(row, i) + output_shift) % ivec2(row_count, FFT_SIZE);
    imageStore(output_img, dst, vec4(fft_data_values[i] * fft_scale, 0.0, 1.0));
  }
}
)GLSL";
  return source;
}

static gpu::Shader *fft_shader_ensure(const int size)
{
  std::lock_guard lock(shader_cache_mutex());
  if (gpu::Shader **cached = shader_cache().lookup_ptr(size)) {
    return *cached;
  }

  using namespace gpu::shader;
  ShaderCreateInfo info("pyGPU_Shader");
  info.local_group_size(fft_gpu_group_size);
  info.sampler(0, ImageType::Float2D, "input_tx");
  info.image(0, gpu::TextureFormat::SFLOAT_32_32_32_32, Qualifier::write,
             ImageReadWriteType::Float2D, "output_img");
  info.push_constant(Type::int2_t, "input_shift");
  info.push_constant(Type::int2_t, "output_shift");
  info.push_constant(Type::int_t, "row_count");
  info.push_constant(Type::int_t, "single_value");
  info.push_constant(Type::float_t, "fft_sign");
  info.push_constant(Type::float_t, "fft_scale");
  int log_size = 0;
  for (int n = size; n > 1; n >>= 1) {
    log_size++;
  }
  const std::string size_define = std::to_string(size);
  const std::string bits_define = std::to_string(log_size);
  info.define("FFT_SIZE", size_define);
  info.define("FFT_BITS", bits_define);
  info.shared_variable(Type::float2_t, "fft_data[FFT_SIZE]");
  info.compute_source_generated = R"GLSL(
#ifdef CREATE_INFO_RES_SHARED_VARS_pyGPU_Shader
CREATE_INFO_RES_SHARED_VARS_pyGPU_Shader
#endif
#define fft_data_values shared_variable_get(pyGPU_Shader, fft_data)
void main()
{
  int lane = int(gl_LocalInvocationID.x);
  int row = int(gl_WorkGroupID.x);
  for (int i = lane; i < FFT_SIZE; i += 256) {
    int reversed = 0;
#if FFT_BITS > 0
    reversed = int(bitfieldReverse(uint(i)) >> uint(32 - FFT_BITS));
#endif
    ivec2 p = (ivec2(i, row) + input_shift) % ivec2(FFT_SIZE, row_count);
    if (single_value != 0) {
      p = ivec2(0);
    }
    fft_data_values[reversed] = texelFetch(input_tx, p, 0).rg;
  }
  barrier();
  for (int span = 2; span <= FFT_SIZE; span *= 2) {
    int half_span = span / 2;
    for (int j = lane; j < FFT_SIZE / 2; j += 256) {
      int k = j % half_span;
      int a = (j / half_span) * span + k;
      int b = a + half_span;
      float angle = fft_sign * 6.283185307179586 * float(k) / float(span);
      vec2 w = vec2(cos(angle), sin(angle));
      vec2 u = fft_data_values[a];
      vec2 v = fft_data_values[b];
      vec2 t = vec2(w.x*v.x-w.y*v.y, w.x*v.y+w.y*v.x);
      fft_data_values[a] = u + t;
      fft_data_values[b] = u - t;
    }
    barrier();
  }
  for (int i = lane; i < FFT_SIZE; i += 256) {
    ivec2 dst = (ivec2(row, i) + output_shift) % ivec2(row_count, FFT_SIZE);
    imageStore(output_img, dst, vec4(fft_data_values[i] * fft_scale, 0.0, 1.0));
  }
}
)GLSL";
  if ((size & (size - 1)) != 0) {
    info.compute_source_generated = mixed_radix_shader_source(size);
  }
  gpu::Shader *shader =
      GPU_shader_create_from_info_python(reinterpret_cast<const GPUShaderCreateInfo *>(&info));
  shader_cache().add(size, shader);
  return shader;
}

static bool gpu_size_supported(const int2 size)
{
  return fft_length_supported(size.x) && fft_length_supported(size.y) &&
         GPU_max_work_group_size(0) >= fft_gpu_group_size &&
         GPU_max_work_group_count(0) >= math::max(size.x, size.y);
}

static Color load_color(const Result &result, const int2 texel)
{
  if (!result.is_allocated()) {
    return Color(0.0f, 0.0f, 0.0f, 1.0f);
  }
  if (result.is_single_value()) {
    switch (result.type()) {
      case ResultType::Color:
        return result.get_single_value<Color>();
      case ResultType::Float2: {
        const float2 v = result.get_single_value<float2>();
        return Color(v.x, v.y, 0.0f, 1.0f);
      }
      case ResultType::Float3: {
        const float3 v = result.get_single_value<float3>();
        return Color(v.x, v.y, v.z, 1.0f);
      }
      case ResultType::Float: {
        const float v = result.get_single_value<float>();
        return Color(v, 0.0f, 0.0f, 1.0f);
      }
      default:
        return Color(0.0f, 0.0f, 0.0f, 1.0f);
    }
  }
  switch (result.type()) {
    case ResultType::Color:
      return result.load_pixel_zero<Color>(texel);
    case ResultType::Float2: {
      const float2 v = result.load_pixel_zero<float2>(texel);
      return Color(v.x, v.y, 0.0f, 1.0f);
    }
    case ResultType::Float3: {
      const float3 v = result.load_pixel_zero<float3>(texel);
      return Color(v.x, v.y, v.z, 1.0f);
    }
    case ResultType::Float: {
      const float v = result.load_pixel_zero<float>(texel);
      return Color(v, 0.0f, 0.0f, 1.0f);
    }
    default:
      return Color(0.0f, 0.0f, 0.0f, 1.0f);
  }
}

static const Result *ensure_cpu(Context &context, const Result &input, Result &storage)
{
  if (context.use_gpu() && input.is_allocated() && !input.is_single_value() &&
      input.is_stored_on_gpu())
  {
    storage = input.download_to_cpu();
    return &storage;
  }
  return &input;
}

static void share_cpu_to_output(Context &context, Result &output, Result &cpu)
{
  if (context.use_gpu()) {
    Result gpu = cpu.upload_to_gpu(true);
    output.share_data(gpu);
    gpu.release();
  }
  else {
    output.share_data(cpu);
  }
  cpu.release();
}

class FFTOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &input = this->get_input("Image");
    if (!input.is_single_value() && input.is_allocated()) {
      return input.domain();
    }
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    Result &input = this->get_input("Image");
    Result &output = this->get_result("Image");
    if (!output.should_compute()) {
      return;
    }

    const bool inverse =
        FFTDirection(this->get_input("Direction").get_single_value_default<MenuValue>().value) ==
        FFTDirection::Inverse;
    const bool center = this->get_input("Center Spectrum").get_single_value_default<bool>();

    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    if (size.x < 1 || size.y < 1) {
      output.allocate_invalid();
      return;
    }

    /* Diagnostic override allows a like-for-like FFTW comparison in the same binary. */
    const char *backend = std::getenv("BLENDER_GTE_FFT_BACKEND");
    const bool force_cpu = backend && std::strcmp(backend, "CPU") == 0;
    if (!force_cpu && this->context().use_gpu() && gpu_size_supported(size) &&
        this->execute_gpu(input, domain, inverse, center))
    {
      if (std::getenv("BLENDER_GTE_FFT_TRACE")) {
        std::fprintf(stderr, "GTE_FFT_GPU %d %d\n", size.x, size.y);
      }
      return;
    }

    Result input_cpu_storage = this->context().create_result(input.type());
    const Result *input_cpu = ensure_cpu(this->context(), input, input_cpu_storage);

#if defined(WITH_FFTW3)
    if (std::getenv("BLENDER_GTE_FFT_TRACE")) {
      std::fprintf(stderr, "GTE_FFT_FFTW %d %d\n", size.x, size.y);
    }
    this->execute_fftw(*input_cpu, domain, inverse, center);
#else
    UNUSED_VARS(inverse, center);
    this->add_warning(NodeWarningType::Error,
                      TIP_("This Blender build was compiled without FFTW; FFT is unavailable"));
    output.allocate_invalid();
#endif

    if (input_cpu_storage.is_allocated()) {
      input_cpu_storage.release();
    }
  }

  bool execute_gpu(const Result &input, const Domain &domain, const bool inverse, const bool center)
  {
    const int2 size = domain.data_size;
    gpu::Shader *rows = fft_shader_ensure(size.x);
    gpu::Shader *columns = fft_shader_ensure(size.y);
    if (!rows || !columns) {
      this->add_warning(NodeWarningType::Warning,
                        TIP_("GPU FFT shader unavailable; using CPU FFTW"));
      return false;
    }

    Result upload = this->context().create_result(input.type(), ResultPrecision::Full);
    const Result *gpu_input = &input;
    if (!input.is_single_value() && !input.is_stored_on_gpu()) {
      upload = input.upload_to_gpu(true);
      gpu_input = &upload;
    }
    Result transposed = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    Domain transposed_domain(int2(size.y, size.x));
    transposed.allocate_texture(transposed_domain);
    Result &output = this->get_result("Image");
    output.allocate_texture(domain);
    CachedSpectrum *cached = nullptr;
    /* Small forward spectra are cheap to keep resident. Avoid adding fingerprint and copy
     * passes to the large image transforms that dominate FFT convolution. */
    if (!inverse && !gpu_input->is_single_value() && size.x <= 1024 && size.y <= 1024) {
      cached = prepare_spectrum_cache(this->node(), *gpu_input, size, center);
    }

    auto dispatch = [&](gpu::Shader *shader, const Result &source, Result &destination,
                        const int length, const int row_count, const int2 input_shift,
                        const int2 output_shift, gpu::StorageBuf *indirect,
                        gpu::Texture *persistent_output) {
      GPU_shader_bind(shader);
      GPU_shader_uniform_2iv(shader, "input_shift", input_shift);
      GPU_shader_uniform_2iv(shader, "output_shift", output_shift);
      GPU_shader_uniform_1i(shader, "row_count", row_count);
      GPU_shader_uniform_1i(shader, "single_value", source.is_single_value());
      GPU_shader_uniform_1f(shader, "fft_sign", inverse ? 1.0f : -1.0f);
      GPU_shader_uniform_1f(shader, "fft_scale", inverse ? 1.0f : 1.0f / float(length));
      gpu::Texture *single_texture = source.bind_as_texture_or_single_value(shader, "input_tx");
      gpu::Texture *target = persistent_output ? persistent_output : destination.gpu_texture();
      GPU_texture_image_bind(target,GPU_shader_get_sampler_binding(shader,"output_img"));
      if (indirect) { GPU_compute_dispatch_indirect(shader,indirect); }
      else { GPU_compute_dispatch(shader, row_count, 1, 1); }
      GPU_texture_image_unbind(target);
      source.unbind_as_texture_or_single_value(single_texture);
      GPU_shader_unbind();
      GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    };
    dispatch(rows, *gpu_input, transposed, size.x, size.y, inverse && center ? size / 2 : int2(0),
             int2(0),cached ? cached->rows : nullptr,nullptr);
    dispatch(columns, transposed, output, size.y, size.x, int2(0),
             !inverse && center ? size / 2 : int2(0),cached ? cached->columns : nullptr,
             cached ? cached->texture : nullptr);
    if (cached) {
      GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);
      GPU_texture_copy(output.gpu_texture(),cached->texture);
      if (std::getenv("BLENDER_GTE_FFT_TRACE")) {
        uint32_t state[4];
        GPU_memory_barrier(GPU_BARRIER_BUFFER_UPDATE);
        GPU_storagebuf_read(cached->state,state);
        std::fprintf(stderr,"GTE_FFT_CACHE %s %d %d\n",
                     state[3]==cached->debug_count ? "HIT" : "MISS",size.x,size.y);
        cached->debug_count=state[3];
      }
    }
    transposed.release();
    if (upload.is_allocated()) {
      upload.release();
    }
    return true;
  }

#if defined(WITH_FFTW3)
  void execute_fftw(const Result &input_cpu,
                    const Domain &domain,
                    const bool inverse,
                    const bool center)
  {
    Result &output = this->get_result("Image");
    const int2 size = domain.data_size;
    const int64_t pixel_count = int64_t(size.x) * int64_t(size.y);
    const int2 half = size / 2;
    const float inv_n = 1.0f / float(pixel_count);

    std::complex<float> *buffer = reinterpret_cast<std::complex<float> *>(
        fftwf_alloc_complex(pixel_count));
    BLI_SCOPED_DEFER([&]() { fftwf_free(buffer); });

    /* Inverse + Center: ifftshift so DC is at the origin before the 1D IFFTs. */
    parallel_for(size, [&](const int2 p) {
      int2 src = p;
      if (inverse && center) {
        src.x = (p.x + half.x) % size.x;
        src.y = (p.y + half.y) % size.y;
      }
      const Color c = load_color(input_cpu, src);
      buffer[int64_t(p.y) * int64_t(size.x) + int64_t(p.x)] = {c.r, c.g};
    });

    const int sign = inverse ? FFTW_BACKWARD : FFTW_FORWARD;
    int n_row = size.x;
    int n_col = size.y;

    /* 2D FFT = 1D FFT of every row, then 1D FFT of every column. */
    fftwf_plan plan_rows = fftwf_plan_many_dft(1,
                                               &n_row,
                                               size.y,
                                               reinterpret_cast<fftwf_complex *>(buffer),
                                               nullptr,
                                               1,
                                               size.x,
                                               reinterpret_cast<fftwf_complex *>(buffer),
                                               nullptr,
                                               1,
                                               size.x,
                                               sign,
                                               FFTW_ESTIMATE);
    fftwf_plan plan_cols = fftwf_plan_many_dft(1,
                                               &n_col,
                                               size.x,
                                               reinterpret_cast<fftwf_complex *>(buffer),
                                               nullptr,
                                               size.x,
                                               1,
                                               reinterpret_cast<fftwf_complex *>(buffer),
                                               nullptr,
                                               size.x,
                                               1,
                                               sign,
                                               FFTW_ESTIMATE);
    if (plan_rows == nullptr || plan_cols == nullptr) {
      this->add_warning(NodeWarningType::Error, TIP_("Failed to create FFTW plan"));
      if (plan_rows) {
        fftwf_destroy_plan(plan_rows);
      }
      if (plan_cols) {
        fftwf_destroy_plan(plan_cols);
      }
      output.allocate_invalid();
      return;
    }
    BLI_SCOPED_DEFER([&]() {
      fftwf_destroy_plan(plan_rows);
      fftwf_destroy_plan(plan_cols);
    });

    fftwf_execute(plan_rows);
    fftwf_execute(plan_cols);

    Result cpu = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    cpu.allocate_texture(domain, false, ResultStorageType::CPUImage);
    parallel_for(size, [&](const int2 p) {
      int2 src = p;
      if (!inverse && center) {
        src.x = mod_i(p.x - half.x, size.x);
        src.y = mod_i(p.y - half.y, size.y);
      }
      const std::complex<float> z = buffer[int64_t(src.y) * int64_t(size.x) + int64_t(src.x)];
      /* R = real, G = imag, B = 0. Do not copy the input's B (that looked like
       * "the FFT lives in the blue channel" because |F|/N is tiny except at DC). */
      if (inverse) {
        cpu.store_pixel(p, Color(z.real(), z.imag(), 0.0f, 1.0f));
      }
      else {
        cpu.store_pixel(p, Color(z.real() * inv_n, z.imag() * inv_n, 0.0f, 1.0f));
      }
    });
    share_cpu_to_output(this->context(), output, cpu);
  }
#endif
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new FFTOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeFFT"_ustr);
  ntype.ui_name = "FFT";
  ntype.ui_description =
      "2D FFT of a complex field packed as R = real, G = imaginary. The GPU supports dimensions "
      "with factors 2, 3 and 5";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

/* Small-kernel Bloom keeps its spectrum in its own raster. These operations explicitly
 * skip compositor domain realization, which would otherwise enlarge the small spectrum. */
static gpu::Shader *raster_shader_ensure()
{
  std::lock_guard lock(shader_cache_mutex());
  constexpr int key = -1;
  if (gpu::Shader **cached = shader_cache().lookup_ptr(key)) {
    return *cached;
  }
  using namespace gpu::shader;
  ShaderCreateInfo info("pyGPU_Shader");
  info.local_group_size(16, 16);
  info.sampler(0, ImageType::Float2D, "input_tx");
  info.image(0, gpu::TextureFormat::SFLOAT_32_32_32_32, Qualifier::write,
             ImageReadWriteType::Float2D, "output_img");
  info.push_constant(Type::int2_t, "source_size");
  info.push_constant(Type::int2_t, "output_size");
  info.push_constant(Type::int_t, "mode");
  info.push_constant(Type::int_t, "nearest");
  info.push_constant(Type::int_t, "single_value");
  info.compute_source_generated = R"GLSL(
vec4 read_clamped(ivec2 p)
{
  return texelFetch(input_tx, clamp(p,ivec2(0),source_size-1),0);
}
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(p,output_size))) { return; }
  vec4 c;
  if (single_value != 0) { c=read_clamped(ivec2(0)); }
  else if (mode == 6) {
    c = read_clamped(ivec2(vec2(p) * vec2(source_size) / vec2(output_size)));
  }
  else if (mode >= 3) {
    ivec2 q = p;
    if (mode == 3) {
      q %= source_size;
    }
    else if (mode == 4) {
      ivec2 period = 2 * source_size;
      q %= period;
      q = min(q, period - 1 - q);
    }
    c = read_clamped(q);
  }
  else if (mode != 0) {
    ivec2 q = p - (mode==1 ? (output_size-source_size)/2 : ivec2(0));
    c = any(lessThan(q,ivec2(0))) || any(greaterThanEqual(q,source_size)) ?
            vec4(0) : texelFetch(input_tx,q,0);
  }
  else {
    vec2 f = (vec2(p)+0.5)*vec2(source_size)/vec2(output_size)-0.5;
    ivec2 q = ivec2(floor(f));
    vec2 t = fract(f);
    c = nearest!=0 ? read_clamped(ivec2(floor(f+0.5))) :
        mix(mix(read_clamped(q),read_clamped(q+ivec2(1,0)),t.x),
            mix(read_clamped(q+ivec2(0,1)),read_clamped(q+ivec2(1,1)),t.x),t.y);
  }
  imageStore(output_img,p,c);
}
)GLSL";
  gpu::Shader *shader = GPU_shader_create_from_info_python(
      reinterpret_cast<const GPUShaderCreateInfo *>(&info));
  shader_cache().add(key, shader);
  return shader;
}

static bool dispatch_raster(const Result &input,
                            Result &output,
                            const Domain &domain,
                            const int mode,
                            const bool nearest)
{
  gpu::Shader *shader = raster_shader_ensure();
  if (!shader) {
    return false;
  }
  const int2 source_size = input.is_single_value() ? int2(1) : input.domain().data_size;
  output.allocate_texture(domain);
  GPU_shader_bind(shader);
  GPU_shader_uniform_2iv(shader, "source_size", source_size);
  GPU_shader_uniform_2iv(shader, "output_size", domain.data_size);
  GPU_shader_uniform_1i(shader, "mode", mode);
  GPU_shader_uniform_1i(shader, "nearest", nearest);
  GPU_shader_uniform_1i(shader, "single_value", input.is_single_value());
  gpu::Texture *single = input.bind_as_texture_or_single_value(shader, "input_tx");
  output.bind_as_image(shader, "output_img");
  compute_dispatch_threads_at_least(shader, domain.data_size);
  output.unbind_as_image();
  input.unbind_as_texture_or_single_value(single);
  GPU_shader_unbind();
  return true;
}

static const EnumPropertyItem resolution_mode_items[] = {
    {0, "RESIZE", 0, N_("Resize"), N_("Resample the image to the requested pixel dimensions")},
    {1, "PAD_CENTER", 0, N_("Pad Center"), N_("Keep pixel scale, center, and fill outside with zero")},
    {2, "PAD_ORIGIN", 0, N_("Pad Origin"), N_("Keep pixel scale and lower-left origin; fill outside with zero")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void resolution_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Color>("Image"_ustr)
      .hide_value()
      .compositor_realization_mode(CompositorInputRealizationMode::None)
      .structure_type(StructureType::Dynamic)
      .description("Input image to resize or zero-pad");
  b.add_output<decl::Color>("Image"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .description("Image at the requested pixel resolution");
  b.add_input<decl::Int>("Width"_ustr)
      .default_value(512)
      .min(1)
      .max(16384)
      .description("Target raster width in pixels");
  b.add_input<decl::Int>("Height"_ustr)
      .default_value(512)
      .min(1)
      .max(16384)
      .description("Target raster height in pixels");
  b.add_input<decl::Menu>("Mode"_ustr)
      .default_value(MenuValue(0))
      .static_items(resolution_mode_items)
      .description("How the source pixels fill the target resolution");
  b.add_input<decl::Bool>("Nearest"_ustr)
      .default_value(false)
      .description("Use nearest rather than bilinear interpolation when resizing");
}

class SetResolutionOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const int width = this->get_input("Width").get_single_value_default<int>();
    const int height = this->get_input("Height").get_single_value_default<int>();
    const int2 editor = this->context().get_compositing_domain().data_size;
    return Domain(int2(width > 0 ? width : editor.x, height > 0 ? height : editor.y));
  }
  void execute() override
  {
    const Result &raw_input = this->get_input("Image");
    Result &output = this->get_result("Image");
    const Domain domain = this->compute_domain();

    /* Bake any remaining lazy domain transformation before resampling/padding. */
    const Result *active_input = &raw_input;
    SimpleOperation *realize_op = nullptr;
    Result staged = this->context().create_result(raw_input.type(), raw_input.precision());
    if (!raw_input.is_single_value() && raw_input.is_allocated()) {
      const InputDescriptor descriptor = {raw_input.type(), InputRealizationMode::OperationDomain};
      realize_op = RealizeOnDomainOperation::construct_if_needed(
          this->context(), raw_input, descriptor, Domain(raw_input.domain().data_size));
      if (realize_op) {
        staged.share_data(raw_input);
        realize_op->map_input_to_result(&staged);
        realize_op->evaluate();
        active_input = &realize_op->get_result();
      }
    }
    auto cleanup_realized = [&]() {
      if (realize_op) {
        realize_op->get_result().release();
        delete realize_op;
      }
    };

    const Result &input = *active_input;
    const int2 source_size = input.is_single_value() ? int2(1) : input.domain().data_size;
    const bool tile = this->node().is_type("ImageNodeTextureTiling"_ustr);
    const int mode = this->get_input("Mode").get_single_value_default<MenuValue>().value;
    const bool nearest = !tile && this->get_input("Nearest").get_single_value_default<bool>();
    if (this->context().use_gpu()) {
      if (!dispatch_raster(input, output, domain, mode, nearest)) {
        this->add_warning(NodeWarningType::Error, TIP_("GPU raster shader failed"));
        output.allocate_invalid();
      }
      cleanup_realized();
      return;
    }
    output.allocate_texture(domain, false, ResultStorageType::CPUImage);
    parallel_for(domain.data_size, [&](const int2 p) {
      auto read = [&](int2 q) { return float4(load_color(input, math::clamp(q, int2(0), source_size-1))); };
      float4 c;
      if (input.is_single_value()) { c = read(int2(0)); }
      else if (mode >= 3) {
        int2 q = p;
        if (mode == 3) {
          q = int2(p.x % source_size.x, p.y % source_size.y);
        }
        else if (mode == 4) {
          const int2 period = 2 * source_size;
          q = int2(p.x % period.x, p.y % period.y);
          q = math::min(q, period - 1 - q);
        }
        c = read(q);
      }
      else if (mode != 0) {
        const int2 q = p - (mode == 1 ? (domain.data_size-source_size)/2 : int2(0));
        c = q.x<0 || q.y<0 || q.x>=source_size.x || q.y>=source_size.y ? float4(0) : read(q);
      }
      else {
        const float2 f = (float2(p)+0.5f)*float2(source_size)/float2(domain.data_size)-0.5f;
        const int2 q(math::floor(f));
        const float2 t = f-float2(q);
        c = nearest ? read(int2(math::floor(f+0.5f))) :
            math::interpolate(math::interpolate(read(q),read(q+int2(1,0)),t.x),
                              math::interpolate(read(q+int2(0,1)),read(q+int2(1,1)),t.x),t.y);
      }
      output.store_pixel(p, Color(c));
    });
    cleanup_realized();
  }
};

static const EnumPropertyItem tiling_mode_items[] = {
    {3, "REPEAT", 0, N_("Repeat"), N_("Repeat the source raster across the output")},
    {4, "MIRROR", 0, N_("Mirror"), N_("Flip alternate tiles")},
    {5, "EXTEND", 0, N_("Extend"), N_("Repeat the edge pixels outside the source")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void tiling_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Color>("Image"_ustr)
      .hide_value()
      .compositor_realization_mode(CompositorInputRealizationMode::None)
      .structure_type(StructureType::Dynamic)
      .description("Input image to tile or extend across the output raster");
  b.add_output<decl::Color>("Image"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .description("Tiled or edge-extended output image");
  b.add_input<decl::Int>("Width"_ustr).default_value(0).min(0).max(16384)
      .description("Output width; zero uses the editor width");
  b.add_input<decl::Int>("Height"_ustr).default_value(0).min(0).max(16384)
      .description("Output height; zero uses the editor height");
  b.add_input<decl::Menu>("Mode"_ustr)
      .default_value(MenuValue(3))
      .static_items(tiling_mode_items)
      .description("Tiling pattern used outside the source raster bounds");
}

static void resolution_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeSetResolution"_ustr);
  ntype.ui_name = "Set Resolution";
  ntype.ui_description = "Set actual raster dimensions by resizing or zero padding";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = resolution_declare;
  ntype.get_compositor_operation = [](Context &context, const bNode &node) -> NodeOperation * {
    return new SetResolutionOperation(context, node);
  };
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(resolution_register)

static void tiling_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeTextureTiling"_ustr);
  ntype.ui_name = "Set Tiling Mode";
  ntype.ui_description = "Fill an output raster by repeating, mirroring, or extending an image";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = tiling_declare;
  ntype.get_compositor_operation = [](Context &context, const bNode &node) -> NodeOperation * {
    return new SetResolutionOperation(context, node);
  };
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(tiling_register)

}  // namespace blender::nodes::node_image_fft_cc

bool blender::nodes::image_process_stretch_gpu(const compositor::Result &input,
                                               compositor::Result &output,
                                               const compositor::Domain &domain)
{
  constexpr int corner_aligned_nearest = 6;
  return node_image_fft_cc::dispatch_raster(input, output, domain, corner_aligned_nearest, true);
}
