/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>
#include <complex>
#include <mutex>
#include <string>
#include <vector>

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

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "GPU_capabilities.hh"
#include "GPU_compute.hh"
#include "GPU_context.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "gpu_shader_create_info.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_ocean_evaluate_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("Spectrum"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Complex ocean spectrum (RG = H(k,t)) from Ocean Spectrum");
  b.add_input<decl::Float>("Choppiness"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(5.0f)
      .structure_type(StructureType::Single)
      .description("Horizontal wave pinching / choppiness factor");
  b.add_input<decl::Float>("Height Scale"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("Vertical and displacement scale multiplier");
  b.add_input<decl::Float>("Foam Threshold"_ustr)
      .default_value(0.35f)
      .min(-2.0f)
      .max(2.0f)
      .structure_type(StructureType::Single)
      .description("Jacobian folding threshold above which wave crests generate foam");

  b.add_output<decl::Float>("Height"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Spatial ocean wave heightfield");
  b.add_output<decl::Vector>("Displacement"_ustr)
      .dimensions(3)
      .structure_type(StructureType::Dynamic)
      .description("3D vector displacement (Dx, Dy, Height)");
  b.add_output<decl::Color>("Normal"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Tangent-space wave normal map encoded in RGB [0..1]");
  b.add_output<decl::Float>("Foam"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Wave crest Jacobian folding foam mask");
}

using namespace blender::compositor;

static constexpr int ocean_fft_max_size = 4096;
static constexpr int ocean_fft_group_size = 256;

static std::mutex &ifft_shader_mutex()
{
  static std::mutex m;
  return m;
}

static Map<int, gpu::Shader *> &ifft_shader_cache()
{
  static Map<int, gpu::Shader *> cache;
  return cache;
}

void free_session_caches()
{
  std::lock_guard<std::mutex> lock(ifft_shader_mutex());
  Map<int, gpu::Shader *> &cache = ifft_shader_cache();
  if (GPU_context_active_get() != nullptr) {
    for (gpu::Shader *shader : cache.values()) {
      if (shader) {
        GPU_shader_free(shader);
      }
    }
  }
  cache.clear();
}

static bool fft_length_supported(const int length)
{
  if (length < 1 || length > ocean_fft_max_size) {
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

static std::string ocean_mixed_radix_source(const int size)
{
  Vector<int, 12> radices;
  int remaining = size;
  for (const int radix : {5, 3, 2}) {
    while (remaining % radix == 0) {
      radices.append(radix);
      remaining /= radix;
    }
  }
  std::string src = "#define FFT_STAGES " + std::to_string(radices.size()) + "\n";
  src += R"GLSL(
#ifdef CREATE_INFO_RES_SHARED_VARS_pyGPU_Shader
CREATE_INFO_RES_SHARED_VARS_pyGPU_Shader
#endif
#define fft_data_values shared_variable_get(pyGPU_Shader, fft_data)
int fft_radix(int stage)
{
  switch (stage) {
)GLSL";
  for (const int stage : radices.index_range()) {
    src += "    case " + std::to_string(stage) + ": return " + std::to_string(radices[stage]) +
           ";\n";
  }
  src += R"GLSL(
    default: return 2;
  }
}
vec2 cmul_fft(vec2 a, vec2 b) { return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
vec2 rot90_fft(vec2 a) { return vec2(-a.y, a.x); }
void main()
{
  int lane = int(gl_LocalInvocationID.x);
  int row = int(gl_WorkGroupID.x);
  for (int i = lane; i < FFT_SIZE; i += 256) {
    int index = i;
    int rem = FFT_SIZE;
    int stride = 1;
    int reversed = 0;
    for (int stage = 0; stage < FFT_STAGES; ++stage) {
      int radix = fft_radix(stage);
      rem /= radix;
      reversed += (index / rem) * stride;
      index %= rem;
      stride *= radix;
    }
    ivec2 p = (single_value != 0) ? ivec2(0) : ivec2(i, row);
    fft_data_values[reversed] = texelFetch(src_tx, p, 0).rg;
  }
  barrier();
  int stride = 1;
  for (int stage = 0; stage < FFT_STAGES; ++stage) {
    int radix = fft_radix(stage);
    int span = stride * radix;
    for (int j = lane; j < FFT_SIZE / radix; j += 256) {
      int k = j % stride;
      int base = (j / stride) * span + k;
      float angle = 6.283185307179586 * float(k) / float(span);
      vec2 w = vec2(cos(angle), sin(angle));
      vec2 a0 = fft_data_values[base];
      vec2 a1 = cmul_fft(fft_data_values[base + stride], w);
      if (radix == 2) {
        fft_data_values[base] = a0 + a1;
        fft_data_values[base + stride] = a0 - a1;
      }
      else {
        vec2 w2 = cmul_fft(w, w);
        vec2 a2 = cmul_fft(fft_data_values[base + 2 * stride], w2);
        if (radix == 3) {
          vec2 sum = a1 + a2;
          vec2 center = a0 - 0.5 * sum;
          vec2 delta = 0.866025403784439 * rot90_fft(a1 - a2);
          fft_data_values[base] = a0 + sum;
          fft_data_values[base + stride] = center + delta;
          fft_data_values[base + 2 * stride] = center - delta;
        }
        else {
          vec2 a3 = cmul_fft(fft_data_values[base + 3 * stride], cmul_fft(w2, w));
          vec2 a4 = cmul_fft(fft_data_values[base + 4 * stride], cmul_fft(w2, w2));
          vec2 sum14 = a1 + a4;
          vec2 sum23 = a2 + a3;
          vec2 delta14 = a1 - a4;
          vec2 delta23 = a2 - a3;
          vec2 c1 = a0 + 0.309016994374947 * sum14 - 0.809016994374947 * sum23;
          vec2 c2 = a0 - 0.809016994374947 * sum14 + 0.309016994374947 * sum23;
          vec2 d1 = rot90_fft(0.951056516295154 * delta14 + 0.587785252292473 * delta23);
          vec2 d2 = rot90_fft(0.587785252292473 * delta14 - 0.951056516295154 * delta23);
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
    imageStore(dst_img, ivec2(row, i), vec4(fft_data_values[i] * fft_scale, 0.0, 1.0));
  }
}
)GLSL";
  return src;
}

static gpu::Shader *ocean_ifft_shader_ensure(const int size)
{
  std::lock_guard lock(ifft_shader_mutex());
  if (gpu::Shader **cached = ifft_shader_cache().lookup_ptr(size)) {
    return *cached;
  }

  using namespace gpu::shader;
  ShaderCreateInfo info("pyGPU_Shader");
  info.local_group_size(ocean_fft_group_size);
  info.sampler(0, ImageType::Float2D, "src_tx");
  info.image(0,
             gpu::TextureFormat::SFLOAT_32_32_32_32,
             Qualifier::write,
             ImageReadWriteType::Float2D,
             "dst_img");
  info.push_constant(Type::int_t, "single_value");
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
    ivec2 p = (single_value != 0) ? ivec2(0) : ivec2(i, row);
    fft_data_values[reversed] = texelFetch(src_tx, p, 0).rg;
  }
  barrier();
  for (int span = 2; span <= FFT_SIZE; span *= 2) {
    int half_span = span / 2;
    for (int j = lane; j < FFT_SIZE / 2; j += 256) {
      int k = j % half_span;
      int a = (j / half_span) * span + k;
      int b = a + half_span;
      float angle = 6.283185307179586 * float(k) / float(span);
      vec2 w = vec2(cos(angle), sin(angle));
      vec2 u = fft_data_values[a];
      vec2 v = fft_data_values[b];
      vec2 t = vec2(w.x * v.x - w.y * v.y, w.x * v.y + w.y * v.x);
      fft_data_values[a] = u + t;
      fft_data_values[b] = u - t;
    }
    barrier();
  }
  for (int i = lane; i < FFT_SIZE; i += 256) {
    imageStore(dst_img, ivec2(row, i), vec4(fft_data_values[i] * fft_scale, 0.0, 1.0));
  }
}
)GLSL";
  if ((size & (size - 1)) != 0) {
    info.compute_source_generated = ocean_mixed_radix_source(size);
  }
  gpu::Shader *shader = GPU_shader_create_from_info_python(
      reinterpret_cast<const GPUShaderCreateInfo *>(&info));
  ifft_shader_cache().add(size, shader);
  return shader;
}

class OceanEvaluateOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &spec = this->get_input("Spectrum"_ustr);
    if (spec.is_allocated() && !spec.is_single_value()) {
      return spec.domain();
    }
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    Result &out_h = this->get_result("Height"_ustr);
    Result &out_d = this->get_result("Displacement"_ustr);
    Result &out_n = this->get_result("Normal"_ustr);
    Result &out_f = this->get_result("Foam"_ustr);
    if (!this->is_result_needed("Height"_ustr) && !this->is_result_needed("Displacement"_ustr) && !this->is_result_needed("Normal"_ustr) &&
        !this->is_result_needed("Foam"_ustr))
    {
      return;
    }

    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    if (size.x < 1 || size.y < 1) {
      if (this->is_result_needed("Height"_ustr)) { out_h.allocate_invalid(); }
      if (this->is_result_needed("Displacement"_ustr)) { out_d.allocate_invalid(); }
      if (this->is_result_needed("Normal"_ustr)) { out_n.allocate_invalid(); }
      if (this->is_result_needed("Foam"_ustr)) { out_f.allocate_invalid(); }
      return;
    }

    if (this->context().use_gpu() && fft_length_supported(size.x) &&
        fft_length_supported(size.y) &&
        GPU_max_work_group_size(0) >= ocean_fft_group_size &&
        GPU_max_work_group_count(0) >= math::max(size.x, size.y) &&
        GPU_shader_create_info_get("compositor_ocean_evaluate_prep") != nullptr &&
        GPU_shader_create_info_get("compositor_ocean_evaluate") != nullptr)
    {
      gpu::Shader *prep_sh = this->context().get_shader("compositor_ocean_evaluate_prep",
                                                        ResultPrecision::Full);
      gpu::Shader *eval_sh = this->context().get_shader("compositor_ocean_evaluate");
      gpu::Shader *row_sh = ocean_ifft_shader_ensure(size.x);
      gpu::Shader *col_sh = ocean_ifft_shader_ensure(size.y);
      if (prep_sh && eval_sh && row_sh && col_sh) {
        this->execute_gpu(prep_sh, eval_sh, row_sh, col_sh, domain);
        return;
      }
    }

    this->execute_cpu(domain);
  }

  void run_gpu_ifft2d(gpu::Shader *row_sh,
                      gpu::Shader *col_sh,
                      const Result &spec,
                      Result &transposed,
                      Result &spatial_out,
                      const int2 size)
  {
    const float inv_x = 1.0f / float(size.x);
    const float inv_y = 1.0f / float(size.y);

    /* Rows -> transposed. */
    GPU_shader_bind(row_sh);
    GPU_shader_uniform_1i(row_sh, "single_value", spec.is_single_value() ? 1 : 0);
    GPU_shader_uniform_1f(row_sh, "fft_scale", inv_x);
    gpu::Texture *s_in = spec.bind_as_texture_or_single_value(row_sh, "src_tx");
    GPU_texture_image_bind(transposed.gpu_texture(),
                           GPU_shader_get_sampler_binding(row_sh, "dst_img"));
    GPU_compute_dispatch(row_sh, size.y, 1, 1);
    GPU_texture_image_unbind(transposed.gpu_texture());
    spec.unbind_as_texture_or_single_value(s_in);
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);

    /* Columns -> spatial_out. */
    GPU_shader_bind(col_sh);
    GPU_shader_uniform_1i(col_sh, "single_value", 0);
    GPU_shader_uniform_1f(col_sh, "fft_scale", inv_y);
    transposed.bind_as_texture(col_sh, "src_tx");
    GPU_texture_image_bind(spatial_out.gpu_texture(),
                           GPU_shader_get_sampler_binding(col_sh, "dst_img"));
    GPU_compute_dispatch(col_sh, size.x, 1, 1);
    GPU_texture_image_unbind(spatial_out.gpu_texture());
    transposed.unbind_as_texture();
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
  }

  void execute_gpu(gpu::Shader *prep_sh,
                   gpu::Shader *eval_sh,
                   gpu::Shader *row_sh,
                   gpu::Shader *col_sh,
                   const Domain &domain)
  {
    const Result &spec = this->get_input("Spectrum"_ustr);
    const float choppiness = this->get_input("Choppiness"_ustr).get_single_value_default<float>();
    const float height_scale = this->get_input("Height Scale"_ustr).get_single_value_default<float>();
    const float foam_thresh = this->get_input("Foam Threshold"_ustr).get_single_value_default<float>();
    const int2 size = domain.data_size;

    Result transposed = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    transposed.allocate_texture(Domain(int2(size.y, size.x)));

    Result dx_spec = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    Result dy_spec = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    dx_spec.allocate_texture(domain);
    dy_spec.allocate_texture(domain);

    /* Step 1: Prepare Dx and Dy displacement spectra. */
    GPU_shader_bind(prep_sh);
    gpu::Texture *s_sp = spec.bind_as_texture_or_single_value(prep_sh, "spectrum_tx");
    dx_spec.bind_as_image(prep_sh, "dx_spec_img");
    dy_spec.bind_as_image(prep_sh, "dy_spec_img");
    compute_dispatch_threads_at_least(prep_sh, size);
    dx_spec.unbind_as_image();
    dy_spec.unbind_as_image();
    spec.unbind_as_texture_or_single_value(s_sp);
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);

    /* Step 2: 2D IFFT for Height, Dx, Dy. */
    Result h_spatial = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    Result dx_spatial = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    Result dy_spatial = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    h_spatial.allocate_texture(domain);
    dx_spatial.allocate_texture(domain);
    dy_spatial.allocate_texture(domain);

    this->run_gpu_ifft2d(row_sh, col_sh, spec, transposed, h_spatial, size);
    this->run_gpu_ifft2d(row_sh, col_sh, dx_spec, transposed, dx_spatial, size);
    this->run_gpu_ifft2d(row_sh, col_sh, dy_spec, transposed, dy_spatial, size);

    /* Step 3: Assemble Height, Displacement, Normal, and Foam. */
    Result &out_h = this->get_result("Height"_ustr);
    Result &out_d = this->get_result("Displacement"_ustr);
    Result &out_n = this->get_result("Normal"_ustr);
    Result &out_f = this->get_result("Foam"_ustr);

    Result dummy_h = this->context().create_result(ResultType::Float);
    Result dummy_d = this->context().create_result(ResultType::Float3);
    Result dummy_n = this->context().create_result(ResultType::Color);
    Result dummy_f = this->context().create_result(ResultType::Float);

    auto prep_out = [&](Result &out, const UString id, Result &dummy) -> Result & {
      if (this->is_result_needed(id)) {
        out.allocate_texture(domain);
        return out;
      }
      dummy.allocate_texture(Domain(int2(1)));
      return dummy;
    };

    Result &dst_h = prep_out(out_h, "Height"_ustr, dummy_h);
    Result &dst_d = prep_out(out_d, "Displacement"_ustr, dummy_d);
    Result &dst_n = prep_out(out_n, "Normal"_ustr, dummy_n);
    Result &dst_f = prep_out(out_f, "Foam"_ustr, dummy_f);

    GPU_shader_bind(eval_sh);
    GPU_shader_uniform_1f(eval_sh, "choppiness", choppiness);
    GPU_shader_uniform_1f(eval_sh, "height_scale", height_scale);
    GPU_shader_uniform_1f(eval_sh, "foam_threshold", foam_thresh);

    h_spatial.bind_as_texture(eval_sh, "height_spatial_tx");
    dx_spatial.bind_as_texture(eval_sh, "dx_spatial_tx");
    dy_spatial.bind_as_texture(eval_sh, "dy_spatial_tx");

    dst_h.bind_as_image(eval_sh, "height_img");
    dst_d.bind_as_image(eval_sh, "displacement_img");
    dst_n.bind_as_image(eval_sh, "normal_img");
    dst_f.bind_as_image(eval_sh, "foam_img");

    compute_dispatch_threads_at_least(eval_sh, size);

    dst_h.unbind_as_image();
    dst_d.unbind_as_image();
    dst_n.unbind_as_image();
    dst_f.unbind_as_image();
    h_spatial.unbind_as_texture();
    dx_spatial.unbind_as_texture();
    dy_spatial.unbind_as_texture();
    GPU_shader_unbind();

    if (dummy_h.is_allocated()) { dummy_h.reset(); }
    if (dummy_d.is_allocated()) { dummy_d.reset(); }
    if (dummy_n.is_allocated()) { dummy_n.reset(); }
    if (dummy_f.is_allocated()) { dummy_f.reset(); }
    h_spatial.reset();
    dx_spatial.reset();
    dy_spatial.reset();
    dx_spec.reset();
    dy_spec.reset();
    transposed.reset();
  }

  void execute_cpu(const Domain &domain)
  {
    const Result &spec_in = this->get_input("Spectrum"_ustr);
    const float choppiness = this->get_input("Choppiness"_ustr).get_single_value_default<float>();
    const float height_scale = this->get_input("Height Scale"_ustr).get_single_value_default<float>();
    const float foam_thresh = this->get_input("Foam Threshold"_ustr).get_single_value_default<float>();

    const int2 size = domain.data_size;
    const size_t n = size_t(size.x) * size_t(size.y);

    Result spec_cpu_storage = this->context().create_result(spec_in.type());
    const Result *spec = &spec_in;
    if (this->context().use_gpu() && spec_in.is_allocated() && !spec_in.is_single_value() &&
        spec_in.is_stored_on_gpu())
    {
      spec_cpu_storage = spec_in.download_to_cpu();
      spec = &spec_cpu_storage;
    }

    std::vector<float> h_buf(n, 0.0f);
    std::vector<float> dx_buf(n, 0.0f);
    std::vector<float> dy_buf(n, 0.0f);

#if defined(WITH_FFTW3)
    const float inv_n = 1.0f / float(n);
    std::complex<float> *c_h = reinterpret_cast<std::complex<float> *>(fftwf_alloc_complex(n));
    std::complex<float> *c_dx = reinterpret_cast<std::complex<float> *>(fftwf_alloc_complex(n));
    std::complex<float> *c_dy = reinterpret_cast<std::complex<float> *>(fftwf_alloc_complex(n));
    BLI_SCOPED_DEFER([&]() {
      fftwf_free(c_h);
      fftwf_free(c_dx);
      fftwf_free(c_dy);
    });

    parallel_for(size, [&](const int2 texel) {
      const size_t i = size_t(texel.y) * size_t(size.x) + size_t(texel.x);
      const Color c = spec->load_pixel_extended<Color, true>(texel);
      c_h[i] = {c.r, c.g};
      int2 n_pos = texel;
      if (n_pos.x >= size.x / 2) { n_pos.x -= size.x; }
      if (n_pos.y >= size.y / 2) { n_pos.y -= size.y; }
      const float k_len = math::length(float2(n_pos));
      const std::complex<float> neg_i_ht(c.g, -c.r);
      c_dx[i] = (k_len > 1e-5f) ? (neg_i_ht * (float(n_pos.x) / k_len)) : std::complex<float>(0.0f);
      c_dy[i] = (k_len > 1e-5f) ? (neg_i_ht * (float(n_pos.y) / k_len)) : std::complex<float>(0.0f);
    });

    auto run_fftw = [&](std::complex<float> *buf, std::vector<float> &out_r) {
      fftwf_plan plan = fftwf_plan_dft_2d(size.y,
                                          size.x,
                                          reinterpret_cast<fftwf_complex *>(buf),
                                          reinterpret_cast<fftwf_complex *>(buf),
                                          FFTW_BACKWARD,
                                          FFTW_ESTIMATE);
      if (plan) {
        fftwf_execute(plan);
        fftwf_destroy_plan(plan);
      }
      for (size_t i = 0; i < n; i++) {
        out_r[i] = buf[i].real() * inv_n;
      }
    };
    run_fftw(c_h, h_buf);
    run_fftw(c_dx, dx_buf);
    run_fftw(c_dy, dy_buf);
#endif

    auto idx = [&](int x, int y) {
      return size_t((y + size.y) % size.y) * size_t(size.x) + size_t((x + size.x) % size.x);
    };

    Result &out_h = this->get_result("Height"_ustr);
    Result &out_d = this->get_result("Displacement"_ustr);
    Result &out_n = this->get_result("Normal"_ustr);
    Result &out_f = this->get_result("Foam"_ustr);

    Result cpu_h = this->context().create_result(ResultType::Float);
    Result cpu_d = this->context().create_result(ResultType::Float3);
    Result cpu_n = this->context().create_result(ResultType::Color);
    Result cpu_f = this->context().create_result(ResultType::Float);

    if (this->is_result_needed("Height"_ustr)) { cpu_h.allocate_texture(domain, false, ResultStorageType::CPUImage); }
    if (this->is_result_needed("Displacement"_ustr)) { cpu_d.allocate_texture(domain, false, ResultStorageType::CPUImage); }
    if (this->is_result_needed("Normal"_ustr)) { cpu_n.allocate_texture(domain, false, ResultStorageType::CPUImage); }
    if (this->is_result_needed("Foam"_ustr)) { cpu_f.allocate_texture(domain, false, ResultStorageType::CPUImage); }

    parallel_for(size, [&](const int2 texel) {
      const size_t i = idx(texel.x, texel.y);
      const float h = h_buf[i] * height_scale;
      const float dx = dx_buf[i] * choppiness * height_scale;
      const float dy = dy_buf[i] * choppiness * height_scale;

      if (this->is_result_needed("Height"_ustr)) { cpu_h.store_pixel(texel, h); }
      if (this->is_result_needed("Displacement"_ustr)) { cpu_d.store_pixel(texel, float3(dx, dy, h)); }
      if (this->is_result_needed("Normal"_ustr) || this->is_result_needed("Foam"_ustr)) {
        const float ch = choppiness * height_scale;
        const float dDx_dx = 0.5f * (dx_buf[idx(texel.x + 1, texel.y)] - dx_buf[idx(texel.x - 1, texel.y)]) * ch;
        const float dDx_dy = 0.5f * (dx_buf[idx(texel.x, texel.y + 1)] - dx_buf[idx(texel.x, texel.y - 1)]) * ch;
        const float dDy_dx = 0.5f * (dy_buf[idx(texel.x + 1, texel.y)] - dy_buf[idx(texel.x - 1, texel.y)]) * ch;
        const float dDy_dy = 0.5f * (dy_buf[idx(texel.x, texel.y + 1)] - dy_buf[idx(texel.x, texel.y - 1)]) * ch;
        const float dH_dx = 0.5f * (h_buf[idx(texel.x + 1, texel.y)] - h_buf[idx(texel.x - 1, texel.y)]) * height_scale;
        const float dH_dy = 0.5f * (h_buf[idx(texel.x, texel.y + 1)] - h_buf[idx(texel.x, texel.y - 1)]) * height_scale;

        if (this->is_result_needed("Normal"_ustr)) {
          float3 nrm = math::normalize(
              math::cross(float3(1.0f + dDx_dx, dDy_dx, dH_dx),
                          float3(dDx_dy, 1.0f + dDy_dy, dH_dy)));
          if (nrm.z < 0.0f) { nrm = -nrm; }
          cpu_n.store_pixel(texel, Color(nrm.x * 0.5f + 0.5f, nrm.y * 0.5f + 0.5f, nrm.z * 0.5f + 0.5f, 1.0f));
        }
        if (this->is_result_needed("Foam"_ustr)) {
          const float jacobian = (1.0f + dDx_dx) * (1.0f + dDy_dy) - dDx_dy * dDy_dx;
          cpu_f.store_pixel(texel, math::clamp(foam_thresh - jacobian, 0.0f, 1.0f));
        }
      }
    });

    auto publish = [&](Result &out, const UString id, Result &cpu) {
      if (!this->is_result_needed(id)) { return; }
      if (this->context().use_gpu()) {
        Result gpu = cpu.upload_to_gpu(true);
        out.share_data(gpu);
        gpu.reset();
      }
      else {
        out.share_data(cpu);
      }
      cpu.reset();
    };
    publish(out_h, "Height"_ustr, cpu_h);
    publish(out_d, "Displacement"_ustr, cpu_d);
    publish(out_n, "Normal"_ustr, cpu_n);
    publish(out_f, "Foam"_ustr, cpu_f);

    if (spec_cpu_storage.is_allocated()) {
      spec_cpu_storage.reset();
    }
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new OceanEvaluateOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeOceanEvaluate"_ustr);
  ntype.ui_name = "Ocean Evaluate";
  ntype.ui_description =
      "Evaluate an ocean wave spectrum via GPU IFFT into Height, Displacement, Normal, and Foam";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_ocean_evaluate_cc
