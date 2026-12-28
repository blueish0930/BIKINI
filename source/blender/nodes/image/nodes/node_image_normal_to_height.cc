/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Approximate reconstruction of a height map from a tangent-space normal map. */

#include <limits>
#include <string>

#include "BLI_array.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "GPU_compute.hh"
#include "GPU_compute.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "gpu_shader_create_info.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_normal_to_height_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("Normal"_ustr)
      .default_value({0.5f, 0.5f, 1.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Tangent-space normal map (OpenGL-style RGB)");
  b.add_output<decl::Color>("Height"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Reconstructed grayscale height map");

  b.add_input<decl::Float>("Scale"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(100.0f)
      .description(
          "Height amplitude multiplier around mid-gray (1.0 = fit reconstructed range to 0–1; "
          "higher exaggerates relief, lower flattens)");
  b.add_input<decl::Bool>("Invert"_ustr)
      .default_value(false)
      .description("Invert the reconstructed height");
}

using namespace blender::compositor;

class NormalToHeightOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    return this->context().get_compositing_domain();
  }

  bool execute_gpu()
  {
    const Result &input = this->get_input("Normal"_ustr);
    Result &output = this->get_result("Height"_ustr);
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    if (size.x <= 0 || size.y <= 0) {
      return false;
    }
    const float scale = this->get_input("Scale"_ustr).get_single_value_default<float>();
    const bool invert = this->get_input("Invert"_ustr).get_single_value_default<bool>();

    output.allocate_texture(domain);
    const gpu::TextureFormat out_fmt = Result::gpu_texture_format(output.type(),
                                                                  output.precision());

    gpu::Shader *row_sh = gte_cached_compute_shader("n2h_rows", []() -> gpu::Shader * {
      using namespace blender::gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(64, 1);
      info.push_constant(Type::int2_t, "sz");
      info.sampler(0, ImageType::Float2D, "norm_tx");
      info.storage_buf(0, Qualifier::write, "float", "h_row[]");
      info.compute_source_generated = R"GLSL(
float slope_x(ivec2 p)
{
  vec3 c = texelFetch(norm_tx, p, 0).rgb * 2.0 - 1.0;
  float len = length(c);
  vec3 n = (len > 1e-8) ? (c / len) : vec3(0.0, 0.0, 1.0);
  return -n.x / max(abs(n.z), 1e-5);
}
void main()
{
  int y = int(gl_GlobalInvocationID.x);
  if (y >= sz.y) { return; }
  int row = y * sz.x;
  float prev_s = slope_x(ivec2(0, y));
  float acc = 0.0;
  h_row[row] = 0.0;
  float sum = 0.0;
  for (int x = 1; x < sz.x; x++) {
    float s = slope_x(ivec2(x, y));
    acc += 0.5 * (s + prev_s);
    prev_s = s;
    h_row[row + x] = acc;
    sum += acc;
  }
  float mean = sum / float(sz.x);
  for (int x = 0; x < sz.x; x++) {
    h_row[row + x] -= mean;
  }
}
)GLSL";
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    });

    gpu::Shader *col_sh = gte_cached_compute_shader("n2h_cols", []() -> gpu::Shader * {
      using namespace blender::gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(64, 1);
      info.push_constant(Type::int2_t, "sz");
      info.sampler(0, ImageType::Float2D, "norm_tx");
      info.storage_buf(0, Qualifier::read_write, "float", "h_buf[]");
      info.storage_buf(1, Qualifier::read_write, "uint", "minmax_buf[]");
      info.compute_source_generated = R"GLSL(
float slope_y(ivec2 p)
{
  vec3 c = texelFetch(norm_tx, p, 0).rgb * 2.0 - 1.0;
  float len = length(c);
  vec3 n = (len > 1e-8) ? (c / len) : vec3(0.0, 0.0, 1.0);
  return -n.y / max(abs(n.z), 1e-5);
}
uint float_to_ordered(float f)
{
  uint u = floatBitsToUint(f == 0.0 ? 0.0 : f);
  return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}
void main()
{
  int x = int(gl_GlobalInvocationID.x);
  if (x >= sz.x) { return; }
  /* Pass A: compute mean of vertical integration along column x. */
  float prev_s = slope_y(ivec2(x, 0));
  float acc = 0.0;
  float sum = 0.0;
  for (int y = 1; y < sz.y; y++) {
    float s = slope_y(ivec2(x, y));
    acc += 0.5 * (s + prev_s);
    prev_s = s;
    sum += acc;
  }
  float mean = sum / float(sz.y);
  /* Pass B: re-integrate, average with h_row, track column min/max. */
  prev_s = slope_y(ivec2(x, 0));
  acc = 0.0;
  float cmin = 1e30;
  float cmax = -1e30;
  for (int y = 0; y < sz.y; y++) {
    if (y > 0) {
      float s = slope_y(ivec2(x, y));
      acc += 0.5 * (s + prev_s);
      prev_s = s;
    }
    int idx = y * sz.x + x;
    float h = 0.5 * (h_buf[idx] + (acc - mean));
    h_buf[idx] = h;
    cmin = min(cmin, h);
    cmax = max(cmax, h);
  }
  atomicMax(minmax_buf[0], ~float_to_ordered(cmin));
  atomicMax(minmax_buf[1], float_to_ordered(cmax));
}
)GLSL";
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    });

    const std::string res_key = "n2h_norm:" + std::to_string(int(out_fmt));
    gpu::Shader *norm_sh = gte_cached_compute_shader(res_key, [&]() -> gpu::Shader * {
      using namespace blender::gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(16, 16);
      info.push_constant(Type::int2_t, "sz");
      info.push_constant(Type::float_t, "scale");
      info.push_constant(Type::int_t, "invert_flag");
      info.storage_buf(0, Qualifier::read, "float", "h_buf[]");
      info.storage_buf(1, Qualifier::read, "uint", "minmax_buf[]");
      info.image(0, out_fmt, Qualifier::write, ImageReadWriteType::Float2D, "out_img");
      info.compute_source_generated = R"GLSL(
float ordered_to_float(uint o)
{
  uint u = (o & 0x80000000u) != 0u ? (o & 0x7FFFFFFFu) : ~o;
  return uintBitsToFloat(u);
}
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= sz.x || p.y >= sz.y) { return; }
  float h_min = ordered_to_float(~minmax_buf[0]);
  float h_max = ordered_to_float(minmax_buf[1]);
  float rng = max(h_max - h_min, 1e-6);
  float h_mid = 0.5 * (h_min + h_max);
  float h = 0.5 + ((h_buf[p.y * sz.x + p.x] - h_mid) / rng) * scale;
  if (invert_flag != 0) { h = 1.0 - h; }
  h = clamp(h, 0.0, 1.0);
  imageStore(out_img, p, vec4(h, h, h, 1.0));
}
)GLSL";
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    });

    if (!row_sh || !col_sh || !norm_sh) {
      output.reset();
      return false;
    }

    const size_t h_bytes = size_t(size.x) * size_t(size.y) * sizeof(float);
    gpu::StorageBuf *h_ssbo = GPU_storagebuf_create_ex(
        h_bytes, nullptr, GPU_USAGE_DEVICE_ONLY, "n2h_height");
    gpu::StorageBuf *mm_ssbo = GPU_storagebuf_create_ex(
        2 * sizeof(uint32_t), nullptr, GPU_USAGE_DEVICE_ONLY, "n2h_minmax");
    GPU_storagebuf_clear_to_zero(mm_ssbo);
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

    GPU_shader_bind(row_sh);
    GPU_shader_uniform_2iv(row_sh, "sz", size);
    input.bind_as_texture(row_sh, "norm_tx");
    GPU_storagebuf_bind(h_ssbo, 0);
    GPU_compute_dispatch(row_sh, (size.y + 63) / 64, 1, 1);
    GPU_storagebuf_unbind(h_ssbo);
    input.unbind_as_texture();
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

    GPU_shader_bind(col_sh);
    GPU_shader_uniform_2iv(col_sh, "sz", size);
    input.bind_as_texture(col_sh, "norm_tx");
    GPU_storagebuf_bind(h_ssbo, 0);
    GPU_storagebuf_bind(mm_ssbo, 1);
    GPU_compute_dispatch(col_sh, (size.x + 63) / 64, 1, 1);
    GPU_storagebuf_unbind(mm_ssbo);
    GPU_storagebuf_unbind(h_ssbo);
    input.unbind_as_texture();
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

    GPU_shader_bind(norm_sh);
    GPU_shader_uniform_2iv(norm_sh, "sz", size);
    GPU_shader_uniform_1f(norm_sh, "scale", scale);
    GPU_shader_uniform_1i(norm_sh, "invert_flag", invert ? 1 : 0);
    GPU_storagebuf_bind(h_ssbo, 0);
    GPU_storagebuf_bind(mm_ssbo, 1);
    output.bind_as_image(norm_sh, "out_img");
    compute_dispatch_threads_at_least(norm_sh, size);
    output.unbind_as_image();
    GPU_storagebuf_unbind(mm_ssbo);
    GPU_storagebuf_unbind(h_ssbo);
    GPU_shader_unbind();

    GPU_storagebuf_free(h_ssbo);
    GPU_storagebuf_free(mm_ssbo);
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    return true;
  }

  void execute() override
  {
    const Result &input = this->get_input("Normal"_ustr);
    Result &output = this->get_result("Height"_ustr);

    if (input.is_single_value()) {
      /* Flat normal → mid-gray height (no slopes to integrate). */
      output.allocate_single_value();
      output.set_single_value(Color(0.5f, 0.5f, 0.5f, 1.0f));
      return;
    }

    if (this->context().use_gpu() && this->execute_gpu()) {
      return;
    }

    Result input_cpu_storage = this->context().create_result(ResultType::Color);
    const Result *input_cpu = &input;
    if (this->context().use_gpu()) {
      input_cpu_storage = input.download_to_cpu();
      input_cpu = &input_cpu_storage;
    }

    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    const int pixel_count = size.x * size.y;
    const float scale = this->get_input("Scale"_ustr).get_single_value_default<float>();
    const bool invert = this->get_input("Invert"_ustr).get_single_value_default<bool>();

    Array<float> slope_x(pixel_count);
    Array<float> slope_y(pixel_count);

    parallel_for(size, [&](const int2 texel) {
      const Color c = input_cpu->load_pixel<Color>(texel);
      float3 n(c.r * 2.0f - 1.0f, c.g * 2.0f - 1.0f, c.b * 2.0f - 1.0f);
      n = math::normalize(n);
      const float nz = math::max(math::abs(n.z), 1e-5f);
      /* Match Height to Normal: n ≈ normalize(-dx, -dy, 1) → dx = -nx/nz, dy = -ny/nz.
       * Scale is applied later as height amplitude, not on slopes (would cancel after fit). */
      const int i = texel.y * size.x + texel.x;
      slope_x[i] = -n.x / nz;
      slope_y[i] = -n.y / nz;
    });

    /* Dual-direction integration then average (stable, non-FFT approximation). */
    Array<float> height_h(pixel_count, 0.0f);
    Array<float> height_v(pixel_count, 0.0f);

    /* Horizontal integration per row. */
    for (int y = 0; y < size.y; y++) {
      height_h[y * size.x] = 0.0f;
      for (int x = 1; x < size.x; x++) {
        const int i = y * size.x + x;
        const int i_prev = i - 1;
        height_h[i] = height_h[i_prev] + 0.5f * (slope_x[i] + slope_x[i_prev]);
      }
      /* Remove per-row mean to reduce drift. */
      float mean = 0.0f;
      for (int x = 0; x < size.x; x++) {
        mean += height_h[y * size.x + x];
      }
      mean /= float(size.x);
      for (int x = 0; x < size.x; x++) {
        height_h[y * size.x + x] -= mean;
      }
    }

    /* Vertical integration per column. */
    for (int x = 0; x < size.x; x++) {
      height_v[x] = 0.0f;
      for (int y = 1; y < size.y; y++) {
        const int i = y * size.x + x;
        const int i_prev = (y - 1) * size.x + x;
        height_v[i] = height_v[i_prev] + 0.5f * (slope_y[i] + slope_y[i_prev]);
      }
      float mean = 0.0f;
      for (int y = 0; y < size.y; y++) {
        mean += height_v[y * size.x + x];
      }
      mean /= float(size.y);
      for (int y = 0; y < size.y; y++) {
        height_v[y * size.x + x] -= mean;
      }
    }

    Array<float> height(pixel_count);
    float h_min = std::numeric_limits<float>::max();
    float h_max = std::numeric_limits<float>::lowest();
    for (int i = 0; i < pixel_count; i++) {
      height[i] = 0.5f * (height_h[i] + height_v[i]);
      h_min = math::min(h_min, height[i]);
      h_max = math::max(h_max, height[i]);
    }

    const float range = math::max(h_max - h_min, 1e-6f);
    const float h_mid = 0.5f * (h_min + h_max);
    Result output_cpu = this->context().create_result(ResultType::Color);
    output_cpu.allocate_texture(domain, false, ResultStorageType::CPUImage);

    /* Map integrated height to 0–1, then apply Scale as amplitude around 0.5 so the control
     * is a true height multiplier (not canceled by min–max normalize). Scale=1 fills 0–1. */
    parallel_for(size, [&](const int2 texel) {
      const int i = texel.y * size.x + texel.x;
      float h = 0.5f + ((height[i] - h_mid) / range) * scale;
      if (invert) {
        h = 1.0f - h;
      }
      h = math::clamp(h, 0.0f, 1.0f);
      output_cpu.store_pixel(texel, Color(h, h, h, 1.0f));
    });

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
      input_cpu_storage.reset();
    }
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new NormalToHeightOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeNormalToHeight"_ustr);
  ntype.ui_name = "Normal to Height";
  ntype.ui_description =
      "Approximate a height map from a tangent-space normal map by integrating slopes";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_normal_to_height_cc
