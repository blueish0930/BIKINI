/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Image Process: Extrapolate Pixels — unified pixel/island extrapolation combining O(log N) GPU
 * Jump Flooding Algorithm (Nearest/Voronoi) with Smooth and Linear iterative boundary bleed. */

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"

#include "BLT_translation.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"
#include "GPU_texture.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "gpu_shader_create_info.hh"

#include "NOD_menu_value.hh"
#include "RNA_types.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_extrapolate_pixels_cc {

enum class ExtrapolateMode : int {
  Nearest = 0,
  Smooth = 1,
  Linear = 2,
};

static const EnumPropertyItem mode_items[] = {
    {int(ExtrapolateMode::Nearest),
     "NEAREST",
     0,
     N_("Nearest"),
     N_("Fast O(log N) GPU Voronoi nearest-seed padding (crisp island boundaries)")},
    {int(ExtrapolateMode::Smooth),
     "SMOOTH",
     0,
     N_("Smooth"),
     N_("Bleed valid values outward using distance-weighted averaging")},
    {int(ExtrapolateMode::Linear),
     "LINEAR",
     0,
     N_("Linear"),
     N_("Extrapolate values linearly along the local boundary gradient")},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_output<decl::Color>("Result"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Image with extrapolated pixels");

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Input image whose valid pixels or islands are extrapolated outward");
  b.add_input<decl::Float>("Mask"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .structure_type(StructureType::Dynamic)
      .description("Valid region mask (> 0.5 = valid; when unlinked/1.0, detects seeds automatically)");
  b.add_input<decl::Menu>("Mode"_ustr)
      .default_value(ExtrapolateMode::Nearest)
      .static_items(mode_items)
      .structure_type(StructureType::Single)
      .description("Extrapolation method: Nearest (JFA Voronoi), Smooth, or Linear");
  b.add_input<decl::Int>("Distance"_ustr)
      .default_value(16)
      .min(0)
      .max(4096)
      .structure_type(StructureType::Single)
      .description("Maximum number of pixels to extrapolate outward");
  b.add_input<decl::Float>("Threshold"_ustr)
      .default_value(0.001f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .structure_type(StructureType::Single)
      .description("Auto-seed threshold when Mask is unlinked (pixels above threshold are valid)");
}

using namespace blender::compositor;

class ExtrapolatePixelsOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &img = this->get_input("Image"_ustr);
    if (!img.is_single_value()) {
      return img.domain();
    }
    const Result &mask = this->get_input("Mask"_ustr);
    if (!mask.is_single_value()) {
      return mask.domain();
    }
    return this->context().get_compositing_domain();
  }

  static void gpu_barrier()
  {
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH |
                       GPU_BARRIER_TEXTURE_UPDATE);
  }

  void execute() override
  {
    Result &output = this->get_result("Result"_ustr);
    if (!this->is_result_needed("Result"_ustr)) {
      return;
    }

    const Result &img = this->get_input("Image"_ustr);
    const int distance = math::clamp(
        this->get_input("Distance"_ustr).get_single_value_default<int>(), 0, 4096);
    if (img.is_single_value() || distance <= 0) {
      output.share_data(img);
      return;
    }

    const int mode = this->get_input("Mode"_ustr).get_single_value_default<MenuValue>().value;

    if (this->context().use_gpu()) {
      if (mode == int(ExtrapolateMode::Nearest)) {
        if (this->execute_gpu_jfa(distance)) {
          return;
        }
      }
      if (GPU_shader_create_info_get("compositor_extrapolate_boundaries") != nullptr) {
        gpu::Shader *shader = this->context().get_shader("compositor_extrapolate_boundaries");
        if (shader != nullptr) {
          this->execute_gpu_iterative(shader, math::min(distance, 512), mode);
          return;
        }
      }
    }
    this->execute_cpu(math::min(distance, 512), mode);
  }

  bool execute_gpu_jfa(const int distance)
  {
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    if (size.x <= 0 || size.y <= 0) {
      return false;
    }

    const Result &img_in = this->get_input("Image"_ustr);
    const Result &mask_in = this->get_input("Mask"_ustr);
    const float threshold = math::max(
        0.0f, this->get_input("Threshold"_ustr).get_single_value_default<float>());
    const bool use_auto_mask = mask_in.is_single_value() &&
                               (mask_in.get_single_value_default<float>() >= 0.999f);

    Result &output = this->get_result("Result"_ustr);
    output.allocate_texture(domain);
    const gpu::TextureFormat out_fmt = Result::gpu_texture_format(output.type(),
                                                                  output.precision());

    gpu::Shader *init_sh = gte_cached_compute_shader("extrap_px_jfa_init", []() -> gpu::Shader * {
      using namespace blender::gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(16, 16);
      info.push_constant(Type::int2_t, "sz");
      info.push_constant(Type::float_t, "thresh");
      info.push_constant(Type::int_t, "use_auto");
      info.sampler(0, ImageType::Float2D, "in_tx");
      info.sampler(1, ImageType::Float2D, "mask_tx");
      info.storage_buf(0, Qualifier::write, "int", "seeds[]");
      info.compute_source_generated = R"GLSL(
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= sz.x || p.y >= sz.y) { return; }
  vec4 c = texelFetch(in_tx, p, 0);
  bool valid = false;
  if (use_auto != 0) {
    float peak = max(c.r, max(c.g, c.b)) * c.a;
    valid = (peak > thresh) || (c.a > thresh && c.a < 0.999);
  }
  else {
    ivec2 msz = textureSize(mask_tx, 0);
    ivec2 mp = clamp(p, ivec2(0), max(msz - ivec2(1), ivec2(0)));
    valid = texelFetch(mask_tx, mp, 0).x > 0.5;
  }
  int idx = (p.y * sz.x + p.x) * 2;
  if (valid) {
    seeds[idx] = p.x;
    seeds[idx + 1] = p.y;
  }
  else {
    seeds[idx] = -1;
    seeds[idx + 1] = -1;
  }
}
)GLSL";
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    });

    gpu::Shader *jfa_sh = gte_cached_compute_shader("extrap_px_jfa_step", []() -> gpu::Shader * {
      using namespace blender::gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(16, 16);
      info.push_constant(Type::int2_t, "sz");
      info.push_constant(Type::int_t, "jump");
      info.storage_buf(0, Qualifier::read, "int", "src_seeds[]");
      info.storage_buf(1, Qualifier::write, "int", "dst_seeds[]");
      info.compute_source_generated = R"GLSL(
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= sz.x || p.y >= sz.y) { return; }
  int base = (p.y * sz.x + p.x) * 2;
  ivec2 best = ivec2(src_seeds[base], src_seeds[base + 1]);
  vec2 fp = vec2(p);
  float best_d = (best.x < 0) ? 1e30 : dot(fp - vec2(best), fp - vec2(best));
  for (int oy = -1; oy <= 1; oy++) {
    for (int ox = -1; ox <= 1; ox++) {
      if (ox == 0 && oy == 0) { continue; }
      ivec2 nb = p + ivec2(ox * jump, oy * jump);
      if (nb.x < 0 || nb.y < 0 || nb.x >= sz.x || nb.y >= sz.y) { continue; }
      int nidx = (nb.y * sz.x + nb.x) * 2;
      ivec2 cand = ivec2(src_seeds[nidx], src_seeds[nidx + 1]);
      if (cand.x < 0) { continue; }
      vec2 diff = fp - vec2(cand);
      float d = dot(diff, diff);
      if (d < best_d) {
        best_d = d;
        best = cand;
      }
    }
  }
  dst_seeds[base] = best.x;
  dst_seeds[base + 1] = best.y;
}
)GLSL";
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    });

    const std::string res_key = "extrap_px_jfa_res:" + std::to_string(int(out_fmt));
    gpu::Shader *res_sh = gte_cached_compute_shader(res_key, [&]() -> gpu::Shader * {
      using namespace blender::gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(16, 16);
      info.push_constant(Type::int2_t, "sz");
      info.push_constant(Type::float_t, "max_d2");
      info.sampler(0, ImageType::Float2D, "in_tx");
      info.storage_buf(0, Qualifier::read, "int", "seeds[]");
      info.image(0, out_fmt, Qualifier::write, ImageReadWriteType::Float2D, "out_img");
      info.compute_source_generated = R"GLSL(
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= sz.x || p.y >= sz.y) { return; }
  int base = (p.y * sz.x + p.x) * 2;
  ivec2 seed = ivec2(seeds[base], seeds[base + 1]);
  if (seed.x < 0) {
    imageStore(out_img, p, texelFetch(in_tx, p, 0));
    return;
  }
  vec2 diff = vec2(p - seed);
  if (dot(diff, diff) <= max_d2) {
    imageStore(out_img, p, texelFetch(in_tx, seed, 0));
  }
  else {
    imageStore(out_img, p, texelFetch(in_tx, p, 0));
  }
}
)GLSL";
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    });

    if (!init_sh || !jfa_sh || !res_sh) {
      output.reset();
      return false;
    }

    Result dummy_mask = this->context().create_result(ResultType::Float);
    const Result *mask_tex = &mask_in;
    if (mask_in.is_single_value()) {
      dummy_mask.allocate_texture(Domain(int2(1)));
      const float m = mask_in.get_single_value_default<float>();
      GPU_texture_clear(dummy_mask, GPU_DATA_FLOAT, &m);
      mask_tex = &dummy_mask;
    }

    const size_t bytes = size_t(size.x) * size_t(size.y) * 2 * sizeof(int32_t);
    gpu::StorageBuf *ssbo_a = GPU_storagebuf_create_ex(
        bytes, nullptr, GPU_USAGE_DEVICE_ONLY, "extrap_px_a");
    gpu::StorageBuf *ssbo_b = GPU_storagebuf_create_ex(
        bytes, nullptr, GPU_USAGE_DEVICE_ONLY, "extrap_px_b");

    GPU_shader_bind(init_sh);
    GPU_shader_uniform_2iv(init_sh, "sz", size);
    GPU_shader_uniform_1f(init_sh, "thresh", threshold);
    GPU_shader_uniform_1i(init_sh, "use_auto", use_auto_mask ? 1 : 0);
    img_in.bind_as_texture(init_sh, "in_tx");
    mask_tex->bind_as_texture(init_sh, "mask_tx");
    GPU_storagebuf_bind(ssbo_a, 0);
    compute_dispatch_threads_at_least(init_sh, size);
    GPU_storagebuf_unbind(ssbo_a);
    img_in.unbind_as_texture();
    mask_tex->unbind_as_texture();
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

    int jump = 1;
    while (jump < math::max(size.x, size.y)) {
      jump *= 2;
    }
    jump /= 2;

    gpu::StorageBuf *curr = ssbo_a;
    gpu::StorageBuf *next = ssbo_b;
    if (jump >= 1) {
      GPU_shader_bind(jfa_sh);
      GPU_shader_uniform_2iv(jfa_sh, "sz", size);
      while (jump >= 1) {
        GPU_shader_uniform_1i(jfa_sh, "jump", jump);
        GPU_storagebuf_bind(curr, 0);
        GPU_storagebuf_bind(next, 1);
        compute_dispatch_threads_at_least(jfa_sh, size);
        GPU_storagebuf_unbind(curr);
        GPU_storagebuf_unbind(next);
        GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
        std::swap(curr, next);
        jump /= 2;
      }
      GPU_shader_unbind();
    }

    GPU_shader_bind(res_sh);
    GPU_shader_uniform_2iv(res_sh, "sz", size);
    GPU_shader_uniform_1f(res_sh, "max_d2", float(distance) * float(distance));
    img_in.bind_as_texture(res_sh, "in_tx");
    GPU_storagebuf_bind(curr, 0);
    output.bind_as_image(res_sh, "out_img");
    compute_dispatch_threads_at_least(res_sh, size);
    output.unbind_as_image();
    GPU_storagebuf_unbind(curr);
    img_in.unbind_as_texture();
    GPU_shader_unbind();
    gpu_barrier();

    GPU_storagebuf_free(ssbo_a);
    GPU_storagebuf_free(ssbo_b);
    if (mask_in.is_single_value()) {
      dummy_mask.reset();
    }
    return true;
  }

  void execute_gpu_iterative(gpu::Shader *shader, const int distance, const int mode)
  {
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;

    const Result &img_in = this->get_input("Image"_ustr);
    const Result &mask_in = this->get_input("Mask"_ustr);
    const bool use_alpha_mask = mask_in.is_single_value() &&
                                (mask_in.get_single_value_default<float>() >= 0.999f);

    Result dummy_mask = this->context().create_result(ResultType::Float);
    const Result *mask_tex = &mask_in;
    if (mask_in.is_single_value()) {
      dummy_mask.allocate_texture(Domain(int2(1)));
      const float m = mask_in.get_single_value_default<float>();
      GPU_texture_clear(dummy_mask, GPU_DATA_FLOAT, &m);
      mask_tex = &dummy_mask;
    }

    Result col_buf0 = this->context().create_result(ResultType::Color);
    Result col_buf1 = this->context().create_result(ResultType::Color);
    Result val_buf0 = this->context().create_result(ResultType::Float);
    Result val_buf1 = this->context().create_result(ResultType::Float);
    col_buf0.allocate_texture(domain);
    col_buf1.allocate_texture(domain);
    val_buf0.allocate_texture(domain);
    val_buf1.allocate_texture(domain);

    Result *col_a = &col_buf0;
    Result *col_b = &col_buf1;
    Result *val_a = &val_buf0;
    Result *val_b = &val_buf1;

    auto dispatch = [&](const int pass_mode,
                        const Result &src_c,
                        const Result &src_v,
                        Result &dst_c,
                        Result &dst_v) {
      GPU_shader_bind(shader);
      GPU_shader_uniform_2iv(shader, "domain_size", size);
      GPU_shader_uniform_1i(shader, "pass_mode", pass_mode);
      GPU_shader_uniform_1i(shader, "extrap_mode", mode);
      GPU_shader_uniform_1i(shader, "use_alpha_mask", use_alpha_mask ? 1 : 0);

      src_c.bind_as_texture(shader, "src_tx");
      src_v.bind_as_texture(shader, "valid_tx");
      dst_c.bind_as_image(shader, "output_img");
      dst_v.bind_as_image(shader, "valid_out_img");

      compute_dispatch_threads_at_least(shader, size);

      src_c.unbind_as_texture();
      src_v.unbind_as_texture();
      dst_c.unbind_as_image();
      dst_v.unbind_as_image();
      GPU_shader_unbind();
      gpu_barrier();
    };

    dispatch(0, img_in, *mask_tex, *col_a, *val_a);

    for (int i = 0; i < distance; i++) {
      dispatch(1, *col_a, *val_a, *col_b, *val_b);
      std::swap(col_a, col_b);
      std::swap(val_a, val_b);
    }

    Result &output = this->get_result("Result"_ustr);
    output.share_data(*col_a);

    col_buf0.reset();
    col_buf1.reset();
    val_buf0.reset();
    val_buf1.reset();
    if (mask_in.is_single_value()) {
      dummy_mask.reset();
    }
  }

  void execute_cpu(const int distance, const int mode)
  {
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    const int count = size.x * size.y;

    const Result &img_in = this->get_input("Image"_ustr);
    const Result &mask_in = this->get_input("Mask"_ustr);
    const float threshold = math::max(
        0.0f, this->get_input("Threshold"_ustr).get_single_value_default<float>());
    const bool use_auto_mask = mask_in.is_single_value() &&
                               (mask_in.get_single_value_default<float>() >= 0.999f);

    std::vector<float4> col_a(count), col_b(count);
    std::vector<uint8_t> val_a(count, 0), val_b(count, 0);

    for (int y = 0; y < size.y; y++) {
      for (int x = 0; x < size.x; x++) {
        const int idx = y * size.x + x;
        const int2 p(x, y);
        const float4 c = float4(img_in.load_pixel_extended<Color>(p));
        col_a[idx] = c;
        if (use_auto_mask) {
          const float peak = math::max(c.x, math::max(c.y, c.z)) * c.w;
          val_a[idx] = (peak > threshold || (c.w > threshold && c.w < 0.999f)) ? 1 : 0;
        }
        else {
          val_a[idx] = mask_in.load_pixel_extended<float>(p) > 0.5f ? 1 : 0;
        }
      }
    }

    for (int step = 0; step < distance; step++) {
      parallel_for(size, [&](const int2 p) {
        const int idx = p.y * size.x + p.x;
        if (val_a[idx]) {
          col_b[idx] = col_a[idx];
          val_b[idx] = 1;
          return;
        }
        float4 sum_c(0.0f);
        float sum_w = 0.0f;
        float4 best_c = col_a[idx];
        float best_d = 1e9f;
        for (int dy = -1; dy <= 1; dy++) {
          for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) {
              continue;
            }
            const int nx = p.x + dx;
            const int ny = p.y + dy;
            if (nx < 0 || nx >= size.x || ny < 0 || ny >= size.y) {
              continue;
            }
            const int nidx = ny * size.x + nx;
            if (!val_a[nidx]) {
              continue;
            }
            const float d = std::sqrt(float(dx * dx + dy * dy));
            const float w = 1.0f / d;
            if (mode == 0) {
              if (d < best_d) {
                best_d = d;
                best_c = col_a[nidx];
              }
              sum_w += 1.0f;
            }
            else {
              float4 pred = col_a[nidx];
              if (mode == 2) {
                const int nx2 = nx + dx;
                const int ny2 = ny + dy;
                if (nx2 >= 0 && nx2 < size.x && ny2 >= 0 && ny2 < size.y &&
                    val_a[ny2 * size.x + nx2])
                {
                  pred = col_a[nidx] + 0.5f * (col_a[nidx] - col_a[ny2 * size.x + nx2]);
                }
              }
              sum_c += pred * w;
              sum_w += w;
            }
          }
        }
        if (sum_w > 0.0f) {
          col_b[idx] = (mode == 0) ? best_c : (sum_c / sum_w);
          val_b[idx] = 1;
        }
        else {
          col_b[idx] = col_a[idx];
          val_b[idx] = 0;
        }
      });
      std::swap(col_a, col_b);
      std::swap(val_a, val_b);
    }

    Result &output = this->get_result("Result"_ustr);
    output.allocate_texture(domain);
    parallel_for(size, [&](const int2 p) {
      output.store_pixel(p, Color(col_a[p.y * size.x + p.x]));
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new ExtrapolatePixelsOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeExtrapolatePixels"_ustr);
  ntype.ui_name = "Extrapolate Pixels";
  ntype.ui_description =
      "Extrapolate valid pixels or islands outward via GPU JFA Voronoi (Nearest), Smooth, or "
      "Linear dilation";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_extrapolate_pixels_cc
