/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <string>

#include "BLI_math_vector_types.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "gpu_shader_create_info.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_divergence_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Vector>("Vector"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("2D or 3D vector field; only X and Y are used for divergence");
  b.add_output<decl::Float>("Divergence"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("∂Vx/∂x + ∂Vy/∂y via central differences (pixel spacing 1)");
}

using namespace blender::compositor;

/** Read 2D velocity (X,Y) from common compositor vector encodings. */
static float2 load_vector_xy(const Result &input, const int2 texel)
{
  switch (input.type()) {
    case ResultType::Float2:
      return input.load_pixel<float2>(texel);
    case ResultType::Float3: {
      const float3 v = input.load_pixel<float3>(texel);
      return float2(v.x, v.y);
    }
    case ResultType::Float4: {
      const float4 v = input.load_pixel<float4>(texel);
      return float2(v.x, v.y);
    }
    case ResultType::Color: {
      const Color c = input.load_pixel<Color>(texel);
      return float2(c.r, c.g);
    }
    case ResultType::Float: {
      /* Degenerate: treat as 1D field on X only. */
      const float v = input.load_pixel<float>(texel);
      return float2(v, 0.0f);
    }
    default:
      return float2(0.0f);
  }
}

class DivergenceOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  bool execute_gpu()
  {
    const Result &input = this->get_input("Vector"_ustr);
    Result &output = this->get_result("Divergence"_ustr);
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    output.allocate_texture(domain);

    const bool is_1d = (input.type() == ResultType::Float);
    const gpu::TextureFormat out_fmt = Result::gpu_texture_format(output.type(),
                                                                  output.precision());
    const std::string key = "div:" + std::to_string(is_1d ? 1 : 2) + ":" +
                            std::to_string(int(out_fmt));
    gpu::Shader *shader = gte_cached_compute_shader(key, [&]() -> gpu::Shader * {
      using namespace blender::gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(16, 16);
      info.push_constant(Type::int2_t, "out_size");
      info.sampler(0, ImageType::Float2D, "vec_tx");
      info.image(0, out_fmt, Qualifier::write, ImageReadWriteType::Float2D, "out_img");
      std::string src = "void main()\n{\n"
                        "  ivec2 texel = ivec2(gl_GlobalInvocationID.xy);\n"
                        "  if (texel.x >= out_size.x || texel.y >= out_size.y) { return; }\n"
                        "  ivec2 left = ivec2(max(texel.x - 1, 0), texel.y);\n"
                        "  ivec2 right = ivec2(min(texel.x + 1, out_size.x - 1), texel.y);\n"
                        "  ivec2 down = ivec2(texel.x, max(texel.y - 1, 0));\n"
                        "  ivec2 up = ivec2(texel.x, min(texel.y + 1, out_size.y - 1));\n"
                        "  float vx_r = texelFetch(vec_tx, right, 0).x;\n"
                        "  float vx_l = texelFetch(vec_tx, left, 0).x;\n"
                        "  float dx = (right.x != left.x) ? (vx_r - vx_l) / float(right.x - left.x) : 0.0;\n";
      if (is_1d) {
        src += "  float dy = 0.0;\n";
      }
      else {
        src += "  float vy_u = texelFetch(vec_tx, up, 0).y;\n"
               "  float vy_d = texelFetch(vec_tx, down, 0).y;\n"
               "  float dy = (up.y != down.y) ? (vy_u - vy_d) / float(up.y - down.y) : 0.0;\n";
      }
      src += "  float d = dx + dy;\n"
             "  imageStore(out_img, texel, vec4(d, d, d, 1.0));\n}\n";
      info.compute_source_generated = src;
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    });
    if (!shader) {
      output.reset();
      return false;
    }

    GPU_shader_bind(shader);
    GPU_shader_uniform_2iv(shader, "out_size", size);
    input.bind_as_texture(shader, "vec_tx");
    output.bind_as_image(shader, "out_img");
    compute_dispatch_threads_at_least(shader, size);
    output.unbind_as_image();
    input.unbind_as_texture();
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    return true;
  }

  void execute() override
  {
    const Result &input = this->get_input("Vector"_ustr);
    Result &output = this->get_result("Divergence"_ustr);

    if (input.is_single_value()) {
      /* Constant field → zero divergence. */
      output.allocate_single_value();
      output.set_single_value(0.0f);
      return;
    }

    if (this->context().use_gpu() && this->execute_gpu()) {
      return;
    }

    /* CPU finite differences need a CPU buffer. GPU Image Process paths must download first
     * (same pattern as Height to Normal / Histogram); reading GPU results as CPU yields zeros. */
    Result input_cpu_storage = this->context().create_result(input.type());
    const Result *input_cpu = &input;
    if (this->context().use_gpu()) {
      input_cpu_storage = input.download_to_cpu();
      input_cpu = &input_cpu_storage;
    }

    const Domain domain = this->compute_domain();
    Result output_cpu = this->context().create_result(ResultType::Float);
    output_cpu.allocate_texture(domain, false, ResultStorageType::CPUImage);

    const int2 size = domain.data_size;
    parallel_for(size, [&](const int2 texel) {
      /* Clamp-to-edge neighbors; spacing = 1 pixel → central difference / 2. */
      const int2 left(math::max(texel.x - 1, 0), texel.y);
      const int2 right(math::min(texel.x + 1, size.x - 1), texel.y);
      const int2 down(texel.x, math::max(texel.y - 1, 0));
      const int2 up(texel.x, math::min(texel.y + 1, size.y - 1));

      const float2 v_right = load_vector_xy(*input_cpu, right);
      const float2 v_left = load_vector_xy(*input_cpu, left);
      const float2 v_up = load_vector_xy(*input_cpu, up);
      const float2 v_down = load_vector_xy(*input_cpu, down);

      /* When clamped to a single neighbor (border), fall back to one-sided difference. */
      const float dx = (right.x != left.x) ? (v_right.x - v_left.x) / float(right.x - left.x) :
                                             0.0f;
      const float dy = (up.y != down.y) ? (v_up.y - v_down.y) / float(up.y - down.y) : 0.0f;
      const float divergence = dx + dy;

      output_cpu.store_pixel(texel, divergence);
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
  return new DivergenceOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeDivergence"_ustr);
  ntype.ui_name = "Divergence";
  ntype.ui_description =
      "Compute 2D divergence of a vector field (∂Vx/∂x + ∂Vy/∂y) with central differences";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_divergence_cc
