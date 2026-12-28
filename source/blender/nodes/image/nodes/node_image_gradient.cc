/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <string>

#include "BLI_math_vector_types.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "gpu_shader_create_info.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_gradient_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("Image"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Image whose luminance gradient is computed");
  b.add_output<decl::Vector>("Gradient"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("2D gradient (X, Y) from central differences of luminance");
}

using namespace blender::compositor;

class GradientOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input = this->get_input("Image"_ustr);
    if (input.is_single_value()) {
      Result &output = this->get_result("Gradient"_ustr);
      output.allocate_single_value();
      output.set_single_value(float3(0.0f));
      return;
    }

    if (this->context().use_gpu() && this->execute_gpu()) {
      return;
    }
    this->execute_cpu();
  }

  bool execute_gpu()
  {
    const Result &input = this->get_input("Image"_ustr);
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    Result &output = this->get_result("Gradient"_ustr);
    output.allocate_texture(domain);

    const gpu::TextureFormat out_fmt = Result::gpu_texture_format(output.type(),
                                                                  output.precision());
    const std::string key = "grad:" + std::to_string(int(out_fmt));
    gpu::Shader *shader = gte_cached_compute_shader(key, [&]() -> gpu::Shader * {
      using namespace blender::gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(16, 16);
      info.push_constant(Type::int2_t, "out_size");
      info.sampler(0, ImageType::Float2D, "img_tx");
      info.image(0, out_fmt, Qualifier::write, ImageReadWriteType::Float2D, "out_img");
      info.compute_source_generated = R"GLSL(
float luma(vec4 c) { return c.r * 0.2126 + c.g * 0.7152 + c.b * 0.0722; }
void main()
{
  ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
  if (texel.x >= out_size.x || texel.y >= out_size.y) { return; }
  float l_l = luma(texelFetch(img_tx, ivec2(max(texel.x - 1, 0), texel.y), 0));
  float l_r = luma(texelFetch(img_tx, ivec2(min(texel.x + 1, out_size.x - 1), texel.y), 0));
  float l_d = luma(texelFetch(img_tx, ivec2(texel.x, max(texel.y - 1, 0)), 0));
  float l_u = luma(texelFetch(img_tx, ivec2(texel.x, min(texel.y + 1, out_size.y - 1)), 0));
  imageStore(out_img, texel, vec4(l_r - l_l, l_u - l_d, 0.0, 1.0));
}
)GLSL";
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    });
    if (!shader) {
      output.reset();
      return false;
    }

    GPU_shader_bind(shader);
    GPU_shader_uniform_2iv(shader, "out_size", size);
    input.bind_as_texture(shader, "img_tx");
    output.bind_as_image(shader, "out_img");
    compute_dispatch_threads_at_least(shader, size);
    output.unbind_as_image();
    input.unbind_as_texture();
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    return true;
  }

  void execute_cpu()
  {
    const Result &input = get_input("Image"_ustr);
    const Domain domain = compute_domain();
    Result &output = get_result("Gradient"_ustr);
    output.allocate_texture(domain);

    const int2 size = domain.data_size;
    parallel_for(domain.data_size, [&](const int2 texel) {
      /* Central differences for gradient. */
      int2 left = texel;
      left.x = math::max(0, texel.x - 1);
      int2 right = texel;
      right.x = math::min(size.x - 1, texel.x + 1);
      int2 down = texel;
      down.y = math::max(0, texel.y - 1);
      int2 up = texel;
      up.y = math::min(size.y - 1, texel.y + 1);

      /* Compute gradient using luminance. */
      auto luminance = [](const Color &c) {
        return c.r * 0.2126f + c.g * 0.7152f + c.b * 0.0722f;
      };

      const float x_grad = luminance(input.load_pixel<Color>(right)) -
                           luminance(input.load_pixel<Color>(left));
      const float y_grad = luminance(input.load_pixel<Color>(up)) -
                           luminance(input.load_pixel<Color>(down));

      output.store_pixel(texel, float3(x_grad, y_grad, 0.0f));
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new GradientOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeGradient"_ustr);
  ntype.ui_name = "Gradient";
  ntype.ui_description = "Compute the 2D image gradient using central differences";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_gradient_cc
