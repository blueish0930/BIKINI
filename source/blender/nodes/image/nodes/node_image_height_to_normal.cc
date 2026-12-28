/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Convert a height (displacement) map into a tangent-space normal map. */

#include <string>

#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "gpu_shader_create_info.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_height_to_normal_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("Height"_ustr)
      .default_value({0.5f, 0.5f, 0.5f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Height map; luminance (or red channel) is used as height");
  b.add_output<decl::Color>("Normal"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Tangent-space normal map (OpenGL-style, RGB = XYZ * 0.5 + 0.5)");

  b.add_input<decl::Float>("Scale"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1000.0f)
      .description(
          "Relative strength on the unit square [0,1]² (not pixel-meter units). "
          "1.0: full black→white height across the plane gives a clear tilt");
  b.add_input<decl::Bool>("Invert"_ustr)
      .default_value(false)
      .description("Invert height before computing normals");
}

using namespace blender::compositor;

static float height_from_color(const Color &c)
{
  /* Rec. 709 luminance. */
  return c.r * 0.2126f + c.g * 0.7152f + c.b * 0.0722f;
}

class HeightToNormalOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    /* Prefer image resolution domain so height gradients are stable. */
    return this->context().get_compositing_domain();
  }

  bool execute_gpu()
  {
    const Result &input = this->get_input("Height"_ustr);
    Result &output = this->get_result("Normal"_ustr);

    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    output.allocate_texture(domain);

    const float scale = this->get_input("Scale"_ustr).get_single_value_default<float>();
    const bool invert = this->get_input("Invert"_ustr).get_single_value_default<bool>();
    const float sign = invert ? -1.0f : 1.0f;
    const float2 scale_uv(0.5f * float(size.x) * scale * sign,
                          0.5f * float(size.y) * scale * sign);

    const gpu::TextureFormat out_fmt = Result::gpu_texture_format(output.type(),
                                                                  output.precision());
    const std::string key = "h2n:" + std::to_string(int(out_fmt));
    gpu::Shader *shader = gte_cached_compute_shader(key, [&]() -> gpu::Shader * {
      using namespace blender::gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(16, 16);
      info.push_constant(Type::int2_t, "out_size");
      info.push_constant(Type::float2_t, "scale_uv");
      info.sampler(0, ImageType::Float2D, "height_tx");
      info.image(0, out_fmt, Qualifier::write, ImageReadWriteType::Float2D, "out_img");
      info.compute_source_generated = R"GLSL(
float luma(vec4 c) { return c.r * 0.2126 + c.g * 0.7152 + c.b * 0.0722; }
void main()
{
  ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
  if (texel.x >= out_size.x || texel.y >= out_size.y) { return; }
  ivec2 in_sz = textureSize(height_tx, 0);
  ivec2 p = clamp(texel, ivec2(0), in_sz - 1);
  float h_l = luma(texelFetch(height_tx, ivec2(max(p.x - 1, 0), p.y), 0));
  float h_r = luma(texelFetch(height_tx, ivec2(min(p.x + 1, in_sz.x - 1), p.y), 0));
  float h_d = luma(texelFetch(height_tx, ivec2(p.x, max(p.y - 1, 0)), 0));
  float h_u = luma(texelFetch(height_tx, ivec2(p.x, min(p.y + 1, in_sz.y - 1)), 0));
  float dx = (h_r - h_l) * scale_uv.x;
  float dy = (h_u - h_d) * scale_uv.y;
  vec3 n = normalize(vec3(-dx, -dy, 1.0));
  imageStore(out_img, texel, vec4(n * 0.5 + 0.5, 1.0));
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
    GPU_shader_uniform_2fv(shader, "scale_uv", scale_uv);
    input.bind_as_texture(shader, "height_tx");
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
    const Result &input = this->get_input("Height"_ustr);
    Result &output = this->get_result("Normal"_ustr);

    if (input.is_single_value()) {
      /* Flat height → flat normal pointing up. */
      output.allocate_single_value();
      output.set_single_value(Color(0.5f, 0.5f, 1.0f, 1.0f));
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
    Result output_cpu = this->context().create_result(ResultType::Color);
    output_cpu.allocate_texture(domain, false, ResultStorageType::CPUImage);

    const float scale = this->get_input("Scale"_ustr).get_single_value_default<float>();
    const bool invert = this->get_input("Invert"_ustr).get_single_value_default<bool>();
    const float sign = invert ? -1.0f : 1.0f;
    const int2 size = domain.data_size;
    /* Unit-square [0,1]² gradients: neighbor spacing is 1/size, so
     * ∂h/∂u = (h_r-h_l)/(2/size.x) = (h_r-h_l)*0.5*size.x. Scale is relative strength
     * on that plane (not treating pixels as meters). */
    const float scale_u = 0.5f * float(size.x) * scale * sign;
    const float scale_v = 0.5f * float(size.y) * scale * sign;

    parallel_for(size, [&](const int2 texel) {
      const int2 left = int2(math::max(texel.x - 1, 0), texel.y);
      const int2 right = int2(math::min(texel.x + 1, size.x - 1), texel.y);
      const int2 down = int2(texel.x, math::max(texel.y - 1, 0));
      const int2 up = int2(texel.x, math::min(texel.y + 1, size.y - 1));

      const float h_l = height_from_color(input_cpu->load_pixel<Color>(left));
      const float h_r = height_from_color(input_cpu->load_pixel<Color>(right));
      const float h_d = height_from_color(input_cpu->load_pixel<Color>(down));
      const float h_u = height_from_color(input_cpu->load_pixel<Color>(up));

      const float dx = (h_r - h_l) * scale_u;
      const float dy = (h_u - h_d) * scale_v;

      /* OpenGL tangent normal: (-dH/du, -dH/dv, 1). */
      float3 n = math::normalize(float3(-dx, -dy, 1.0f));
      output_cpu.store_pixel(
          texel, Color(n.x * 0.5f + 0.5f, n.y * 0.5f + 0.5f, n.z * 0.5f + 0.5f, 1.0f));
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
  return new HeightToNormalOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeHeightToNormal"_ustr);
  ntype.ui_name = "Height to Normal";
  ntype.ui_description =
      "Convert a height/displacement map into a tangent-space normal map using central "
      "differences";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_height_to_normal_cc
