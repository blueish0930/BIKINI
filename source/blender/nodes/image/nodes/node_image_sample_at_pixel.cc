/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Image Process: Sample at Pixel — gather Color at integer pixel coordinates.
 *
 * Pixel is Vector2 (PROP_PIXEL). Out-of-bounds samples return zero (load_pixel_zero).
 * Domain follows Pixel when it is not a single value; otherwise compositing domain.
 */

#include <string>

#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"

#include "BLT_translation.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "gpu_shader_create_info.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_sample_at_pixel_cc {

static void node_declare(NodeDeclarationBuilder &b)
{

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .compositor_realization_mode(CompositorInputRealizationMode::None)
      .structure_type(StructureType::Dynamic)
      .description("Texture to sample");
  b.add_output<decl::Color>("Value"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Sampled color at each Pixel coordinate");

  b.add_input<decl::Vector>("Pixel"_ustr)
      .default_value({0.0f, 0.0f})
      .dimensions(2)
      .subtype(PROP_PIXEL)
      .structure_type(StructureType::Dynamic)
      .description("Pixel coordinates (X, Y); floor is used for lookup");
}

using namespace blender::compositor;

/** Decode independent X/Y from Pixel; never expand a 1D scalar to (v,v). */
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
    case ResultType::Float: {
      /* True 1D input: identity fallback (never (v,v) diagonal). */
      return src_texel;
    }
    case ResultType::Int: {
      return src_texel;
    }
    default:
      return src_texel;
  }
}

class SampleAtPixelOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &pixel = this->get_input("Pixel"_ustr);
    if (!pixel.is_single_value()) {
      return pixel.domain();
    }
    return this->context().get_compositing_domain();
  }

  bool execute_gpu()
  {
    const Result &image_in = this->get_input("Image"_ustr);
    const Result &pixel_in = this->get_input("Pixel"_ustr);
    Result &output = this->get_result("Value"_ustr);

    if (pixel_in.is_single_value() && image_in.is_single_value()) {
      const int2 p = pixel_coord_from_result(pixel_in, int2(0));
      const Color value = image_in.load_pixel_zero<Color, true>(p);
      output.allocate_single_value();
      output.set_single_value(value);
      return true;
    }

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

    int img_mode = 0;
    float4 img_const(0.0f, 0.0f, 0.0f, 1.0f);
    if (image_in.is_single_value()) {
      img_mode = 0;
      const Color c = image_in.get_single_value_default<Color>();
      img_const = float4(c.r, c.g, c.b, c.a);
    }
    else {
      switch (image_in.type()) {
        case ResultType::Float:
          img_mode = 2;
          break;
        case ResultType::Float2:
          img_mode = 3;
          break;
        case ResultType::Float3:
          img_mode = 4;
          break;
        default:
          img_mode = 1;
          break;
      }
    }

    const Domain domain = this->compute_domain();
    const int2 out_size = domain.data_size;
    output.allocate_texture(domain);
    const gpu::TextureFormat out_fmt = Result::gpu_texture_format(output.type(),
                                                                  output.precision());

    const std::string key = "sap:" + std::to_string(pixel_mode) + ":" + std::to_string(img_mode) +
                            ":" + std::to_string(int(out_fmt));
    gpu::Shader *shader = gte_cached_compute_shader(key, [&]() -> gpu::Shader * {
      std::string src = "void main()\n{\n"
                        "  ivec2 texel = ivec2(gl_GlobalInvocationID.xy);\n"
                        "  if (texel.x >= out_size.x || texel.y >= out_size.y) { return; }\n";
      if (pixel_mode == 0) {
        src += "  ivec2 p = ivec2(floor(px_const.x), floor(px_const.y));\n";
      }
      else if (pixel_mode == 1) {
        src += "  vec2 pv = texelFetch(px_tx, texel, 0).xy;\n"
               "  ivec2 p = ivec2(floor(pv.x), floor(pv.y));\n";
      }
      else if (pixel_mode == 2) {
        src += "  ivec2 p = texelFetch(px_tx, texel, 0).xy;\n";
      }
      else {
        src += "  ivec2 p = texel;\n";
      }
      if (img_mode == 0) {
        src += "  vec4 val = img_const;\n";
      }
      else {
        src += "  ivec2 img_sz = textureSize(img_tx, 0);\n"
               "  vec4 val = vec4(0.0);\n"
               "  if (p.x >= 0 && p.y >= 0 && p.x < img_sz.x && p.y < img_sz.y) {\n";
        if (img_mode == 2) {
          src += "    float v = texelFetch(img_tx, p, 0).x;\n"
                 "    val = vec4(v, v, v, 1.0);\n";
        }
        else if (img_mode == 3) {
          src += "    vec2 v = texelFetch(img_tx, p, 0).xy;\n"
                 "    val = vec4(v.x, v.y, 0.0, 1.0);\n";
        }
        else if (img_mode == 4) {
          src += "    vec3 v = texelFetch(img_tx, p, 0).xyz;\n"
                 "    val = vec4(v, 1.0);\n";
        }
        else {
          src += "    val = texelFetch(img_tx, p, 0);\n";
        }
        src += "  }\n";
      }
      src += "  imageStore(out_img, texel, val);\n}\n";

      using namespace blender::gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(16, 16);
      info.push_constant(Type::int2_t, "out_size");
      int slot = 0;
      if (pixel_mode == 0) {
        info.push_constant(Type::float2_t, "px_const");
      }
      else if (pixel_mode == 1) {
        info.sampler(slot++, ImageType::Float2D, "px_tx");
      }
      else if (pixel_mode == 2) {
        info.sampler(slot++, ImageType::Int2D, "px_tx");
      }
      if (img_mode == 0) {
        info.push_constant(Type::float4_t, "img_const");
      }
      else {
        info.sampler(slot++, ImageType::Float2D, "img_tx");
      }
      info.image(0, out_fmt, Qualifier::write, ImageReadWriteType::Float2D, "out_img");
      info.compute_source_generated = src;
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    });

    if (!shader) {
      output.reset();
      return false;
    }

    GPU_shader_bind(shader);
    GPU_shader_uniform_2iv(shader, "out_size", out_size);
    if (pixel_mode == 0) {
      GPU_shader_uniform_2fv(shader, "px_const", px_const);
    }
    else if (ELEM(pixel_mode, 1, 2)) {
      pixel_in.bind_as_texture(shader, "px_tx");
    }
    if (img_mode == 0) {
      GPU_shader_uniform_4fv(shader, "img_const", img_const);
    }
    else {
      image_in.bind_as_texture(shader, "img_tx");
    }
    output.bind_as_image(shader, "out_img");
    compute_dispatch_threads_at_least(shader, out_size);
    output.unbind_as_image();
    if (ELEM(pixel_mode, 1, 2)) {
      pixel_in.unbind_as_texture();
    }
    if (img_mode != 0) {
      image_in.unbind_as_texture();
    }
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    return true;
  }

  void execute() override
  {
    if (this->context().use_gpu() && this->execute_gpu()) {
      return;
    }

    const Result &image_in = this->get_input("Image"_ustr);
    const Result &pixel_in = this->get_input("Pixel"_ustr);
    Result &output = this->get_result("Value"_ustr);

    /* GPU textures must be downloaded for CPU gather. */
    Result image_cpu_storage = this->context().create_result(ResultType::Color);
    Result pixel_cpu_storage = this->context().create_result(ResultType::Float2);
    const Result *image = &image_in;
    const Result *pixel = &pixel_in;

    if (this->context().use_gpu()) {
      if (!image_in.is_single_value()) {
        image_cpu_storage = image_in.download_to_cpu();
        image = &image_cpu_storage;
      }
      if (!pixel_in.is_single_value()) {
        pixel_cpu_storage = pixel_in.download_to_cpu();
        pixel = &pixel_cpu_storage;
      }
    }

    if (pixel->is_single_value() && image->is_single_value()) {
      const int2 p = pixel_coord_from_result(*pixel, int2(0));
      const Color value = image->load_pixel_zero<Color, true>(p);
      output.allocate_single_value();
      output.set_single_value(value);
      this->release_temp(image_cpu_storage, pixel_cpu_storage, image_in, pixel_in);
      return;
    }

    const Domain domain = this->compute_domain();
    Result output_cpu = this->context().create_result(ResultType::Color);
    output_cpu.allocate_texture(domain, false, ResultStorageType::CPUImage);

    parallel_for(domain.data_size, [&](const int2 texel) {
      const int2 p = pixel_coord_from_result(*pixel, texel);
      output_cpu.store_pixel(texel, image->load_pixel_zero<Color, true>(p));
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
    this->release_temp(image_cpu_storage, pixel_cpu_storage, image_in, pixel_in);
  }

 private:
  void release_temp(Result &image_cpu,
                    Result &pixel_cpu,
                    const Result &image_in,
                    const Result &pixel_in)
  {
    if (this->context().use_gpu()) {
      if (!image_in.is_single_value()) {
        image_cpu.reset();
      }
      if (!pixel_in.is_single_value()) {
        pixel_cpu.reset();
      }
    }
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new SampleAtPixelOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeSampleAtPixel"_ustr, IMG_NODE_SAMPLE_AT_PIXEL);
  ntype.ui_name = "Sample at Pixel";
  ntype.ui_description = "Sample a color image at integer pixel coordinates";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_sample_at_pixel_cc
