/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>

#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "BLT_translation.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_filter_frequencies_cc {

enum class FrequencyFilterMode : int {
  LowPass = 0,
  HighPass = 1,
  BandPass = 2,
  Notch = 3,
};

static const EnumPropertyItem filter_mode_items[] = {
    {int(FrequencyFilterMode::LowPass),
     "LOW_PASS",
     0,
     N_("Low Pass"),
     N_("Keep frequencies below Cutoff Low")},
    {int(FrequencyFilterMode::HighPass),
     "HIGH_PASS",
     0,
     N_("High Pass"),
     N_("Keep frequencies above Cutoff Low")},
    {int(FrequencyFilterMode::BandPass),
     "BAND_PASS",
     0,
     N_("Band Pass"),
     N_("Keep frequencies between Cutoff Low and Cutoff High")},
    {int(FrequencyFilterMode::Notch),
     "NOTCH",
     0,
     N_("Notch"),
     N_("Reject frequencies between Cutoff Low and Cutoff High")},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Input image to filter in frequency domain");
  b.add_output<decl::Color>("Image"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .description("Frequency-filtered output image");

  b.add_input<decl::Menu>("Mode"_ustr)
      .default_value(FrequencyFilterMode::LowPass)
      .static_items(filter_mode_items)
      .structure_type(StructureType::Single)
      .description("Frequency filter response type");
  b.add_input<decl::Float>("Cutoff Low"_ustr)
      .default_value(0.25f)
      .min(0.0f)
      .max(1.5f)
      .structure_type(StructureType::Single)
      .description("Primary / lower normalized frequency cutoff (0 = DC, 1 = Nyquist)");
  b.add_input<decl::Float>("Cutoff High"_ustr)
      .default_value(0.6f)
      .min(0.0f)
      .max(1.5f)
      .structure_type(StructureType::Single)
      .description("Upper normalized frequency cutoff for Band Pass and Notch modes");
  b.add_input<decl::Float>("Roll-off"_ustr)
      .default_value(0.05f)
      .min(0.0f)
      .max(1.0f)
      .structure_type(StructureType::Single)
      .description("Smooth transition width around cutoff frequencies");
}

using namespace blender::compositor;

static int next_pow2(const int v)
{
  int p = 1;
  while (p < v && p < 4096) {
    p <<= 1;
  }
  return p;
}

static int log2_int(int v)
{
  int bits = 0;
  while (v > 1) {
    v >>= 1;
    bits++;
  }
  return bits;
}

class FilterFrequenciesOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &src = this->get_input("Image"_ustr);
    if (!src.is_single_value() && src.is_allocated()) {
      return src.domain();
    }
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    Result &output = this->get_result("Image"_ustr);
    if (!this->is_result_needed("Image"_ustr)) {
      return;
    }

    const Result &src = this->get_input("Image"_ustr);
    if (src.is_single_value()) {
      const int mode = this->get_input("Mode"_ustr).get_single_value_default<MenuValue>().value;
      const Color c = src.get_single_value<Color>();
      output.allocate_single_value();
      if (mode == int(FrequencyFilterMode::HighPass) ||
          mode == int(FrequencyFilterMode::BandPass))
      {
        output.set_single_value(Color(0.0f, 0.0f, 0.0f, c.a));
      }
      else {
        output.set_single_value(c);
      }
      return;
    }

    if (this->context().use_gpu()) {
      this->execute_gpu();
    }
    else {
      this->execute_cpu();
    }
  }

  void run_2d_fft_gpu(gpu::Shader *butterfly_shader,
                      Result &buf_a,
                      Result &buf_b,
                      const int2 fft_size,
                      const float fft_sign,
                      Result *&current_out)
  {
    const int stages_x = log2_int(fft_size.x);
    const int stages_y = log2_int(fft_size.y);
    Result *in_buf = &buf_a;
    Result *out_buf = &buf_b;

    auto run_axis = [&](const int stages, const int axis_y) {
      for (int s = 0; s < stages; s++) {
        GPU_shader_bind(butterfly_shader);
        GPU_shader_uniform_2iv(butterfly_shader, "fft_size", fft_size);
        GPU_shader_uniform_1i(butterfly_shader, "stage_idx", s);
        GPU_shader_uniform_1i(butterfly_shader, "axis_y", axis_y);
        GPU_shader_uniform_1f(butterfly_shader, "fft_sign", fft_sign);

        in_buf->bind_as_texture(butterfly_shader, "fft_in_tx");
        out_buf->bind_as_image(butterfly_shader, "fft_out_img");
        compute_dispatch_threads_at_least(butterfly_shader, fft_size);
        in_buf->unbind_as_texture();
        out_buf->unbind_as_image();
        GPU_shader_unbind();
        GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
        std::swap(in_buf, out_buf);
      }
    };

    run_axis(stages_x, 0);
    run_axis(stages_y, 1);
    current_out = in_buf;
  }

  void execute_gpu()
  {
    const Domain domain = this->compute_domain();
    const int2 src_size = domain.data_size;
    const int2 fft_size(next_pow2(src_size.x), next_pow2(src_size.y));
    const Domain fft_domain(fft_size);

    const int filter_mode = this->get_input("Mode"_ustr).get_single_value_default<MenuValue>().value;
    const float cutoff_low = this->get_input("Cutoff Low"_ustr).get_single_value_default<float>();
    const float cutoff_high = this->get_input("Cutoff High"_ustr).get_single_value_default<float>();
    const float rolloff = this->get_input("Roll-off"_ustr).get_single_value_default<float>();

    gpu::Shader *pack_shader = this->context().get_shader("compositor_filter_frequencies_pack");
    gpu::Shader *butterfly_shader = this->context().get_shader(
        "compositor_filter_frequencies_butterfly");
    gpu::Shader *mask_shader = this->context().get_shader("compositor_filter_frequencies_mask");
    gpu::Shader *unpack_shader = this->context().get_shader(
        "compositor_filter_frequencies_unpack");

    const Result &src = this->get_input("Image"_ustr);

    Result ping = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    Result pong = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    Result rg_spatial = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    Result ba_spatial = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    ping.allocate_texture(fft_domain);
    pong.allocate_texture(fft_domain);
    rg_spatial.allocate_texture(fft_domain);
    ba_spatial.allocate_texture(fft_domain);

    auto filter_channel_pair = [&](const int pair_idx, Result &dest) {
      /* 1. Pack & pad into ping. */
      GPU_shader_bind(pack_shader);
      GPU_shader_uniform_2iv(pack_shader, "src_size", src_size);
      GPU_shader_uniform_2iv(pack_shader, "fft_size", fft_size);
      GPU_shader_uniform_1i(pack_shader, "channel_pair", pair_idx);
      GPU_shader_uniform_1i(pack_shader, "input_is_single", src.is_single_value() ? 1 : 0);
      gpu::Texture *single_tx = src.bind_as_texture_or_single_value(pack_shader, "source_tx");
      ping.bind_as_image(pack_shader, "fft_out_img");
      compute_dispatch_threads_at_least(pack_shader, fft_size);
      src.unbind_as_texture_or_single_value(single_tx);
      ping.unbind_as_image();
      GPU_shader_unbind();
      GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);

      /* 2. Forward 2D FFT. */
      Result *spec_buf = nullptr;
      this->run_2d_fft_gpu(butterfly_shader, ping, pong, fft_size, -1.0f, spec_buf);
      Result *other_buf = (spec_buf == &ping) ? &pong : &ping;

      /* 3. Apply frequency mask. */
      GPU_shader_bind(mask_shader);
      GPU_shader_uniform_2iv(mask_shader, "fft_size", fft_size);
      GPU_shader_uniform_1i(mask_shader, "filter_mode", filter_mode);
      GPU_shader_uniform_1f(mask_shader, "cutoff_low", cutoff_low);
      GPU_shader_uniform_1f(mask_shader, "cutoff_high", cutoff_high);
      GPU_shader_uniform_1f(mask_shader, "rolloff", rolloff);
      spec_buf->bind_as_texture(mask_shader, "fft_in_tx");
      other_buf->bind_as_image(mask_shader, "fft_out_img");
      compute_dispatch_threads_at_least(mask_shader, fft_size);
      spec_buf->unbind_as_texture();
      other_buf->unbind_as_image();
      GPU_shader_unbind();
      GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);

      /* 4. Inverse 2D FFT. */
      Result *spatial_buf = nullptr;
      this->run_2d_fft_gpu(butterfly_shader, *other_buf, *spec_buf, fft_size, 1.0f, spatial_buf);

      GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);
      GPU_texture_copy(dest.gpu_texture(), spatial_buf->gpu_texture());
    };

    filter_channel_pair(0, rg_spatial);
    filter_channel_pair(1, ba_spatial);

    /* 5. Unpack and crop back to src_size. */
    Result &output = this->get_result("Image"_ustr);
    output.allocate_texture(domain);

    GPU_shader_bind(unpack_shader);
    GPU_shader_uniform_2iv(unpack_shader, "src_size", src_size);
    GPU_shader_uniform_1f(unpack_shader, "inv_norm", 1.0f / float(fft_size.x * fft_size.y));
    GPU_shader_uniform_1i(unpack_shader, "input_is_single", src.is_single_value() ? 1 : 0);
    rg_spatial.bind_as_texture(unpack_shader, "rg_tx");
    ba_spatial.bind_as_texture(unpack_shader, "ba_tx");
    gpu::Texture *single_src = src.bind_as_texture_or_single_value(unpack_shader, "source_tx");
    output.bind_as_image(unpack_shader, "result_img");

    compute_dispatch_threads_at_least(unpack_shader, src_size);

    rg_spatial.unbind_as_texture();
    ba_spatial.unbind_as_texture();
    src.unbind_as_texture_or_single_value(single_src);
    output.unbind_as_image();
    GPU_shader_unbind();

    ping.reset();
    pong.reset();
    rg_spatial.reset();
    ba_spatial.reset();
  }

  void execute_cpu()
  {
    /* CPU fallback: pass-through with a warning so CPU-only evaluation never crashes. */
    this->add_warning(NodeWarningType::Info,
                      TIP_("Filter Frequencies runs on GPU; passing input through on CPU"));
    const Result &src = this->get_input("Image"_ustr);
    Result &output = this->get_result("Image"_ustr);
    output.share_data(src);
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new FilterFrequenciesOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeFilterFrequencies"_ustr);
  ntype.ui_name = "Filter Frequencies";
  ntype.ui_description = "Filter image spatial frequencies via GPU 2D FFT (Low/High/Band Pass, Notch)";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_filter_frequencies_cc
