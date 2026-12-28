/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>
#include <vector>

#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"

#include "BLT_translation.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "NOD_menu_value.hh"
#include "RNA_types.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_prefix_sum_cc {

enum class PrefixSumMode : int {
  Horizontal = 0,
  Vertical = 1,
  SummedArea2D = 2,
};

static const EnumPropertyItem mode_items[] = {
    {int(PrefixSumMode::Horizontal),
     "HORIZONTAL",
     0,
     N_("Horizontal"),
     N_("Inclusive prefix sum along each row")},
    {int(PrefixSumMode::Vertical),
     "VERTICAL",
     0,
     N_("Vertical"),
     N_("Inclusive prefix sum along each column")},
    {int(PrefixSumMode::SummedArea2D),
     "SUMMED_AREA_2D",
     0,
     N_("2D Summed Area"),
     N_("2D Summed Area Table (horizontal then vertical prefix sum)")},
};

static void node_declare(NodeDeclarationBuilder &b)
{

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Input image to scan");
  b.add_output<decl::Color>("Result"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Inclusive prefix sum or 2D summed-area table");

  b.add_input<decl::Menu>("Mode"_ustr)
      .default_value(PrefixSumMode::SummedArea2D)
      .static_items(mode_items)
      .structure_type(StructureType::Single)
      .description("Scan direction or 2D summed-area table");
  b.add_input<decl::Bool>("Normalize"_ustr)
      .default_value(false)
      .structure_type(StructureType::Single)
      .description("Divide each pixel by the total sum along the scan domain (CDF)");
}

using namespace blender::compositor;

class PrefixSumOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &img = this->get_input("Image"_ustr);
    if (!img.is_single_value()) {
      return img.domain();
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
    if (img.is_single_value()) {
      output.share_data(img);
      return;
    }

    if (this->context().use_gpu() &&
        GPU_shader_create_info_get("compositor_prefix_sum") != nullptr)
    {
      gpu::Shader *shader = this->context().get_shader("compositor_prefix_sum",
                                                       ResultPrecision::Full);
      if (shader != nullptr) {
        this->execute_gpu(shader);
        return;
      }
    }
    this->execute_cpu();
  }

  void execute_gpu(gpu::Shader *shader)
  {
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;

    const Result &img_in = this->get_input("Image"_ustr);
    const PrefixSumMode mode = PrefixSumMode(
        this->get_input("Mode"_ustr).get_single_value_default<MenuValue>().value);
    const bool normalize = this->get_input("Normalize"_ustr).get_single_value_default<bool>();

    Result buf0 = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    Result buf1 = this->context().create_result(ResultType::Color, ResultPrecision::Full);
    buf0.allocate_texture(domain);
    buf1.allocate_texture(domain);

    const Result *src = &img_in;
    Result *dst = &buf0;
    Result *other = &buf1;

    auto dispatch = [&](const int pass_mode, const int stride, const Result &in_r, Result &out_r) {
      GPU_shader_bind(shader);
      GPU_shader_uniform_2iv(shader, "domain_size", size);
      GPU_shader_uniform_1i(shader, "pass_mode", pass_mode);
      GPU_shader_uniform_1i(shader, "stride", stride);
      GPU_shader_uniform_1i(shader, "scan_mode", int(mode));

      in_r.bind_as_texture(shader, "src_tx");
      out_r.bind_as_image(shader, "output_img");

      compute_dispatch_threads_at_least(shader, size);

      in_r.unbind_as_texture();
      out_r.unbind_as_image();
      GPU_shader_unbind();
      gpu_barrier();
    };

    /* Horizontal scan. */
    if (mode == PrefixSumMode::Horizontal || mode == PrefixSumMode::SummedArea2D) {
      for (int stride = 1; stride < size.x; stride <<= 1) {
        dispatch(0, stride, *src, *dst);
        src = dst;
        std::swap(dst, other);
      }
    }

    /* Vertical scan. */
    if (mode == PrefixSumMode::Vertical || mode == PrefixSumMode::SummedArea2D) {
      for (int stride = 1; stride < size.y; stride <<= 1) {
        dispatch(1, stride, *src, *dst);
        src = dst;
        std::swap(dst, other);
      }
    }

    /* Handle degenerate 1x1 where neither loop ran. */
    if (src == &img_in) {
      dispatch(0, 1, img_in, *dst);
      src = dst;
      std::swap(dst, other);
    }

    if (normalize) {
      dispatch(2, 0, *src, *dst);
      src = dst;
    }

    Result &output = this->get_result("Result"_ustr);
    output.share_data(*src);

    buf0.reset();
    buf1.reset();
  }

  void execute_cpu()
  {
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    const int count = size.x * size.y;

    const Result &img_in = this->get_input("Image"_ustr);
    const PrefixSumMode mode = PrefixSumMode(
        this->get_input("Mode"_ustr).get_single_value_default<MenuValue>().value);
    const bool normalize = this->get_input("Normalize"_ustr).get_single_value_default<bool>();

    std::vector<float4> data(count);
    for (int y = 0; y < size.y; y++) {
      for (int x = 0; x < size.x; x++) {
        data[y * size.x + x] = float4(img_in.load_pixel<Color>(int2(x, y)));
      }
    }

    if (mode == PrefixSumMode::Horizontal || mode == PrefixSumMode::SummedArea2D) {
      for (int y = 0; y < size.y; y++) {
        for (int x = 1; x < size.x; x++) {
          data[y * size.x + x] += data[y * size.x + (x - 1)];
        }
      }
    }

    if (mode == PrefixSumMode::Vertical || mode == PrefixSumMode::SummedArea2D) {
      for (int y = 1; y < size.y; y++) {
        for (int x = 0; x < size.x; x++) {
          data[y * size.x + x] += data[(y - 1) * size.x + x];
        }
      }
    }

    if (normalize) {
      for (int y = 0; y < size.y; y++) {
        for (int x = 0; x < size.x; x++) {
          const int tx = (mode == PrefixSumMode::Vertical) ? x : (size.x - 1);
          const int ty = (mode == PrefixSumMode::Horizontal) ? y : (size.y - 1);
          const float4 tot = data[ty * size.x + tx];
          float4 &v = data[y * size.x + x];
          v.x = (std::abs(tot.x) > 1e-6f) ? (v.x / tot.x) : v.x;
          v.y = (std::abs(tot.y) > 1e-6f) ? (v.y / tot.y) : v.y;
          v.z = (std::abs(tot.z) > 1e-6f) ? (v.z / tot.z) : v.z;
          v.w = (std::abs(tot.w) > 1e-6f) ? (v.w / tot.w) : v.w;
        }
      }
    }

    Result &output = this->get_result("Result"_ustr);
    output.allocate_texture(domain);
    parallel_for(size, [&](const int2 p) {
      output.store_pixel(p, Color(data[p.y * size.x + p.x]));
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new PrefixSumOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodePrefixSum"_ustr);
  ntype.ui_name = "Prefix Sum";
  ntype.ui_description = "Compute horizontal, vertical, or 2D summed-area table prefix sums on GPU";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_prefix_sum_cc
