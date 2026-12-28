/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>
#include <vector>

#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "BLT_translation.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "NOD_menu_value.hh"
#include "RNA_types.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_fill_connected_cc {

enum class Connectivity : int {
  FourWay = 0,
  EightWay = 1,
};

static const EnumPropertyItem connectivity_items[] = {
    {int(Connectivity::FourWay),
     "FOUR_WAY",
     0,
     N_("4-Way"),
     N_("Flood fill across horizontal and vertical neighbors")},
    {int(Connectivity::EightWay),
     "EIGHT_WAY",
     0,
     N_("8-Way"),
     N_("Flood fill including diagonal neighbors")},
};

static void node_declare(NodeDeclarationBuilder &b)
{

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Source image for color-similarity flood fill");
  b.add_output<decl::Float>("Mask"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Binary mask of pixels reached by the flood fill");
  b.add_output<decl::Color>("Filled"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Image with flood-filled region replaced by Fill Color");

  b.add_input<decl::Float>("Seed Mask"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .structure_type(StructureType::Dynamic)
      .description("Seed region (> 0.5) where flood fill starts");
  b.add_input<decl::Float>("Tolerance"_ustr)
      .default_value(0.1f)
      .min(0.0f)
      .max(4.0f)
      .structure_type(StructureType::Single)
      .description("Maximum RGB Euclidean distance from seed color to include");
  b.add_input<decl::Int>("Iterations"_ustr)
      .default_value(128)
      .min(1)
      .max(1024)
      .structure_type(StructureType::Single)
      .description("Number of flood-fill propagation steps");
  b.add_input<decl::Menu>("Connectivity"_ustr)
      .default_value(Connectivity::FourWay)
      .static_items(connectivity_items)
      .structure_type(StructureType::Single)
      .description("Neighbor connectivity for flood-fill expansion");
  b.add_input<decl::Color>("Fill Color"_ustr)
      .default_value({1.0f, 1.0f, 1.0f, 1.0f})
      .structure_type(StructureType::Single)
      .description("Color applied to filled pixels on the Filled output");
}

using namespace blender::compositor;

class FillConnectedOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &img = this->get_input("Image"_ustr);
    if (!img.is_single_value()) {
      return img.domain();
    }
    const Result &seed = this->get_input("Seed Mask"_ustr);
    if (!seed.is_single_value()) {
      return seed.domain();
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
    Result &mask_out = this->get_result("Mask"_ustr);
    Result &filled_out = this->get_result("Filled"_ustr);
    if (!this->is_result_needed("Mask"_ustr) && !this->is_result_needed("Filled"_ustr)) {
      return;
    }

    const Result &img = this->get_input("Image"_ustr);
    const Result &seed = this->get_input("Seed Mask"_ustr);

    if (seed.is_single_value() && seed.get_single_value_default<float>() <= 0.5f) {
      if (this->is_result_needed("Mask"_ustr)) {
        mask_out.allocate_single_value();
        mask_out.set_single_value(0.0f);
      }
      if (this->is_result_needed("Filled"_ustr)) {
        filled_out.share_data(img);
      }
      return;
    }

    if (this->context().use_gpu() &&
        GPU_shader_create_info_get("compositor_fill_connected") != nullptr)
    {
      gpu::Shader *shader = this->context().get_shader("compositor_fill_connected");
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
    const Result &seed_in = this->get_input("Seed Mask"_ustr);
    const float tolerance = math::max(
        this->get_input("Tolerance"_ustr).get_single_value_default<float>(), 0.0f);
    const int iterations = math::clamp(
        this->get_input("Iterations"_ustr).get_single_value_default<int>(), 1, 1024);
    const int conn8 = (this->get_input("Connectivity"_ustr).get_single_value_default<MenuValue>().value ==
                       int(Connectivity::EightWay)) ?
                          1 :
                          0;
    const float4 fill_color = float4(
        this->get_input("Fill Color"_ustr).get_single_value_default<Color>());

    Result dummy_img = this->context().create_result(ResultType::Color);
    const Result *img_tex = &img_in;
    if (img_in.is_single_value()) {
      dummy_img.allocate_texture(Domain(int2(1)));
      const float4 c = float4(img_in.get_single_value_default<Color>());
      GPU_texture_clear(dummy_img, GPU_DATA_FLOAT, &c);
      img_tex = &dummy_img;
    }

    Result dummy_seed = this->context().create_result(ResultType::Float);
    const Result *seed_tex = &seed_in;
    if (seed_in.is_single_value()) {
      dummy_seed.allocate_texture(Domain(int2(1)));
      const float s = seed_in.get_single_value_default<float>();
      GPU_texture_clear(dummy_seed, GPU_DATA_FLOAT, &s);
      seed_tex = &dummy_seed;
    }

    Result dummy_mask_out = this->context().create_result(ResultType::Float);
    dummy_mask_out.allocate_texture(Domain(int2(1)));
    Result dummy_col_out = this->context().create_result(ResultType::Color);
    dummy_col_out.allocate_texture(Domain(int2(1)));

    Result st_buf0 = this->context().create_result(ResultType::Color);
    Result st_buf1 = this->context().create_result(ResultType::Color);
    st_buf0.allocate_texture(domain);
    st_buf1.allocate_texture(domain);
    Result *st_a = &st_buf0;
    Result *st_b = &st_buf1;

    auto dispatch = [&](const int pass_mode,
                        const int write_mask,
                        const Result &st_in,
                        Result &col_out,
                        Result &msk_out) {
      GPU_shader_bind(shader);
      GPU_shader_uniform_2iv(shader, "domain_size", size);
      GPU_shader_uniform_1i(shader, "pass_mode", pass_mode);
      GPU_shader_uniform_1i(shader, "connectivity_8", conn8);
      GPU_shader_uniform_1i(shader, "write_mask", write_mask);
      GPU_shader_uniform_1f(shader, "tolerance", tolerance);
      GPU_shader_uniform_4fv(shader, "fill_color", fill_color);

      img_tex->bind_as_texture(shader, "image_tx");
      st_in.bind_as_texture(shader, "state_tx");
      seed_tex->bind_as_texture(shader, "seed_tx");
      col_out.bind_as_image(shader, "color_out_img");
      msk_out.bind_as_image(shader, "mask_out_img");

      compute_dispatch_threads_at_least(shader, size);

      img_tex->unbind_as_texture();
      st_in.unbind_as_texture();
      seed_tex->unbind_as_texture();
      col_out.unbind_as_image();
      msk_out.unbind_as_image();
      GPU_shader_unbind();
      gpu_barrier();
    };

    /* Pass 0: Init state. */
    dispatch(0, 0, *st_b, *st_a, dummy_mask_out);

    /* Pass 1: Flood-fill iterations. */
    for (int i = 0; i < iterations; i++) {
      dispatch(1, 0, *st_a, *st_b, dummy_mask_out);
      std::swap(st_a, st_b);
    }

    /* Pass 2: Finalize outputs. */
    Result &mask_out = this->get_result("Mask"_ustr);
    Result &filled_out = this->get_result("Filled"_ustr);
    int write_mask = 0;
    if (this->is_result_needed("Mask"_ustr)) {
      mask_out.allocate_texture(domain);
      write_mask |= 1;
    }
    if (this->is_result_needed("Filled"_ustr)) {
      filled_out.allocate_texture(domain);
      write_mask |= 2;
    }

    dispatch(2,
             write_mask,
             *st_a,
             this->is_result_needed("Filled"_ustr) ? filled_out : dummy_col_out,
             this->is_result_needed("Mask"_ustr) ? mask_out : dummy_mask_out);

    st_buf0.reset();
    st_buf1.reset();
    dummy_mask_out.reset();
    dummy_col_out.reset();
    if (img_in.is_single_value()) {
      dummy_img.reset();
    }
    if (seed_in.is_single_value()) {
      dummy_seed.reset();
    }
  }

  void execute_cpu()
  {
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    const int count = size.x * size.y;

    const Result &img_in = this->get_input("Image"_ustr);
    const Result &seed_in = this->get_input("Seed Mask"_ustr);
    const float tolerance = math::max(
        this->get_input("Tolerance"_ustr).get_single_value_default<float>(), 0.0f);
    const int iterations = math::clamp(
        this->get_input("Iterations"_ustr).get_single_value_default<int>(), 1, 1024);
    const bool conn8 =
        (this->get_input("Connectivity"_ustr).get_single_value_default<MenuValue>().value ==
         int(Connectivity::EightWay));
    const float4 fill_color = float4(
        this->get_input("Fill Color"_ustr).get_single_value_default<Color>());

    std::vector<float4> img_buf(count);
    std::vector<float4> st_a(count, float4(0.0f)), st_b(count, float4(0.0f));

    for (int y = 0; y < size.y; y++) {
      for (int x = 0; x < size.x; x++) {
        const int idx = y * size.x + x;
        const int2 p(x, y);
        img_buf[idx] = float4(img_in.load_pixel_extended<Color>(p));
        const float s = seed_in.load_pixel_extended<float>(p) > 0.5f ? 1.0f : 0.0f;
        st_a[idx] = float4(img_buf[idx].x, img_buf[idx].y, img_buf[idx].z, s);
      }
    }

    for (int it = 0; it < iterations; it++) {
      parallel_for(size, [&](const int2 p) {
        const int idx = p.y * size.x + p.x;
        if (st_a[idx].w > 0.5f) {
          st_b[idx] = st_a[idx];
          return;
        }
        const float3 rgb = img_buf[idx].xyz();
        for (int dy = -1; dy <= 1; dy++) {
          for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) {
              continue;
            }
            if (!conn8 && math::abs(dx) + math::abs(dy) > 1) {
              continue;
            }
            const int nx = p.x + dx;
            const int ny = p.y + dy;
            if (nx < 0 || nx >= size.x || ny < 0 || ny >= size.y) {
              continue;
            }
            const float4 &nst = st_a[ny * size.x + nx];
            if (nst.w > 0.5f && math::distance(rgb, nst.xyz()) <= tolerance) {
              st_b[idx] = float4(nst.x, nst.y, nst.z, 1.0f);
              return;
            }
          }
        }
        st_b[idx] = st_a[idx];
      });
      std::swap(st_a, st_b);
    }

    Result &mask_out = this->get_result("Mask"_ustr);
    Result &filled_out = this->get_result("Filled"_ustr);
    if (this->is_result_needed("Mask"_ustr)) {
      mask_out.allocate_texture(domain);
      parallel_for(size, [&](const int2 p) {
        mask_out.store_pixel(p, st_a[p.y * size.x + p.x].w > 0.5f ? 1.0f : 0.0f);
      });
    }
    if (this->is_result_needed("Filled"_ustr)) {
      filled_out.allocate_texture(domain);
      parallel_for(size, [&](const int2 p) {
        const int idx = p.y * size.x + p.x;
        const float m = st_a[idx].w > 0.5f ? 1.0f : 0.0f;
        filled_out.store_pixel(p, Color(math::interpolate(img_buf[idx], fill_color, m)));
      });
    }
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new FillConnectedOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeFillConnected"_ustr);
  ntype.ui_name = "Fill Connected";
  ntype.ui_description = "GPU iterative seed flood-fill within a color tolerance";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_fill_connected_cc
