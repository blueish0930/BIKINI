/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>

#include "BLI_listbase.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "BLT_translation.hh"

#include "BKE_node.hh"
#include "BKE_node_runtime.hh"

#include "GPU_shader.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_compare_cc {

enum class CompareMode : int {
  Wipe = 0,
  SideBySide = 1,
  Checker = 2,
};

static const EnumPropertyItem compare_mode_items[] = {
    {int(CompareMode::Wipe), "WIPE", 0, N_("Wipe"), N_("Split-screen wipe between Image A and B")},
    {int(CompareMode::SideBySide),
     "SIDE_BY_SIDE",
     0,
     N_("Side by Side"),
     N_("Display Image A on the left and Image B on the right split by Position")},
    {int(CompareMode::Checker),
     "CHECKER",
     0,
     N_("Checker"),
     N_("Alternating checkerboard comparison of Image A and B")},
};

static CompareMode compare_mode_from_node(const bNode *node, bool *r_linked = nullptr)
{
  if (r_linked) {
    *r_linked = false;
  }
  if (!node) {
    return CompareMode::Wipe;
  }
  for (const bNodeSocket &s : node->inputs) {
    if (s.type == SOCK_MENU && StringRef(s.identifier) == "Mode") {
      if (r_linked) {
        *r_linked = (s.link != nullptr);
      }
      if (s.default_value) {
        return CompareMode(s.default_value_typed<bNodeSocketValueMenu>()->value);
      }
      break;
    }
  }
  return CompareMode::Wipe;
}

static void node_declare(NodeDeclarationBuilder &b)
{
  bool mode_linked = false;
  const CompareMode mode = compare_mode_from_node(b.node_or_null(), &mode_linked);
  const bool use_position = mode_linked || mode == CompareMode::Wipe ||
                            mode == CompareMode::SideBySide;
  const bool use_angle = mode_linked || mode == CompareMode::Wipe;
  const bool use_size = mode_linked || mode == CompareMode::Checker;

  b.add_output<decl::Color>("Result"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Comparison output image");

  b.add_input<decl::Color>("Image A"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("First image to compare");
  b.add_input<decl::Color>("Image B"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Second image to compare");

  b.add_input<decl::Menu>("Mode"_ustr)
      .default_value(CompareMode::Wipe)
      .static_items(compare_mode_items)
      .structure_type(StructureType::Single)
      .description("Comparison visualization mode");
  b.add_input<decl::Float>("Position"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .available(use_position)
      .structure_type(StructureType::Single)
      .description("Split divider position");
  b.add_input<decl::Float>("Angle"_ustr)
      .default_value(0.0f)
      .subtype(PROP_ANGLE)
      .available(use_angle)
      .structure_type(StructureType::Single)
      .description("Wipe divider angle in radians");
  b.add_input<decl::Float>("Size"_ustr)
      .default_value(8.0f)
      .min(1.0f)
      .max(128.0f)
      .available(use_size)
      .structure_type(StructureType::Single)
      .description("Checkerboard grid divisions across the image");
}

static void node_update(bNodeTree *ntree, bNode *node)
{
  if (!ntree || !node) {
    return;
  }
  bool mode_linked = false;
  const CompareMode mode = compare_mode_from_node(node, &mode_linked);
  const bool use_position = mode_linked || mode == CompareMode::Wipe ||
                            mode == CompareMode::SideBySide;
  const bool use_angle = mode_linked || mode == CompareMode::Wipe;
  const bool use_size = mode_linked || mode == CompareMode::Checker;

  for (bNodeSocket &sock : node->inputs) {
    const StringRef id(sock.identifier);
    if (id == "Position") {
      bke::node_set_socket_availability(*ntree, sock, use_position);
    }
    else if (id == "Angle") {
      bke::node_set_socket_availability(*ntree, sock, use_angle);
    }
    else if (id == "Size") {
      bke::node_set_socket_availability(*ntree, sock, use_size);
    }
  }
}

using namespace blender::compositor;

class CompareOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &a = this->get_input("Image A"_ustr);
    if (!a.is_single_value() && a.is_allocated()) {
      return a.domain();
    }
    const Result &b = this->get_input("Image B"_ustr);
    if (!b.is_single_value() && b.is_allocated()) {
      return b.domain();
    }
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    Result &output = this->get_result("Result"_ustr);
    if (!this->is_result_needed("Result"_ustr)) {
      return;
    }
    if (this->context().use_gpu()) {
      this->execute_gpu();
    }
    else {
      this->execute_cpu();
    }
  }

  void execute_gpu()
  {
    gpu::Shader *shader = this->context().get_shader("compositor_compare");
    GPU_shader_bind(shader);

    const Domain domain = this->compute_domain();
    const int mode = this->has_input("Mode") ?
                         this->get_input("Mode"_ustr).get_single_value_default<MenuValue>().value :
                         int(CompareMode::Wipe);
    const float pos = this->has_input("Position") ?
                          this->get_input("Position"_ustr).get_single_value_default<float>() :
                          0.5f;
    const float angle = this->has_input("Angle") ?
                            this->get_input("Angle"_ustr).get_single_value_default<float>() :
                            0.0f;
    const float checker_size = this->has_input("Size") ?
                                   math::max(
                                       this->get_input("Size"_ustr).get_single_value_default<float>(),
                                       1.0f) :
                                   8.0f;

    const Result &img_a = this->get_input("Image A"_ustr);
    const Result &img_b = this->get_input("Image B"_ustr);

    GPU_shader_uniform_2iv(shader, "output_size", domain.data_size);
    GPU_shader_uniform_1i(shader, "compare_mode", mode);
    GPU_shader_uniform_1f(shader, "position", pos);
    GPU_shader_uniform_1f(shader, "angle_rad", angle);
    GPU_shader_uniform_1f(shader, "factor", checker_size);

    gpu::Texture *single_a = img_a.bind_as_texture_or_single_value(shader, "image_a_tx");
    gpu::Texture *single_b = img_b.bind_as_texture_or_single_value(shader, "image_b_tx");

    Result &output = this->get_result("Result"_ustr);
    output.allocate_texture(domain);
    output.bind_as_image(shader, "result_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    img_a.unbind_as_texture_or_single_value(single_a);
    img_b.unbind_as_texture_or_single_value(single_b);
    output.unbind_as_image();
    GPU_shader_unbind();
  }

  void execute_cpu()
  {
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    const Result &img_a = this->get_input("Image A"_ustr);
    const Result &img_b = this->get_input("Image B"_ustr);

    const int mode = this->has_input("Mode") ?
                         this->get_input("Mode"_ustr).get_single_value_default<MenuValue>().value :
                         int(CompareMode::Wipe);
    const float pos = this->has_input("Position") ?
                          this->get_input("Position"_ustr).get_single_value_default<float>() :
                          0.5f;
    const float angle = this->has_input("Angle") ?
                            this->get_input("Angle"_ustr).get_single_value_default<float>() :
                            0.0f;
    const float checker_size = this->has_input("Size") ?
                                   math::max(
                                       this->get_input("Size"_ustr).get_single_value_default<float>(),
                                       1.0f) :
                                   8.0f;

    Result &output = this->get_result("Result"_ustr);
    output.allocate_texture(domain);

    const float2 dir(std::cos(angle), std::sin(angle));
    const float max_proj = std::abs(dir.x) + std::abs(dir.y);

    auto sample_uv = [](const Result &r, const float2 sample_uv_coord) -> float4 {
      if (r.is_single_value()) {
        return float4(r.get_single_value<Color>());
      }
      const int2 r_size = r.domain().data_size;
      const int2 q(
          math::clamp(int(std::floor(sample_uv_coord.x * float(r_size.x))), 0, r_size.x - 1),
          math::clamp(int(std::floor(sample_uv_coord.y * float(r_size.y))), 0, r_size.y - 1));
      return float4(r.load_pixel<Color>(q));
    };

    parallel_for(size, [&](const int2 texel) {
      const float2 uv = (float2(texel) + float2(0.5f)) / float2(size);
      const float4 col_a = sample_uv(img_a, uv);
      const float4 col_b = sample_uv(img_b, uv);
      float4 out_col = col_a;

      if (mode == int(CompareMode::Wipe)) {
        const float proj = math::dot(uv - float2(0.5f), dir) / math::max(max_proj, 1e-5f) + 0.5f;
        out_col = (proj <= pos) ? col_a : col_b;
      }
      else if (mode == int(CompareMode::SideBySide)) {
        const float split = math::clamp(pos, 1e-4f, 1.0f - 1e-4f);
        if (uv.x < split) {
          out_col = sample_uv(img_a, float2(uv.x / split, uv.y));
        }
        else {
          out_col = sample_uv(img_b, float2((uv.x - split) / (1.0f - split), uv.y));
        }
      }
      else {
        const float tiles = math::max(std::round(checker_size), 1.0f);
        const int cx = int(std::floor(uv.x * tiles));
        const int cy = int(std::floor(uv.y * tiles));
        out_col = (((cx + cy) & 1) == 0) ? col_a : col_b;
      }

      output.store_pixel(texel, Color(out_col));
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new CompareOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeCompare"_ustr);
  ntype.ui_name = "Compare";
  ntype.ui_description = "Compare two images (Wipe, Side by Side, Checker)";
  ntype.nclass = NODE_CLASS_OP_COLOR;
  ntype.declare = node_declare;
  ntype.updatefunc = node_update;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_compare_cc
