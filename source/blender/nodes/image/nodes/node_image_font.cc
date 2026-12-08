/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Image Process: Font — thread-safe CPU BLF text rasterizer uploading to GPU RGBA + Alpha. */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>

#include "BLI_array.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "BLF_api.hh"
#include "BLT_translation.hh"
#include "RNA_types.hh"

#include "COM_domain.hh"
#include "COM_node_operation.hh"
#include "COM_result.hh"

#include "GPU_texture.hh"

#include "NOD_menu_value.hh"
#include "NOD_socket_declarations.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_font_cc {

using namespace blender::compositor;

enum class TextAlign : int {
  Left = 0,
  Center = 1,
  Right = 2,
};

static const EnumPropertyItem align_items[] = {
    {int(TextAlign::Left), "LEFT", 0, N_("Left"), N_("Align text lines to the left")},
    {int(TextAlign::Center), "CENTER", 0, N_("Center"), N_("Center text lines horizontally")},
    {int(TextAlign::Right), "RIGHT", 0, N_("Right"), N_("Align text lines to the right")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::String>("Text"_ustr)
      .default_value("Hello GTE")
      .structure_type(StructureType::Single)
      .description("Text string to rasterize (supports multi-line text with newlines)");

  b.add_input<decl::Float>("Font Size"_ustr)
      .default_value(64.0f)
      .min(4.0f)
      .max(1024.0f)
      .structure_type(StructureType::Single)
      .description("Font size in pixels");

  b.add_input<decl::Vector>("Position"_ustr)
      .dimensions(2)
      .default_value(float2(0.5f, 0.5f))
      .structure_type(StructureType::Single)
      .description("Normalized anchor position in [0, 1] canvas coordinates");

  b.add_input<decl::Menu>("Alignment"_ustr)
      .default_value(TextAlign::Center)
      .static_items(align_items)
      .structure_type(StructureType::Single)
      .description("Horizontal text alignment relative to Position");

  b.add_input<decl::Float>("Line Spacing"_ustr)
      .default_value(1.2f)
      .min(0.2f)
      .max(5.0f)
      .structure_type(StructureType::Single)
      .description("Vertical line spacing multiplier");

  b.add_input<decl::Color>("Color"_ustr)
      .default_value(ColorGeometry4f(1.0f, 1.0f, 1.0f, 1.0f))
      .structure_type(StructureType::Single)
      .description("Text foreground RGBA color");

  b.add_input<decl::Color>("Background"_ustr)
      .default_value(ColorGeometry4f(0.0f, 0.0f, 0.0f, 0.0f))
      .structure_type(StructureType::Single)
      .description("Background RGBA color");

  b.add_output<decl::Color>("Color"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Rasterized text RGBA image");

  b.add_output<decl::Float>("Alpha"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Text coverage alpha mask");
}

static Vector<std::string> split_lines(const std::string &text)
{
  Vector<std::string> lines;
  size_t start = 0;
  while (start <= text.size()) {
    const size_t nl = text.find('\n', start);
    if (nl == std::string::npos) {
      lines.append(text.substr(start));
      break;
    }
    lines.append(text.substr(start, nl - start));
    start = nl + 1;
  }
  if (lines.is_empty()) {
    lines.append("");
  }
  return lines;
}

class FontOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    Result &color_out = this->get_result("Color");
    Result &alpha_out = this->get_result("Alpha");
    if (!color_out.should_compute() && !alpha_out.should_compute()) {
      return;
    }

    const Domain domain = this->context().get_compositing_domain();
    const int2 res = math::max(domain.data_size, int2(1));

    const std::string text = this->get_input("Text").get_single_value_default<std::string>();
    const float font_size = math::clamp(
        this->get_input("Font Size").get_single_value_default<float>(), 4.0f, 1024.0f);
    const float2 pos = this->get_input("Position").get_single_value_default<float2>();
    const TextAlign align = TextAlign(
        this->get_input("Alignment").get_single_value_default<MenuValue>().value);
    const float line_spacing = math::clamp(
        this->get_input("Line Spacing").get_single_value_default<float>(), 0.2f, 5.0f);
    const Color fg = this->get_input("Color").get_single_value_default<Color>();
    const Color bg = this->get_input("Background").get_single_value_default<Color>();

    const int n_px = res.x * res.y;
    Array<float4> rgba_buf(n_px, float4(0.0f, 0.0f, 0.0f, 0.0f));

    if (!text.empty()) {
      static std::mutex blf_mutex;
      std::lock_guard<std::mutex> lock(blf_mutex);

      const int font_id = BLF_load_default(true);
      if (font_id >= 0) {
        BLFBufferState *state = BLF_buffer_state_push(font_id);
        BLF_size(font_id, font_size);
        BLF_buffer(font_id, &rgba_buf[0].x, nullptr, res.x, res.y, 4, nullptr);

        /* Render white mask with fg alpha into rgba_buf, then tint cleanly with bg + fg. */
        const float white[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        BLF_buffer_col(font_id, white);

        const Vector<std::string> lines = split_lines(text);
        const float line_step = font_size * line_spacing;
        const float total_height = float(lines.size()) * line_step;
        const float anchor_x = pos.x * float(res.x);
        const float start_y = pos.y * float(res.y) + (total_height - line_step) * 0.5f -
                              font_size * 0.35f;

        for (const int li : lines.index_range()) {
          const std::string &line = lines[li];
          if (line.empty()) {
            continue;
          }
          float line_w = 0.0f;
          float line_h = 0.0f;
          BLF_width_and_height(font_id, line.c_str(), line.size(), &line_w, &line_h);
          float x = anchor_x;
          if (align == TextAlign::Center) {
            x -= line_w * 0.5f;
          }
          else if (align == TextAlign::Right) {
            x -= line_w;
          }
          const float y = start_y - float(li) * line_step;
          BLF_position(font_id, x, y, 0.0f);
          BLF_draw_buffer(font_id, line.c_str(), line.size(), nullptr);
        }

        BLF_buffer(font_id, nullptr, nullptr, 0, 0, 0, nullptr);
        BLF_buffer_state_pop(state);
        BLF_unload_id(font_id);
      }
    }

    Array<float> alpha_buf(n_px);
    const float4 bg_f(bg.r, bg.g, bg.b, bg.a);
    const float4 fg_f(fg.r, fg.g, fg.b, fg.a);
    for (int i = 0; i < n_px; i++) {
      const float mask = math::clamp(rgba_buf[i].w * fg_f.w, 0.0f, 1.0f);
      alpha_buf[i] = mask;
      /* Alpha-over foreground text onto background color. */
      const float inv = 1.0f - mask;
      rgba_buf[i] = float4(fg_f.x * mask + bg_f.x * inv,
                           fg_f.y * mask + bg_f.y * inv,
                           fg_f.z * mask + bg_f.z * inv,
                           mask + bg_f.w * inv);
    }

    if (color_out.should_compute()) {
      if (this->context().use_gpu()) {
        color_out.allocate_texture(domain, true, ResultStorageType::GPUImage);
        if (color_out.gpu_texture()) {
          GPU_texture_update(color_out.gpu_texture(), GPU_DATA_FLOAT, rgba_buf.data());
        }
      }
      else {
        color_out.allocate_texture(domain, false, ResultStorageType::CPUImage);
        std::memcpy(color_out.cpu_data_for_write().data(),
                    rgba_buf.data(),
                    rgba_buf.as_span().size_in_bytes());
      }
    }

    if (alpha_out.should_compute()) {
      if (this->context().use_gpu()) {
        alpha_out.allocate_texture(domain, true, ResultStorageType::GPUImage);
        if (alpha_out.gpu_texture()) {
          GPU_texture_update(alpha_out.gpu_texture(), GPU_DATA_FLOAT, alpha_buf.data());
        }
      }
      else {
        alpha_out.allocate_texture(domain, false, ResultStorageType::CPUImage);
        std::memcpy(alpha_out.cpu_data_for_write().data(),
                    alpha_buf.data(),
                    alpha_buf.as_span().size_in_bytes());
      }
    }
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new FontOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeFont"_ustr);
  ntype.ui_name = "Font";
  ntype.ui_description = "Rasterize multi-line text into an RGBA image and alpha mask using BLF";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_font_cc
