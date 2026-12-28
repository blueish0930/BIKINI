/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Image Process: Time Shift — evaluates the upstream graph at a shifted frame (Offset, Absolute,
 * Clamp, or Loop) with recursion/cycle protection, RAII scene.r.cfra restoration, and isolated
 * side-effect-free terminal capture (never writes to Viewer / File Output / Bake Image). */

#include <cstdint>
#include <cstring>

#include "BLI_array.hh"
#include "BLI_listbase.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_set.hh"

#include "DNA_node_types.h"
#include "DNA_scene_types.h"

#include "BKE_node.hh"
#include "BKE_node_runtime.hh"

#include "BLT_translation.hh"
#include "RNA_types.hh"

#include "COM_domain.hh"
#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_undefined_node_operation.hh"

#include "GPU_context.hh"
#include "GPU_texture.hh"

#include "NOD_menu_value.hh"
#include "NOD_socket_declarations.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_time_shift_cc {

using namespace blender::compositor;

enum class TimeShiftMode : int {
  Offset = 0,
  Absolute = 1,
  Clamp = 2,
  Loop = 3,
};

static const EnumPropertyItem mode_items[] = {
    {int(TimeShiftMode::Offset),
     "OFFSET",
     0,
     N_("Offset"),
     N_("Shift current frame by Frame offset (current + Frame)")},
    {int(TimeShiftMode::Absolute),
     "ABSOLUTE",
     0,
     N_("Absolute"),
     N_("Evaluate upstream graph at the exact Frame number")},
    {int(TimeShiftMode::Clamp),
     "CLAMP",
     0,
     N_("Clamp"),
     N_("Clamp (current + Frame) to [Range Start, Range End]")},
    {int(TimeShiftMode::Loop),
     "LOOP",
     0,
     N_("Loop"),
     N_("Wrap (current + Frame) cyclically within [Range Start, Range End]")},
};

static TimeShiftMode timeshift_mode_from_node(const bNode *node, bool *r_linked = nullptr)
{
  if (r_linked) {
    *r_linked = false;
  }
  if (!node) {
    return TimeShiftMode::Offset;
  }
  for (const bNodeSocket &s : node->inputs) {
    if (s.type == SOCK_MENU && StringRef(s.identifier) == "Mode") {
      if (r_linked) {
        *r_linked = (s.link != nullptr);
      }
      if (s.default_value) {
        return TimeShiftMode(s.default_value_typed<bNodeSocketValueMenu>()->value);
      }
      break;
    }
  }
  return TimeShiftMode::Offset;
}

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  bool mode_linked = false;
  const TimeShiftMode mode = timeshift_mode_from_node(b.node_or_null(), &mode_linked);
  const bool use_range = mode_linked || mode == TimeShiftMode::Clamp ||
                         mode == TimeShiftMode::Loop;

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Upstream image graph to evaluate at the shifted frame");

  b.add_output<decl::Color>("Image"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .description("Image evaluated at the target frame");

  b.add_input<decl::Menu>("Mode"_ustr)
      .default_value(TimeShiftMode::Offset)
      .static_items(mode_items)
      .structure_type(StructureType::Single)
      .description("How the target frame is computed");

  b.add_input<decl::Int>("Frame"_ustr)
      .default_value(0)
      .structure_type(StructureType::Single)
      .description("Frame offset (in Offset/Clamp/Loop mode) or absolute frame (in Absolute mode)");

  b.add_input<decl::Int>("Range Start"_ustr)
      .default_value(1)
      .available(use_range)
      .structure_type(StructureType::Single)
      .description("Start frame for Clamp and Loop modes");

  b.add_input<decl::Int>("Range End"_ustr)
      .default_value(250)
      .available(use_range)
      .structure_type(StructureType::Single)
      .description("End frame for Clamp and Loop modes");
}

static void node_update(bNodeTree *ntree, bNode *node)
{
  if (!ntree || !node) {
    return;
  }
  bool mode_linked = false;
  const TimeShiftMode mode = timeshift_mode_from_node(node, &mode_linked);
  const bool use_range = mode_linked || mode == TimeShiftMode::Clamp ||
                         mode == TimeShiftMode::Loop;
  for (bNodeSocket &sock : node->inputs) {
    const StringRef id(sock.identifier);
    if (id == "Range Start" || id == "Range End") {
      bke::node_set_socket_availability(*ntree, sock, use_range);
    }
  }
}

struct CapturedPayload {
  bool valid = false;
  bool is_single = false;
  Color single_color = Color(0.0f, 0.0f, 0.0f, 1.0f);
  gpu::Texture *gpu_tex = nullptr;
  Array<float4> cpu_pixels;
  Domain domain = Domain(int2(1));

  ~CapturedPayload()
  {
    if (gpu_tex) {
      if (GPU_context_active_get() != nullptr) {
        GPU_texture_free(gpu_tex);
      }
      gpu_tex = nullptr;
    }
  }
};

static thread_local CapturedPayload *g_active_capture = nullptr;
static thread_local int g_timeshift_depth = 0;
static thread_local Set<uint64_t> g_active_timeshift_nodes;

static int compute_target_frame(const int current_frame,
                                const TimeShiftMode mode,
                                const int frame_param,
                                const int range_start,
                                const int range_end)
{
  const int lo = math::min(range_start, range_end);
  const int hi = math::max(range_start, range_end);
  switch (mode) {
    case TimeShiftMode::Absolute:
      return frame_param;
    case TimeShiftMode::Clamp:
      return math::clamp(current_frame + frame_param, lo, hi);
    case TimeShiftMode::Loop: {
      const int span = math::max(hi - lo + 1, 1);
      int rel = (current_frame + frame_param - lo) % span;
      if (rel < 0) {
        rel += span;
      }
      return lo + rel;
    }
    case TimeShiftMode::Offset:
    default:
      return current_frame + frame_param;
  }
}

bool should_skip_upstream_image_input(const Context &context, const bNode &node)
{
  /* Inside a shifted-frame capture targeting THIS node, we DO need the upstream Image input! */
  if (compositor::image_process_timeshift_capture_node_id() == node.identifier) {
    return false;
  }
  TimeShiftMode mode = TimeShiftMode::Offset;
  int frame_param = 0;
  int range_start = 1;
  int range_end = 250;
  for (const bNodeSocket *sock : node.input_sockets()) {
    const StringRef id(sock->identifier);
    if (id == "Mode") {
      if (sock->is_directly_linked() || !sock->default_value) {
        return false;
      }
      mode = TimeShiftMode(sock->default_value_typed<bNodeSocketValueMenu>()->value);
    }
    else if (id == "Frame") {
      if (sock->is_directly_linked() || !sock->default_value) {
        return false;
      }
      frame_param = sock->default_value_typed<bNodeSocketValueInt>()->value;
    }
    else if (id == "Range Start") {
      if (sock->is_directly_linked() || !sock->default_value) {
        return false;
      }
      range_start = sock->default_value_typed<bNodeSocketValueInt>()->value;
    }
    else if (id == "Range End") {
      if (sock->is_directly_linked() || !sock->default_value) {
        return false;
      }
      range_end = sock->default_value_typed<bNodeSocketValueInt>()->value;
    }
  }
  const int current_frame = context.get_frame_number();
  const int target_frame = compute_target_frame(
      current_frame, mode, frame_param, range_start, range_end);
  return target_frame != current_frame;
}

class TimeShiftOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Result &input = this->get_input("Image"_ustr);
    Result &output = this->get_result("Image"_ustr);

    const int current_frame = this->context().get_frame_number();

    /* If we are inside a nested shifted-frame capture targeting THIS node, clone the upstream
     * input into g_active_capture and return immediately without recursing. */
    if (g_active_capture != nullptr &&
        compositor::image_process_timeshift_capture_node_id() == this->node().identifier)
    {
      CapturedPayload &cap = *g_active_capture;
      cap.valid = true;
      if (!input.is_allocated() || input.is_single_value()) {
        cap.is_single = true;
        cap.single_color = input.get_single_value_default<Color>();
      }
      else {
        cap.is_single = false;
        cap.domain = input.domain();
        const int2 size = math::max(cap.domain.data_size, int2(1));
        if (this->context().use_gpu() && input.gpu_texture()) {
          const gpu::TextureFormat fmt = GPU_texture_format(input.gpu_texture());
          cap.gpu_tex = GPU_texture_create_2d(
              "timeshift_capture",
              size.x,
              size.y,
              1,
              fmt,
              GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_ATTACHMENT,
              nullptr);
          if (cap.gpu_tex) {
            GPU_texture_copy(cap.gpu_tex, input.gpu_texture());
          }
        }
        else if (input.cpu_data().data()) {
          cap.cpu_pixels.reinitialize(size.x * size.y);
          std::memcpy(cap.cpu_pixels.data(),
                      input.cpu_data().data(),
                      cap.cpu_pixels.as_span().size_in_bytes());
        }
      }
      if (this->is_result_needed("Image"_ustr)) {
        output.share_data(input);
      }
      return;
    }

    const TimeShiftMode mode =
        this->has_input("Mode") ?
            TimeShiftMode(this->get_input("Mode"_ustr).get_single_value_default<MenuValue>().value) :
            TimeShiftMode::Offset;
    const int frame_param = this->has_input("Frame") ?
                                this->get_input("Frame"_ustr).get_single_value_default<int>() :
                                0;
    const int range_start = this->has_input("Range Start") ?
                                this->get_input("Range Start"_ustr).get_single_value_default<int>() :
                                1;
    const int range_end = this->has_input("Range End") ?
                              this->get_input("Range End"_ustr).get_single_value_default<int>() :
                              250;

    const int target_frame = compute_target_frame(
        current_frame, mode, frame_param, range_start, range_end);

    if (!this->is_result_needed("Image"_ustr)) {
      return;
    }

    bNodeTree *owner_tree = (this->node().runtime) ? this->node().runtime->owner_tree : nullptr;
    const uint32_t tree_uid = owner_tree ? owner_tree->id.session_uid : 0;
    const uint64_t node_key = (uint64_t(tree_uid) << 32) | uint32_t(this->node().identifier);

    /* Fast path: same frame, no owner tree, or recursion/cycle cap reached. */
    if (target_frame == current_frame || owner_tree == nullptr || g_timeshift_depth >= 4 ||
        g_active_timeshift_nodes.contains(node_key))
    {
      output.share_data(input);
      return;
    }

    /* Check if Image input is actually linked; if unlinked, single value is frame-invariant. */
    bool has_link = false;
    for (const bNodeSocket *sock : this->node().input_sockets()) {
      if (StringRef(sock->identifier) == "Image" && sock->is_directly_linked()) {
        has_link = true;
        break;
      }
    }
    if (!has_link) {
      output.share_data(input);
      return;
    }

    CapturedPayload payload;
    CapturedPayload *prev_capture = g_active_capture;
    g_active_capture = &payload;
    g_timeshift_depth++;
    g_active_timeshift_nodes.add(node_key);

    Main &bmain = const_cast<Main &>(this->context().get_main());
    Scene &scene = const_cast<Scene &>(this->context().get_scene());
    const int2 res = math::max(this->context().get_compositing_domain().data_size, int2(1));
    image_nodes_eval_timeshift_subgraph(
        bmain, scene, *owner_tree, target_frame, res, this->node().identifier);

    g_active_timeshift_nodes.remove(node_key);
    g_timeshift_depth--;
    g_active_capture = prev_capture;

    if (!payload.valid) {
      output.share_data(input);
      return;
    }

    if (payload.is_single) {
      output.allocate_single_value();
      output.set_single_value(payload.single_color);
    }
    else if (this->context().use_gpu() && payload.gpu_tex) {
      output.allocate_texture(payload.domain, true, ResultStorageType::GPUImage);
      if (output.gpu_texture()) {
        GPU_texture_copy(output.gpu_texture(), payload.gpu_tex);
      }
    }
    else if (!payload.cpu_pixels.is_empty()) {
      output.allocate_texture(payload.domain, false, ResultStorageType::CPUImage);
      std::memcpy(output.cpu_data_for_write().data(),
                  payload.cpu_pixels.data(),
                  payload.cpu_pixels.as_span().size_in_bytes());
    }
    else {
      output.share_data(input);
    }
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new TimeShiftOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeTimeShift"_ustr);
  ntype.ui_name = "Time Shift";
  ntype.ui_description =
      "Evaluate the upstream image graph at a shifted, absolute, clamped, or looped frame";
  ntype.nclass = NODE_CLASS_OP_COLOR;
  ntype.declare = node_declare;
  ntype.updatefunc = node_update;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_time_shift_cc
