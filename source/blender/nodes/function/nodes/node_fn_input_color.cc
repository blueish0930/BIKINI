/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_function_util.hh"

#include "BLI_math_vector_c.hh"

#include "UI_interface.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

namespace blender::nodes::node_fn_input_color_cc {

static bool input_is_live_linked(const bNode &node)
{
  const bNodeSocket *in = node.inputs.first();
  if (!in) {
    return false;
  }
  if (bke::node_tree_runtime::topology_cache_is_available(*in)) {
    return in->is_logically_linked();
  }
  return in->link != nullptr && (in->link->flag & NODE_LINK_MUTED) == 0 &&
         in->link->fromsock != nullptr;
}

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Color>("Color"_ustr)
      .default_value({0.5f, 0.5f, 0.5f, 1.0f})
      .hide_value()
      .optional_label()
      .description("Input color value to pass through when linked")
      .custom_draw([](CustomSocketDrawParams &params) {
        if (input_is_live_linked(params.node)) {
          params.draw_standard(params.layout);
          return;
        }
        params.layout.alignment_set(ui::LayoutAlign::Expand);
        if (params.tree.type == NTREE_TASK) {
          params.layout.prop(&params.node_ptr, "value", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
          return;
        }
        ui::Layout &col = params.layout.column(false);
        template_color_picker(&col, &params.node_ptr, "value", true, false, false, false);
        col.prop(&params.node_ptr, "value", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
      });
  b.add_output<decl::Color>("Color"_ustr)
      .optional_label()
      .align_with_previous()
      .description("Color value from the linked input or color picker");
}

static void node_update(bNodeTree * /*ntree*/, bNode *node)
{
  bNodeSocket *in = node->inputs.first();
  const auto *storage = static_cast<const NodeInputColor *>(node->storage);
  if (in && storage && !input_is_live_linked(*node) && in->default_value) {
    copy_v4_v4(in->default_value_typed<bNodeSocketValueRGBA>()->value, storage->color);
  }
}

static void node_build_multi_function(nodes::NodeMultiFunctionBuilder &builder)
{
  const bNode &bnode = builder.node();
  if (input_is_live_linked(bnode)) {
    static auto fn = mf::build::SI1_SO<ColorGeometry4f, ColorGeometry4f>(
        "Color Passthrough", [](const ColorGeometry4f &color) { return color; });
    builder.set_matching_fn(fn);
    return;
  }
  NodeInputColor *node_storage = static_cast<NodeInputColor *>(bnode.storage);
  ColorGeometry4f color = (ColorGeometry4f)node_storage->color;
  builder.construct_and_set_matching_fn_cb([color]() {
    return mf::build::SI1_SO<ColorGeometry4f, ColorGeometry4f>(
        "Color Constant", [color](const ColorGeometry4f & /*ignored*/) { return color; });
  });
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  NodeInputColor *data = MEM_new<NodeInputColor>(__func__);
  copy_v4_fl4(data->color, 0.5f, 0.5f, 0.5f, 1.0f);
  node->storage = data;
}

static void node_register()
{
  static bke::bNodeType ntype;

  fn_node_type_base(&ntype, "FunctionNodeInputColor"_ustr, FN_NODE_INPUT_COLOR);
  ntype.ui_name = "Color";
  ntype.ui_description = "Output a color value chosen with the color picker widget";
  ntype.enum_name_legacy = "INPUT_COLOR";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.updatefunc = node_update;
  bke::node_type_storage(ntype,
                         "NodeInputColor",
                         node_free_standard_storage<NodeInputColor>,
                         node_copy_standard_storage<NodeInputColor>);
  ntype.build_multi_function = node_build_multi_function;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_fn_input_color_cc
