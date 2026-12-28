/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup shdnodes
 */

#include "node_shader_util.hh"

#include "FN_multi_function_builder.hh"

#include "NOD_geometry_nodes_gizmos.hh"
#include "NOD_multi_function.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

namespace blender {

namespace nodes::node_shader_value_cc {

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

static void sh_node_value_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Float>("Value"_ustr)
      .hide_value()
      .optional_label()
      .description("Input scalar value to pass through when linked")
      .custom_draw([](CustomSocketDrawParams &params) {
        if (input_is_live_linked(params.node)) {
          params.draw_standard(params.layout);
          return;
        }
        bNodeSocket *out_sock = params.node.outputs.first();
        if (!out_sock) {
          return;
        }
        PointerRNA out_ptr = RNA_pointer_create_discrete(
            &params.tree.id, RNA_NodeSocket, out_sock);
        params.layout.alignment_set(ui::LayoutAlign::Expand);
        ui::Layout &row = params.layout.row(true);
        row.prop(&out_ptr, "default_value", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
        if (gizmos::value_node_has_gizmo(params.tree, params.node)) {
          row.prop(&out_ptr, "pin_gizmo", UI_ITEM_NONE, "", ICON_GIZMO);
        }
      });
  b.add_output<decl::Float>("Value"_ustr)
      .optional_label()
      .align_with_previous()
      .description("Scalar value from the linked input or number field");
}

static void sh_node_value_update(bNodeTree * /*ntree*/, bNode *node)
{
  bNodeSocket *in = node->inputs.first();
  bNodeSocket *out = node->outputs.first();
  if (in && out && !input_is_live_linked(*node) && in->default_value && out->default_value) {
    in->default_value_typed<bNodeSocketValueFloat>()->value =
        out->default_value_typed<bNodeSocketValueFloat>()->value;
  }
}

static int gpu_shader_value(GPUMaterial *mat,
                            bNode *node,
                            bNodeExecData * /*execdata*/,
                            GPUNodeStack *in,
                            GPUNodeStack *out)
{
  if (input_is_live_linked(*node) && in && in[0].link) {
    return GPU_node_graph_stack_link(GPU_material_node_graph(*mat), node, "set_value", in, out);
  }
  const bNodeSocket *socket = node->outputs.first();
  float value = static_cast<bNodeSocketValueFloat *>(socket->default_value)->value;
  return GPU_node_graph_link(
      GPU_material_node_graph(*mat), "set_value", {GPU_uniform(value)}, {&out->link});
}

static void sh_node_value_build_multi_function(NodeMultiFunctionBuilder &builder)
{
  const bNode &bnode = builder.node();
  if (input_is_live_linked(bnode)) {
    static auto fn = mf::build::SI1_SO<float, float>(
        "Value Passthrough", [](const float value) { return value; });
    builder.set_matching_fn(fn);
    return;
  }
  const bNodeSocket *bsocket = bnode.outputs.first();
  const float val = static_cast<const bNodeSocketValueFloat *>(bsocket->default_value)->value;
  builder.construct_and_set_matching_fn_cb([val]() {
    return mf::build::SI1_SO<float, float>(
        "Value Constant", [val](const float /*ignored*/) { return val; });
  });
}

NODE_SHADER_MATERIALX_BEGIN
#ifdef WITH_MATERIALX
{
  NodeItem value = get_output_default("Value", NodeItem::Type::Float);
  return create_node("constant", NodeItem::Type::Float, {{"value", value}});
}
#endif
NODE_SHADER_MATERIALX_END

}  // namespace nodes::node_shader_value_cc

void register_node_type_sh_value()
{
  namespace file_ns = nodes::node_shader_value_cc;

  static bke::bNodeType ntype;

  common_node_type_base(&ntype, "ShaderNodeValue"_ustr, SH_NODE_VALUE);
  ntype.ui_name = "Value";
  ntype.ui_description = "Input numerical values to other nodes in the tree";
  ntype.enum_name_legacy = "VALUE";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = file_ns::sh_node_value_declare;
  ntype.updatefunc = file_ns::sh_node_value_update;
  ntype.gpu_fn = file_ns::gpu_shader_value;
  ntype.build_multi_function = file_ns::sh_node_value_build_multi_function;
  ntype.materialx_fn = file_ns::node_shader_materialx;
  ntype.deduplicate_equal = bke::node_equal_common;
  ntype.deduplicate_hash = bke::node_hash_common;

  bke::node_register_type(ntype);
}

}  // namespace blender
