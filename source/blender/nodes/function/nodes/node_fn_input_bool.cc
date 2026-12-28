/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_function_util.hh"
#include "node_shader_util.hh"

#include "NOD_geometry_nodes_gizmos.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

namespace blender::nodes::node_fn_input_bool_cc {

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

  b.add_input<decl::Bool>("Boolean"_ustr)
      .hide_value()
      .optional_label()
      .description("Input boolean value to pass through when linked")
      .custom_draw([](CustomSocketDrawParams &params) {
        if (input_is_live_linked(params.node)) {
          params.draw_standard(params.layout);
          return;
        }
        params.layout.alignment_set(ui::LayoutAlign::Expand);
        ui::Layout &row = params.layout.row(true);
        row.prop(&params.node_ptr,
                 "boolean",
                 ui::ITEM_R_SPLIT_EMPTY_NAME,
                 IFACE_("Boolean"),
                 ICON_NONE);
        if (gizmos::value_node_has_gizmo(params.tree, params.node)) {
          if (bNodeSocket *out_sock = params.node.outputs.first()) {
            PointerRNA out_ptr = RNA_pointer_create_discrete(
                &params.tree.id, RNA_NodeSocket, out_sock);
            row.prop(&out_ptr, "pin_gizmo", UI_ITEM_NONE, "", ICON_GIZMO);
          }
        }
      });
  b.add_output<decl::Bool>("Boolean"_ustr)
      .optional_label()
      .align_with_previous()
      .description("Boolean value from the linked input or toggle");
}

static void node_update(bNodeTree * /*ntree*/, bNode *node)
{
  bNodeSocket *in = node->inputs.first();
  const auto *storage = static_cast<const NodeInputBool *>(node->storage);
  if (in && storage && !input_is_live_linked(*node) && in->default_value) {
    in->default_value_typed<bNodeSocketValueBoolean>()->value = storage->boolean;
  }
}

static int gpu_shader_bool(GPUMaterial *mat,
                           bNode *node,
                           bNodeExecData * /*execdata*/,
                           GPUNodeStack *in,
                           GPUNodeStack *out)
{
  if (input_is_live_linked(*node) && in && in[0].link) {
    return GPU_node_graph_stack_link(GPU_material_node_graph(*mat), node, "set_bool", in, out);
  }
  NodeInputBool *node_storage = static_cast<NodeInputBool *>(node->storage);
  bool value = node_storage->boolean;
  return GPU_node_graph_link(
      GPU_material_node_graph(*mat), "set_bool", {GPU_uniform(value)}, {&out->link});
}

static void node_build_multi_function(NodeMultiFunctionBuilder &builder)
{
  const bNode &bnode = builder.node();
  if (input_is_live_linked(bnode)) {
    static auto fn = mf::build::SI1_SO<bool, bool>(
        "Boolean Passthrough", [](const bool value) { return value; });
    builder.set_matching_fn(fn);
    return;
  }
  NodeInputBool *node_storage = static_cast<NodeInputBool *>(bnode.storage);
  const bool val = node_storage->boolean != 0;
  builder.construct_and_set_matching_fn_cb([val]() {
    return mf::build::SI1_SO<bool, bool>(
        "Boolean Constant", [val](const bool /*ignored*/) { return val; });
  });
}

NODE_SHADER_MATERIALX_BEGIN
#ifdef WITH_MATERIALX
{
  NodeItem boolean = get_output_default("Boolean", NodeItem::Type::Boolean);
  return create_node("constant", NodeItem::Type::Boolean, {{"value", boolean}});
}
#endif
NODE_SHADER_MATERIALX_END

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  NodeInputBool *data = MEM_new<NodeInputBool>(__func__);
  node->storage = data;
}

static void node_register()
{
  static bke::bNodeType ntype;

  common_node_type_base(&ntype, "FunctionNodeInputBool"_ustr, FN_NODE_INPUT_BOOL);
  ntype.ui_name = "Boolean";
  ntype.ui_description =
      "Provide a True/False value that can be connected to other nodes in the tree";
  ntype.enum_name_legacy = "INPUT_BOOL";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.updatefunc = node_update;
  ntype.gpu_fn = gpu_shader_bool;
  bke::node_type_storage(ntype,
                         "NodeInputBool",
                         node_free_standard_storage<NodeInputBool>,
                         node_copy_standard_storage<NodeInputBool>);
  ntype.build_multi_function = node_build_multi_function;
  ntype.materialx_fn = node_shader_materialx;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_fn_input_bool_cc
