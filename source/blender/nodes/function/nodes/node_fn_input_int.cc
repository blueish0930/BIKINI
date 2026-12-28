/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_function_util.hh"
#include "node_shader_util.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "NOD_geometry_nodes_gizmos.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

namespace blender::nodes::node_fn_input_int_cc {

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

  b.add_input<decl::Int>("Integer"_ustr)
      .hide_value()
      .optional_label()
      .description("Input integer value to pass through when linked")
      .custom_draw([](CustomSocketDrawParams &params) {
        if (input_is_live_linked(params.node)) {
          params.draw_standard(params.layout);
          return;
        }
        params.layout.alignment_set(ui::LayoutAlign::Expand);
        ui::Layout &row = params.layout.row(true);
        row.prop(&params.node_ptr, "integer", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
        if (gizmos::value_node_has_gizmo(params.tree, params.node)) {
          if (bNodeSocket *out_sock = params.node.outputs.first()) {
            PointerRNA out_ptr = RNA_pointer_create_discrete(
                &params.tree.id, RNA_NodeSocket, out_sock);
            row.prop(&out_ptr, "pin_gizmo", UI_ITEM_NONE, "", ICON_GIZMO);
          }
        }
      });
  b.add_output<decl::Int>("Integer"_ustr)
      .optional_label()
      .align_with_previous()
      .description("Integer value from the linked input or number field");
}

static void node_update(bNodeTree * /*ntree*/, bNode *node)
{
  bNodeSocket *in = node->inputs.first();
  const auto *storage = static_cast<const NodeInputInt *>(node->storage);
  if (in && storage && !input_is_live_linked(*node) && in->default_value) {
    in->default_value_typed<bNodeSocketValueInt>()->value = storage->integer;
  }
}

static int gpu_shader_int(GPUMaterial *mat,
                          bNode *node,
                          bNodeExecData * /*execdata*/,
                          GPUNodeStack *in,
                          GPUNodeStack *out)
{
  if (input_is_live_linked(*node) && in && in[0].link) {
    return GPU_node_graph_stack_link(GPU_material_node_graph(*mat), node, "set_int", in, out);
  }
  NodeInputInt *node_storage = static_cast<NodeInputInt *>(node->storage);
  int integer = node_storage->integer;
  return GPU_node_graph_link(
      GPU_material_node_graph(*mat), "set_int", {GPU_uniform(integer)}, {&out->link});
}

static void node_build_multi_function(NodeMultiFunctionBuilder &builder)
{
  const bNode &bnode = builder.node();
  if (input_is_live_linked(bnode)) {
    static auto fn = mf::build::SI1_SO<int, int>(
        "Integer Passthrough", [](const int value) { return value; });
    builder.set_matching_fn(fn);
    return;
  }
  NodeInputInt *node_storage = static_cast<NodeInputInt *>(bnode.storage);
  const int val = node_storage->integer;
  builder.construct_and_set_matching_fn_cb([val]() {
    return mf::build::SI1_SO<int, int>(
        "Integer Constant", [val](const int /*ignored*/) { return val; });
  });
}

NODE_SHADER_MATERIALX_BEGIN
#ifdef WITH_MATERIALX
{
  NodeItem integer = get_output_default("Integer", NodeItem::Type::Integer);
  return create_node("constant", NodeItem::Type::Integer, {{"value", integer}});
}
#endif
NODE_SHADER_MATERIALX_END

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  NodeInputInt *data = MEM_new<NodeInputInt>(__func__);
  node->storage = data;
}

static void node_register()
{
  static bke::bNodeType ntype;

  common_node_type_base(&ntype, "FunctionNodeInputInt"_ustr, FN_NODE_INPUT_INT);
  ntype.ui_name = "Integer";
  ntype.ui_description =
      "Provide an integer value that can be connected to other nodes in the tree";
  ntype.enum_name_legacy = "INPUT_INT";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.updatefunc = node_update;
  ntype.gpu_fn = gpu_shader_int;
  bke::node_type_storage(ntype,
                         "NodeInputInt",
                         node_free_standard_storage<NodeInputInt>,
                         node_copy_standard_storage<NodeInputInt>);
  ntype.build_multi_function = node_build_multi_function;
  ntype.materialx_fn = node_shader_materialx;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_fn_input_int_cc
