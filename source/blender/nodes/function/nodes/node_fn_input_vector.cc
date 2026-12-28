/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_math_vector_c.hh"

#include "node_function_util.hh"
#include "node_shader_util.hh"

#include "NOD_geometry_nodes_gizmos.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

namespace blender::nodes::node_fn_input_vector_cc {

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

  int dimensions = 3;
  if (const bNode *node = b.node_or_null()) {
    const auto &storage = *static_cast<NodeInputVector *>(node->storage);
    dimensions = storage.dimensions;
  }
  b.add_input<decl::Vector>("Vector"_ustr)
      .dimensions(dimensions)
      .hide_value()
      .optional_label()
      .description("Input vector value to pass through when linked")
      .custom_draw([](CustomSocketDrawParams &params) {
        if (input_is_live_linked(params.node)) {
          params.draw_standard(params.layout);
          return;
        }
        if (params.tree.type == NTREE_TASK) {
          ui::Layout &row = params.layout.row(true);
          PropertyRNA *property = RNA_struct_find_property(&params.node_ptr, "vector");
          const int count = RNA_property_array_length(&params.node_ptr, property);
          for (int index = 0; index < count; index++) {
            row.prop(&params.node_ptr, property, index, 0, UI_ITEM_NONE, "", ICON_NONE);
          }
          return;
        }
        params.layout.alignment_set(ui::LayoutAlign::Expand);
        ui::Layout &row = params.layout.row(true);
        row.column(true).prop(
            &params.node_ptr, "vector", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
        if (gizmos::value_node_has_gizmo(params.tree, params.node)) {
          if (bNodeSocket *out_sock = params.node.outputs.first()) {
            PointerRNA out_ptr = RNA_pointer_create_discrete(
                &params.tree.id, RNA_NodeSocket, out_sock);
            row.prop(&out_ptr, "pin_gizmo", UI_ITEM_NONE, "", ICON_GIZMO);
          }
        }
      });
  b.add_output<decl::Vector>("Vector"_ustr)
      .dimensions(dimensions)
      .optional_label()
      .align_with_previous()
      .description("Vector value from the linked input or vector fields");
}

static void node_update(bNodeTree * /*ntree*/, bNode *node)
{
  bNodeSocket *in = node->inputs.first();
  const auto *storage = static_cast<const NodeInputVector *>(node->storage);
  if (in && storage && !input_is_live_linked(*node) && in->default_value) {
    copy_v4_v4(in->default_value_typed<bNodeSocketValueVector>()->value, storage->vector);
  }
}

static int gpu_shader_vector(GPUMaterial *mat,
                             bNode *node,
                             bNodeExecData * /*execdata*/,
                             GPUNodeStack *in,
                             GPUNodeStack *out)
{
  NodeInputVector *node_storage = static_cast<NodeInputVector *>(node->storage);
  if (input_is_live_linked(*node) && in && in[0].link) {
    return GPU_node_graph_stack_link(GPU_material_node_graph(*mat),
                                     node,
                                     node_storage->dimensions == 4 ? "set_rgba" : "set_rgb",
                                     in,
                                     out);
  }
  if (node_storage->dimensions == 4) {
    return GPU_node_graph_link(GPU_material_node_graph(*mat),
                               "set_rgba",
                               {GPU_uniform(float4(node_storage->vector))},
                               {&out->link});
  }
  return GPU_node_graph_link(GPU_material_node_graph(*mat),
                             "set_rgb",
                             {GPU_uniform(float3(node_storage->vector))},
                             {&out->link});
}

NODE_SHADER_MATERIALX_BEGIN
#ifdef WITH_MATERIALX
{
  NodeItem vector = get_output_default("Vector", NodeItem::Type::Vector3);
  return create_node("constant", NodeItem::Type::Vector3, {{"value", vector}});
}
#endif
NODE_SHADER_MATERIALX_END

static void node_build_multi_function(NodeMultiFunctionBuilder &builder)
{
  const bNode &bnode = builder.node();
  NodeInputVector *node_storage = static_cast<NodeInputVector *>(bnode.storage);
  const bool linked = input_is_live_linked(bnode);
  switch (node_storage->dimensions) {
    case 2: {
      if (linked) {
        static auto fn = mf::build::SI1_SO<float2, float2>(
            "Vector2 Passthrough", [](const float2 &v) { return v; });
        builder.set_matching_fn(fn);
      }
      else {
        const float2 vector(node_storage->vector);
        builder.construct_and_set_matching_fn_cb([vector]() {
          return mf::build::SI1_SO<float2, float2>(
              "Vector2 Constant", [vector](const float2 & /*ignored*/) { return vector; });
        });
      }
      break;
    }
    case 3: {
      if (linked) {
        static auto fn = mf::build::SI1_SO<float3, float3>(
            "Vector3 Passthrough", [](const float3 &v) { return v; });
        builder.set_matching_fn(fn);
      }
      else {
        const float3 vector(node_storage->vector);
        builder.construct_and_set_matching_fn_cb([vector]() {
          return mf::build::SI1_SO<float3, float3>(
              "Vector3 Constant", [vector](const float3 & /*ignored*/) { return vector; });
        });
      }
      break;
    }
    case 4: {
      if (linked) {
        static auto fn = mf::build::SI1_SO<float4, float4>(
            "Vector4 Passthrough", [](const float4 &v) { return v; });
        builder.set_matching_fn(fn);
      }
      else {
        const float4 vector(node_storage->vector);
        builder.construct_and_set_matching_fn_cb([vector]() {
          return mf::build::SI1_SO<float4, float4>(
              "Vector4 Constant", [vector](const float4 & /*ignored*/) { return vector; });
        });
      }
      break;
    }
  }
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  NodeInputVector *data = MEM_new<NodeInputVector>(__func__);
  node->storage = data;
}

static void node_layout_ex(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.use_property_split_set(true);
  layout.use_property_decorate_set(false);
  layout.prop(ptr, "vector_dimensions", UI_ITEM_NONE, std::nullopt, ICON_NONE);
}

static void node_register()
{
  static bke::bNodeType ntype;

  common_node_type_base(&ntype, "FunctionNodeInputVector"_ustr, FN_NODE_INPUT_VECTOR);
  ntype.ui_name = "Vector";
  ntype.ui_description = "Provide a vector value that can be connected to other nodes in the tree";
  ntype.enum_name_legacy = "INPUT_VECTOR";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.updatefunc = node_update;
  ntype.gpu_fn = gpu_shader_vector;
  ntype.draw_buttons_ex = node_layout_ex;
  bke::node_type_storage(ntype,
                         "NodeInputVector",
                         node_free_standard_storage<NodeInputVector>,
                         node_copy_standard_storage<NodeInputVector>);
  ntype.build_multi_function = node_build_multi_function;
  ntype.materialx_fn = node_shader_materialx;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_fn_input_vector_cc
