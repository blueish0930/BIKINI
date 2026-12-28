/* SPDX-FileCopyrightText: 2024 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_math_euler.hh"
#include "BLI_math_vector_c.hh"

#include "GPU_material.hh"

#include "NOD_geometry_nodes_gizmos.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_function_util.hh"

namespace blender::nodes::node_fn_input_rotation_cc {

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

  b.add_input<decl::Rotation>("Rotation"_ustr)
      .hide_value()
      .optional_label()
      .description("Input rotation value to pass through when linked")
      .custom_draw([](CustomSocketDrawParams &params) {
        if (input_is_live_linked(params.node)) {
          params.draw_standard(params.layout);
          return;
        }
        if (params.tree.type == NTREE_TASK) {
          ui::Layout &row = params.layout.row(true);
          PropertyRNA *property = RNA_struct_find_property(&params.node_ptr, "rotation_euler");
          const int count = RNA_property_array_length(&params.node_ptr, property);
          for (int index = 0; index < count; index++) {
            row.prop(&params.node_ptr, property, index, 0, UI_ITEM_NONE, "", ICON_NONE);
          }
          return;
        }
        params.layout.alignment_set(ui::LayoutAlign::Expand);
        ui::Layout &row = params.layout.row(true);
        row.column(true).prop(
            &params.node_ptr, "rotation_euler", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
        if (gizmos::value_node_has_gizmo(params.tree, params.node)) {
          if (bNodeSocket *out_sock = params.node.outputs.first()) {
            PointerRNA out_ptr = RNA_pointer_create_discrete(
                &params.tree.id, RNA_NodeSocket, out_sock);
            row.prop(&out_ptr, "pin_gizmo", UI_ITEM_NONE, "", ICON_GIZMO);
          }
        }
      });
  b.add_output<decl::Rotation>("Rotation"_ustr)
      .optional_label()
      .align_with_previous()
      .description("Rotation value from the linked input or Euler fields");
}

static void node_update(bNodeTree * /*ntree*/, bNode *node)
{
  bNodeSocket *in = node->inputs.first();
  const auto *storage = static_cast<const NodeInputRotation *>(node->storage);
  if (in && storage && !input_is_live_linked(*node) && in->default_value) {
    copy_v3_v3(in->default_value_typed<bNodeSocketValueRotation>()->value_euler,
               storage->rotation_euler);
  }
}

static void node_build_multi_function(NodeMultiFunctionBuilder &builder)
{
  const bNode &bnode = builder.node();
  if (input_is_live_linked(bnode)) {
    static auto fn = mf::build::SI1_SO<math::Quaternion, math::Quaternion>(
        "Rotation Passthrough", [](const math::Quaternion &rot) { return rot; });
    builder.set_matching_fn(fn);
    return;
  }
  const NodeInputRotation &node_storage = *static_cast<const NodeInputRotation *>(bnode.storage);
  const math::EulerXYZ euler_rotation(node_storage.rotation_euler[0],
                                      node_storage.rotation_euler[1],
                                      node_storage.rotation_euler[2]);
  const math::Quaternion quat = math::to_quaternion(euler_rotation);
  builder.construct_and_set_matching_fn_cb([quat]() {
    return mf::build::SI1_SO<math::Quaternion, math::Quaternion>(
        "Rotation Constant", [quat](const math::Quaternion & /*ignored*/) { return quat; });
  });
}

static int node_gpu_material(GPUMaterial *mat,
                             bNode *node,
                             bNodeExecData * /*execdata*/,
                             GPUNodeStack *in,
                             GPUNodeStack *out)
{
  if (input_is_live_linked(*node) && in && in[0].link) {
    out[0].link = in[0].link;
    out[0].type = in[0].type;
    out[0].sockettype = in[0].sockettype;
    out[0].hasoutput = true;
    return 1;
  }
  const NodeInputRotation &storage = *static_cast<const NodeInputRotation *>(node->storage);
  return GPU_node_graph_link(GPU_material_node_graph(*mat),
                             "euler_to_rotation",
                             {GPU_uniform(float3(storage.rotation_euler))},
                             {&out[0].link});
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  NodeInputRotation *data = MEM_new<NodeInputRotation>(__func__);
  node->storage = data;
}

static void node_register()
{
  static bke::bNodeType ntype;

  fn_cmp_node_type_base(&ntype, "FunctionNodeInputRotation"_ustr, FN_NODE_INPUT_ROTATION);
  ntype.ui_name = "Rotation";
  ntype.ui_description =
      "Provide a rotation value that can be connected to other nodes in the tree";
  ntype.enum_name_legacy = "INPUT_ROTATION";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.updatefunc = node_update;
  ntype.gpu_fn = node_gpu_material;
  bke::node_type_storage(ntype,
                         "NodeInputRotation",
                         node_free_standard_storage<NodeInputRotation>,
                         node_copy_standard_storage<NodeInputRotation>);
  ntype.build_multi_function = node_build_multi_function;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_fn_input_rotation_cc
