/* SPDX-FileCopyrightText: 2024 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "COM_node_operation.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_input_object_cc {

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

  b.add_input<decl::Object>("Object"_ustr)
      .hide_value()
      .optional_label()
      .description("Input object reference to pass through when linked")
      .custom_draw([](CustomSocketDrawParams &params) {
        if (input_is_live_linked(params.node)) {
          params.draw_standard(params.layout);
          return;
        }
        params.layout.alignment_set(ui::LayoutAlign::Expand);
        params.layout.prop(&params.node_ptr, "object", ui::ITEM_R_SPLIT_EMPTY_NAME, "", ICON_NONE);
      });
  b.add_output<decl::Object>("Object"_ustr)
      .optional_label()
      .align_with_previous()
      .description("Object reference from the linked input or object selector");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (input_is_live_linked(params.node())) {
    params.set_output("Object"_ustr, params.extract_input<Object *>("Object"_ustr));
    return;
  }
  Object *object = reinterpret_cast<Object *>(params.node().id);
  params.set_output("Object"_ustr, object);
}

using namespace blender::compositor;

class InputObjectOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    Result &result = this->get_result("Object"_ustr);
    if (input_is_live_linked(this->node())) {
      result.share_data(this->get_input("Object"_ustr));
      return;
    }
    Object *object = reinterpret_cast<Object *>(this->node().id);
    result.allocate_single_value();
    result.set_single_value(object);
  }

  bool uses_asynchronous_execution() const override
  {
    return false;
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new InputObjectOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_cmp_node_type_base(&ntype, "GeometryNodeInputObject"_ustr, GEO_NODE_INPUT_OBJECT);
  ntype.ui_name = "Object";
  ntype.ui_description = "Output a single object";
  ntype.enum_name_legacy = "INPUT_OBJECT";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_input_object_cc
