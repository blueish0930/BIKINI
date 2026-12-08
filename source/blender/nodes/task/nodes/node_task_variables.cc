/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_string.hh"

#include "DNA_node_types.h"

#include "RNA_types.hh"
#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_variables_cc {

NODE_STORAGE_FUNCS(NodeTaskVariableRef)

static void resolve_variable_socket_type(const bNodeTree *tree,
                                         const bNode *node,
                                         eNodeSocketDatatype &r_type,
                                         PropertySubType &r_subtype)
{
  r_type = SOCK_FLOAT;
  r_subtype = PROP_NONE;
  if (tree == nullptr || node == nullptr || node->storage == nullptr) {
    return;
  }
  const auto &storage = node_storage(*node);
  if (storage.variable_name[0] == '\0' || tree->task_variables == nullptr) {
    return;
  }
  for (int i = 0; i < tree->task_variables_num; i++) {
    const NodeTaskVariable &var = tree->task_variables[i];
    if (STREQ(var.name, storage.variable_name)) {
      const eNodeSocketDatatype st = eNodeSocketDatatype(var.socket_type);
      if (socket_type_supported_in_task_script(st)) {
        r_type = st;
        if (st == SOCK_STRING && var.subtype == 1) {
          r_subtype = PROP_FILEPATH;
        }
      }
      return;
    }
  }
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  node->storage = MEM_new<NodeTaskVariableRef>(__func__);
}

static void draw_variable_selector(CustomSocketDrawParams &params)
{
  params.layout.alignment_set(ui::LayoutAlign::Expand);
  PointerRNA tree_ptr = RNA_id_pointer_create(&params.tree.id);
  params.layout.prop_search(&params.node_ptr, "variable_name", &tree_ptr, "task_variables", "", ICON_NONE);
}

static StructureType variable_structure(const NodeDeclarationBuilder &b)
{
  const bNode *node = b.node_or_null();
  const bNodeTree *tree = b.tree_or_null();
  if (node && tree && node->storage) {
    for (const int i : IndexRange(tree->task_variables_num)) {
      const NodeTaskVariable &var = tree->task_variables[i];
      if (STREQ(var.name, node_storage(*node).variable_name)) {
        return var.structure_type ? StructureType::List : StructureType::Single;
      }
    }
  }
  return StructureType::Single;
}

namespace get_variable {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  eNodeSocketDatatype socket_type = SOCK_FLOAT;
  PropertySubType subtype = PROP_NONE;
  resolve_variable_socket_type(b.tree_or_null(), b.node_or_null(), socket_type, subtype);

  if (socket_type == SOCK_STRING && subtype == PROP_FILEPATH) {
    b.add_output<decl::String>("Value"_ustr).subtype(PROP_FILEPATH).structure_type(variable_structure(b)).optional_label().custom_draw(draw_variable_selector)
        .description("Current value of the selected Local Variable");
  }
  else {
    b.add_output(socket_type, "Value"_ustr).structure_type(variable_structure(b)).optional_label().custom_draw(draw_variable_selector)
        .description("Current value of the selected Local Variable");
  }
}

static void register_node()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeGetVariable"_ustr);
  ntype.ui_name = "Get Local Variable";
  ntype.ui_description = "Read the current runtime value of a declared Local Variable";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  bke::node_type_storage(ntype,
                         "NodeTaskVariableRef",
                         node_free_standard_storage<NodeTaskVariableRef>,
                         node_copy_standard_storage<NodeTaskVariableRef>);
  bke::node_register_type(ntype);
}

}  // namespace get_variable

namespace set_variable {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  eNodeSocketDatatype socket_type = SOCK_FLOAT;
  PropertySubType subtype = PROP_NONE;
  resolve_variable_socket_type(b.tree_or_null(), b.node_or_null(), socket_type, subtype);

  add_exec_input(b, "Exec"_ustr).custom_draw(draw_variable_selector);
  add_exec_output(b, "Then"_ustr).align_with_previous().custom_draw([](CustomSocketDrawParams &) {});
  if (socket_type == SOCK_STRING && subtype == PROP_FILEPATH) {
    b.add_input<decl::String>("Value"_ustr).subtype(PROP_FILEPATH).structure_type(variable_structure(b)).optional_label()
        .description("New value assigned to the selected Local Variable");
  }
  else {
    b.add_input(socket_type, "Value"_ustr).structure_type(variable_structure(b)).optional_label()
        .description("New value assigned to the selected Local Variable");
  }

  if (socket_type == SOCK_STRING && subtype == PROP_FILEPATH) {
    b.add_output<decl::String>("Value"_ustr).subtype(PROP_FILEPATH).structure_type(variable_structure(b)).align_with_previous().custom_draw([](CustomSocketDrawParams &) {})
        .description("Updated local variable value passed through for downstream nodes");
  }
  else {
    b.add_output(socket_type, "Value"_ustr).structure_type(variable_structure(b)).align_with_previous().custom_draw([](CustomSocketDrawParams &) {})
        .description("Updated local variable value passed through for downstream nodes");
  }
}

static void register_node()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeSetVariable"_ustr);
  ntype.ui_name = "Set Local Variable";
  ntype.ui_description = "Update the runtime value of a declared Local Variable";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  bke::node_type_storage(ntype,
                         "NodeTaskVariableRef",
                         node_free_standard_storage<NodeTaskVariableRef>,
                         node_copy_standard_storage<NodeTaskVariableRef>);
  bke::node_register_type(ntype);
}

}  // namespace set_variable

static void node_register()
{
  get_variable::register_node();
  set_variable::register_node();
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_variables_cc
