/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLT_translation.hh"

#include "DNA_node_types.h"

#include "RNA_types.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_task_util.hh"

namespace blender::nodes::node_task_partition_cc {

NODE_STORAGE_FUNCS(NodeTaskPartition)

static const EnumPropertyItem mode_items[] = {
    {0, "REGEX", 0, "REGEX", "Group items using a regular expression with group and optional role"},
    {1, "PREFIX_SUFFIX", 0, "PREFIX_SUFFIX", "Split item stem on last separator into group and role"},
    {2, "BUNDLE_KEY", 0, "BUNDLE_KEY", "Group input Bundles by a shared key value"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  eNodeSocketDatatype item_type = SOCK_STRING;
  if (const bNode *node = b.node_or_null()) {
    if (node->storage != nullptr) {
      const eNodeSocketDatatype stored = eNodeSocketDatatype(node_storage(*node).item_socket_type);
      if (ELEM(stored, SOCK_STRING, SOCK_OBJECT, SOCK_BUNDLE)) {
        item_type = stored;
      }
    }
  }

  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(mode_items)
      .default_value(MenuValue(0))
      .description("Grouping strategy (Regex pattern, Prefix/Suffix separator, or Bundle Key)");
  b.add_input(item_type, "Items"_ustr)
      .structure_type(StructureType::List)
      .description("Input list of strings, objects, or bundles to partition into groups");
  b.add_input<decl::String>("Pattern"_ustr)
      .default_value(R"(^(?P<group>.+)_(?P<role>high|low)(?:\.[^.]+)?$)")
      .description("Regex with named group/role captures in Regex mode, or separator in Prefix/Suffix mode");
  b.add_input<decl::String>("Key Name"_ustr)
      .default_value("group")
      .description("Bundle key name used to group input Bundles in Bundle Key mode");

  b.add_output<decl::Bundle>("Groups"_ustr)
      .structure_type(StructureType::List)
      .description("Ordered list of group Bundles containing group, items, count, and matched role keys");
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  node->storage = MEM_new<NodeTaskPartition>(__func__);
}

static void node_layout(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.use_property_split_set(true);
  layout.use_property_decorate_set(false);
  layout.prop(ptr, "item_type", UI_ITEM_NONE, IFACE_("Type"), ICON_NONE);
}

static void node_register()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodePartition"_ustr);
  ntype.ui_name = "Partition";
  ntype.ui_description = "Group strings, objects, or bundles by regex, prefix/suffix, or bundle key";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.draw_buttons = node_layout;
  bke::node_type_storage(ntype,
                         "NodeTaskPartition",
                         node_free_standard_storage<NodeTaskPartition>,
                         node_copy_standard_storage<NodeTaskPartition>);
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_task_partition_cc
