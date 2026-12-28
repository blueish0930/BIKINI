/* SPDX-License-Identifier: GPL-2.0-or-later */
#pragma once

#include "BKE_node_runtime.hh"
#include "BLI_span.hh"
#include "DNA_node_types.h"
#include "ED_node.hh"
#include "RNA_types.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_task_util.hh"

namespace blender::nodes::task_production {

inline void directory_input(NodeDeclarationBuilder &b, UString name,
                            const char *description) {
  b.add_input<decl::String>(name)
      .optional_label()
      .custom_draw([](CustomSocketDrawParams &p) {
        if (p.socket.is_directly_linked()) {
          p.draw_standard(p.layout);
        } else {
          p.layout.prop(&p.socket_ptr, "directory_path", UI_ITEM_NONE, "",
                        ICON_NONE);
        }
      })
      .description(description);
}

inline void searchable_string(NodeDeclarationBuilder &b, UString name,
                              const char *description,
                              const char *default_value = "") {
  b.add_input<decl::String>(name)
      .default_value(default_value)
      .optional_label()
      .custom_draw([](CustomSocketDrawParams &p) {
        if (p.socket.is_directly_linked()) {
          p.draw_standard(p.layout);
        } else {
          ed::space_node::node_task_add_string_search_button(
              p.node, p.socket_ptr, "default_value", "task_target_name",
              p.layout, p.label.c_str());
        }
      })
      .description(description);
}

inline void menu(NodeDeclarationBuilder &b, const char *name,
                 Span<EnumPropertyItem> items, const char *description) {
  b.add_input<decl::Menu>(UString(name))
      .static_items(items)
      .default_value(MenuValue(0))
      .description(description);
}

} // namespace blender::nodes::task_production
