/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <optional>

#include "DNA_node_types.h"

#include "BKE_node_legacy_types.hh"

#include "node_util.hh"

#include "NOD_register.hh"
#include "NOD_socket.hh"
#include "NOD_socket_declarations.hh"
#include "NOD_socket_search_link.hh"
#include "NOD_task.hh"

namespace blender {

bool task_node_poll_default(const bke::bNodeType *ntype,
                            const bNodeTree *ntree,
                            const char **r_disabled_hint);

void task_node_type_base(bke::bNodeType *ntype,
                         UString idname,
                         std::optional<int16_t> legacy_type = std::nullopt);

namespace nodes {

inline decl::CustomTypeBuilder &add_exec_input(NodeDeclarationBuilder &b,
                                               const UString name = "Exec"_ustr,
                                               const UString identifier = ""_ustr)
{
  const UString id = identifier.is_empty() ? name : identifier;
  decl::CustomTypeBuilder &decl = b.add_input<decl::Custom>(name, id).idname(
      "NodeSocketTaskExec"_ustr);
  decl.description("Execution flow input");
  return decl;
}

inline decl::CustomTypeBuilder &add_exec_output(NodeDeclarationBuilder &b,
                                                const UString name = "Then"_ustr,
                                                const UString identifier = ""_ustr)
{
  const UString id = identifier.is_empty() ? name : identifier;
  decl::CustomTypeBuilder &decl = b.add_output<decl::Custom>(name, id).idname(
      "NodeSocketTaskExec"_ustr);
  decl.description("Execution flow output");
  return decl;
}

/**
 * Reflect supported interface input sockets from a GeometryNodeTree or ImageNodeTree onto a
 * Task bridge node declaration.
 */
void declare_reflected_tree_inputs(NodeDeclarationBuilder &b,
                                   const bNodeTree &target_tree,
                                   bool skip_geometry);

}  // namespace nodes

}  // namespace blender
