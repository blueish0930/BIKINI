/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <optional>

#include "BLI_math_vector_types.hh"
#include "BLI_set.hh"

#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_interface.hh"
#include "BKE_context.hh"

#include "NOD_socket_search_link.hh"

#include "node_task_util.hh"

namespace blender {

bool task_node_poll_default(const bke::bNodeType * /*ntype*/,
                            const bNodeTree *ntree,
                            const char **r_disabled_hint)
{
  if (!STREQ(ntree->idname, "TaskNodeTree")) {
    *r_disabled_hint = RPT_("Not a task node tree");
    return false;
  }
  return true;
}

void task_node_type_base(bke::bNodeType *ntype,
                         const UString idname,
                         const std::optional<int16_t> legacy_type)
{
  bke::node_type_base(*ntype, idname, legacy_type);

  ntype->poll = task_node_poll_default;
  ntype->insert_link = [](bke::NodeInsertLinkParams &params) {
    if (!node_insert_link_default(params)) return false;
    if (params.link.tonode == &params.node &&
        ELEM(StringRef(params.link.tosock->identifier), "Settings", "Arguments")) {
      if (bNodeSocket *mode = bke::node_find_socket(params.node, SOCK_IN, "Settings Mode"_ustr)) {
        mode->default_value_typed<bNodeSocketValueMenu>()->value = 0;
      }
    }
    return true;
  };
  ntype->gather_link_search_ops = [](nodes::GatherLinkSearchOpParams &params) {
    const bNodeSocket &other = params.other_socket();
    if (STREQ(other.idname, "NodeSocketTaskSettings")) {
      const std::string id = params.node_type().idname.ref();
      if (other.in_out == SOCK_IN) {
        if (id != "TaskNodeSettings") return;
        params.add_item("Settings", [](nodes::LinkSearchOpParams &link) {
          bNode &settings = link.add_node("TaskNodeSettings"_ustr);
          task_settings_bind(*CTX_data_main(&link.C), settings, link.node);
          link.update_and_connect_available_socket(settings, "Settings"_ustr);
        });
        return;
      }
      std::string socket;
      if (id == "TaskNodeModifyConstraints") socket = "Settings";
      else if (id == "TaskNodeModifyModifiers" || id == "TaskNodeExportAsset" ||
          id == "TaskNodeRender" || id == "TaskNodeBakeTexture") socket = "Settings Bundle";
      else if (id == "TaskNodeRunOperator") socket = "Settings Bundle";
      else if (id == "TaskNodeImportAsset") socket = "Settings Bundle";
      else return;
      params.add_item("Settings", [id, socket](nodes::LinkSearchOpParams &link) {
        bNode &action = link.add_node(UString(id));
        link.update_and_connect_available_socket_by_identifier(action, UString(socket));
      });
      return;
    }
    nodes::search_link_ops_for_basic_node(params);
  };
}

namespace nodes {

void declare_reflected_tree_inputs(NodeDeclarationBuilder &b,
                                   const bNodeTree &target_tree,
                                   const bool skip_geometry)
{
  target_tree.ensure_interface_cache();

  Set<UString> used_identifiers;
  for (const SocketDeclaration *existing : b.declaration().inputs) {
    used_identifiers.add(existing->identifier);
  }

  for (const bNodeTreeInterfaceSocket *io_socket : target_tree.interface_inputs()) {
    if (io_socket == nullptr) {
      continue;
    }
    const bke::bNodeSocketType &stype = io_socket->socket_typeinfo();
    if (&stype == &bke::NodeSocketTypeUndefined) {
      continue;
    }
    if (skip_geometry && stype.type == SOCK_GEOMETRY) {
      continue;
    }
    const UString identifier(io_socket->identifier);
    if (identifier.is_empty() || used_identifiers.contains(identifier)) {
      continue;
    }
    const StringRefNull sock_name = io_socket->name();
    const UString name(!sock_name.is_empty() ? sock_name.c_str() : io_socket->identifier);

    BaseSocketDeclarationBuilder *decl = nullptr;
    switch (stype.type) {
      case SOCK_FLOAT: {
        const auto &val = bke::node_interface::get_socket_data_as<bNodeSocketValueFloat>(
            *io_socket);
        decl = &b.add_input<decl::Float>(name, identifier)
                    .subtype(PropertySubType(val.subtype))
                    .default_value(val.value)
                    .min(val.min)
                    .max(val.max);
        break;
      }
      case SOCK_INT: {
        const auto &val = bke::node_interface::get_socket_data_as<bNodeSocketValueInt>(*io_socket);
        decl = &b.add_input<decl::Int>(name, identifier)
                    .subtype(PropertySubType(val.subtype))
                    .default_value(val.value)
                    .min(val.min)
                    .max(val.max);
        break;
      }
      case SOCK_BOOLEAN: {
        const auto &val = bke::node_interface::get_socket_data_as<bNodeSocketValueBoolean>(
            *io_socket);
        decl = &b.add_input<decl::Bool>(name, identifier).default_value(val.value);
        break;
      }
      case SOCK_VECTOR: {
        const auto &val = bke::node_interface::get_socket_data_as<bNodeSocketValueVector>(
            *io_socket);
        decl = &b.add_input<decl::Vector>(name, identifier)
                    .subtype(PropertySubType(val.subtype))
                    .dimensions(val.dimensions > 0 ? val.dimensions : 3)
                    .default_value(float4(val.value))
                    .min(val.min)
                    .max(val.max);
        break;
      }
      case SOCK_RGBA: {
        const auto &val = bke::node_interface::get_socket_data_as<bNodeSocketValueRGBA>(
            *io_socket);
        decl = &b.add_input<decl::Color>(name, identifier)
                    .default_value(ColorGeometry4f(val.value));
        break;
      }
      case SOCK_STRING: {
        const auto &val = bke::node_interface::get_socket_data_as<bNodeSocketValueString>(
            *io_socket);
        decl = &b.add_input<decl::String>(name, identifier)
                    .subtype(PropertySubType(val.subtype))
                    .default_value(val.value);
        break;
      }
      case SOCK_OBJECT:
        decl = &b.add_input<decl::Object>(name, identifier);
        break;
      case SOCK_COLLECTION:
        decl = &b.add_input<decl::Collection>(name, identifier);
        break;
      case SOCK_MATERIAL:
        decl = &b.add_input<decl::Material>(name, identifier);
        break;
      case SOCK_IMAGE:
        decl = &b.add_input<decl::Image>(name, identifier);
        break;
      case SOCK_TEXT_ID:
        decl = &b.add_input<decl::Text>(name, identifier);
        break;
      case SOCK_BUNDLE:
        decl = &b.add_input<decl::Bundle>(name, identifier);
        break;
      default:
        break;
    }

    if (decl != nullptr) {
      const StringRefNull desc = io_socket->description();
      decl->description(!desc.is_empty() ?
                            desc :
                            "Reflected input parameter from the referenced node tree");
      used_identifiers.add(identifier);
    }
  }
}

}  // namespace nodes

}  // namespace blender
