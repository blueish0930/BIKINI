/* SPDX-FileCopyrightText: 2026 Blender Authors
 * SPDX-License-Identifier: GPL-2.0-or-later */
#include "RNA_access.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"
#include "node_task_util.hh"
namespace blender::nodes::node_task_constants_cc {
static void reg(const char *id, const char *name, const char *description,
                const eNodeSocketDatatype type, bke::NodeDeclareFunction declare)
{
  /* Node types have application lifetime. */
  bke::bNodeType *ntype = MEM_new<bke::bNodeType>(__func__);
  task_node_type_base(ntype, UString(id));
  ntype->free_self = [](bke::bNodeType *type) { MEM_delete(type); };
  ntype->ui_name = name;
  ntype->ui_description = description;
  ntype->nclass = NODE_CLASS_INPUT;
  ntype->declare = declare;
  if (type == SOCK_OBJECT) {
    ntype->draw_buttons = [](ui::Layout &layout, bContext *, PointerRNA *ptr) {
      layout.prop(ptr, "use_active_object", UI_ITEM_NONE, std::nullopt, ICON_NONE);
    };
  }
  bke::node_register_type(*ntype);
}
static void node_register()
{
  reg("TaskNodeInputObject", "Object", "Select an object or use the active object at task execution", SOCK_OBJECT, [](NodeDeclarationBuilder &b) {
    b.use_custom_socket_order();
    b.allow_any_socket_order();
    b.add_input<decl::Object>("Object"_ustr).optional_label().description("Select an object or use the active object at task execution");
    b.add_output<decl::Object>("Object"_ustr).align_with_previous().custom_draw([](CustomSocketDrawParams &) {}).description("Select an object or use the active object at task execution");
  });
  reg("TaskNodeInputCollection", "Collection", "Select a collection datablock", SOCK_COLLECTION, [](NodeDeclarationBuilder &b) {
    b.use_custom_socket_order();
    b.allow_any_socket_order();
    b.add_input<decl::Collection>("Collection"_ustr).optional_label().description("Select a collection datablock");
    b.add_output<decl::Collection>("Collection"_ustr).align_with_previous().custom_draw([](CustomSocketDrawParams &) {}).description("Select a collection datablock");
  });
  reg("TaskNodeInputMaterial", "Material", "Select a material datablock", SOCK_MATERIAL, [](NodeDeclarationBuilder &b) {
    b.use_custom_socket_order();
    b.allow_any_socket_order();
    b.add_input<decl::Material>("Material"_ustr).optional_label().description("Select a material datablock");
    b.add_output<decl::Material>("Material"_ustr).align_with_previous().custom_draw([](CustomSocketDrawParams &) {}).description("Select a material datablock");
  });
  reg("TaskNodeInputImage", "Image", "Select an image datablock", SOCK_IMAGE, [](NodeDeclarationBuilder &b) {
    b.use_custom_socket_order();
    b.allow_any_socket_order();
    b.add_input<decl::Image>("Image"_ustr).optional_label().description("Select an image datablock");
    b.add_output<decl::Image>("Image"_ustr).align_with_previous().custom_draw([](CustomSocketDrawParams &) {}).description("Select an image datablock");
  });
  reg("TaskNodeInputText", "Text", "Select a Blender text datablock", SOCK_TEXT_ID, [](NodeDeclarationBuilder &b) {
    b.use_custom_socket_order();
    b.allow_any_socket_order();
    b.add_input<decl::Text>("Text"_ustr).optional_label().description("Select a Blender text datablock");
    b.add_output<decl::Text>("Text"_ustr).align_with_previous().custom_draw([](CustomSocketDrawParams &) {}).description("Select a Blender text datablock");
  });
  reg("TaskNodeInputFilePath", "File Path", "Select a file path; supports Blender relative paths", SOCK_STRING, [](NodeDeclarationBuilder &b) {
    b.use_custom_socket_order();
    b.allow_any_socket_order();
    b.add_input<decl::String>("File Path"_ustr).subtype(PROP_FILEPATH).optional_label().description("Select a file path; supports Blender relative paths");
    b.add_output<decl::String>("File Path"_ustr).subtype(PROP_FILEPATH).align_with_previous().custom_draw([](CustomSocketDrawParams &) {}).description("Select a file path; supports Blender relative paths");
  });
  reg("TaskNodeInputFolderPath", "Folder Path", "Select a directory path; supports Blender relative paths", SOCK_STRING, [](NodeDeclarationBuilder &b) {
    b.use_custom_socket_order();
    b.allow_any_socket_order();
    b.add_input<decl::String>("Folder Path"_ustr).subtype(PROP_DIRPATH).optional_label().description("Select a directory path; supports Blender relative paths");
    b.add_output<decl::String>("Folder Path"_ustr).subtype(PROP_DIRPATH).align_with_previous().custom_draw([](CustomSocketDrawParams &) {}).description("Select a directory path; supports Blender relative paths");
  });
}
NOD_REGISTER_NODE(node_register)
}  // namespace blender::nodes::node_task_constants_cc
