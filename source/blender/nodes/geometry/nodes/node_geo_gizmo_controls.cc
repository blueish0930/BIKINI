/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geometry_util.hh"

#include "NOD_rna_define.hh"
#include "RNA_enum_types.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

namespace blender::nodes::node_geo_gizmo_controls_cc {

NODE_STORAGE_FUNCS(NodeGeometryControlGizmo)

static void node_declare(NodeDeclarationBuilder &b)
{
  const bNode *node = b.node_or_null();
  if (!node || !node->storage) {
    return;
  }
  const auto &data = node_storage(*node);
  const bool slider = node->type_legacy == GEO_NODE_GIZMO_SLIDER;
  const bool stick = node->type_legacy == GEO_NODE_GIZMO_JOYSTICK;
  const bool screen = data.space == 0;
  b.add_input(eNodeSocketDatatype(data.data_type), "Value"_ustr)
      .hide_value()
      .multi_input()
      .description("Value controlled by the gizmo");
  const bool range = node->custom1 == 0;
  if (slider && data.data_type == SOCK_INT) {
    b.add_input<decl::Int>("Min"_ustr).available(range).description("Minimum value of the slider");
    b.add_input<decl::Int>("Max"_ustr)
        .default_value(10)
        .available(range)
        .description("Maximum value of the slider");
    b.add_input<decl::Int>("Step"_ustr)
        .default_value(1)
        .min(0)
        .description("Step size for discrete value adjustments");
  }
  else if (slider) {
    b.add_input<decl::Float>("Min"_ustr)
        .available(range)
        .description("Minimum value of the slider");
    b.add_input<decl::Float>("Max"_ustr)
        .default_value(1)
        .available(range)
        .description("Maximum value of the slider");
    b.add_input<decl::Float>("Step"_ustr)
        .min(0)
        .description("Step size for discrete value adjustments");
  }
  b.add_input<decl::String>("Label"_ustr).description("Text label displayed beside the gizmo");
  /* Keep both layouts in DNA so switching spaces preserves links and defaults.
   */
  b.add_input<decl::Vector>("Screen Position"_ustr)
      .default_value({0.15f,
                      stick    ? 0.20f
                      : slider ? 0.85f
                               : 0.72f,
                      0})
      .min(0)
      .max(1)
      .description("Normalized viewport coordinates from the bottom left, Z ignored")
      .available(screen);
  if (slider) {
    b.add_input<decl::Float>("Angle"_ustr)
        .subtype(PROP_ANGLE)
        .available(screen && range)
        .description("Screen-space orientation angle of the slider");
  }
  b.add_input<decl::Vector>("Position"_ustr)
      .subtype(PROP_TRANSLATION)
      .available(!screen)
      .description("3D position of the gizmo");
  if (slider) {
    b.add_input<decl::Vector>("Direction"_ustr)
        .default_value({1, 0, 0})
        .subtype(PROP_XYZ)
        .available(!screen && range)
        .description("3D direction along which the slider moves");
  }
  if (stick) {
    b.add_input<decl::Rotation>("Rotation"_ustr)
        .available(!screen)
        .description("3D orientation of the joystick plane");
  }
  const UString size_name = slider ? "Length"_ustr : stick ? "Radius"_ustr : "Size"_ustr;
  b.add_input<decl::Float>(size_name, "Pixels"_ustr)
      .default_value(slider  ? 200.0f
                     : stick ? 80.0f
                             : 30.0f)
      .min(0)
      .subtype(PROP_PIXEL)
      .available(screen)
      .description("Size of the gizmo in screen pixels");
  b.add_input<decl::Float>(size_name, "Distance"_ustr)
      .default_value(1.0f)
      .min(0)
      .subtype(PROP_DISTANCE)
      .available(!screen)
      .description("Size of the gizmo in 3D space");
  b.add_output<decl::Geometry>("Transform"_ustr)
      .description("Geometry transform output to attach the gizmo to");
}

static void node_init(bNodeTree *, bNode *node)
{
  auto *data = MEM_new<NodeGeometryControlGizmo>(__func__);
  node->storage = data;
  data->data_type = node->type_legacy == GEO_NODE_GIZMO_SLIDER   ? SOCK_FLOAT
                    : node->type_legacy == GEO_NODE_GIZMO_TOGGLE ? SOCK_BOOLEAN
                                                                 : SOCK_VECTOR;
}

static void node_layout(ui::Layout &layout, bContext *, PointerRNA *ptr)
{
  const auto &node = *static_cast<const bNode *>(ptr->data);
  if (node.type_legacy != GEO_NODE_GIZMO_JOYSTICK) {
    layout.prop(ptr, "data_type", UI_ITEM_NONE, "", ICON_NONE);
  }
  if (node.type_legacy == GEO_NODE_GIZMO_SLIDER) {
    layout.prop(ptr, "display_mode", UI_ITEM_NONE, "", ICON_NONE);
  }
  layout.prop(ptr, "space", UI_ITEM_NONE, "", ICON_NONE);
  if (node.type_legacy == GEO_NODE_GIZMO_JOYSTICK) {
    layout.prop(ptr, "color_id", UI_ITEM_NONE, "", ICON_NONE);
    layout.prop(ptr, "auto_reset", UI_ITEM_NONE, nullptr, ICON_NONE);
  }
}

static void node_register()
{
  static const EnumPropertyItem spaces[] = {
      {0, "SCREEN", 0, "Screen", "Anchor in normalized viewport coordinates"},
      {1, "WORLD", 0, "3D", "Follow the geometry transform"},
      {0, nullptr, 0, nullptr, nullptr}};
  static const EnumPropertyItem slider_types[] = {
      {SOCK_FLOAT, "FLOAT", 0, "Float", "Control a floating-point value"},
      {SOCK_INT, "INT", 0, "Integer", "Control an integer value"},
      {0, nullptr, 0, nullptr, nullptr}};
  static const EnumPropertyItem display_modes[] = {
      {0, "SLIDER", 0, "Slider", "Drag within a fixed minimum and maximum"},
      {1, "NUMBER", 0, "Number", "Drag to adjust, click to type, or use the step arrows"},
      {0, nullptr, 0, nullptr, nullptr}};
  static const EnumPropertyItem toggle_types[] = {
      {SOCK_BOOLEAN, "BOOLEAN", 0, "Boolean", "Toggle a boolean value on or off"},
      {SOCK_MENU, "MENU", 0, "Menu", "Select or cycle through menu items"},
      {0, nullptr, 0, nullptr, nullptr}};
  static bke::bNodeType types[3];
  auto add = [](bke::bNodeType &ntype, UString id, int number, const char *name, const char *legacy,
                const char *description) {
    geo_node_type_base(&ntype, id, number);
    ntype.ui_name = name;
    ntype.ui_description = description;
    ntype.enum_name_legacy = legacy;
    ntype.nclass = NODE_CLASS_INTERFACE;
    bke::node_type_storage(ntype, "NodeGeometryControlGizmo",
                           node_free_standard_storage<NodeGeometryControlGizmo>,
                           node_copy_standard_storage<NodeGeometryControlGizmo>);
    ntype.declare = node_declare;
    ntype.draw_buttons = node_layout;
    ntype.initfunc = node_init;
    if (number == GEO_NODE_GIZMO_TOGGLE) {
      /* Preserve integer links in files saved with the original three-way toggle. */
      ntype.blend_data_read_storage_content = [](bNodeTree &, bNode &node, BlendDataReader &) {
        if (node.storage && node_storage(node).data_type == SOCK_INT) {
          STRNCPY(node.idname, "GeometryNodeGizmoSlider");
          node.type_legacy = GEO_NODE_GIZMO_SLIDER;
          node.custom1 = 1;
        }
      };
    }
    bke::node_register_type(ntype);
    StructRNA *srna = ntype.rna_ext.srna;
    if (number == GEO_NODE_GIZMO_SLIDER) {
      RNA_def_node_enum(srna,
                        "display_mode",
                        "Display Mode",
                        "How the slider gizmo is drawn and edited",
                        display_modes,
                        NOD_inline_enum_accessors(custom1));
    }
    RNA_def_node_enum(srna,
                      "space",
                      "Space",
                      "Coordinate space in which the gizmo is positioned",
                      spaces,
                      NOD_storage_enum_accessors(space));
    RNA_def_node_enum(srna,
                      "color_id",
                      "Color",
                      "Theme color used to draw the gizmo",
                      rna_enum_geometry_nodes_gizmo_color_items,
                      NOD_storage_enum_accessors(color_id));
    if (number == GEO_NODE_GIZMO_JOYSTICK) {
      RNA_def_node_boolean(srna, "auto_reset", "Auto Reset", "Return to zero on release",
                           NOD_storage_boolean_accessors(flag, 1), true);
    }
    else {
      const bool slider = number == GEO_NODE_GIZMO_SLIDER;
      RNA_def_node_enum(srna,
                        "data_type",
                        "Data Type",
                        "Type of value controlled by the gizmo",
                        slider ? slider_types : toggle_types,
                        NOD_storage_enum_accessors(data_type),
                        slider ? SOCK_FLOAT : SOCK_BOOLEAN);
    }
  };
  add(types[0], "GeometryNodeGizmoSlider"_ustr, GEO_NODE_GIZMO_SLIDER, "Slider Gizmo",
      "GIZMO_SLIDER", "Adjust a number using a slider or numeric field");
  add(types[1], "GeometryNodeGizmoToggle"_ustr, GEO_NODE_GIZMO_TOGGLE, "Toggle Gizmo",
      "GIZMO_TOGGLE", "Toggle a boolean or select a menu item");
  add(types[2], "GeometryNodeGizmoJoystick"_ustr, GEO_NODE_GIZMO_JOYSTICK, "Joystick Gizmo",
      "GIZMO_JOYSTICK", "Drag a joystick to set an XY vector inside the unit disk");
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_gizmo_controls_cc
