/* SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_task_production_util.hh"

namespace blender::nodes::task_production {

static void declare_ColorRenderSetup(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  static const EnumPropertyItem operation_items[] = {
      {0, "COLOR_MANAGEMENT", 0, "COLOR_MANAGEMENT",
       "Set the display, view transform, look, exposure, and gamma."},
      {1, "RENDER_ENGINE", 0, "RENDER_ENGINE",
       "Set the engine, sampling, denoising, and film settings."},
      {2, "ADD_AOV", 0, "ADD_AOV",
       "Add a named shader AOV to the chosen view layer."},
      {3, "REMOVE_AOV", 0, "REMOVE_AOV",
       "Remove the named shader AOV from the view layer."},
      {4, "ADD_LIGHT_GROUP", 0, "ADD_LIGHT_GROUP",
       "Create a named light group in the view layer."},
      {5, "ASSIGN_LIGHT_GROUP", 0, "ASSIGN_LIGHT_GROUP",
       "Assign the selected objects to the named light group."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items,
       "Choose which render settings to change.");
  auto color_choice = [&](UString name, const char *description, const char *default_value) {
    b.add_input<decl::String>(name)
        .default_value(default_value)
        .custom_draw([](CustomSocketDrawParams &p) {
          if (p.socket.is_directly_linked()) {
            p.draw_standard(p.layout);
          }
          else {
            p.layout.prop(&p.socket_ptr, "task_color_choice", UI_ITEM_NONE, p.label.c_str(), ICON_NONE);
          }
        })
        .description(description);
  };
  color_choice("Display Device"_ustr, "Color display device.", "sRGB");
  color_choice("View Transform"_ustr, "View transform used to display scene colors.", "AgX");
  color_choice("Look"_ustr, "Optional contrast or artistic look.", "");
  b.add_input<decl::Float>("Exposure"_ustr)
      .default_value(0)
      .min(-10)
      .max(10)
      .description("Exposure adjustment in stops.");
  b.add_input<decl::Float>("Gamma"_ustr)
      .default_value(1)
      .min(0.01)
      .max(5)
      .description("Gamma applied to displayed colors.");
  static const EnumPropertyItem engine_items[] = {
      {0, "CYCLES", 0, "CYCLES", "Use the Cycles path-tracing renderer."},
      {1, "BLENDER_EEVEE", 0, "BLENDER_EEVEE",
       "Use the EEVEE rasterization-based renderer."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Engine", engine_items, "Render engine for the scene.");
  static const EnumPropertyItem device_items[] = {
      {0, "CPU", 0, "CPU", "Run Cycles on the processor."},
      {1, "GPU", 0, "GPU", "Run Cycles on the configured GPU devices."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Device", device_items, "Compute device for Cycles.");
  b.add_input<decl::Int>("Samples"_ustr)
      .default_value(64)
      .min(1)
      .max(65536)
      .description("Render samples per pixel.");
  b.add_input<decl::Bool>("Use Denoise"_ustr)
      .default_value(true)
      .description("Enable render denoising when supported.");
  b.add_input<decl::Bool>("Transparent Film"_ustr)
      .default_value(false)
      .description("Render the background as transparent.");
  searchable_string(b, "View Layer Name"_ustr,
                    "View layer to edit, or current layer when empty.");
  searchable_string(b, "Name"_ustr, "AOV or light group name.");
  static const EnumPropertyItem aov_type_items[] = {
      {0, "COLOR", 0, "COLOR", "Use a color with alpha."},
      {1, "VALUE", 0, "VALUE",
       "Output a single scalar per pixel in this pass."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "AOV Type", aov_type_items, "Choose a color or scalar render pass.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Objects assigned to the light group.");
  add_exec_output(b).description("Continue after the action succeeds.");
}

static void register_ColorRenderSetup() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeColorRenderSetup"_ustr);
  type.ui_name = "Color & Render Setup";
  type.ui_description = "Configure color management, render settings, shader "
                        "AOVs, and light groups.";
  type.nclass = NODE_CLASS_OUTPUT;
  type.declare = declare_ColorRenderSetup;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_ColorRenderSetup)

static void declare_VSESequencer(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  static const EnumPropertyItem operation_items[] = {
      {0, "ADD_MOVIE", 0, "ADD_MOVIE",
       "Insert a movie file on the chosen sequencer channel."},
      {1, "ADD_IMAGE_SEQUENCE", 0, "ADD_IMAGE_SEQUENCE",
       "Insert a matching image sequence as one strip."},
      {2, "ADD_AUDIO", 0, "ADD_AUDIO",
       "Insert an audio file with the specified playback volume."},
      {3, "ADD_TEXT", 0, "ADD_TEXT",
       "Create a text overlay on the chosen sequencer channel."},
      {4, "ADD_COLOR", 0, "ADD_COLOR",
       "Create a solid-color strip for the specified frame range."},
      {5, "ADD_CROSSFADE", 0, "ADD_CROSSFADE",
       "Blend the outgoing strip into the incoming strip over their overlap."},
      {6, "CLEAR_CHANNEL", 0, "CLEAR_CHANNEL",
       "Remove strips from the selected sequencer channel."},
      {7, "CLEAR_ALL", 0, "CLEAR_ALL",
       "Remove every strip from the current sequencer timeline."},
      {8, "RENDER_TIMELINE", 0, "RENDER_TIMELINE",
       "Render the scene's frame range using the sequencer output."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items, "Choose the sequencer edit.");
  searchable_string(b, "Strip Name"_ustr, "Name of the new strip.");
  b.add_input<decl::Int>("Channel"_ustr)
      .default_value(1)
      .min(1)
      .max(128)
      .description("Sequencer channel index.");
  b.add_input<decl::Int>("Start Frame"_ustr)
      .default_value(1)
      .description("Frame where the strip begins.");
  b.add_input<decl::Int>("Duration"_ustr)
      .default_value(60)
      .min(1)
      .max(1000000)
      .description("Number of frames occupied by the effect strip.");
  b.add_input<decl::String>("File Path"_ustr)
      .subtype(PROP_FILEPATH)
      .optional_label()
      .description("Source video or audio file.");
  directory_input(b, "Image Directory"_ustr,
                  "Directory containing the image sequence.");
  b.add_input<decl::String>("File Pattern"_ustr)
      .default_value("*.png")
      .optional_label()
      .description("Wildcard expression for image sequence filenames.");
  b.add_input<decl::String>("Text"_ustr)
      .optional_label()
      .description("Text displayed by the strip.");
  b.add_input<decl::Float>("Font Size"_ustr)
      .default_value(48)
      .min(4)
      .max(500)
      .description("Text size in pixels.");
  b.add_input<decl::Color>("Text Color"_ustr)
      .default_value(ColorGeometry4f(1, 1, 1, 1))
      .description("Color of the text.");
  b.add_input<decl::Float>("Location X"_ustr)
      .default_value(0.5)
      .min(0)
      .max(1)
      .description("Horizontal normalized text position.");
  b.add_input<decl::Float>("Location Y"_ustr)
      .default_value(0.1)
      .min(0)
      .max(1)
      .description("Vertical normalized text position.");
  b.add_input<decl::Color>("Strip Color"_ustr)
      .default_value(ColorGeometry4f(0, 0, 0, 1))
      .description("Solid color used by the strip.");
  b.add_input<decl::Float>("Volume"_ustr)
      .default_value(1)
      .min(0)
      .max(4)
      .description("Playback volume multiplier.");
  searchable_string(b, "From Strip"_ustr,
                    "Optional outgoing strip for the crossfade.");
  searchable_string(b, "To Strip"_ustr,
                    "Optional incoming strip for the crossfade.");
  b.add_input<decl::String>("Output Path"_ustr)
      .subtype(PROP_FILEPATH)
      .optional_label()
      .description("Render output path or file prefix.");
  add_exec_output(b).description("Continue after the action succeeds.");
  b.add_output<decl::Int>("End Frame"_ustr)
      .description("Exclusive end frame for placing a following strip.");
}

static void register_VSESequencer() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeVSESequencer"_ustr);
  type.ui_name = "VSE Sequencer";
  type.ui_description =
      "Assemble media and effects on video tracks and render the timeline.";
  type.nclass = NODE_CLASS_OUTPUT;
  type.declare = declare_VSESequencer;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_VSESequencer)

static void declare_GreasePencil(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  static const EnumPropertyItem operation_items[] = {
      {0, "CREATE_GP_OBJECT", 0, "CREATE_GP_OBJECT",
       "Create an empty Grease Pencil object and return it."},
      {1, "SETUP_LINE_ART", 0, "SETUP_LINE_ART",
       "Generate strokes with a Line Art modifier on the selected object."},
      {2, "MANAGE_LAYER", 0, "MANAGE_LAYER",
       "Add, remove, or configure a drawing layer."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items, "Choose a Grease Pencil operation.");
  b.add_input<decl::String>("Name"_ustr)
      .default_value("GreasePencil")
      .optional_label()
      .description("Name of the new Grease Pencil object.");
  b.add_input<decl::Collection>("Collection"_ustr)
      .optional_label()
      .description("Collection receiving the new object.");
  b.add_input<decl::Object>("GP Object"_ustr)
      .optional_label()
      .description("Grease Pencil object to edit.");
  static const EnumPropertyItem source_type_items[] = {
      {0, "SCENE", 0, "SCENE", "Use the scene as the source or owner."},
      {1, "COLLECTION", 0, "COLLECTION",
       "Use the selected collection as the source or owner."},
      {2, "OBJECT", 0, "OBJECT",
       "Use the selected object as the source or owner."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Source Type", source_type_items,
       "Choose where Line Art reads geometry.");
  b.add_input<decl::Collection>("Source Collection"_ustr)
      .optional_label()
      .description("Collection used as the Line Art source.");
  b.add_input<decl::Object>("Source Object"_ustr)
      .optional_label()
      .description("Object used as the Line Art source.");
  searchable_string(b, "Layer Name"_ustr,
                    "Destination or managed drawing layer.", "Lines");
  b.add_input<decl::Material>("Material"_ustr)
      .optional_label()
      .description("Stroke material, or create a black stroke material.");
  b.add_input<decl::Int>("Thickness"_ustr)
      .default_value(25)
      .min(1)
      .max(200)
      .description("Width of Line Art strokes.");
  b.add_input<decl::Float>("Crease Threshold"_ustr)
      .subtype(PROP_ANGLE)
      .default_value(2.443460952792061)
      .min(0.0)
      .max(3.141592653589793)
      .description("Angle threshold for crease edges.");
  b.add_input<decl::Bool>("Use Contour"_ustr)
      .default_value(true)
      .description("Generate silhouette edges.");
  b.add_input<decl::Bool>("Use Crease"_ustr)
      .default_value(true)
      .description("Generate sharp crease edges.");
  b.add_input<decl::Bool>("Use Intersection"_ustr)
      .default_value(true)
      .description("Generate geometry intersection edges.");
  static const EnumPropertyItem layer_action_items[] = {
      {0, "ADD", 0, "ADD", "Create the named drawing layer if it is missing."},
      {1, "REMOVE", 0, "REMOVE",
       "Delete the named drawing layer and its drawings."},
      {2, "CONFIGURE", 0, "CONFIGURE",
       "Set opacity, visibility, and editing lock for the layer."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Layer Action", layer_action_items,
       "Choose how to edit the drawing layer.");
  b.add_input<decl::Float>("Opacity"_ustr)
      .default_value(1)
      .min(0)
      .max(1)
      .description("Drawing layer opacity.");
  b.add_input<decl::Bool>("Hide"_ustr)
      .default_value(false)
      .description("Hide the drawing layer.");
  b.add_input<decl::Bool>("Lock"_ustr)
      .default_value(false)
      .description("Lock the drawing layer against editing.");
  add_exec_output(b).description("Continue after the action succeeds.");
  b.add_output<decl::Object>("GP Object"_ustr)
      .description("New Grease Pencil object.");
}

static void register_GreasePencil() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeGreasePencil"_ustr);
  type.ui_name = "Grease Pencil / Line Art";
  type.ui_description =
      "Create Grease Pencil objects and configure drawing layers and Line Art.";
  type.nclass = NODE_CLASS_GEOMETRY;
  type.declare = declare_GreasePencil;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_GreasePencil)

} // namespace blender::nodes::task_production
