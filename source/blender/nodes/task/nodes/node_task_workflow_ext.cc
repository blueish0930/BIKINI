/* SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_task_production_util.hh"

namespace blender::nodes::task_production {

static void declare_InspectObject(NodeDeclarationBuilder &b) {
  b.add_input<decl::Object>("Object"_ustr)
      .optional_label()
      .description("Object to inspect.");
  b.add_input<decl::Bool>("Evaluated"_ustr)
      .default_value(false)
      .description("Include geometry produced by modifiers and animation.");
  b.add_output<decl::String>("Name"_ustr).description("Object name.");
  b.add_output<decl::String>("Type"_ustr)
      .description("Blender object type identifier.");
  b.add_output<decl::Vector>("Location"_ustr).description("Local position.");
  b.add_output<decl::Vector>("Rotation"_ustr)
      .description("Local Euler angles in radians.");
  b.add_output<decl::Vector>("Scale"_ustr)
      .description("Local scale on each axis.");
  b.add_output<decl::Vector>("Dimensions"_ustr)
      .description("Size of the world-space bounding box.");
  b.add_output<decl::Vector>("Bounds Min"_ustr)
      .description("Smallest world coordinate on each axis.");
  b.add_output<decl::Vector>("Bounds Max"_ustr)
      .description("Largest world coordinate on each axis.");
  b.add_output<decl::Vector>("Bounds Center"_ustr)
      .description("Center of the world-space bounding box.");
  b.add_output<decl::Int>("Vertex Count"_ustr)
      .description("Number of mesh vertices.");
  b.add_output<decl::Int>("Face Count"_ustr)
      .description("Number of mesh polygons.");
  b.add_output<decl::Int>("Triangle Count"_ustr)
      .description("Number of triangles after tessellation.");
  b.add_output<decl::Int>("Ngon Count"_ustr)
      .description("Number of mesh faces with at least five corners.");
  b.add_output<decl::Int>("UV Count"_ustr)
      .description("Number of mesh UV maps.");
  b.add_output<decl::Int>("Material Count"_ustr)
      .description("Number of material slots.");
  b.add_output<decl::Int>("Modifier Count"_ustr)
      .description("Number of modifiers on the object.");
  b.add_output<decl::Bool>("Has Non-Uniform Scale"_ustr)
      .description("Whether world-space scale differs between axes.");
}

static void register_InspectObject() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeInspectObject"_ustr);
  type.ui_name = "Inspect Object";
  type.ui_description =
      "Read object transforms, world bounds, and geometry statistics.";
  type.nclass = NODE_CLASS_INPUT;
  type.declare = declare_InspectObject;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_InspectObject)

static void declare_EventHook(NodeDeclarationBuilder &b) {
  static const EnumPropertyItem event_items[] = {
      {0, "ON_SAVE_PRE", 0, "ON_SAVE_PRE",
       "Run before Blender writes a Blend file."},
      {1, "ON_SAVE_POST", 0, "ON_SAVE_POST",
       "Run after Blender writes a Blend file."},
      {2, "ON_RENDER_COMPLETE", 0, "ON_RENDER_COMPLETE",
       "Run when a render job finishes successfully."},
      {3, "ON_RENDER_WRITE", 0, "ON_RENDER_WRITE",
       "Run after a render frame is written to disk."},
      {4, "ON_LOAD_POST", 0, "ON_LOAD_POST",
       "Run after a new Blend file is loaded in this session."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Event", event_items,
       "Choose which Blender event starts this branch.");
  b.add_input<decl::Bool>("Enabled"_ustr)
      .default_value(true)
      .description("Allow this hook to run while its task tree is armed.");
  add_exec_output(b, "Exec"_ustr)
      .description("Start the connected branch when Blender dispatches the "
                   "selected event.");
  b.add_output<decl::String>("File Path"_ustr)
      .description(
          "Path of the current Blend file or the render frame just written.");
}

static void register_EventHook() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeEventHook"_ustr);
  type.ui_name = "Event Hook";
  type.ui_description = "Start an execution branch when a selected Blender "
                        "lifecycle event occurs.";
  type.nclass = NODE_CLASS_OP_VECTOR;
  type.declare = declare_EventHook;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_EventHook)

static void declare_EditFCurves(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Objects whose action curves are edited.");
  static const EnumPropertyItem operation_items[] = {
      {0, "ADD_CYCLES", 0, "ADD_CYCLES",
       "Repeat keyframes outside their original range."},
      {1, "ADD_NOISE", 0, "ADD_NOISE",
       "Add procedural noise to the animation values."},
      {2, "CLEAR_MODIFIERS", 0, "CLEAR_MODIFIERS",
       "Remove all modifiers from the matching curves."},
      {3, "SHIFT_TIME", 0, "SHIFT_TIME",
       "Move keyframes and handles by a frame offset."},
      {4, "SCALE_TIME", 0, "SCALE_TIME",
       "Scale keyframe timing around the pivot frame."},
      {5, "SET_INTERPOLATION", 0, "SET_INTERPOLATION",
       "Change interpolation on existing keyframes."},
      {6, "SAMPLE_TO_KEYS", 0, "SAMPLE_TO_KEYS",
       "Sample the evaluated curve and replace the selected interval with "
       "keys."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items,
       "Choose how to edit the matching animation curves.");
  searchable_string(b, "Data Path Filter"_ustr,
                    "Match animation RNA paths using wildcards.", "*");
  static const EnumPropertyItem before_mode_items[] = {
      {0, "REPEAT", 0, "REPEAT", "Repeat the same values each cycle."},
      {1, "REPEAT_OFFSET", 0, "REPEAT_OFFSET",
       "Offset each cycle by the difference between the first and last "
       "values."},
      {2, "MIRROR", 0, "MIRROR",
       "Reverse the curve direction on alternating cycles."},
      {3, "NONE", 0, "NONE", "Disable cycling on this side."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Before Mode", before_mode_items,
       "Extrapolation before the first key.");
  static const EnumPropertyItem after_mode_items[] = {
      {0, "REPEAT", 0, "REPEAT", "Repeat the same values each cycle."},
      {1, "REPEAT_OFFSET", 0, "REPEAT_OFFSET",
       "Offset each cycle by the difference between the first and last "
       "values."},
      {2, "MIRROR", 0, "MIRROR",
       "Reverse the curve direction on alternating cycles."},
      {3, "NONE", 0, "NONE", "Disable cycling on this side."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "After Mode", after_mode_items, "Extrapolation after the last key.");
  b.add_input<decl::Float>("Noise Scale"_ustr)
      .default_value(10)
      .min(0.001)
      .max(100000)
      .description("Time scale of the noise pattern.");
  b.add_input<decl::Float>("Noise Strength"_ustr)
      .default_value(1)
      .min(-100000)
      .max(100000)
      .description("Amplitude of the noise factor.");
  b.add_input<decl::Float>("Noise Phase"_ustr)
      .default_value(0)
      .min(-100000)
      .max(100000)
      .description("Phase used to shift the noise pattern.");
  static const EnumPropertyItem blend_type_items[] = {
      {0, "REPLACE", 0, "REPLACE",
       "Use the noise modifier result as the curve value."},
      {1, "ADD", 0, "ADD", "Add the noise contribution to the curve value."},
      {2, "SUBTRACT", 0, "SUBTRACT",
       "Subtract the noise contribution from the curve value."},
      {3, "MULTIPLY", 0, "MULTIPLY", "Multiply the curve value by noise."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Blend Type", blend_type_items,
       "Combine the noise with the underlying animation value.");
  b.add_input<decl::Float>("Frame Offset"_ustr)
      .default_value(0)
      .min(-1048574)
      .max(1048574)
      .description("Move the keys and handles by this number of frames.");
  b.add_input<decl::Float>("Time Scale"_ustr)
      .default_value(1)
      .min(0.001)
      .max(100000)
      .description("Multiply the time between keys and the pivot.");
  b.add_input<decl::Float>("Pivot Frame"_ustr)
      .default_value(1)
      .min(-1048574)
      .max(1048574)
      .description("Anchor frame for time scaling.");
  static const EnumPropertyItem interpolation_items[] = {
      {0, "BEZIER", 0, "BEZIER", "Interpolate with the keyframe handles."},
      {1, "LINEAR", 0, "LINEAR",
       "Interpolate along a straight line between keys."},
      {2, "CONSTANT", 0, "CONSTANT", "Hold the value until the next key."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Interpolation", interpolation_items,
       "Choose interpolation between existing keys.");
  b.add_input<decl::Int>("Frame Start"_ustr)
      .default_value(1)
      .min(-1048574)
      .max(1048574)
      .description("First frame included in sampling.");
  b.add_input<decl::Int>("Frame End"_ustr)
      .default_value(250)
      .min(-1048574)
      .max(1048574)
      .description("Last frame included in sampling.");
  b.add_input<decl::Int>("Frame Step"_ustr)
      .default_value(1)
      .min(1)
      .max(1048574)
      .description("Frames between sampled keys.");
  add_exec_output(b).description("Continue after the action succeeds.");
}

static void register_EditFCurves() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeEditFCurves"_ustr);
  type.ui_name = "Edit F-Curves";
  type.ui_description =
      "Modify animation curves, keyframe timing, and interpolation.";
  type.nclass = NODE_CLASS_GEOMETRY;
  type.declare = declare_EditFCurves;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_EditFCurves)

static void declare_EditArmature(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Armature objects to edit.");
  static const EnumPropertyItem operation_items[] = {
      {0, "ADD_BONE", 0, "ADD_BONE",
       "Create a bone from the supplied head and tail."},
      {1, "SET_BONE", 0, "SET_BONE", "Update the named bone in Edit Mode."},
      {2, "REMOVE_BONE", 0, "REMOVE_BONE", "Delete the named bone."},
      {3, "SYMMETRIZE", 0, "SYMMETRIZE",
       "Mirror selected bones across the armature X axis."},
      {4, "ALIGN_ROLL", 0, "ALIGN_ROLL",
       "Recalculate roll for the selected bones."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items,
       "Choose the edit to apply to the armature.");
  searchable_string(b, "Bone Name"_ustr,
                    "Name of the bone. Leave empty to select all for mirroring "
                    "or roll alignment.");
  b.add_input<decl::Vector>("Head"_ustr)
      .default_value(float3(0, 0, 0))
      .description("Bone head in armature-local coordinates.");
  b.add_input<decl::Vector>("Tail"_ustr)
      .default_value(float3(0, 0, 1))
      .description("Bone tail in armature-local coordinates.");
  b.add_input<decl::Float>("Roll"_ustr)
      .subtype(PROP_ANGLE)
      .default_value(0.0)
      .min(-6.283185307179586)
      .max(6.283185307179586)
      .description("Roll angle around the bone's length.");
  searchable_string(
      b, "Parent Bone"_ustr,
      "Parent bone name. Leave empty to preserve the existing parent.");
  b.add_input<decl::Bool>("Use Connect"_ustr)
      .default_value(false)
      .description("Connect the bone head to the parent tail.");
  b.add_input<decl::Bool>("Use Deform"_ustr)
      .default_value(true)
      .description("Allow this bone to deform geometry.");
  static const EnumPropertyItem direction_items[] = {
      {0, "NEGATIVE_X", 0, "NEGATIVE_X",
       "Mirror from negative X to positive X."},
      {1, "POSITIVE_X", 0, "POSITIVE_X",
       "Mirror from positive X to negative X."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Direction", direction_items,
       "Choose the direction to mirror bones across X.");
  static const EnumPropertyItem roll_type_items[] = {
      {0, "GLOBAL_POS_Z", 0, "GLOBAL_POS_Z",
       "Align roll to positive global Z."},
      {1, "GLOBAL_NEG_Z", 0, "GLOBAL_NEG_Z",
       "Align roll to negative global Z."},
      {2, "GLOBAL_POS_Y", 0, "GLOBAL_POS_Y",
       "Align roll to positive global Y."},
      {3, "GLOBAL_NEG_Y", 0, "GLOBAL_NEG_Y",
       "Align roll to negative global Y."},
      {4, "LOCAL_POS_Z", 0, "LOCAL_POS_Z", "Align roll to positive local Z."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Roll Type", roll_type_items,
       "Axis and space used to recalculate roll.");
  add_exec_output(b).description("Continue after the action succeeds.");
}

static void register_EditArmature() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeEditArmature"_ustr);
  type.ui_name = "Edit Armature";
  type.ui_description = "Create, edit, mirror, or align bones in an armature.";
  type.nclass = NODE_CLASS_GEOMETRY;
  type.declare = declare_EditArmature;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_EditArmature)

static void declare_ViewportPlayblast(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  b.add_input<decl::String>("Output Path"_ustr)
      .subtype(PROP_FILEPATH)
      .default_value("//playblast/preview.png")
      .optional_label()
      .description("Output file or animation path prefix.");
  b.add_input<decl::Bool>("Animation"_ustr)
      .default_value(false)
      .description("Capture the scene frame range instead of a single frame.");
  b.add_input<decl::Object>("Camera"_ustr)
      .optional_label()
      .description(
          "Camera to use for the preview, or the current camera when empty.");
  static const EnumPropertyItem shading_mode_items[] = {
      {0, "SOLID", 0, "SOLID", "Use solid Workbench shading."},
      {1, "WIREFRAME", 0, "WIREFRAME",
       "Draw geometry as edges in the viewport."},
      {2, "MATERIAL", 0, "MATERIAL",
       "Preview materials in a windowed viewport."},
      {3, "RENDERED", 0, "RENDERED",
       "Use rendered shading in a windowed viewport."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Shading Mode", shading_mode_items,
       "Choose the viewport shading mode used for the capture.");
  b.add_input<decl::Bool>("Show Overlays"_ustr)
      .default_value(true)
      .description("Include viewport overlays in a windowed capture.");
  b.add_input<decl::Bool>("Show Wireframe"_ustr)
      .default_value(false)
      .description("Display wireframes over shaded objects.");
  b.add_input<decl::Bool>("Burn-In Stamp"_ustr)
      .default_value(true)
      .description("Burn frame number, camera, and filename into the preview.");
  b.add_input<decl::String>("Stamp Note"_ustr)
      .optional_label()
      .description("Additional text to burn into the preview.");
  add_exec_output(b).description("Continue after the action succeeds.");
  b.add_output<decl::String>("Output Path"_ustr)
      .description("Absolute image or animation output path.");
}

static void register_ViewportPlayblast() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeViewportPlayblast"_ustr);
  type.ui_name = "Viewport Playblast";
  type.ui_description = "Capture a viewport preview or render a Workbench "
                        "preview in background mode.";
  type.nclass = NODE_CLASS_OUTPUT;
  type.declare = declare_ViewportPlayblast;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_ViewportPlayblast)

static void declare_SetupText(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Text objects to edit.");
  b.add_input<decl::String>("Body Text"_ustr)
      .optional_label()
      .description("Text content, including line breaks.");
  b.add_input<decl::String>("Font File"_ustr)
      .subtype(PROP_FILEPATH)
      .optional_label()
      .description(
          "Font file to load, or leave empty to retain the current font.");
  b.add_input<decl::Float>("Size"_ustr)
      .default_value(1)
      .min(0.001)
      .max(10000)
      .description("Size of the text.");
  b.add_input<decl::Float>("Extrude"_ustr)
      .default_value(0)
      .min(0)
      .max(1000)
      .description("Depth of the text extrusion.");
  b.add_input<decl::Float>("Bevel Depth"_ustr)
      .default_value(0)
      .min(0)
      .max(1000)
      .description("Round the edges by this depth.");
  static const EnumPropertyItem align_x_items[] = {
      {0, "LEFT", 0, "LEFT", "Align each line to the left."},
      {1, "CENTER", 0, "CENTER", "Center the text on the selected axis."},
      {2, "RIGHT", 0, "RIGHT", "Align each line to the right."},
      {3, "JUSTIFY", 0, "JUSTIFY",
       "Expand word spaces to fill the line width."},
      {4, "FLUSH", 0, "FLUSH", "Distribute characters across the line width."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Align X", align_x_items, "Choose horizontal text alignment.");
  static const EnumPropertyItem align_y_items[] = {
      {0, "TOP_BASELINE", 0, "TOP_BASELINE",
       "Align to the baseline of the first line."},
      {1, "TOP", 0, "TOP", "Align to the top of the text block."},
      {2, "CENTER", 0, "CENTER", "Center the text on the selected axis."},
      {3, "BOTTOM", 0, "BOTTOM", "Align to the bottom of the text block."},
      {4, "BOTTOM_BASELINE", 0, "BOTTOM_BASELINE",
       "Align to the baseline of the last line."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Align Y", align_y_items, "Choose vertical text alignment.");
  add_exec_output(b).description("Continue after the action succeeds.");
}

static void register_SetupText() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeSetupText"_ustr);
  type.ui_name = "Setup Text";
  type.ui_description =
      "Set the content, font, geometry, and alignment of text objects.";
  type.nclass = NODE_CLASS_GEOMETRY;
  type.declare = declare_SetupText;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_SetupText)

static void declare_ViewportDisplay(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Objects whose viewport or render display is changed.");
  static const EnumPropertyItem display_type_items[] = {
      {0, "KEEP", 0, "KEEP", "Preserve the current viewport display mode."},
      {1, "TEXTURED", 0, "TEXTURED", "Allow the object to display textures."},
      {2, "SOLID", 0, "SOLID", "Use solid Workbench shading."},
      {3, "WIRE", 0, "WIRE", "Draw the object as edges."},
      {4, "BOUNDS", 0, "BOUNDS", "Draw only the object's bounds."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Display Type", display_type_items,
       "Choose how the objects are drawn in the viewport.");
  b.add_input<decl::Bool>("Show Wire"_ustr)
      .default_value(false)
      .description("Draw an object wireframe overlay.");
  b.add_input<decl::Bool>("Show Name"_ustr)
      .default_value(false)
      .description("Display object names in the viewport.");
  b.add_input<decl::Bool>("Show In Front"_ustr)
      .default_value(false)
      .description("Draw the objects in front of other geometry.");
  b.add_input<decl::Bool>("Set Object Color"_ustr)
      .default_value(false)
      .description("Write the specified object display color.");
  b.add_input<decl::Color>("Object Color"_ustr)
      .default_value(ColorGeometry4f(1, 1, 1, 1))
      .description("Color used by object-color viewport shading.");
  b.add_input<decl::Bool>("Hide Viewport"_ustr)
      .default_value(false)
      .description("Hide the objects in every viewport.");
  b.add_input<decl::Bool>("Hide Render"_ustr)
      .default_value(false)
      .description("Exclude the objects from renders.");
  b.add_input<decl::Bool>("Selectable"_ustr)
      .default_value(true)
      .description("Allow the objects to be selected.");
  add_exec_output(b).description("Continue after the action succeeds.");
}

static void register_ViewportDisplay() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeViewportDisplay"_ustr);
  type.ui_name = "Viewport Display";
  type.ui_description =
      "Change object visibility, selection, and viewport drawing options.";
  type.nclass = NODE_CLASS_GEOMETRY;
  type.declare = declare_ViewportDisplay;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_ViewportDisplay)

} // namespace blender::nodes::task_production
