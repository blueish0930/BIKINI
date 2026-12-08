/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "node_task_production_util.hh"
namespace blender::nodes::task_production {
static void declare_SetTimeline(NodeDeclarationBuilder &b) {
  add_exec_input(b, "Exec"_ustr)
      .description("Run this node when execution reaches this input.");
  b.add_input<decl::Bool>("Set Frame"_ustr)
      .default_value(true)
      .description("Move the scene to the specified frame and subframe.");
  b.add_input<decl::Int>("Frame"_ustr)
      .default_value(1)
      .description("Frame position used by the operation.");
  b.add_input<decl::Float>("Subframe"_ustr)
      .min(0.0f)
      .max(0.999f)
      .default_value(0)
      .description("Fractional offset from the whole frame, from 0 up to but "
                   "excluding 1.");
  b.add_input<decl::Bool>("Set Frame Range"_ustr)
      .default_value(false)
      .description("Update the scene start, end, and frame step.");
  b.add_input<decl::Int>("Frame Start"_ustr)
      .default_value(1)
      .description("First frame of the range, inclusive.");
  b.add_input<decl::Int>("Frame End"_ustr)
      .default_value(250)
      .description("Last frame of the range, inclusive.");
  b.add_input<decl::Int>("Frame Step"_ustr)
      .min(1)
      .default_value(1)
      .description(
          "Interval between sampled frames. A value of 1 uses every frame.");
  b.add_input<decl::Bool>("Set FPS"_ustr)
      .default_value(false)
      .description("Update how many frames the scene plays per second.");
  b.add_input<decl::Float>("FPS"_ustr)
      .min(0.001f)
      .max(240.0f)
      .default_value(24)
      .description("Frames played per second.");
  add_exec_output(b, "Then"_ustr)
      .description("Continue execution after this node finishes successfully.");
  b.add_output<decl::Int>("Current Frame"_ustr)
      .description("Current whole frame after updating the scene.");
}
static void register_SetTimeline() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeSetTimeline"_ustr);
  type.ui_name = "Set Timeline";
  type.ui_description =
      "Change the current frame, playback range, or frame rate of the scene.";
  type.nclass = NODE_CLASS_OP_VECTOR;
  type.declare = declare_SetTimeline;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_SetTimeline)
static void declare_Keyframe(NodeDeclarationBuilder &b) {
  add_exec_input(b, "Exec"_ustr)
      .description("Run this node when execution reaches this input.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Objects that the operation affects.");
  static const EnumPropertyItem operation_items[] = {
      {0, "INSERT", 0, "INSERT", "Insert keys at the specified frame."},
      {1, "DELETE", 0, "DELETE",
       "Delete matching keys at the specified frame."},
      {2, "CLEAR_ALL", 0, "CLEAR_ALL",
       "Clear all entries of the kind handled by this node."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items,
       "Choose what this node does. The available parameters depend on the "
       "operation.");
  static const EnumPropertyItem target_items[] = {
      {0, "LOCATION", 0, "LOCATION", "Use the location channels."},
      {1, "ROTATION", 0, "ROTATION", "Use the active rotation representation."},
      {2, "SCALE", 0, "SCALE", "Use the scale channels."},
      {3, "LOC_ROT_SCALE", 0, "LOC_ROT_SCALE",
       "Use all transform channels together."},
      {4, "DATA_PATH", 0, "DATA_PATH",
       "Use the named RNA property and optional array index."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Target", target_items,
       "Choose the property or transform channels to key.");
  b.add_input<decl::String>("Data Path"_ustr)
      .optional_label()
      .custom_draw([](CustomSocketDrawParams &p) {
        if (p.socket.is_directly_linked())
          p.draw_standard(p.layout);
        else
          ed::space_node::node_task_add_property_search_button(
              p.node, p.socket_ptr, p.layout);
      })
      .description("RNA path to the animated property, such as location or "
                   "rotation_euler.");
  b.add_input<decl::Int>("Index"_ustr)
      .default_value(-1)
      .description("Array element to key. Use -1 for all components.");
  b.add_input<decl::Float>("Frame"_ustr)
      .default_value(1)
      .description("Frame at which to insert or delete keys. Fractional frames are supported.");
  static const EnumPropertyItem interpolation_items[] = {
      {0, "KEEP", 0, "KEEP", "Leave keyframe interpolation unchanged."},
      {1, "BEZIER", 0, "BEZIER", "Use Bezier handles to shape interpolation."},
      {2, "LINEAR", 0, "LINEAR",
       "Interpolate at a constant rate between keys."},
      {3, "CONSTANT", 0, "CONSTANT",
       "Hold each key's value until the next key."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Interpolation", interpolation_items,
       "Interpolation assigned to the inserted keys.");
  add_exec_output(b, "Then"_ustr)
      .description("Continue execution after this node finishes successfully.");
}
static void register_Keyframe() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeKeyframe"_ustr);
  type.ui_name = "Keyframe";
  type.ui_description = "Insert or delete keyframes on object transforms or a "
                        "named RNA property.";
  type.nclass = NODE_CLASS_OP_VECTOR;
  type.declare = declare_Keyframe;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_Keyframe)
static void declare_ActionNLA(NodeDeclarationBuilder &b) {
  add_exec_input(b, "Exec"_ustr)
      .description("Run this node when execution reaches this input.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Objects that the operation affects.");
  static const EnumPropertyItem operation_items[] = {
      {0, "ASSIGN_ACTION", 0, "ASSIGN_ACTION",
       "Make an existing action active."},
      {1, "CLEAR_ACTION", 0, "CLEAR_ACTION",
       "Unlink the active action from each object."},
      {2, "DUPLICATE_ACTION", 0, "DUPLICATE_ACTION",
       "Copy the active action and assign the copy."},
      {3, "PUSH_DOWN_TO_NLA", 0, "PUSH_DOWN_TO_NLA",
       "Move the active action into an NLA strip."},
      {4, "CLEAR_NLA_TRACKS", 0, "CLEAR_NLA_TRACKS",
       "Remove all NLA tracks from the target objects."},
      {5, "SET_TRACK_MUTE", 0, "SET_TRACK_MUTE",
       "Mute or unmute the named NLA track."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items,
       "Choose what this node does. The available parameters depend on the "
       "operation.");
  searchable_string(
      b, "Action Name"_ustr,
      "Name of the action to assign, or the name of the new duplicate.");
  searchable_string(b, "Track Name"_ustr,
                    "Name of the NLA track to create or edit.");
  b.add_input<decl::Bool>("Mute"_ustr)
      .default_value(true)
      .description("Exclude the track from animation evaluation when enabled.");
  add_exec_output(b, "Then"_ustr)
      .description("Continue execution after this node finishes successfully.");
}
static void register_ActionNLA() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeActionNLA"_ustr);
  type.ui_name = "Action / NLA";
  type.ui_description = "Assign and duplicate actions or manage their "
                        "non-linear animation tracks.";
  type.nclass = NODE_CLASS_OP_VECTOR;
  type.declare = declare_ActionNLA;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_ActionNLA)
static void declare_ShapeKeys(NodeDeclarationBuilder &b) {
  add_exec_input(b, "Exec"_ustr)
      .description("Run this node when execution reaches this input.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Objects that the operation affects.");
  static const EnumPropertyItem operation_items[] = {
      {0, "SET_VALUE", 0, "SET_VALUE",
       "Change the named shape key's influence."},
      {1, "ADD", 0, "ADD", "Create a new entry with the supplied settings."},
      {2, "NEW_FROM_MIX", 0, "NEW_FROM_MIX",
       "Create a shape key from the current mixed shape."},
      {3, "REMOVE", 0, "REMOVE", "Remove the named entry."},
      {4, "CLEAR_ALL", 0, "CLEAR_ALL",
       "Clear all entries of the kind handled by this node."},
      {5, "APPLY_ALL", 0, "APPLY_ALL",
       "Apply the current shape mix and remove all shape keys."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items,
       "Choose what this node does. The available parameters depend on the "
       "operation.");
  searchable_string(b, "Key Name"_ustr,
                    "Name of the shape key to edit or create.", "Key");
  b.add_input<decl::Float>("Value"_ustr)
      .min(0.0f)
      .max(1.0f)
      .default_value(1)
      .description("Influence of the selected shape key.");
  b.add_input<decl::Bool>("Keyframe"_ustr)
      .default_value(false)
      .description("Insert a key for the new shape key value at the specified frame.");
  b.add_input<decl::Float>("Frame"_ustr)
      .default_value(1)
      .description("Frame at which to key the shape key value. Fractional frames are supported.");
  add_exec_output(b, "Then"_ustr)
      .description("Continue execution after this node finishes successfully.");
}
static void register_ShapeKeys() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeShapeKeys"_ustr);
  type.ui_name = "Shape Keys";
  type.ui_description = "Edit shape keys, set their influence, or apply the "
                        "current mix to the mesh.";
  type.nclass = NODE_CLASS_OP_VECTOR;
  type.declare = declare_ShapeKeys;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_ShapeKeys)
} // namespace blender::nodes::task_production
