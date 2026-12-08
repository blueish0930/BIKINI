/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "node_task_production_util.hh"
namespace blender::nodes::task_production {
static void declare_BakeGeometryNodes(NodeDeclarationBuilder &b) {
  add_exec_input(b, "Exec"_ustr)
      .description("Run this node when execution reaches this input.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Objects that the operation affects.");
  static const EnumPropertyItem operation_items[] = {
      {0, "BAKE", 0, "BAKE", "Generate the selected simulation caches."},
      {1, "DELETE_BAKE", 0, "DELETE_BAKE",
       "Remove the selected Geometry Nodes bake."},
      {2, "PACK", 0, "PACK", "Embed the baked disk cache in the blend file"},
      {3, "UNPACK", 0, "UNPACK", "Write the embedded cache back to disk"},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items,
       "Choose what this node does. The available parameters depend on the "
       "operation.");
  b.add_input<decl::String>("Modifier Name"_ustr)
      .optional_label()
      .custom_draw([](CustomSocketDrawParams &p) {
        if (p.socket.is_directly_linked())
          p.draw_standard(p.layout);
        else
          ed::space_node::node_task_add_string_search_button(
              p.node, p.socket_ptr, "default_value", "task_target_name",
              p.layout, p.label.c_str());
      })
      .description("Geometry Nodes modifier name. Leave empty to process all "
                   "matching modifiers.");
  static const EnumPropertyItem bake_target_items[] = {
      {0, "ALL_IN_MODIFIER", 0, "ALL_IN_MODIFIER",
       "Process every bake entry in the chosen modifier."},
      {1, "BY_NODE_NAME", 0, "BY_NODE_NAME",
       "Process bake entries matching the given node name."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Bake Target", bake_target_items,
       "Process all bake entries in the modifier or select one by node name.");
  searchable_string(b, "Node Name"_ustr,
                    "Exact name of the Bake or Simulation Output node.");
  b.add_input<decl::Bool>("Override Frame Range"_ustr)
      .default_value(false)
      .description("Use the start and end values on this node for the bake.");
  b.add_input<decl::Int>("Frame Start"_ustr)
      .default_value(1)
      .description("First frame of the range, inclusive.");
  b.add_input<decl::Int>("Frame End"_ustr)
      .default_value(250)
      .description("Last frame of the range, inclusive.");
  static const EnumPropertyItem bake_storage_items[] = {
      {0, "INHERIT", 0, "INHERIT",
       "Use the modifier or bake node's storage settings"},
      {1, "DISK", 0, "DISK", "Bake to files on disk"},
      {2, "PACKED", 0, "PACKED", "Bake directly into the blend file"},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Bake Storage", bake_storage_items,
       "Choose disk files, embedded cache, or the existing bake settings.");
  directory_input(b, "Bake Directory"_ustr,
                  "Folder for disk caches. Paths beginning with // are "
                  "relative to the blend file.");
  add_exec_output(b, "Then"_ustr)
      .description("Continue execution after this node finishes successfully.");
  b.add_output<decl::Int>("Processed Cache Count"_ustr, "Baked Count"_ustr)
      .description("Number of cache entries processed. One cache baked across "
                   "three frames counts as one.");
}
static void register_BakeGeometryNodes() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeBakeGeometryNodes"_ustr);
  type.ui_name = "Bake Geometry Nodes";
  type.ui_description =
      "Bake or clear Geometry Nodes simulation and Bake node caches.";
  type.nclass = NODE_CLASS_OUTPUT;
  type.declare = declare_BakeGeometryNodes;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_BakeGeometryNodes)
static void declare_BakePhysics(NodeDeclarationBuilder &b) {
  add_exec_input(b, "Exec"_ustr)
      .description("Run this node when execution reaches this input.");
  static const EnumPropertyItem operation_items[] = {
      {0, "BAKE", 0, "BAKE", "Generate the selected simulation caches."},
      {1, "FREE_BAKE", 0, "FREE_BAKE",
       "Release the bake on the selected physics cache."},
      {2, "BAKE_ALL_DYNAMICS", 0, "BAKE_ALL_DYNAMICS",
       "Bake the scene's point caches, including the rigid body world."},
      {3, "FREE_ALL_DYNAMICS", 0, "FREE_ALL_DYNAMICS",
       "Release scene-wide physics bakes."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items,
       "Choose what this node does. The available parameters depend on the "
       "operation.");
  static const EnumPropertyItem physics_type_items[] = {
      {0, "AUTO", 0, "AUTO", "Detect simulation types on the target objects."},
      {1, "CLOTH", 0, "CLOTH", "Use cloth modifier caches."},
      {2, "SOFT_BODY", 0, "SOFT_BODY", "Use soft body modifier caches."},
      {3, "FLUID", 0, "FLUID", "Use fluid domain caches."},
      {4, "DYNAMIC_PAINT", 0, "DYNAMIC_PAINT",
       "Use dynamic paint canvas caches."},
      {5, "PARTICLES", 0, "PARTICLES", "Process particle simulation data."},
      {6, "RIGID_BODY_WORLD", 0, "RIGID_BODY_WORLD",
       "Use the current scene's rigid body world cache."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Physics Type", physics_type_items,
       "Limit the operation to a simulation type, or detect matching "
       "simulations automatically.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Objects that the operation affects.");
  static const EnumPropertyItem fluid_stage_items[] = {
      {0, "ALL", 0, "ALL", "Run the fluid operation for all stages."},
      {1, "DATA", 0, "DATA", "Process the base fluid simulation data."},
      {2, "NOISE", 0, "NOISE", "Process the gas simulation's noise cache."},
      {3, "MESH", 0, "MESH", "Process the liquid surface mesh cache."},
      {4, "PARTICLES", 0, "PARTICLES", "Process particle simulation data."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Fluid Stage", fluid_stage_items,
       "Select which part of the fluid cache to bake or free.");
  b.add_input<decl::Bool>("Override Frame Range"_ustr)
      .default_value(false)
      .description("Use the start and end values on this node for the bake.");
  b.add_input<decl::Int>("Frame Start"_ustr)
      .default_value(1)
      .description("First frame of the range, inclusive.");
  b.add_input<decl::Int>("Frame End"_ustr)
      .default_value(250)
      .description("Last frame of the range, inclusive.");
  directory_input(b, "Bake Directory"_ustr,
                  "Folder for disk caches. Paths beginning with // are "
                  "relative to the blend file.");
  add_exec_output(b, "Then"_ustr)
      .description("Continue execution after this node finishes successfully.");
  b.add_output<decl::Int>("Processed Cache Count"_ustr, "Baked Count"_ustr)
      .description("Number of cache entries processed. One cache baked across "
                   "three frames counts as one.");
}
static void register_BakePhysics() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeBakePhysics"_ustr);
  type.ui_name = "Bake Physics";
  type.ui_description =
      "Bake or release physics caches for objects or the scene.";
  type.nclass = NODE_CLASS_OUTPUT;
  type.declare = declare_BakePhysics;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_BakePhysics)
static void declare_BakeAnimation(NodeDeclarationBuilder &b) {
  add_exec_input(b, "Exec"_ustr)
      .description("Run this node when execution reaches this input.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Objects that the operation affects.");
  static const EnumPropertyItem bake_data_items[] = {
      {0, "OBJECT", 0, "OBJECT", "Use object-level data."},
      {1, "POSE", 0, "POSE", "Bake the evaluated pose of armature bones."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(
      b, "Bake Data", bake_data_items,
      "Choose object transforms or the armature pose as the animation source.");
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
  b.add_input<decl::Bool>("Visual Keying"_ustr)
      .default_value(true)
      .description(
          "Key the final evaluated transforms, including constraints.");
  b.add_input<decl::Bool>("Clear Constraints"_ustr)
      .default_value(false)
      .description("Remove constraints once their motion has been baked.");
  b.add_input<decl::Bool>("Clear Parents"_ustr)
      .default_value(false)
      .description("Clear object parenting after baking transforms.");
  b.add_input<decl::Bool>("Overwrite Current Action"_ustr)
      .default_value(true)
      .description("Store baked keys in the active action instead of creating "
                   "a new action.");
  b.add_input<decl::Bool>("Clean Curves"_ustr)
      .default_value(false)
      .description("Remove redundant keys from the baked animation curves.");
  add_exec_output(b, "Then"_ustr)
      .description("Continue execution after this node finishes successfully.");
}
static void register_BakeAnimation() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeBakeAnimation"_ustr);
  type.ui_name = "Bake Animation";
  type.ui_description =
      "Convert evaluated object transforms or bone poses into keyframes.";
  type.nclass = NODE_CLASS_OUTPUT;
  type.declare = declare_BakeAnimation;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_BakeAnimation)
} // namespace blender::nodes::task_production
