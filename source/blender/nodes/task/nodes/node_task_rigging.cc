/* SPDX-License-Identifier: GPL-2.0-or-later */
#include "node_task_production_util.hh"
namespace blender::nodes::task_production {
static void declare_ModifyConstraints(NodeDeclarationBuilder &b) {
  add_exec_input(b, "Exec"_ustr)
      .description("Run this node when execution reaches this input.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Objects that the operation affects.");
  static const EnumPropertyItem owner_items[] = {
      {0, "OBJECT", 0, "OBJECT", "Use object-level data."},
      {1, "POSE_BONE", 0, "POSE_BONE", "Operate on a named pose bone."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Owner", owner_items,
       "Apply the operation to the object or to a named pose bone.");
  searchable_string(b, "Bone Name"_ustr,
                    "Exact name of the pose bone that owns the constraint.");
  static const EnumPropertyItem operation_items[] = {
      {0, "ADD", 0, "ADD", "Create a new entry with the supplied settings."},
      {1, "CONFIGURE", 0, "CONFIGURE",
       "Change the existing constraint's parameters."},
      {2, "APPLY", 0, "APPLY", "Apply the evaluated constraint to its owner."},
      {3, "REMOVE", 0, "REMOVE", "Remove the named entry."},
      {4, "CLEAR_ALL", 0, "CLEAR_ALL",
       "Clear all entries of the kind handled by this node."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items,
       "Choose what this node does. The available parameters depend on the "
       "operation.");
  searchable_string(b, "Constraint Name"_ustr,
                    "Name of the constraint to create or edit.");
  b.add_input<decl::Custom>("Settings"_ustr)
      .idname("NodeSocketTaskSettings"_ustr)
      .description("Connect a Settings node in Constraint mode to specify the "
                   "type and parameters.");
  b.add_input<decl::Float>("Influence"_ustr)
      .min(0.0f)
      .max(1.0f)
      .default_value(1)
      .description("Amount of influence the constraint has on its owner.");
  b.add_input<decl::Bool>("Enabled"_ustr)
      .default_value(true)
      .description("Allow the constraint to affect the result.");
  add_exec_output(b, "Then"_ustr)
      .description("Continue execution after this node finishes successfully.");
}
static void register_ModifyConstraints() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeModifyConstraints"_ustr);
  type.ui_name = "Modify Constraints";
  type.ui_description =
      "Add, configure, apply, or remove object and pose bone constraints.";
  type.nclass = NODE_CLASS_GEOMETRY;
  type.declare = declare_ModifyConstraints;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_ModifyConstraints)
static void declare_ArmaturePose(NodeDeclarationBuilder &b) {
  add_exec_input(b, "Exec"_ustr)
      .description("Run this node when execution reaches this input.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Objects that the operation affects.");
  static const EnumPropertyItem operation_items[] = {
      {0, "RESET_TRANSFORMS", 0, "RESET_TRANSFORMS",
       "Reset selected local transform components of matching bones."},
      {1, "SET_POSE_POSITION", 0, "SET_POSE_POSITION",
       "Evaluate the armature in pose position."},
      {2, "SET_REST_POSITION", 0, "SET_REST_POSITION",
       "Evaluate the armature in rest position."},
      {3, "APPLY_AS_REST_POSE", 0, "APPLY_AS_REST_POSE",
       "Use the current pose as the new rest pose."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items,
       "Choose what this node does. The available parameters depend on the "
       "operation.");
  b.add_input<decl::String>("Bone Pattern"_ustr)
      .default_value("*")
      .optional_label()
      .description(
          "Filter bone names with a wildcard pattern such as hand_* .");
  b.add_input<decl::Bool>("Reset Location"_ustr)
      .default_value(true)
      .description("Reset matching bones to zero local translation.");
  b.add_input<decl::Bool>("Reset Rotation"_ustr)
      .default_value(true)
      .description("Reset the local rotation of matching bones.");
  b.add_input<decl::Bool>("Reset Scale"_ustr)
      .default_value(true)
      .description("Reset the local scale of matching bones to one.");
  add_exec_output(b, "Then"_ustr)
      .description("Continue execution after this node finishes successfully.");
}
static void register_ArmaturePose() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeArmaturePose"_ustr);
  type.ui_name = "Armature Pose";
  type.ui_description =
      "Reset bone transforms or switch between the pose and rest positions.";
  type.nclass = NODE_CLASS_GEOMETRY;
  type.declare = declare_ArmaturePose;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_ArmaturePose)
static void declare_BindWeight(NodeDeclarationBuilder &b) {
  add_exec_input(b, "Exec"_ustr)
      .description("Run this node when execution reaches this input.");
  static const EnumPropertyItem operation_items[] = {
      {0, "BIND_ARMATURE", 0, "BIND_ARMATURE",
       "Bind the target meshes to the specified armature."},
      {1, "TRANSFER_WEIGHTS", 0, "TRANSFER_WEIGHTS",
       "Copy vertex weights from the source mesh."},
      {2, "NORMALIZE_ALL", 0, "NORMALIZE_ALL",
       "Normalize the target vertex weights."},
      {3, "CLEAN_WEIGHTS", 0, "CLEAN_WEIGHTS",
       "Remove weights below the threshold."},
      {4, "LIMIT_TOTAL", 0, "LIMIT_TOTAL",
       "Limit the number of influences per vertex."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items,
       "Choose what this node does. The available parameters depend on the "
       "operation.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Objects that the operation affects.");
  b.add_input<decl::Object>("Armature"_ustr)
      .optional_label()
      .description("Armature to bind the target meshes to.");
  static const EnumPropertyItem bind_mode_items[] = {
      {0, "ARMATURE_AUTO", 0, "ARMATURE_AUTO",
       "Calculate initial weights automatically."},
      {1, "ARMATURE_NAME", 0, "ARMATURE_NAME",
       "Create named vertex groups without filling weights."},
      {2, "ARMATURE_ENVELOPE", 0, "ARMATURE_ENVELOPE",
       "Initialize weights from bone envelopes."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Bind Mode", bind_mode_items,
       "Choose how binding initializes the mesh's vertex groups and weights.");
  b.add_input<decl::Object>("Source Object"_ustr)
      .optional_label()
      .description(
          "Mesh that provides the vertex groups and weights to transfer.");
  static const EnumPropertyItem mapping_items[] = {
      {0, "NEAREST", 0, "NEAREST",
       "Map each target vertex to the nearest source vertex."},
      {1, "POLYINTERP_NEAREST", 0, "POLYINTERP_NEAREST",
       "Interpolate source weights on the closest face."},
      {2, "TOPOLOGY", 0, "TOPOLOGY", "Match vertices by topology and order."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Mapping", mapping_items,
       "How target vertices are matched to the source mesh.");
  b.add_input<decl::Float>("Threshold"_ustr)
      .min(0.0f)
      .max(1.0f)
      .default_value(0.001)
      .description("Remove unlocked weights below this value.");
  b.add_input<decl::Int>("Limit"_ustr)
      .min(1)
      .default_value(4)
      .description("Maximum influences retained per vertex.");
  add_exec_output(b, "Then"_ustr)
      .description("Continue execution after this node finishes successfully.");
}
static void register_BindWeight() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeBindWeight"_ustr);
  type.ui_name = "Bind / Weight";
  type.ui_description =
      "Bind meshes to an armature or transfer and clean vertex-group weights.";
  type.nclass = NODE_CLASS_GEOMETRY;
  type.declare = declare_BindWeight;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_BindWeight)
} // namespace blender::nodes::task_production
