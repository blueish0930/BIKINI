/* SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_task_production_util.hh"

namespace blender::nodes::task_production {

static void declare_ManageDrivers(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Objects whose drivers are edited.");
  static const EnumPropertyItem operation_items[] = {
      {0, "ADD_OR_UPDATE", 0, "ADD_OR_UPDATE",
       "Set the driver on the selected RNA property and channel."},
      {1, "REMOVE", 0, "REMOVE",
       "Remove the driver on the specified RNA property and channel."},
      {2, "CLEAR_ALL", 0, "CLEAR_ALL",
       "Remove all drivers from each target object."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items, "Choose the driver operation.");
  searchable_string(b, "Data Path"_ustr,
                    "Destination RNA path, such as location.");
  b.add_input<decl::Int>("Index"_ustr)
      .default_value(-1)
      .min(-1)
      .max(2147483647)
      .description("Array channel, or all channels at minus one.");
  b.add_input<decl::String>("Expression"_ustr)
      .default_value("var")
      .optional_label()
      .description("Expression used by the driver.");
  b.add_input<decl::String>("Variable Name"_ustr)
      .default_value("var")
      .optional_label()
      .description("Name used for the variable in the expression.");
  static const EnumPropertyItem variable_type_items[] = {
      {0, "SINGLE_PROP", 0, "SINGLE_PROP",
       "Read a single RNA property of the target object."},
      {1, "TRANSFORMS", 0, "TRANSFORMS",
       "Read one transform channel of the target object or bone."},
      {2, "ROTATION_DIFF", 0, "ROTATION_DIFF",
       "Measure the difference in orientation between the two targets."},
      {3, "LOC_DIFF", 0, "LOC_DIFF",
       "Measure the distance between the two targets."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Variable Type", variable_type_items,
       "Choose the source of the driver variable.");
  b.add_input<decl::Object>("Target Object"_ustr)
      .optional_label()
      .description("Object providing the driver value.");
  searchable_string(b, "Target Bone"_ustr,
                    "Optional pose bone on the target object.");
  searchable_string(b, "Target Path"_ustr, "RNA path on the target object.");
  b.add_input<decl::Object>("Second Target"_ustr)
      .optional_label()
      .description("The other object used for a difference variable.");
  searchable_string(b, "Second Bone"_ustr,
                    "Optional pose bone on the second target.");
  static const EnumPropertyItem transform_type_items[] = {
      {0, "LOC_X", 0, "LOC_X", "Read the X location component."},
      {1, "LOC_Y", 0, "LOC_Y", "Read the Y location component."},
      {2, "LOC_Z", 0, "LOC_Z", "Read the Z location component."},
      {3, "ROT_X", 0, "ROT_X", "Read the X rotation component."},
      {4, "ROT_Y", 0, "ROT_Y", "Read the Y rotation component."},
      {5, "ROT_Z", 0, "ROT_Z", "Read the Z rotation component."},
      {6, "SCALE_X", 0, "SCALE_X", "Read the X scale component."},
      {7, "SCALE_Y", 0, "SCALE_Y", "Read the Y scale component."},
      {8, "SCALE_Z", 0, "SCALE_Z", "Read the Z scale component."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Transform Type", transform_type_items,
       "Transform component used by the variable.");
  static const EnumPropertyItem transform_space_items[] = {
      {0, "WORLD_SPACE", 0, "WORLD_SPACE",
       "Read the evaluated transform in world coordinates."},
      {1, "TRANSFORM_SPACE", 0, "TRANSFORM_SPACE",
       "Read the transform channels before parenting and constraints."},
      {2, "LOCAL_SPACE", 0, "LOCAL_SPACE",
       "Read the evaluated transform in local coordinates."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Transform Space", transform_space_items,
       "Coordinate space for the transform variable.");
  add_exec_output(b).description("Continue after the action succeeds.");
}

static void register_ManageDrivers() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeManageDrivers"_ustr);
  type.ui_name = "Manage Drivers";
  type.ui_description =
      "Add, edit, remove, or clear drivers on object RNA properties.";
  type.nclass = NODE_CLASS_ATTRIBUTE;
  type.declare = declare_ManageDrivers;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_ManageDrivers)

static void declare_CustomProperties(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  static const EnumPropertyItem target_type_items[] = {
      {0, "OBJECT", 0, "OBJECT",
       "Use the selected object as the source or owner."},
      {1, "POSE_BONE", 0, "POSE_BONE",
       "Use a pose bone of the selected armature."},
      {2, "COLLECTION", 0, "COLLECTION",
       "Use the selected collection as the source or owner."},
      {3, "MATERIAL", 0, "MATERIAL", "Use a material datablock."},
      {4, "SCENE", 0, "SCENE", "Use the scene as the source or owner."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Target Type", target_type_items,
       "Choose the owner of the custom property.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Objects or armatures owning the property.");
  searchable_string(b, "Bone Name"_ustr,
                    "Name of the pose bone that owns the property.");
  b.add_input<decl::Collection>("Collection"_ustr)
      .optional_label()
      .description("Collection owning the property.");
  b.add_input<decl::Material>("Material"_ustr)
      .optional_label()
      .description("Material owning the property.");
  searchable_string(b, "Scene Name"_ustr,
                    "Scene owning the property, or current scene when empty.");
  static const EnumPropertyItem operation_items[] = {
      {0, "SET", 0, "SET", "Write the value to the named custom property."},
      {1, "REMOVE", 0, "REMOVE",
       "Delete the named custom property from its owner."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items, "Write or remove the property.");
  searchable_string(b, "Property Name"_ustr, "Name of the custom property.");
  static const EnumPropertyItem value_type_items[] = {
      {0, "FLOAT", 0, "FLOAT", "Use a floating-point number."},
      {1, "INT", 0, "INT", "Use a whole number."},
      {2, "BOOL", 0, "BOOL", "Use a true or false value."},
      {3, "STRING", 0, "STRING", "Use a text string."},
      {4, "VECTOR", 0, "VECTOR", "Use a three-component vector."},
      {5, "COLOR", 0, "COLOR", "Use a color with alpha."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Value Type", value_type_items, "Choose the type of the value.");
  b.add_input<decl::Float>("Float"_ustr)
      .default_value(0)
      .description("Floating point property value.");
  b.add_input<decl::Int>("Int"_ustr)
      .default_value(0)
      .description("Integer property value.");
  b.add_input<decl::Bool>("Bool"_ustr)
      .default_value(false)
      .description("Boolean property value.");
  b.add_input<decl::String>("String"_ustr)
      .optional_label()
      .description("Text property value.");
  b.add_input<decl::Vector>("Vector"_ustr)
      .default_value(float3(0, 0, 0))
      .description("Vector property value.");
  b.add_input<decl::Color>("Color"_ustr)
      .default_value(ColorGeometry4f(1, 1, 1, 1))
      .description("Color property value.");
  b.add_input<decl::Bool>("Configure UI"_ustr)
      .default_value(false)
      .description("Set range and display metadata.");
  b.add_input<decl::Float>("Min"_ustr)
      .default_value(0)
      .description("Minimum value of the numeric property.");
  b.add_input<decl::Float>("Max"_ustr)
      .default_value(1)
      .description("Maximum value of the numeric property.");
  b.add_input<decl::String>("Description"_ustr)
      .optional_label()
      .description("Tooltip for the custom property.");
  static const EnumPropertyItem subtype_items[] = {
      {0, "NONE", 0, "NONE",
       "Show the property with no special units or display style."},
      {1, "FACTOR", 0, "FACTOR", "Show the number as a normalized factor."},
      {2, "PERCENTAGE", 0, "PERCENTAGE", "Show the number as a percentage."},
      {3, "ANGLE", 0, "ANGLE", "Display the value as an angle."},
      {4, "COLOR", 0, "COLOR", "Use a color with alpha."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Subtype", subtype_items, "Display subtype for the property.");
  add_exec_output(b).description("Continue after the action succeeds.");
}

static void register_CustomProperties() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeCustomProperties"_ustr);
  type.ui_name = "Custom Properties";
  type.ui_description =
      "Edit custom values and their interface metadata on Blender data.";
  type.nclass = NODE_CLASS_ATTRIBUTE;
  type.declare = declare_CustomProperties;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_CustomProperties)

static void declare_MeshDataLayers(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Mesh objects whose data layers are edited.");
  static const EnumPropertyItem layer_type_items[] = {
      {0, "UV_MAP", 0, "UV_MAP",
       "Use a two-dimensional UV layer stored on face corners."},
      {1, "COLOR_ATTRIBUTE", 0, "COLOR_ATTRIBUTE",
       "Use a color attribute available for shading and painting."},
      {2, "ATTRIBUTE", 0, "ATTRIBUTE", "Use a generic named mesh attribute."},
      {3, "VERTEX_GROUP", 0, "VERTEX_GROUP",
       "Use a named set of per-vertex weights."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Layer Type", layer_type_items,
       "Choose which kind of layer to edit.");
  static const EnumPropertyItem operation_items[] = {
      {0, "ADD", 0, "ADD",
       "Create a mesh data layer or vertex group with the chosen name."},
      {1, "REMOVE", 0, "REMOVE",
       "Delete the named mesh data layer or vertex group."},
      {2, "RENAME", 0, "RENAME",
       "Change the name of the layer or vertex group."},
      {3, "SET_ACTIVE", 0, "SET_ACTIVE",
       "Make this layer the active one for editing."},
      {4, "SET_ACTIVE_RENDER", 0, "SET_ACTIVE_RENDER",
       "Use this UV map or color layer as the render default."},
      {5, "FILL", 0, "FILL",
       "Write the selected color or weight across the entire layer."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items, "Choose the layer edit.");
  searchable_string(b, "Layer Name"_ustr, "Name of the layer or vertex group.");
  b.add_input<decl::String>("New Name"_ustr)
      .optional_label()
      .description("New name for the layer.");
  static const EnumPropertyItem domain_items[] = {
      {0, "POINT", 0, "POINT",
       "Use a point source or location, depending on the selector."},
      {1, "EDGE", 0, "EDGE", "Store one attribute value on each mesh edge."},
      {2, "FACE", 0, "FACE", "Store one attribute value on each mesh face."},
      {3, "CORNER", 0, "CORNER",
       "Store an independent value for each corner of a face."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Domain", domain_items, "Mesh domain for new attributes.");
  static const EnumPropertyItem data_type_items[] = {
      {0, "FLOAT", 0, "FLOAT", "Use a floating-point number."},
      {1, "INT", 0, "INT", "Use a whole number."},
      {2, "BOOLEAN", 0, "BOOLEAN",
       "Store one true or false value per element."},
      {3, "FLOAT_VECTOR", 0, "FLOAT_VECTOR",
       "Store a vector in floating-point channels."},
      {4, "FLOAT_COLOR", 0, "FLOAT_COLOR",
       "Store each color channel with floating-point precision."},
      {5, "BYTE_COLOR", 0, "BYTE_COLOR",
       "Store each color channel in one byte."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Data Type", data_type_items,
       "Storage type for new generic attributes.");
  b.add_input<decl::Color>("Fill Color"_ustr)
      .default_value(ColorGeometry4f(1, 1, 1, 1))
      .description("Color written to every element.");
  b.add_input<decl::Float>("Fill Weight"_ustr)
      .default_value(1)
      .min(0)
      .max(1)
      .description("Weight assigned to every mesh vertex.");
  add_exec_output(b).description("Continue after the action succeeds.");
}

static void register_MeshDataLayers() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeMeshDataLayers"_ustr);
  type.ui_name = "Mesh Data Layers";
  type.ui_description =
      "Edit UV maps, color attributes, mesh attributes, and vertex groups.";
  type.nclass = NODE_CLASS_GEOMETRY;
  type.declare = declare_MeshDataLayers;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_MeshDataLayers)

} // namespace blender::nodes::task_production
