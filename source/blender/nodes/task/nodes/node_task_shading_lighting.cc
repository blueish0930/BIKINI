/* SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_task_production_util.hh"

namespace blender::nodes::task_production {

static void declare_BuildPBRMaterial(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  searchable_string(b, "Material Name"_ustr,
                    "Search or enter the material to build.", "Material");
  b.add_input<decl::Bool>("Overwrite Existing"_ustr)
      .default_value(true)
      .description("Replace the node graph of a material with this name.");
  b.add_input<decl::Color>("Base Color"_ustr)
      .default_value(ColorGeometry4f(0.8, 0.8, 0.8, 1))
      .description("Surface color used without a base color map.");
  b.add_input<decl::String>("Base Color Map"_ustr)
      .subtype(PROP_FILEPATH)
      .optional_label()
      .description("Color texture in its display color space.");
  b.add_input<decl::Float>("Metallic"_ustr)
      .default_value(0)
      .min(0)
      .max(1)
      .description("Metallic factor used without a metallic map.");
  b.add_input<decl::String>("Metallic Map"_ustr)
      .subtype(PROP_FILEPATH)
      .optional_label()
      .description("Data texture controlling the metallic factor.");
  b.add_input<decl::Float>("Roughness"_ustr)
      .default_value(0.5)
      .min(0)
      .max(1)
      .description("Surface roughness used without a roughness map.");
  b.add_input<decl::String>("Roughness Map"_ustr)
      .subtype(PROP_FILEPATH)
      .optional_label()
      .description("Data texture controlling surface roughness.");
  b.add_input<decl::String>("Normal Map"_ustr)
      .subtype(PROP_FILEPATH)
      .optional_label()
      .description("Tangent-space normal texture.");
  b.add_input<decl::Float>("Normal Strength"_ustr)
      .default_value(1)
      .min(0)
      .max(10)
      .description("Strength of the normal map.");
  b.add_input<decl::String>("Displacement Map"_ustr)
      .subtype(PROP_FILEPATH)
      .optional_label()
      .description("Height texture for material displacement.");
  b.add_input<decl::Float>("Displacement Scale"_ustr)
      .default_value(0.1)
      .min(0)
      .max(10)
      .description("Scale of the displacement height.");
  b.add_input<decl::Color>("Emission Color"_ustr)
      .default_value(ColorGeometry4f(0, 0, 0, 1))
      .description("Light color used without an emission map.");
  b.add_input<decl::Float>("Emission Strength"_ustr)
      .default_value(0)
      .min(0)
      .max(1000)
      .description("Intensity of the emitted light.");
  b.add_input<decl::String>("Emission Map"_ustr)
      .subtype(PROP_FILEPATH)
      .optional_label()
      .description("Texture controlling the emitted light color.");
  static const EnumPropertyItem mapping_mode_items[] = {
      {0, "UV", 0, "UV", "Use the mesh UV coordinates."},
      {1, "BOX_PROJECTION", 0, "BOX_PROJECTION",
       "Project textures along the three object axes."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Mapping Mode", mapping_mode_items,
       "Choose UV mapping or box projection.");
  b.add_input<decl::Vector>("UV Scale"_ustr)
      .default_value(float3(1, 1, 1))
      .description("Scale the texture coordinates on each axis.");
  b.add_input<decl::Object>("Assign Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Optional objects to receive this material.");
  add_exec_output(b).description("Continue after the action succeeds.");
  b.add_output<decl::Material>("Material"_ustr)
      .description("Material built by this operation.");
}

static void register_BuildPBRMaterial() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeBuildPBRMaterial"_ustr);
  type.ui_name = "Build PBR Material";
  type.ui_description =
      "Build a Principled material from colors and optional texture maps.";
  type.nclass = NODE_CLASS_SHADER;
  type.declare = declare_BuildPBRMaterial;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_BuildPBRMaterial)

static void declare_EditShaderNodes(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  static const EnumPropertyItem target_type_items[] = {
      {0, "MATERIAL", 0, "MATERIAL", "Use a material datablock."},
      {1, "WORLD", 0, "WORLD", "Use a world datablock."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Target Type", target_type_items,
       "Choose whether to edit a material or world.");
  b.add_input<decl::Material>("Material"_ustr)
      .optional_label()
      .description("Material whose shader graph is edited.");
  searchable_string(b, "World Name"_ustr,
                    "World datablock whose shader graph is edited.");
  static const EnumPropertyItem operation_items[] = {
      {0, "SET_INPUT", 0, "SET_INPUT",
       "Write a new default value to the selected input socket."},
      {1, "SWAP_IMAGE", 0, "SWAP_IMAGE",
       "Replace the selected image texture datablock."},
      {2, "ADD_NODE", 0, "ADD_NODE",
       "Create a shader node using its Blender type identifier."},
      {3, "REMOVE_NODE", 0, "REMOVE_NODE",
       "Delete the named shader node and its links."},
      {4, "LINK_SOCKETS", 0, "LINK_SOCKETS",
       "Connect the selected shader output to the selected input."},
      {5, "UNLINK_SOCKETS", 0, "UNLINK_SOCKETS",
       "Remove the link between the selected shader sockets."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items, "Choose the shader graph edit.");
  searchable_string(b, "Node Name"_ustr,
                    "Name of the shader node to edit or create.");
  searchable_string(
      b, "Node Type"_ustr,
      "Shader node type identifier for creation or batch matching.");
  searchable_string(b, "Socket Name"_ustr,
                    "Input socket name, identifier, or index.");
  static const EnumPropertyItem value_type_items[] = {
      {0, "FLOAT", 0, "FLOAT", "Use a floating-point number."},
      {1, "INT", 0, "INT", "Use a whole number."},
      {2, "BOOL", 0, "BOOL", "Use a true or false value."},
      {3, "VECTOR", 0, "VECTOR", "Use a three-component vector."},
      {4, "COLOR", 0, "COLOR", "Use a color with alpha."},
      {5, "STRING", 0, "STRING", "Use a text string."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Value Type", value_type_items, "Choose the socket value type.");
  b.add_input<decl::Float>("Float"_ustr)
      .default_value(0)
      .description("Floating point input value.");
  b.add_input<decl::Int>("Int"_ustr)
      .default_value(0)
      .description("Integer input value.");
  b.add_input<decl::Bool>("Bool"_ustr)
      .default_value(false)
      .description("Boolean input value.");
  b.add_input<decl::Vector>("Vector"_ustr)
      .default_value(float3(0, 0, 0))
      .description("Vector input value.");
  b.add_input<decl::Color>("Color"_ustr)
      .default_value(ColorGeometry4f(1, 1, 1, 1))
      .description("Color input value.");
  b.add_input<decl::String>("String"_ustr)
      .optional_label()
      .description("Text input value.");
  b.add_input<decl::Image>("Image"_ustr)
      .optional_label()
      .description("Image datablock to assign.");
  b.add_input<decl::String>("Image Path"_ustr)
      .subtype(PROP_FILEPATH)
      .optional_label()
      .description("File to load when no image is supplied.");
  static const EnumPropertyItem color_space_items[] = {
      {0, "KEEP", 0, "KEEP", "Keep the current setting."},
      {1, "sRGB", 0, "sRGB", "Interpret RGB channels in the sRGB color space."},
      {2, "Non-Color", 0, "Non-Color", "Read the image channels as raw data."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Color Space", color_space_items,
       "Choose how the replacement image is interpreted.");
  searchable_string(b, "From Node"_ustr, "Name of the source shader node.");
  searchable_string(b, "From Socket"_ustr,
                    "Output socket name, identifier, or index.");
  searchable_string(b, "To Node"_ustr, "Name of the destination shader node.");
  searchable_string(b, "To Socket"_ustr,
                    "Input socket name, identifier, or index.");
  b.add_input<decl::Vector>("Location"_ustr)
      .default_value(float3(0, 0, 0))
      .description("Node editor position using the X and Y components.");
  add_exec_output(b).description("Continue after the action succeeds.");
  b.add_output<decl::String>("Node Name"_ustr)
      .description("Actual name of the added shader node.");
}

static void register_EditShaderNodes() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeEditShaderNodes"_ustr);
  type.ui_name = "Edit Shader Nodes";
  type.ui_description =
      "Change values, textures, nodes, and links in a material or world.";
  type.nclass = NODE_CLASS_SHADER;
  type.declare = declare_EditShaderNodes;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_EditShaderNodes)

static void declare_SetupWorld(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  searchable_string(
      b, "World Name"_ustr,
      "World to configure, or the current scene world when empty.");
  static const EnumPropertyItem mode_items[] = {
      {0, "HDRI", 0, "HDRI",
       "Use an equirectangular texture as the environment light."},
      {1, "NISHITA_SKY", 0, "NISHITA_SKY",
       "Simulate atmospheric light scattering and the sun."},
      {2, "SOLID_COLOR", 0, "SOLID_COLOR",
       "Emit a uniform environment color in every direction."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Mode", mode_items, "Choose the environment light source.");
  b.add_input<decl::String>("HDRI Path"_ustr)
      .subtype(PROP_FILEPATH)
      .optional_label()
      .description("Environment texture file.");
  b.add_input<decl::Float>("Rotation Z"_ustr)
      .subtype(PROP_ANGLE)
      .default_value(0.0)
      .min(-6.283185307179586)
      .max(6.283185307179586)
      .description("Rotate the environment about the vertical axis.");
  b.add_input<decl::Float>("Sun Elevation"_ustr)
      .subtype(PROP_ANGLE)
      .default_value(0.2617993877991494)
      .min(-1.5707963267948966)
      .max(1.5707963267948966)
      .description("Sun height above the horizon.");
  b.add_input<decl::Float>("Sun Rotation"_ustr)
      .subtype(PROP_ANGLE)
      .default_value(0.0)
      .min(-6.283185307179586)
      .max(6.283185307179586)
      .description("Sun direction around the horizon.");
  b.add_input<decl::Float>("Air Density"_ustr)
      .default_value(1)
      .min(0)
      .max(10)
      .description("Air density in the physical sky.");
  b.add_input<decl::Float>("Dust Density"_ustr)
      .default_value(1)
      .min(0)
      .max(10)
      .description("Dust density in the physical sky.");
  b.add_input<decl::Color>("Color"_ustr)
      .default_value(ColorGeometry4f(0.05, 0.05, 0.05, 1))
      .description("Solid environment color.");
  b.add_input<decl::Float>("Strength"_ustr)
      .default_value(1)
      .min(0)
      .max(1000)
      .description("Brightness of the environment.");
  b.add_input<decl::Bool>("Hide From Camera"_ustr)
      .default_value(false)
      .description("Use a transparent camera background while preserving "
                   "environment lighting.");
  b.add_input<decl::Bool>("Set Active World"_ustr)
      .default_value(true)
      .description("Assign the configured world to the current scene.");
  add_exec_output(b).description("Continue after the action succeeds.");
}

static void register_SetupWorld() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeSetupWorld"_ustr);
  type.ui_name = "Setup World";
  type.ui_description =
      "Build environment lighting for a world using a texture, sky, or color.";
  type.nclass = NODE_CLASS_SHADER;
  type.declare = declare_SetupWorld;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_SetupWorld)

static void declare_SetupLight(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Light objects to configure.");
  static const EnumPropertyItem operation_items[] = {
      {0, "CONFIGURE", 0, "CONFIGURE",
       "Configure light type, intensity, color, and shadows."},
      {1, "SET_LIGHT_LINKING", 0, "SET_LIGHT_LINKING",
       "Set which objects receive direct light from this light."},
      {2, "SET_SHADOW_LINKING", 0, "SET_SHADOW_LINKING",
       "Set which objects can cast shadows from this light."},
      {3, "CLEAR_LINKING", 0, "CLEAR_LINKING",
       "Clear both receiver and shadow blocker collections."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items, "Choose a light or linking operation.");
  static const EnumPropertyItem light_type_items[] = {
      {0, "KEEP", 0, "KEEP", "Keep the current setting."},
      {1, "POINT", 0, "POINT",
       "Use a point source or location, depending on the selector."},
      {2, "SUN", 0, "SUN", "Use parallel rays from a directional light."},
      {3, "SPOT", 0, "SPOT", "Use a directional cone of light."},
      {4, "AREA", 0, "AREA", "Emit light from a surface."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Light Type", light_type_items,
       "Keep or change the Blender light type.");
  b.add_input<decl::Float>("Energy"_ustr)
      .default_value(1000)
      .min(0)
      .max(1000000000)
      .description("Power or strength of the light.");
  b.add_input<decl::Bool>("Use Color Temperature"_ustr)
      .default_value(false)
      .description("Use blackbody color temperature.");
  b.add_input<decl::Color>("Color"_ustr)
      .default_value(ColorGeometry4f(1, 1, 1, 1))
      .description("Direct light color.");
  b.add_input<decl::Float>("Temperature (K)"_ustr)
      .default_value(6500)
      .min(800)
      .max(20000)
      .description("Color temperature in Kelvin.");
  b.add_input<decl::Float>("Radius / Size"_ustr)
      .default_value(0.25)
      .min(0)
      .max(1000)
      .description("Radius of the source or size of the area light.");
  static const EnumPropertyItem area_shape_items[] = {
      {0, "SQUARE", 0, "SQUARE", "Use a square emitting surface."},
      {1, "RECTANGLE", 0, "RECTANGLE", "Use a rectangular emitting surface."},
      {2, "DISK", 0, "DISK", "Use a circular emitting surface."},
      {3, "ELLIPSE", 0, "ELLIPSE", "Use an elliptical emitting surface."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Area Shape", area_shape_items, "Shape of an area light.");
  b.add_input<decl::Float>("Spot Angle"_ustr)
      .subtype(PROP_ANGLE)
      .default_value(0.7853981633974483)
      .min(0.017453292519943295)
      .max(3.141592653589793)
      .description("Angle of the spot cone.");
  b.add_input<decl::Float>("Spot Blend"_ustr)
      .default_value(0.15)
      .min(0)
      .max(1)
      .description("Falloff between the center and edge of the cone.");
  b.add_input<decl::Bool>("Cast Shadows"_ustr)
      .default_value(true)
      .description("Enable shadows from the light.");
  b.add_input<decl::Collection>("Target Collection"_ustr)
      .optional_label()
      .description("Existing receiver or blocker collection.");
  b.add_input<decl::Object>("Target Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Objects to add to a receiver or blocker collection.");
  static const EnumPropertyItem link_state_items[] = {
      {0, "INCLUDE", 0, "INCLUDE", "Include the target in the linking rule."},
      {1, "EXCLUDE", 0, "EXCLUDE", "Exclude the target from the linking rule."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Link State", link_state_items,
       "Choose whether the targets participate.");
  add_exec_output(b).description("Continue after the action succeeds.");
}

static void register_SetupLight() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeSetupLight"_ustr);
  type.ui_name = "Setup Light";
  type.ui_description = "Configure light data or link receivers and blockers.";
  type.nclass = NODE_CLASS_OP_COLOR;
  type.declare = declare_SetupLight;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_SetupLight)

static void declare_SetupCamera(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  b.add_input<decl::Object>("Camera"_ustr)
      .optional_label()
      .description("Camera object, or the active scene camera when empty.");
  static const EnumPropertyItem operation_items[] = {
      {0, "CONFIGURE", 0, "CONFIGURE",
       "Set the camera projection, lens, clipping, and shift."},
      {1, "SET_DOF", 0, "SET_DOF",
       "Adjust aperture and focus for depth of field."},
      {2, "FRAME_OBJECTS", 0, "FRAME_OBJECTS",
       "Position and aim the camera to fit the target bounds."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items,
       "Choose camera setup, focus, or framing.");
  static const EnumPropertyItem projection_items[] = {
      {0, "PERSP", 0, "PERSP", "Use perspective with a finite focal length."},
      {1, "ORTHO", 0, "ORTHO",
       "Use parallel projection with a fixed visible scale."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Projection", projection_items,
       "Choose perspective or orthographic projection.");
  b.add_input<decl::Float>("Focal Length (mm)"_ustr)
      .default_value(50)
      .min(1)
      .max(5000)
      .description("Perspective lens focal length in millimeters.");
  b.add_input<decl::Float>("Ortho Scale"_ustr)
      .default_value(6)
      .min(0.001)
      .max(100000)
      .description("Visible width for an orthographic camera.");
  b.add_input<decl::Float>("Sensor Width"_ustr)
      .default_value(36)
      .min(1)
      .max(200)
      .description("Camera sensor width in millimeters.");
  b.add_input<decl::Float>("Clip Start"_ustr)
      .default_value(0.1)
      .min(0.001)
      .max(10000)
      .description("Nearest visible distance from the camera.");
  b.add_input<decl::Float>("Clip End"_ustr)
      .default_value(1000)
      .min(0.001)
      .max(100000000)
      .description("Farthest visible distance from the camera.");
  b.add_input<decl::Float>("Shift X"_ustr)
      .default_value(0)
      .min(-2)
      .max(2)
      .description("Horizontal lens shift.");
  b.add_input<decl::Float>("Shift Y"_ustr)
      .default_value(0)
      .min(-2)
      .max(2)
      .description("Vertical lens shift.");
  b.add_input<decl::Bool>("Set Active Camera"_ustr)
      .default_value(false)
      .description("Set this camera for the current scene.");
  b.add_input<decl::Bool>("Use DOF"_ustr)
      .default_value(true)
      .description("Enable camera depth of field.");
  b.add_input<decl::Object>("Focus Object"_ustr)
      .optional_label()
      .description("Optional object used as the focus target.");
  b.add_input<decl::Float>("Focus Distance"_ustr)
      .default_value(10)
      .min(0.001)
      .max(1000000)
      .description("Focus distance when no target object is supplied.");
  b.add_input<decl::Float>("F-Stop"_ustr)
      .default_value(2.8)
      .min(0.1)
      .max(128)
      .description("Aperture f-number for depth of field.");
  b.add_input<decl::Object>("Target Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Objects whose world bounds must fit in frame.");
  b.add_input<decl::Float>("Azimuth"_ustr)
      .subtype(PROP_ANGLE)
      .default_value(0.7853981633974483)
      .min(-6.283185307179586)
      .max(6.283185307179586)
      .description("Camera direction around the target.");
  b.add_input<decl::Float>("Elevation"_ustr)
      .subtype(PROP_ANGLE)
      .default_value(0.4363323129985824)
      .min(-1.5533430342749532)
      .max(1.5533430342749532)
      .description("Camera angle above the target.");
  b.add_input<decl::Float>("Padding"_ustr)
      .default_value(1.25)
      .min(0.5)
      .max(5)
      .description("Scale factor for framing margin.");
  add_exec_output(b).description("Continue after the action succeeds.");
  b.add_output<decl::Float>("Focus Distance"_ustr)
      .description("Distance from the camera to the framed center.");
}

static void register_SetupCamera() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeSetupCamera"_ustr);
  type.ui_name = "Setup Camera";
  type.ui_description =
      "Configure camera optics, depth of field, and automatic framing.";
  type.nclass = NODE_CLASS_OP_COLOR;
  type.declare = declare_SetupCamera;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_SetupCamera)

} // namespace blender::nodes::task_production
