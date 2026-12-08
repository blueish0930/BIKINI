/* SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_task_production_util.hh"

namespace blender::nodes::task_production {

static void declare_ManageLibrary(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  static const EnumPropertyItem operation_items[] = {
      {0, "LINK", 0, "LINK",
       "Keep a reference to data from the source Blend file."},
      {1, "APPEND", 0, "APPEND",
       "Copy the matching datablocks into the current file."},
      {2, "MAKE_OVERRIDE", 0, "MAKE_OVERRIDE",
       "Create editable overrides of selected linked data."},
      {3, "MAKE_LOCAL", 0, "MAKE_LOCAL",
       "Make the selected linked data editable in this file."},
      {4, "RELOAD_LIBRARY", 0, "RELOAD_LIBRARY",
       "Refresh the linked library from its existing file."},
      {5, "RELOCATE_LIBRARY", 0, "RELOCATE_LIBRARY",
       "Change the library to use another Blend file."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items, "Choose a Blender library operation.");
  b.add_input<decl::String>("Blend File"_ustr)
      .subtype(PROP_FILEPATH)
      .optional_label()
      .description("Source Blender file.");
  static const EnumPropertyItem data_type_items[] = {
      {0, "COLLECTIONS", 0, "COLLECTIONS",
       "Load collection datablocks and their members."},
      {1, "OBJECTS", 0, "OBJECTS", "Load object datablocks."},
      {2, "MATERIALS", 0, "MATERIALS", "Load material datablocks."},
      {3, "NODE_GROUPS", 0, "NODE_GROUPS", "Load node group datablocks."},
      {4, "ACTIONS", 0, "ACTIONS", "Load animation action datablocks."},
      {5, "WORLDS", 0, "WORLDS", "Load world datablocks."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Data Type", data_type_items, "Datablock type to load.");
  b.add_input<decl::String>("Name Pattern"_ustr)
      .default_value("*")
      .optional_label()
      .description("Wildcard for names in the source file.");
  b.add_input<decl::Bool>("Link to Scene"_ustr)
      .default_value(true)
      .description("Add imported objects or collections to the scene.");
  b.add_input<decl::Collection>("Target Collection"_ustr)
      .optional_label()
      .description("Collection to receive imported scene items.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Linked objects to override or make local.");
  b.add_input<decl::Collection>("Collection"_ustr)
      .optional_label()
      .description("Linked collection to override or make local.");
  searchable_string(b, "Library Name"_ustr,
                    "Name of an existing linked library.");
  b.add_input<decl::String>("New Blend Path"_ustr)
      .subtype(PROP_FILEPATH)
      .optional_label()
      .description("Replacement file for the existing linked library.");
  add_exec_output(b).description("Continue after the action succeeds.");
  b.add_output<decl::Object>("Imported Objects"_ustr)
      .structure_type(StructureType::List)
      .description("Objects loaded or contained in loaded collections.");
  b.add_output<decl::Int>("Count"_ustr)
      .description("Number of datablocks or libraries processed.");
}

static void register_ManageLibrary() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeManageLibrary"_ustr);
  type.ui_name = "Manage Library";
  type.ui_description =
      "Link or append Blender data and manage linked libraries.";
  type.nclass = NODE_CLASS_INPUT;
  type.declare = declare_ManageLibrary;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_ManageLibrary)

static void declare_SetupRigidBody(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  static const EnumPropertyItem operation_items[] = {
      {0, "ADD_OR_CONFIGURE", 0, "ADD_OR_CONFIGURE",
       "Create or update a rigid body on each mesh."},
      {1, "REMOVE", 0, "REMOVE",
       "Remove rigid bodies from the selected meshes."},
      {2, "SETUP_WORLD", 0, "SETUP_WORLD",
       "Set gravity, time scale, and rigid body solver settings."},
      {3, "ADD_CONSTRAINT", 0, "ADD_CONSTRAINT",
       "Create a constraint that connects two rigid bodies."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items,
       "Choose which rigid body data to change.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Mesh objects for rigid body creation or removal.");
  static const EnumPropertyItem body_type_items[] = {
      {0, "ACTIVE", 0, "ACTIVE", "Simulate the body and let physics move it."},
      {1, "PASSIVE", 0, "PASSIVE",
       "Use the object as a collision surface without simulated motion."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Body Type", body_type_items,
       "Choose simulated or passive collision objects.");
  static const EnumPropertyItem collision_shape_items[] = {
      {0, "CONVEX_HULL", 0, "CONVEX_HULL",
       "Approximate the mesh by its convex hull."},
      {1, "MESH", 0, "MESH", "Use the actual mesh triangles for collision."},
      {2, "BOX", 0, "BOX", "Approximate the object by a bounding box."},
      {3, "SPHERE", 0, "SPHERE", "Use a spherical collision shape."},
      {4, "CAPSULE", 0, "CAPSULE",
       "Use a cylinder with rounded ends for collision."},
      {5, "CYLINDER", 0, "CYLINDER", "Use a cylindrical collision shape."},
      {6, "CONE", 0, "CONE", "Use a conical collision shape."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Collision Shape", collision_shape_items,
       "Shape used for collision detection.");
  b.add_input<decl::Float>("Mass"_ustr)
      .default_value(1)
      .min(0.001)
      .max(1000000)
      .description("Mass of an active rigid body.");
  b.add_input<decl::Float>("Friction"_ustr)
      .default_value(0.5)
      .min(0)
      .max(1)
      .description("Surface friction.");
  b.add_input<decl::Float>("Bounciness"_ustr)
      .default_value(0)
      .min(0)
      .max(1)
      .description("Energy retained after impacts.");
  b.add_input<decl::Float>("Collision Margin"_ustr)
      .default_value(0.04)
      .min(0)
      .max(10)
      .description("Distance used as the collision margin.");
  b.add_input<decl::Bool>("Dynamic"_ustr)
      .default_value(true)
      .description("Allow the physics simulation to move the object.");
  b.add_input<decl::Bool>("Animated"_ustr)
      .default_value(false)
      .description("Drive the rigid body with animation.");
  b.add_input<decl::Int>("Substeps Per Frame"_ustr)
      .default_value(10)
      .min(1)
      .max(1000)
      .description("Physics steps per scene frame.");
  b.add_input<decl::Int>("Solver Iterations"_ustr)
      .default_value(10)
      .min(1)
      .max(1000)
      .description("Constraint solver iterations per step.");
  b.add_input<decl::Float>("Time Scale"_ustr)
      .default_value(1)
      .min(0.001)
      .max(100)
      .description("Simulation time scale.");
  b.add_input<decl::Vector>("Gravity"_ustr)
      .default_value(float3(0, 0, -9.81))
      .description("Scene gravity acceleration.");
  b.add_input<decl::Object>("Constraint Object"_ustr)
      .optional_label()
      .description("Object that hosts the rigid body constraint.");
  static const EnumPropertyItem constraint_type_items[] = {
      {0, "FIXED", 0, "FIXED",
       "Lock every relative translation and rotation axis."},
      {1, "POINT", 0, "POINT",
       "Use a point source or location, depending on the selector."},
      {2, "HINGE", 0, "HINGE", "Allow relative rotation about one axis."},
      {3, "SLIDER", 0, "SLIDER", "Allow relative movement along one axis."},
      {4, "PISTON", 0, "PISTON",
       "Allow sliding and rotation on the same axis."},
      {5, "GENERIC", 0, "GENERIC",
       "Use independently configurable translation and rotation limits."},
      {6, "GENERIC_SPRING", 0, "GENERIC_SPRING",
       "Allow linear and angular springs as well as motion limits."},
      {7, "MOTOR", 0, "MOTOR",
       "Drive the connected bodies with a linear or angular motor."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Constraint Type", constraint_type_items,
       "Constraint model for the linked bodies.");
  b.add_input<decl::Object>("Object 1"_ustr)
      .optional_label()
      .description("First constrained rigid body.");
  b.add_input<decl::Object>("Object 2"_ustr)
      .optional_label()
      .description("Second constrained rigid body.");
  b.add_input<decl::Bool>("Breakable"_ustr)
      .default_value(false)
      .description("Allow the constraint to break on impact.");
  b.add_input<decl::Float>("Breaking Threshold"_ustr)
      .default_value(10)
      .min(0)
      .max(100000)
      .description("Impulse needed to break the constraint.");
  add_exec_output(b).description("Continue after the action succeeds.");
}

static void register_SetupRigidBody() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeSetupRigidBody"_ustr);
  type.ui_name = "Setup Rigid Body";
  type.ui_description =
      "Configure rigid bodies, their world, and physics constraints.";
  type.nclass = NODE_CLASS_GEOMETRY;
  type.declare = declare_SetupRigidBody;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_SetupRigidBody)

static void declare_SetupForceField(NodeDeclarationBuilder &b) {
  add_exec_input(b).description(
      "Run this action when execution reaches this socket.");
  b.add_input<decl::Object>("Objects"_ustr)
      .structure_type(StructureType::List)
      .optional_label()
      .description("Objects whose force fields are edited.");
  static const EnumPropertyItem operation_items[] = {
      {0, "ADD_OR_CONFIGURE", 0, "ADD_OR_CONFIGURE",
       "Create or update the force field of each target object."},
      {1, "REMOVE", 0, "REMOVE",
       "Disable the force field on each target object."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Operation", operation_items,
       "Choose whether to set up or remove fields.");
  static const EnumPropertyItem field_type_items[] = {
      {0, "FORCE", 0, "FORCE",
       "Push or pull radially around the field origin."},
      {1, "WIND", 0, "WIND", "Push in the direction of the field axis."},
      {2, "VORTEX", 0, "VORTEX",
       "Pull affected particles around the field axis."},
      {3, "MAGNET", 0, "MAGNET",
       "Act on moving particles with magnetic-style forces."},
      {4, "HARMONIC", 0, "HARMONIC",
       "Pull affected elements toward rest like a spring."},
      {5, "CHARGE", 0, "CHARGE",
       "Model attraction or repulsion between electric charges."},
      {6, "LENNARDJ", 0, "LENNARDJ",
       "Combine short-range repulsion with longer-range attraction."},
      {7, "TEXTURE", 0, "TEXTURE",
       "Use a texture to vary the force over space."},
      {8, "GUIDE", 0, "GUIDE", "Guide affected particles along a curve."},
      {9, "BOID", 0, "BOID", "Guide particles using flocking behavior."},
      {10, "TURBULENCE", 0, "TURBULENCE",
       "Generate a spatially varying turbulence force."},
      {11, "DRAG", 0, "DRAG", "Slow movement through a resisting medium."},
      {12, "FLUID_FLOW", 0, "FLUID_FLOW",
       "Use the velocity of a fluid simulation."},
      {0, nullptr, 0, nullptr, nullptr},
  };
  menu(b, "Field Type", field_type_items, "Physical model of the field.");
  b.add_input<decl::Float>("Strength"_ustr)
      .default_value(1)
      .min(-10000)
      .max(10000)
      .description("Magnitude and direction of the field.");
  b.add_input<decl::Float>("Flow"_ustr)
      .default_value(0)
      .min(0)
      .max(10)
      .description("Flow contribution to damping.");
  b.add_input<decl::Float>("Noise Amount"_ustr)
      .default_value(0)
      .min(0)
      .max(10)
      .description("Strength of field noise.");
  b.add_input<decl::Float>("Size"_ustr)
      .default_value(1)
      .min(0)
      .max(10000)
      .description("Characteristic size of the field.");
  b.add_input<decl::Float>("Falloff Power"_ustr)
      .default_value(0)
      .min(0)
      .max(10)
      .description("Power used to reduce strength with distance.");
  b.add_input<decl::Bool>("Use Max Distance"_ustr)
      .default_value(false)
      .description("Limit the field to the specified distance.");
  b.add_input<decl::Float>("Max Distance"_ustr)
      .default_value(10)
      .min(0)
      .max(100000)
      .description("Greatest distance influenced by the field.");
  add_exec_output(b).description("Continue after the action succeeds.");
}

static void register_SetupForceField() {
  static bke::bNodeType type;
  task_node_type_base(&type, "TaskNodeSetupForceField"_ustr);
  type.ui_name = "Setup Force Field";
  type.ui_description = "Create, configure, or remove Blender force fields.";
  type.nclass = NODE_CLASS_GEOMETRY;
  type.declare = declare_SetupForceField;
  bke::node_register_type(type);
}
NOD_REGISTER_NODE(register_SetupForceField)

} // namespace blender::nodes::task_production
