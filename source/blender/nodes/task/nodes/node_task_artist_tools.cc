/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_math_vector_types.hh"
#include "BLT_translation.hh"
#include "RNA_types.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"
#include "node_task_util.hh"
#include "NOD_socket_declarations_geometry.hh"

namespace blender::nodes::node_task_artist_tools_cc {

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  node->width = 240;
}

static const EnumPropertyItem primitive_items[] = {
    {0, "CUBE", 0, "CUBE", "Create a cube"},
    {1, "PLANE", 0, "PLANE", "Create a plane"},
    {2, "UV_SPHERE", 0, "UV_SPHERE", "Create a UV sphere with segments and rings"},
    {3, "ICO_SPHERE", 0, "ICO_SPHERE", "Create an icosphere with subdivision levels"},
    {4, "CYLINDER", 0, "CYLINDER", "Create a cylinder"},
    {5, "CONE", 0, "CONE", "Create a cone or truncated cone"},
    {6, "TORUS", 0, "TORUS", "Create a torus with major and minor radii"},
    {7, "MONKEY", 0, "MONKEY", "Create the Suzanne monkey mesh"},
    {8, "GRID", 0, "GRID", "Create a subdivided rectangular grid"},
    {0, nullptr, 0, nullptr, nullptr},
};
static const EnumPropertyItem curve_primitive_items[] = {
    {0, "LINE", 0, "LINE", "Create a straight curve segment"},
    {1, "CIRCLE", 0, "CIRCLE", "Create a cyclic polygonal circle"},
    {2, "BEZIER", 0, "BEZIER", "Create a Bezier segment with editable endpoint handles"},
    {3, "ARC", 0, "ARC", "Create a circular arc"},
    {4, "SPIRAL", 0, "SPIRAL", "Create a helical curve"},
    {0, nullptr, 0, nullptr, nullptr},
};
static const EnumPropertyItem point_primitive_items[] = {
    {0, "GRID", 0, "GRID", "Create points on a regular three-dimensional grid"},
    {1, "SPHERE", 0, "SPHERE", "Distribute points evenly on a sphere"},
    {2, "RANDOM", 0, "RANDOM", "Create seeded random points inside a box"},
    {0, nullptr, 0, nullptr, nullptr},
};
static const EnumPropertyItem data_mode_items[] = {
    {0, "REPLACE", 0, "REPLACE", "Replace the object's geometry data"},
    {1, "APPEND", 0, "APPEND", "Append geometry in object-local coordinates"},
    {0, nullptr, 0, nullptr, nullptr},
};
static const EnumPropertyItem origin_items[] = {
    {0, "ORIGIN_TO_GEOMETRY", 0, "ORIGIN_TO_GEOMETRY", "Move the origin to the median of geometry"},
    {1, "ORIGIN_TO_BOUNDS", 0, "ORIGIN_TO_BOUNDS", "Move the origin to the local bounding box center"},
    {2, "ORIGIN_TO_BOTTOM", 0, "ORIGIN_TO_BOTTOM", "Move the origin to the world-space bottom center"},
    {3, "ORIGIN_TO_CENTER_OF_MASS", 0, "ORIGIN_TO_CENTER_OF_MASS", "Move the origin to the surface center of mass"},
    {4, "ORIGIN_TO_CURSOR", 0, "ORIGIN_TO_CURSOR", "Move the origin to the scene 3D cursor"},
    {5, "GEOMETRY_TO_ORIGIN", 0, "GEOMETRY_TO_ORIGIN", "Move geometry to the current object origin"},
    {0, nullptr, 0, nullptr, nullptr},
};
static const EnumPropertyItem cleanup_items[] = {
    {0, "PURGE_UNUSED_DATA", 0, "PURGE_UNUSED_DATA", "Recursively remove unused local datablocks, preserving fake users"},
    {1, "MAKE_SINGLE_USER", 0, "MAKE_SINGLE_USER", "Make target object data or materials independent"},
    {2, "PACK_ALL_RESOURCES", 0, "PACK_ALL_RESOURCES", "Pack all supported external resources into the blend file"},
    {3, "UNPACK_ALL_RESOURCES", 0, "UNPACK_ALL_RESOURCES", "Unpack packed resources beside the saved blend file"},
    {4, "MAKE_PATHS_RELATIVE", 0, "MAKE_PATHS_RELATIVE", "Make resource paths relative to the saved blend file"},
    {5, "MAKE_PATHS_ABSOLUTE", 0, "MAKE_PATHS_ABSOLUTE", "Make resource paths absolute"},
    {0, nullptr, 0, nullptr, nullptr},
};
static const EnumPropertyItem data_items[] = {
    {0, "ALL", 0, "ALL", "All unused local datablock types"},
    {1, "MESHES", 0, "MESHES", "Unused mesh datablocks"},
    {2, "MATERIALS", 0, "MATERIALS", "Unused material datablocks"},
    {3, "IMAGES", 0, "IMAGES", "Unused image datablocks"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void declare_primitive(NodeDeclarationBuilder &b)
{
  const bNode *node = b.node_or_null();
  const int data_type = node ? node->custom1 : 0;
  b.add_output<decl::Geometry>("Geometry"_ustr).description("Generated geometry data; does not create a scene object");
  b.add_input<decl::Menu>("Primitive"_ustr).static_items(data_type == 1 ? curve_primitive_items : data_type == 2 ? point_primitive_items : primitive_items).default_value(MenuValue(0)).description("Primitive geometry to generate");
  b.add_input<decl::Float>("Size"_ustr).default_value(2.0f).min(0.0001f).description("Side length of the cube or plane");
  b.add_input<decl::Float>("Radius"_ustr).default_value(1.0f).min(0.0001f).description("Primitive radius, or the major radius of a torus");
  b.add_input<decl::Float>("Top Radius"_ustr).default_value(0.0f).min(0.0f).description("Radius of the cone top; zero creates a pointed cone");
  b.add_input<decl::Float>("Minor Radius"_ustr).default_value(0.25f).min(0.0001f).description("Radius of the torus tube");
  b.add_input<decl::Float>("Depth"_ustr).default_value(2.0f).min(0.0001f).description("Height of the cylinder or cone");
  b.add_input<decl::Int>("Segments"_ustr).default_value(32).min(3).max(1024).description("Number of segments around the primitive");
  b.add_input<decl::Int>("Rings"_ustr).default_value(16).min(3).max(1024).description("Number of sphere rings or torus tube segments");
  b.add_input<decl::Int>("Subdivisions"_ustr).default_value(2).min(1).max(8).description("Icosphere subdivision level");
  b.add_input<decl::Int>("Vertices X"_ustr).default_value(8).min(2).max(1024).description("Grid vertices along the X axis");
  b.add_input<decl::Int>("Vertices Y"_ustr).default_value(8).min(2).max(1024).description("Grid vertices along the Y axis");
  b.add_input<decl::Float>("Length"_ustr).default_value(2.0f).min(0.0f).description("Length of the straight curve");
  b.add_input<decl::Int>("Resolution"_ustr).default_value(32).min(3).max(4096).description("Curve samples per circle or turn, or Bezier evaluation resolution");
  b.add_input<decl::Float>("Turns"_ustr).default_value(3.0f).min(0.01f).max(100.0f).description("Number of turns in the spiral");
  b.add_input<decl::Float>("Height"_ustr).default_value(2.0f).description("Total height of the spiral");
  b.add_input<decl::Float>("Start Angle"_ustr).subtype(PROP_ANGLE).default_value(0.0f).description("Starting angle of the circular arc");
  b.add_input<decl::Float>("Sweep Angle"_ustr).subtype(PROP_ANGLE).default_value(3.14159265f).description("Signed angular span of the circular arc");
  b.add_input<decl::Vector>("Start"_ustr).default_value(float3(-1, 0, 0)).description("Bezier start control point");
  b.add_input<decl::Vector>("End"_ustr).default_value(float3(1, 0, 0)).description("Bezier end control point");
  b.add_input<decl::Vector>("Start Handle"_ustr).default_value(float3(-0.33f, 1, 0)).description("Bezier start handle position");
  b.add_input<decl::Vector>("End Handle"_ustr).default_value(float3(0.33f, 1, 0)).description("Bezier end handle position");
  b.add_input<decl::Int>("Count"_ustr).default_value(64).min(0).max(1000000).description("Number of points to generate");
  b.add_input<decl::Int>("Seed"_ustr).default_value(0).description("Random point distribution seed");
  b.add_input<decl::Float>("Point Radius"_ustr).default_value(0.05f).min(0.0f).description("Radius attribute assigned to generated points");
}
static void primitive_layout(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  ui::Layout &split = layout.split(0.42f, false);
  split.column(false).label(IFACE_("Data Type"), ICON_NONE);
  split.column(false).prop(ptr, "data_type", UI_ITEM_NONE, "", ICON_NONE);
}
static void declare_get_data(NodeDeclarationBuilder &b)
{
  b.add_output<decl::Geometry>("Geometry"_ustr).description("Independent local-space geometry data from the object");
  b.add_input<decl::Object>("Object"_ustr).optional_label().description("Object whose geometry data is read");
  b.add_input<decl::Bool>("Evaluated"_ustr).default_value(false).description("Read final evaluated geometry, including modifiers and realized instances");
}
static void declare_set_data(NodeDeclarationBuilder &b)
{
  add_exec_output(b, "Then"_ustr);
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Object>("Objects"_ustr).structure_type(StructureType::List).optional_label().description("Objects receiving geometry data");
  b.add_input<decl::Geometry>("Geometry"_ustr).description("Geometry to replace or append to the target data");
  b.add_input<decl::Menu>("Mode"_ustr).static_items(data_mode_items).default_value(MenuValue(0)).description("Replace existing data or append in local coordinates");
  b.add_input<decl::Bool>("Keep Materials"_ustr).default_value(true).description("Preserve existing material slots before incoming material slots");
  b.add_input<decl::Bool>("Share Data"_ustr).default_value(false).description("Share identical geometry and material results between compatible targets");
}
static void declare_origin(NodeDeclarationBuilder &b)
{
  add_exec_output(b, "Then"_ustr);
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Menu>("Operation"_ustr).static_items(origin_items).default_value(MenuValue(0)).description("How to place the object origin or geometry");
  b.add_input<decl::Object>("Objects"_ustr).structure_type(StructureType::List).optional_label().description("Target objects; empty uses selected objects");
}
static void declare_cleanup(NodeDeclarationBuilder &b)
{
  add_exec_output(b, "Then"_ustr);
  b.add_output<decl::Int>("Count"_ustr).description("Number of datablocks, objects, or resources processed");
  add_exec_input(b, "Exec"_ustr);
  b.add_input<decl::Menu>("Operation"_ustr).static_items(cleanup_items).default_value(MenuValue(0)).description("Scene data or resource management operation");
  b.add_input<decl::Menu>("Data Type"_ustr).static_items(data_items).default_value(MenuValue(0)).description("Datablock type to purge when unused");
  b.add_input<decl::Object>("Objects"_ustr).structure_type(StructureType::List).optional_label().description("Objects whose data or materials should become independent");
  b.add_input<decl::Bool>("Object Data"_ustr).default_value(true).description("Make shared object data independent");
  b.add_input<decl::Bool>("Materials"_ustr).default_value(false).description("Make shared material datablocks independent");
}

static void register_primitive()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeCreatePrimitive"_ustr);
  ntype.ui_name = "Create Primitive";
  ntype.ui_description = "Generate Mesh, Curve, or Point Cloud geometry without creating scene objects";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = declare_primitive;
  ntype.initfunc = node_init;
  ntype.draw_buttons = primitive_layout;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_primitive)
static void register_get_data()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeGetObjectData"_ustr);
  ntype.ui_name = "Get Object Data";
  ntype.ui_description = "Read original or evaluated object geometry as reusable data";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = declare_get_data;
  ntype.initfunc = node_init;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_get_data)
static void register_set_data()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeSetObjectData"_ustr);
  ntype.ui_name = "Set Object Data";
  ntype.ui_description = "Replace or append geometry while preserving object transforms, hierarchy, and modifiers";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = declare_set_data;
  ntype.initfunc = node_init;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_set_data)
static void register_origin()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeSetOrigin"_ustr);
  ntype.ui_name = "Set Origin";
  ntype.ui_description = "Place object origins at geometry, bounds, bottom center, center of mass, or cursor";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = declare_origin;
  ntype.initfunc = node_init;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_origin)
static void register_cleanup()
{
  static bke::bNodeType ntype;
  task_node_type_base(&ntype, "TaskNodeSceneCleanup"_ustr);
  ntype.ui_name = "Scene Cleanup";
  ntype.ui_description = "Clean unused data, make data single-user, and manage packed resources and paths";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = declare_cleanup;
  ntype.initfunc = node_init;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_cleanup)

}  // namespace blender::nodes::node_task_artist_tools_cc
