/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup RNA
 */

#include "BLT_translation.hh"

#include "BKE_attribute.hh"
#include "BKE_node.hh"

#include "RNA_enum_types.hh"

#include "UI_interface_c.hh"

#include "rna_internal.hh"
#include "rna_nodetree_common.hh"

namespace blender {

static const EnumPropertyItem rna_node_geometry_curve_handle_type_items[] = {
    {GEO_NODE_CURVE_HANDLE_FREE,
     "FREE",
     ICON_HANDLE_FREE,
     "Free",
     "The handle can be moved anywhere, and does not influence the point's other handle"},
    {GEO_NODE_CURVE_HANDLE_AUTO,
     "AUTO",
     ICON_HANDLE_AUTO,
     "Auto",
     "The location is automatically calculated to be smooth"},
    {GEO_NODE_CURVE_HANDLE_VECTOR,
     "VECTOR",
     ICON_HANDLE_VECTOR,
     "Vector",
     "The location is calculated to point to the next/previous control point"},
    {GEO_NODE_CURVE_HANDLE_ALIGN,
     "ALIGN",
     ICON_HANDLE_ALIGNED,
     "Align",
     "The location is constrained to point in the opposite direction as the other handle"}};

static const EnumPropertyItem rna_enum_node_geometry_curve_handle_side_items_data[] = {
    {GEO_NODE_CURVE_HANDLE_LEFT, "LEFT", ICON_NONE, "Left", "Use the left handles"},
    {GEO_NODE_CURVE_HANDLE_RIGHT, "RIGHT", ICON_NONE, "Right", "Use the right handles"}};

const Span<EnumPropertyItem> rna_enum_node_geometry_curve_handle_side_items =
    rna_enum_node_geometry_curve_handle_side_items_data;

static const EnumPropertyItem rna_enum_node_grease_pencil_merge_mode_items_data[] = {
    {GEO_NODE_MERGE_LAYERS_BY_NAME,
     "MERGE_BY_NAME",
     0,
     "By Name",
     "Combine all layers which have the same name"},
    {GEO_NODE_MERGE_LAYERS_BY_ID,
     "MERGE_BY_ID",
     0,
     "By Group ID",
     "Provide a custom group ID for each layer and all layers with the same ID will be merged "
     "into one"},
};

const Span<EnumPropertyItem> rna_enum_node_grease_pencil_merge_mode_items =
    rna_enum_node_grease_pencil_merge_mode_items_data;

static const EnumPropertyItem rna_enum_node_grease_pencil_stroke_type_items_data[] = {
    {GEO_NODE_GREASE_PENCIL_STROKE,
     "STROKE",
     ICON_GP_DRAW_STROKE,
     "Stroke",
     "Set the color and opacity for the points of the stroke"},
    {GEO_NODE_GREASE_PENCIL_FILL,
     "FILL",
     ICON_GP_DRAW_FILL,
     "Fill",
     "Set the color and opacity for the stroke fills"},
    {GEO_NODE_GREASE_PENCIL_BOTH,
     "BOTH",
     ICON_GP_DRAW_BOTH,
     "Both",
     "Set the color and opacity for stroke points and fills together"},
};

const Span<EnumPropertyItem> rna_enum_node_grease_pencil_stroke_type_items =
    rna_enum_node_grease_pencil_stroke_type_items_data;

}  // namespace blender

#ifdef RNA_RUNTIME

#  include <cmath>

#  include "NOD_geo_bake.hh"
#  include "NOD_geo_capture_attribute.hh"
#  include "NOD_geo_closure_to_list.hh"
#  include "NOD_geo_combine_list.hh"
#  include "NOD_geo_expression.hh"
#  include "NOD_geo_wrangle.hh"
#  include "NOD_geo_field_to_grid.hh"
#  include "NOD_geo_field_to_list.hh"
#  include "NOD_geo_foreach_geometry_element.hh"
#  include "NOD_geo_index_switch.hh"
#  include "NOD_geo_menu_switch.hh"
#  include "NOD_geo_rasterize_points.hh"
#  include "NOD_geo_repeat.hh"
#  include "NOD_geo_viewer.hh"

namespace blender {

using nodes::BakeItemsAccessor;
using nodes::CaptureAttributeItemsAccessor;
using nodes::ImageBakeItemsAccessor;
using nodes::ImageCacheItemsAccessor;
using nodes::ClosureToListItemsAccessor;
using nodes::CombineListItemsAccessor;
using nodes::FieldToGridItemsAccessor;
using nodes::FieldToListItemsAccessor;
using nodes::ForeachGeometryElementGenerationItemsAccessor;
using nodes::ForeachGeometryElementInputItemsAccessor;
using nodes::ForeachGeometryElementMainItemsAccessor;
using nodes::GeoViewerItemsAccessor;
using nodes::HLSLInputItemsAccessor;
using nodes::HLSLOutputItemsAccessor;
using nodes::ShaderWrangleInputItemsAccessor;
using nodes::ShaderWrangleFieldItemsAccessor;
using nodes::ShaderWrangleOutputItemsAccessor;
using nodes::ImageWrangleInputItemsAccessor;
using nodes::ImageWrangleOutputItemsAccessor;
using nodes::IndexSwitchItemsAccessor;
using nodes::MenuSwitchItemsAccessor;
using nodes::RasterizePointsItemsAccessor;
using nodes::RepeatItemsAccessor;
using nodes::SimulationItemsAccessor;

static bool generic_attribute_type_supported(const EnumPropertyItem *item)
{
  return ELEM(item->value,
              CD_PROP_FLOAT,
              CD_PROP_FLOAT2,
              CD_PROP_FLOAT3,
              CD_PROP_COLOR,
              CD_PROP_BOOL,
              CD_PROP_INT32,
              CD_PROP_BYTE_COLOR,
              CD_PROP_QUATERNION,
              CD_PROP_FLOAT4X4);
}

static bool generic_attribute_type_supported_with_socket(const EnumPropertyItem *item)
{
  return generic_attribute_type_supported(item) &&
         !ELEM(item->value, CD_PROP_BYTE_COLOR, CD_PROP_FLOAT2);
}

static Span<EnumPropertyItem> rna_GeometryNodeAttributeType_type_with_socket_itemf(
    bContext * /*C*/,
    PointerRNA * /*ptr*/,
    PropertyRNA * /*prop*/,
    Vector<EnumPropertyItem> &r_items)
{
  return itemf_function_check(
      rna_enum_attribute_type_items, generic_attribute_type_supported_with_socket, r_items);
}

static Span<EnumPropertyItem> rna_GeometryNodeAttributeDomain_attribute_domain_itemf(
    bContext * /*C*/,
    PointerRNA * /*ptr*/,
    PropertyRNA * /*prop*/,
    Vector<EnumPropertyItem> &r_items)
{
  for (const EnumPropertyItem &item : rna_enum_attribute_domain_items) {
    r_items.append(item);
  }

  return r_items;
}

/** Similar to #rna_NodeSocket_structure_type_item_filter. */
static Span<EnumPropertyItem> rna_GeometryNodeClosureToListItem_structure_type_itemf(
    bContext * /*C*/, PointerRNA *ptr, PropertyRNA * /*prop*/, Vector<EnumPropertyItem> &r_items)
{
  const bNodeTree *ntree = reinterpret_cast<const bNodeTree *>(ptr->owner_id);
  const auto &item = *static_cast<const GeometryNodeClosureToListItem *>(ptr->data);
  const auto socket_type = eNodeSocketDatatype(item.socket_type);

  if (!ntree) {
    return rna_enum_dummy_NULL_items;
  }
  const bool is_geometry_nodes = ntree->type == NTREE_GEOMETRY;
  const bool supports_fields = is_geometry_nodes &&
                               nodes::socket_type_supports_fields(socket_type);
  const bool supports_grids = is_geometry_nodes && nodes::socket_type_supports_grids(socket_type);
  /* Lists of lists are sort of arbitrarily not supported yet. */
  const bool supports_lists = false;

  for (const EnumPropertyItem &item : rna_enum_node_socket_structure_type_items) {
    switch (NodeSocketInterfaceStructureType(item.value)) {
      case NodeSocketInterfaceStructureType::Single: {
        r_items.append(item);
        break;
      }
      case NodeSocketInterfaceStructureType::Auto: {
        break;
      }
      case NodeSocketInterfaceStructureType::Dynamic: {
        if (supports_fields || supports_grids) {
          r_items.append(item);
        }
        break;
      }
      case NodeSocketInterfaceStructureType::Field: {
        if (supports_fields) {
          r_items.append(item);
        }
        break;
      }
      case NodeSocketInterfaceStructureType::Grid: {
        if (supports_grids) {
          r_items.append(item);
        }
        break;
      }
      case NodeSocketInterfaceStructureType::List: {
        if (supports_lists) {
          r_items.append(item);
        }
        break;
      }
    }
  }
  return r_items;
}

static IndexSwitchItem *rna_NodeIndexSwitchItems_new(ID *id, bNode *node, Main *bmain)
{
  IndexSwitchItem *new_item = nodes::socket_items::add_item<IndexSwitchItemsAccessor>(*node);

  bNodeTree *ntree = reinterpret_cast<bNodeTree *>(id);
  BKE_ntree_update_tag_node_property(ntree, node);
  BKE_main_ensure_invariants(*bmain, ntree->id);
  WM_main_add_notifier(NC_NODE | NA_EDITED, ntree);

  return new_item;
}

static NodeGeometryRasterizePointsItem *rna_NodeGeometryRasterizePointsItems_new(ID *id,
                                                                                 bNode *node,
                                                                                 Main *bmain,
                                                                                 const char *name)
{
  NodeGeometryRasterizePointsItem *new_item =
      nodes::socket_items::add_item_with_name<RasterizePointsItemsAccessor>(*node, name);

  bNodeTree *ntree = reinterpret_cast<bNodeTree *>(id);
  BKE_ntree_update_tag_node_property(ntree, node);
  BKE_main_ensure_invariants(*bmain, ntree->id);
  WM_main_add_notifier(NC_NODE | NA_EDITED, ntree);

  return new_item;
}

static CombineListItem *rna_NodeCombineListItems_new(ID *id, bNode *node, Main *bmain)
{
  CombineListItem *new_item = nodes::socket_items::add_item<CombineListItemsAccessor>(*node);

  bNodeTree *ntree = reinterpret_cast<bNodeTree *>(id);
  BKE_ntree_update_tag_node_property(ntree, node);
  BKE_main_ensure_invariants(*bmain, ntree->id);
  WM_main_add_notifier(NC_NODE | NA_EDITED, ntree);

  return new_item;
}

/* The same as #grid_socket_type_items_filter_fn. */
static Span<EnumPropertyItem> rna_NodeFieldToGridItem_data_type_itemf(
    bContext * /*C*/,
    PointerRNA * /*ptr*/,
    PropertyRNA * /*prop*/,
    Vector<EnumPropertyItem> &r_items)
{
  return itemf_function_check(
      rna_enum_node_socket_data_type_items,
      [](const EnumPropertyItem *item) {
        return nodes::socket_type_supports_grids(eNodeSocketDatatype(item->value));
      },
      r_items);
}

static Span<EnumPropertyItem> rna_NodeGeometryCaptureAttributeItem_data_type_itemf(
    bContext * /*C*/,
    PointerRNA * /*ptr*/,
    PropertyRNA * /*prop*/,
    Vector<EnumPropertyItem> &r_items)
{
  /* See #attribute_type_type_with_socket_fn. */
  return itemf_function_check(
      rna_enum_attribute_type_items,
      [](const EnumPropertyItem *item) {
        return ELEM(item->value,
                    CD_PROP_FLOAT,
                    CD_PROP_FLOAT3,
                    CD_PROP_COLOR,
                    CD_PROP_BOOL,
                    CD_PROP_INT32,
                    CD_PROP_QUATERNION,
                    CD_PROP_FLOAT4X4,
                    CD_PROP_STRING);
      },
      r_items);
}

static int rna_ImageBakeImage_color_space_get(PointerRNA *ptr)
{
  bNode *node = ptr->data_as<bNode>();
  NodeImageBakeImage *storage = static_cast<NodeImageBakeImage *>(node->storage);
  /* Empty name = Auto (special enum value -1). */
  if (storage->color_space[0] == '\0') {
    return -1;
  }
  return IMB_colormanagement_colorspace_get_named_index(storage->color_space);
}

static void rna_ImageBakeImage_color_space_set(PointerRNA *ptr, int value)
{
  bNode *node = ptr->data_as<bNode>();
  NodeImageBakeImage *storage = static_cast<NodeImageBakeImage *>(node->storage);
  if (value < 0) {
    storage->color_space[0] = '\0';
    return;
  }
  const char *name = IMB_colormanagement_colorspace_get_indexed_name(value);
  if (name && name[0]) {
    STRNCPY_UTF8(storage->color_space, name);
  }
  else {
    storage->color_space[0] = '\0';
  }
}

static Span<EnumPropertyItem> rna_ImageBakeImage_color_space_itemf(
    bContext * /*C*/,
    PointerRNA * /*ptr*/,
    PropertyRNA * /*prop*/,
    Vector<EnumPropertyItem> &r_items)
{
  /* First entry: automatic default based on file format. */
  static const EnumPropertyItem auto_item = {
      -1, "AUTO", 0, "Auto", "Use scene linear for EXR/HDR, default byte space otherwise"};
  r_items.append(auto_item);
  IMB_colormanagement_colorspace_items_add(r_items);

  return r_items;
}

static void rna_ImageCache_ensure_init(bNode *node)
{
  if (!(node->custom2 & nodes::IMAGE_CACHE_FLAG_PROPS_INIT)) {
    node->custom1 = int16_t(nodes::ImageCacheBakeMode::Still);
    node->custom2 |= nodes::IMAGE_CACHE_FLAG_PROPS_INIT;
    node->custom3 = 1.0f;
    node->custom4 = 60.0f;
  }
}

static int rna_ImageCache_bake_mode_get(PointerRNA *ptr)
{
  bNode *node = ptr->data_as<bNode>();
  if (!(node->custom2 & nodes::IMAGE_CACHE_FLAG_PROPS_INIT)) {
    return int(nodes::ImageCacheBakeMode::Still);
  }
  return (node->custom1 == int16_t(nodes::ImageCacheBakeMode::Animation)) ?
             int(nodes::ImageCacheBakeMode::Animation) :
             int(nodes::ImageCacheBakeMode::Still);
}

static void rna_ImageCache_bake_mode_set(PointerRNA *ptr, int value)
{
  bNode *node = ptr->data_as<bNode>();
  rna_ImageCache_ensure_init(node);
  node->custom1 = int16_t(value == int(nodes::ImageCacheBakeMode::Animation) ?
                              nodes::ImageCacheBakeMode::Animation :
                              nodes::ImageCacheBakeMode::Still);
}

static bool rna_ImageCache_use_custom_range_get(PointerRNA *ptr)
{
  bNode *node = ptr->data_as<bNode>();
  if (!(node->custom2 & nodes::IMAGE_CACHE_FLAG_PROPS_INIT)) {
    return false;
  }
  return (node->custom2 & nodes::IMAGE_CACHE_FLAG_CUSTOM_RANGE) != 0;
}

static void rna_ImageCache_use_custom_range_set(PointerRNA *ptr, bool value)
{
  bNode *node = ptr->data_as<bNode>();
  rna_ImageCache_ensure_init(node);
  if (value) {
    node->custom2 |= nodes::IMAGE_CACHE_FLAG_CUSTOM_RANGE;
  }
  else {
    node->custom2 &= ~nodes::IMAGE_CACHE_FLAG_CUSTOM_RANGE;
  }
}

static int rna_ImageCache_frame_start_get(PointerRNA *ptr)
{
  bNode *node = ptr->data_as<bNode>();
  if (!(node->custom2 & nodes::IMAGE_CACHE_FLAG_PROPS_INIT)) {
    return 1;
  }
  return int(std::lround(node->custom3));
}

static void rna_ImageCache_frame_start_set(PointerRNA *ptr, int value)
{
  bNode *node = ptr->data_as<bNode>();
  rna_ImageCache_ensure_init(node);
  node->custom3 = float(value);
}

static int rna_ImageCache_frame_end_get(PointerRNA *ptr)
{
  bNode *node = ptr->data_as<bNode>();
  if (!(node->custom2 & nodes::IMAGE_CACHE_FLAG_PROPS_INIT)) {
    return 60;
  }
  return int(std::lround(node->custom4));
}

static void rna_ImageCache_frame_end_set(PointerRNA *ptr, int value)
{
  bNode *node = ptr->data_as<bNode>();
  rna_ImageCache_ensure_init(node);
  node->custom4 = float(value);
}

static NodeEnumItem *rna_NodeMenuSwitchItems_new(ID *id,
                                                 bNode *node,
                                                 Main *bmain,
                                                 const char *name)
{
  NodeEnumItem *new_item = nodes::socket_items::add_item_with_name<MenuSwitchItemsAccessor>(*node,
                                                                                            name);

  bNodeTree *ntree = reinterpret_cast<bNodeTree *>(id);
  BKE_ntree_update_tag_node_property(ntree, node);
  BKE_main_ensure_invariants(*bmain, ntree->id);
  WM_main_add_notifier(NC_NODE | NA_EDITED, ntree);

  return new_item;
}

static PointerRNA rna_NodeMenuSwitch_enum_definition_get(PointerRNA *ptr)
{
  /* Return node itself. The data is now directly available on the node and does not have to be
   * accessed through "enum_definition". */
  return *ptr;
}

static int rna_MergeLayers_mode_get(PointerRNA *ptr)
{
  bNode *node = ptr->data_as<bNode>();
  const bNodeSocket *socket = bke::node_find_socket(*node, SOCK_IN, "Mode"_ustr);
  return socket->default_value_typed<bNodeSocketValueMenu>()->value;
}

static void rna_MergeLayers_mode_set(PointerRNA *ptr, int value)
{
  bNode *node = ptr->data_as<bNode>();
  bNodeSocket *socket = bke::node_find_socket(*node, SOCK_IN, "Mode"_ustr);
  socket->default_value_typed<bNodeSocketValueMenu>()->value = value;
}

static int rna_SetGreasePencilColor_mode_get(PointerRNA *ptr)
{
  bNode *node = ptr->data_as<bNode>();
  const bNodeSocket *socket = bke::node_find_socket(*node, SOCK_IN, "Mode"_ustr);
  return socket->default_value_typed<bNodeSocketValueMenu>()->value;
}

static void rna_SetGreasePencilColor_mode_set(PointerRNA *ptr, int value)
{
  bNode *node = ptr->data_as<bNode>();
  bNodeSocket *socket = bke::node_find_socket(*node, SOCK_IN, "Mode"_ustr);
  socket->default_value_typed<bNodeSocketValueMenu>()->value = value;
}

static int rna_SetGreasePencilDepth_depth_order_get(PointerRNA *ptr)
{
  bNode *node = ptr->data_as<bNode>();
  const bNodeSocket *socket = bke::node_find_socket(*node, SOCK_IN, "Depth Order"_ustr);
  return socket->default_value_typed<bNodeSocketValueMenu>()->value;
}

static void rna_SetGreasePencilDepth_depth_order_set(PointerRNA *ptr, int value)
{
  bNode *node = ptr->data_as<bNode>();
  bNodeSocket *socket = bke::node_find_socket(*node, SOCK_IN, "Depth Order"_ustr);
  socket->default_value_typed<bNodeSocketValueMenu>()->value = value;
}

int rna_GeometryNodeModalKeymapItem_map_type_get(PointerRNA *ptr)
{
  const auto &item = *static_cast<const GeometryNodeModalKeymapItem *>(ptr->data);
  return WM_keymap_map_type_from_event_type(item.type);
}

/** Mirrors #rna_wmKeyMapItem_map_type_set: the map type is derived from the event type. */
void rna_GeometryNodeModalKeymapItem_map_type_set(PointerRNA *ptr, const int value)
{
  auto &item = *static_cast<GeometryNodeModalKeymapItem *>(ptr->data);
  if (value == WM_keymap_map_type_from_event_type(item.type)) {
    return;
  }
  switch (value) {
    case KMI_TYPE_KEYBOARD:
      item.type = EVT_AKEY;
      item.val = KM_PRESS;
      break;
    case KMI_TYPE_MOUSE:
      item.type = LEFTMOUSE;
      item.val = KM_PRESS;
      break;
    case KMI_TYPE_TEXTINPUT:
      item.type = wmEventType(KM_TEXTINPUT);
      item.val = KM_NOTHING;
      break;
    case KMI_TYPE_TIMER:
      item.type = TIMER;
      item.val = KM_NOTHING;
      break;
    case KMI_TYPE_NDOF:
      item.type = NDOF_MOTION;
      item.val = KM_NOTHING;
      break;
  }
}

void rna_GeometryNodeModalKeymapItem_update(Main *bmain, Scene *scene, PointerRNA *ptr)
{
  bNodeTree *ntree = reinterpret_cast<bNodeTree *>(ptr->owner_id);
  BKE_ntree_update_tag_modal_keymap(ntree);
  rna_NodeTree_update_asset(bmain, scene, ptr);
}

/** Image Process Import Geometry: allow any standard GeometryNodeTree (exclude legacy Import Points). */
static bool rna_ImageImportGeo_node_tree_poll(PointerRNA * /*ptr*/, const PointerRNA value)
{
  const bNodeTree *ngroup = static_cast<const bNodeTree *>(value.data);
  if (!ngroup || ngroup->type != NTREE_GEOMETRY) {
    return false;
  }
  return !nodes::image_points::is_import_points_geometry_tree(*ngroup);
}

static void rna_ImageImportGeo_node_tree_set(PointerRNA *ptr,
                                             PointerRNA value,
                                             ReportList * /*reports*/)
{
  bNode *node = ptr->data_as<bNode>();
  bNodeTree *ngroup = static_cast<bNodeTree *>(value.data);

  if (ngroup && (ngroup->type != NTREE_GEOMETRY ||
                 nodes::image_points::is_import_points_geometry_tree(*ngroup)))
  {
    return;
  }
  if (node->id == reinterpret_cast<ID *>(ngroup)) {
    return;
  }

  if (node->id) {
    id_us_min(node->id);
  }
  if (ngroup) {
    id_us_plus(&ngroup->id);
  }
  node->id = reinterpret_cast<ID *>(ngroup);
}

/** Image Process Import Points: only COP-Import Point* locked Geometry groups. */
static bool rna_ImageImportPoints_node_tree_poll(PointerRNA * /*ptr*/, const PointerRNA value)
{
  const bNodeTree *ngroup = static_cast<const bNodeTree *>(value.data);
  if (!ngroup || ngroup->type != NTREE_GEOMETRY) {
    return false;
  }
  /* Locked flag and/or COP-Import Point name prefix. */
  if (nodes::image_points::is_import_points_geometry_tree(*ngroup)) {
    return true;
  }
  return nodes::image_points::is_import_points_tree_name(ngroup->id.name + 2);
}

static void rna_ImageImportPoints_node_tree_set(PointerRNA *ptr,
                                                PointerRNA value,
                                                ReportList * /*reports*/)
{
  bNode *node = ptr->data_as<bNode>();
  bNodeTree *ngroup = static_cast<bNodeTree *>(value.data);

  if (ngroup) {
    if (ngroup->type != NTREE_GEOMETRY ||
        !(nodes::image_points::is_import_points_geometry_tree(*ngroup) ||
          nodes::image_points::is_import_points_tree_name(ngroup->id.name + 2)))
    {
      return;
    }
  }

  if (node->id) {
    id_us_min(node->id);
    node->id = nullptr;
  }
  if (ngroup) {
    node->id = &ngroup->id;
    id_us_plus(node->id);
    /* Ensure lock + fixed interface when user assigns an existing COP group. */
    nodes::image_points::lock_import_points_geometry_tree(*ngroup);
  }
}

}  // namespace blender

#else

namespace blender {

static void def_geo_image_texture(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  /* Match ShaderNodeTexImage sampling enums (Image is a socket, not node->id). */
  static const EnumPropertyItem prop_projection_items[] = {
      {SHD_PROJ_FLAT,
       "FLAT",
       0,
       "Flat",
       "Image is projected flat using the X and Y coordinates of the texture vector"},
      {SHD_PROJ_BOX,
       "BOX",
       0,
       "Box",
       "Image is projected using different components for each side of the object space bounding "
       "box"},
      {SHD_PROJ_SPHERE,
       "SPHERE",
       0,
       "Sphere",
       "Image is projected spherically using the Z axis as central"},
      {SHD_PROJ_TUBE,
       "TUBE",
       0,
       "Tube",
       "Image is projected from the tube using the Z axis as central"},
  };

  srna.sdna_from("NodeGeometryImageTexture", "storage");

  srna.add_enum("interpolation")
      .items(sh_tex_prop_interpolation_items)
      .label("Interpolation")
      .description("Method for smoothing values between pixels")
      .update("rna_Node_update");

  srna.add_enum("projection")
      .items(prop_projection_items)
      .label("Projection")
      .description("Method to project 2D image on object with a 3D texture vector")
      .translation_context(BLT_I18NCONTEXT_ID_IMAGE)
      .update("rna_Node_update");

  srna.add_float("projection_blend", PROP_FACTOR)
      .sdna("projection_blend")
      .range(0.0f, 1.0f)
      .soft_range(0.0f, 1.0f)
      .step(1)
      .precision(3)
      .label("Projection Blend")
      .description("For box projection, amount of blend to use between sides")
      .update("rna_Node_update");

  srna.add_enum("extension")
      .items(prop_image_extension)
      .label("Extension")
      .description("How the image is extrapolated past its original bounds")
      .translation_context(BLT_I18NCONTEXT_ID_IMAGE)
      .update("rna_Node_update");

  /* Same as ShaderNodeTexImage: Source / movie frames / multilayer via ImageUser. */
  srna.add_pointer("image_user")
      .never_null()
      .sdna("iuser")
      .label("Image User")
      .description("Parameters defining which layer, pass and frame of the image is displayed")
      .update("rna_Node_update");
}

static void rna_def_geo_gizmo_transform(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.sdna_from("NodeGeometryTransformGizmo", "storage");

  srna.add_bool("use_translation_x")
      .sdna("flag", GEO_NODE_TRANSFORM_GIZMO_USE_TRANSLATION_X)
      .default_value(true)
      .label("Use Translation X")
      .description(nullptr)
      .update("rna_Node_update");

  srna.add_bool("use_translation_y")
      .sdna("flag", GEO_NODE_TRANSFORM_GIZMO_USE_TRANSLATION_Y)
      .default_value(true)
      .label("Use Translation Y")
      .description(nullptr)
      .update("rna_Node_update");

  srna.add_bool("use_translation_z")
      .sdna("flag", GEO_NODE_TRANSFORM_GIZMO_USE_TRANSLATION_Z)
      .default_value(true)
      .label("Use Translation Z")
      .description(nullptr)
      .update("rna_Node_update");

  srna.add_bool("use_rotation_x")
      .sdna("flag", GEO_NODE_TRANSFORM_GIZMO_USE_ROTATION_X)
      .default_value(true)
      .label("Use Rotation X")
      .description(nullptr)
      .update("rna_Node_update");

  srna.add_bool("use_rotation_y")
      .sdna("flag", GEO_NODE_TRANSFORM_GIZMO_USE_ROTATION_Y)
      .default_value(true)
      .label("Use Rotation Y")
      .description(nullptr)
      .update("rna_Node_update");

  srna.add_bool("use_rotation_z")
      .sdna("flag", GEO_NODE_TRANSFORM_GIZMO_USE_ROTATION_Z)
      .default_value(true)
      .label("Use Rotation Z")
      .description(nullptr)
      .update("rna_Node_update");

  srna.add_bool("use_scale_x")
      .sdna("flag", GEO_NODE_TRANSFORM_GIZMO_USE_SCALE_X)
      .default_value(true)
      .label("Use Scale X")
      .description(nullptr)
      .update("rna_Node_update");

  srna.add_bool("use_scale_y")
      .sdna("flag", GEO_NODE_TRANSFORM_GIZMO_USE_SCALE_Y)
      .default_value(true)
      .label("Use Scale Y")
      .description(nullptr)
      .update("rna_Node_update");

  srna.add_bool("use_scale_z")
      .sdna("flag", GEO_NODE_TRANSFORM_GIZMO_USE_SCALE_Z)
      .default_value(true)
      .label("Use Scale Z")
      .description(nullptr)
      .update("rna_Node_update");
}

static void def_geo_curve_sample(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem mode_items[] = {
      {GEO_NODE_CURVE_SAMPLE_FACTOR,
       "FACTOR",
       0,
       "Factor",
       "Find sample positions on the curve using a factor of its total length"},
      {GEO_NODE_CURVE_SAMPLE_LENGTH,
       "LENGTH",
       0,
       "Length",
       "Find sample positions on the curve using a distance from its beginning"},
  };

  srna.sdna_from("NodeGeometryCurveSample", "storage");

  srna.add_enum("mode")
      .items(mode_items)
      .label("Mode")
      .description("Method for sampling input")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_socket_update");

  srna.add_bool("use_all_curves")
      .label("All Curves")
      .description(
          "Sample lengths based on the total length of all curves, rather than "
          "using a length inside each selected curve")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_socket_update");

  srna.add_enum("data_type")
      .items(rna_enum_attribute_type_items)
      .funcs(nullptr, nullptr, "rna_GeometryNodeAttributeType_type_with_socket_itemf")
      .default_value(CD_PROP_FLOAT)
      .label("Data Type")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_socket_update");
}

static void def_geo_distribute_points_on_faces(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  static const EnumPropertyItem rna_node_geometry_distribute_points_on_faces_mode_items[] = {
      {GEO_NODE_POINT_DISTRIBUTE_POINTS_ON_FACES_RANDOM,
       "RANDOM",
       0,
       "Random",
       "Distribute points randomly on the surface"},
      {GEO_NODE_POINT_DISTRIBUTE_POINTS_ON_FACES_POISSON,
       "POISSON",
       0,
       "Poisson Disk",
       "Distribute the points randomly on the surface while taking a minimum distance between "
       "points into account"},
  };

  srna.add_enum("distribute_method")
      .sdna("custom1")
      .items(rna_node_geometry_distribute_points_on_faces_mode_items)
      .default_value(GEO_NODE_POINT_DISTRIBUTE_POINTS_ON_FACES_RANDOM)
      .label("Distribution Method")
      .description("Method to use for scattering points")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_socket_update");

  srna.add_bool("use_legacy_normal")
      .sdna("custom2", 1)
      .label("Legacy Normal")
      .description(
          "Output the normal and rotation values that have been output "
          "before the node started taking smooth normals into account")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_socket_update");
}

static void def_geo_curve_set_handle_type(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.sdna_from("NodeGeometryCurveSetHandles", "storage");

  srna.add_enum("handle_type")
      .sdna("handle_type")
      .label("Handle Type")
      .items(rna_node_geometry_curve_handle_type_items)
      .default_value(GEO_NODE_CURVE_HANDLE_AUTO)
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_socket_update");

  srna.add_enum_flag("mode")
      .animatable(false)
      .items(rna_enum_node_geometry_curve_handle_side_items)
      .default_value(GEO_NODE_CURVE_HANDLE_LEFT | GEO_NODE_CURVE_HANDLE_RIGHT)
      .label("Mode")
      .description("Whether to update left and right handles")
      .update(NC_NODE | NA_EDITED, "rna_Node_socket_update");
}

static void def_geo_simulation_input(BlenderRNA *brna, rna::StructBuilder srna)
{
  srna.sdna_from("NodeGeometrySimulationInput", "storage");

  def_common_zone_input(brna, srna);
}

static void def_image_sim_zone_input(BlenderRNA *brna, rna::StructBuilder srna)
{
  srna.sdna_from("NodeImageSimZoneInput", "storage");
  def_common_zone_input(brna, srna);
}

static void def_geo_repeat_input(BlenderRNA *brna, rna::StructBuilder srna)
{
  srna.sdna_from("NodeGeometryRepeatInput", "storage");

  def_common_zone_input(brna, srna);
}

static void def_geo_foreach_geometry_element_input(BlenderRNA *brna, rna::StructBuilder srna)
{
  srna.sdna_from("NodeGeometryForeachGeometryElementInput", "storage");

  def_common_zone_input(brna, srna);
}

static void rna_def_geo_simulation_state_item(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "SimulationStateItem");
  srna.label("Simulation Item").sdna("NodeSimulationItem");

  rna_def_node_item_array_socket_item_common(srna, "SimulationItemsAccessor", true);

  srna.add_enum("attribute_domain")
      .items(rna_enum_attribute_domain_items)
      .funcs(nullptr, nullptr, "rna_GeometryNodeAttributeDomain_attribute_domain_itemf")
      .label("Attribute Domain")
      .description("Domain where the field is captured if it is not already an attribute-field")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_ItemArray_item_update<SimulationItemsAccessor>");
}

static void rna_def_geo_simulation_state_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeGeometrySimulationOutputItems");
  srna.sdna("bNode").label("Items").description("Collection of simulation items");

  rna_def_node_item_array_new_with_socket_and_name(
      srna, "SimulationStateItem", "SimulationItemsAccessor");
  rna_def_node_item_array_common_functions(srna, "SimulationStateItem", "SimulationItemsAccessor");
}

static void def_geo_simulation_output(BlenderRNA *brna, rna::StructBuilder srna)
{
  static const EnumPropertyItem cache_limit_mode_items[] = {
      {GEO_NODE_SIMULATION_CACHE_LIMIT_FRAMES,
       "FRAMES",
       0,
       "Frames",
       "Limit the number of cached frames"},
      {GEO_NODE_SIMULATION_CACHE_LIMIT_MEMORY,
       "MEMORY",
       0,
       "Memory",
       "Limit approximate memory occupied by cached frames"},
  };
  rna_def_geo_simulation_state_item(brna);
  rna_def_geo_simulation_state_items(brna);

  srna.sdna_from("NodeGeometrySimulationOutput", "storage");

  srna.add_collection("state_items")
      .sdna("items", "items_num")
      .struct_type("SimulationStateItem")
      .label("Items")
      .srna("NodeGeometrySimulationOutputItems");

  srna.add_int("active_index", PROP_UNSIGNED)
      .sdna("active_index")
      .label("Active Item Index")
      .description("Index of the active item")
      .no_deg_update()
      .animatable(false)
      .update(NC_NODE);

  srna.add_pointer("active_item")
      .struct_type("SimulationStateItem")
      .funcs("rna_Node_ItemArray_active_get<SimulationItemsAccessor>",
             "rna_Node_ItemArray_active_set<SimulationItemsAccessor>")
      .editable()
      .no_deg_update()
      .label("Active Item Index")
      .description("Index of the active item")
      .update(NC_NODE);

  srna.add_enum("cache_limit_mode")
      .sdna("cache_limit_mode")
      .items(cache_limit_mode_items)
      .label("Cache Limit Mode")
      .description("How the simulation cache limit is measured")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_update");

  srna.add_int("cache_limit", PROP_UNSIGNED)
      .sdna("cache_limit")
      .range(1, INT_MAX)
      .soft_range(1, 10000)
      .step(1)
      .label("Cache Limit")
      .description("Maximum number of unbaked simulation frames kept in memory")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_update");

  srna.add_float("cache_memory_limit")
      .sdna("cache_memory_limit")
      .range(0.001f, 1.0e6f)
      .soft_range(0.1f, 65536.0f)
      .step(10)
      .precision(1)
      .label("Memory Limit (MB)")
      .description(
          "Approximate maximum memory for unbaked simulation frames in megabytes (MB, 1024×1024 "
          "bytes); older frames are freed first")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_update");

  srna.add_int("cached_frames", PROP_UNSIGNED)
      .sdna("cached_frames")
      .range(1, INT_MAX)
      .soft_range(1, 500)
      .step(1)
      .label("Cached Frames")
      .description(
          "GPU Texture Editor: number of recent simulation frames kept as a full dense cache")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_update");

  srna.add_int("checkpoint_rate", PROP_UNSIGNED)
      .sdna("checkpoint_rate")
      .range(0, INT_MAX)
      .soft_range(0, 500)
      .step(1)
      .label("Checkpoint Rate")
      .description(
          "GPU Texture Editor: store a simulation checkpoint every N frames (0 disables). Scrubbing "
          "outside the dense cache seeks the nearest earlier checkpoint and recomputes forward")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_geo_merge_layers(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.add_enum("mode")
      .items(rna_enum_node_grease_pencil_merge_mode_items)
      .label("Mode")
      .description("Determines how to choose which layers are merged")
      .funcs("rna_MergeLayers_mode_get", "rna_MergeLayers_mode_set")
      .update(NC_NODE | NA_EDITED, "rna_Node_update")
      .deprecated("Replaced by '.inputs[\"Mode\"]'.", 503, 600);
}

static void def_geo_set_grease_pencil_color(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.add_enum("mode")
      .items(rna_enum_node_grease_pencil_stroke_type_items)
      .label("Mode")
      .description("Set the color and opacity for strokes or fills")
      .funcs("rna_SetGreasePencilColor_mode_get", "rna_SetGreasePencilColor_mode_set")
      .update(NC_NODE | NA_EDITED, "rna_Node_update")
      .deprecated("Replaced by '.inputs[\"Mode\"]'.", 503, 600);
}

static void def_geo_set_grease_pencil_depth(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.add_enum("depth_order")
      .items(rna_enum_stroke_depth_order_items)
      .label("Depth Order")
      .funcs("rna_SetGreasePencilDepth_depth_order_get",
             "rna_SetGreasePencilDepth_depth_order_set")
      .update(NC_NODE | NA_EDITED, "rna_Node_update")
      .deprecated("Replaced by '.inputs[\"Depth Order\"]'.", 503, 600);
}

static void rna_def_geo_repeat_item(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "RepeatItem");
  srna.label("Repeat Item").sdna("NodeRepeatItem");

  rna_def_node_item_array_socket_item_common(srna, "RepeatItemsAccessor", true);
}

static void rna_def_geo_repeat_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeGeometryRepeatOutputItems");
  srna.sdna("bNode").label("Items").description("Collection of repeat items");

  rna_def_node_item_array_new_with_socket_and_name(srna, "RepeatItem", "RepeatItemsAccessor");
  rna_def_node_item_array_common_functions(srna, "RepeatItem", "RepeatItemsAccessor");
}

static void def_geo_repeat_output(BlenderRNA *brna, rna::StructBuilder srna)
{
  rna_def_geo_repeat_item(brna);
  rna_def_geo_repeat_items(brna);

  srna.sdna_from("NodeGeometryRepeatOutput", "storage");

  srna.add_collection("repeat_items")
      .sdna("items", "items_num")
      .struct_type("RepeatItem")
      .label("Items")
      .srna("NodeGeometryRepeatOutputItems");

  srna.add_int("active_index", PROP_UNSIGNED)
      .sdna("active_index")
      .label("Active Item Index")
      .description("Index of the active item")
      .animatable(false)
      .no_deg_update()
      .update(NC_NODE);

  srna.add_pointer("active_item")
      .struct_type("RepeatItem")
      .funcs("rna_Node_ItemArray_active_get<RepeatItemsAccessor>",
             "rna_Node_ItemArray_active_set<RepeatItemsAccessor>")
      .editable()
      .no_deg_update()
      .label("Active Item Index")
      .description("Index of the active item")
      .update(NC_NODE);

  srna.add_int("inspection_index")
      .soft_range(0, INT32_MAX)
      .label("Inspection Index")
      .description(
          "Iteration index that is used by inspection features like the viewer "
          "node or socket inspection")
      .update(NC_NODE, "rna_Node_update");
}

static void rna_def_geo_viewer_item(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeGeometryViewerItem");
  srna.label("Viewer Item").sdna("NodeGeometryViewerItem");

  rna_def_node_item_array_socket_item_common(srna, "GeoViewerItemsAccessor", true);

  srna.add_bool("auto_remove")
      .sdna("flag", NODE_GEO_VIEWER_ITEM_FLAG_AUTO_REMOVE)
      .no_deg_update()
      .animatable(false)
      .label("Auto Remove")
      .description("Remove the item automatically when it is unlinked")
      .update(NC_NODE | NA_EDITED, "rna_Node_ItemArray_item_update<GeoViewerItemsAccessor>");
}

static void rna_def_geo_viewer_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeGeometryViewerItems");
  srna.sdna("bNode").label("Items").description("Collection of viewer items");

  rna_def_node_item_array_new_with_socket_and_name(
      srna, "NodeGeometryViewerItem", "GeoViewerItemsAccessor");
  rna_def_node_item_array_common_functions(
      srna, "NodeGeometryViewerItem", "GeoViewerItemsAccessor");
}

static void rna_def_geo_viewer(BlenderRNA *brna, rna::StructBuilder srna)
{
  rna_def_geo_viewer_item(brna);
  rna_def_geo_viewer_items(brna);

  srna.add_int("ui_shortcut")
      .sdna("custom1")
      .funcs(nullptr, "rna_Node_Viewer_shortcut_node_set")
      .animatable(false)
      .override_ignore()
      .default_value(NODE_VIEWER_SHORTCUT_NONE)
      .update(NC_NODE | ND_DISPLAY);

  srna.sdna_from("NodeGeometryViewer", "storage");

  srna.add_collection("viewer_items")
      .sdna("items", "items_num")
      .struct_type("NodeGeometryViewerItem")
      .label("Viewer Items")
      .srna("NodeGeometryViewerItems");

  srna.add_int("active_index", PROP_UNSIGNED)
      .sdna("active_index")
      .label("Active Item Index")
      .description("Index of the active item")
      .animatable(false)
      .no_deg_update()
      .update(NC_NODE);

  srna.add_pointer("active_item")
      .struct_type("NodeGeometryViewerItem")
      .label("Active Item")
      .editable()
      .no_deg_update()
      .funcs("rna_Node_ItemArray_active_get<GeoViewerItemsAccessor>",
             "rna_Node_ItemArray_active_set<GeoViewerItemsAccessor>");

  srna.add_enum("domain")
      .items(rna_enum_attribute_domain_with_auto_items)
      .default_value(int(bke::AttrDomainSelection::Auto))
      .animatable(false)
      .label("Domain")
      .description("Domain to evaluate fields on")
      .update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void rna_def_geo_foreach_geometry_element_input_item(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "ForeachGeometryElementInputItem");
  srna.label("For Each Geometry Element Item").sdna("NodeForeachGeometryElementInputItem");

  rna_def_node_item_array_socket_item_common(
      srna, "ForeachGeometryElementInputItemsAccessor", true);
}

static void rna_def_geo_foreach_geometry_element_input_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeGeometryForeachGeometryElementInputItems");
  srna.sdna("bNode").label("Input Items").description("Collection of input items");

  rna_def_node_item_array_new_with_socket_and_name(
      srna, "ForeachGeometryElementInputItem", "ForeachGeometryElementInputItemsAccessor");
  rna_def_node_item_array_common_functions(
      srna, "ForeachGeometryElementInputItem", "ForeachGeometryElementInputItemsAccessor");
}

static void rna_def_geo_foreach_geometry_element_main_item(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "ForeachGeometryElementMainItem");
  srna.label("For Each Geometry Element Item").sdna("NodeForeachGeometryElementMainItem");

  rna_def_node_item_array_socket_item_common(
      srna, "ForeachGeometryElementMainItemsAccessor", true);
}

static void rna_def_geo_foreach_geometry_element_main_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeGeometryForeachGeometryElementMainItems");
  srna.sdna("bNode").label("Main Items").description("Collection of main items");

  rna_def_node_item_array_new_with_socket_and_name(
      srna, "ForeachGeometryElementMainItem", "ForeachGeometryElementMainItemsAccessor");
  rna_def_node_item_array_common_functions(
      srna, "ForeachGeometryElementMainItem", "ForeachGeometryElementMainItemsAccessor");
}

static void rna_def_geo_foreach_geometry_element_generation_item(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "ForeachGeometryElementGenerationItem");
  srna.label("For Each Geometry Element Item").sdna("NodeForeachGeometryElementGenerationItem");

  rna_def_node_item_array_socket_item_common(
      srna, "ForeachGeometryElementGenerationItemsAccessor", true);

  srna.add_enum("domain")
      .label("Domain")
      .description("Domain that the field is evaluated on")
      .items(rna_enum_attribute_domain_items)
      .update(NC_NODE | NA_EDITED,
              "rna_Node_ItemArray_item_update<ForeachGeometryElementGenerationItemsAccessor>");
}

static void rna_def_geo_foreach_geometry_element_generation_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna,
                                            "NodeGeometryForeachGeometryElementGenerationItems");
  srna.sdna("bNode").label("Generation Items").description("Collection of generation items");

  rna_def_node_item_array_new_with_socket_and_name(
      srna,
      "ForeachGeometryElementGenerationItem",
      "ForeachGeometryElementGenerationItemsAccessor");
  rna_def_node_item_array_common_functions(srna,
                                           "ForeachGeometryElementGenerationItem",
                                           "ForeachGeometryElementGenerationItemsAccessor");
}

static void def_geo_foreach_geometry_element_output(BlenderRNA *brna, rna::StructBuilder srna)
{
  rna_def_geo_foreach_geometry_element_input_item(brna);
  rna_def_geo_foreach_geometry_element_input_items(brna);

  rna_def_geo_foreach_geometry_element_main_item(brna);
  rna_def_geo_foreach_geometry_element_main_items(brna);

  rna_def_geo_foreach_geometry_element_generation_items(brna);
  rna_def_geo_foreach_geometry_element_generation_item(brna);

  static const EnumPropertyItem iteration_mode_items[] = {
      {0, "ELEMENT", 0, "Element", "Run the zone once for every element of the domain"},
      {1,
       "GROUP",
       0,
       "Group",
       "Run the zone once for every group of elements that share a Group ID. Each iteration "
       "receives its whole group as one geometry, and the iterations run on all threads"},
  };

  srna.add_enum("iteration_mode")
      .sdna("custom1")
      .items(iteration_mode_items)
      .label("Mode")
      .description("What the zone runs once for")
      .update(NC_NODE | NA_EDITED, "rna_Node_socket_update");

  srna.sdna_from("NodeGeometryForeachGeometryElementOutput", "storage");

  srna.add_collection("input_items")
      .sdna("input_items.items", "input_items.items_num")
      .struct_type("ForeachGeometryElementInputItem")
      .srna("NodeGeometryForeachGeometryElementInputItems");

  srna.add_collection("main_items")
      .sdna("main_items.items", "main_items.items_num")
      .struct_type("ForeachGeometryElementMainItem")
      .srna("NodeGeometryForeachGeometryElementMainItems");

  srna.add_collection("generation_items")
      .sdna("generation_items.items", "generation_items.items_num")
      .struct_type("ForeachGeometryElementGenerationItem")
      .srna("NodeGeometryForeachGeometryElementGenerationItems");

  srna.add_int("active_input_index", PROP_UNSIGNED)
      .sdna("input_items.active_index")
      .label("Active Item Index")
      .description("Index of the active item")
      .animatable(false)
      .no_deg_update()
      .update(NC_NODE);

  srna.add_int("active_generation_index", PROP_UNSIGNED)
      .sdna("generation_items.active_index")
      .label("Active Item Index")
      .description("Index of the active item")
      .animatable(false)
      .no_deg_update()
      .update(NC_NODE);

  srna.add_int("active_main_index", PROP_UNSIGNED)
      .sdna("main_items.active_index")
      .label("Active Main Item Index")
      .description("Index of the active item")
      .animatable(false)
      .no_deg_update()
      .update(NC_NODE);

  srna.add_enum("domain")
      .label("Domain")
      .description("Geometry domain that is iterated over")
      .items(rna_enum_attribute_domain_items)
      .update(NC_NODE | NA_EDITED, "rna_Node_update");

  srna.add_int("inspection_index")
      .soft_range(0, INT32_MAX)
      .label("Inspection Index")
      .description(
          "Iteration index that is used by inspection features like the viewer "
          "node or socket inspection")
      .update(NC_NODE, "rna_Node_update");
}

static void rna_def_geo_capture_attribute_item(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeGeometryCaptureAttributeItem");
  srna.label("Capture Attribute Item").sdna("NodeGeometryAttributeCaptureItem");

  rna_def_node_item_array_socket_item_common(srna, "CaptureAttributeItemsAccessor", false);
  srna.add_enum("data_type")
      .items(rna_enum_attribute_type_items)
      .funcs(nullptr, nullptr, "rna_NodeGeometryCaptureAttributeItem_data_type_itemf")
      .label("Data Type")
      .animatable(false)
      .update(NC_NODE | NA_EDITED,
              "rna_Node_ItemArray_item_update<CaptureAttributeItemsAccessor>");
}

static void rna_def_geo_capture_attribute_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeGeometryCaptureAttributeItems");
  srna.label("Items").description("Collection of capture attribute items").sdna("bNode");

  rna_def_node_item_array_new_with_socket_and_name(
      srna, "NodeGeometryCaptureAttributeItem", "CaptureAttributeItemsAccessor");
  rna_def_node_item_array_common_functions(
      srna, "NodeGeometryCaptureAttributeItem", "CaptureAttributeItemsAccessor");
}

static void rna_def_geo_capture_attribute(BlenderRNA *brna, rna::StructBuilder srna)
{
  rna_def_geo_capture_attribute_item(brna);
  rna_def_geo_capture_attribute_items(brna);

  srna.sdna_from("NodeGeometryAttributeCapture", "storage");

  srna.add_collection("capture_items")
      .sdna("capture_items", "capture_items_num")
      .struct_type("NodeGeometryCaptureAttributeItem")
      .label("Items")
      .srna("NodeGeometryCaptureAttributeItems");

  srna.add_int("active_index", PROP_UNSIGNED)
      .sdna("active_index")
      .label("Active Item Index")
      .description("Index of the active item")
      .animatable(false)
      .no_deg_update()
      .update(NC_NODE);

  srna.add_pointer("active_item")
      .struct_type("NodeGeometryCaptureAttributeItem")
      .funcs("rna_Node_ItemArray_active_get<CaptureAttributeItemsAccessor>",
             "rna_Node_ItemArray_active_set<CaptureAttributeItemsAccessor>")
      .editable()
      .no_deg_update()
      .label("Active Item Index")
      .description("Index of the active item")
      .update(NC_NODE);

  srna.add_enum("domain")
      .label("Domain")
      .description("Which domain to store the data in")
      .items(rna_enum_attribute_domain_items)
      .funcs(nullptr, nullptr, "rna_GeometryNodeAttributeDomain_attribute_domain_itemf")
      .update(NC_NODE, "rna_Node_update");
}

static void def_set_closure_default(BlenderRNA * /*brna*/, rna::StructBuilder /*srna*/) {}

static void rna_def_geo_bake_item(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeGeometryBakeItem");
  srna.label("Bake Item");

  rna_def_node_item_array_socket_item_common(srna, "BakeItemsAccessor", true);

  srna.add_enum("attribute_domain")
      .items(rna_enum_attribute_domain_items)
      .funcs(nullptr, nullptr, "rna_GeometryNodeAttributeDomain_attribute_domain_itemf")
      .label("Attribute Domain")
      .description("Domain where the field is captured if it is not already an attribute-field")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_ItemArray_item_update<BakeItemsAccessor>");

  srna.add_bool("is_attribute")
      .sdna("flag", GEO_NODE_BAKE_ITEM_IS_ATTRIBUTE)
      .label("Is Attribute")
      .description("Bake item is an attribute stored on a geometry")
      .update(NC_NODE | NA_EDITED, "rna_Node_ItemArray_item_update<BakeItemsAccessor>");
}

static void rna_def_geo_bake_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeGeometryBakeItems");
  srna.sdna("bNode").label("Items").description("Collection of bake items");

  rna_def_node_item_array_new_with_socket_and_name(
      srna, "NodeGeometryBakeItem", "BakeItemsAccessor");
  rna_def_node_item_array_common_functions(srna, "NodeGeometryBakeItem", "BakeItemsAccessor");
}

static void rna_def_geo_bake(BlenderRNA *brna, rna::StructBuilder srna)
{
  rna_def_geo_bake_item(brna);
  rna_def_geo_bake_items(brna);

  srna.sdna_from("NodeGeometryBake", "storage");

  srna.add_collection("bake_items")
      .sdna("items", "items_num")
      .struct_type("NodeGeometryBakeItem")
      .label("Items")
      .srna("NodeGeometryBakeItems");

  srna.add_int("active_index", PROP_UNSIGNED)
      .sdna("active_index")
      .label("Active Item Index")
      .description("Index of the active item")
      .animatable(false)
      .no_deg_update()
      .update(NC_NODE);

  srna.add_pointer("active_item")
      .struct_type("NodeGeometryBakeItem")
      .funcs("rna_Node_ItemArray_active_get<BakeItemsAccessor>",
             "rna_Node_ItemArray_active_set<BakeItemsAccessor>")
      .editable()
      .no_deg_update()
      .animatable(false)
      .label("Active Item Index")
      .description("Index of the active item")
      .update(NC_NODE);
}

static void rna_def_image_bake_item(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeImageBakeItem")
                                .label("Bake Image Item")
                                .description(
                                    "Named Color image slot written on Bake (name = filename)");

  /* Name only ?? all items are Color. */
  rna_def_node_item_array_socket_item_common(srna, "ImageBakeItemsAccessor", false);
}

static void rna_def_image_bake_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeImageBakeItems")
                                .sdna("bNode")
                                .label("Items")
                                .description("Collection of bake image slots");

  rna_def_node_item_array_new_with_socket_and_name(
      srna, "NodeImageBakeItem", "ImageBakeItemsAccessor");
  rna_def_node_item_array_common_functions(srna, "NodeImageBakeItem", "ImageBakeItemsAccessor");
}

static void rna_def_image_cache_item(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeImageCacheItem")
                                .sdna("NodeGeometryBakeItem")
                                .label("Cache Item")
                                .description("Named socket item cached by the Cache node");

  rna_def_node_item_array_socket_item_common(srna, "ImageCacheItemsAccessor", true);
}

static void rna_def_image_cache_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeImageCacheItems")
                                .sdna("bNode")
                                .label("Items")
                                .description("Collection of cache items");

  rna_def_node_item_array_new_with_socket_and_name(
      srna, "NodeImageCacheItem", "ImageCacheItemsAccessor");
  rna_def_node_item_array_common_functions(srna, "NodeImageCacheItem", "ImageCacheItemsAccessor");
}

static void def_image_cache(BlenderRNA *brna, rna::StructBuilder srna)
{
  static const EnumPropertyItem bake_mode_items[] = {
      {0, "ANIMATION", 0, "Animation", "Bake a frame range"},
      {1, "STILL", 0, "Still", "Bake a single frame"},
  };

  rna_def_image_cache_item(brna);
  rna_def_image_cache_items(brna);

  srna.add_enum("bake_mode")
      .items(bake_mode_items)
      .funcs("rna_ImageCache_bake_mode_get", "rna_ImageCache_bake_mode_set")
      .label("Bake Mode")
      .description("Whether Cache stores a single still frame or an animation frame range")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_update");

  srna.add_bool("use_custom_simulation_frame_range")
      .funcs("rna_ImageCache_use_custom_range_get", "rna_ImageCache_use_custom_range_set")
      .label("Custom Range")
      .description("Override the frame range from the scene")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_update");

  srna.add_int("frame_start", PROP_TIME)
      .funcs("rna_ImageCache_frame_start_get", "rna_ImageCache_frame_start_set")
      .range(-1048574, 1048574)
      .label("Start Frame")
      .description("Frame where the baking starts")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_update");

  srna.add_int("frame_end", PROP_TIME)
      .funcs("rna_ImageCache_frame_end_get", "rna_ImageCache_frame_end_set")
      .range(-1048574, 1048574)
      .label("End Frame")
      .description("Frame where the baking ends")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_update");

  srna.sdna_from("NodeGeometryBake", "storage");

  srna.add_collection("bake_items")
      .sdna("items", "items_num")
      .struct_type("NodeImageCacheItem")
      .label("Items")
      .description("Sockets cached by this node")
      .srna("NodeImageCacheItems");

  srna.add_int("active_index", PROP_UNSIGNED)
      .sdna("active_index")
      .label("Active Item Index")
      .description("Index of the active item")
      .animatable(false)
      .no_deg_update()
      .update(NC_NODE);

  srna.add_pointer("active_item")
      .struct_type("NodeImageCacheItem")
      .funcs("rna_Node_ItemArray_active_get<ImageCacheItemsAccessor>",
             "rna_Node_ItemArray_active_set<ImageCacheItemsAccessor>")
      .editable()
      .no_deg_update()
      .animatable(false)
      .label("Active Item")
      .description("Active cache item")
      .update(NC_NODE);
}

static void def_image_import_points(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  /* Switchable among COP-Import Point* locked Geometry groups only (search filter via poll). */
  srna.add_pointer("node_tree")
      .sdna("id")
      .struct_type("NodeTree")
      .editable()
      .funcs(nullptr,
             "rna_ImageImportPoints_node_tree_set",
             nullptr,
             "rna_ImageImportPoints_node_tree_poll")
      .label("Node Group")
      .description(
          "COP Import Points Geometry group (name COP-Import Point[.N]). Search lists only those "
          "groups. Group Output: Points, Rotation, Size, ID. Position/Size use unit square [0,1]")
      .update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_image_import_geo(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.add_pointer("node_tree")
      .sdna("id")
      .struct_type("NodeTree")
      .editable()
      .overridable_library()
      .funcs(nullptr,
             "rna_ImageImportGeo_node_tree_set",
             nullptr,
             "rna_ImageImportGeo_node_tree_poll")
      .label("Node Group")
      .description("Geometry Node Group datablock evaluated by Import Geometry")
      .update(NC_NODE | NA_EDITED, "rna_NodeGroup_update");
}

static void def_image_bake_image(BlenderRNA *brna, rna::StructBuilder srna)
{
  static const EnumPropertyItem format_items[] = {
      {0, "PNG", 0, "PNG", "Portable Network Graphics"},
      {1, "JPEG", 0, "JPEG", "JPEG (.jpg, lossy 8-bit)"},
      {2, "OPEN_EXR", 0, "OpenEXR", "OpenEXR (float)"},
      {3, "TIFF", 0, "TIFF", "Tagged Image File Format (.tif)"},
      {4, "BMP", 0, "BMP", "Bitmap"},
      {5, "TARGA", 0, "Targa", "Truevision Targa (.tga)"},
      {6, "WEBP", 0, "WebP", "WebP (.webp)"},
      {7, "HDR", 0, "Radiance HDR", "Radiance HDR (float)"},
  };

  rna_def_image_bake_item(brna);
  rna_def_image_bake_items(brna);

  srna.sdna_from("NodeImageBakeImage", "storage");

  srna.add_enum("format")
      .sdna("format")
      .items(format_items)
      .label("Format")
      .description("Image file format written on Bake")
      .update(NC_NODE | NA_EDITED, "rna_Node_update");

  srna.add_enum("color_space")
      .items(rna_enum_color_space_convert_default_items)
      .funcs("rna_ImageBakeImage_color_space_get",
             "rna_ImageBakeImage_color_space_set",
             "rna_ImageBakeImage_color_space_itemf")
      .label("Color Space")
      .description(
          "Color space of the written file. Auto picks scene linear for EXR/HDR "
          "and the default byte space for other formats")
      .update(NC_NODE | NA_EDITED, "rna_Node_update");

  srna.add_collection("bake_items")
      .sdna("items", "items_num")
      .struct_type("NodeImageBakeItem")
      .label("Items")
      .description(
          "Color image slots to bake (item name = filename; use Prefix for a common prefix)")
      .srna("NodeImageBakeItems");

  srna.add_int("active_item_index", PROP_UNSIGNED)
      .sdna("active_index")
      .label("Active Item Index")
      .description("Index of the active bake item")
      .animatable(false)
      .no_deg_update()
      .update(NC_NODE | NA_EDITED);
}

static void rna_def_rasterize_points_item(BlenderRNA *brna)
{
  static const EnumPropertyItem type_items[] = {
      {GEO_NODE_RASTERIZE_POINTS_ITEM_TYPE_SCALAR,
       "SCALAR",
       0,
       "Scalar",
       "Rasterize a scalar attribute"},
      {GEO_NODE_RASTERIZE_POINTS_ITEM_TYPE_VECTOR,
       "VECTOR",
       0,
       "Vector",
       "Rasterize a vector attribute"},
  };

  rna::StructBuilder srna = rna::add_struct(brna, "NodeGeometryRasterizePointsItem");
  srna.label("Rasterize Points Item").sdna("NodeGeometryRasterizePointsItem");

  srna.add_string("name")
      .funcs(nullptr, nullptr, "rna_Node_ItemArray_item_name_set<RasterizePointsItemsAccessor>")
      .label("Name")
      .name_property()
      .update(NC_NODE | NA_EDITED, "rna_Node_ItemArray_item_update<RasterizePointsItemsAccessor>");

  srna.add_enum("type")
      .items(type_items)
      .label("Type")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_ItemArray_item_update<RasterizePointsItemsAccessor>");
}

static void rna_def_geo_rasterize_points_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeGeometryRasterizePointsItems");
  srna.sdna("bNode").label("Items").description("Collection of grid items");

  rna::FunctionBuilder func = srna.add_function("new", "rna_NodeGeometryRasterizePointsItems_new");
  func.description("Add an a new point attribute item").use_self_id().use_main();
  func.add_string("name").label("Name").maxlength(MAX_NAME).required();
  /* return value */
  func.add_pointer("item")
      .struct_type("NodeGeometryRasterizePointsItem")
      .label("Item")
      .description("New item")
      .never_null()
      .function_return();

  rna_def_node_item_array_common_functions(
      srna, "NodeGeometryRasterizePointsItem", "RasterizePointsItemsAccessor");
}

static void def_geo_rasterize_points(BlenderRNA *brna, rna::StructBuilder srna)
{
  rna_def_rasterize_points_item(brna);
  rna_def_geo_rasterize_points_items(brna);

  srna.sdna_from("NodeGeometryRasterizePoints", "storage");

  srna.add_collection("rasterize_items")
      .sdna("items", "items_num")
      .struct_type("NodeGeometryRasterizePointsItem")
      .label("Items")
      .srna("NodeGeometryRasterizePointsItems");

  srna.add_int("active_index", PROP_UNSIGNED)
      .sdna("active_index")
      .label("Active Item Index")
      .description("Index of the active item")
      .animatable(false)
      .no_deg_update()
      .update(NC_NODE);

  srna.add_pointer("active_item")
      .struct_type("NodeGeometryRasterizePointsItem")
      .funcs("rna_Node_ItemArray_active_get<RasterizePointsItemsAccessor>",
             "rna_Node_ItemArray_active_set<RasterizePointsItemsAccessor>")
      .editable()
      .no_deg_update()
      .label("Active Item Index")
      .description("Index of the active item")
      .update(NC_NODE);
}

static void rna_def_expression_input_item(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeExpressionInputItem")
                                .label("Expression Input Item")
                                .sdna("NodeExpressionInputItem");

  rna_def_node_item_array_socket_item_common(srna, "ExpressionInputItemsAccessor", true);
}

static void rna_def_expression_input_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeExpressionInputItems")
                                .sdna("bNode")
                                .label("Input Items")
                                .description("Collection of input items");

  rna_def_node_item_array_new_with_socket_and_name(
      srna, "NodeExpressionInputItem", "ExpressionInputItemsAccessor");
  rna_def_node_item_array_common_functions(
      srna, "NodeExpressionInputItem", "ExpressionInputItemsAccessor");
}

static void rna_def_expression_item(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeExpressionItem")
                                .label("Expression Output Item")
                                .sdna("NodeExpressionItem");

  rna_def_node_item_array_socket_item_common(srna, "ExpressionItemsAccessor", true);
}

static void rna_def_expression_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeExpressionItems")
                                .sdna("bNode")
                                .label("Expression Items")
                                .description("Collection of expression items");

  rna_def_node_item_array_new_with_socket_and_name(
      srna, "NodeExpressionItem", "ExpressionItemsAccessor");
  rna_def_node_item_array_common_functions(srna, "NodeExpressionItem", "ExpressionItemsAccessor");
}

void def_expression(BlenderRNA *brna, rna::StructBuilder srna)
{
  rna_def_expression_input_item(brna);
  rna_def_expression_input_items(brna);

  rna_def_expression_item(brna);
  rna_def_expression_items(brna);

  srna.sdna_from("NodeExpression", "storage");

  srna.add_collection("input_items")
      .sdna("input_items.items", "input_items.items_num")
      .struct_type("NodeExpressionInputItem")
      .srna("NodeExpressionInputItems");

  srna.add_collection("expression_items")
      .sdna("expression_items.items", "expression_items.items_num")
      .struct_type("NodeExpressionItem")
      .srna("NodeExpressionItems");

  srna.add_int("active_input_index", PROP_UNSIGNED)
      .sdna("input_items.active_index")
      .label("Active Input Index")
      .description("Index of the active input item")
      .animatable(false)
      .no_deg_update()
      .update(NC_NODE);

  srna.add_int("active_expression_index", PROP_UNSIGNED)
      .sdna("expression_items.active_index")
      .label("Active Expression Index")
      .description("Index of the active expression item")
      .animatable(false)
      .no_deg_update()
      .update(NC_NODE);
}

static void rna_def_index_switch_item(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "IndexSwitchItem");
  srna.label("Index Switch Item").sdna("IndexSwitchItem");

  srna.add_int("identifier")
      .soft_range(0, INT32_MAX)
      .label("Identifier")
      .description("Consistent identifier used for the item")
      .editable(false)
      .update(NC_NODE, "rna_Node_update");
}

static void rna_def_geo_index_switch_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeIndexSwitchItems");
  srna.sdna("bNode").label("Items").description("Collection of index_switch items");

  rna::FunctionBuilder func = srna.add_function("new", "rna_NodeIndexSwitchItems_new");
  func.description("Add an item at the end").use_self_id().use_main();
  /* Return value. */
  func.add_pointer("item")
      .struct_type("IndexSwitchItem")
      .label("Item")
      .description("New item")
      .never_null()
      .function_return();

  rna_def_node_item_array_common_functions(srna, "IndexSwitchItem", "IndexSwitchItemsAccessor");
}

static void def_geo_index_switch(BlenderRNA *brna, rna::StructBuilder srna)
{
  rna_def_index_switch_item(brna);
  rna_def_geo_index_switch_items(brna);

  srna.sdna_from("NodeIndexSwitch", "storage");

  srna.add_collection("index_switch_items")
      .sdna("items", "items_num")
      .struct_type("IndexSwitchItem")
      .label("Items")
      .srna("NodeIndexSwitchItems");
}

static void rna_def_combine_list_item(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "CombineListItem");
  srna.label("Combine List Item").sdna("CombineListItem");

  srna.add_int("identifier")
      .soft_range(0, INT32_MAX)
      .label("Identifier")
      .description("Consistent identifier used for the item")
      .editable(false)
      .update(NC_NODE, "rna_Node_update");
}

static void rna_def_geo_combine_list_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeCombineListItems");
  srna.sdna("bNode").label("Items").description("Collection of combine list items");

  rna::FunctionBuilder func = srna.add_function("new", "rna_NodeCombineListItems_new");
  func.description("Add an item at the end").use_self_id().use_main();

  func.add_pointer("item")
      .struct_type("CombineListItem")
      .label("Item")
      .description("New item")
      .function_return();

  rna_def_node_item_array_common_functions(srna, "CombineListItem", "CombineListItemsAccessor");
}

static void def_geo_combine_list(BlenderRNA *brna, rna::StructBuilder srna)
{
  rna_def_combine_list_item(brna);
  rna_def_geo_combine_list_items(brna);

  srna.sdna_from("NodeCombineList", "storage");

  srna.add_collection("combine_list_items")
      .sdna("items", "items_num")
      .struct_type("CombineListItem")
      .label("Items")
      .srna("NodeCombineListItems");
}

static void rna_def_geo_field_to_grid_item(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "GeometryNodeFieldToGridItem");
  srna.label("Field to Grid Item").sdna("GeometryNodeFieldToGridItem");

  rna_def_node_item_array_socket_item_common(srna, "FieldToGridItemsAccessor", false);
  srna.add_enum("data_type")
      .items(rna_enum_node_socket_data_type_items)
      .funcs(nullptr, nullptr, "rna_NodeFieldToGridItem_data_type_itemf")
      .label("Data Type")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_ItemArray_item_update<FieldToGridItemsAccessor>");

  srna.add_int("identifier").editable(false);
}

static void rna_def_geo_field_to_grid_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "GeometryNodeFieldToGridItems");
  srna.label("Items").description("Collection of field to grid items").sdna("bNode");

  rna_def_node_item_array_new_with_socket_and_name(
      srna, "GeometryNodeFieldToGridItem", "FieldToGridItemsAccessor");
  rna_def_node_item_array_common_functions(
      srna, "GeometryNodeFieldToGridItem", "FieldToGridItemsAccessor");
}

static void rna_def_geo_closure_to_list_item(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "GeometryNodeClosureToListItem");
  srna.label("Closure to List Item").sdna("GeometryNodeClosureToListItem");

  rna_def_node_item_array_socket_item_common(srna, "ClosureToListItemsAccessor", true);

  srna.add_enum("structure_type")
      .items(rna_enum_node_socket_structure_type_items)
      .funcs(nullptr, nullptr, "rna_GeometryNodeClosureToListItem_structure_type_itemf");

  srna.add_int("identifier").editable(false);
}

static void rna_def_geo_closure_to_list_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "GeometryNodeClosureToListItems");
  srna.label("Items").description("Collection of closure to list items").sdna("bNode");

  rna_def_node_item_array_new_with_socket_and_name(
      srna, "GeometryNodeClosureToListItem", "ClosureToListItemsAccessor");
  rna_def_node_item_array_common_functions(
      srna, "GeometryNodeClosureToListItem", "ClosureToListItemsAccessor");
}

static void def_geo_closure_to_list(BlenderRNA *brna, rna::StructBuilder srna)
{
  rna_def_geo_closure_to_list_item(brna);
  rna_def_geo_closure_to_list_items(brna);

  srna.sdna_from("GeometryNodeClosureToList", "storage");

  srna.add_collection("list_items")
      .sdna("items", "items_num")
      .struct_type("GeometryNodeClosureToListItem")
      .label("Items")
      .srna("GeometryNodeClosureToListItems");

  srna.add_int("active_index", PROP_UNSIGNED)
      .sdna("active_index")
      .label("Active Item Index")
      .description("Index of the active item")
      .animatable(false)
      .no_deg_update()
      .update(NC_NODE);

  srna.add_pointer("active_item")
      .struct_type("GeometryNodeClosureToListItem")
      .funcs("rna_Node_ItemArray_active_get<ClosureToListItemsAccessor>",
             "rna_Node_ItemArray_active_set<ClosureToListItemsAccessor>")
      .editable()
      .no_deg_update()
      .label("Active Item Index")
      .description("Index of the active item")
      .update(NC_NODE);
}

static void def_geo_field_to_grid(BlenderRNA *brna, rna::StructBuilder srna)
{
  rna_def_geo_field_to_grid_item(brna);
  rna_def_geo_field_to_grid_items(brna);

  srna.sdna_from("GeometryNodeFieldToGrid", "storage");

  srna.add_collection("grid_items")
      .sdna("items", "items_num")
      .struct_type("GeometryNodeFieldToGridItem")
      .label("Items")
      .srna("GeometryNodeFieldToGridItems");

  srna.add_int("active_index", PROP_UNSIGNED)
      .sdna("active_index")
      .label("Active Item Index")
      .description("Index of the active item")
      .animatable(false)
      .no_deg_update()
      .update(NC_NODE);

  srna.add_pointer("active_item")
      .struct_type("GeometryNodeFieldToGridItem")
      .funcs("rna_Node_ItemArray_active_get<FieldToGridItemsAccessor>",
             "rna_Node_ItemArray_active_set<FieldToGridItemsAccessor>")
      .editable()
      .no_deg_update()
      .label("Active Item Index")
      .description("Index of the active item")
      .update(NC_NODE);

  srna.add_enum("data_type")
      .items(rna_enum_node_socket_data_type_items)
      .funcs(nullptr, nullptr, "rna_NodeFieldToGridItem_data_type_itemf")
      .label("Data Type")
      .description("Data type for topology grid")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_socket_update");
}

static void rna_def_geo_field_to_list_item(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "GeometryNodeFieldToListItem");
  srna.label("Field to List Item").sdna("GeometryNodeFieldToListItem");

  rna_def_node_item_array_socket_item_common(srna, "FieldToListItemsAccessor", true);

  srna.add_int("identifier").editable(false);
}

static void rna_def_geo_field_to_list_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "GeometryNodeFieldToListItems");
  srna.label("Items").description("Collection of field to list items").sdna("bNode");

  rna_def_node_item_array_new_with_socket_and_name(
      srna, "GeometryNodeFieldToListItem", "FieldToListItemsAccessor");
  rna_def_node_item_array_common_functions(
      srna, "GeometryNodeFieldToListItem", "FieldToListItemsAccessor");
}

static void def_geo_field_to_list(BlenderRNA *brna, rna::StructBuilder srna)
{
  rna_def_geo_field_to_list_item(brna);
  rna_def_geo_field_to_list_items(brna);

  srna.sdna_from("GeometryNodeFieldToList", "storage");

  srna.add_collection("list_items")
      .sdna("items", "items_num")
      .struct_type("GeometryNodeFieldToListItem")
      .label("Items")
      .srna("GeometryNodeFieldToListItems");

  srna.add_int("active_index", PROP_UNSIGNED)
      .sdna("active_index")
      .label("Active Item Index")
      .description("Index of the active item")
      .animatable(false)
      .no_deg_update()
      .update(NC_NODE);

  srna.add_pointer("active_item")
      .struct_type("GeometryNodeFieldToListItem")
      .funcs("rna_Node_ItemArray_active_get<FieldToListItemsAccessor>",
             "rna_Node_ItemArray_active_set<FieldToListItemsAccessor>")
      .editable()
      .no_deg_update()
      .label("Active Item Index")
      .description("Index of the active item")
      .update(NC_NODE);
}

static void def_geo_curve_handle_type_selection(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.sdna_from("NodeGeometryCurveSelectHandles", "storage");

  srna.add_enum("handle_type")
      .sdna("handle_type")
      .label("Handle Type")
      .items(rna_node_geometry_curve_handle_type_items)
      .default_value(GEO_NODE_CURVE_HANDLE_AUTO)
      .update(NC_NODE | NA_EDITED, "rna_Node_socket_update");

  srna.add_enum_flag("mode")
      .items(rna_enum_node_geometry_curve_handle_side_items)
      .default_value(GEO_NODE_CURVE_HANDLE_LEFT | GEO_NODE_CURVE_HANDLE_RIGHT)
      .label("Mode")
      .description("Whether to check the type of left and right handles")
      .update(NC_NODE | NA_EDITED, "rna_Node_socket_update");
}

static void def_geo_sample_index(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.sdna_from("NodeGeometrySampleIndex", "storage");

  srna.add_enum("data_type")
      .items(rna_enum_attribute_type_items)
      .funcs(nullptr, nullptr, "rna_GeometryNodeAttributeType_type_with_socket_itemf")
      .default_value(CD_PROP_FLOAT)
      .label("Data Type")
      .animatable(false)
      .update(NC_NODE | NA_EDITED, "rna_Node_socket_update");

  srna.add_enum("domain")
      .items(rna_enum_attribute_domain_items)
      .funcs(nullptr, nullptr, "rna_GeometryNodeAttributeDomain_attribute_domain_itemf")
      .default_value(int(bke::AttrDomain::Point))
      .label("Domain")
      .update(NC_NODE | NA_EDITED, "rna_Node_update");

  srna.add_bool("clamp")
      .label("Clamp")
      .description(
          "Clamp the indices to the size of the attribute domain instead of "
          "outputting a default value for invalid indices")
      .update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_geo_input_material(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.add_pointer("material")
      .sdna("id")
      .struct_type("Material")
      .editable()
      .id_refcount()
      .overridable_library()
      .label("Material")
      .update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_geo_input_collection(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.add_pointer("collection")
      .sdna("id")
      .struct_type("Collection")
      .editable()
      .id_refcount()
      .overridable_library()
      .label("Collection")
      .update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_geo_input_font(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.add_pointer("font")
      .sdna("id")
      .struct_type("VectorFont")
      .editable()
      .id_refcount()
      .overridable_library()
      .label("Font")
      .update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_geo_input_normal(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.add_bool("legacy_corner_normals")
      .sdna("custom1", 1)
      .label("Flat Corner Normals")
      .description(
          "Always use face normals for the face corner domain, matching old behavior of the node")
      .update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_geo_input_object(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.add_pointer("object")
      .sdna("id")
      .struct_type("Object")
      .editable()
      .id_refcount()
      .overridable_library()
      .label("Object")
      .update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_geo_input_sound(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.add_pointer("sound")
      .sdna("id")
      .struct_type("Sound")
      .editable()
      .id_refcount()
      .overridable_library()
      .label("Sound")
      .update(NC_NODE | NA_EDITED, "rna_Node_update");
}

static void def_geo_image(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.add_pointer("image")
      .sdna("id")
      .struct_type("Image")
      .editable()
      .id_refcount()
      .label("Image")
      .update(NC_NODE | NA_EDITED, "rna_Node_update")
      .funcs(nullptr, nullptr, nullptr, "rna_Image_no_renderresult_or_viewer_poll");
}

static void def_geo_modal_event(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.sdna_from("GeometryNodeModalEvent", "storage");

  srna.add_string("event_name")
      .sdna("name")
      .label("Name")
      .description("Name of the event that the node tool reacts to while it keeps running")
      .update(NC_NODE | NA_EDITED, "rna_Node_update");

  srna.add_string("description")
      .label("Description")
      .description("Explanation of what the node tool does when the event is processed")
      .update(NC_NODE | NA_EDITED, "rna_Node_update");
}

void rna_def_geometry_node_modal_keymap_item(BlenderRNA *brna)
{
  rna::StructBuilder srna =
      rna::add_struct(brna, "GeometryNodeModalKeymapItem")
          .sdna("GeometryNodeModalKeymapItem")
          .label("Modal Keymap Item")
          .description(
              "Default key binding for one of the events that a node tool reacts to");

  srna.add_string("event_name")
      .sdna("event_name")
      .label("Name")
      .description("Name of the event, matching the name of a Modal Event node")
      .update(NC_NODE | NA_EDITED, "rna_GeometryNodeModalKeymapItem_update");

  srna.add_enum("map_type")
      .items(rna_enum_keymap_item_map_type_items)
      .funcs("rna_GeometryNodeModalKeymapItem_map_type_get",
             "rna_GeometryNodeModalKeymapItem_map_type_set")
      .label("Map Type")
      .description("Type of event mapping")
      .update(NC_NODE | NA_EDITED, "rna_GeometryNodeModalKeymapItem_update");

  srna.add_enum("type")
      .sdna("type")
      .items(rna_enum_event_type_items)
      .translation_context(BLT_I18NCONTEXT_UI_EVENTS)
      .label("Type")
      .description("Type of event that triggers this item by default")
      .update(NC_NODE | NA_EDITED, "rna_GeometryNodeModalKeymapItem_update");

  srna.add_enum("value")
      .sdna("val")
      .items(rna_enum_event_value_items)
      .translation_context(BLT_I18NCONTEXT_UI_EVENTS)
      .label("Value")
      .update(NC_NODE | NA_EDITED, "rna_GeometryNodeModalKeymapItem_update");

  srna.add_enum("key_modifier")
      .sdna("keymodifier")
      .items(rna_enum_event_type_items)
      .translation_context(BLT_I18NCONTEXT_UI_EVENTS)
      .label("Key Modifier")
      .description("Regular key pressed as a modifier")
      .update(NC_NODE | NA_EDITED, "rna_GeometryNodeModalKeymapItem_update");

  srna.add_bool("repeat")
      .sdna("repeat", 1)
      .label("Repeat")
      .description("Run the tool again for every key-repeat event while the key is held")
      .update(NC_NODE | NA_EDITED, "rna_GeometryNodeModalKeymapItem_update");

  struct {
    const char *identifier;
    const char *dna_name;
    const char *ui_name;
  } modifiers[] = {
      {"shift", "shift", "Shift"},
      {"ctrl", "ctrl", "Ctrl"},
      {"alt", "alt", "Alt"},
      {"oskey", "oskey", "OS Key"},
      {"hyper", "hyper", "Hyper"},
  };
  for (const auto &modifier : modifiers) {
    srna.add_bool(modifier.identifier)
        .sdna(modifier.dna_name, KM_MOD_HELD)
        .label(modifier.ui_name)
        .update(NC_NODE | NA_EDITED, "rna_GeometryNodeModalKeymapItem_update");
  }
}

static void rna_def_geo_menu_switch_item(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeEnumItem");
  srna.label("Enum Item");

  srna.add_string("name")
      .funcs(nullptr, nullptr, "rna_Node_ItemArray_item_name_set<MenuSwitchItemsAccessor>")
      .label("Name")
      .name_property()
      .update(NC_NODE | NA_EDITED, "rna_Node_ItemArray_item_update<MenuSwitchItemsAccessor>");

  srna.add_string("description")
      .sdna("description")
      .label("Description")
      .update(NC_NODE | NA_EDITED, "rna_Node_ItemArray_item_update<MenuSwitchItemsAccessor>");
}

static void rna_def_geo_menu_switch_items(BlenderRNA *brna)
{
  rna::StructBuilder srna = rna::add_struct(brna, "NodeMenuSwitchItems");
  srna.sdna("bNode")
      .label("Enum Definition Items")
      .description("Collection of items that make up an enum");

  rna::FunctionBuilder func = srna.add_function("new", "rna_NodeMenuSwitchItems_new");
  func.description("Add an a new enum item").use_self_id().use_main();
  func.add_string("name").label("Name").maxlength(MAX_NAME).required();
  /* return value */
  func.add_pointer("item")
      .struct_type("NodeEnumItem")
      .label("Item")
      .description("New item")
      .never_null()
      .function_return();

  rna_def_node_item_array_common_functions(srna, "NodeEnumItem", "MenuSwitchItemsAccessor");
}

static void def_geo_menu_switch(BlenderRNA *brna, rna::StructBuilder srna)
{
  rna_def_geo_menu_switch_item(brna);
  rna_def_geo_menu_switch_items(brna);

  srna.sdna_from("NodeMenuSwitch", "storage");

  srna.add_collection("enum_items")
      .sdna("enum_definition.items_array", "enum_definition.items_num")
      .struct_type("NodeEnumItem")
      .label("Items")
      .srna("NodeMenuSwitchItems");

  srna.add_int("active_index", PROP_UNSIGNED)
      .sdna("enum_definition.active_index")
      .label("Active Item Index")
      .description("Index of the active item")
      .animatable(false)
      .update(NC_NODE);

  srna.add_pointer("active_item")
      .struct_type("NodeEnumItem")
      .funcs("rna_Node_ItemArray_active_get<MenuSwitchItemsAccessor>",
             "rna_Node_ItemArray_active_set<MenuSwitchItemsAccessor>")
      .editable()
      .label("Active Item")
      .description("Active item")
      .update(NC_NODE);

  /* This exists only for backward compatibility. */
  srna.add_pointer("enum_definition")
      .struct_type("Node")
      .funcs("rna_NodeMenuSwitch_enum_definition_get")
      .override_no_comparison()
      .label("Enum Definition (deprecated)")
      .description(
          "The enum definition can now be accessed directly on the node. This "
          "exists for backward compatibility.");
}

static void def_geo_rig_items(BlenderRNA * /*brna*/, rna::StructBuilder srna)
{
  srna.sdna_from("NodeCombineBundle", "storage");

  srna.add_collection("rig_items")
      .sdna("items", "items_num")
      .struct_type("NodeCombineBundleItem")
      .srna("NodeCombineBundleItems")
      .label("Rig Items")
      .description("Editable groups of related rig control sockets");

  srna.add_int("rig_active_index", PROP_UNSIGNED)
      .sdna("active_index")
      .label("Active Item Index")
      .description("Index of the active rig item")
      .animatable(false)
      .no_deg_update()
      .update(NC_NODE);
}

void RNA_def_nodes_geometry(BlenderRNA *brna)
{
  const auto define = [&](const char *base_name,
                          const char *struct_name,
                          void (*func)(BlenderRNA *, rna::StructBuilder) = nullptr) {
    StructRNA *srna = define_specific_node(brna, struct_name, base_name);
    if (func) {
      func(brna, srna);
    }
  };

  /* clang-format off */

  define("GeometryNode", "GeometryNodeAccumulateField");
  define("GeometryNode", "GeometryNodeAttributeDomainSize");
  define("GeometryNode", "GeometryNodeAttributeStatistic");
  define("GeometryNode", "GeometryNodeAttributeTransfer");
  define("GeometryNode", "GeometryNodeBake", rna_def_geo_bake);
  define("GeometryNode", "GeometryNodeBlurAttribute");
  define("GeometryNode", "GeometryNodeBoneInfo");
  define("GeometryNode", "GeometryNodeInputBoneLength");
  define("GeometryNode", "GeometryNodeSetBoneLength");
  define("GeometryNode", "GeometryNodeInputBoneName");
  define("GeometryNode", "GeometryNodeInputBoneRestTransform");
  define("GeometryNode", "GeometryNodeInputBoneWorldTransform");
  define("GeometryNode", "GeometryNodeInputBoneLocalTransform");
  define("GeometryNode", "GeometryNodeInputBoneParentIndex");
  define("GeometryNode", "GeometryNodeFindBone");
  define("GeometryNode", "GeometryNodeCreateBone");
  define("GeometryNode", "GeometryNodeCurveToArmature");
  define("GeometryNode", "GeometryNodeEdgeToArmature");
  define("GeometryNode", "GeometryNodeSetBoneName");
  define("GeometryNode", "GeometryNodeSetBoneParent");
  define("GeometryNode", "GeometryNodeSetBoneTransform");
  define("GeometryNode", "GeometryNodeSetBoneShape");
  define("GeometryNode", "GeometryNodeResetArmaturePose");
  define("GeometryNode", "GeometryNodeBoneConstraintCopyLocation");
  define("GeometryNode", "GeometryNodeBoneConstraintCopyRotation");
  define("GeometryNode", "GeometryNodeBoneConstraintCopyScale");
  define("GeometryNode", "GeometryNodeBoneConstraintCopyTransforms");
  define("GeometryNode", "GeometryNodeBoneConstraintLimitLocation");
  define("GeometryNode", "GeometryNodeBoneConstraintLimitRotation");
  define("GeometryNode", "GeometryNodeBoneConstraintLimitScale");
  define("GeometryNode", "GeometryNodeBoneConstraintLimitDistance");
  define("GeometryNode", "GeometryNodeBoneConstraintMaintainVolume");
  define("GeometryNode", "GeometryNodeBoneConstraintTransformation");
  define("GeometryNode", "GeometryNodeBoneConstraintDampedTrack");
  define("GeometryNode", "GeometryNodeBoneConstraintLockedTrack");
  define("GeometryNode", "GeometryNodeBoneConstraintTrackTo");
  define("GeometryNode", "GeometryNodeBoneConstraintStretchTo");
  define("GeometryNode", "GeometryNodeBoneConstraintClampTo");
  define("GeometryNode", "GeometryNodeBoneConstraintInverseKinematics");
  define("GeometryNode", "GeometryNodeBoneConstraintSplineIK");
  define("GeometryNode", "GeometryNodeBoneConstraintChildOf");
  define("GeometryNode", "GeometryNodeBoneConstraintFloor");
  define("GeometryNode", "GeometryNodeBoneConstraintFollowPath");
  define("GeometryNode", "GeometryNodeBoneConstraintPivot");
  define("GeometryNode", "GeometryNodeBoneConstraintShrinkwrap");
  define("GeometryNode", "GeometryNodeBoneAnalyticalIK");
  define("GeometryNode", "GeometryNodeBoneFullBodyIK", def_geo_rig_items);
  define("GeometryNode", "GeometryNodeBoneRibbon");
  define("GeometryNode", "GeometryNodeRetargetArmature", def_geo_rig_items);
  define("GeometryNode", "GeometryNodeFootGrounding", def_geo_rig_items);
  define("GeometryNode", "GeometryNodeSpringBone");
  define("GeometryNode", "GeometryNodeBoneChainPBD");
  define("GeometryNode", "GeometryNodeDeltaMush");
  define("GeometryNode", "GeometryNodeRBFPoseDriver", def_geo_rig_items);
  define("GeometryNode", "GeometryNodeBoneCapture");
  define("GeometryNode", "GeometryNodeBoneCaptureCorrect");
  define("GeometryNode", "GeometryNodeBoneCaptureMirror");
  define("GeometryNode", "GeometryNodeBoneDeform");
  define("GeometryNode", "GeometryNodeOrientBones");
  define("GeometryNode", "GeometryNodeMirrorArmature");
  define("GeometryNode", "GeometryNodeRigDoctor");
  define("GeometryNode", "GeometryNodeReverseFoot");
  define("GeometryNode", "GeometryNodeStabilizeJoint");
  define("GeometryNode", "GeometryNodeSmoothBoneMotion");
  define("GeometryNode", "GeometryNodeBoneRagdollSolver");
  define("GeometryNode", "GeometryNodeDemBones");
  define("GeometryNode", "GeometryNodeMotionClipCreate");
  define("GeometryNode", "GeometryNodeMotionClipPack");
  define("GeometryNode", "GeometryNodeMotionClipRetime");
  define("GeometryNode", "GeometryNodeMotionClipEvaluate");
  define("GeometryNode", "GeometryNodeMotionClipBlend");
  define("GeometryNode", "GeometryNodeMotionClipExtractLocomotion");
  define("GeometryNode", "GeometryNodeMotionClipExtract");
  define("GeometryNode", "GeometryNodeMotionClipUpdate");
  define("GeometryNode", "GeometryNodeBoundBox");
  define("GeometryNode", "GeometryNodeCameraInfo");
  define("GeometryNode", "GeometryNodeCaptureAttribute", rna_def_geo_capture_attribute);
  define("GeometryNode", "GeometryNodeClosureToList", def_geo_closure_to_list);
  define("GeometryNode", "GeometryNodeClusterByConnected");
  define("GeometryNode", "GeometryNodeClusterByDistance");
  define("GeometryNode", "GeometryNodeCollectionChildren");
  define("GeometryNode", "GeometryNodeCollectionInfo");
  define("GeometryNode", "GeometryNodeCgalAdvancingFront");
  define("GeometryNode", "GeometryNodeCgalAlphaShape");
  define("GeometryNode", "GeometryNodeCgalAlphaWrap");
  define("GeometryNode", "GeometryNodeCgalCorefine");
  define("GeometryNode", "GeometryNodeCgalDelaunay3D");
  define("GeometryNode", "GeometryNodeCgalFair");
  define("GeometryNode", "GeometryNodeCgalMeshBoolean");
  define("GeometryNode", "GeometryNodeCgalMinSphere");
  define("GeometryNode", "GeometryNodeCgalOptimalBBox");
  define("GeometryNode", "GeometryNodeCgalRepair");
  define("GeometryNode", "GeometryNodeCgalSmoothShape");
  define("GeometryNode", "GeometryNodeCgalOrientOutward");
  define("GeometryNode", "GeometryNodeCgalRepairSelfIntersect");
  define("GeometryNode", "GeometryNodeCgalSplitLongEdges");
  define("GeometryNode", "GeometryNodeCgalDoesSelfIntersect");
  define("GeometryNode", "GeometryNodeCgalMeshVolume");
  define("GeometryNode", "GeometryNodeCgalEstimateNormals");
  define("GeometryNode", "GeometryNodeCgalPoisson");
  define("GeometryNode", "GeometryNodeCgalSideOfMesh");
  define("GeometryNode", "GeometryNodeCgalSkeleton");
  define("GeometryNode", "GeometryNodeCgalSegmentation");
  define("GeometryNode", "GeometryNodeCgalMinEllipsoid");
  define("GeometryNode", "GeometryNodeCgalIsClosed");
  define("GeometryNode", "GeometryNodeCgalCentroid");
  define("GeometryNode", "GeometryNodeCgalAutorefine");
  define("GeometryNode", "GeometryNodeCgalRemoveDegenerate");
  define("GeometryNode", "GeometryNodeCgalCurvature");
  define("GeometryNode", "GeometryNodeCgalScaleSpace");
  define("GeometryNode", "GeometryNodeCgalPrincipalCurvature");
  define("GeometryNode", "GeometryNodeCgalShapeDiameter");
  define("GeometryNode", "GeometryNodeCgalMarkSelfIntersect");
  define("GeometryNode", "GeometryNodeCgalWLOP");
  define("GeometryNode", "GeometryNodeCgalHierarchySimplify");
  define("GeometryNode", "GeometryNodeCgalEdgeAwareUpsample");
  define("GeometryNode", "GeometryNodeCgalVcmEstimateNormals");
  define("GeometryNode", "GeometryNodeCgalPcaEstimateNormals");
  define("GeometryNode", "GeometryNodeCgalMstOrientNormals");
  define("GeometryNode", "GeometryNodeCgalClusterPointSet");
  define("GeometryNode", "GeometryNodeCgalRegionGrowing");
  define("GeometryNode", "GeometryNodeCgalSurfaceShortestPath");
  define("GeometryNode", "GeometryNodeCgalJetSmooth");
  define("GeometryNode", "GeometryNodeCgalBilateralSmooth");
  define("GeometryNode", "GeometryNodeCgalRemoveOutliers");
  define("GeometryNode", "GeometryNodeCgalArapDeform");
  define("GeometryNode", "GeometryNodeCgalLscmUV");
  define("GeometryNode", "GeometryNodeCgalArapUV");
  define("GeometryNode", "GeometryNodeCgalUVDistortion");
  define("GeometryNode", "GeometryNodeCgalMeshIntersection");
  define("GeometryNode", "GeometryNodeCgalSkinSurface");
  define("GeometryNode", "GeometryNodeCgalMinSphereOfSpheres");
  define("GeometryNode", "GeometryNodeCgalMinRectangle2");
  define("GeometryNode", "GeometryNodeCgalMinEllipse2");
  define("GeometryNode", "GeometryNodeCgalMinParallelogram2");
  define("GeometryNode", "GeometryNodeCgalMeshSlicer");
  define("GeometryNode", "GeometryNodeCgalVcmFeatureEdges");
  define("GeometryNode", "GeometryNodeCgalDelaunay2");
  define("GeometryNode", "GeometryNodeCgalAlphaShape2");
  define("GeometryNode", "GeometryNodeCgalVoronoi2");
  define("GeometryNode", "GeometryNodeCgalStraightSkeleton2");
  define("GeometryNode", "GeometryNodeCgalPolygonOffset2");
  define("GeometryNode", "GeometryNodeCgalMinAnnulus2");
  define("GeometryNode", "GeometryNodeCgalConvexPartition2");
  define("GeometryNode", "GeometryNodeCgalMaxAreaKGon2");
  define("GeometryNode", "GeometryNodeCgalWidth3");
  define("GeometryNode", "GeometryNodeCgalMinkowskiSum2");
  define("GeometryNode", "GeometryNodeCgalExtrudeSkeleton");
  define("GeometryNode", "GeometryNodeCgalPolygonFill2");
  define("GeometryNode", "GeometryNodeCgalDoIntersect2");
  define("GeometryNode", "GeometryNodeCgalMedialAxis2");
  define("GeometryNode", "GeometryNodeCgalBooleanOps2");
  define("GeometryNode", "GeometryNodeCgalLargestEmptyIsoRectangle2");
  define("GeometryNode", "GeometryNodeCgalPolygonRepair2");
  /* GeometryNodeCgalRegularizeContour2 deleted */
  define("GeometryNode", "GeometryNodeCgalMongeJetFit");
  define("GeometryNode", "GeometryNodeCgalConvexDecomposition3");
  define("GeometryNode", "GeometryNodeCgalLaplaceDeform");
  define("GeometryNode", "GeometryNodeCgalSurfaceDelaunayRemesh");
  define("GeometryNode", "GeometryNodeCgalVoronoi3");
  define("GeometryNode", "GeometryNodeCgalVisibility2");
  define("GeometryNode", "GeometryNodeCgalRefineMesh2");
  define("GeometryNode", "GeometryNodeCgalAlphaComplex3");
  define("GeometryNode", "GeometryNodeCgalMinkowskiSum3");
  define("GeometryNode", "GeometryNodeCgalLargestEmptyCircle2");
  define("GeometryNode", "GeometryNodeCgalLargestInscribedCircle2");
  define("GeometryNode", "GeometryNodeCgalMinWidth2");
  define("GeometryNode", "GeometryNodeCgalPeriodicDelaunay2");
  define("GeometryNode", "GeometryNodeCgalArrangement2");
  define("GeometryNode", "GeometryNodeCgalDelaunayOnSphere");
  define("GeometryNode", "GeometryNodeCgalPeriodicDelaunay3");
  define("GeometryNode", "GeometryNodeCgalDoIntersect3");
  define("GeometryNode", "GeometryNodeCgalNaturalNeighbor2");
  /* GeometryNodeCgalCageDeform2 deleted */
  define("GeometryNode", "GeometryNodeCgalFillPolyline");
  define("GeometryNode", "GeometryNodeCgalMaxPerimeterKGon2");
  define("GeometryNode", "GeometryNodeCgalConstrainedDelaunay2");
  define("GeometryNode", "GeometryNodeCgalExteriorSkeleton2");
  define("GeometryNode", "GeometryNodeCgalVoronoiOnSphere");
  /* GeometryNodeCgalVisibilityHoles2 deleted */
  define("GeometryNode", "GeometryNodeCgalKnnGraph3");
  define("GeometryNode", "GeometryNodeCgalNaturalNeighbor3");
  define("GeometryNode", "GeometryNodeCgalPeriodicVoronoi2");
  define("GeometryNode", "GeometryNodeCgalPeriodicVoronoi3");
  define("GeometryNode", "GeometryNodeCgalEuclideanMst3");
  define("GeometryNode", "GeometryNodeCgalConvexLayers2");
  define("GeometryNode", "GeometryNodeCgalConvexLayers3");
  define("GeometryNode", "GeometryNodeCgalSelfIntersectionCurves");
  define("GeometryNode", "GeometryNodeCgalCrust2");
  define("GeometryNode", "GeometryNodeCgalGeodesicVoronoi");
  /* GeometryNodeCgalQemSimplify deleted */
  define("GeometryNode", "GeometryNodeCgalVerticalDecomp2");
  define("GeometryNode", "GeometryNodeCgalSimplePolygon2");
  define("GeometryNode", "GeometryNodeCgalSsabPartition2");
  define("GeometryNode", "GeometryNodeCgalSnapBorders");
  define("GeometryNode", "GeometryNodeCgalLargestEmptySphere3");
  define("GeometryNode", "GeometryNodeCgalInscribedSphere3");
  define("GeometryNode", "GeometryNodeCgalMinCylinder3");
  define("GeometryNode", "GeometryNodeCgalFairHoleFill");
  define("GeometryNode", "GeometryNodeCgalSimplifyPolyline3");
  /* Sphere/Cylinder/Circle/Line Region Growing merged into Point Shape Fitting */
  define("GeometryNode", "GeometryNodeCgalPointShapeFitting");
  /* GeometryNodeCgalPolarDual3 deleted */
  define("GeometryNode", "GeometryNodeCgalMinAnnulus3");
  /* GeometryNodeCgalPcaEllipsoid deleted */
  define("GeometryNode", "GeometryNodeCgalCollapseShortEdges");
  /* GeometryNodeCgalPolylineLineFitting deleted */
  /* GeometryNodeCgalSnapMeshes deleted */
  /* GeometryNodeCgalEnvelopeSimplify deleted */
  /* GeometryNodeCgalContractMesh deleted */
  define("GeometryNode", "GeometryNodeCgalRegularizeOpenContour2");
  /* GeometryNodeCgalHarmonicDeform2 deleted */
  define("GeometryNode", "GeometryNodeCgalConstrainedSimplify");
  /* GeometryNodeCgalSphereSlice deleted */
  /* GeometryNodeCgalCylinderSlice deleted */
  /* GeometryNodeCgalMergeCoplanar deleted */
  /* GeometryNodeCgalMvcUv deleted */
  /* GeometryNodeCgalCdtPlus2 deleted */
  define("GeometryNode", "GeometryNodeCgalYMonotonePartition2");
  define("GeometryNode", "GeometryNodeCgalPolylineSimplify2");
  define("GeometryNode", "GeometryNodeCgalGeodesicIsolines");
  define("GeometryNode", "GeometryNodeCgalContourStack");
  define("GeometryNode", "GeometryNodeCgalSkeletonSpokes");
  /* GeometryNodeCgalKineticPartition deleted */
  /* GeometryNodeCgalKineticReconstruct deleted */
  /* GeometryNodeCgalMinkowskiGlide3 deleted */
  /* GeometryNodeCgalRidgeCurves deleted */
  define("GeometryNode", "GeometryNodeCgalSphereIntersect");
  define("GeometryNode", "GeometryNodeCgalSphereArrangement");
  /* GeometryNodeCgalSegmentVoronoiLinf2 deleted */
  define("GeometryNode", "GeometryNodeCgalGraphcutSegment");
  /* GeometryNodeCgalCollisionDetect deleted */
  /* GeometryNodeCgalHyperbolicDelaunay2 deleted */
  /* GeometryNodeCgalVolumeMesh3 deleted */
  define("GeometryNode", "GeometryNodeCgalTetRemesh");
  /* GeometryNodeCgalPeriodicMesh3 deleted */
  /* GeometryNodeCgalSurfaceMesher deleted */
  define("GeometryNode", "GeometryNodeCgalPointFeatures");
  /* GeometryNodeCgalClassify deleted */
  define("GeometryNode", "GeometryNodeCgalRegisterIcp");
  define("GeometryNode", "GeometryNodeCgalOptimalTransport");
  /* GeometryNodeCenterOfMass deleted */
  /* GeometryNodeSupportPolygon deleted */
  /* GeometryNodeBalanceCheck deleted */
  /* GeometryNodeInnerCarve deleted */
  define("GeometryNode", "GeometryNodeRestingBodies");
  define("GeometryNode", "GeometryNodeCgalSuper4pcs");
  /* GeometryNodeCgalRegularizeSegments2 deleted */
  /* GeometryNodeCgalPolyfit deleted */
  define("GeometryNode", "GeometryNodeCgalConstrainedDt3");
  define("GeometryNode", "GeometryNodeCgalDualContour");
  /* GeometryNodeCgalFrechetDistance deleted */
  define("GeometryNode", "GeometryNodeCgalAlphaWrap2");
  define("GeometryNode", "GeometryNodeCgalCageDeform3");
  /* GeometryNodeCgalAcvdRemesh deleted */
  /* GeometryNodeCgalPoissonDisk deleted */
  define("GeometryNode", "GeometryNodeCgalApproxConvexDecomp");
  /* GeometryNodeCgalExtremePoint3 deleted */
  /* GeometryNodeCgalBarycentric3 deleted */

  define("GeometryNode", "GeometryNodeCgalMinCircle2");
  define("GeometryNode", "GeometryNodeCgalVsaApproximate");
  define("GeometryNode", "GeometryNodeCgalUnionOfBalls");
  define("GeometryNode", "GeometryNodeCgalExactGeodesic");
  define("GeometryNode", "GeometryNodeCgalRefineIsolevel");
  define("GeometryNode", "GeometryNodeCgalRepairDegeneracies");
  define("GeometryNode", "GeometryNodeConstructCurves");
  define("GeometryNode", "GeometryNodeConvexHull");
  define("GeometryNode", "GeometryNodeCornersOfEdge");
  define("GeometryNode", "GeometryNodeCornersOfFace");
  define("GeometryNode", "GeometryNodeCornersOfVertex");
  define("GeometryNode", "GeometryNodeCubeGridTopology");
  define("GeometryNode", "GeometryNodeCurveArc");
  define("GeometryNode", "GeometryNodeCurveEndpointSelection");
  define("GeometryNode", "GeometryNodeCurveHandleTypeSelection", def_geo_curve_handle_type_selection);
  define("GeometryNode", "GeometryNodeCurveIntersections");
  define("GeometryNode", "GeometryNodeCurveLength");
  define("GeometryNode", "GeometryNodeCurveOfPoint");
  define("GeometryNode", "GeometryNodeCurvePrimitiveBezierSegment");
  define("GeometryNode", "GeometryNodeCurvePrimitiveCircle");
  define("GeometryNode", "GeometryNodeCurvePrimitiveLine");
  define("GeometryNode", "GeometryNodeCurvePrimitiveQuadrilateral");
  define("GeometryNode", "GeometryNodeCurveQuadraticBezier");
  define("GeometryNode", "GeometryNodeCurveSetHandles", def_geo_curve_set_handle_type);
  define("GeometryNode", "GeometryNodeCurveSpiral");
  define("GeometryNode", "GeometryNodeCurveSplineType");
  define("GeometryNode", "GeometryNodeCurveStar");
  define("GeometryNode", "GeometryNodeCurvesToGreasePencil");
  define("GeometryNode", "GeometryNodeCurveToMesh");
  define("GeometryNode", "GeometryNodeCurveToPoints");
  define("GeometryNode", "GeometryNodeDeformCurvesOnSurface");
  define("GeometryNode", "GeometryNodeDebug");
  /* GeometryNodeDelaunay3D deleted (non-CGAL Bowyer–Watson; use GeometryNodeCgalDelaunay3D) */
  define("GeometryNode", "GeometryNodeDelaunayTriangulation");
  define("GeometryNode", "GeometryNodeDeleteGeometry");
  define("GeometryNode", "GeometryNodeDissolveEdges");
  define("GeometryNode", "GeometryNodeDistributePointsInGrid");
  define("GeometryNode", "GeometryNodeDistributePointsInVolume");
  define("GeometryNode", "GeometryNodeDistributePointsOnFaces", def_geo_distribute_points_on_faces);
  define("GeometryNode", "GeometryNodeDualMesh");
  define("GeometryNode", "GeometryNodeDuplicateElements");
  define("GeometryNode", "GeometryNodeEdgePathsToCurves");
  define("GeometryNode", "GeometryNodeEdgePathsToSelection");
  define("GeometryNode", "GeometryNodeEdgesOfCorner");
  define("GeometryNode", "GeometryNodeEdgesOfVertex");
  define("GeometryNode", "GeometryNodeEdgesToFaceGroups");
  define("GeometryNode", "GeometryNodeExtrudeMesh");
  define("GeometryNode", "GeometryNodeSPOMPrisms");
  define("GeometryNode", "GeometryNodeFaceOfCorner");
  define("GeometryNode", "GeometryNodeFieldAtIndex");
  define("GeometryNode", "GeometryNodeFieldAverage");
  define("GeometryNode", "GeometryNodeFieldMinAndMax");
  define("GeometryNode", "GeometryNodeFieldOnDomain");
  define("GeometryNode", "GeometryNodeWriteAtIndex");
  define("GeometryNode", "GeometryNodeFieldToGrid", def_geo_field_to_grid);
  define("GeometryNode", "GeometryNodeFieldToList", def_geo_field_to_list);
  define("GeometryNode", "GeometryNodeFieldVariance");
  define("GeometryNode", "GeometryNodeFillCurve");
  define("GeometryNode", "GeometryNodeFilletCurve");
  define("GeometryNode", "GeometryNodeFilterList");
  define("GeometryNode", "GeometryNodeFlipFaces");
  define("GeometryNode", "GeometryNodeForceField");
  define("GeometryNode", "GeometryNodeForeachGeometryElementInput", def_geo_foreach_geometry_element_input);
  define("GeometryNode", "GeometryNodeForeachGeometryElementOutput", def_geo_foreach_geometry_element_output);
  define("GeometryNode", "GeometryNodeGeometryClip");
  define("GeometryNode", "GeometryNodeSelectElements");
  define("GeometryNode", "GeometryNodeEditElements");
  define("GeometryNode", "GeometryNodeEditArmature");
  define("GeometryNode", "GeometryNodeWindingNumber");
  define("GeometryNode", "GeometryNodeWrangle", def_geo_wrangle);
  define("GeometryNode", "GeometryNodeGeometryToInstance");
  define("GeometryNode", "GeometryNodeGetAttributeNames");
  define("GeometryNode", "GeometryNodeGetBoneNames");
  define("GeometryNode", "GeometryNodeGetGeometryBundle");
  define("GeometryNode", "GeometryNodeGetGeometryComponent");
  define("GeometryNode", "GeometryNodeGetGridNames");
  define("GeometryNode", "GeometryNodeGetNamedGrid");
  define("GeometryNode", "GeometryNodeGizmoDial");
  define("GeometryNode", "GeometryNodeGizmoLinear");
  define("GeometryNode", "GeometryNodeGizmoSlider");
  define("GeometryNode", "GeometryNodeGizmoToggle");
  define("GeometryNode", "GeometryNodeGizmoJoystick");
  define("GeometryNode", "GeometryNodeGizmoTransform", rna_def_geo_gizmo_transform);
  define("GeometryNode", "GeometryNodeGuideGeometry");
  define("GeometryNode", "GeometryNodeGreasePencilColor");
  define("GeometryNode", "GeometryNodeGreasePencilDrawTime");
  define("GeometryNode", "GeometryNodeGreasePencilFillID");
  define("GeometryNode", "GeometryNodeGreasePencilOpacity");
  define("GeometryNode", "GeometryNodeGreasePencilMaterialInfo");
  define("GeometryNode", "GeometryNodeGreasePencilStrokeSoftness");
  define("GeometryNode", "GeometryNodeGreasePencilStrokeVisibility");
  define("GeometryNode", "GeometryNodeGreasePencilToCurves");
  define("GeometryNode", "GeometryNodeGridAdvect");
  define("GeometryNode", "GeometryNodeGridCurl");
  define("GeometryNode", "GeometryNodeGridDeactivateVoxels");
  define("GeometryNode", "GeometryNodeGridDilateAndErode");
  define("GeometryNode", "GeometryNodeGridDivergence");
  define("GeometryNode", "GeometryNodeGridGradient");
  define("GeometryNode", "GeometryNodeGridInfo");
  define("GeometryNode", "GeometryNodeGridLaplacian");
  define("GeometryNode", "GeometryNodeGridMean");
  define("GeometryNode", "GeometryNodeGridMedian");
  define("GeometryNode", "GeometryNodeGridPrune");
  define("GeometryNode", "GeometryNodeGridClip");
  define("GeometryNode", "GeometryNodeGridSolvePoisson");
  define("GeometryNode", "GeometryNodeGridToMesh");
  define("GeometryNode", "GeometryNodeGridToPoints");
  define("GeometryNode", "GeometryNodeGridTopologyBoolean");
  define("GeometryNode", "GeometryNodeGridVoxelize");
  define("GeometryNode", "GeometryNodeImageInfo");
  define("GeometryNode", "GeometryNodeImageTexture", def_geo_image_texture);
  define("GeometryNode", "GeometryNodeImportCSV");
  define("GeometryNode", "GeometryNodeImportOBJ");
  define("GeometryNode", "GeometryNodeImportPLY");
  define("GeometryNode", "GeometryNodeImportSPZ");
  define("GeometryNode", "GeometryNodeImportSTL");
  define("GeometryNode", "GeometryNodeImportText");
  define("GeometryNode", "GeometryNodeImportVDB");
  define("GeometryNode", "GeometryNodeInstantMeshes");
  define("GeometryNode", "GeometryNodeQuadWild");
  define("GeometryNode", "GeometryNodeTriangleRemesh");
  define("GeometryNode", "GeometryNodeHeatGeodesic");
  define("GeometryNode", "GeometryNodeMeshGraphColoring");
  define("GeometryNode", "GeometryNodeTangentField");
  define("GeometryNode", "GeometryNodeIndexOfNearest");
  define("GeometryNode", "GeometryNodeCombineList", def_geo_combine_list);
  define("GeometryNode", "GeometryNodeIndexSwitch", def_geo_index_switch);
  define("GeometryNode", "GeometryNodeInputActiveCamera");
  define("GeometryNode", "GeometryNodeInputCollection", def_geo_input_collection);
  define("GeometryNode", "GeometryNodeInputCurveHandlePositions");
  define("GeometryNode", "GeometryNodeInputCurveTilt");
  define("GeometryNode", "GeometryNodeInputEdgeSmooth");
  define("GeometryNode", "GeometryNodeInputFont", def_geo_input_font);
  define("GeometryNode", "GeometryNodeInputID");
  define("GeometryNode", "GeometryNodeInputImage", def_geo_image);
  define("GeometryNode", "GeometryNodeInputIndex");
  define("GeometryNode", "GeometryNodeInputInstanceBounds");
  define("GeometryNode", "GeometryNodeInputInstanceReference");
  define("GeometryNode", "GeometryNodeInputInstanceRotation");
  define("GeometryNode", "GeometryNodeInputInstanceScale");
  define("GeometryNode", "GeometryNodeInputMaterial", def_geo_input_material);
  define("GeometryNode", "GeometryNodeInputMaterialIndex");
  define("GeometryNode", "GeometryNodeInputMeshEdgeAngle");
  define("GeometryNode", "GeometryNodeInputMeshEdgeNeighbors");
  define("GeometryNode", "GeometryNodeInputMeshEdgeRings");
  define("GeometryNode", "GeometryNodeInputMeshEdgeVertices");
  define("GeometryNode", "GeometryNodeInputMeshFaceArea");
  define("GeometryNode", "GeometryNodeInputMeshFaceIsPlanar");
  define("GeometryNode", "GeometryNodeInputMeshFaceNeighbors");
  define("GeometryNode", "GeometryNodeInputMeshIsland");
  define("GeometryNode", "GeometryNodeInputMeshVertexNeighbors");
  define("GeometryNode", "GeometryNodeInputNamedAttribute");
  define("GeometryNode", "GeometryNodeInputNamedLayerSelection");
  define("GeometryNode", "GeometryNodeInputNormal", def_geo_input_normal);
  define("GeometryNode", "GeometryNodeInputObject", def_geo_input_object);
  define("GeometryNode", "GeometryNodeInputPosition");
  define("GeometryNode", "GeometryNodeInputRadius");
  define("GeometryNode", "GeometryNodeInputSceneTime");
  define("GeometryNode", "GeometryNodeInputShadeSmooth");
  define("GeometryNode", "GeometryNodeInputShortestEdgePaths");
  define("GeometryNode", "GeometryNodeInputSound", def_geo_input_sound);
  define("GeometryNode", "GeometryNodeInputSplineCyclic");
  define("GeometryNode", "GeometryNodeInputSplineResolution");
  define("GeometryNode", "GeometryNodeInputTangent");
  /* Disabled with Viewport Camera node (see node_geo_viewport_camera.cc). Keep ID for source. */
  // define("GeometryNode", "GeometryNodeInputViewportCamera");
  define("GeometryNode", "GeometryNodeInputVoxelIndex");
  define("GeometryNode", "GeometryNodeInstanceOnPoints");
  define("GeometryNode", "GeometryNodeInstancesToPoints");
  define("GeometryNode", "GeometryNodeInstanceTransform");
  define("GeometryNode", "GeometryNodeInterpolateCurves");
  define("GeometryNode", "GeometryNodeIsViewport");
  define("GeometryNode", "GeometryNodeJoinGeometry");
  define("GeometryNode", "GeometryNodeKNearest");
  define("GeometryNode", "GeometryNodeListGetItem");
  define("GeometryNode", "GeometryNodeLinearSolver");
  define("GeometryNode", "GeometryNodeListLength");
  define("GeometryNode", "GeometryNodeLoopSubdivision");
  define("GeometryNode", "GeometryNodeGeometryMaterials");
  define("GeometryNode", "GeometryNodeMaterialSelection");
  define("GeometryNode", "GeometryNodeMenuSwitch", def_geo_menu_switch);
  define("GeometryNode", "GeometryNodeMergeByDistance");
  define("GeometryNode", "GeometryNodeMergeLayers", def_geo_merge_layers);
  define("GeometryNode", "GeometryNodeNamedPortal");
  define("GeometryNode", "GeometryNodeMergePoints");
  define("GeometryNode", "GeometryNodeMeshBevel");
  define("GeometryNode", "GeometryNodeMeshLaplacian");
  define("GeometryNode", "GeometryNodeMeshDivergence");
  define("GeometryNode", "GeometryNodeMeshGradient");
  define("GeometryNode", "GeometryNodeMeshBoolean");
  define("GeometryNode", "GeometryNodeMeshCircle");
  define("GeometryNode", "GeometryNodeMeshCone");
  define("GeometryNode", "GeometryNodeMeshCube");
  define("GeometryNode", "GeometryNodeMeshCylinder");
  define("GeometryNode", "GeometryNodeMeshFaceSetBoundaries");
  define("GeometryNode", "GeometryNodeMeshGrid");
  define("GeometryNode", "GeometryNodeMeshIcoSphere");
  define("GeometryNode", "GeometryNodeMeshLine");
  define("GeometryNode", "GeometryNodeMeshToCurve");
  define("GeometryNode", "GeometryNodeMeshToDensityGrid");
  define("GeometryNode", "GeometryNodeMeshToPoints");
  define("GeometryNode", "GeometryNodeMeshToSDFGrid");
  define("GeometryNode", "GeometryNodeMeshToVolume");
  define("GeometryNode", "GeometryNodeMeshUVSphere");
  define("GeometryNode", "GeometryNodeModalEvent", def_geo_modal_event);
  define("GeometryNode", "GeometryNodeModalTimer");
  define("GeometryNode", "GeometryNodeNURBSOrder");
  define("GeometryNode", "GeometryNodeNURBSWeight");
  define("GeometryNode", "GeometryNodeObjectInfo");
  define("GeometryNode", "GeometryNodeOffsetCornerInFace");
  define("GeometryNode", "GeometryNodeOffsetPointInCurve");
  define("GeometryNode", "GeometryNodePoints");
  define("GeometryNode", "GeometryNodePointsOfCurve");
  define("GeometryNode", "GeometryNodePointsSetType");
  define("GeometryNode", "GeometryNodePointsToCurves");
  define("GeometryNode", "GeometryNodePointsToSDFGrid");
  define("GeometryNode", "GeometryNodePointsToVertices");
  define("GeometryNode", "GeometryNodePointsToVolume");
  define("GeometryNode", "GeometryNodeProximity");
  define("GeometryNode", "GeometryNodeRasterizePoints", def_geo_rasterize_points);
  define("GeometryNode", "GeometryNodeRaycast");
  define("GeometryNode", "GeometryNodeRBFInterpolate");
  define("GeometryNode", "GeometryNodeRealizeInstances");
  define("GeometryNode", "GeometryNodeRemoveAttribute");
  define("GeometryNode", "GeometryNodeRenameAttribute");
  define("GeometryNode", "GeometryNodeRepeatInput", def_geo_repeat_input);
  define("GeometryNode", "GeometryNodeRepeatOutput", def_geo_repeat_output);
  define("GeometryNode", "GeometryNodeReplaceMaterial");
  define("GeometryNode", "GeometryNodeResampleCurve");
  define("GeometryNode", "GeometryNodeReverseCurve");
  define("GeometryNode", "GeometryNodeRotateInstances");
  define("GeometryNode", "GeometryNodeSampleCurve", def_geo_curve_sample);
  define("GeometryNode", "GeometryNodeSampleGrid");
  define("GeometryNode", "GeometryNodeSampleGridIndex");
  define("GeometryNode", "GeometryNodeSampleIndex", def_geo_sample_index);
  define("GeometryNode", "GeometryNodeSampleNearest");
  define("GeometryNode", "GeometryNodeSampleNearestSurface");
  define("GeometryNode", "GeometryNodeSampleSoundFrequencies");
  define("GeometryNode", "GeometryNodeSampleUVSurface");
  define("GeometryNode", "GeometryNodeScaleElements");
  define("GeometryNode", "GeometryNodeScaleInstances");
  define("GeometryNode", "GeometryNodeSDFGridBoolean");
  define("GeometryNode", "GeometryNodeSDFGridFillet");
  define("GeometryNode", "GeometryNodeSDFGridLaplacian");
  define("GeometryNode", "GeometryNodeSDFGridMean");
  define("GeometryNode", "GeometryNodeSDFGridMeanCurvature");
  define("GeometryNode", "GeometryNodeSDFGridMedian");
  define("GeometryNode", "GeometryNodeSDFGridOffset");
  define("GeometryNode", "GeometryNodeSelfObject");
  define("GeometryNode", "GeometryNodeSeparateComponents");
  define("GeometryNode", "GeometryNodeSeparateGeometry");
  define("GeometryNode", "GeometryNodeSetClosureDefault", def_set_closure_default);
  define("GeometryNode", "GeometryNodeSetGroupInputDefault");
  define("GeometryNode", "GeometryNodeSetCurveHandlePositions");
  define("GeometryNode", "GeometryNodeSetCurveNormal");
  define("GeometryNode", "GeometryNodeSetCurveRadius");
  define("GeometryNode", "GeometryNodeSetCurveTilt");
  define("GeometryNode", "GeometryNodeSetGeometryBundle");
  define("GeometryNode", "GeometryNodeSetGeometryName");
  define("GeometryNode", "GeometryNodeSetGreasePencilColor", def_geo_set_grease_pencil_color);
  define("GeometryNode", "GeometryNodeSetGreasePencilDepth", def_geo_set_grease_pencil_depth);
  define("GeometryNode", "GeometryNodeSetGreasePencilSoftness");
  define("GeometryNode", "GeometryNodeSetGridBackground");
  define("GeometryNode", "GeometryNodeSetGridTransform");
  define("GeometryNode", "GeometryNodeSetID");
  define("GeometryNode", "GeometryNodeSetInstanceTransform");
  define("GeometryNode", "GeometryNodeSetMaterial");
  define("GeometryNode", "GeometryNodeSetMaterialIndex");
  define("GeometryNode", "GeometryNodeSetMeshNormal");
  define("GeometryNode", "GeometryNodeSetNURBSOrder");
  define("GeometryNode", "GeometryNodeSetNURBSWeight");
  define("GeometryNode", "GeometryNodeSetPointRadius");
  define("GeometryNode", "GeometryNodeSetPosition");
  define("GeometryNode", "GeometryNodeSetShadeSmooth");
  define("GeometryNode", "GeometryNodeSetSplineCyclic");
  define("GeometryNode", "GeometryNodeSetSplineResolution");
  define("GeometryNode", "GeometryNodeSimulationInput", def_geo_simulation_input);
  define("GeometryNode", "GeometryNodeSimulationOutput", def_geo_simulation_output);
  define("GeometryNode", "GeometryNodeSortElements");
  define("GeometryNode", "GeometryNodeSortList");
  define("GeometryNode", "GeometryNodeSoundInfo");
  define("GeometryNode", "GeometryNodeSparseMatrixMath");
  define("GeometryNode", "GeometryNodeSplineLength");
  define("GeometryNode", "GeometryNodeSplineParameter");
  define("GeometryNode", "GeometryNodeSplitEdges");
  define("GeometryNode", "GeometryNodeSplitToInstances");
  define("GeometryNode", "GeometryNodeStoreNamedAttribute");
  define("GeometryNode", "GeometryNodeStoreNamedPortal");
  define("GeometryNode", "GeometryNodeStoreNamedGrid");
  define("GeometryNode", "GeometryNodeStringJoin");
  define("GeometryNode", "GeometryNodeStringToCurves");
  define("GeometryNode", "GeometryNodeSubdivideCurve");
  define("GeometryNode", "GeometryNodeSubdivideMesh");
  define("GeometryNode", "GeometryNodeSubdivisionSurface");
  define("GeometryNode", "GeometryNodeSwitch");
  define("GeometryNode", "GeometryNodeTagFilter");
  define("GeometryNode", "GeometryNodeTimeShift");
  define("GeometryNode", "GeometryNodeTool3DCursor");
  define("GeometryNode", "GeometryNodeToolActiveElement");
  define("GeometryNode", "GeometryNodeToolFaceSet");
  define("GeometryNode", "GeometryNodeToolMousePosition");
  define("GeometryNode", "GeometryNodeToolSelection");
  define("GeometryNode", "GeometryNodeToolSetFaceSet");
  define("GeometryNode", "GeometryNodeToolSetSelection");
  define("GeometryNode", "GeometryNodeTransform");
  define("GeometryNode", "GeometryNodeTranslateInstances");
  define("GeometryNode", "GeometryNodeTransferAttributes");
  define("GeometryNode", "GeometryNodeTriangulate");
  define("GeometryNode", "GeometryNodeTrimCurve");
  define("GeometryNode", "GeometryNodeUVPackIslands");
  define("GeometryNode", "GeometryNodeUVTangent");
  define("GeometryNode", "GeometryNodeUVUnwrap");
  define("GeometryNode", "GeometryNodeVertexOfCorner");
  define("GeometryNode", "GeometryNodeViewer", rna_def_geo_viewer);
  define("GeometryNode", "GeometryNodeViewportTransform");
  define("GeometryNode", "GeometryNodeVolumeCube");
  define("GeometryNode", "GeometryNodeVolumeToMesh");
  define("GeometryNode", "GeometryNodeWarning");
  define("GeometryNode", "GeometryNodeXPBDSolver");
  define("GeometryNode", "GeometryNodeVoronoiFracture");
  define("GeometryNode", "GeometryNodeJoltSolver");
  define("GeometryNode", "GeometryNodeJoltSetRigidBody");
  define("GeometryNode", "GeometryNodeJoltSetConstraint");
  define("GeometryNode", "GeometryNodeFlipSource");
  define("GeometryNode", "GeometryNodeFlipBoundary");
  define("GeometryNode", "GeometryNodeFlipSolver");
  define("GeometryNode", "GeometryNodeFlipDomain");
  define("GeometryNode", "GeometryNodeFlipViscosity");
  define("GeometryNode", "GeometryNodeFlipSurfaceTension");
  define("GeometryNode", "GeometryNodeFlipParticleControl");
  define("GeometryNode", "GeometryNodeFlipExtractFluid");
  define("GeometryNode", "GeometryNodeFlipSurface");
  define("GeometryNode", "GeometryNodeVellumConstraints");
  define("GeometryNode", "GeometryNodeVellumSolver");
  define("GeometryNode", "GeometryNodeVellumPostProcess");
  define("GeometryNode", "GeometryNodeVellumRestBlend");
  define("GeometryNode", "GeometryNodeVellumReferenceFrame");
  define("GeometryNode", "GeometryNodeVellumTransformPieces");
  define("GeometryNode", "GeometryNodeVellumConstraintProperties");
  define("GeometryNode", "GeometryNodePyroDomain");
  define("GeometryNode", "GeometryNodePyroSource");
  define("GeometryNode", "GeometryNodePyroBurstSource");
  define("GeometryNode", "GeometryNodePyroCombustion");
  define("GeometryNode", "GeometryNodePyroShaping");
  define("GeometryNode", "GeometryNodePyroBuoyancy");
  define("GeometryNode", "GeometryNodePyroVorticity");
  define("GeometryNode", "GeometryNodePyroTurbulence");
  define("GeometryNode", "GeometryNodePyroDisturbance");
  define("GeometryNode", "GeometryNodePyroDissipation");
  define("GeometryNode", "GeometryNodePyroSolver");
  define("GeometryNode", "GeometryNodePyroExtractVolume");
  define("GeometryNode", "GeometryNodePyroBakeVolume");
  define("GeometryNode", "GeometryNodeMultiPhysicsSolver");
  define("GeometryNode", "GeometryNodeMultiPhysicsForce");
  define("GeometryNode", "GeometryNodeMultiPhysicsExtract");
  define("GeometryNode", "GeometryNodePhysicsCollider");
  define("GeometryNode", "GeometryNodePhysicsProperty");
  define("GeometryNode", "GeometryNodePhysicsCustomEffector");
  define("GeometryNode", "GeometryNodeMpmContainer");
  define("GeometryNode", "GeometryNodeMpmMaterial");
  define("GeometryNode", "GeometryNodeMpmSource");
  define("GeometryNode", "GeometryNodeMpmSolver");
  define("GeometryNode", "GeometryNodeMpmExtract");
  define("GeometryNode", "GeometryNodeCurveInterpolate");
  define("GeometryNode", "GeometryNodeCurveConic");
  define("GeometryNode", "GeometryNodeCurveBlend");
  define("GeometryNode", "GeometryNodeCurveMatch");
  define("GeometryNode", "GeometryNodeCurveChangeDegree");
  define("GeometryNode", "GeometryNodeCurveKnotEdit");
  define("GeometryNode", "GeometryNodeCurveRebuild");
  define("GeometryNode", "GeometryNodeCurveFair");
  define("GeometryNode", "GeometryNodeCurveOffset");
  define("GeometryNode", "GeometryNodeCurveExtend");
  define("GeometryNode", "GeometryNodeCurveSubcurve");
  define("GeometryNode", "GeometryNodeSurfaceFromGrid");
  define("GeometryNode", "GeometryNodeSurfacePlane");
  define("GeometryNode", "GeometryNodeSurfaceSphere");
  define("GeometryNode", "GeometryNodeSurfaceCylinder");
  define("GeometryNode", "GeometryNodeSurfaceCone");
  define("GeometryNode", "GeometryNodeSurfaceTorus");
  define("GeometryNode", "GeometryNodeSurfaceBox");
  define("GeometryNode", "GeometryNodeSurfaceExtrude");
  define("GeometryNode", "GeometryNodeSurfaceRevolve");
  define("GeometryNode", "GeometryNodeSurfaceLoft");
  define("GeometryNode", "GeometryNodeSurfaceSweep1");
  define("GeometryNode", "GeometryNodeSurfaceSweep2");
  define("GeometryNode", "GeometryNodeSurfaceNetwork");
  define("GeometryNode", "GeometryNodeSurfacePatch");
  define("GeometryNode", "GeometryNodeSurfacePlanar");
  define("GeometryNode", "GeometryNodeSurfacePipe");
  define("GeometryNode", "GeometryNodeSurfaceMultiPipe");
  define("GeometryNode", "GeometryNodeSurfaceTween");
  define("GeometryNode", "GeometryNodeSurfaceRebuild");
  define("GeometryNode", "GeometryNodeSurfaceChangeDegree");
  define("GeometryNode", "GeometryNodeSurfaceInsertKnot");
  define("GeometryNode", "GeometryNodeSurfaceReparameterize");
  define("GeometryNode", "GeometryNodeSurfaceFlipUV");
  define("GeometryNode", "GeometryNodeSurfaceShiftSeam");
  define("GeometryNode", "GeometryNodeSurfaceFair");
  define("GeometryNode", "GeometryNodeSurfaceExtend");
  define("GeometryNode", "GeometryNodeSurfaceSubsurface");
  define("GeometryNode", "GeometryNodeSurfaceMatch");
  define("GeometryNode", "GeometryNodeSurfaceBlend");
  define("GeometryNode", "GeometryNodeSurfaceMerge");
  define("GeometryNode", "GeometryNodeSurfaceConnect");
  define("GeometryNode", "GeometryNodeSurfaceOffset");
  define("GeometryNode", "GeometryNodeSurfaceSSI");
  define("GeometryNode", "GeometryNodeSurfaceCSI");
  define("GeometryNode", "GeometryNodeSurfaceRaycast");
  define("GeometryNode", "GeometryNodeSurfaceProjectCurve");
  define("GeometryNode", "GeometryNodeSurfacePullCurve");
  define("GeometryNode", "GeometryNodeSurfaceContour");
  define("GeometryNode", "GeometryNodeSurfaceSilhouette");
  define("GeometryNode", "GeometryNodeSurfaceGeodesic");
  define("GeometryNode", "GeometryNodeSurfaceUVCurves");
  define("GeometryNode", "GeometryNodeSurfaceTrimCurve");
  define("GeometryNode", "GeometryNodeSurfaceSplitCurve");
  define("GeometryNode", "GeometryNodeSurfaceSplitIso");
  define("GeometryNode", "GeometryNodeSurfaceUntrim");
  define("GeometryNode", "GeometryNodeSurfaceShrinkTrimmed");
  define("GeometryNode", "GeometryNodeBRepJoin");
  define("GeometryNode", "GeometryNodeBRepCap");
  define("GeometryNode", "GeometryNodeBRepUnifyNormals");
  define("GeometryNode", "GeometryNodeBRepBoolean");
  define("GeometryNode", "GeometryNodeSurfaceFillet");
  define("GeometryNode", "GeometryNodeSurfaceChamfer");
  define("GeometryNode", "GeometryNodeBRepEdgeFillet");
  define("GeometryNode", "GeometryNodeBRepEdgeChamfer");
  define("GeometryNode", "GeometryNodeBRepShell");
  define("GeometryNode", "GeometryNodeSurfaceFlowAlongSurface");
  define("GeometryNode", "GeometryNodeSurfaceFlowAlongCurve");
  define("GeometryNode", "GeometryNodeSurfaceCageEdit");
  define("GeometryNode", "GeometryNodeSurfaceUnroll");
  define("GeometryNode", "GeometryNodeSurfaceEvaluate");
  define("GeometryNode", "GeometryNodeSurfaceCurvature");
  define("GeometryNode", "GeometryNodeSurfaceClosestPoint");
  define("GeometryNode", "GeometryNodeSurfaceInfo");
  define("GeometryNode", "GeometryNodeSurfaceContinuityCheck");
  define("GeometryNode", "GeometryNodeSurfaceMassProperties");
  define("GeometryNode", "GeometryNodeSurfacePointInSolid");
  define("GeometryNode", "GeometryNodeSurfaceAnalysisOverlay");
  define("GeometryNode", "GeometryNodeSurfaceToMesh");
  define("GeometryNode", "GeometryNodeMeshToSurface");
  define("GeometryNode", "GeometryNodeSubDToSurface");
  define("GeometryNode", "GeometryNodeSurfaceToCurves");
  define("GeometryNode", "GeometryNodeImportCAD");
  define("GeometryNode", "GeometryNodeExportCAD");
  define("GeometryNode", "GeometryNodeGroup", def_group);

  /* BIKINI: Image (GPU Texture Editor) and Object node types defined in this file. */
  define("ImageNode", "ImageNodeBakeImage", def_image_bake_image);
  define("ImageNode", "ImageNodeCache", def_image_cache);
  define("ImageNode", "ImageNodePyroSimInput", def_image_sim_zone_input);
  define("ImageNode", "ImageNodeFlowSimInput", def_image_sim_zone_input);
  define("ImageNode", "ImageNodeReactionDiffusionInput", def_image_sim_zone_input);
  define("ImageNode", "ImageNodeRippleInput", def_image_sim_zone_input);
  define("ImageNode", "ImageNodeImportPoints", def_image_import_points);
  define("ImageNode", "ImageNodeImportGeo", def_image_import_geo);

  /* clang-format on */
}

}  // namespace blender

#endif
