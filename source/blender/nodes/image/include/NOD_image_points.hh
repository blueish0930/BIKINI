/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/**
 * Image Process geometry pipeline helpers.
 *
 * Import Points embeds a *locked* GeometryNodeTree:
 *   - No Group Input
 *   - Fixed Group Output: Points (Geometry), Rotation, Size (Vector 2D), ID (Int)
 *   - All other point attributes on the geometry pass through to Point Stamp's Bundle
 *   - After eval, mesh verts / curve points / instances are converted to a point cloud
 *
 * Import Geo embeds a *locked* GeometryNodeTree:
 *   - No Group Input
 *   - Fixed Group Output: Geometry only (mesh / curves / points / realized instances)
 *   - Geometry sockets carry a shared GeometrySet during evaluation.
 */

#include <string>

#include "BLI_array.hh"
#include "BLI_function_ref.hh"
#include "BLI_implicit_sharing_ptr.hh"
#include "BLI_map.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_string_ref.hh"

#include "BKE_geometry_set.hh"
#include "BKE_node_socket_value.hh"

#include "GPU_texture.hh"

namespace blender {
struct Collection;
struct Depsgraph;
struct Main;
struct Object;
struct Scene;
struct bNode;
struct bNodeTree;
}

namespace blender::nodes::image_points {

/** Attribute names written onto Import Points geometry from the fixed Group Outputs. */
constexpr StringRefNull attr_rotation = "rotation";
constexpr StringRefNull attr_size = "size";
constexpr StringRefNull attr_id = "id";
/** Point Stamp Bundle: coverage mask (1 on valid stamp texels, 0 outside). Not a point attr. */
constexpr StringRefNull attr_alpha = "alpha";

/** Source menu identifiers shared by Import Geometry and editor drop operators. */
enum class ImportGeoSource : int {
  NodeGroup = 0,
  Object = 1,
  Collection = 2,
};

/** IDProperty name on locked nested GeometryNodeTree (int 1). */
constexpr StringRefNull import_points_locked_prop = "import_points_locked";
constexpr StringRefNull import_geo_locked_prop = "import_geo_locked";

/**
 * Datablock name for nested COP Import Points trees.
 * Unique copies become "COP-Import Point.001", etc. Filterable in the node group picker.
 */
constexpr StringRefNull import_points_tree_name_prefix = "COP-Import Point";

/**
 * Datablock name for nested COP Import Geo trees.
 * Unique copies become "COP-Import Geo.001", etc. Filterable in the node group picker.
 */
constexpr StringRefNull import_geo_tree_name_prefix = "COP-Import Geo";

/**
 * Ensure the Import Points node has a locked GeometryNodeTree with fixed Group Output:
 * Points / Rotation / Size / ID. No Group Input. Creates on first call; stores on node.id.
 */
bNodeTree *ensure_import_points_geometry_tree(::blender::Main &bmain, bNode &import_points_node);

/** True if this tree is a locked Import Points nested GeometryNodeTree. */
bool is_import_points_geometry_tree(const bNodeTree &ntree);

/** True if name is a COP Import Points group (prefix "COP-Import Point"). */
bool is_import_points_tree_name(StringRef name);

/**
 * Force fixed interface + strip Group Input. Safe to call from tree update whenever the
 * tree is marked as Import Points locked.
 */
void lock_import_points_geometry_tree(bNodeTree &ntree);

/**
 * Evaluate the nested Geometry Node tree and write rotation/size/id field outputs onto the
 * resulting point geometry as named attributes. All other attributes already on the points
 * geometry are kept for Point Stamp Bundle discovery.
 *
 * Safe for COM cook only. Must not be called from node declare/update (tree mid-mutation + no
 * depsgraph self-object → crash, e.g. Object Info + Store Named Attribute).
 */
bke::GeometrySet evaluate_import_points_tree(const bNodeTree &geometry_tree,
                                             const Scene *scene = nullptr,
                                             Depsgraph *depsgraph = nullptr,
                                             const bNode *host_node = nullptr);

/**
 * Last successfully evaluated Import Points geometry for a nested tree (session-local).
 * Used by Point Stamp declare/update for Bundle attribute signatures without re-evaluating GN.
 */
const bke::GeometrySet *lookup_last_import_points_geometry(const bNodeTree &geometry_tree);

/**
 * After a successful Import Points cook, tag linked Point Stamp nodes so their Bundle/socket
 * declaration rebuilds from the new attributes (Store Named Attribute, radius, …).
 */
void tag_point_stamps_for_import_geometry(bNodeTree &host_tree, const bNode &import_points_node);

/**
 * Ensure the Import Geo node has a locked GeometryNodeTree with a single Group Output:
 * Geometry. No Group Input. Creates on first call; stores on node.id.
 */
bNodeTree *ensure_import_geo_geometry_tree(::blender::Main &bmain, bNode &import_geo_node);

/** True if this tree is a locked Import Geo nested GeometryNodeTree. */
bool is_import_geo_geometry_tree(const bNodeTree &ntree);

/** True if name is a COP Import Geo group (prefix "COP-Import Geo"). */
bool is_import_geo_tree_name(StringRef name);

/** True if this tree is a locked Import Points or Import Geo nested GeometryNodeTree. */
bool is_image_process_nested_geometry_tree(const bNodeTree &ntree);

/**
 * Force fixed Geometry-only interface + strip Group Input. Safe to call from tree update
 * whenever the tree is marked as Import Geo locked.
 */
void lock_import_geo_geometry_tree(bNodeTree &ntree);

/**
 * Evaluate the nested Geometry Node tree and return the Geometry Group Output as-is
 * (instances are realized). Does not convert to a point cloud.
 *
 * Safe for COM cook only. Must not be called from node declare/update.
 */
/**
 * Evaluate the nested Geometry Node tree and return the Geometry Group Output as-is
 * (instances are realized if requested). Passes optional evaluated Group Input values
 * (keyed by interface socket identifier) into the lazy function.
 *
 * Safe for COM cook only. Must not be called from node declare/update.
 */
bke::GeometrySet evaluate_import_geo_tree(
    const bNodeTree &geometry_tree,
    const Scene *scene = nullptr,
    Depsgraph *depsgraph = nullptr,
    const bNode *host_node = nullptr,
    const Map<std::string, bke::SocketValueVariant> *group_inputs = nullptr,
    uint64_t group_inputs_hash = 0);

/** Extract evaluated geometry from a scene Object (via Depsgraph) with optional world transform. */
bke::GeometrySet extract_object_geometry_set(const Object &object,
                                             const Depsgraph *depsgraph,
                                             bool apply_transform = true,
                                             bool realize_instances = true);

/** Extract and join evaluated geometries from all objects in a Collection (via Depsgraph). */
bke::GeometrySet extract_collection_geometry_set(const Collection &collection,
                                                 const Depsgraph *depsgraph,
                                                 bool apply_transform = true,
                                                 bool realize_instances = true);

/**
 * Walk upstream through Rasterize Setup / Reroute / Import Geometry (Node Group, Object, or
 * Collection) to find the last evaluated GeometrySet for Bundle signature discovery.
 */
const bke::GeometrySet *lookup_upstream_geometry_for_signature(const bNode &node);

/** Record the last evaluated geometry produced by an Import Geometry node (all modes). */
void store_last_import_node_geometry(uint32_t tree_uid,
                                     int32_t node_id,
                                     bke::GeometrySet geometry);

/** Last successfully evaluated Import Geo geometry for a nested tree (session-local). */
const bke::GeometrySet *lookup_last_import_geo_geometry(const bNodeTree &geometry_tree);

/**
 * Destroy cached Import Points/Geo #GeometrySet values.
 * Must run while the GPU context is still alive — Mesh batch caches inside the sets
 * crash if they are freed after #GPU_exit (static destructor / atexit).
 */
void clear_session_geometry_caches();

/** Image Process nodes that nest a locked GeometryNodeTree on node.id. */
bool is_image_import_nested_host(const bNode &node);

/** Ensure the nested GeometryNodeTree for Import Points or Import Geo. */
bNodeTree *ensure_import_nested_geometry_tree(::blender::Main &bmain, bNode &node);

}  // namespace blender::nodes::image_points
