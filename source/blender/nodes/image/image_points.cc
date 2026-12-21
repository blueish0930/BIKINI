/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "NOD_image_points.hh"
#include "NOD_image_geometry_cache.hh"

#include "BLI_array.hh"
#include "BLI_map.hh"
#include "BLI_math_euler.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_quaternion_types.hh"
#include "BLI_resource_scope.hh"
#include "BLI_string.hh"
#include "BLI_string_ref.hh"
#include "BLI_string_utf8.hh"
#include "BLI_ustring.hh"
#include "BLI_utildefines.hh"
#include "BLI_vector.hh"

#include "DNA_ID.h"
#include "DNA_collection_types.h"
#include "DNA_curves_types.h"
#include "DNA_node_types.h"
#include "DNA_node_tree_interface_types.h"
#include "DNA_object_types.h"
#include "DNA_volume_types.h"

#include "BKE_attribute.hh"
#include "BKE_attribute_math.hh"
#include "BKE_collection.hh"
#include "BKE_compute_contexts.hh"
#include "BKE_curves.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_geometry_nodes_reference_set.hh"
#include "BKE_geometry_set.hh"
#include "BKE_idprop.hh"
#include "BKE_instances.hh"
#include "BKE_lib_id.hh"
#include "BKE_main.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_runtime.hh"
#include "BKE_mesh_wrapper.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_socket_value.hh"
#include "BKE_node_tree_interface.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_object.hh"
#include "BKE_object_types.hh"
#include "BKE_pointcloud.hh"

#include "DEG_depsgraph_query.hh"

#include "GEO_join_geometries.hh"
#include "GEO_realize_instances.hh"
#include "GEO_transform.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include <memory>
#include <string>

#include "FN_field.hh"
#include "FN_lazy_function_execute.hh"

#include "NOD_geometry_nodes_execute.hh"
#include "NOD_geometry_nodes_lazy_function.hh"
#include "NOD_menu_value.hh"

#include "MEM_guardedalloc.h"

namespace blender::nodes::image_points {

namespace lf = fn::lazy_function;

/* -------------------------------------------------------------------- */
/** \name Points geometry cache
 * \{ */

/**
 * session_uid of nested COP-Import Point tree → last successful cook geometry (for Bundle UI).
 * Heap-allocated and never destroyed: a file-scope Map dtor runs from atexit after #GPU_exit
 * and Mesh GPU batch caches then crash (AV in mesh_free_data).
 */
static Map<uint, bke::GeometrySet> &import_geometry_cache()
{
  static Map<uint, bke::GeometrySet> *map = new Map<uint, bke::GeometrySet>();
  return *map;
}

struct ImportNodeGeoKey {
  uint32_t tree_uid = 0;
  int32_t node_id = 0;

  uint64_t hash() const
  {
    return get_default_hash(tree_uid, node_id);
  }
  bool operator==(const ImportNodeGeoKey &other) const = default;
};

static Map<ImportNodeGeoKey, bke::GeometrySet> &import_node_geometry_cache()
{
  static Map<ImportNodeGeoKey, bke::GeometrySet> *map =
      new Map<ImportNodeGeoKey, bke::GeometrySet>();
  return *map;
}

void store_last_import_node_geometry(const uint32_t tree_uid,
                                     const int32_t node_id,
                                     bke::GeometrySet geometry)
{
  if (node_id == 0 || geometry.is_empty()) {
    return;
  }
  geometry.ensure_owns_direct_data();
  if (Mesh *mesh = geometry.get_mesh_for_write()) {
    BKE_mesh_runtime_clear_cache(mesh);
  }
  import_node_geometry_cache().add_overwrite(ImportNodeGeoKey{tree_uid, node_id},
                                             std::move(geometry));
}

const bke::GeometrySet *lookup_upstream_geometry_for_signature(const bNode &node)
{
  if (!node.runtime || !node.runtime->owner_tree || !node.runtime->owner_tree->runtime) {
    return nullptr;
  }
  const bNodeTree &tree = *node.runtime->owner_tree;
  tree.ensure_topology_cache();
  const uint32_t tree_uid = tree.id.session_uid;

  Set<int32_t> visited;
  Vector<const bNode *> stack;
  stack.append(&node);

  while (!stack.is_empty()) {
    const bNode *cur = stack.pop_last();
    if (!cur || !visited.add(cur->identifier)) {
      continue;
    }
    if (cur != &node) {
      if (const bke::GeometrySet *by_node = import_node_geometry_cache().lookup_ptr(
              ImportNodeGeoKey{tree_uid, cur->identifier}))
      {
        return by_node;
      }
      if (cur->id && GS(cur->id->name) == ID_NT &&
          (cur->is_type("ImageNodeImportGeo"_ustr) ||
           cur->is_type("ImageNodeImportPoints"_ustr)))
      {
        const bNodeTree &geo_tree = *reinterpret_cast<const bNodeTree *>(cur->id);
        if (geo_tree.type == NTREE_GEOMETRY) {
          if (const bke::GeometrySet *last = lookup_last_import_geo_geometry(geo_tree)) {
            return last;
          }
        }
      }
    }
    /* Follow Geometry inputs upstream through Rasterize Setup, Reroute, and chained Import Geo. */
    for (const bNodeSocket *sock : cur->input_sockets()) {
      if (!sock || !sock->is_available()) {
        continue;
      }
      if (cur->is_reroute() || sock->type == SOCK_GEOMETRY) {
        for (const bNodeLink *link : sock->directly_linked_links()) {
          if (link && link->is_used() && !link->is_muted() && link->fromnode) {
            stack.append(link->fromnode);
          }
        }
      }
    }
  }
  return nullptr;
}

const bke::GeometrySet *lookup_last_import_points_geometry(const bNodeTree &geometry_tree)
{
  return import_geometry_cache().lookup_ptr(geometry_tree.id.session_uid);
}

const bke::GeometrySet *lookup_last_import_geo_geometry(const bNodeTree &geometry_tree)
{
  return lookup_last_import_points_geometry(geometry_tree);
}

static void store_last_import_points_geometry(const bNodeTree &geometry_tree,
                                              bke::GeometrySet geometry)
{
  /* Own the mesh so we do not share GPU batches with G_MAIN (freed in #BKE_blender_free
   * before this cache is cleared). Drop batches so atexit cannot free them after GPU_exit. */
  geometry.ensure_owns_direct_data();
  if (Mesh *mesh = geometry.get_mesh_for_write()) {
    BKE_mesh_runtime_clear_cache(mesh);
  }
  import_geometry_cache().add_overwrite(geometry_tree.id.session_uid, std::move(geometry));
}

void clear_session_geometry_caches()
{
  Map<uint, bke::GeometrySet> &map = import_geometry_cache();
  for (bke::GeometrySet &geo : map.values()) {
    if (Mesh *mesh = geo.get_mesh_for_write()) {
      BKE_mesh_runtime_clear_cache(mesh);
    }
  }
  map.clear();

  Map<ImportNodeGeoKey, bke::GeometrySet> &nmap = import_node_geometry_cache();
  for (bke::GeometrySet &geo : nmap.values()) {
    if (Mesh *mesh = geo.get_mesh_for_write()) {
      BKE_mesh_runtime_clear_cache(mesh);
    }
  }
  nmap.clear();
}

void tag_point_stamps_for_import_geometry(bNodeTree &host_tree, const bNode &import_points_node)
{
  host_tree.ensure_topology_cache();
  for (bNode *node : host_tree.all_nodes()) {
    if (!node || !node->typeinfo) {
      continue;
    }
    if (StringRef(node->idname) != "ImageNodePointStamp") {
      continue;
    }
    bool linked = false;
    for (const bNodeSocket *input : node->input_sockets()) {
      if (!input || input->type != SOCK_GEOMETRY) {
        continue;
      }
      for (const bNodeLink *link : input->directly_linked_links()) {
        if (link && link->is_used() && link->fromnode == &import_points_node) {
          linked = true;
          break;
        }
      }
      if (linked) {
        break;
      }
    }
    if (linked) {
      /* Context-dependent declare rebuilds Bundle items from last Import Points geometry. */
      BKE_ntree_update_tag_node_property(&host_tree, node);
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Import Points nested Geometry tree
 * \{ */

static constexpr StringRefNull tree_idname = "GeometryNodeTree";

static void mark_import_points_locked(bNodeTree &ntree)
{
  IDProperty *group = IDP_EnsureProperties(&ntree.id);
  if (IDProperty *existing = IDP_GetPropertyFromGroup(group, import_points_locked_prop)) {
    IDP_int_set(existing, 1);
  }
  else {
    IDProperty *prop = IDP_NewInt(1, import_points_locked_prop);
    IDP_AddToGroup(group, prop);
  }

  /* Never usable as Geometry Nodes Modifier / Tool asset — nested Image Process only. */
  if (ntree.geometry_node_asset_traits) {
    ntree.geometry_node_asset_traits->flag &= ~(GEO_NODE_ASSET_MODIFIER | GEO_NODE_ASSET_TOOL);
  }
}

static bool matches_unique_prefix(const StringRef name, const StringRef prefix)
{
  /* Exact base name or Blender unique suffixes: "Name", "Name.001", ... */
  if (name == prefix) {
    return true;
  }
  return name.startswith(prefix) && name.size() > prefix.size() && name[prefix.size()] == '.';
}

bool is_import_points_tree_name(const StringRef name)
{
  return matches_unique_prefix(name, import_points_tree_name_prefix);
}

bool is_import_geo_tree_name(const StringRef name)
{
  return matches_unique_prefix(name, import_geo_tree_name_prefix);
}

/** Ensure datablock uses short COP-Import Point[.N] name (migrate old IP./long names). */
static void ensure_import_points_tree_name_prefix(Main &bmain, bNodeTree &ntree)
{
  const StringRef name = ntree.id.name + 2;
  if (is_import_points_tree_name(name)) {
    return;
  }
  /* Rename to base; BKE unique-ifies to COP-Import Point.001 if needed. */
  BKE_libblock_rename(bmain, ntree.id, import_points_tree_name_prefix.c_str());
}

static void ensure_size_socket_pixel_default(bNodeTree &ntree)
{
  ntree.ensure_interface_cache();
  for (bNodeTreeInterfaceSocket *sock : ntree.interface_outputs()) {
    if (!sock || sock->name() != StringRef("Size")) {
      continue;
    }
    /* Prefer Pixel subtype so UI shows px, not factor/percent. */
    const StringRef type = sock->socket_type ? sock->socket_type : "";
    if (type.startswith("NodeSocketVector") && !type.endswith("Pixel")) {
      /* Recreate as pixel vector (same storage layout; resets defaults). */
      sock->set_socket_type("NodeSocketVectorPixel");
    }
    if (!sock->socket_data) {
      continue;
    }
    if (&sock->socket_typeinfo() != &bke::NodeSocketTypeUndefined &&
        sock->socket_typeinfo().type == SOCK_VECTOR)
    {
      auto *data = static_cast<bNodeSocketValueVector *>(sock->socket_data);
      data->subtype = PROP_PIXEL;
      /* Size is 2D; values >1 are pixels at 1024 reference (resolution-independent). */
      data->dimensions = 2;
      /* Migrate invalid zeros; keep unit fractions (≤1) or pixel defaults. */
      if (data->value[0] <= 0.0f) {
        data->value[0] = data->value[1] = 64.0f;
      }
      data->value[2] = 0.0f;
      data->min = 0.0f;
      data->max = 16384.0f;
    }
  }
}

bool is_import_points_geometry_tree(const bNodeTree &ntree)
{
  if (ntree.type != NTREE_GEOMETRY) {
    return false;
  }
  const IDProperty *group = ntree.id.properties;
  if (!group) {
    /* Also accept name-only COP groups so the picker shows them before lock is written. */
    return is_import_points_tree_name(ntree.id.name + 2);
  }
  const IDProperty *prop = IDP_GetPropertyFromGroup(group, import_points_locked_prop);
  if (prop && prop->type == IDP_INT && IDP_int_get(prop) != 0) {
    return true;
  }
  return is_import_points_tree_name(ntree.id.name + 2);
}

static bool fixed_interface_ok(const bNodeTree &ntree)
{
  ntree.ensure_interface_cache();
  if (!ntree.interface_inputs().is_empty() || ntree.interface_outputs().size() != 4) {
    return false;
  }
  auto match = [&](const int i, const StringRef name, const eNodeSocketDatatype type) {
    const bNodeTreeInterfaceSocket *sock = ntree.interface_outputs()[i];
    return sock && sock->name() == name &&
           &sock->socket_typeinfo() != &bke::NodeSocketTypeUndefined &&
           sock->socket_typeinfo().type == type;
  };
  return match(0, "Points", SOCK_GEOMETRY) && match(1, "Rotation", SOCK_ROTATION) &&
         match(2, "Size", SOCK_VECTOR) && match(3, "ID", SOCK_INT);
}

static void ensure_fixed_group_output_interface(bNodeTree &ntree)
{
  if (fixed_interface_ok(ntree)) {
    return;
  }

  ntree.tree_interface.clear_items();

  ntree.tree_interface.add_socket("Points",
                                  "Point cloud geometry (required)",
                                  "NodeSocketGeometry",
                                  NODE_INTERFACE_SOCKET_OUTPUT,
                                  nullptr);
  ntree.tree_interface.add_socket("Rotation",
                                  "Per-point rotation written as attribute \"rotation\"",
                                  "NodeSocketRotation",
                                  NODE_INTERFACE_SOCKET_OUTPUT,
                                  nullptr);
  bNodeTreeInterfaceSocket *size_sock = ntree.tree_interface.add_socket(
      "Size",
      "Per-point stamp size (width, height). ≤1 = unit-square fraction; >1 = pixels at 1024 "
      "reference so layout stays stable when Image Process resolution changes. Attribute \"size\"",
      "NodeSocketVectorPixel",
      NODE_INTERFACE_SOCKET_OUTPUT,
      nullptr);
  if (size_sock && size_sock->socket_data) {
    auto *data = static_cast<bNodeSocketValueVector *>(size_sock->socket_data);
    /* Default stamp: 64×64 px at 1024 reference ≈ 1/16 of image, independent of output W×H. */
    data->value[0] = data->value[1] = 64.0f;
    data->value[2] = 0.0f;
    data->dimensions = 2;
    data->subtype = PROP_PIXEL;
    data->min = 0.0f;
    data->max = 16384.0f;
  }
  ntree.tree_interface.add_socket(
      "ID", "Stamp index, written as attribute \"id\"", "NodeSocketInt", NODE_INTERFACE_SOCKET_OUTPUT, nullptr);

  ntree.ensure_interface_cache();
  for (bNodeTreeInterfaceSocket *sock : ntree.interface_outputs()) {
    if (sock->name() != StringRef("Points")) {
      sock->attribute_domain = int(bke::AttrDomain::Point);
    }
  }

  BKE_ntree_update_tag_all(&ntree);
}

void lock_import_points_geometry_tree(bNodeTree &ntree)
{
  if (ntree.type != NTREE_GEOMETRY) {
    return;
  }
  if (!is_import_points_geometry_tree(ntree)) {
    return;
  }

  mark_import_points_locked(ntree);
  ensure_fixed_group_output_interface(ntree);
  ensure_size_socket_pixel_default(ntree);

  /* No Group Input nodes allowed. */
  Vector<bNode *> to_remove;
  for (bNode *node : ntree.all_nodes()) {
    if (node->is_group_input()) {
      to_remove.append(node);
    }
  }
  for (bNode *node : to_remove) {
    bke::node_remove_node(nullptr, ntree, *node, true);
  }
}

bNodeTree *ensure_import_points_geometry_tree(Main &bmain, bNode &import_points_node)
{
  if (import_points_node.id && GS(import_points_node.id->name) == ID_NT) {
    bNodeTree *existing = reinterpret_cast<bNodeTree *>(import_points_node.id);
    if (existing->type == NTREE_GEOMETRY) {
      mark_import_points_locked(*existing);
      ensure_import_points_tree_name_prefix(bmain, *existing);
      lock_import_points_geometry_tree(*existing);
      return existing;
    }
  }

  /* Short reusable name: "COP-Import Point", "COP-Import Point.001", ... */
  bNodeTree *ntree = bke::node_tree_add_tree(
      &bmain, import_points_tree_name_prefix.c_str(), tree_idname);
  if (!ntree) {
    return nullptr;
  }

  mark_import_points_locked(*ntree);
  ensure_fixed_group_output_interface(*ntree);
  ensure_size_socket_pixel_default(*ntree);

  /* Layout: position unit-square [0,1]²; Size is stamp extent in pixels.
   *   [Points] ──► [Group Output]
   *                  Points / Rotation / Size / ID
   * No Group Input node. */
  bNode *group_out = bke::node_add_static_node(nullptr, *ntree, NODE_GROUP_OUTPUT);
  if (group_out) {
    group_out->location[0] = 200.0f;
    group_out->location[1] = 0.0f;
    STRNCPY_UTF8(group_out->name, "Group Output");
  }
  bNode *points = bke::node_add_node(nullptr, *ntree, "GeometryNodePoints"_ustr);
  if (points) {
    points->location[0] = -280.0f;
    points->location[1] = 40.0f;
    if (bNodeSocket *count_sock = bke::node_find_socket(*points, SOCK_IN, "Count"_ustr)) {
      count_sock->default_value_typed<bNodeSocketValueInt>()->value = 1;
    }
    if (bNodeSocket *pos_sock = bke::node_find_socket(*points, SOCK_IN, "Position"_ustr)) {
      float *v = pos_sock->default_value_typed<bNodeSocketValueVector>()->value;
      /* Center of unit square (not pixel space). */
      v[0] = 0.5f;
      v[1] = 0.5f;
      v[2] = 0.0f;
    }
  }

  /* Assign to Import Points *before* tree update so the host node owns the link. */
  if (import_points_node.id && import_points_node.id != &ntree->id) {
    id_us_min(import_points_node.id);
  }
  if (import_points_node.id != &ntree->id) {
    import_points_node.id = &ntree->id;
    id_us_plus(import_points_node.id);
  }

  BKE_ntree_update_after_single_tree_change(bmain, *ntree);

  if (group_out && points) {
    ntree->ensure_topology_cache();
    bNodeSocket *geo_out = bke::node_find_socket(*points, SOCK_OUT, "Geometry"_ustr);
    bNodeSocket *geo_in = nullptr;
    for (bNodeSocket *sock : group_out->input_sockets()) {
      if (sock->is_available() && sock->name == StringRef("Points")) {
        geo_in = sock;
        break;
      }
    }
    if (geo_out && geo_in && !geo_in->is_directly_linked()) {
      bke::node_add_link(*ntree, *points, *geo_out, *group_out, *geo_in);
      BKE_ntree_update_after_single_tree_change(bmain, *ntree);
    }
  }

  if (import_points_node.runtime && import_points_node.runtime->owner_tree &&
      import_points_node.runtime->owner_tree->type == NTREE_IMAGE)
  {
    BKE_ntree_update_tag_node_property(import_points_node.runtime->owner_tree,
                                       &import_points_node);
  }

  return ntree;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Import Geo nested Geometry tree
 * \{ */

static void mark_import_geo_locked(bNodeTree &ntree)
{
  IDProperty *group = IDP_EnsureProperties(&ntree.id);
  if (IDProperty *existing = IDP_GetPropertyFromGroup(group, import_geo_locked_prop)) {
    IDP_int_set(existing, 1);
  }
  else {
    IDProperty *prop = IDP_NewInt(1, import_geo_locked_prop);
    IDP_AddToGroup(group, prop);
  }

  /* Never usable as Geometry Nodes Modifier / Tool asset — nested Image Process only. */
  if (ntree.geometry_node_asset_traits) {
    ntree.geometry_node_asset_traits->flag &= ~(GEO_NODE_ASSET_MODIFIER | GEO_NODE_ASSET_TOOL);
  }
}

static void ensure_import_geo_tree_name_prefix(Main &bmain, bNodeTree &ntree)
{
  const StringRef name = ntree.id.name + 2;
  if (is_import_geo_tree_name(name)) {
    return;
  }
  BKE_libblock_rename(bmain, ntree.id, import_geo_tree_name_prefix.c_str());
}

bool is_import_geo_geometry_tree(const bNodeTree &ntree)
{
  if (ntree.type != NTREE_GEOMETRY) {
    return false;
  }
  const IDProperty *group = ntree.id.properties;
  if (!group) {
    return is_import_geo_tree_name(ntree.id.name + 2);
  }
  const IDProperty *prop = IDP_GetPropertyFromGroup(group, import_geo_locked_prop);
  if (prop && prop->type == IDP_INT && IDP_int_get(prop) != 0) {
    return true;
  }
  return is_import_geo_tree_name(ntree.id.name + 2);
}

bool is_image_process_nested_geometry_tree(const bNodeTree &ntree)
{
  return is_import_points_geometry_tree(ntree) || is_import_geo_geometry_tree(ntree);
}

bool is_image_import_nested_host(const bNode &node)
{
  return node.is_type("ImageNodeImportPoints"_ustr) || node.is_type("ImageNodeImportGeo"_ustr);
}

bNodeTree *ensure_import_nested_geometry_tree(Main &bmain, bNode &node)
{
  if (node.is_type("ImageNodeImportPoints"_ustr)) {
    return ensure_import_points_geometry_tree(bmain, node);
  }
  if (node.is_type("ImageNodeImportGeo"_ustr)) {
    return ensure_import_geo_geometry_tree(bmain, node);
  }
  return nullptr;
}

static bool geo_fixed_output_interface_ok(const bNodeTree &ntree)
{
  ntree.ensure_interface_cache();
  if (ntree.interface_outputs().size() != 1) {
    return false;
  }
  const bNodeTreeInterfaceSocket *sock = ntree.interface_outputs()[0];
  return sock && sock->name() == StringRef("Geometry") &&
         &sock->socket_typeinfo() != &bke::NodeSocketTypeUndefined &&
         sock->socket_typeinfo().type == SOCK_GEOMETRY;
}

static void ensure_fixed_geo_group_output_interface(bNodeTree &ntree)
{
  if (geo_fixed_output_interface_ok(ntree)) {
    return;
  }

  /* Preserve all user-defined Group Inputs! Only normalize Group Outputs to a single Geometry. */
  ntree.ensure_interface_cache();
  Vector<bNodeTreeInterfaceItem *> outputs_to_remove;
  for (bNodeTreeInterfaceSocket *sock : ntree.interface_outputs()) {
    if (sock) {
      outputs_to_remove.append(&sock->item);
    }
  }
  for (bNodeTreeInterfaceItem *item : outputs_to_remove) {
    ntree.tree_interface.remove_item(*item);
  }
  ntree.tree_interface.add_socket("Geometry",
                                  "Geometry from the nested Geometry Node tree (mesh, curves, "
                                  "points, realized instances)",
                                  "NodeSocketGeometry",
                                  NODE_INTERFACE_SOCKET_OUTPUT,
                                  nullptr);
  BKE_ntree_update_tag_all(&ntree);
}

void lock_import_geo_geometry_tree(bNodeTree &ntree)
{
  if (ntree.type != NTREE_GEOMETRY) {
    return;
  }
  if (!is_import_geo_geometry_tree(ntree)) {
    return;
  }

  mark_import_geo_locked(ntree);
  ensure_fixed_geo_group_output_interface(ntree);
  /* Group Inputs are unlocked on Import Geometry so host node auto-syncs input sockets. */
}

bNodeTree *ensure_import_geo_geometry_tree(Main &bmain, bNode &import_geo_node)
{
  if (import_geo_node.id && GS(import_geo_node.id->name) == ID_NT) {
    bNodeTree *existing = reinterpret_cast<bNodeTree *>(import_geo_node.id);
    if (existing->type == NTREE_GEOMETRY) {
      mark_import_geo_locked(*existing);
      ensure_import_geo_tree_name_prefix(bmain, *existing);
      lock_import_geo_geometry_tree(*existing);
      return existing;
    }
  }

  bNodeTree *ntree = bke::node_tree_add_tree(
      &bmain, import_geo_tree_name_prefix.c_str(), tree_idname);
  if (!ntree) {
    return nullptr;
  }

  mark_import_geo_locked(*ntree);
  ensure_fixed_geo_group_output_interface(*ntree);

  /* Default graph: Cube → Group Output (Geometry). Replace with Object Info to import a
   * scene object. No Group Input node. */
  bNode *group_out = bke::node_add_static_node(nullptr, *ntree, NODE_GROUP_OUTPUT);
  if (group_out) {
    group_out->location[0] = 200.0f;
    group_out->location[1] = 0.0f;
    STRNCPY_UTF8(group_out->name, "Group Output");
  }
  bNode *cube = bke::node_add_node(nullptr, *ntree, "GeometryNodeMeshCube"_ustr);
  if (cube) {
    cube->location[0] = -280.0f;
    cube->location[1] = 40.0f;
  }

  if (import_geo_node.id && import_geo_node.id != &ntree->id) {
    id_us_min(import_geo_node.id);
  }
  if (import_geo_node.id != &ntree->id) {
    import_geo_node.id = &ntree->id;
    id_us_plus(import_geo_node.id);
  }

  BKE_ntree_update_after_single_tree_change(bmain, *ntree);

  if (group_out && cube) {
    ntree->ensure_topology_cache();
    bNodeSocket *mesh_out = bke::node_find_socket(*cube, SOCK_OUT, "Mesh"_ustr);
    bNodeSocket *geo_in = nullptr;
    for (bNodeSocket *sock : group_out->input_sockets()) {
      if (sock->is_available() && sock->name == StringRef("Geometry")) {
        geo_in = sock;
        break;
      }
    }
    if (mesh_out && geo_in && !geo_in->is_directly_linked()) {
      bke::node_add_link(*ntree, *cube, *mesh_out, *group_out, *geo_in);
      BKE_ntree_update_after_single_tree_change(bmain, *ntree);
    }
  }

  if (import_geo_node.runtime && import_geo_node.runtime->owner_tree &&
      import_geo_node.runtime->owner_tree->type == NTREE_IMAGE)
  {
    BKE_ntree_update_tag_node_property(import_geo_node.runtime->owner_tree, &import_geo_node);
  }

  return ntree;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Evaluate Import Points tree
 * \{ */

/**
 * Convert mesh verts, curve control points, and realized instances into a single point cloud.
 * Point Stamp / attribute write only operate on point domain data.
 */
static bke::GeometrySet convert_geometry_to_points(bke::GeometrySet geometry)
{
  if (geometry.is_empty()) {
    return geometry;
  }

  /* Realize instances so nested mesh/curve geometry becomes real components. */
  if (geometry.has_instances()) {
    geometry::RealizeInstancesOptions options;
    geometry = geometry::realize_instances(std::move(geometry), options).geometry;
  }

  /* Fast path: already only points. */
  if (geometry.has_pointcloud() && !geometry.has_mesh() && !geometry.has_curves() &&
      !geometry.has_grease_pencil() && !geometry.has_instances())
  {
    return geometry;
  }

  Vector<bke::GeometrySet> point_sets;

  if (geometry.has_pointcloud()) {
    bke::GeometrySet only = geometry;
    only.keep_only({bke::GeometryComponent::Type::PointCloud, bke::GeometryComponent::Type::Edit});
    if (!only.is_empty()) {
      point_sets.append(std::move(only));
    }
  }

  if (const Mesh *mesh = geometry.get_mesh()) {
    if (mesh->verts_num > 0) {
      PointCloud *pc = BKE_pointcloud_new_nomain(PointCloudType::Points, mesh->verts_num);
      const bke::AttributeAccessor src = mesh->attributes();
      bke::MutableAttributeAccessor dst = pc->attributes_for_write();
      /* Position. */
      {
        const VArraySpan<float3> pos = *src.lookup_or_default<float3>(
            "position", bke::AttrDomain::Point, float3(0.0f));
        pc->positions_for_write().copy_from(pos);
      }
      src.foreach_attribute([&](const bke::AttributeIter &iter) {
        if (iter.domain != bke::AttrDomain::Point) {
          return;
        }
        if (iter.name == "position" || iter.name == ".select_edge" || iter.name == ".select_poly") {
          return;
        }
        const bke::GAttributeReader reader = iter.get();
        if (!reader) {
          return;
        }
        const StringRef dst_name = iter.name == ".select_vert" ? ".selection" : iter.name;
        dst.add(dst_name,
                bke::AttrDomain::Point,
                iter.data_type,
                bke::AttributeInitVArray(reader.varray));
      });
      bke::GeometrySet set;
      set.replace_pointcloud(pc);
      point_sets.append(std::move(set));
    }
  }

  if (const Curves *curves_id = geometry.get_curves()) {
    const bke::CurvesGeometry &curves = curves_id->geometry.wrap();
    const int n = curves.points_num();
    if (n > 0) {
      PointCloud *pc = BKE_pointcloud_new_nomain(PointCloudType::Points, n);
      const bke::AttributeAccessor src = curves.attributes();
      bke::MutableAttributeAccessor dst = pc->attributes_for_write();
      pc->positions_for_write().copy_from(curves.positions());
      src.foreach_attribute([&](const bke::AttributeIter &iter) {
        if (iter.domain != bke::AttrDomain::Point) {
          return;
        }
        if (iter.name == "position") {
          return;
        }
        const bke::GAttributeReader reader = iter.get();
        if (!reader) {
          return;
        }
        dst.add(iter.name,
                bke::AttrDomain::Point,
                iter.data_type,
                bke::AttributeInitVArray(reader.varray));
      });
      bke::GeometrySet set;
      set.replace_pointcloud(pc);
      point_sets.append(std::move(set));
    }
  }

  if (point_sets.is_empty()) {
    return {};
  }
  if (point_sets.size() == 1) {
    return std::move(point_sets[0]);
  }
  return geometry::join_geometries(point_sets, {});
}

static void write_field_attribute(bke::GeometrySet &geometry,
                                  const StringRef name,
                                  const fn::GField &field)
{
  if (geometry.is_empty() || !geometry.has_pointcloud()) {
    return;
  }

  bke::GeometryComponent &component = geometry.get_component_for_write<bke::PointCloudComponent>();
  const bke::AttributeAccessor attributes = *component.attributes();
  if (!attributes.domain_supported(bke::AttrDomain::Point)) {
    return;
  }
  const int domain_size = attributes.domain_size(bke::AttrDomain::Point);
  if (domain_size <= 0) {
    return;
  }
  const CPPType &type = field.cpp_type();
  if (type.size == 0 || type.alignment == 0) {
    return;
  }

  /* Write via attribute writer (not AttributeInitMoveArray + custom allocator) so existing
   * attributes like "radius" stay valid and the buffer ownership is unambiguous. */
  bke::MutableAttributeAccessor write_attrs = *component.attributes_for_write();
  const bke::AttrType data_type = bke::cpp_type_to_attribute_type(type);
  if (const std::optional<bke::AttributeMetaData> meta = write_attrs.lookup_meta_data(name)) {
    if (meta->domain != bke::AttrDomain::Point || meta->data_type != data_type) {
      write_attrs.remove(name);
    }
  }

  bke::GAttributeWriter writer = write_attrs.lookup_or_add_for_write(
      name, bke::AttrDomain::Point, data_type);
  if (!writer) {
    return;
  }
  bke::GeometryFieldContext field_context{component, bke::AttrDomain::Point};
  fn::FieldEvaluator evaluator{field_context, domain_size};
  evaluator.add_with_destination(field, writer.varray);
  evaluator.evaluate();
  writer.finish();
}

static bke::SocketValueVariant default_variant_from_interface_socket(
    const bNodeTreeInterfaceSocket &sock)
{
  bke::SocketValueVariant variant;
  if (&sock.socket_typeinfo() == &bke::NodeSocketTypeUndefined || !sock.socket_data) {
    return variant;
  }
  switch (eNodeSocketDatatype(sock.socket_typeinfo().type)) {
    case SOCK_FLOAT:
      variant = bke::SocketValueVariant::From(
          static_cast<const bNodeSocketValueFloat *>(sock.socket_data)->value);
      break;
    case SOCK_INT:
      variant = bke::SocketValueVariant::From(
          static_cast<const bNodeSocketValueInt *>(sock.socket_data)->value);
      break;
    case SOCK_BOOLEAN:
      variant = bke::SocketValueVariant::From(
          static_cast<const bNodeSocketValueBoolean *>(sock.socket_data)->value != 0);
      break;
    case SOCK_VECTOR: {
      const auto *v = static_cast<const bNodeSocketValueVector *>(sock.socket_data);
      variant = bke::SocketValueVariant::From(float3(v->value[0], v->value[1], v->value[2]));
      break;
    }
    case SOCK_RGBA: {
      const auto *c = static_cast<const bNodeSocketValueRGBA *>(sock.socket_data);
      variant = bke::SocketValueVariant::From(
          ColorGeometry4f(c->value[0], c->value[1], c->value[2], c->value[3]));
      break;
    }
    case SOCK_ROTATION: {
      const auto *r = static_cast<const bNodeSocketValueRotation *>(sock.socket_data);
      variant = bke::SocketValueVariant::From(math::to_quaternion(
          math::EulerXYZ(r->value_euler[0], r->value_euler[1], r->value_euler[2])));
      break;
    }
    case SOCK_STRING: {
      const auto *s = static_cast<const bNodeSocketValueString *>(sock.socket_data);
      variant = bke::SocketValueVariant::From(std::string(s->value));
      break;
    }
    case SOCK_OBJECT:
      variant = bke::SocketValueVariant::From(
          static_cast<const bNodeSocketValueObject *>(sock.socket_data)->value);
      break;
    case SOCK_COLLECTION:
      variant = bke::SocketValueVariant::From(
          static_cast<const bNodeSocketValueCollection *>(sock.socket_data)->value);
      break;
    case SOCK_IMAGE:
      variant = bke::SocketValueVariant::From(
          static_cast<const bNodeSocketValueImage *>(sock.socket_data)->value);
      break;
    case SOCK_MENU:
      variant = bke::SocketValueVariant::From(
          MenuValue(static_cast<const bNodeSocketValueMenu *>(sock.socket_data)->value));
      break;
    default:
      break;
  }
  return variant;
}

static bke::GeometrySet evaluate_nested_import_tree(
    const bNodeTree &geometry_tree,
    const bool as_points,
    const Scene *scene,
    Depsgraph *depsgraph,
    const bNode *host_node,
    const Map<std::string, bke::SocketValueVariant> *group_inputs,
    const uint64_t group_inputs_hash)
{
  if (geometry_tree.type != NTREE_GEOMETRY) {
    return {};
  }

  /* Check GN LRU cache before evaluating the lazy-function graph. */
  image_geometry_cache::GeometryEvalCacheKey cache_key;
  cache_key.nested_tree_uid = geometry_tree.id.session_uid;
  cache_key.tree_content_hash = image_geometry_cache::compute_node_tree_content_hash(
      geometry_tree);
  cache_key.group_input_hash = group_inputs_hash;
  if (host_node) {
    cache_key.group_input_hash ^=
        image_geometry_cache::compute_host_node_inputs_hash(*host_node) + 0x9e3779b97f4a7c15ULL;
  }
  cache_key.scene_deps_hash = image_geometry_cache::compute_scene_deps_hash(
      scene, depsgraph, &geometry_tree);
  cache_key.as_points = as_points;

  if (std::optional<bke::GeometrySet> cached = image_geometry_cache::lookup_eval_geometry(
          cache_key))
  {
    if (!cached->is_empty()) {
      store_last_import_points_geometry(geometry_tree, *cached);
    }
    return std::move(*cached);
  }

  /* Re-entrancy guard: Point Stamp declare / Capture Attribute UI can re-enter evaluation while
   * sockets are mid-update — nested eval crashes. Return empty and wait for the outer cook. */
  static thread_local int evaluate_depth = 0;
  if (evaluate_depth > 0) {
    return {};
  }
  const struct EvaluateDepthGuard {
    EvaluateDepthGuard()
    {
      evaluate_depth++;
    }
    ~EvaluateDepthGuard()
    {
      evaluate_depth--;
    }
  } depth_guard;
  UNUSED_VARS(depth_guard);

  /* Do not mutate the tree during evaluation (removing nodes mid-declare/eval can crash).
   * Interface lock is applied from Import Points update / ensure paths. */

  const std::shared_ptr<const GeometryNodesLazyFunctionGraphInfo> &lf_graph_info =
      ensure_geometry_nodes_lazy_function_graph(geometry_tree);
  if (!lf_graph_info || !lf_graph_info->function.function) {
    return {};
  }

  const GeometryNodesGroupFunction &function = lf_graph_info->function;
  const lf::LazyFunction &lazy_function = *function.function;
  const int num_inputs = lazy_function.inputs().size();
  const int num_outputs = lazy_function.outputs().size();

  Array<GMutablePointer> param_inputs(num_inputs);
  Array<GMutablePointer> param_outputs(num_outputs);
  Array<std::optional<lf::ValueUsage>> param_input_usages(num_inputs);
  Array<lf::ValueUsage> param_output_usages(num_outputs);
  Array<bool> param_set_outputs(num_outputs, false);

  if (!function.outputs.main.is_empty()) {
    param_output_usages.as_mutable_span().slice(function.outputs.main).fill(lf::ValueUsage::Used);
  }
  if (!function.outputs.input_usages.is_empty()) {
    param_output_usages.as_mutable_span()
        .slice(function.outputs.input_usages)
        .fill(lf::ValueUsage::Unused);
  }

  /* Dummy self object with valid ID/Object runtime so DEG_get_depsgraph_by_id / Object Info /
   * Collection Info never null-deref id.runtime or object.runtime. */
  bke::id::ID_Runtime dummy_id_runtime{};
  bke::ObjectRuntime dummy_ob_runtime{};
  Object dummy_self = dna::shallow_zero_initialize();
  BLI_strncpy(dummy_self.id.name, "OBImportPointsSelf", sizeof(dummy_self.id.name));
  dummy_self.id.runtime = &dummy_id_runtime;
  dummy_self.runtime = &dummy_ob_runtime;
  GeoNodesModifierData modifier_data{};
  modifier_data.self_object = &dummy_self;
  modifier_data.depsgraph = depsgraph;

  GeoNodesCallData call_data{};
  call_data.root_ntree = &geometry_tree;
  call_data.call_depth_limit = 64;
  call_data.modifier_data = &modifier_data;

  GeoNodesUserData user_data;
  user_data.call_data = &call_data;

  /* Must match get_node_editor_root_compute_context for nested Import Points (DataBlock of geo
   * tree) so attribute search / inspect logs resolve. */
  bke::DataBlockComputeContext base_compute_context(nullptr, geometry_tree.id);
  user_data.compute_context = &base_compute_context;

  ResourceScope scope;
  LinearAllocator<> &allocator = scope.allocator();

  geometry_tree.ensure_interface_cache();

  /* Supply Group Input values (from host Import Geometry sockets, or interface defaults). */
  const Span<const bNodeTreeInterfaceSocket *> iface_inputs = geometry_tree.interface_inputs();
  for (const int i : function.inputs.main.index_range()) {
    const int param_i = function.inputs.main[i];
    if (param_i < 0 || param_i >= num_inputs) {
      continue;
    }
    bke::SocketValueVariant &value = scope.construct<bke::SocketValueVariant>();
    if (i < iface_inputs.size() && iface_inputs[i]) {
      const bNodeTreeInterfaceSocket &iface_sock = *iface_inputs[i];
      const bke::SocketValueVariant *provided =
          (group_inputs && iface_sock.identifier) ?
              group_inputs->lookup_ptr(std::string(iface_sock.identifier)) :
              nullptr;
      if (provided) {
        value = *provided;
      }
      else {
        value = default_variant_from_interface_socket(iface_sock);
      }
    }
    param_inputs[param_i] = &value;
  }

  /* Prepare output-usage inputs (anonymous attribute lifetimes for Capture Attribute). */
  Array<bool> output_used_inputs(geometry_tree.interface_outputs().size(), true);
  for (const int i : geometry_tree.interface_outputs().index_range()) {
    if (i >= function.inputs.output_usages.size()) {
      break;
    }
    const int param_i = function.inputs.output_usages[i];
    if (param_i >= 0 && param_i < num_inputs) {
      param_inputs[param_i] = &output_used_inputs[i];
    }
  }

  Array<bke::GeometryNodesReferenceSet> references_to_propagate(
      function.inputs.references_to_propagate.geometry_outputs.size());
  for (const int i : references_to_propagate.index_range()) {
    const int param_i = function.inputs.references_to_propagate.range[i];
    if (param_i >= 0 && param_i < num_inputs) {
      param_inputs[param_i] = &references_to_propagate[i];
    }
  }

  for (const int i : IndexRange(num_outputs)) {
    const lf::Output &lf_output = lazy_function.outputs()[i];
    const CPPType &type = *lf_output.type;
    void *buffer = allocator.allocate(type);
    param_outputs[i] = {type, buffer};
  }

  GeoNodesLocalUserData local_user_data(user_data);
  lf::Context lf_context(lazy_function.init_storage(allocator), &user_data, &local_user_data);
  lf::BasicParams lf_params{lazy_function,
                            param_inputs,
                            param_outputs,
                            param_input_usages,
                            param_output_usages,
                            param_set_outputs};
  lazy_function.execute(lf_params, lf_context);
  lazy_function.destruct_storage(lf_context.storage);

  if (function.outputs.main.is_empty()) {
    for (const int i : IndexRange(num_outputs)) {
      if (param_set_outputs[i]) {
        param_outputs[i].destruct();
      }
    }
    return {};
  }

  /* Main outputs follow interface order. For Import Points (as_points) output 0 is Points;
   * for Import Geometry (standard GeometryNodeTree) find the first SOCK_GEOMETRY output. */
  bke::GeometrySet geometry;
  const int main_start = function.outputs.main.start();
  int geo_output_offset = 0;
  if (!as_points) {
    geo_output_offset = -1;
    const Span<const bNodeTreeInterfaceSocket *> iface_outputs = geometry_tree.interface_outputs();
    for (const int i : iface_outputs.index_range()) {
      if (iface_outputs[i] &&
          &iface_outputs[i]->socket_typeinfo() != &bke::NodeSocketTypeUndefined &&
          iface_outputs[i]->socket_typeinfo().type == SOCK_GEOMETRY)
      {
        geo_output_offset = i;
        break;
      }
    }
  }
  if (geo_output_offset >= 0) {
    const int geo_param_i = main_start + geo_output_offset;
    if (geo_param_i < num_outputs && param_set_outputs[geo_param_i]) {
      bke::SocketValueVariant *variant = param_outputs[geo_param_i].get<bke::SocketValueVariant>();
      if (variant && variant->is_single() &&
          variant->get_single_ptr().is_type<bke::GeometrySet>())
      {
        geometry = variant->extract<bke::GeometrySet>();
      }
    }
  }

  if (as_points) {
    /* Mesh verts / curve points / instances → unified point cloud before writing attrs / stamp.
     * Preserves all Point-domain attributes (Store Named Attribute, radius, etc.). */
    geometry = convert_geometry_to_points(std::move(geometry));
  }
  else if (geometry.has_instances()) {
    geometry::RealizeInstancesOptions options;
    geometry = geometry::realize_instances(std::move(geometry), options).geometry;
  }

  auto try_write_field = [&](const int interface_index, const StringRef attr_name) {
    if (geometry.is_empty() || !geometry.has_pointcloud()) {
      return;
    }
    const int param_index = main_start + interface_index;
    if (param_index >= num_outputs || !param_set_outputs[param_index]) {
      return;
    }
    bke::SocketValueVariant *variant = param_outputs[param_index].get<bke::SocketValueVariant>();
    if (!variant) {
      return;
    }
    if (variant->is_field()) {
      write_field_attribute(geometry, attr_name, variant->copy_as<fn::GField>());
    }
    else if (variant->is_single()) {
      /* Broadcast single values as constant attributes. */
      const GPointer single = variant->get_single_ptr();
      if (!single || !single.type()) {
        return;
      }
      const CPPType &type = *single.type();
      fn::GField field = fn::GField::from_constant(type, single.get());
      write_field_attribute(geometry, attr_name, field);
    }
  };

  /* Only write fixed Import Points Group Output sockets. Import Geo has Geometry only. */
  if (as_points) {
    try_write_field(1, attr_rotation);
    try_write_field(2, attr_size);
    try_write_field(3, attr_id);
  }

  for (const int i : IndexRange(num_outputs)) {
    if (param_set_outputs[i]) {
      param_outputs[i].destruct();
    }
  }

  /* Keep a copy for Point Stamp Bundle declare/update (never re-eval mid tree-update).
   * Also store in shared GN LRU cache keyed by tree/inputs/scene hashes. */
  if (!geometry.is_empty()) {
    store_last_import_points_geometry(geometry_tree, geometry);
  }
  image_geometry_cache::store_eval_geometry(cache_key, geometry);

  return geometry;
}

bke::GeometrySet evaluate_import_points_tree(const bNodeTree &geometry_tree,
                                             const Scene *scene,
                                             Depsgraph *depsgraph,
                                             const bNode *host_node)
{
  return evaluate_nested_import_tree(
      geometry_tree, true, scene, depsgraph, host_node, nullptr, 0ULL);
}

bke::GeometrySet evaluate_import_geo_tree(
    const bNodeTree &geometry_tree,
    const Scene *scene,
    Depsgraph *depsgraph,
    const bNode *host_node,
    const Map<std::string, bke::SocketValueVariant> *group_inputs,
    const uint64_t group_inputs_hash)
{
  return evaluate_nested_import_tree(
      geometry_tree, false, scene, depsgraph, host_node, group_inputs, group_inputs_hash);
}

bke::GeometrySet extract_object_geometry_set(const Object &object,
                                             const Depsgraph *depsgraph,
                                             const bool apply_transform,
                                             const bool realize_instances)
{
  const Object *eval_ob = depsgraph ? DEG_get_evaluated(depsgraph, &object) : &object;
  if (!eval_ob) {
    eval_ob = &object;
  }

  bke::GeometrySet geometry;
  if (eval_ob->runtime && eval_ob->runtime->geometry_set_eval) {
    geometry = *eval_ob->runtime->geometry_set_eval;
  }
  else if (eval_ob->type == OB_MESH) {
    if (const Mesh *mesh = BKE_object_get_evaluated_mesh(eval_ob)) {
      geometry = bke::GeometrySet::from_mesh(
          const_cast<Mesh *>(mesh), bke::GeometryOwnershipType::ReadOnly);
    }
    else if (Mesh *orig = BKE_object_get_original_mesh(const_cast<Object *>(eval_ob))) {
      geometry = bke::GeometrySet::from_mesh(orig, bke::GeometryOwnershipType::ReadOnly);
    }
  }
  else if (eval_ob->type == OB_CURVES && eval_ob->data) {
    geometry = bke::GeometrySet::from_curves(
        const_cast<Curves *>(id_cast<const Curves *>(eval_ob->data)),
        bke::GeometryOwnershipType::ReadOnly);
  }
  else if (eval_ob->type == OB_POINTCLOUD && eval_ob->data) {
    geometry = bke::GeometrySet::from_pointcloud(
        const_cast<PointCloud *>(id_cast<const PointCloud *>(eval_ob->data)),
        bke::GeometryOwnershipType::ReadOnly);
  }
  else if (eval_ob->type == OB_VOLUME && eval_ob->data) {
    geometry = bke::GeometrySet::from_volume(
        const_cast<Volume *>(id_cast<const Volume *>(eval_ob->data)),
        bke::GeometryOwnershipType::ReadOnly);
  }

  if (geometry.is_empty()) {
    return geometry;
  }

  /* Fast-path LRU cache for pure Mesh objects (avoids deep-copying + CPU-transforming static
   * high-poly meshes on every simulation frame). Cleared by image_geometry_cache::clear_all_caches. */
  const bool can_cache_mesh_obj = geometry.has_mesh() && !geometry.has_instances() &&
                                  !geometry.has_curves() && !geometry.has_pointcloud() &&
                                  !geometry.has_volume();
  image_geometry_cache::GeometryEvalCacheKey obj_cache_key{};
  if (can_cache_mesh_obj) {
    const Mesh *src_mesh = geometry.get_mesh();
    uint64_t h = get_default_hash(eval_ob->id.session_uid,
                                  src_mesh->verts_num,
                                  src_mesh->edges_num,
                                  src_mesh->faces_num,
                                  src_mesh->corners_num,
                                  uintptr_t(src_mesh->vert_positions().data()));
    if (apply_transform) {
      const float4x4 &mat = eval_ob->object_to_world();
      for (int c = 0; c < 4; c++) {
        h = get_default_hash(h, mat[c].x, mat[c].y, mat[c].z, mat[c].w);
      }
    }
    const Span<float3> positions = src_mesh->vert_positions();
    if (!positions.is_empty()) {
      const int64_t stride = math::max<int64_t>(1, positions.size() / 64);
      for (int64_t i = 0; i < positions.size(); i += stride) {
        const float3 &p = positions[i];
        h = get_default_hash(h, p.x, p.y, p.z);
      }
      const float3 &p_last = positions.last();
      h = get_default_hash(h, p_last.x, p_last.y, p_last.z);
    }
    obj_cache_key.nested_tree_uid = eval_ob->id.session_uid;
    obj_cache_key.tree_content_hash = 0x4F424A5F47454F55ULL;
    obj_cache_key.group_input_hash = h;
    obj_cache_key.scene_deps_hash = (uint64_t(apply_transform) << 1) | uint64_t(realize_instances);
    obj_cache_key.as_points = false;
    if (std::optional<bke::GeometrySet> cached = image_geometry_cache::lookup_eval_geometry(
            obj_cache_key))
    {
      return std::move(*cached);
    }
  }

  /* Materialize GPU Subdivision / BMesh wrappers BEFORE ensure_owns_direct_data() and
   * BKE_mesh_runtime_clear_cache(), otherwise Subsurf modifiers get stripped back to the raw
   * control cage! */
  if (const Mesh *eval_mesh = geometry.get_mesh()) {
    const Mesh *subd_mesh = BKE_mesh_wrapper_ensure_subdivision(eval_mesh);
    if (subd_mesh && subd_mesh != eval_mesh) {
      Mesh *copied = BKE_mesh_copy_for_eval(*subd_mesh);
      BKE_mesh_wrapper_ensure_mdata(copied);
      geometry.replace_mesh(copied);
    }
  }

  geometry.ensure_owns_direct_data();
  if (Mesh *mesh = geometry.get_mesh_for_write()) {
    BKE_mesh_wrapper_ensure_mdata(mesh);
  }
  if (realize_instances && geometry.has_instances()) {
    geometry::RealizeInstancesOptions options;
    geometry = geometry::realize_instances(std::move(geometry), options).geometry;
    if (const Mesh *rmesh = geometry.get_mesh()) {
      const Mesh *subd = BKE_mesh_wrapper_ensure_subdivision(rmesh);
      if (subd && subd != rmesh) {
        Mesh *copied = BKE_mesh_copy_for_eval(*subd);
        BKE_mesh_wrapper_ensure_mdata(copied);
        geometry.replace_mesh(copied);
      }
    }
  }
  if (apply_transform) {
    geometry::transform_geometry(geometry, eval_ob->object_to_world());
  }
  if (Mesh *mesh = geometry.get_mesh_for_write()) {
    BKE_mesh_runtime_clear_cache(mesh);
  }
  if (can_cache_mesh_obj && !geometry.is_empty()) {
    image_geometry_cache::store_eval_geometry(obj_cache_key, geometry);
  }
  return geometry;
}

bke::GeometrySet extract_collection_geometry_set(const Collection &collection,
                                                 const Depsgraph *depsgraph,
                                                 const bool apply_transform,
                                                 const bool realize_instances)
{
  Vector<bke::GeometrySet> sets;
  FOREACH_COLLECTION_OBJECT_RECURSIVE_BEGIN (const_cast<Collection *>(&collection), ob) {
    if (!ob) {
      continue;
    }
    bke::GeometrySet ob_geo = extract_object_geometry_set(
        *ob, depsgraph, apply_transform, realize_instances);
    if (!ob_geo.is_empty()) {
      sets.append(std::move(ob_geo));
    }
  }
  FOREACH_COLLECTION_OBJECT_RECURSIVE_END;

  if (sets.is_empty()) {
    return {};
  }
  if (sets.size() == 1) {
    return std::move(sets[0]);
  }
  bke::GeometrySet joined = geometry::join_geometries(sets, {});
  if (Mesh *mesh = joined.get_mesh_for_write()) {
    BKE_mesh_runtime_clear_cache(mesh);
  }
  return joined;
}

/** \} */

}  // namespace blender::nodes::image_points
