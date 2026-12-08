/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_armature_geometry.hh"
#include "BKE_attribute.hh"
#include "BKE_geometry_set.hh"
#include "BKE_mesh_runtime.hh"

#include "BLI_map.hh"
#include "BLI_mutex.hh"
#include "BLI_string.hh"

#include "BLO_read_write.hh"

#include "BLT_translation_any_thread.hh"

#include "DEG_depsgraph_query.hh"

#include "DNA_mesh_types.h"
#include "DNA_node_types.h"

#include "MEM_guardedalloc.h"

#include "NOD_geo_edit_armature.hh"
#include "NOD_rna_define.hh"

#include "RNA_access.hh"
#include "RNA_enum_types.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_geometry_util.hh"

#include <cstring>

namespace blender {

namespace nodes::node_geo_edit_armature_cc {

NODE_STORAGE_FUNCS(NodeGeometryEditArmature)

struct CacheKey {
  uint session_uid;
  int32_t node_id;

  uint64_t hash() const
  {
    return get_default_hash(session_uid, node_id);
  }
  friend bool operator==(const CacheKey &a, const CacheKey &b) = default;
};

static Mutex &cache_mutex()
{
  static Mutex mutex;
  return mutex;
}

static Map<CacheKey, bke::GeometrySet> &geometry_cache()
{
  static Map<CacheKey, bke::GeometrySet> map;
  return map;
}

static CacheKey make_key(const bNodeTree &tree, const bNode &node)
{
  const bNodeTree &tree_orig = *DEG_get_original(&tree);
  return {tree_orig.id.session_uid, node.identifier};
}

static void prepare_geometry_for_cache(bke::GeometrySet &geometry)
{
  geometry.ensure_owns_direct_data();
  if (Mesh *mesh = geometry.get_mesh_for_write()) {
    BKE_mesh_runtime_clear_cache(mesh);
  }
}

static void free_stored_bones(NodeGeometryEditArmature &storage)
{
  if (storage.bones) {
    MEM_delete(storage.bones);
    storage.bones = nullptr;
  }
  storage.bones_num = 0;
  storage.has_result = 0;
}

static bke::ArmatureGeometry storage_to_armature(const NodeGeometryEditArmature &storage)
{
  bke::ArmatureGeometry armature;
  if (!storage.has_result || storage.bones_num <= 0 || storage.bones == nullptr) {
    return armature;
  }
  for (int i = 0; i < storage.bones_num; i++) {
    const NodeGeometryEditArmatureBone &b = storage.bones[i];
    float4x4 rest_mat;
    float4x4 world_mat;
    memcpy(rest_mat.ptr(), b.rest_transform, sizeof(float[4][4]));
    memcpy(world_mat.ptr(), b.world_transform, sizeof(float[4][4]));
    armature.add_bone(b.name, b.parent_index, rest_mat, world_mat);
  }
  return armature;
}

}  // namespace nodes::node_geo_edit_armature_cc

namespace nodes {

void edit_armature_cache_geometry(const bNodeTree &tree,
                                  const bNode &node,
                                  bke::GeometrySet geometry)
{
  using namespace node_geo_edit_armature_cc;
  prepare_geometry_for_cache(geometry);
  std::lock_guard lock{cache_mutex()};
  geometry_cache().add_overwrite(make_key(tree, node), std::move(geometry));
}

std::optional<bke::GeometrySet> edit_armature_copy_cached_geometry(const bNodeTree &tree,
                                                                   const bNode &node)
{
  using namespace node_geo_edit_armature_cc;
  std::lock_guard lock{cache_mutex()};
  if (const bke::GeometrySet *geometry = geometry_cache().lookup_ptr(make_key(tree, node))) {
    return *geometry;
  }
  return std::nullopt;
}

void edit_armature_clear_cache(const bNodeTree &tree, const bNode &node)
{
  using namespace node_geo_edit_armature_cc;
  std::lock_guard lock{cache_mutex()};
  geometry_cache().remove(make_key(tree, node));
}

void edit_armature_free_all_caches()
{
  using namespace node_geo_edit_armature_cc;
  std::lock_guard lock{cache_mutex()};
  geometry_cache().clear();
}

bool edit_armature_has_result(const bNode &node)
{
  using namespace node_geo_edit_armature_cc;
  return node.storage != nullptr && node_storage(node).has_result != 0;
}

std::optional<bke::ArmatureGeometry> edit_armature_copy_result(const bNode &node)
{
  using namespace node_geo_edit_armature_cc;
  if (!edit_armature_has_result(node)) {
    return std::nullopt;
  }
  return storage_to_armature(node_storage(node));
}

void edit_armature_set_result(bNode &node, const bke::ArmatureGeometry *armature)
{
  using namespace node_geo_edit_armature_cc;
  NodeGeometryEditArmature &storage = node_storage(node);
  free_stored_bones(storage);

  if (armature == nullptr) {
    return;
  }

  storage.has_result = 1;
  const int n = armature->bones_num();
  storage.bones_num = n;
  if (n <= 0) {
    return;
  }

  storage.bones = MEM_new_array<NodeGeometryEditArmatureBone>(size_t(n), __func__);
  const Span<std::string> names = armature->names();
  const Span<int> parents = armature->parent_indices();
  const Span<float4x4> rest = armature->rest_transforms();
  const Span<float4x4> world = armature->world_transforms();

  for (int i = 0; i < n; i++) {
    NodeGeometryEditArmatureBone &dst = storage.bones[i];
    STRNCPY(dst.name, names[i].c_str());
    dst.parent_index = parents[i];
    memcpy(dst.rest_transform, rest[i].ptr(), sizeof(float[4][4]));
    memcpy(dst.world_transform, world[i].ptr(), sizeof(float[4][4]));
  }
}

bool is_edit_armature_node(const bNode &node)
{
  return node.is_type("GeometryNodeEditArmature"_ustr);
}

}  // namespace nodes

namespace nodes::node_geo_edit_armature_cc {

static const EnumPropertyItem rna_enum_edit_armature_mode_items[] = {
    {GEO_NODE_EDIT_ARMATURE_MODE_EDIT,
     "EDIT",
     ICON_EDITMODE_HLT,
     "Edit Mode",
     "Edit bone rest transforms, hierarchy, names, and add or remove bones"},
    {GEO_NODE_EDIT_ARMATURE_MODE_POSE,
     "POSE",
     ICON_POSE_HLT,
     "Pose Mode",
     "Pose bones interactively while preserving rest transforms"},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_default_layout();

  b.add_input<decl::Geometry>("Armature"_ustr)
      .description(
          "Geometry containing an Armature component to edit in Edit Mode or Pose Mode "
          "(any mesh in the input is shown as wireframe reference during editing)")
      .is_default_link_socket();
  b.add_output<decl::Geometry>("Armature"_ustr)
      .propagate_all_geometry()
      .align_with_previous()
      .description("Input geometry with the Armature component replaced by the stored edit result");
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  NodeGeometryEditArmature *data = MEM_new<NodeGeometryEditArmature>(__func__);
  data->bones_num = 0;
  data->edit_mode = GEO_NODE_EDIT_ARMATURE_MODE_POSE;
  data->has_result = 0;
  data->bones = nullptr;
  node->storage = data;
  node->flag |= NODE_OPTIONS;
}

static void node_free_storage(bNode *node)
{
  NodeGeometryEditArmature *storage = static_cast<NodeGeometryEditArmature *>(node->storage);
  if (storage) {
    free_stored_bones(*storage);
    MEM_delete(storage);
  }
  node->storage = nullptr;
}

static void node_copy_storage(bNodeTree * /*tree*/, bNode *dst_node, const bNode *src_node)
{
  const NodeGeometryEditArmature &src = node_storage(*src_node);
  NodeGeometryEditArmature *dst = MEM_new<NodeGeometryEditArmature>(__func__);
  dst->bones_num = src.bones_num;
  dst->edit_mode = src.edit_mode;
  dst->has_result = src.has_result;
  if (src.bones_num > 0 && src.bones != nullptr) {
    dst->bones = MEM_new_array<NodeGeometryEditArmatureBone>(size_t(src.bones_num), __func__);
    memcpy(dst->bones, src.bones, sizeof(NodeGeometryEditArmatureBone) * size_t(src.bones_num));
  }
  else {
    dst->bones = nullptr;
  }
  dst_node->storage = dst;
}

static void node_blend_write(const bNodeTree & /*tree*/, const bNode &node, BlendWriter &writer)
{
  const NodeGeometryEditArmature &storage = node_storage(node);
  if (storage.bones_num > 0 && storage.bones != nullptr) {
    writer.write_struct_array(storage.bones_num, storage.bones);
  }
}

static void node_blend_read(bNodeTree & /*tree*/, bNode &node, BlendDataReader &reader)
{
  NodeGeometryEditArmature &storage = node_storage(node);
  if (storage.bones_num > 0) {
    storage.bones = static_cast<NodeGeometryEditArmatureBone *>(BLO_read_struct_by_name_array(
        &reader, "NodeGeometryEditArmatureBone", storage.bones_num, storage.bones));
    if (storage.bones == nullptr) {
      storage.bones_num = 0;
      storage.has_result = 0;
    }
  }
  else {
    storage.bones = nullptr;
  }
}

static void node_layout(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);

  {
    ui::Layout &row = layout.row(true);
    row.scale_y_set(1.2f);
    PointerRNA reset_ptr = row.op("node.edit_armature_reset", IFACE_("Reset"), ICON_FILE_REFRESH);
    if (node) {
      RNA_int_set(&reset_ptr, "node_id", node->identifier);
    }
    const bool is_pose = node == nullptr ||
                         node_storage(*node).edit_mode == GEO_NODE_EDIT_ARMATURE_MODE_POSE;
    PointerRNA edit_ptr = row.op("node.edit_armature_edit",
                                 IFACE_(is_pose ? "Pose" : "Edit"),
                                 is_pose ? ICON_POSE_HLT : ICON_EDITMODE_HLT);
    if (node) {
      RNA_int_set(&edit_ptr, "node_id", node->identifier);
    }
  }

  layout.prop(ptr, "edit_mode", UI_ITEM_NONE, "", ICON_NONE);
}

static void node_layout_ex(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "edit_mode", UI_ITEM_NONE, std::nullopt, ICON_NONE);
}

static void node_rna(StructRNA *srna)
{
  RNA_def_node_enum(
      srna,
      "edit_mode",
      "Mode",
      "Mode used when entering interactive editing on the temporary armature object",
      rna_enum_edit_armature_mode_items,
      EnumRNAAccessors(
          [](PointerRNA *ptr, PropertyRNA * /*prop*/) -> int {
            const bNode &node = *static_cast<const bNode *>(ptr->data);
            return int(node_storage(node).edit_mode);
          },
          [](PointerRNA *ptr, PropertyRNA * /*prop*/, const int value) {
            bNode &node = *static_cast<bNode *>(ptr->data);
            node_storage(node).edit_mode = int8_t(value);
          }),
      GEO_NODE_EDIT_ARMATURE_MODE_POSE);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Armature"_ustr);

  /* Always cache cooked input so Edit / Enter can seed from the upstream armature. */
  edit_armature_cache_geometry(params.node().owner_tree(), params.node(), geometry_set);

  const NodeGeometryEditArmature &storage = node_storage(params.node());
  if (storage.has_result) {
    bke::ArmatureGeometry *edited = new bke::ArmatureGeometry(storage_to_armature(storage));

    /* Preserve any non-builtin custom attributes from upstream bones matching by name. */
    if (const bke::ArmatureGeometry *src = geometry_set.get_armature()) {
      if (!src->is_empty() && !edited->is_empty()) {
        const bke::AttributeAccessor src_attrs = src->attributes();
        bke::MutableAttributeAccessor dst_attrs = edited->attributes_for_write();
        Array<int> src_indices(edited->bones_num(), -1);
        bool any_matched = false;
        for (const int i : IndexRange(edited->bones_num())) {
          const int idx = src->find_bone_index(edited->bone_name(i));
          src_indices[i] = idx;
          if (idx >= 0) {
            any_matched = true;
          }
        }
        if (any_matched) {
          src_attrs.foreach_attribute([&](const bke::AttributeIter &iter) {
            if (iter.domain != bke::AttrDomain::Bone || src_attrs.is_builtin(iter.name) ||
                dst_attrs.contains(iter.name))
            {
              return;
            }
            const bke::GAttributeReader reader = iter.get();
            if (!reader) {
              return;
            }
            bke::GSpanAttributeWriter writer = dst_attrs.lookup_or_add_for_write_only_span(
                iter.name, bke::AttrDomain::Bone, iter.data_type);
            if (!writer) {
              return;
            }
            const CPPType &cpp_type = writer.span.type();
            for (const int i : IndexRange(edited->bones_num())) {
              const int si = src_indices[i];
              if (si >= 0 && si < reader.varray.size()) {
                reader.varray.get(si, writer.span[i]);
              }
              else {
                cpp_type.copy_assign(cpp_type.default_value(), writer.span[i]);
              }
            }
            writer.finish();
          });
        }
      }
    }

    geometry_set.replace_armature(edited);
  }

  params.set_output("Armature"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeEditArmature"_ustr);
  ntype.ui_name = "Edit Armature";
  ntype.ui_description =
      "Edit or pose an Armature geometry interactively on a temporary armature object in the 3D "
      "Viewport (Edit Mode or Pose Mode). Press Esc, Enter, or Tab to commit the result back into "
      "the node";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.draw_buttons = node_layout;
  ntype.draw_buttons_ex = node_layout_ex;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.blend_write_storage_content = node_blend_write;
  ntype.blend_data_read_storage_content = node_blend_read;
  bke::node_type_storage(ntype, "NodeGeometryEditArmature", node_free_storage, node_copy_storage);
  ntype.default_width = bke::NodeWidth::_180;
  bke::node_register_type(ntype);

  node_rna(ntype.rna_ext.srna);
}
NOD_REGISTER_NODE(node_register)

}  // namespace nodes::node_geo_edit_armature_cc

}  // namespace blender
