/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Image Process: Import Geometry — unified geometry source:
 *  - Node Group (standard GeometryNodeTree ID datablock with Group Inputs auto-synced as sockets)
 *  - Object (evaluated scene object via Depsgraph)
 *  - Collection (joined evaluated scene collection via Depsgraph) */

#include <cstring>
#include <string>

#include "BLI_listbase.hh"
#include "BLI_math_euler.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_string.hh"
#include "BLI_string_ref.hh"
#include "BLI_string_utf8.hh"
#include "BLI_vector.hh"

#include "DNA_collection_types.h"
#include "DNA_node_types.h"
#include "DNA_node_tree_interface_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"
#include "DNA_space_types.h"

#include "BKE_context.hh"
#include "BKE_layer.hh"
#include "BKE_lib_id.hh"
#include "BKE_main.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_socket_value.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_scene.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_build.hh"

#include "ED_node.hh"
#include "ED_screen.hh"

#include "NOD_image_geometry_cache.hh"
#include "NOD_image_points.hh"
#include "NOD_menu_value.hh"
#include "NOD_socket_declarations.hh"
#include "NOD_socket_declarations_geometry.hh"

#include "RE_pipeline.h"
#include "render_types.h"

#include "RNA_access.hh"
#include "RNA_define.hh"
#include "RNA_prototypes.hh"
#include "RNA_types.hh"

#include "BLT_translation.hh"

#include "UI_interface.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_import_geo_cc {

using namespace blender::compositor;
using namespace blender::nodes::image_points;

static const EnumPropertyItem source_items[] = {
    {int(ImportGeoSource::NodeGroup),
     "NODE_GROUP",
     0,
     N_("Node Group"),
     N_("Evaluate a Geometry Node Group datablock (Group Inputs are exposed as sockets)")},
    {int(ImportGeoSource::Object),
     "OBJECT",
     0,
     N_("Object"),
     N_("Import evaluated geometry from a scene Object via Depsgraph")},
    {int(ImportGeoSource::Collection),
     "COLLECTION",
     0,
     N_("Collection"),
     N_("Import and join evaluated geometries from a scene Collection via Depsgraph")},
};

static ImportGeoSource source_from_node(const bNode *node)
{
  if (!node) {
    return ImportGeoSource::NodeGroup;
  }
  for (const bNodeSocket &sock : node->inputs) {
    if (sock.type == SOCK_MENU && StringRef(sock.identifier) == "Source" && sock.default_value) {
      return ImportGeoSource(sock.default_value_typed<bNodeSocketValueMenu>()->value);
    }
  }
  return ImportGeoSource::NodeGroup;
}

static bool is_builtin_socket_id(const StringRef id)
{
  return ELEM(id, "Source", "Object", "Collection", "Apply Transform", "Realize Instances");
}

static void declare_synced_group_socket(PanelDeclarationBuilder &panel,
                                        const bNodeTreeInterfaceSocket &sock)
{
  if (&sock.socket_typeinfo() == &bke::NodeSocketTypeUndefined || !sock.identifier) {
    return;
  }
  const StringRef iface_id(sock.identifier);
  if (iface_id.is_empty() || is_builtin_socket_id(iface_id)) {
    return;
  }
  const StringRef name = sock.name().is_empty() ? iface_id : sock.name();
  const UString u_name(name);
  const UString u_id(iface_id);

  BaseSocketDeclarationBuilder *decl_base = nullptr;

  switch (eNodeSocketDatatype(sock.socket_typeinfo().type)) {
    case SOCK_FLOAT: {
      auto &decl = panel.add_input<decl::Float>(u_name, u_id);
      if (sock.socket_data) {
        const auto *d = static_cast<const bNodeSocketValueFloat *>(sock.socket_data);
        decl.default_value(d->value).min(d->min).max(d->max).subtype(PropertySubType(d->subtype));
      }
      decl.structure_type(StructureType::Single);
      decl_base = &decl;
      break;
    }
    case SOCK_INT: {
      auto &decl = panel.add_input<decl::Int>(u_name, u_id);
      if (sock.socket_data) {
        const auto *d = static_cast<const bNodeSocketValueInt *>(sock.socket_data);
        decl.default_value(d->value).min(d->min).max(d->max).subtype(PropertySubType(d->subtype));
      }
      decl.structure_type(StructureType::Single);
      decl_base = &decl;
      break;
    }
    case SOCK_BOOLEAN: {
      auto &decl = panel.add_input<decl::Bool>(u_name, u_id);
      if (sock.socket_data) {
        const auto *d = static_cast<const bNodeSocketValueBoolean *>(sock.socket_data);
        decl.default_value(d->value != 0);
      }
      if (sock.flag & NODE_INTERFACE_SOCKET_PANEL_TOGGLE) {
        decl.panel_toggle();
      }
      decl.structure_type(StructureType::Single);
      decl_base = &decl;
      break;
    }
    case SOCK_VECTOR: {
      const auto *d = static_cast<const bNodeSocketValueVector *>(sock.socket_data);
      const int dims = (d && d->dimensions >= 2 && d->dimensions <= 4) ? d->dimensions : 3;
      auto &decl = panel.add_input<decl::Vector>(u_name, u_id).dimensions(dims);
      if (d) {
        decl.default_value(float4(d->value[0], d->value[1], d->value[2], d->value[3]))
            .min(d->min)
            .max(d->max)
            .subtype(PropertySubType(d->subtype));
      }
      decl.structure_type(StructureType::Single);
      decl_base = &decl;
      break;
    }
    case SOCK_RGBA: {
      auto &decl = panel.add_input<decl::Color>(u_name, u_id);
      if (sock.socket_data) {
        const auto *d = static_cast<const bNodeSocketValueRGBA *>(sock.socket_data);
        decl.default_value(ColorGeometry4f(d->value[0], d->value[1], d->value[2], d->value[3]));
      }
      decl.structure_type(StructureType::Single);
      decl_base = &decl;
      break;
    }
    case SOCK_ROTATION: {
      auto &decl = panel.add_input<decl::Rotation>(u_name, u_id);
      if (sock.socket_data) {
        const auto *d = static_cast<const bNodeSocketValueRotation *>(sock.socket_data);
        decl.default_value(
            math::EulerXYZ(d->value_euler[0], d->value_euler[1], d->value_euler[2]));
      }
      decl.structure_type(StructureType::Single);
      decl_base = &decl;
      break;
    }
    case SOCK_STRING: {
      auto &decl = panel.add_input<decl::String>(u_name, u_id);
      if (sock.socket_data) {
        const auto *d = static_cast<const bNodeSocketValueString *>(sock.socket_data);
        decl.default_value(d->value);
      }
      decl.structure_type(StructureType::Single);
      decl_base = &decl;
      break;
    }
    case SOCK_OBJECT:
      decl_base = &panel.add_input<decl::Object>(u_name, u_id)
                       .structure_type(StructureType::Single);
      break;
    case SOCK_COLLECTION:
      decl_base = &panel.add_input<decl::Collection>(u_name, u_id)
                       .structure_type(StructureType::Single);
      break;
    case SOCK_IMAGE:
      decl_base = &panel.add_input<decl::Image>(u_name, u_id)
                       .structure_type(StructureType::Single);
      break;
    case SOCK_GEOMETRY:
      decl_base = &panel.add_input<decl::Geometry>(u_name, u_id)
                       .structure_type(StructureType::Single)
                       .compositor_realization_mode(CompositorInputRealizationMode::None);
      break;
    default:
      break;
  }

  if (decl_base) {
    decl_base->description(!sock.description().is_empty() ?
                               sock.description() :
                               "Input parameter of the referenced Geometry Node Group");
  }
}

static bool interface_panel_has_inputs(const bNodeTreeInterfacePanel &panel)
{
  for (const bNodeTreeInterfaceItem *item : panel.items()) {
    if (!item) {
      continue;
    }
    if (item->item_type == NodeTreeInterfaceItemType::Socket) {
      const auto &sock = *reinterpret_cast<const bNodeTreeInterfaceSocket *>(item);
      if ((sock.flag & NODE_INTERFACE_SOCKET_INPUT) != 0 && sock.identifier &&
          !is_builtin_socket_id(sock.identifier))
      {
        return true;
      }
    }
    else if (item->item_type == NodeTreeInterfaceItemType::Panel) {
      const auto &sub = *reinterpret_cast<const bNodeTreeInterfacePanel *>(item);
      if (interface_panel_has_inputs(sub)) {
        return true;
      }
    }
  }
  return false;
}

static void declare_synced_group_panel_items(PanelDeclarationBuilder &dst_panel,
                                             const bNodeTreeInterfacePanel &src_panel,
                                             int &next_panel_id)
{
  for (const bNodeTreeInterfaceItem *item : src_panel.items()) {
    if (!item) {
      continue;
    }
    if (item->item_type == NodeTreeInterfaceItemType::Socket) {
      const auto &sock = *reinterpret_cast<const bNodeTreeInterfaceSocket *>(item);
      if ((sock.flag & NODE_INTERFACE_SOCKET_INPUT) != 0) {
        declare_synced_group_socket(dst_panel, sock);
      }
    }
    else if (item->item_type == NodeTreeInterfaceItemType::Panel) {
      const auto &sub = *reinterpret_cast<const bNodeTreeInterfacePanel *>(item);
      if (!interface_panel_has_inputs(sub)) {
        continue;
      }
      const StringRef sub_name = !sub.name().is_empty() ? sub.name() : StringRef("Panel");
      const int panel_id = (sub.identifier >= 0) ? (sub.identifier + 100) : next_panel_id++;
      auto &child_panel = dst_panel.add_panel(UString(sub_name), panel_id)
                              .default_closed((sub.flag & NODE_INTERFACE_PANEL_DEFAULT_CLOSED) !=
                                              0);
      child_panel.description(!sub.description().is_empty() ?
                                  sub.description() :
                                  "Input panel of the referenced Geometry Node Group");
      declare_synced_group_panel_items(child_panel, sub, next_panel_id);
    }
  }
}

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  const bNode *node = b.node_or_null();
  const ImportGeoSource source = source_from_node(node);

  b.add_output<decl::Geometry>("Geometry"_ustr)
      .description(
          "Imported geometry (mesh, curves, points). Connect to Rasterize Geometry, "
          "Rasterize Curves, Point Stamp, or Geo SDF");

  b.add_input<decl::Menu>("Source"_ustr)
      .default_value(ImportGeoSource::NodeGroup)
      .static_items(source_items)
      .structure_type(StructureType::Single)
      .description("Geometry source: Geometry Node Group datablock, scene Object, or Collection");

  b.add_default_layout();

  b.add_input<decl::Object>("Object"_ustr)
      .available(source == ImportGeoSource::Object)
      .structure_type(StructureType::Single)
      .make_available([](bNode & /*n*/) {})
      .description("Scene Object to import evaluated geometry from");

  b.add_input<decl::Collection>("Collection"_ustr)
      .available(source == ImportGeoSource::Collection)
      .structure_type(StructureType::Single)
      .make_available([](bNode & /*n*/) {})
      .description("Scene Collection to import and join evaluated geometries from");

  b.add_input<decl::Bool>("Apply Transform"_ustr)
      .default_value(true)
      .available(source != ImportGeoSource::NodeGroup)
      .structure_type(StructureType::Single)
      .description("Apply the object world transform to imported geometry");

  b.add_input<decl::Bool>("Realize Instances"_ustr)
      .default_value(true)
      .available(source != ImportGeoSource::NodeGroup)
      .structure_type(StructureType::Single)
      .description("Realize geometry instances into real mesh/curve/point components");

  /* Auto-sync Group Input sockets and nested panels inside a parent "Inputs" panel. */
  if (source == ImportGeoSource::NodeGroup && node && node->id && GS(node->id->name) == ID_NT) {
    const bNodeTree &geo_tree = *reinterpret_cast<const bNodeTree *>(node->id);
    if (geo_tree.type == NTREE_GEOMETRY && !ID_MISSING(&geo_tree)) {
      geo_tree.ensure_interface_cache();
      if (interface_panel_has_inputs(geo_tree.tree_interface.root_panel)) {
        int next_panel_id = 100;
        auto &group_panel = b.add_panel("Inputs"_ustr, next_panel_id++)
                                .default_closed(false)
                                .description("Inputs of the referenced Geometry Node Group");
        declare_synced_group_panel_items(
            group_panel, geo_tree.tree_interface.root_panel, next_panel_id);
      }
    }
  }
}

static void node_init(bNodeTree * /*ntree*/, bNode *node)
{
  UNUSED_VARS(node);
}

static void node_draw_buttons(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  const bNode *node = static_cast<const bNode *>(ptr->data);
  const ImportGeoSource source = source_from_node(node);
  if (source == ImportGeoSource::NodeGroup) {
    ui::Layout &col = layout.column(false);
    ui::template_id(&col, C, ptr, "node_tree", "NODE_OT_image_import_geo_new", nullptr, nullptr);
    if (node && node->id && GS(node->id->name) == ID_NT) {
      const bNodeTree *geo = reinterpret_cast<const bNodeTree *>(node->id);
      if (geo->type == NTREE_GEOMETRY && !ID_MISSING(geo)) {
        col.op("node.image_import_geo_enter", IFACE_("Edit Node Group"), ICON_NODETREE);
      }
    }
  }
}

static void node_update(bNodeTree *ntree, bNode *node)
{
  if (!node) {
    return;
  }
  const ImportGeoSource source = source_from_node(node);
  if (ntree) {
    for (bNodeSocket &sock : node->inputs) {
      const StringRef id(sock.identifier);
      if (id == "Object") {
        bke::node_set_socket_availability(*ntree, sock, source == ImportGeoSource::Object);
      }
      else if (id == "Collection") {
        bke::node_set_socket_availability(*ntree, sock, source == ImportGeoSource::Collection);
      }
      else if (id == "Apply Transform") {
        bke::node_set_socket_availability(*ntree, sock, source != ImportGeoSource::NodeGroup);
      }
      else if (id == "Realize Instances") {
        bke::node_set_socket_availability(*ntree, sock, source != ImportGeoSource::NodeGroup);
      }
    }
  }
}

static Depsgraph *get_depsgraph_for_context(const Context &context)
{
  const Scene &scene = context.get_scene();
  Render *render = RE_GetSceneRender(&scene);
  if (render && render->pipeline_depsgraph) {
    return render->pipeline_depsgraph;
  }
  Main &bmain = const_cast<Main &>(context.get_main());
  ViewLayer *vl = BKE_view_layer_default_view(&const_cast<Scene &>(scene));
  if (!vl) {
    return nullptr;
  }
  Depsgraph *dg = BKE_scene_get_depsgraph(&const_cast<Scene &>(scene), vl);
  if (!dg) {
    dg = BKE_scene_ensure_depsgraph(&bmain, &const_cast<Scene &>(scene), vl);
  }
  if (dg) {
    BKE_scene_graph_update_tagged(dg, &bmain);
  }
  return dg;
}

static Collection *collection_from_socket(const bNode &node, const StringRef id)
{
  for (const bNodeSocket &sock : node.inputs) {
    if (sock.type == SOCK_COLLECTION && StringRef(sock.identifier) == id && sock.default_value) {
      return sock.default_value_typed<bNodeSocketValueCollection>()->value;
    }
  }
  return nullptr;
}

class ImportGeoOperation : public NodeOperation {
 public:
  ImportGeoOperation(Context &context, const bNode &node) : NodeOperation(context, node)
  {
    for (const bNodeSocket *sock : node.input_sockets()) {
      if (sock->type == SOCK_GEOMETRY && sock->is_available()) {
        InputDescriptor &desc = this->get_input_descriptor(sock->identifier_ustr());
        desc.skip_type_conversion = true;
        desc.expects_single_value = true;
        desc.realization_mode = InputRealizationMode::None;
      }
    }
  }

  void execute() override
  {
    Result &geo_out = this->get_result("Geometry"_ustr);
    if (!this->is_result_needed("Geometry"_ustr)) {
      return;
    }

    geo_out.allocate_single_value();

    const Scene &scene = this->context().get_scene();
    Depsgraph *depsgraph = get_depsgraph_for_context(this->context());

    ImportGeoSource source = ImportGeoSource::NodeGroup;
    if (this->has_input("Source")) {
      source = ImportGeoSource(this->get_input("Source"_ustr).get_single_value_default<MenuValue>().value);
    }

    bke::GeometrySet geometry;
    if (source == ImportGeoSource::Object) {
      const Object *ob = this->has_input("Object") ?
                             this->get_input("Object"_ustr).get_single_value_default<Object *>() :
                             nullptr;
      const bool apply_tf = this->has_input("Apply Transform") ?
                                this->get_input("Apply Transform"_ustr).get_single_value_default<bool>() :
                                true;
      const bool realize = this->has_input("Realize Instances") ?
                               this->get_input("Realize Instances"_ustr).get_single_value_default<bool>() :
                               true;
      if (ob) {
        geometry = extract_object_geometry_set(*ob, depsgraph, apply_tf, realize);
      }
    }
    else if (source == ImportGeoSource::Collection) {
      const Collection *col = collection_from_socket(this->node(), "Collection");
      const bool apply_tf = this->has_input("Apply Transform") ?
                                this->get_input("Apply Transform"_ustr).get_single_value_default<bool>() :
                                true;
      const bool realize = this->has_input("Realize Instances") ?
                               this->get_input("Realize Instances"_ustr).get_single_value_default<bool>() :
                               true;
      if (col) {
        geometry = extract_collection_geometry_set(*col, depsgraph, apply_tf, realize);
      }
    }
    else if (this->node().id && GS(this->node().id->name) == ID_NT) {
      const bNodeTree &geo_tree = *reinterpret_cast<const bNodeTree *>(this->node().id);
      if (geo_tree.type != NTREE_GEOMETRY || ID_MISSING(&geo_tree)) {
        geo_out.set_single_value(std::make_shared<const bke::GeometrySet>());
        return;
      }
      Map<std::string, bke::SocketValueVariant> group_inputs;
      uint64_t inputs_hash = 14695981039346656037ULL;
      auto mix_hash = [&](const void *data, const size_t sz) {
        const uint8_t *bytes = static_cast<const uint8_t *>(data);
        for (size_t i = 0; i < sz; i++) {
          inputs_hash ^= uint64_t(bytes[i]);
          inputs_hash *= 1099511628211ULL;
        }
      };

      geo_tree.ensure_interface_cache();
      for (const bNodeTreeInterfaceSocket *sock : geo_tree.interface_inputs()) {
        if (!sock || &sock->socket_typeinfo() == &bke::NodeSocketTypeUndefined || !sock->identifier)
        {
          continue;
        }
        const std::string id(sock->identifier);
        if (!this->has_input(id)) {
          continue;
        }
        const Result &in_res = this->get_input(UString(id));
        bke::SocketValueVariant var;
        switch (eNodeSocketDatatype(sock->socket_typeinfo().type)) {
          case SOCK_FLOAT: {
            const float v = in_res.get_single_value_default<float>();
            var = bke::SocketValueVariant::From(v);
            mix_hash(&v, sizeof(v));
            break;
          }
          case SOCK_INT: {
            const int v = in_res.get_single_value_default<int>();
            var = bke::SocketValueVariant::From(v);
            mix_hash(&v, sizeof(v));
            break;
          }
          case SOCK_BOOLEAN: {
            const bool v = in_res.get_single_value_default<bool>();
            var = bke::SocketValueVariant::From(v);
            mix_hash(&v, sizeof(v));
            break;
          }
          case SOCK_VECTOR: {
            float3 v(0.0f);
            if (in_res.type() == ResultType::Float2) {
              const float2 v2 = in_res.get_single_value_default<float2>();
              v = float3(v2.x, v2.y, 0.0f);
            }
            else if (in_res.type() == ResultType::Float4) {
              const float4 v4 = in_res.get_single_value_default<float4>();
              v = float3(v4.x, v4.y, v4.z);
            }
            else {
              v = in_res.get_single_value_default<float3>();
            }
            var = bke::SocketValueVariant::From(v);
            mix_hash(&v, sizeof(v));
            break;
          }
          case SOCK_RGBA: {
            const Color c = in_res.get_single_value_default<Color>();
            const ColorGeometry4f cg(c.r, c.g, c.b, c.a);
            var = bke::SocketValueVariant::From(cg);
            mix_hash(&cg, sizeof(cg));
            break;
          }
          case SOCK_ROTATION: {
            const math::Quaternion q = in_res.get_single_value_default<math::Quaternion>();
            var = bke::SocketValueVariant::From(q);
            mix_hash(&q, sizeof(q));
            break;
          }
          case SOCK_STRING: {
            const std::string s = in_res.get_single_value_default<std::string>();
            var = bke::SocketValueVariant::From(s);
            mix_hash(s.data(), s.size());
            break;
          }
          case SOCK_OBJECT: {
            Object *ob = in_res.get_single_value_default<Object *>();
            var = bke::SocketValueVariant::From(ob);
            const uint uid = ob ? ob->id.session_uid : 0;
            mix_hash(&uid, sizeof(uid));
            break;
          }
          case SOCK_COLLECTION: {
            Collection *col = collection_from_socket(this->node(), id);
            var = bke::SocketValueVariant::From(col);
            const uint uid = col ? col->id.session_uid : 0;
            mix_hash(&uid, sizeof(uid));
            break;
          }
          case SOCK_IMAGE: {
            Image *ima = in_res.get_single_value_default<Image *>();
            var = bke::SocketValueVariant::From(ima);
            const uint uid = ima ? ima->id.session_uid : 0;
            mix_hash(&uid, sizeof(uid));
            break;
          }
          case SOCK_GEOMETRY: {
            const GeometryPtr geo_ptr = in_res.get_single_value_default<GeometryPtr>();
            bke::GeometrySet geo_copy = geo_ptr ? *geo_ptr : bke::GeometrySet{};
            const uint64_t gh = geo_ptr ?
                                    image_geometry_cache::compute_geometry_hash(*geo_ptr) :
                                    0ULL;
            var = bke::SocketValueVariant::From(std::move(geo_copy));
            mix_hash(&gh, sizeof(gh));
            break;
          }
          default:
            continue;
        }
        group_inputs.add_overwrite(id, std::move(var));
      }

      geometry = evaluate_import_geo_tree(
          geo_tree, &scene, depsgraph, &this->node(), &group_inputs, inputs_hash);
    }

    if (!geometry.is_empty() && this->node().runtime && this->node().runtime->owner_tree) {
      store_last_import_node_geometry(
          this->node().runtime->owner_tree->id.session_uid, this->node().identifier, geometry);
    }

    geo_out.set_single_value(std::make_shared<const bke::GeometrySet>(std::move(geometry)));
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new ImportGeoOperation(context, node);
}

/* -------------------------------------------------------------------- */
/** \name New / Edit referenced Geometry Node Group operators
 * \{ */

static bNode *find_import_geo_node_from_context(bContext *C, bNodeTree **r_host_tree)
{
  if (r_host_tree) {
    *r_host_tree = nullptr;
  }
  PointerRNA node_ptr = CTX_data_pointer_get_type(C, "node", RNA_Node);
  if (bNode *node = static_cast<bNode *>(node_ptr.data)) {
    if (node->is_type("ImageNodeImportGeo"_ustr)) {
      if (r_host_tree && node_ptr.owner_id && GS(node_ptr.owner_id->name) == ID_NT) {
        *r_host_tree = reinterpret_cast<bNodeTree *>(node_ptr.owner_id);
      }
      return node;
    }
  }
  SpaceNode *snode = CTX_wm_space_node(C);
  if (!snode) {
    return nullptr;
  }
  bNodeTree *host = (snode->edittree && snode->edittree->type == NTREE_IMAGE) ?
                        snode->edittree :
                        ((snode->nodetree && snode->nodetree->type == NTREE_IMAGE) ?
                             snode->nodetree :
                             nullptr);
  if (!host) {
    return nullptr;
  }
  bNode *active = bke::node_get_active(*host);
  if (active && active->is_type("ImageNodeImportGeo"_ustr)) {
    if (r_host_tree) {
      *r_host_tree = host;
    }
    return active;
  }
  return nullptr;
}

static bool import_geo_new_poll(bContext *C)
{
  bNode *node = find_import_geo_node_from_context(C, nullptr);
  return node != nullptr && source_from_node(node) == ImportGeoSource::NodeGroup;
}

static wmOperatorStatus import_geo_new_exec(bContext *C, wmOperator * /*op*/)
{
  Main *bmain = CTX_data_main(C);
  bNodeTree *host_tree = nullptr;
  bNode *node = find_import_geo_node_from_context(C, &host_tree);
  if (!bmain || !node) {
    return OPERATOR_CANCELLED;
  }

  /* Create a standard, unlocked GeometryNodeTree ID datablock (initial id.us == 1). */
  bNodeTree *ntree = bke::node_tree_add_tree(bmain, "Geometry Nodes", "GeometryNodeTree");
  if (!ntree) {
    return OPERATOR_CANCELLED;
  }
  ntree->tree_interface.add_socket(
      "Geometry", "", "NodeSocketGeometry", NODE_INTERFACE_SOCKET_INPUT, nullptr);
  ntree->tree_interface.add_socket(
      "Geometry", "", "NodeSocketGeometry", NODE_INTERFACE_SOCKET_OUTPUT, nullptr);

  bNode *group_in = bke::node_add_static_node(nullptr, *ntree, NODE_GROUP_INPUT);
  bNode *group_out = bke::node_add_static_node(nullptr, *ntree, NODE_GROUP_OUTPUT);
  if (group_in) {
    group_in->location[0] = -200.0f;
    group_in->location[1] = 0.0f;
  }
  if (group_out) {
    group_out->location[0] = 200.0f;
    group_out->location[1] = 0.0f;
  }

  BKE_ntree_update_after_single_tree_change(*bmain, *ntree);
  if (group_in && group_out) {
    ntree->ensure_topology_cache();
    bNodeSocket *src_sock = group_in->outputs.first();
    bNodeSocket *dst_sock = group_out->inputs.first();
    if (src_sock && dst_sock) {
      bke::node_add_link(*ntree, *group_in, *src_sock, *group_out, *dst_sock);
      BKE_ntree_update_tag_all(ntree);
    }
  }

  /* bke::node_tree_add_tree() already sets id.us = 1; do not double-increment. */
  if (node->id) {
    id_us_min(node->id);
  }
  node->id = &ntree->id;

  BKE_ntree_update_after_single_tree_change(*bmain, *ntree);
  if (host_tree) {
    BKE_ntree_update_tag_node_property(host_tree, node);
    BKE_ntree_update_after_single_tree_change(*bmain, *host_tree);
  }
  DEG_relations_tag_update(bmain);
  WM_event_add_notifier(C, NC_NODE | NA_EDITED, host_tree);
  WM_event_add_notifier(C, NC_SCENE | ND_NODES, nullptr);
  return OPERATOR_FINISHED;
}

static void NODE_OT_image_import_geo_new(wmOperatorType *ot)
{
  ot->name = "New Geometry Node Group";
  ot->idname = "NODE_OT_image_import_geo_new";
  ot->description = "Create and assign a new Geometry Node Group datablock";
  ot->exec = import_geo_new_exec;
  ot->poll = import_geo_new_poll;
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
}

static bool import_geo_enter_poll(bContext *C)
{
  bNode *node = find_import_geo_node_from_context(C, nullptr);
  if (!node || source_from_node(node) != ImportGeoSource::NodeGroup) {
    return false;
  }
  if (!node->id || GS(node->id->name) != ID_NT) {
    return false;
  }
  const bNodeTree *geo = reinterpret_cast<const bNodeTree *>(node->id);
  return geo->type == NTREE_GEOMETRY && !ID_MISSING(geo);
}

static wmOperatorStatus import_geo_enter_exec(bContext *C, wmOperator * /*op*/)
{
  SpaceNode *snode = CTX_wm_space_node(C);
  ARegion *region = CTX_wm_region(C);
  bNode *node = find_import_geo_node_from_context(C, nullptr);
  if (!snode || !region || !node || !node->id || GS(node->id->name) != ID_NT) {
    return OPERATOR_CANCELLED;
  }
  bNodeTree *geo = reinterpret_cast<bNodeTree *>(node->id);
  if (geo->type != NTREE_GEOMETRY || ID_MISSING(geo)) {
    return OPERATOR_CANCELLED;
  }

  ED_node_tree_push(region, snode, geo, node);
  WM_event_add_notifier(C, NC_SCENE | ND_NODES, nullptr);
  WM_event_add_notifier(C, NC_NODE | ND_NODE_GIZMO, nullptr);
  return OPERATOR_FINISHED;
}

static void NODE_OT_image_import_geo_enter(wmOperatorType *ot)
{
  ot->name = "Edit Import Geometry Node Group";
  ot->idname = "NODE_OT_image_import_geo_enter";
  ot->description = "Enter the referenced Geometry Node Group of Import Geometry";
  ot->exec = import_geo_enter_exec;
  ot->poll = import_geo_enter_poll;
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
}

static void node_operators()
{
  WM_operatortype_append(NODE_OT_image_import_geo_new);
  WM_operatortype_append(NODE_OT_image_import_geo_enter);
}

/** \} */

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeImportGeo"_ustr);
  ntype.ui_name = "Import Geometry";
  ntype.ui_description =
      "Import geometry into GPU Texture Editor from a Geometry Node Group datablock "
      "(with synced Group Inputs), a scene Object, or a Collection";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  ntype.initfunc = node_init;
  ntype.updatefunc = node_update;
  ntype.draw_buttons = node_draw_buttons;
  ntype.get_compositor_operation = get_compositor_operation;
  ntype.register_operators = node_operators;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_import_geo_cc
