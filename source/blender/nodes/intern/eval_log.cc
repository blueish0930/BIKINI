/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 */

#include "NOD_eval_log.hh"
#include "NOD_geometry_nodes_bundle.hh"
#include "NOD_geometry_nodes_closure.hh"
#include "NOD_geometry_nodes_lazy_function.hh"
#include "NOD_geometry_nodes_list.hh"
#include "NOD_geometry_nodes_viewer_bundles.hh"

#include "BLI_listbase.hh"
#include "BLI_set.hh"
#include "BLI_stack.hh"
#include "BLI_string.hh"
#include "BLI_string_ref.hh"
#include "BLI_string_utf8.hh"

#include "IMB_imbuf.hh"

#include "BKE_anonymous_attribute_id.hh"
#include "BKE_attribute_filters.hh"
#include "BKE_compute_context_cache.hh"
#include "BKE_compute_contexts.hh"
#include "BKE_armature_geometry.hh"
#include "BKE_curve_to_mesh.hh"
#include "BKE_surface_geometry.hh"
#include "BKE_curves.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_geometry_nodes_gizmos_transforms.hh"
#include "BKE_grease_pencil.hh"
#include "BKE_lib_id.hh"
#include "BKE_lib_query.hh"
#include "BKE_mesh.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_socket_value.hh"
#include "BKE_pointcloud.hh"
#include "BKE_report.hh"
#include "BKE_scene.hh"
#include "BKE_scene_runtime.hh"
#include "BKE_type_conversions.hh"
#include "BKE_view3d_runtime.hh"
#include "BKE_volume.hh"
#include "BKE_volume_grid.hh"
#include "BKE_volume_openvdb.hh"
#include "BKE_workspace.hh"

#include "DNA_ID.h"
#include "DNA_grease_pencil_types.h"
#include "DNA_modifier_types.h"
#include "DNA_layer_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"
#include "DNA_screen_types.h"
#include "DNA_space_types.h"
#include "DNA_windowmanager_types.h"

#include "WM_api.hh"

#include "ED_geometry.hh"
#include "ED_node.hh"
#include "ED_viewer_path.hh"

#include "GEO_foreach_geometry.hh"
#include "GEO_join_geometries.hh"
#include "GEO_mesh_copy_selection.hh"

#include "MOD_nodes.hh"

#include "WM_api.hh"

#include "UI_resources.hh"

#include "DEG_depsgraph_query.hh"

namespace blender::nodes::eval_log {

using bke::bNodeTreeZone;
using bke::bNodeTreeZones;
using fn::FieldInput;
using fn::FieldInputs;

GenericValueLog::~GenericValueLog()
{
  this->value.destruct();
}

StringLog::StringLog(StringRef string, LinearAllocator<> &allocator)
{
  /* Avoid logging the entirety of long strings, to avoid unnecessary memory usage. */
  if (string.size() <= 100) {
    this->truncated = false;
    this->value = allocator.copy_string(string);
    return;
  }
  this->truncated = true;
  const char *end = BLI_str_find_prev_char_utf8(string.data() + 100, string.data());
  this->value = allocator.copy_string(StringRef(string.data(), end));
}

FieldInfoLog::FieldInfoLog(const GField &field) : type(field.cpp_type())
{
  const fn::FieldInputsPtr &field_inputs_ptr = field.field_inputs();

  /* Put the deduplicated field inputs into a vector so that they can be sorted below. */
  Vector<std::reference_wrapper<const FieldInput>> field_inputs;
  if (field_inputs_ptr) {
    field_inputs.extend(field_inputs_ptr->inputs.begin(), field_inputs_ptr->inputs.end());
  }

  this->input_tooltips.reserve(field_inputs.size());
  for (const FieldInput &field_input : field_inputs) {
    input_tooltips.append(field_input.socket_inspection_name());
  }
  std::ranges::sort(input_tooltips, [](const std::string &a, const std::string &b) {
    return BLI_strcasecmp_natural(a.c_str(), b.c_str()) < 0;
  });
}

GeometryInfoLog::GeometryInfoLog(const bke::GeometrySet &geometry_set)
{
  this->name = geometry_set.name();

  static std::array all_component_types = {bke::GeometryComponent::Type::Curve,
                                           bke::GeometryComponent::Type::Instance,
                                           bke::GeometryComponent::Type::Mesh,
                                           bke::GeometryComponent::Type::PointCloud,
                                           bke::GeometryComponent::Type::GreasePencil,
                                           bke::GeometryComponent::Type::Armature,
                                           bke::GeometryComponent::Type::Surface,
                                           bke::GeometryComponent::Type::Volume};

  /* Keep track handled attribute names to make sure that we do not return the same name twice.
   * Currently #GeometrySet::attribute_foreach does not do that. Note that this will merge
   * attributes with the same name but different domains or data types on separate components. */
  Set<StringRef> names;

  geometry_set.attribute_foreach(
      all_component_types,
      true,
      [&](const StringRef name,
          const bke::AttributeMetaData &meta_data,
          const bke::GeometryComponent & /*component*/) {
        if (!bke::attribute_name_is_anonymous(name) && names.add(name)) {
          this->attributes.append({name, meta_data.domain, meta_data.data_type});
        }
      });

  for (const bke::GeometryComponent *component : geometry_set.get_components()) {
    this->component_types.append(component->type());
    switch (component->type()) {
      case bke::GeometryComponent::Type::Mesh: {
        const auto &mesh_component = *static_cast<const bke::MeshComponent *>(component);
        MeshInfo &info = this->mesh_info.emplace();
        info.verts_num = mesh_component.attribute_domain_size(bke::AttrDomain::Point);
        info.edges_num = mesh_component.attribute_domain_size(bke::AttrDomain::Edge);
        info.faces_num = mesh_component.attribute_domain_size(bke::AttrDomain::Face);
        break;
      }
      case bke::GeometryComponent::Type::Curve: {
        const auto &curve_component = *static_cast<const bke::CurveComponent *>(component);
        CurveInfo &info = this->curve_info.emplace();
        info.points_num = curve_component.attribute_domain_size(bke::AttrDomain::Point);
        info.splines_num = curve_component.attribute_domain_size(bke::AttrDomain::Curve);
        break;
      }
      case bke::GeometryComponent::Type::PointCloud: {
        const auto &pointcloud_component = *static_cast<const bke::PointCloudComponent *>(
            component);
        PointCloudInfo &info = this->pointcloud_info.emplace();
        info.points_num = pointcloud_component.attribute_domain_size(bke::AttrDomain::Point);
        break;
      }
      case bke::GeometryComponent::Type::Instance: {
        const auto &instances_component = *static_cast<const bke::InstancesComponent *>(component);
        InstancesInfo &info = this->instances_info.emplace();
        info.instances_num = instances_component.attribute_domain_size(bke::AttrDomain::Instance);
        break;
      }
      case bke::GeometryComponent::Type::Edit: {
        const auto &edit_component = *static_cast<const bke::GeometryComponentEditData *>(
            component);
        if (!this->edit_data_info) {
          this->edit_data_info.emplace(EditDataInfo());
        }
        EditDataInfo &info = *this->edit_data_info;
        if (const bke::CurvesEditHints *curve_edit_hints = edit_component.curves_edit_hints_.get())
        {
          info.has_deform_matrices = curve_edit_hints->deform_mats.has_value();
          info.has_deformed_positions = curve_edit_hints->positions().has_value();
        }
        if (const bke::GizmoEditHints *gizmo_edit_hints = edit_component.gizmo_edit_hints_.get()) {
          info.gizmo_transforms_num = gizmo_edit_hints->gizmo_transforms.size();
        }
        break;
      }
      case bke::GeometryComponent::Type::Volume: {
#ifdef WITH_OPENVDB
        const auto &volume_component = *static_cast<const bke::VolumeComponent *>(component);
        if (const Volume *volume = volume_component.get()) {
          VolumeInfo &info = this->volume_info.emplace();
          info.grids.resize(BKE_volume_num_grids(volume));
          for (const int i : IndexRange(BKE_volume_num_grids(volume))) {
            const bke::VolumeGridData *grid = BKE_volume_grid_get(volume, i);
            info.grids[i] = {grid->name(), bke::volume_grid::get_type(*grid)};
          }
        }
#endif /* WITH_OPENVDB */
        break;
      }
      case bke::GeometryComponent::Type::GreasePencil: {
        const auto &grease_pencil_component = *static_cast<const bke::GreasePencilComponent *>(
            component);
        if (const GreasePencil *grease_pencil = grease_pencil_component.get()) {
          GreasePencilInfo &info = this->grease_pencil_info.emplace(GreasePencilInfo());
          info.layers_num = grease_pencil->layers().size();
          Set<StringRef> unique_layer_names;
          for (const bke::greasepencil::Layer *layer : grease_pencil->layers()) {
            const StringRefNull layer_name = layer->name();
            if (unique_layer_names.add(layer_name)) {
              info.layer_names.append(layer_name);
            }
          }
        }
        break;
      }
      case bke::GeometryComponent::Type::Armature: {
        const auto &armature_component = *static_cast<const bke::ArmatureComponent *>(component);
        if (const bke::ArmatureGeometry *armature = armature_component.get()) {
          ArmatureInfo &info = this->armature_info.emplace(ArmatureInfo());
          info.bones_num = armature->bones_num();
        }
        break;
      }
      case bke::GeometryComponent::Type::Surface: {
        const auto &surface_component = *static_cast<const bke::SurfaceComponent *>(component);
        if (const bke::SurfaceGeometry *surface = surface_component.get()) {
          SurfaceInfo &info = this->surface_info.emplace(SurfaceInfo());
          info.surfaces_num = surface->surfaces_num();
          info.control_points_num = surface->control_points_num();
          info.edges_num = surface->edges_num();
        }
        break;
      }
    }
  }
}

#ifdef WITH_OPENVDB
struct GridIsEmptyOp {
  const openvdb::GridBase &base_grid;
  bool result = false;

  template<typename GridType> bool operator()()
  {
    result = static_cast<const GridType &>(base_grid).empty();
    return true;
  }
};
#endif /* WITH_OPENVDB */

GridInfoLog::GridInfoLog(const bke::GVolumeGrid &grid)
{
#ifdef WITH_OPENVDB
  /* Fast path: GPU-resident volume grids (e.g., Pyro Brick Pool) know whether they are empty
   * from their GPU display descriptor without triggering a full CPU OpenVDB readback! */
  if (const std::shared_ptr<const bke::volume_grid::VolumeGpuDisplaySource> gpu_src =
          grid->gpu_display_source())
  {
    bke::volume_grid::VolumeGpuDisplayDesc desc;
    if (gpu_src->get_desc(desc)) {
      this->is_empty = desc.is_empty;
      return;
    }
  }

  bke::VolumeTreeAccessToken token;
  const openvdb::GridBase &vdb_grid = grid->grid(token);
  const VolumeGridType grid_type = bke::volume_grid::get_type(vdb_grid);

  GridIsEmptyOp is_empty_op{vdb_grid};
  if (BKE_volume_grid_type_operation(grid_type, is_empty_op)) {
    this->is_empty = is_empty_op.result;
  }
  else {
    this->is_empty = true;
  }
#else
  UNUSED_VARS(grid);
  this->is_empty = true;
#endif
}

BundleValueLog::BundleValueLog(Vector<Item> items) : items(std::move(items)) {}

ClosureValueLog::ClosureValueLog(Vector<Item> inputs,
                                 Vector<Item> outputs,
                                 const std::optional<ClosureSourceLocation> &source_location,
                                 std::shared_ptr<ClosureEvalLog> eval_log)
    : inputs(std::move(inputs)), outputs(std::move(outputs)), eval_log(std::move(eval_log))
{
  if (source_location) {
    const bNodeTree *tree_eval = source_location->tree;
    const bNodeTree *tree_orig = reinterpret_cast<const bNodeTree *>(
        DEG_get_original_id(&tree_eval->id));
    this->source = Source{tree_orig->id.session_uid,
                          source_location->closure_output_node_id,
                          source_location->compute_context_hash};
  }
}

ListInfoLog::ListInfoLog(const GListPtr &list)
{
  if (!list) {
    this->size = 0;
    return;
  }
  this->size = list->size();
}

ImageInfoLog::ImageInfoLog(const int2 data_size,
                           const int2 display_size,
                           const int2 data_offset,
                           const float2 pixel_size,
                           const float3x3 transformation,
                           const StringRefNull interpolation,
                           const StringRefNull extension_x,
                           const StringRefNull extension_y,
                           const StringRefNull precision)
    : data_size(data_size),
      display_size(display_size),
      data_offset(data_offset),
      pixel_size(pixel_size),
      transformation(transformation),
      interpolation(interpolation),
      extension_x(extension_x),
      extension_y(extension_y),
      precision(precision)
{
}

/* Avoid generating these in every translation unit. */
NodesEvalLog::NodesEvalLog() = default;
NodesEvalLog::~NodesEvalLog() = default;

NodeTreeLogger::NodeTreeLogger() = default;

NodeTreeLogger::~NodeTreeLogger()
{
  for (const NodeTreeLogger::NodeImagePreview &preview : this->node_image_previews) {
    IMB_freeImBuf(preview.image_preview);
  }
}

NodeLog::NodeLog() = default;

NodeLog::~NodeLog()
{
  IMB_freeImBuf(image_preview);
}

NodeTreeLog::NodeTreeLog(NodesEvalLog *root_log,
                         Vector<NodeTreeLogger *> tree_loggers,
                         Vector<NodeTreeLogger *> base_tree_loggers)
    : root_log_(root_log),
      tree_loggers_(std::move(tree_loggers)),
      base_tree_loggers_(std::move(base_tree_loggers))
{
  for (NodeTreeLogger *tree_logger : tree_loggers_) {
    for (const ComputeContextHash &hash : tree_logger->children_hashes) {
      children_hashes_.add(hash);
    }
  }
  for (NodeTreeLogger *tree_logger : base_tree_loggers_) {
    for (const ComputeContextHash &hash : tree_logger->children_hashes) {
      children_hashes_.add(hash);
    }
  }
}

const NodeTreeLogger *NodeTreeLog::first_logger() const
{
  if (!tree_loggers_.is_empty()) {
    return tree_loggers_[0];
  }
  if (!base_tree_loggers_.is_empty()) {
    return base_tree_loggers_[0];
  }
  return nullptr;
}

bool NodeTreeLog::use_base_log_for_node(const int32_t node_id)
{
  if (!evaluated_node_ids_) {
    Set<int32_t> node_ids;
    for (const NodeTreeLogger *tree_logger : tree_loggers_) {
      for (const NodeTreeLogger::NodeExecutionTime &item : tree_logger->node_execution_times) {
        node_ids.add(item.node_id);
      }
      for (const NodeTreeLogger::SocketValueLog &item : tree_logger->output_socket_values) {
        node_ids.add(item.node_id);
      }
      for (const NodeTreeLogger::WarningWithNode &item : tree_logger->node_warnings) {
        node_ids.add(item.node_id);
      }
    }
    evaluated_node_ids_ = std::move(node_ids);
  }
  return !evaluated_node_ids_->contains(node_id);
}

NodeTreeLog::~NodeTreeLog() = default;

void NodeTreeLogger::log_value(const bNode &node, const bNodeSocket &socket, const GPointer value)
{
  const CPPType &type = *value.type();

  auto store_logged_value = [&](destruct_ptr<ValueLog> value_log) {
    auto &socket_values = socket.in_out == SOCK_IN ? this->input_socket_values :
                                                     this->output_socket_values;
    socket_values.append(*this->allocator,
                         {node.identifier, socket.index(), std::move(value_log)});
  };

  auto log_generic_value = [&](const CPPType &type, const void *value) {
    if (!type.is_copy_constructible) {
      return;
    }
    void *buffer = this->allocator->allocate(type);
    type.copy_construct(value, buffer);
    store_logged_value(this->allocator->construct<GenericValueLog>(GMutablePointer{type, buffer}));
  };

  if (type.is<bke::SocketValueVariant>()) {
    bke::SocketValueVariant value_variant = *value.get<bke::SocketValueVariant>();
    if (value_variant.get().is_type<bke::GeometrySet>()) {
      const bke::GeometrySet &geometry = *value_variant.get_if<bke::GeometrySet>();
      store_logged_value(this->allocator->construct<GeometryInfoLog>(geometry));
    }
    else if (value_variant.is_context_dependent_field()) {
      const GField field = value_variant.extract<GField>();
      store_logged_value(this->allocator->construct<FieldInfoLog>(field));
    }
#ifdef WITH_OPENVDB
    else if (value_variant.is_volume_grid()) {
      const bke::GVolumeGrid grid = value_variant.extract<bke::GVolumeGrid>();
      store_logged_value(this->allocator->construct<GridInfoLog>(grid));
    }
#endif
    else if (value_variant.is_list()) {
      const auto list = value_variant.extract<GListPtr>();
      store_logged_value(this->allocator->construct<ListInfoLog>(list));
    }
    else if (value_variant.get().is_type<BundlePtr>()) {
      Vector<BundleValueLog::Item> items;
      if (const BundlePtr bundle = value_variant.extract<BundlePtr>()) {
        for (const auto &item : bundle->items()) {
          if (const BundleItemSocketValue *socket_value = std::get_if<BundleItemSocketValue>(
                  &item.value.value))
          {
            items.append({item.key.ustr(), {socket_value->type}});
          }
          if (const BundleItemInternalValue *internal_value = std::get_if<BundleItemInternalValue>(
                  &item.value.value))
          {
            items.append({item.key.ustr(), {internal_value->value->type_name()}});
          }
        }
      }
      store_logged_value(this->allocator->construct<BundleValueLog>(std::move(items)));
    }
    else if (value_variant.get().is_type<ClosurePtr>()) {
      Vector<ClosureValueLog::Item> inputs;
      Vector<ClosureValueLog::Item> outputs;
      std::optional<ClosureSourceLocation> source_location;
      std::shared_ptr<ClosureEvalLog> eval_log;
      if (const ClosurePtr closure = value_variant.extract<ClosurePtr>()) {
        const ClosureSignature &signature = closure->signature();
        for (const ClosureSignature::Item &item : signature.inputs) {
          inputs.append({item.key, item.type});
        }
        for (const ClosureSignature::Item &item : signature.outputs) {
          outputs.append({item.key, item.type});
        }
        source_location = closure->source_location();
        eval_log = closure->eval_log_ptr();
      }
      store_logged_value(this->allocator->construct<ClosureValueLog>(
          std::move(inputs), std::move(outputs), source_location, eval_log));
    }
    else {
      const GPointer value = value_variant.get();
      const CPPType *value_type = value.type();
      /* Color Ramp / Curve group sockets have no geometry value. Skip them instead of
       * dereferencing an empty variant, which used to abort the whole group. */
      if (value_type == nullptr || value.get() == nullptr) {
        return;
      }
      if (value_type->is<std::string>()) {
        const std::string &string = *value.get<std::string>();
        store_logged_value(this->allocator->construct<StringLog>(string, *this->allocator));
      }
      else {
        log_generic_value(*value_type, value.get());
      }
    }
  }
  else {
    if (type.is<std::string>()) {
      const std::string &string = *value.get<std::string>();
      store_logged_value(this->allocator->construct<StringLog>(string, *this->allocator));
    }
    else {
      log_generic_value(type, value.get());
    }
  }
}

const bke::GeometrySet *ViewerNodeLog::main_geometry() const
{
  main_geometry_cache_mutex_.ensure([&]() {
    for (const Item &item : this->items) {
#ifdef WITH_OPENVDB
      if (item.value.is_volume_grid()) {
        const bke::GVolumeGrid grid = *item.value.get_if<bke::GVolumeGrid>();
        Volume *volume = BKE_id_new_nomain<Volume>(nullptr);
        grid->add_user();
        BKE_volume_grid_add(volume, grid.get());
        main_geometry_cache_ = bke::GeometrySet::from_volume(volume);
        return;
      }
#endif
      if (item.value.is_single() && item.value.get().is_type<bke::GeometrySet>()) {
        main_geometry_cache_ = *item.value.get().get<bke::GeometrySet>();
        return;
      }
    }
  });
  return main_geometry_cache_ ? &*main_geometry_cache_ : nullptr;
}

namespace {
struct GeometryOverlay {
  bke::GeometrySet geometry;
  /** Only used for lines, other overlays don't contain loose edges. */
  float line_width;
};
}  // namespace

/** Retrieve a field from the bundle, converting single values and other types if necessary. */
template<typename T>
static fn::Field<T> lookup_overlay_field(const Bundle &bundle,
                                         const StringRef key,
                                         const T &default_value)
{
  /* Don't use #BundleItemValue::as_socket_value because it converts fields to single values. */
  if (std::optional<bke::SocketValueVariant> value = bundle.lookup<bke::SocketValueVariant>(
          *BundleKey::from_str(key)))
  {
    if (const fn::Field<T> *field = value->try_convert<fn::Field<T>>()) {
      return *field;
    }
  }
  return fn::Field<T>(default_value);
}

/** Avoid propagating attributes that aren't used for drawing the overlay. */
static auto overlay_attribute_filter()
{
  return bke::AttributeFilterFromFunc([](const StringRef name) {
    if (ELEM(name, "position", ".edge_verts", ".viewer")) {
      return bke::AttributeFilter::Result::Process;
    }
    return bke::AttributeFilter::Result::AllowSkip;
  });
}

/** Keep only mesh faces, with the color stored in the ".viewer" attribute. */
static void prepare_faces_overlay(bke::GeometrySet &geometry,
                                  const fn::Field<ColorGeometry4f> &color)
{
  const auto attribute_filter = overlay_attribute_filter();
  geometry::foreach_real_geometry(geometry, [&](bke::GeometrySet &geometry) {
    geometry.keep_only({bke::GeometryComponent::Type::Mesh});
    if (!geometry.has_mesh()) {
      return;
    }
    bke::MeshComponent &component = geometry.get_component_for_write<bke::MeshComponent>();
    const bke::AttrDomain domain =
        bke::try_detect_field_domain(component, color).value_or(bke::AttrDomain::Point);
    bke::try_capture_field_on_geometry(component, ".viewer", domain, color);

    const Mesh &mesh = *component.get();
    const IndexMask &loose_edges = mesh.loose_edges();
    if (loose_edges.is_empty()) {
      return;
    }
    /* Remove loose edges so that they aren't drawn as lines. */
    Array<bool> selection(mesh.edges_num, true);
    index_mask::masked_fill(selection.as_mutable_span(), false, loose_edges);
    const std::optional<Mesh *> result = geometry::mesh_copy_selection(
        mesh, VArray<bool>::from_span(selection), bke::AttrDomain::Edge, attribute_filter);
    if (!result) {
      return;
    }
    geometry.replace_mesh(*result);
  });
}

/**
 * Convert mesh edges and curves to a mesh with only loose edges, with the color stored in the
 * ".viewer" attribute.
 */
static void prepare_lines_overlay(bke::GeometrySet &geometry,
                                  const fn::Field<ColorGeometry4f> &color)
{
  const auto attribute_filter = overlay_attribute_filter();
  geometry::foreach_real_geometry(geometry, [&](bke::GeometrySet &geometry) {
    if (geometry.has_mesh()) {
      bke::MeshComponent &component = geometry.get_component_for_write<bke::MeshComponent>();
      /* Face and corner values are interpolated to edges before the faces are removed. */
      const bke::AttrDomain domain = bke::try_detect_field_domain(component, color) ==
                                             bke::AttrDomain::Point ?
                                         bke::AttrDomain::Point :
                                         bke::AttrDomain::Edge;
      bke::try_capture_field_on_geometry(component, ".viewer", domain, color);
      const Mesh &mesh = *component.get();
      if (const std::optional<Mesh *> wire_mesh = geometry::mesh_copy_selection_keep_edges(
              mesh,
              VArray<bool>::from_single(false, mesh.faces_num),
              bke::AttrDomain::Face,
              attribute_filter))
      {
        geometry.replace_mesh(*wire_mesh);
      }
    }
    if (geometry.has_curves()) {
      bke::CurveComponent &component = geometry.get_component_for_write<bke::CurveComponent>();
      const bke::AttrDomain domain = bke::try_detect_field_domain(component, color) ==
                                             bke::AttrDomain::Curve ?
                                         bke::AttrDomain::Curve :
                                         bke::AttrDomain::Point;
      bke::try_capture_field_on_geometry(component, ".viewer", domain, color);
      /* Convert curves to loose edges as a simple way to share the mesh shader without the
       * complexity of GPU evaluated curves, etc. That could be supported eventually though. */
      Mesh *wire_mesh = bke::curve_to_wire_mesh(component.get()->geometry.wrap(),
                                                attribute_filter);
      if (geometry.has_mesh()) {
        bke::GeometrySet mesh_geometry = geometry;
        mesh_geometry.keep_only({bke::GeometryComponent::Type::Mesh});
        bke::GeometrySet joined = geometry::join_geometries(
            {std::move(mesh_geometry), bke::GeometrySet::from_mesh(wire_mesh)}, attribute_filter);
        geometry.replace_mesh(joined.get_component_for_write<bke::MeshComponent>().release());
      }
      else {
        geometry.replace_mesh(wire_mesh);
      }
    }
    geometry.keep_only({bke::GeometryComponent::Type::Mesh});
  });
}

/**
 * Create a point cloud with the component's point positions, with the color stored in the
 * ".viewer" attribute and the radius in pixels in the ".viewer_radius" attribute.
 */
static PointCloud *overlay_points_from_component(const bke::GeometryComponent &component,
                                                 const fn::Field<ColorGeometry4f> &color,
                                                 const fn::Field<float> &radius)
{
  const auto attribute_filter = overlay_attribute_filter();
  const bke::AttributeAccessor src_attributes = *component.attributes();
  const int points_num = src_attributes.domain_size(bke::AttrDomain::Point);
  if (points_num == 0) {
    return nullptr;
  }
  PointCloud *pointcloud = bke::pointcloud_new_no_attributes(PointCloudType::Points, points_num);
  bke::MutableAttributeAccessor dst_attributes = pointcloud->attributes_for_write();
  /* Share the positions with the source geometry. */
  bke::copy_attributes(src_attributes,
                       bke::AttrDomain::Point,
                       bke::AttrDomain::Point,
                       attribute_filter,
                       dst_attributes);

  bke::try_capture_fields_on_geometry(dst_attributes,
                                      bke::PointCloudFieldContext{*pointcloud},
                                      {".viewer", ".viewer_radius"},
                                      bke::AttrDomain::Point,
                                      fn::Field<bool>(true),
                                      {color, radius});
  return pointcloud;
}

/** Convert the points of meshes, curves and point clouds to point clouds. */
static void prepare_points_overlay(bke::GeometrySet &geometry,
                                   const fn::Field<ColorGeometry4f> &color,
                                   const fn::Field<float> &radius)
{
  const auto attribute_filter = overlay_attribute_filter();
  geometry::foreach_real_geometry(geometry, [&](bke::GeometrySet &geometry) {
    Vector<bke::GeometrySet> point_geometries;
    for (const bke::GeometryComponent::Type type : {bke::GeometryComponent::Type::Mesh,
                                                    bke::GeometryComponent::Type::Curve,
                                                    bke::GeometryComponent::Type::PointCloud})
    {
      if (const bke::GeometryComponent *component = geometry.get_component(type)) {
        if (PointCloud *pointcloud = overlay_points_from_component(*component, color, radius)) {
          point_geometries.append(bke::GeometrySet::from_pointcloud(pointcloud));
        }
      }
    }
    geometry = geometry::join_geometries(point_geometries, attribute_filter);
  });
}

static bool is_geometry_overlay_bundle_type(const StringRef type)
{
  using namespace viewer_bundles;
  return ELEM(type,
              View3DFacesOverlayBundle::name,
              View3DLinesOverlayBundle::name,
              View3DPointsOverlayBundle::name);
}

static void add_geometry_overlay(const Bundle &bundle, Vector<GeometryOverlay> &r_overlays)
{
  using namespace viewer_bundles;
  const bke::GeometrySet *geometry = bundle.lookup_ptr<bke::GeometrySet>(
      *BundleKey::from_str("geometry"));
  if (!geometry) {
    return;
  }
  bke::GeometrySet overlay_geometry = *geometry;
  float line_width = 0.0f;
  if (bundle.type() == View3DFacesOverlayBundle::name) {
    prepare_faces_overlay(
        overlay_geometry,
        lookup_overlay_field(bundle, "color", View3DFacesOverlayBundle::default_color));
  }
  else if (bundle.type() == View3DLinesOverlayBundle::name) {
    prepare_lines_overlay(
        overlay_geometry,
        lookup_overlay_field(bundle, "color", View3DLinesOverlayBundle::default_color));
    line_width = bundle.lookup<float>(*BundleKey::from_str("width"))
                     .value_or(View3DLinesOverlayBundle::default_line_width);
  }
  else if (bundle.type() == View3DPointsOverlayBundle::name) {
    prepare_points_overlay(
        overlay_geometry,
        lookup_overlay_field(bundle, "color", View3DPointsOverlayBundle::default_color),
        lookup_overlay_field(bundle, "radius", View3DPointsOverlayBundle::default_radius));
  }
  r_overlays.append({std::move(overlay_geometry), line_width});
}

static void gather_geometry_overlays(const Bundle &bundle, Vector<GeometryOverlay> &r_overlays)
{
  if (const std::optional<StringRef> type = bundle.type()) {
    if (is_geometry_overlay_bundle_type(*type)) {
      add_geometry_overlay(bundle, r_overlays);
    }
    return;
  }
  for (const StringRef path :
       gather_bundle_paths_by_bundle_type(bundle, is_geometry_overlay_bundle_type))
  {
    add_geometry_overlay(**bundle.lookup_path_ptr<BundlePtr>(path), r_overlays);
  }
}

const bke::GeometrySet *ViewerNodeLog::overlay_geometry() const
{
  overlay_geometry_cache_mutex_.ensure([&]() {
    Vector<GeometryOverlay> overlays;
    for (const Item &item : this->items) {
      if (const BundlePtr *bundle = item.value.get_if<BundlePtr>()) {
        if (*bundle) {
          gather_geometry_overlays(**bundle, overlays);
        }
      }
    }
    if (overlays.is_empty()) {
      return;
    }
    /* Always use a separate instance for each bundle, so that the overlay engine can retrieve the
     * bundle's settings from instance attributes with #DupliObject::preview_instance_index. */
    bke::Instances *instances = new bke::Instances();
    instances->resize(overlays.size());
    MutableSpan<int> handles = instances->reference_handles_for_write();
    instances->transforms_for_write().fill(float4x4::identity());
    for (const int i : overlays.index_range()) {
      handles[i] = instances->add_new_reference(
          bke::InstanceReference(std::move(overlays[i].geometry)));
    }
    bke::MutableAttributeAccessor attributes = instances->attributes_for_write();
    bke::SpanAttributeWriter line_widths = attributes.lookup_or_add_for_write_only_span<float>(
        viewer_bundles::View3DLinesOverlayBundle::line_width_instance_attribute_name,
        bke::AttrDomain::Instance);
    for (const int i : overlays.index_range()) {
      line_widths.span[i] = overlays[i].line_width;
    }
    line_widths.finish();
    overlay_geometry_cache_ = bke::GeometrySet::from_instances(instances);
  });
  return overlay_geometry_cache_ ? &*overlay_geometry_cache_ : nullptr;
}

void NodeTreeLog::ensure_node_warnings(const NodesModifierData &nmd)
{
  if (reduced_node_warnings_) {
    return;
  }
  if (!nmd.node_group || ID_MISSING(nmd.node_group)) {
    reduced_node_warnings_ = true;
    return;
  }
  Map<uint32_t, const bNodeTree *> map;
  BKE_library_foreach_ID_link(
      nullptr,
      &nmd.node_group->id,
      [&](LibraryIDLinkCallbackData *cb_data) {
        if (ID *id = *cb_data->id_pointer) {
          if (GS(id->name) == ID_NT) {
            const bNodeTree *tree = reinterpret_cast<const bNodeTree *>(id);
            map.add(id->session_uid, tree);
          }
        }
        return IDWALK_RET_NOP;
      },
      nullptr,
      IDWALK_READONLY | IDWALK_RECURSE);
  this->ensure_node_warnings(map);
}

void NodeTreeLog::ensure_node_warnings(const Main &bmain)
{
  if (reduced_node_warnings_) {
    return;
  }
  Map<uint32_t, const bNodeTree *> map;
  FOREACH_NODETREE_BEGIN (const_cast<Main *>(&bmain), tree, id) {
    map.add_new(tree->id.session_uid, tree);
  }
  FOREACH_NODETREE_END;
  this->ensure_node_warnings(map);
}

void NodeTreeLog::ensure_node_warnings(
    const Map<uint32_t, const bNodeTree *> &orig_tree_by_session_uid)
{
  if (reduced_node_warnings_) {
    return;
  }
  const NodeTreeLogger *first_logger = this->first_logger();
  if (first_logger == nullptr) {
    return;
  }
  const std::optional<uint32_t> tree_uid = first_logger->tree_orig_session_uid;
  const bNodeTree *tree = tree_uid ? orig_tree_by_session_uid.lookup_default(*tree_uid, nullptr) :
                                     nullptr;

  auto add_warning = [&](const NodeTreeLogger::WarningWithNode &warning) {
    NodeWarningPropagation propagation = NODE_WARNING_PROPAGATION_ALL;
    if (tree) {
      if (const bNode *node = tree->node_by_id(warning.node_id)) {
        propagation = node->warning_propagation;
      }
    }
    this->lookup_or_add_node_log(warning.node_id).warnings.add(warning.warning);
    if (warning_is_propagated(propagation, warning.warning.type)) {
      this->all_warnings.add(warning.warning);
    }
  };
  for (NodeTreeLogger *tree_logger : tree_loggers_) {
    for (const NodeTreeLogger::WarningWithNode &warning : tree_logger->node_warnings) {
      add_warning(warning);
    }
  }
  for (NodeTreeLogger *tree_logger : base_tree_loggers_) {
    for (const NodeTreeLogger::WarningWithNode &warning : tree_logger->node_warnings) {
      if (this->use_base_log_for_node(warning.node_id)) {
        add_warning(warning);
      }
    }
  }
  for (const ComputeContextHash &child_hash : children_hashes_) {
    NodeTreeLog &child_log = root_log_->get_tree_log(child_hash);
    if (child_log.first_logger() == nullptr) {
      continue;
    }
    const NodeTreeLogger &first_child_logger = *child_log.first_logger();
    NodeWarningPropagation propagation = NODE_WARNING_PROPAGATION_ALL;
    const std::optional<int32_t> &caller_node_id = first_child_logger.parent_node_id;
    if (tree && caller_node_id) {
      if (const bNode *caller_node = tree->node_by_id(*caller_node_id)) {
        propagation = caller_node->warning_propagation;
      }
    }
    child_log.ensure_node_warnings(orig_tree_by_session_uid);
    if (caller_node_id.has_value()) {
      this->lookup_or_add_node_log(*caller_node_id).warnings.add_multiple(child_log.all_warnings);
    }
    for (const NodeWarning &warning : child_log.all_warnings) {
      if (warning_is_propagated(propagation, warning.type)) {
        this->all_warnings.add(warning);
        continue;
      }
    }
  }
  reduced_node_warnings_ = true;
}

void NodeTreeLog::ensure_execution_times()
{
  if (reduced_execution_times_) {
    return;
  }
  auto accumulate = [&](const NodeTreeLogger::NodeExecutionTime &timings) {
    NodeLog &log = this->lookup_or_add_node_log(timings.node_id);
    log.execution_time += timings.end - timings.start;
    if (timings.gpu_ns >= 0) {
      log.gpu_time = log.gpu_time.value_or(std::chrono::nanoseconds(0)) +
                     std::chrono::nanoseconds(timings.gpu_ns);
    }
  };
  for (NodeTreeLogger *tree_logger : tree_loggers_) {
    for (const NodeTreeLogger::NodeExecutionTime &timings : tree_logger->node_execution_times) {
      accumulate(timings);
    }
    for (const int32_t node_id : tree_logger->cache_hit_node_ids) {
      this->lookup_or_add_node_log(node_id).from_cache = true;
    }
    /* Frozen overlay wins: Repeat's first 900ms cook must not be replaced by a later 60ms
     * wrapper re-run in the summed live samples. */
    for (const NodeTreeLogger::NodeExecutionTime &frozen : tree_logger->frozen_overlay_times) {
      NodeLog &node_log = this->lookup_or_add_node_log(frozen.node_id);
      node_log.execution_time = frozen.end - frozen.start;
      node_log.from_cache = true;
    }
    this->execution_time += tree_logger->execution_time;
  }
  if (!base_tree_loggers_.is_empty()) {
    std::chrono::nanoseconds base_execution_time{};
    for (NodeTreeLogger *tree_logger : base_tree_loggers_) {
      for (const NodeTreeLogger::NodeExecutionTime &timings : tree_logger->node_execution_times) {
        if (this->use_base_log_for_node(timings.node_id)) {
          accumulate(timings);
        }
      }
      for (const int32_t node_id : tree_logger->cache_hit_node_ids) {
        if (this->use_base_log_for_node(node_id)) {
          this->lookup_or_add_node_log(node_id).from_cache = true;
        }
      }
      base_execution_time += tree_logger->execution_time;
    }
    if (!root_log_->use_latest_tree_execution_time_ || this->execution_time.count() == 0) {
      this->execution_time = base_execution_time;
    }
    for (NodeTreeLogger *tree_logger : base_tree_loggers_) {
      for (const NodeTreeLogger::NodeExecutionTime &frozen : tree_logger->frozen_overlay_times) {
        if (this->use_base_log_for_node(frozen.node_id)) {
          NodeLog &node_log = this->lookup_or_add_node_log(frozen.node_id);
          node_log.execution_time = frozen.end - frozen.start;
          node_log.from_cache = true;
        }
      }
    }
  }
  reduced_execution_times_ = true;
}

void NodeTreeLog::ensure_socket_values()
{
  if (reduced_socket_values_) {
    return;
  }
  auto add_values = [&](const NodeTreeLogger &tree_logger) {
    for (const NodeTreeLogger::SocketValueLog &value_log_data : tree_logger.input_socket_values) {
      this->lookup_or_add_node_log(value_log_data.node_id)
          .input_values_.add(value_log_data.socket_index, value_log_data.value.get());
    }
    for (const NodeTreeLogger::SocketValueLog &value_log_data : tree_logger.output_socket_values) {
      this->lookup_or_add_node_log(value_log_data.node_id)
          .output_values_.add(value_log_data.socket_index, value_log_data.value.get());
    }
  };
  for (NodeTreeLogger *tree_logger : tree_loggers_) {
    add_values(*tree_logger);
  }
  /* The first value of a socket is kept, so these only fill in what is missing. */
  for (NodeTreeLogger *tree_logger : base_tree_loggers_) {
    add_values(*tree_logger);
  }
  reduced_socket_values_ = true;
}

void NodeTreeLog::ensure_viewer_node_logs()
{
  if (reduced_viewer_node_logs_) {
    return;
  }
  for (NodeTreeLogger *tree_logger : tree_loggers_) {
    for (const NodeTreeLogger::ViewerNodeLogWithNode &viewer_log : tree_logger->viewer_node_logs) {
      this->viewer_node_logs.add(viewer_log.node_id, viewer_log.viewer_log.get());
    }
  }
  reduced_viewer_node_logs_ = true;
}

void NodeTreeLog::ensure_guide_geometry_node_logs()
{
  if (reduced_guide_geometry_node_logs_) {
    return;
  }
  for (NodeTreeLogger *tree_logger : tree_loggers_) {
    for (const NodeTreeLogger::GuideGeometryNodeLogWithNode &guide_log :
         tree_logger->guide_geometry_node_logs)
    {
      this->guide_geometry_node_logs.add(guide_log.node_id, guide_log.guide_log.get());
    }
  }
  reduced_guide_geometry_node_logs_ = true;
}

void NodeTreeLog::ensure_existing_attributes()
{
  if (reduced_existing_attributes_) {
    return;
  }
  this->ensure_socket_values();

  auto handle_value_log = [&](const ValueLog &value_log) {
    const GeometryInfoLog *geo_log = dynamic_cast<const GeometryInfoLog *>(&value_log);
    if (geo_log == nullptr) {
      return;
    }
    for (const GeometryAttributeInfo &attribute : geo_log->attributes) {
      this->existing_attributes.append(&attribute);
    }
  };

  for (const destruct_ptr<NodeLog> &node_log : this->nodes.values()) {
    for (const ValueLog *value_log : node_log->input_values_.values()) {
      handle_value_log(*value_log);
    }
    for (const ValueLog *value_log : node_log->output_values_.values()) {
      handle_value_log(*value_log);
    }
  }
  reduced_existing_attributes_ = true;
}

void NodeTreeLog::ensure_used_named_attributes()
{
  if (reduced_used_named_attributes_) {
    return;
  }

  auto add_attribute = [&](const int32_t node_id,
                           const StringRefNull attribute_name,
                           const NamedAttributeUsage &usage) {
    this->lookup_or_add_node_log(node_id).used_named_attributes.lookup_or_add(attribute_name,
                                                                              usage) |= usage;
    this->used_named_attributes.lookup_or_add_as(attribute_name, usage) |= usage;
  };

  for (NodeTreeLogger *tree_logger : tree_loggers_) {
    for (const NodeTreeLogger::AttributeUsageWithNode &item : tree_logger->used_named_attributes) {
      add_attribute(item.node_id, item.attribute_name, item.usage);
    }
  }
  for (NodeTreeLogger *tree_logger : base_tree_loggers_) {
    for (const NodeTreeLogger::AttributeUsageWithNode &item : tree_logger->used_named_attributes) {
      if (this->use_base_log_for_node(item.node_id)) {
        add_attribute(item.node_id, item.attribute_name, item.usage);
      }
    }
  }
  for (const ComputeContextHash &child_hash : children_hashes_) {
    NodeTreeLog &child_log = root_log_->get_tree_log(child_hash);
    if (child_log.first_logger() == nullptr) {
      continue;
    }
    child_log.ensure_used_named_attributes();
    if (const std::optional<int32_t> &parent_node_id = child_log.first_logger()->parent_node_id) {
      for (const auto item : child_log.used_named_attributes.items()) {
        add_attribute(*parent_node_id, item.key, item.value);
      }
    }
  }
  reduced_used_named_attributes_ = true;
}

void NodeTreeLog::ensure_debug_messages()
{
  if (reduced_debug_messages_) {
    return;
  }
  for (NodeTreeLogger *tree_logger : tree_loggers_) {
    for (const NodeTreeLogger::DebugMessage &debug_message : tree_logger->debug_messages) {
      this->lookup_or_add_node_log(debug_message.node_id)
          .debug_messages.append(debug_message.message);
    }
  }
  for (NodeTreeLogger *tree_logger : base_tree_loggers_) {
    for (const NodeTreeLogger::DebugMessage &debug_message : tree_logger->debug_messages) {
      if (this->use_base_log_for_node(debug_message.node_id)) {
        this->lookup_or_add_node_log(debug_message.node_id)
            .debug_messages.append(debug_message.message);
      }
    }
  }
  reduced_debug_messages_ = true;
}

void NodeTreeLog::ensure_evaluated_gizmo_nodes()
{
  if (reduced_evaluated_gizmo_nodes_) {
    return;
  }
  for (const NodeTreeLogger *tree_logger : tree_loggers_) {
    for (const NodeTreeLogger::EvaluatedGizmoNode &evaluated_gizmo :
         tree_logger->evaluated_gizmo_nodes)
    {
      this->evaluated_gizmo_nodes.add(evaluated_gizmo.node_id);
    }
  }

  reduced_evaluated_gizmo_nodes_ = true;
}

void NodeTreeLog::ensure_layer_names()
{
  if (reduced_layer_names_) {
    return;
  }

  this->ensure_socket_values();

  auto handle_value_log = [&](const ValueLog &value_log) {
    const GeometryInfoLog *geo_log = dynamic_cast<const GeometryInfoLog *>(&value_log);
    if (geo_log == nullptr || !geo_log->grease_pencil_info.has_value()) {
      return;
    }
    for (const std::string &name : geo_log->grease_pencil_info->layer_names) {
      this->all_layer_names.append(name);
    }
  };

  for (const destruct_ptr<NodeLog> &node_log : this->nodes.values()) {
    for (const ValueLog *value_log : node_log->input_values_.values()) {
      handle_value_log(*value_log);
    }
    for (const ValueLog *value_log : node_log->output_values_.values()) {
      handle_value_log(*value_log);
    }
  }

  reduced_layer_names_ = true;
}

void NodeTreeLog::ensure_node_image_previews()
{
  if (reduced_node_image_previews_) {
    return;
  }

  for (NodeTreeLogger *tree_logger : tree_loggers_) {
    for (const NodeTreeLogger::NodeImagePreview &preview : tree_logger->node_image_previews) {
      IMB_refImBuf(preview.image_preview);
      this->lookup_or_add_node_log(preview.node_id).image_preview = preview.image_preview;
    }
  }
  for (NodeTreeLogger *tree_logger : base_tree_loggers_) {
    for (const NodeTreeLogger::NodeImagePreview &preview : tree_logger->node_image_previews) {
      NodeLog &node_log = this->lookup_or_add_node_log(preview.node_id);
      if (node_log.image_preview == nullptr) {
        IMB_refImBuf(preview.image_preview);
        node_log.image_preview = preview.image_preview;
      }
    }
  }

  reduced_node_image_previews_ = true;
}

std::optional<int32_t> NodeTreeLog::caller_node_id() const
{
  for (const NodeTreeLogger *logger : tree_loggers_) {
    if (logger->parent_node_id) {
      return logger->parent_node_id;
    }
  }
  for (const NodeTreeLogger *logger : base_tree_loggers_) {
    if (logger->parent_node_id) {
      return logger->parent_node_id;
    }
  }
  return std::nullopt;
}

std::optional<uint32_t> NodeTreeLog::tree_session_uid() const
{
  for (const NodeTreeLogger *logger : tree_loggers_) {
    if (logger->tree_orig_session_uid) {
      return logger->tree_orig_session_uid;
    }
  }
  for (const NodeTreeLogger *logger : base_tree_loggers_) {
    if (logger->tree_orig_session_uid) {
      return logger->tree_orig_session_uid;
    }
  }
  return std::nullopt;
}

void NodeTreeLog::add_child_context_hashes(const NodeTreeLog &other)
{
  for (const ComputeContextHash &hash : other.children_hashes_) {
    children_hashes_.add(hash);
  }
}

void NodeTreeLog::foreach_child_context_hash(const FunctionRef<void(ComputeContextHash)> fn) const
{
  for (const ComputeContextHash &hash : children_hashes_) {
    fn(hash);
  }
}

NodeLog *NodeTreeLog::find_node_log(const int32_t identifier) const
{
  const destruct_ptr<NodeLog> *node_log = this->nodes.lookup_ptr(identifier);
  if (!node_log) {
    return nullptr;
  }
  return node_log->get();
}

NodeLog &NodeTreeLog::lookup_or_add_node_log(const int32_t identifier)
{
  destruct_ptr<NodeLog> &node_log = this->nodes.lookup_or_add_cb(
      identifier, [&]() { return this->allocator_.construct<NodeLog>(); });
  return *node_log.get();
}

ValueLog *NodeTreeLog::find_socket_value_log(const bNodeSocket &query_socket)
{
  /**
   * Geometry nodes does not log values for every socket. That would produce a lot of redundant
   * data, because often many linked sockets have the same value. To find the logged value for a
   * socket one might have to look at linked sockets as well.
   */

  BLI_assert(reduced_socket_values_);
  if (query_socket.is_multi_input()) {
    /* Not supported currently. */
    return nullptr;
  }

  Set<const bNodeSocket *> added_sockets;
  Stack<const bNodeSocket *> sockets_to_check;
  sockets_to_check.push(&query_socket);
  added_sockets.add(&query_socket);
  const bNodeTree &tree = query_socket.owner_tree();

  while (!sockets_to_check.is_empty()) {
    const bNodeSocket &socket = *sockets_to_check.pop();
    const bNode &node = socket.owner_node();
    if (NodeLog *node_log = this->find_node_log(node.identifier)) {
      ValueLog *value_log = socket.is_input() ?
                                node_log->input_values_.lookup_default(socket.index(), nullptr) :
                                node_log->output_values_.lookup_default(socket.index(), nullptr);
      if (value_log != nullptr) {
        return value_log;
      }
    }

    if (socket.is_input()) {
      const Span<const bNodeLink *> links = socket.directly_linked_links();
      for (const bNodeLink *link : links) {
        if (link == nullptr || link->fromsock == nullptr) {
          continue;
        }
        const bNodeSocket &from_socket = *link->fromsock;
        if (added_sockets.add(&from_socket)) {
          sockets_to_check.push(&from_socket);
        }
      }
    }
    else {
      if (node.is_reroute()) {
        if (node.runtime == nullptr || node.runtime->inputs.is_empty() ||
            node.runtime->inputs[0] == nullptr)
        {
          continue;
        }
        const bNodeSocket &input_socket = *node.runtime->inputs[0];
        if (added_sockets.add(&input_socket)) {
          sockets_to_check.push(&input_socket);
        }
        const Span<const bNodeLink *> links = input_socket.directly_linked_links();
        for (const bNodeLink *link : links) {
          if (link == nullptr || link->fromsock == nullptr) {
            continue;
          }
          const bNodeSocket &from_socket = *link->fromsock;
          if (added_sockets.add(&from_socket)) {
            sockets_to_check.push(&from_socket);
          }
        }
      }
      else if (node.is_muted()) {
        if (const bNodeSocket *input_socket = socket.internal_link_input()) {
          if (added_sockets.add(input_socket)) {
            sockets_to_check.push(input_socket);
          }
          const Span<const bNodeLink *> links = input_socket->directly_linked_links();
          for (const bNodeLink *link : links) {
            if (link == nullptr || link->fromsock == nullptr) {
              continue;
            }
            const bNodeSocket &from_socket = *link->fromsock;
            if (added_sockets.add(&from_socket)) {
              sockets_to_check.push(&from_socket);
            }
          }
        }
      }
      else if (node.is_group_input()) {
        const int index = socket.index();
        /* Check if the value is stored for any other group input node.
         * After group-make / split, Group Input nodes can have different socket counts. */
        for (const bNode *other_group_input : tree.group_input_nodes()) {
          if (other_group_input == nullptr || other_group_input->runtime == nullptr) {
            continue;
          }
          const Span<bNodeSocket *> outputs = other_group_input->runtime->outputs;
          if (!outputs.index_range().contains(index) || outputs[index] == nullptr) {
            continue;
          }
          const bNodeSocket &other_socket = *outputs[index];
          if (added_sockets.add(&other_socket)) {
            sockets_to_check.push(&other_socket);
          }
        }
      }
    }
  }

  return nullptr;
}

bool NodeTreeLog::try_convert_primitive_socket_value(const GenericValueLog &value_log,
                                                     const CPPType &dst_type,
                                                     void *dst)
{
  const void *src_value = value_log.value.get();
  if (!src_value) {
    return false;
  }
  const bke::DataTypeConversions &conversions = bke::get_implicit_type_conversions();
  const CPPType &src_type = *value_log.value.type();
  if (!conversions.is_convertible(src_type, dst_type) && src_type != dst_type) {
    return false;
  }
  dst_type.destruct(dst);
  conversions.convert_to_uninitialized(src_type, dst_type, src_value, dst);
  return true;
}

static std::optional<uint32_t> get_original_session_uid(const ID *id)
{
  if (!id) {
    return {};
  }
  if (DEG_is_original(id)) {
    return id->session_uid;
  }
  if (const ID *id_orig = DEG_get_original(id)) {
    return id_orig->session_uid;
  }
  return {};
}

NodeTreeLogger &NodesEvalLog::get_local_tree_logger(const ComputeContext &compute_context)
{
  LocalData &local_data = data_per_thread_.local();
  Map<ComputeContextHash, destruct_ptr<NodeTreeLogger>> &local_tree_loggers =
      local_data.tree_logger_by_context;
  destruct_ptr<NodeTreeLogger> &tree_logger_ptr = local_tree_loggers.lookup_or_add_default(
      compute_context.hash());
  if (tree_logger_ptr) {
    return *tree_logger_ptr;
  }
  tree_logger_ptr = local_data.allocator.construct<NodeTreeLogger>();
  NodeTreeLogger &tree_logger = *tree_logger_ptr;
  tree_logger.allocator = &local_data.allocator;
  const ComputeContext *parent_compute_context = compute_context.parent();
  std::optional<uint32_t> parent_tree_session_uid;
  if (parent_compute_context != nullptr) {
    tree_logger.parent_hash = parent_compute_context->hash();
    NodeTreeLogger &parent_logger = this->get_local_tree_logger(*parent_compute_context);
    parent_logger.children_hashes.append(compute_context.hash());
    parent_tree_session_uid = parent_logger.tree_orig_session_uid;
  }
  if (const auto *context = dynamic_cast<const bke::GroupNodeComputeContext *>(&compute_context)) {
    tree_logger.parent_node_id.emplace(context->node_id());
    if (const bNode *caller_node = context->node()) {
      tree_logger.tree_orig_session_uid = get_original_session_uid(caller_node->id);
    }
  }
  else if (const auto *context = dynamic_cast<const bke::RepeatZoneComputeContext *>(
               &compute_context))
  {
    tree_logger.parent_node_id.emplace(context->output_node_id());
    tree_logger.tree_orig_session_uid = parent_tree_session_uid;
  }
  else if (const auto *context =
               dynamic_cast<const bke::ForeachGeometryElementZoneComputeContext *>(
                   &compute_context))
  {
    tree_logger.parent_node_id.emplace(context->output_node_id());
    tree_logger.tree_orig_session_uid = parent_tree_session_uid;
  }
  else if (const auto *context = dynamic_cast<const bke::SimulationZoneComputeContext *>(
               &compute_context))
  {
    tree_logger.parent_node_id.emplace(context->output_node_id());
    tree_logger.tree_orig_session_uid = parent_tree_session_uid;
  }
  else if (const auto *context = dynamic_cast<const bke::EvaluateClosureComputeContext *>(
               &compute_context))
  {
    tree_logger.parent_node_id.emplace(context->node_id());
    const std::optional<nodes::ClosureSourceLocation> &location =
        context->closure_source_location();
    if (location.has_value()) {
      if (location->tree->runtime->self_geometry_nodes_lazy_function_graph_info) {
        tree_logger.tree_orig_session_uid =
            location->tree->runtime->self_geometry_nodes_lazy_function_graph_info
                ->original_tree_session_uid;
      }
      else {
        tree_logger.tree_orig_session_uid = get_original_session_uid(
            id_cast<const ID *>(location->tree));
      }
    }
  }
  else if (const auto *context = dynamic_cast<const bke::GeometryNodesModifierComputeContext *>(
               &compute_context))
  {
    if (const NodesModifierData *nmd = context->nmd()) {
      tree_logger.tree_orig_session_uid = get_original_session_uid(
          reinterpret_cast<const ID *>(nmd->node_group));
    }
  }
  else if (const auto *context = dynamic_cast<const bke::SceneCompositorEffectComputeContext *>(
               &compute_context))
  {
    tree_logger.tree_orig_session_uid = get_original_session_uid(
        reinterpret_cast<const ID *>(context->effect().node_group));
  }
  else if (const auto *context = dynamic_cast<const bke::OperatorComputeContext *>(
               &compute_context))
  {
    if (const bNodeTree *tree = context->tree()) {
      tree_logger.tree_orig_session_uid = tree->id.session_uid;
    }
  }
  return tree_logger;
}

NodeTreeLog &NodesEvalLog::get_tree_log(const ComputeContextHash &compute_context_hash)
{
  NodeTreeLog &reduced_tree_log = *tree_logs_.lookup_or_add_cb(compute_context_hash, [&]() {
    auto find_loggers = [&](NodesEvalLog &log) {
      Vector<NodeTreeLogger *> tree_logs;
      for (LocalData &local_data : log.data_per_thread_) {
        destruct_ptr<NodeTreeLogger> *tree_log = local_data.tree_logger_by_context.lookup_ptr(
            compute_context_hash);
        if (tree_log != nullptr) {
          tree_logs.append(tree_log->get());
        }
      }
      return tree_logs;
    };
    Vector<NodeTreeLogger *> base_loggers;
    if (base_log_) {
      base_loggers = find_loggers(*base_log_);
    }
    if (inspection_overlay_ && inspection_overlay_contexts_.contains(compute_context_hash)) {
      /* Values come from the call that was evaluated alone. Nested recursive calls were not
       * executed there, so they are only known from the full evaluation. */
      auto tree_log = std::make_unique<NodeTreeLog>(this, find_loggers(*inspection_overlay_));
      const NodeTreeLog full_tree_log(this, find_loggers(*this), std::move(base_loggers));
      tree_log->add_child_context_hashes(full_tree_log);
      return tree_log;
    }
    return std::make_unique<NodeTreeLog>(this, find_loggers(*this), std::move(base_loggers));
  });
  return reduced_tree_log;
}

void NodesEvalLog::record_recursive_call(
    const ComputeContextHash &call_hash,
    const Span<const bke::SocketValueVariant *> inputs,
    const Span<std::optional<bke::SocketValueVariant>> outputs,
    const uint64_t output_cache_caller_token)
{
  /* Every recorded value keeps its data alive, so very large recursions are not recorded. */
  constexpr int64_t max_recorded_calls = 4096;
  std::lock_guard lock{recursive_calls_mutex_};
  if (recursive_calls_.size() >= max_recorded_calls && !recursive_calls_.contains(call_hash)) {
    return;
  }
  RecursiveCall &call = recursive_calls_.lookup_or_add_default(call_hash);
  call.output_cache_caller_token = output_cache_caller_token;
  call.inputs.resize(std::max(call.inputs.size(), inputs.size()));
  call.outputs.resize(std::max(call.outputs.size(), outputs.size()));
  for (const int i : inputs.index_range()) {
    if (inputs[i] != nullptr && !call.inputs[i].has_value()) {
      call.inputs[i] = *inputs[i];
    }
  }
  for (const int i : outputs.index_range()) {
    if (outputs[i].has_value()) {
      call.outputs[i] = *outputs[i];
    }
  }
}

const NodesEvalLog::RecursiveCall *NodesEvalLog::find_recursive_call(
    const ComputeContextHash &call_hash)
{
  {
    std::lock_guard lock{recursive_calls_mutex_};
    if (const RecursiveCall *call = recursive_calls_.lookup_ptr(call_hash)) {
      return call;
    }
  }
  return base_log_ ? base_log_->find_recursive_call(call_hash) : nullptr;
}

void NodesEvalLog::inherit_cached_recursive_calls(NodesEvalLog &previous,
                                                 const ComputeContextHash &root_hash)
{
  Set<ComputeContextHash> contexts;
  contexts.add(root_hash);
  for (NodesEvalLog *log = &previous; log; log = log->base_log_.get()) {
    for (const ComputeContextHash &hash : log->logged_contexts_in(root_hash)) {
      contexts.add(hash);
    }
  }
  for (const ComputeContextHash &hash : contexts) {
    if (const RecursiveCall *call = previous.find_recursive_call(hash)) {
      std::lock_guard lock{recursive_calls_mutex_};
      if (recursive_calls_.size() < 4096 || recursive_calls_.contains(hash)) {
        recursive_calls_.add_overwrite(hash, *call);
      }
    }
  }
}

void NodesEvalLog::set_base_log(std::shared_ptr<NodesEvalLog> previous,
                               const bool use_latest_tree_execution_time)
{
  if (previous && previous->base_log_) {
    previous = previous->base_log_;
  }
  base_log_ = std::move(previous);
  use_latest_tree_execution_time_ = use_latest_tree_execution_time;
  tree_logs_.clear();
}

Set<ComputeContextHash> NodesEvalLog::logged_contexts_in(const ComputeContextHash &root_hash)
{
  Map<ComputeContextHash, std::optional<ComputeContextHash>> parent_by_hash;
  for (LocalData &local_data : data_per_thread_) {
    for (const auto item : local_data.tree_logger_by_context.items()) {
      if (item.value) {
        parent_by_hash.add(item.key, item.value->parent_hash);
      }
    }
  }
  /* Loggers are also created for the parents of every logged context, skip those. */
  Set<ComputeContextHash> hashes;
  for (const ComputeContextHash &hash : parent_by_hash.keys()) {
    std::optional<ComputeContextHash> current = hash;
    while (current.has_value()) {
      if (*current == root_hash) {
        hashes.add(hash);
        break;
      }
      current = parent_by_hash.lookup_default(*current, std::nullopt);
    }
  }
  return hashes;
}

void NodesEvalLog::set_inspection_overlay(std::unique_ptr<NodesEvalLog> overlay,
                                          const ComputeContextHash &root_hash)
{
  /* Reduced logs of the previous and the new overlay contexts are stale now. */
  for (const ComputeContextHash &hash : inspection_overlay_contexts_) {
    tree_logs_.remove(hash);
  }
  inspection_overlay_contexts_.clear();
  inspection_overlay_ = std::move(overlay);
  if (inspection_overlay_) {
    inspection_overlay_contexts_ = inspection_overlay_->logged_contexts_in(root_hash);
    for (const ComputeContextHash &hash : inspection_overlay_contexts_) {
      tree_logs_.remove(hash);
    }
  }
}

int64_t NodesEvalLog::logged_node_time_ns(const ComputeContextHash &context_hash,
                                          const int32_t node_id)
{
  int64_t total = 0;
  for (LocalData &local : data_per_thread_) {
    destruct_ptr<NodeTreeLogger> *ptr = local.tree_logger_by_context.lookup_ptr(context_hash);
    if (ptr == nullptr || !*ptr) {
      continue;
    }
    for (const NodeTreeLogger::NodeExecutionTime &t : (*ptr)->node_execution_times) {
      if (t.node_id == node_id) {
        total += std::chrono::duration_cast<std::chrono::nanoseconds>(t.end - t.start).count();
      }
    }
  }
  return total;
}

void NodesEvalLog::inherit_missing_execution_times(NodesEvalLog &src)
{
  Map<ComputeContextHash, Set<int32_t>> present;
  for (LocalData &local : data_per_thread_) {
    for (auto item : local.tree_logger_by_context.items()) {
      if (!item.value) {
        continue;
      }
      Set<int32_t> &ids = present.lookup_or_add(item.key, {});
      for (const NodeTreeLogger::NodeExecutionTime &t : item.value->node_execution_times) {
        ids.add(t.node_id);
      }
    }
  }

  LocalData &dst_local = data_per_thread_.local();
  for (LocalData &src_local : src.data_per_thread_) {
    for (auto item : src_local.tree_logger_by_context.items()) {
      if (!item.value) {
        continue;
      }
      NodeTreeLogger &src_logger = *item.value;
      Set<int32_t> &have = present.lookup_or_add(item.key, {});
      destruct_ptr<NodeTreeLogger> *dst_ptr = nullptr;
      for (const NodeTreeLogger::NodeExecutionTime &t : src_logger.node_execution_times) {
        if (have.contains(t.node_id)) {
          continue;
        }
        if (dst_ptr == nullptr) {
          dst_ptr = &dst_local.tree_logger_by_context.lookup_or_add_default(item.key);
          if (!*dst_ptr) {
            *dst_ptr = dst_local.allocator.construct<NodeTreeLogger>();
            (*dst_ptr)->allocator = &dst_local.allocator;
            (*dst_ptr)->parent_hash = src_logger.parent_hash;
            (*dst_ptr)->parent_node_id = src_logger.parent_node_id;
            (*dst_ptr)->tree_orig_session_uid = src_logger.tree_orig_session_uid;
          }
        }
        NodeTreeLogger &dst = **dst_ptr;
        dst.node_execution_times.append(*dst.allocator, t);
        dst.cache_hit_node_ids.append(*dst.allocator, t.node_id);
        have.add(t.node_id);
      }
      /* Group Output uses tree_logger.execution_time (not the sum of node samples). Copy it
       * when this context was skipped because the group wrapper hit cache. */
      if (dst_ptr && *dst_ptr) {
        NodeTreeLogger &dst = **dst_ptr;
        if (dst.execution_time.count() == 0 && src_logger.execution_time.count() > 0) {
          dst.execution_time = src_logger.execution_time;
        }
      }
      /* Keep frozen overlay times even when this eval logged a smaller live sample. */
      Set<int32_t> have_frozen;
      destruct_ptr<NodeTreeLogger> *frozen_dst = dst_local.tree_logger_by_context.lookup_ptr(
          item.key);
      if (frozen_dst && *frozen_dst) {
        for (const NodeTreeLogger::NodeExecutionTime &t : (*frozen_dst)->frozen_overlay_times) {
          have_frozen.add(t.node_id);
        }
      }
      for (const NodeTreeLogger::NodeExecutionTime &t : src_logger.frozen_overlay_times) {
        if (have_frozen.contains(t.node_id)) {
          continue;
        }
        if (dst_ptr == nullptr) {
          dst_ptr = &dst_local.tree_logger_by_context.lookup_or_add_default(item.key);
          if (!*dst_ptr) {
            *dst_ptr = dst_local.allocator.construct<NodeTreeLogger>();
            (*dst_ptr)->allocator = &dst_local.allocator;
            (*dst_ptr)->parent_hash = src_logger.parent_hash;
            (*dst_ptr)->parent_node_id = src_logger.parent_node_id;
            (*dst_ptr)->tree_orig_session_uid = src_logger.tree_orig_session_uid;
          }
        }
        NodeTreeLogger &dst = **dst_ptr;
        dst.frozen_overlay_times.append(*dst.allocator, t);
        dst.cache_hit_node_ids.append(*dst.allocator, t.node_id);
        have_frozen.add(t.node_id);
      }
    }
  }
  if (src.base_log_) {
    /* Afterwards: the times in \a src are newer. */
    this->inherit_missing_execution_times(*src.base_log_);
  }
}

static void find_tree_zone_hash_recursive(
    const bNodeTreeZone &zone,
    bke::ComputeContextCache &compute_context_cache,
    const ComputeContext *current,
    Map<const bNodeTreeZone *, ComputeContextHash> &r_hash_by_zone)
{
  current = ed::space_node::compute_context_for_zone(zone, compute_context_cache, current);
  if (!current) {
    return;
  }
  r_hash_by_zone.add_new(&zone, current->hash());
  for (const bNodeTreeZone *child_zone : zone.child_zones) {
    find_tree_zone_hash_recursive(*child_zone, compute_context_cache, current, r_hash_by_zone);
  }
}

Map<const bNodeTreeZone *, ComputeContextHash> NodesEvalLog::
    get_context_hash_by_zone_for_node_editor(const SpaceNode &snode,
                                             bke::ComputeContextCache &compute_context_cache)
{
  const ComputeContext *current = ed::space_node::compute_context_for_edittree(
      snode, compute_context_cache);
  if (!current) {
    return {};
  }

  Map<const bNodeTreeZone *, ComputeContextHash> hash_by_zone;
  /* Always register the root (null zone) so timings work even when zone cache is missing
   * (common for simple Image Process graphs before zones are built). */
  hash_by_zone.add_new(nullptr, current->hash());
  const bNodeTreeZones *tree_zones = snode.edittree->zones();
  if (tree_zones) {
    for (const bNodeTreeZone *zone : tree_zones->root_zones) {
      find_tree_zone_hash_recursive(*zone, compute_context_cache, current, hash_by_zone);
    }
  }
  return hash_by_zone;
}

static NodesEvalLog *get_geometry_nodes_root_log(const SpaceNode &snode)
{
  switch (SpaceNodeGeometryNodesType(snode.node_tree_sub_type)) {
    case SNODE_GEOMETRY_MODIFIER: {
      std::optional<ed::space_node::ObjectAndModifier> object_and_modifier =
          ed::space_node::get_geometry_nodes_modifier_for_node_editor(snode);
      if (!object_and_modifier) {
        return {};
      }
      return object_and_modifier->nmd->runtime->eval_log.get();
    }
    case SNODE_GEOMETRY_TOOL: {
      const ed::geometry::GeoOperatorLog &log =
          ed::geometry::node_group_operator_static_eval_log();
      if (snode.selected_node_group->id.name + 2 != log.node_group_name) {
        return {};
      }
      return log.log.get();
    }
  }

  return nullptr;
}

static NodesEvalLog *get_compositor_root_log(const SpaceNode &space_node)
{
  switch (SpaceNodeCompositorNodesType(space_node.node_tree_sub_type)) {
    case SNODE_COMPOSITOR_SCENE: {
      if (!space_node.id || GS(space_node.id->name) != ID_SCE) {
        return nullptr;
      }
      Scene *scene = reinterpret_cast<Scene *>(space_node.id);
      /* Evaluated CoW scenes keep runtime == nullptr. Original scenes should have one; ensure
       * it so a newly created compositor can draw without crashing on first refresh. */
      if (scene->runtime == nullptr) {
        if (!DEG_is_original(&scene->id)) {
          return nullptr;
        }
        BKE_scene_runtime_ensure(scene);
        if (scene->runtime == nullptr) {
          return nullptr;
        }
      }
      return scene->runtime->compositor.nodes_evaluation_log.get();
    }
    case SNODE_COMPOSITOR_SEQUENCER: {
      return nullptr;
    }
  }

  return nullptr;
}

static NodesEvalLog *get_image_process_root_log(const SpaceNode &snode)
{
  if (!snode.edittree) {
    return nullptr;
  }
  /* Nested Import Points: Geometry tree holds its own GN eval log (Named Attribute search). */
  if (snode.edittree->type == NTREE_GEOMETRY) {
    if (snode.edittree->runtime && snode.edittree->runtime->image_process_eval_log) {
      return snode.edittree->runtime->image_process_eval_log.get();
    }
  }
  /* GTE group instances log to the root evaluation, keyed by the editor's group path. */
  if (snode.nodetree && snode.nodetree->type == NTREE_IMAGE && snode.nodetree->runtime) {
    return snode.nodetree->runtime->image_process_eval_log.get();
  }
  return nullptr;
}

/* Root log for a specific node editor, independent of the context (used by the recursion tree
 * window, which looks at another editor's tree). */
static NodesEvalLog *get_space_node_root_log(const SpaceNode &snode)
{
  if (ED_node_is_geometry(&snode)) {
    return get_geometry_nodes_root_log(snode);
  }

  if (ED_node_is_compositor(&snode)) {
    return get_compositor_root_log(snode);
  }

  if (ED_node_is_image(&snode)) {
    return get_image_process_root_log(snode);
  }

  return nullptr;
}

/* Stores a nodes evaluation log as well as the node editor it corresponds to. */
struct LogWithNodeEditor {
  NodesEvalLog *log;
  const SpaceNode *space_node;
};

static LogWithNodeEditor get_root_log(const bContext &C)
{
  const SpaceNode *snode = CTX_wm_space_node(&C);
  if (snode && ED_node_is_geometry(snode)) {
    return {get_geometry_nodes_root_log(*snode), snode};
  }

  if (snode && ED_node_is_image(snode)) {
    return {get_image_process_root_log(*snode), snode};
  }

  if (snode && !ED_node_is_compositor(snode)) {
    return {nullptr, nullptr};
  }

  /* First, check if an interactive compositor log corresponds to the active region. */
  ScrArea *area = CTX_wm_area(&C);
  if (area && bke::compositor::is_compositor_viewer_visible(*area)) {
    const Scene *scene = CTX_data_scene(&C);
    if (snode && ED_node_is_compositor(snode)) {
      return {scene->runtime->compositor.nodes_evaluation_log.get(), snode};
    }
    const SpaceNode *space_node = bke::compositor::get_active_compositor_node_editor(C);
    return {scene->runtime->compositor.nodes_evaluation_log.get(), space_node};
  }

  /* If not, check if a viewport compositor log corresponds to the active region. */
  if (area && area->spacedata.first()->spacetype == SPACE_VIEW3D) {
    const ARegion *region = CTX_wm_region(&C);
    if (region && region->regiontype == RGN_TYPE_WINDOW) {
      const View3D *view_3d = reinterpret_cast<const View3D *>(area->spacedata.first());
      const RegionView3D *region_view_3d = static_cast<RegionView3D *>(CTX_wm_region_data(&C));
      if (bke::compositor::is_viewport_compositor_enabled(*view_3d, *region_view_3d)) {
        const SpaceNode *space_node = bke::compositor::get_active_compositor_node_editor(C);
        return {region_view_3d->runtime->nodes_evaluation_log.get(), space_node};
      }
    }
  }

  /* If not, check if an interactive compositor log exist for any arbitrary region. */
  wmWindowManager *window_manager = CTX_wm_manager(&C);
  for (const wmWindow &window : window_manager->windows) {
    const bScreen *screen = WM_window_get_active_screen(&window);
    for (const ScrArea &area : screen->areabase) {
      if (bke::compositor::is_compositor_viewer_visible(area)) {
        const Scene *scene = CTX_data_scene(&C);
        NodesEvalLog *log = scene->runtime->compositor.nodes_evaluation_log.get();
        if (log) {
          const SpaceNode *space_node = bke::compositor::get_active_compositor_node_editor(C);
          return {log, space_node};
        }
      }
    }
  }

  /* If not, check if a viewport compositor log exist for any arbitrary region. */
  for (const wmWindow &window : window_manager->windows) {
    const bScreen *screen = WM_window_get_active_screen(&window);
    for (const ScrArea &area : screen->areabase) {
      const SpaceLink &space = *area.spacedata.first();
      if (space.spacetype == SPACE_VIEW3D) {
        const View3D &view_3d = reinterpret_cast<const View3D &>(space);
        for (ARegion &region : area.regionbase) {
          if (region.regiontype == RGN_TYPE_WINDOW) {
            const RegionView3D &region_view_3d = *static_cast<RegionView3D *>(region.regiondata);
            if (bke::compositor::is_viewport_compositor_enabled(view_3d, region_view_3d)) {
              NodesEvalLog *log = region_view_3d.runtime->nodes_evaluation_log.get();
              if (log) {
                const SpaceNode *space_node = bke::compositor::get_active_compositor_node_editor(
                    C);
                return {log, space_node};
              }
            }
          }
        }
      }
    }
  }

  return {nullptr, nullptr};
}

NodesEvalLog *NodesEvalLog::from_space_node(const SpaceNode &snode)
{
  return get_space_node_root_log(snode);
}

ContextualNodeTreeLogs NodesEvalLog::get_contextual_tree_logs(const bContext &C)
{
  const LogWithNodeEditor log_with_node_editor = get_root_log(C);
  if (!log_with_node_editor.log || !log_with_node_editor.space_node) {
    return {};
  }
  bke::ComputeContextCache compute_context_cache;
  const Map<const bNodeTreeZone *, ComputeContextHash> hash_by_zone =
      NodesEvalLog::get_context_hash_by_zone_for_node_editor(*log_with_node_editor.space_node,
                                                             compute_context_cache);
  Map<const bke::bNodeTreeZone *, NodeTreeLog *> tree_logs_by_zone;
  for (const auto item : hash_by_zone.items()) {
    NodeTreeLog &tree_log = log_with_node_editor.log->get_tree_log(item.value);
    tree_logs_by_zone.add(item.key, &tree_log);
  }
  return {tree_logs_by_zone};
}

const ViewerNodeLog *NodesEvalLog::find_viewer_node_log_for_path(const ViewerPath &viewer_path)
{
  const std::optional<ed::viewer_path::ViewerPathForGeometryNodesViewer> parsed_path =
      ed::viewer_path::parse_geometry_nodes_viewer(viewer_path);
  if (!parsed_path.has_value()) {
    return nullptr;
  }
  const Object *object = parsed_path->object;
  NodesModifierData *nmd = nullptr;
  for (ModifierData &md : object->modifiers) {
    if (md.persistent_uid == parsed_path->modifier_uid) {
      if (md.type == eModifierType_Nodes) {
        nmd = reinterpret_cast<NodesModifierData *>(&md);
      }
    }
  }
  if (nmd == nullptr) {
    return nullptr;
  }
  if (!nmd->runtime->eval_log) {
    return nullptr;
  }
  nodes::eval_log::NodesEvalLog *root_log = nmd->runtime->eval_log.get();

  bke::ComputeContextCache compute_context_cache;
  const ComputeContext *object_context = &compute_context_cache.for_data_block(
      nullptr, parsed_path->object->id);
  const ComputeContext *compute_context = &compute_context_cache.for_geometry_nodes_modifier(
      object_context, *nmd);
  for (const ViewerPathElem *elem : parsed_path->node_path) {
    compute_context = ed::viewer_path::compute_context_for_viewer_path_elem(
        *elem, compute_context_cache, compute_context);
    if (!compute_context) {
      return nullptr;
    }
  }
  const ComputeContextHash context_hash = compute_context->hash();
  nodes::eval_log::NodeTreeLog &tree_log = root_log->get_tree_log(context_hash);
  tree_log.ensure_viewer_node_logs();

  const ViewerNodeLog *viewer_log = tree_log.viewer_node_logs.lookup_default(
      parsed_path->viewer_node_id, nullptr);
  return viewer_log;
}

ContextualNodeTreeLogs::ContextualNodeTreeLogs(
    Map<const bke::bNodeTreeZone *, NodeTreeLog *> tree_logs_by_zone)
    : tree_logs_by_zone_(std::move(tree_logs_by_zone))
{
}

NodeTreeLog *ContextualNodeTreeLogs::get_main_tree_log(const bke::bNodeTreeZone *zone) const
{
  return tree_logs_by_zone_.lookup_default(zone, nullptr);
}

NodeTreeLog *ContextualNodeTreeLogs::get_main_tree_log(const bNode &node) const
{
  const bNodeTree &tree = node.owner_tree();
  const bke::bNodeTreeZones *zones = tree.zones();
  if (!zones) {
    return nullptr;
  }
  const bke::bNodeTreeZone *zone = zones->get_zone_by_node(node.identifier);
  return this->get_main_tree_log(zone);
}

NodeTreeLog *ContextualNodeTreeLogs::get_main_tree_log(const bNodeSocket &socket) const
{
  const bNodeTree &tree = socket.owner_tree();
  const bke::bNodeTreeZones *zones = tree.zones();
  if (!zones) {
    return nullptr;
  }
  const bke::bNodeTreeZone *zone = zones->get_zone_by_socket(socket);
  return this->get_main_tree_log(zone);
}

void ContextualNodeTreeLogs::foreach_tree_log(FunctionRef<void(NodeTreeLog &)> callback) const
{
  for (NodeTreeLog *tree_log : tree_logs_by_zone_.values()) {
    if (tree_log) {
      callback(*tree_log);
    }
  }
}

void NodesEvalLog::foreach_guide_geometry_node_log(
    FunctionRef<void(const GuideGeometryNodeLog &log)> fn)
{
  Set<ComputeContextHash> hashes;
  for (LocalData &local_data : data_per_thread_) {
    for (const ComputeContextHash &hash : local_data.tree_logger_by_context.keys()) {
      hashes.add(hash);
    }
  }
  for (const ComputeContextHash &hash : hashes) {
    NodeTreeLog &tree_log = this->get_tree_log(hash);
    tree_log.ensure_guide_geometry_node_logs();
    for (GuideGeometryNodeLog *log : tree_log.guide_geometry_node_logs.values()) {
      if (log && log->is_ready() && !log->is_empty()) {
        fn(*log);
      }
    }
  }
}

void foreach_visible_guide_geometry(const Object &object_eval,
                                    const wmWindowManager & /*wm*/,
                                    FunctionRef<void(const GuideGeometryNodeLog &log)> fn)
{
  /* Stay visible while the object is selected, like object gizmos. */
  if ((object_eval.base_flag & BASE_SELECTED) == 0) {
    return;
  }

  const Object *object_orig = DEG_get_original(&object_eval);
  if (!object_orig) {
    return;
  }

  for (const ModifierData &md_orig : object_orig->modifiers) {
    if (md_orig.type != eModifierType_Nodes) {
      continue;
    }
    const NodesModifierData &nmd_orig = reinterpret_cast<const NodesModifierData &>(md_orig);
    /* Viewport monitor icon off / modifier closed: keep stale eval_log from drawing. */
    if ((md_orig.mode & eModifierMode_Realtime) == 0) {
      continue;
    }
    const std::shared_ptr<NodesEvalLog> eval_log_ptr = nmd_orig.runtime ?
                                                           nmd_orig.runtime->eval_log :
                                                           nullptr;
    if (!eval_log_ptr) {
      continue;
    }
    eval_log_ptr->foreach_guide_geometry_node_log([&](const GuideGeometryNodeLog &guide_log) {
      GuideGeometryNodeLog local = guide_log;
      if (local.is_ready() && !local.is_empty()) {
        fn(local);
      }
    });
  }
}

}  // namespace blender::nodes::eval_log
