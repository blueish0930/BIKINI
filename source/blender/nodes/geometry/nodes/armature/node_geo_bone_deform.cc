/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>

#include "BLI_array.hh"
#include "BLI_compute_context.hh"
#include "BLI_index_mask.hh"
#include "BLI_virtual_array.hh"

#include "DNA_mesh_types.h"
#include "DNA_object_types.h"

#include "BKE_armature_geometry.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_geometry_set.hh"
#include "BKE_library.hh"
#include "BKE_mesh.hh"
#include "BKE_node_socket_value.hh"

#include "FN_field.hh"
#include "FN_field_evaluation.hh"

#include "GEO_armature_skinning.hh"

#include "NOD_geo_bake.hh"
#include "NOD_geometry_nodes_list.hh"

#include "RNA_types.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_bone_deform_cc {

static const EnumPropertyItem skinning_method_items[] = {
    {int(geometry::SkinningMethod::LBS), "LBS", 0, N_("Linear Blend (LBS)"),
     N_("Standard Linear Blend Skinning")},
    {int(geometry::SkinningMethod::DQS), "DQS", 0, N_("Dual Quaternion (DQS)"),
     N_("Volume-preserving Dual Quaternion Skinning with antipodality "
        "correction")},
    {int(geometry::SkinningMethod::OCoR), "OCOR", 0,
     N_("Optimized Centers (OCoR)"),
     N_("Disney Optimized Centers of Rotation (Le & Hodgins, SIGGRAPH 2016)")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b) {
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  auto &mesh_in = b.add_input<decl::Geometry>("Mesh"_ustr)
                      .supported_type(bke::GeometryComponent::Type::Mesh)
                      .description("Mesh geometry to deform with the armature");
  b.add_output<decl::Geometry>("Mesh"_ustr)
      .propagate_all({mesh_in.index()})
      .align_with_previous()
      .description("Deformed mesh geometry");
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field({mesh_in.index()})
      .description("Selection of vertices to deform");
  b.add_input<decl::Geometry>("Armature"_ustr)
      .supported_type(bke::GeometryComponent::Type::Armature)
      .description("Posed armature geometry");
  b.add_input<decl::String>("Bone Names Attribute"_ustr)
      .default_value("bone_names")
      .optional_label()
      .description("Name of the point attribute containing a string array of bone names");
  b.add_input<decl::String>("Bone Weights Attribute"_ustr)
      .default_value("bone_weights")
      .optional_label()
      .description("Name of the point attribute containing a matching float array of weights");
  b.add_input<decl::Menu>("Method"_ustr)
      .static_items(skinning_method_items)
      .default_value(MenuValue(int(geometry::SkinningMethod::LBS)))
      .description("Skinning deformation algorithm");
  b.add_input<decl::Float>("OCoR Sigma"_ustr)
      .default_value(0.1f)
      .min(0.001f)
      .max(2.0f)
      .usage_by_single_menu(int(geometry::SkinningMethod::OCoR))
      .description("Weight similarity kernel width (sigma) for Optimized "
                   "Centers of Rotation");
}

static void node_layout(ui::Layout &layout, bContext *C, PointerRNA *ptr)
{
  const bNode &node = *static_cast<const bNode *>(ptr->data);
  const bNodeSocket *method = node.input_by_identifier("Method"_ustr);
  if (method && !method->is_logically_linked() &&
      method->default_value_typed<bNodeSocketValueMenu>()->value !=
          int(geometry::SkinningMethod::OCoR))
  {
    return;
  }

  BakeDrawContext ctx;
  if (!get_bake_draw_context(C, node, ctx)) {
    return;
  }
  ui::Layout &column = layout.column(true);
  column.active_set(ctx.is_bakeable_in_current_context);
  column.enabled_set(ID_IS_EDITABLE(ctx.object));
  draw_bake_button_row(ctx, column);
  if (ctx.is_baked) {
    column.label(IFACE_("OCoR Centers Baked"), ICON_NONE);
  }
}

static BakeNodeBehavior *get_ocor_bake_behavior(const GeoNodeExecParams &params)
{
  const GeoNodesUserData &user_data = *params.user_data();
  if (!user_data.call_data->bake_params) {
    return nullptr;
  }
  const std::optional<FoundNestedNodeID> id = find_nested_node_id(user_data,
                                                                 params.node().identifier);
  if (!id || id->is_in_loop || id->is_in_closure) {
    return nullptr;
  }
  return user_data.call_data->bake_params->get(id->id);
}

static std::string ocor_bake_key(const Mesh &mesh,
                                const geometry::VertexSkinWeights &weights,
                                const int bones_num,
                                const float sigma)
{
  UniqueHashBytes bytes;
  /* Increment this if the baked integration changes. The pose matrices do not affect the centers. */
  bytes.add(uint32_t(1));
  bytes.add(sigma);
  auto add_span = [&](const auto span) {
    bytes.add(span.size());
    bytes.add(ComputeContextHash::from_bytes(span.data(), span.size_in_bytes()));
  };
  add_span(mesh.vert_positions());
  add_span(mesh.face_offsets());
  add_span(mesh.corner_verts());
  add_span(weights.offsets_data.as_span());
  add_span(weights.bone_weights.as_span());

  /* Center integration uses equivalence of bone references. Number them in first-use order so
   * reordering the armature keeps the same key for an otherwise unchanged binding. */
  Array<int> index_by_bone(bones_num, -1);
  Array<int> canonical_indices(weights.bone_indices.size());
  int next_index = 0;
  for (const int i : weights.bone_indices.index_range()) {
    int &canonical = index_by_bone[weights.bone_indices[i]];
    if (canonical == -1) {
      canonical = next_index++;
    }
    canonical_indices[i] = canonical;
  }
  add_span(canonical_indices.as_span());
  const auto hash = ComputeContextHash::from_bytes(bytes.data.data(), bytes.data.size());
  return std::to_string(hash.v1) + ":" + std::to_string(hash.v2);
}

enum OCoRBakeItem { BakeKey, BakeCenters, BakeValidity };

static void deform_with_ocor_bake(const GeoNodeExecParams &params,
                                  Mesh &mesh,
                                  const bke::ArmatureGeometry &armature,
                                  const geometry::VertexSkinWeights &weights,
                                  const IndexMask &selection,
                                  const float sigma)
{
  using bke::bake::BakeValues;
  constexpr auto method = geometry::SkinningMethod::OCoR;
  BakeNodeBehavior *behavior = get_ocor_bake_behavior(params);
  if (behavior) {
    if (const auto *store = std::get_if<sim_output::StoreNewState>(&behavior->behavior)) {
      const std::string key = ocor_bake_key(mesh, weights, armature.bones_num(), sigma);
      geometry::OCoRCenters centers = geometry::compute_ocor_centers(
          mesh, weights, armature.bones_num(), sigma);
      geometry::deform_mesh_with_armature(
          mesh, armature, weights, selection, method, centers.centers, centers.valid);
      Map<int, BakeValues::Item> items;
      items.add_new(BakeKey, BakeValues::Item{bke::SocketValueVariant::from(key), "Binding"});
      items.add_new(BakeCenters,
                    BakeValues::Item{
                        bke::SocketValueVariant::from(GList::from_container(std::move(centers.centers))),
                        "Centers"});
      items.add_new(BakeValidity,
                    BakeValues::Item{
                        bke::SocketValueVariant::from(GList::from_container(std::move(centers.valid))),
                        "Validity"});
      store->store_fn(BakeValues(std::move(items)));
      return;
    }
    if (const auto *read = std::get_if<sim_output::ReadSingle>(&behavior->behavior)) {
      const auto &items = read->values.values_by_id();
      const BakeValues::Item *key_item = items.lookup_ptr(BakeKey);
      const BakeValues::Item *centers_item = items.lookup_ptr(BakeCenters);
      const BakeValues::Item *valid_item = items.lookup_ptr(BakeValidity);
      const auto *key = key_item ? key_item->value.get_if<std::string>() : nullptr;
      const auto *centers = centers_item ? centers_item->value.get_if<GListPtr>() : nullptr;
      const auto *valid = valid_item ? valid_item->value.get_if<GListPtr>() : nullptr;
      if (key && centers && *centers && valid && *valid &&
          (*centers)->cpp_type().is<float3>() && (*valid)->cpp_type().is<bool>() &&
          (*centers)->size() == mesh.verts_num && (*valid)->size() == mesh.verts_num &&
          *key == ocor_bake_key(mesh, weights, armature.bones_num(), sigma))
      {
        const VArraySpan<float3> center_span(centers->typed<float3>()->varray());
        const VArraySpan<bool> valid_span(valid->typed<bool>()->varray());
        geometry::deform_mesh_with_armature(
            mesh, armature, weights, selection, method, center_span, valid_span);
        return;
      }
      params.error_message_add(NodeWarningType::Warning,
                               TIP_("OCoR bake no longer matches. Bake again to resume OCoR"));
    }
    else if (const auto *error = std::get_if<sim_output::ReadError>(&behavior->behavior)) {
      params.error_message_add(NodeWarningType::Warning, error->message);
    }
    else {
      params.error_message_add(NodeWarningType::Info,
                               TIP_("Bake OCoR centers. Using Dual Quaternion until baked"));
    }
  }
  else {
    params.error_message_add(NodeWarningType::Info,
                             TIP_("OCoR centers can be baked in a Geometry Nodes modifier outside loops and closures"));
  }
  geometry::deform_mesh_with_armature(
      mesh, armature, weights, selection, geometry::SkinningMethod::DQS);
}

static void node_geo_exec(GeoNodeExecParams params) {
  GeometrySet mesh_geometry = params.extract_input<GeometrySet>("Mesh"_ustr);
  const Field<bool> selection_field =
      params.extract_input<Field<bool>>("Selection"_ustr);
  const GeometrySet armature_geometry =
      params.extract_input<GeometrySet>("Armature"_ustr);
  const auto names_attribute = params.extract_input<std::string>("Bone Names Attribute"_ustr);
  const auto weights_attribute = params.extract_input<std::string>("Bone Weights Attribute"_ustr);

  const auto method = static_cast<geometry::SkinningMethod>(
      params.extract_input<MenuValue>("Method"_ustr).value);
  float ocor_sigma = 0.1f;
  if (method == geometry::SkinningMethod::OCoR) {
    ocor_sigma =
        std::max(params.extract_input<float>("OCoR Sigma"_ustr), 1e-4f);
  }

  const bke::ArmatureGeometry *armature = armature_geometry.get_armature();
  Mesh *mesh = mesh_geometry.get_mesh_for_write();

  if (mesh == nullptr || armature == nullptr || mesh->verts_num == 0 ||
      armature->bones_num() == 0) {
    params.set_output("Mesh"_ustr, std::move(mesh_geometry));
    return;
  }

  /* Evaluate vertex selection mask. */
  const bke::MeshFieldContext sel_ctx(*mesh, bke::AttrDomain::Point);
  fn::FieldEvaluator sel_eval(sel_ctx, mesh->verts_num);
  sel_eval.set_selection(selection_field);
  sel_eval.evaluate();
  const IndexMask vert_selection = sel_eval.get_evaluated_selection_as_mask();
  if (vert_selection.is_empty() && method != geometry::SkinningMethod::OCoR) {
    params.set_output("Mesh"_ustr, std::move(mesh_geometry));
    return;
  }

  geometry::VertexSkinWeights skin_weights;
  const bool has_weights = geometry::read_skin_weights_from_mesh(
      *mesh, *armature, skin_weights, names_attribute, weights_attribute);
  if (!has_weights) {
    params.error_message_add(
        NodeWarningType::Warning, TIP_("Expected matching bone name and weight arrays on mesh points"));
  }

  if (has_weights) {
    if (method == geometry::SkinningMethod::OCoR) {
      deform_with_ocor_bake(params, *mesh, *armature, skin_weights, vert_selection, ocor_sigma);
    }
    else {
      geometry::deform_mesh_with_armature(*mesh, *armature, skin_weights, vert_selection, method);
    }
  }

  params.set_output("Mesh"_ustr, std::move(mesh_geometry));
}

static void node_register() {
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneDeform"_ustr);
  ntype.ui_name = "Bone Deform";
  ntype.ui_description = "Deform a mesh using an armature with Linear Blend, "
                         "Dual Quaternion, or Optimized Centers "
                         "of Rotation (OCoR) skinning";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.draw_buttons = node_layout;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

} // namespace blender::nodes::node_geo_bone_deform_cc
