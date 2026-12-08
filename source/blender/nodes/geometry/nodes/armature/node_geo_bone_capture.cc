/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>

#include "BLI_index_mask.hh"

#include "DNA_mesh_types.h"

#include "BKE_armature_geometry.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_geometry_set.hh"
#include "BKE_mesh.hh"
#include "BKE_wrangle_array.hh"

#include "FN_field.hh"
#include "FN_field_evaluation.hh"

#include "GEO_armature_skinning.hh"
#include "GEO_rig_surface.hh"
#include "RNA_types.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_bone_capture_cc {

enum class BoneCaptureMethod : int8_t {
  HeatWeight = 0,
  GeodesicVoxel = 1,
  Biharmonic = 2,
  Proximity = 3,
  RigidShell = 4,
};

static const EnumPropertyItem capture_items[] = {
    {int(BoneCaptureMethod::HeatWeight),
     "HEAT_WEIGHT",
     0,
     N_("Heat Weight"),
     N_("Use Blender's automatic bone heat weights")},
    {int(BoneCaptureMethod::GeodesicVoxel),
     "GEODESIC_VOXEL",
     0,
     N_("Geodesic Voxel"),
     N_("Propagate bone distances through occupied voxels")},
    {int(BoneCaptureMethod::Biharmonic),
     "BIHARMONIC",
     0,
     N_("Biharmonic"),
     N_("Bounded Biharmonic Weights (BBW) solved via sparse biharmonic energy minimization")},
    {int(BoneCaptureMethod::Proximity),
     "PROXIMITY",
     0,
     N_("Proximity"),
     N_("Fast capsule and segment-distance falloff weight capture")},
    {int(BoneCaptureMethod::RigidShell),
     "RIGID_SHELL",
     0,
     N_("Rigid Shell"),
     N_("Bind each connected mesh island rigidly (100% weight) to its single nearest bone")},
    {0, nullptr, 0, nullptr, nullptr}};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  auto &mesh_in = b.add_input<decl::Geometry>("Mesh"_ustr)
                      .supported_type(bke::GeometryComponent::Type::Mesh)
                      .description("Rest-pose mesh to bind to the armature");
  b.add_output<decl::Geometry>("Mesh"_ustr)
      .propagate_all({mesh_in.index()})
      .align_with_previous()
      .description("Mesh carrying both per-point binding arrays");
  auto &armature_in = b.add_input<decl::Geometry>("Armature"_ustr)
                          .supported_type(bke::GeometryComponent::Type::Armature)
                          .description("Armature geometry providing rest bone segments");
  b.add_input<decl::Bool>("Bone Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field({armature_in.index()})
      .description("Selection of bones in the armature that participate in weight capture");
  b.add_input<decl::Int>("Max Influences"_ustr)
      .default_value(4)
      .min(1)
      .max(bke::WrangleArrayValue::max_values)
      .description("Maximum number of bone influences stored per vertex");
  b.add_input<decl::Menu>("Method"_ustr)
      .static_items(capture_items)
      .default_value(MenuValue(int(BoneCaptureMethod::HeatWeight)))
      .description("Skin binding algorithm");
  b.add_input<decl::Int>("Voxel Resolution"_ustr)
      .default_value(64)
      .min(16)
      .max(256)
      .usage_by_single_menu(int(BoneCaptureMethod::GeodesicVoxel))
      .description("Voxel resolution across the longest mesh axis");
  b.add_input<decl::Float>("Falloff"_ustr)
      .default_value(0.5f)
      .min(0.01f)
      .max(1.0f)
      .usage_by_single_menu(int(BoneCaptureMethod::GeodesicVoxel))
      .description("Controls how broadly bones influence the mesh");
  b.add_input<decl::Bool>("Validate Interior"_ustr)
      .default_value(true)
      .usage_by_single_menu(int(BoneCaptureMethod::GeodesicVoxel))
      .description("Flood fill external air to include sealed interior volume");
  b.add_input<decl::Bool>("Limit Weights"_ustr)
      .default_value(true)
      .usage_by_single_menu(int(BoneCaptureMethod::HeatWeight))
      .description("Filter out very small diffused heat weights (< 0.025) before normalizing");
  b.add_input<decl::Float>("Regularization"_ustr)
      .default_value(1e-5f)
      .min(1e-8f)
      .max(1.0f)
      .usage_by_single_menu(int(BoneCaptureMethod::Biharmonic))
      .description("Diagonal regularization for the sparse biharmonic linear system");
  b.add_input<decl::Float>("Falloff Radius"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .usage_by_single_menu(int(BoneCaptureMethod::Proximity))
      .description("Capsule capture radius around each bone segment (0 for unbounded)");
  b.add_input<decl::Float>("Falloff Exponent"_ustr)
      .default_value(2.0f)
      .min(0.1f)
      .max(16.0f)
      .usage_by_single_menu(int(BoneCaptureMethod::Proximity))
      .description("Distance falloff exponent controlling transition sharpness between bones");

  b.add_input<decl::String>("Bone Names Attribute"_ustr)
      .default_value("bone_names")
      .optional_label()
      .description("Name of the point attribute containing a string array of bone names");
  b.add_input<decl::String>("Bone Weights Attribute"_ustr)
      .default_value("bone_weights")
      .optional_label()
      .description("Name of the point attribute containing a matching float array of weights");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet mesh_geometry = params.extract_input<GeometrySet>("Mesh"_ustr);
  const GeometrySet armature_geometry = params.extract_input<GeometrySet>("Armature"_ustr);
  const Field<bool> bone_selection_field = params.extract_input<Field<bool>>(
      "Bone Selection"_ustr);
  const int max_influences = std::clamp(
      params.extract_input<int>("Max Influences"_ustr), 1, bke::WrangleArrayValue::max_values);
  const auto names_attribute = params.extract_input<std::string>("Bone Names Attribute"_ustr);
  const auto weights_attribute = params.extract_input<std::string>("Bone Weights Attribute"_ustr);

  const bke::ArmatureGeometry *armature = armature_geometry.get_armature();
  Mesh *mesh = mesh_geometry.get_mesh_for_write();

  if (mesh == nullptr || armature == nullptr || mesh->verts_num == 0 ||
      armature->bones_num() == 0)
  {
    params.set_output("Mesh"_ustr, std::move(mesh_geometry));
    return;
  }

  /* Evaluate Bone Selection on Armature. */
  const bke::ArmatureFieldContext bone_ctx(*armature);
  fn::FieldEvaluator bone_eval(bone_ctx, armature->bones_num());
  bone_eval.set_selection(bone_selection_field);
  bone_eval.evaluate();
  const IndexMask bone_mask = bone_eval.get_evaluated_selection_as_mask();

  geometry::VertexSkinWeights weights;
  const auto method = static_cast<BoneCaptureMethod>(
      params.extract_input<MenuValue>("Method"_ustr).value);

  switch (method) {
    case BoneCaptureMethod::GeodesicVoxel: {
      const int resolution = params.extract_input<int>("Voxel Resolution"_ustr);
      const float falloff = params.extract_input<float>("Falloff"_ustr);
      const bool validate = params.extract_input<bool>("Validate Interior"_ustr);
      if (!geometry::capture_bone_voxel_weights(
              *mesh, *armature, bone_mask, resolution, falloff, validate, max_influences, weights))
      {
        params.error_message_add(NodeWarningType::Warning,
                                 TIP_("Voxel binding requires finite mesh positions"));
      }
      break;
    }
    case BoneCaptureMethod::Biharmonic: {
      geometry::BoneBiharmonicParams bbw_params;
      bbw_params.max_influences = max_influences;
      bbw_params.regularization = params.extract_input<float>("Regularization"_ustr);
      bbw_params.fallback_closest_bone = true;
      std::string error;
      if (!geometry::capture_bone_biharmonic_weights(
              *mesh, *armature, bone_mask, bbw_params, weights, &error) &&
          !error.empty())
      {
        params.error_message_add(NodeWarningType::Warning, std::move(error));
      }
      break;
    }
    case BoneCaptureMethod::Proximity: {
      geometry::BoneProximityParams prox_params;
      prox_params.max_influences = max_influences;
      prox_params.radius = params.extract_input<float>("Falloff Radius"_ustr);
      prox_params.falloff_exponent = params.extract_input<float>("Falloff Exponent"_ustr);
      if (!geometry::capture_bone_proximity_weights(
              *mesh, *armature, bone_mask, prox_params, weights))
      {
        params.error_message_add(NodeWarningType::Warning,
                                 TIP_("Proximity binding requires finite mesh positions"));
      }
      break;
    }
    case BoneCaptureMethod::RigidShell: {
      if (!geometry::capture_bone_rigid_shell_weights(*mesh, *armature, bone_mask, weights)) {
        params.error_message_add(NodeWarningType::Warning,
                                 TIP_("Rigid shell binding requires finite mesh positions"));
      }
      break;
    }
    case BoneCaptureMethod::HeatWeight:
    default: {
      geometry::BoneHeatParams heat_params;
      heat_params.max_influences = max_influences;
      heat_params.apply_weight_limit = params.extract_input<bool>("Limit Weights"_ustr);
      heat_params.fallback_closest_bone = true;
      std::string error;
      if (!geometry::capture_bone_heat_weights(
              *mesh, *armature, bone_mask, heat_params, weights, &error) &&
          !error.empty())
      {
        params.error_message_add(NodeWarningType::Warning, std::move(error));
      }
      break;
    }
  }

  if (!geometry::store_skin_weights_on_mesh(
          *mesh, *armature, weights, names_attribute, weights_attribute))
  {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("Could not store binding arrays. Use two distinct, writable attribute names"));
  }
  params.set_output("Mesh"_ustr, std::move(mesh_geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeBoneCapture"_ustr);
  ntype.ui_name = "Bone Capture";
  ntype.ui_description =
      "Compute normalized per-vertex bone skinning weights with Heat Weight, Geodesic Voxel, "
      "Biharmonic (BBW), Proximity, or Rigid Shell binding";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_bone_capture_cc
