/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <string>

#include "BLI_index_mask.hh"

#include "DNA_mesh_types.h"

#include "BKE_armature_geometry.hh"
#include "BKE_geometry_set.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_wrangle_array.hh"

#include "GEO_armature_ragdoll_dembones.hh"
#include "GEO_armature_skinning.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_dem_bones_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  const auto &rest_in = b.add_input<decl::Geometry>("Rest Mesh"_ustr)
                            .supported_type(bke::GeometryComponent::Type::Mesh)
                            .description("Rest-pose mesh to bind and optimize weights on");
  b.add_input<decl::Geometry>("Deformed Mesh"_ustr)
      .supported_type(bke::GeometryComponent::Type::Mesh)
      .description("Target sculpted or simulated deformed mesh with matching vertex count");
  const auto &arm_in = b.add_input<decl::Geometry>("Armature"_ustr)
                           .supported_type(bke::GeometryComponent::Type::Armature)
                           .description("Armature providing initial rest and pose bones");
  b.add_input<decl::Int>("Iterations"_ustr)
      .default_value(10)
      .min(1)
      .max(200)
      .description("Number of alternating bone-transform and skin-weight optimization passes");
  b.add_input<decl::Int>("Max Influences"_ustr)
      .default_value(4)
      .min(1)
      .max(bke::WrangleArrayValue::max_values)
      .description("Maximum non-zero bone influences retained per vertex");
  b.add_input<decl::Float>("Weight Smoothness"_ustr)
      .default_value(0.1f)
      .min(0.0f)
      .max(10.0f)
      .description("Laplacian 1-ring skin weight smoothness regularization strength");
  b.add_input<decl::Bool>("Optimize Bones"_ustr)
      .default_value(true)
      .description("Solve optimal rigid bone world transforms via weighted Kabsch Procrustes SVD");
  b.add_input<decl::Bool>("Optimize Weights"_ustr)
      .default_value(true)
      .description(
          "Solve optimal sparse non-negative skinning weights via simplex projected gradient");
  b.add_input<decl::String>("Bone Names Attribute"_ustr)
      .default_value("bone_names")
      .optional_label()
      .description("Point attribute storing the string array of influencing bone names");
  b.add_input<decl::String>("Bone Weights Attribute"_ustr)
      .default_value("bone_weights")
      .optional_label()
      .description("Point attribute storing the float array of normalized skinning weights");

  b.add_output<decl::Geometry>("Mesh"_ustr)
      .propagate_all({rest_in.index()})
      .description("Rest mesh carrying optimized per-point bone_names and bone_weights arrays");
  b.add_output<decl::Geometry>("Armature"_ustr)
      .propagate_all({arm_in.index()})
      .description("Armature with optimized world_transform per bone matching Deformed Mesh");
  b.add_output<decl::Geometry>("Skinned Mesh"_ustr)
      .propagate_all({rest_in.index()})
      .description("Optional preview of Rest Mesh deformed by the optimized bones and weights");
  b.add_output<decl::Float>("RMS Error"_ustr)
      .description("Root-mean-square vertex distance between reconstructed LBS mesh and target");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet rest_geo = params.extract_input<GeometrySet>("Rest Mesh"_ustr);
  const GeometrySet deformed_geo = params.extract_input<GeometrySet>("Deformed Mesh"_ustr);
  GeometrySet armature_geo = params.extract_input<GeometrySet>("Armature"_ustr);

  geometry::DemBonesParams db_params;
  db_params.iterations = params.extract_input<int>("Iterations"_ustr);
  db_params.max_influences = params.extract_input<int>("Max Influences"_ustr);
  db_params.weight_smoothness = params.extract_input<float>("Weight Smoothness"_ustr);
  db_params.optimize_bones = params.extract_input<bool>("Optimize Bones"_ustr);
  db_params.optimize_weights = params.extract_input<bool>("Optimize Weights"_ustr);
  const std::string names_attr = params.extract_input<std::string>("Bone Names Attribute"_ustr);
  const std::string weights_attr = params.extract_input<std::string>(
      "Bone Weights Attribute"_ustr);
  db_params.bone_names_attr = names_attr;
  db_params.bone_weights_attr = weights_attr;

  Mesh *rest_mesh = rest_geo.get_mesh_for_write();
  const Mesh *deformed_mesh = deformed_geo.get_mesh();
  bke::ArmatureGeometry *armature = armature_geo.get_armature_for_write();

  float rms_error = 0.0f;

  if (rest_mesh != nullptr && deformed_mesh != nullptr && armature != nullptr &&
      rest_mesh->verts_num > 0 && armature->bones_num() > 0)
  {
    const geometry::DemBonesResult res = geometry::compute_dem_bones(
        *rest_mesh, *deformed_mesh, *armature, db_params);
    rms_error = res.final_rms_error;
    if (!res.success && !res.error_message.empty()) {
      params.error_message_add(NodeWarningType::Warning, res.error_message);
    }
  }

  if (params.output_is_required("Skinned Mesh"_ustr)) {
    GeometrySet preview_geo = rest_geo;
    Mesh *preview_mesh = preview_geo.get_mesh_for_write();
    if (preview_mesh != nullptr && armature != nullptr && preview_mesh->verts_num > 0 &&
        armature->bones_num() > 0)
    {
      geometry::VertexSkinWeights skin_weights;
      if (geometry::read_skin_weights_from_mesh(
              *preview_mesh, *armature, skin_weights, names_attr, weights_attr))
      {
        geometry::deform_mesh_with_armature(*preview_mesh,
                                            *armature,
                                            skin_weights,
                                            IndexMask(preview_mesh->verts_num),
                                            geometry::SkinningMethod::LBS);
      }
    }
    params.set_output("Skinned Mesh"_ustr, std::move(preview_geo));
  }

  params.set_output("Mesh"_ustr, std::move(rest_geo));
  params.set_output("Armature"_ustr, std::move(armature_geo));
  params.set_output("RMS Error"_ustr, rms_error);
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeDemBones"_ustr);
  ntype.ui_name = "Dem Bones Skinning Converter";
  ntype.ui_description =
      "Decompose a deformed mesh into optimal rigid bone transforms and sparse skinning weights "
      "(Le & Lewis, SIGGRAPH 2019)";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_dem_bones_cc
