/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <fmt/format.h>

#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_vector.hh"

#include "BKE_armature_geometry.hh"
#include "BKE_curves.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_curve_to_armature_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Curve"_ustr)
      .supported_type(GeometryComponent::Type::Curve)
      .description("Curve geometry whose segments become bone chains");
  b.add_output<decl::Geometry>("Armature"_ustr)
      .align_with_previous()
      .description("Generated armature with one bone per curve segment");
  b.add_input<decl::String>("Name Prefix"_ustr)
      .default_value("Bone")
      .description("Prefix used to name generated bones");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet geometry = params.extract_input<GeometrySet>("Curve"_ustr);
  const std::string prefix = params.extract_input<std::string>("Name Prefix"_ustr);

  auto armature = std::make_unique<bke::ArmatureGeometry>();

  if (const Curves *curves_id = geometry.get_curves()) {
    const bke::CurvesGeometry &curves = curves_id->geometry.wrap();
    const OffsetIndices<int> eval_by_curve = curves.evaluated_points_by_curve();
    const Span<float3> positions = curves.evaluated_positions();
    const Span<float3> normals = curves.evaluated_normals();
    const VArray<bool> cyclic = curves.cyclic();

    int global_bone_counter = 0;
    for (const int curve_i : curves.curves_range()) {
      const IndexRange range = eval_by_curve[curve_i];
      if (range.size() < 2) {
        continue;
      }

      int parent_idx = -1;
      const int segments = range.size() - (cyclic[curve_i] ? 0 : 1);
      for (const int i : IndexRange(segments)) {
        const float3 head = positions[range[i]];
        const float3 tail = positions[range[(i + 1) % range.size()]];
        const float3 seg = tail - head;
        const float len = math::length(seg);
        if (len < 1e-6f) {
          continue;
        }

        const float3 y_axis = seg / len;
        float3 z_hint = (range[i] < normals.size()) ? normals[range[i]] : float3(0.0f, 0.0f, 1.0f);
        float3 z_axis = z_hint - y_axis * math::dot(z_hint, y_axis);
        if (math::length_squared(z_axis) < 1e-6f) {
          const float3 fallback = (std::abs(y_axis.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) :
                                                                float3(1.0f, 0.0f, 0.0f);
          z_axis = fallback - y_axis * math::dot(fallback, y_axis);
        }
        z_axis = math::normalize(z_axis);
        const float3 x_axis = math::normalize(math::cross(y_axis, z_axis));

        float3x3 rot_mat;
        rot_mat[0] = x_axis;
        rot_mat[1] = y_axis;
        rot_mat[2] = z_axis;

        const float4x4 bone_mat = math::from_loc_rot_scale<float4x4>(
            head, math::to_quaternion(rot_mat), float3(len));

        std::string name = fmt::format("{}.{:03d}", prefix, global_bone_counter++);
        parent_idx = armature->add_bone(std::move(name), parent_idx, bone_mat, bone_mat);
      }
    }
  }

  params.set_output("Armature"_ustr, GeometrySet::from_armature(armature.release()));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeCurveToArmature"_ustr);
  ntype.ui_name = "Curve to Armature";
  ntype.ui_description = "Convert curve splines into hierarchical bone chains";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_curve_to_armature_cc
