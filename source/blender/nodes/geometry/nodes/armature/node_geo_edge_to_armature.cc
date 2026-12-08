/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>

#include <fmt/format.h>

#include "BLI_array.hh"
#include "BLI_index_mask.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"

#include "BKE_armature_geometry.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"

#include "FN_field_evaluation.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_edge_to_armature_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  auto &mesh = b.add_input<decl::Geometry>("Mesh"_ustr)
                   .supported_type(GeometryComponent::Type::Mesh)
                   .description("Mesh edges to turn into bones");
  b.add_output<decl::Geometry>("Armature"_ustr)
      .align_with_previous()
      .description("Generated armature following the branching mesh edges");
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field({mesh.index()})
      .description("Edges included in the skeleton");
  b.add_input<decl::Int>("Root Vertex"_ustr)
      .default_value(-1)
      .min(-1)
      .description("Root vertex index. Use -1 to start at the lowest-index endpoint in "
                   "each component, or the lowest connected vertex when there is no endpoint");
  b.add_input<decl::String>("Name Prefix"_ustr)
      .default_value("Bone")
      .description("Prefix followed by the source edge index");
}

static float4x4 edge_transform(const float3 &head, const float3 &tail)
{
  const float3 segment = tail - head;
  const float length = math::length(segment);
  const float3 y_axis = segment / length;
  const float3 up = std::abs(y_axis.z) < 0.9f ? float3(0, 0, 1) : float3(1, 0, 0);
  const float3 x_axis = math::normalize(math::cross(y_axis, up));
  const float3 z_axis = math::cross(x_axis, y_axis);
  float4x4 transform = float4x4::identity();
  transform.x_axis() = x_axis * length;
  transform.y_axis() = segment;
  transform.z_axis() = z_axis * length;
  transform.location() = head;
  return transform;
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet geometry = params.extract_input<GeometrySet>("Mesh"_ustr);
  const Mesh *mesh = geometry.get_mesh();
  if (!mesh || mesh->edges_num == 0) {
    params.set_default_remaining_outputs();
    return;
  }

  const int root_vertex = params.extract_input<int>("Root Vertex"_ustr);
  const auto prefix = params.extract_input<std::string>("Name Prefix"_ustr);
  const bke::MeshFieldContext field_context(*mesh, bke::AttrDomain::Edge);
  fn::FieldEvaluator evaluator(field_context, mesh->edges_num);
  evaluator.set_selection(params.extract_input<Field<bool>>("Selection"_ustr));
  evaluator.evaluate();
  const IndexMask selection = evaluator.get_evaluated_selection_as_mask();
  const Span<float3> positions = mesh->vert_positions();
  const Span<int2> edges = mesh->edges();

  /* Edges absent from the selection, and edges already considered by the traversal, are skipped. */
  Vector<int> selected_edge_indices;
  Vector<int2> selected_edges;
  selection.foreach_index([&](const int edge) {
    const int2 vertices = edges[edge];
    const float length_sq = math::distance_squared(positions[vertices[0]], positions[vertices[1]]);
    if (std::isfinite(length_sq) && length_sq > 1e-12f) {
      selected_edge_indices.append(edge);
      selected_edges.append(vertices);
    }
  });
  if (selected_edges.is_empty()) {
    params.set_default_remaining_outputs();
    return;
  }

  Array<int> edge_offsets, corner_edges;
  const GroupedSpan<int> vert_to_edge = bke::mesh::build_vert_to_edge_map(
      selected_edges, mesh->verts_num, edge_offsets, corner_edges);
  Array<bool> unvisited_edges(selected_edges.size(), true);
  MutableSpan<int> adjacency = corner_edges;
  for (const int vert : positions.index_range()) {
    /* A stable choice of parent is needed at joins in cyclic graphs. */
    auto neighbors = adjacency.slice(vert_to_edge.offsets[vert]);
    std::sort(neighbors.begin(), neighbors.end());
  }

  struct Bone {
    int edge;
    int head;
    int tail;
    int parent;
  };
  constexpr int unvisited = -2;
  Array<int> last_bone(mesh->verts_num, unvisited);
  Vector<Bone> bones;
  bones.reserve(selected_edges.size());
  Vector<int> pending;
  bool has_cycle = false;

  auto traverse_component = [&](const int root) {
    if (last_bone[root] != unvisited || vert_to_edge[root].is_empty()) {
      return;
    }
    pending.clear();
    pending.append(root);
    last_bone[root] = -1;
    for (int i = 0; i < pending.size(); i++) {
      const int head = pending[i];
      for (const int local_edge : vert_to_edge[head]) {
        if (!unvisited_edges[local_edge]) {
          continue;
        }
        unvisited_edges[local_edge] = false;
        const int edge = selected_edge_indices[local_edge];
        const int tail = bke::mesh::edge_other_vert(edges[edge], head);
        if (last_bone[tail] != unvisited) {
          has_cycle = true;
          continue;
        }
        last_bone[tail] = bones.append_and_get_index({edge, head, tail, last_bone[head]});
        pending.append(tail);
      }
    }
  };

  if (positions.index_range().contains(root_vertex)) {
    traverse_component(root_vertex);
  }
  /* Starting at a leaf gives a tree component exactly one root bone. A component with
   * no endpoints falls back to its lowest connected vertex below. */
  for (const int vertex : positions.index_range()) {
    if (vert_to_edge[vertex].size() == 1) {
      traverse_component(vertex);
    }
  }
  for (const int vertex : positions.index_range()) {
    traverse_component(vertex);
  }
  if (has_cycle) {
    params.error_message_add(NodeWarningType::Info,
                             TIP_("Cycle-closing edges were skipped to keep a bone hierarchy"));
  }

  auto armature = std::make_unique<bke::ArmatureGeometry>(bones.size());
  MutableSpan<std::string> names = armature->names_for_write();
  MutableSpan<int> parents = armature->parent_indices_for_write();
  MutableSpan<float4x4> rest = armature->rest_transforms_for_write();
  MutableSpan<float4x4> world = armature->world_transforms_for_write();
  for (const int index : bones.index_range()) {
    const Bone &bone = bones[index];
    names[index] = fmt::format("{}.{:03d}", prefix, bone.edge);
    parents[index] = bone.parent;
    rest[index] = world[index] = edge_transform(positions[bone.head], positions[bone.tail]);
  }
  params.set_output("Armature"_ustr, GeometrySet::from_armature(armature.release()));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeEdgeToArmature"_ustr);
  ntype.ui_name = "Edge to Armature";
  ntype.ui_description = "Build a branching bone hierarchy from selected mesh edges";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_edge_to_armature_cc
