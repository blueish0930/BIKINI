/* SPDX-FileCopyrightText: 2026 Blender Authors
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>

#include "BLI_math_geom_c.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "BKE_armature_geometry.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"

#include "GEO_armature_skinning.hh"
#include "GEO_rig_surface.hh"

namespace blender::geometry {

namespace {
struct VoxelGrid {
  int3 size;
  float3 origin;
  float step;

  int index(const int3 p) const { return p.x + size.x * (p.y + size.y * p.z); }
  int3 coord(const int i) const {
    return {i % size.x, (i / size.x) % size.y, i / (size.x * size.y)};
  }
  bool contains(const int3 p) const {
    return p.x >= 0 && p.y >= 0 && p.z >= 0 && p.x < size.x && p.y < size.y &&
           p.z < size.z;
  }
  int3 cell(const float3 p) const {
    const float3 v = (p - origin) / step;
    return {int(std::clamp(v.x, 0.0f, float(size.x - 1))),
            int(std::clamp(v.y, 0.0f, float(size.y - 1))),
            int(std::clamp(v.z, 0.0f, float(size.z - 1)))};
  }
  float3 center(const int3 p) const {
    return origin + step * (float3(p) + float3(0.5f));
  }
};

constexpr int3 axes[] = {{1, 0, 0},  {-1, 0, 0}, {0, 1, 0},
                         {0, -1, 0}, {0, 0, 1},  {0, 0, -1}};
enum Cell : uint8_t { Empty, Surface, Outside };

float segment_distance(const float3 p, const float3 a, const float3 b) {
  const float3 ab = b - a;
  const float t = std::clamp(math::dot(p - a, ab) /
                                 std::max(math::length_squared(ab), 1e-12f),
                             0.0f, 1.0f);
  return math::distance(p, a + t * ab);
}

Array<int> project_to_surface(const VoxelGrid &grid, const Span<uint8_t> cells,
                              Vector<int> &queue) {
  Array<int> seed(cells.size(), -1);
  queue.clear();
  for (int i : cells.index_range()) {
    if (cells[i] == Surface) {
      seed[i] = i;
      queue.append(i);
    }
  }
  for (int i = 0; i < queue.size(); i++) {
    const int3 p = grid.coord(queue[i]);
    for (const int3 d : axes) {
      const int3 q = p + d;
      if (grid.contains(q) && seed[grid.index(q)] < 0) {
        const int j = grid.index(q);
        seed[j] = seed[queue[i]];
        queue.append(j);
      }
    }
  }
  return seed;
}
} // namespace

bool capture_bone_voxel_weights(const Mesh &mesh,
                                const bke::ArmatureGeometry &armature,
                                const IndexMask &selection, int resolution,
                                const float falloff,
                                const bool validate_interior,
                                const int max_influences,
                                VertexSkinWeights &weights) {
  const Span<float3> points = mesh.vert_positions();
  weights.offsets_data = Array<int>(points.size() + 1, 0);
  weights.bone_indices.clear();
  weights.bone_weights.clear();
  if (points.is_empty() || selection.is_empty()) {
    return true;
  }
  float3 lo = points.first(), hi = points.first();
  for (const float3 p : points) {
    for (int a = 0; a < 3; a++) {
      if (!std::isfinite(p[a])) {
        return false;
      }
      lo[a] = std::min(lo[a], p[a]);
      hi[a] = std::max(hi[a], p[a]);
    }
  }
  resolution = std::clamp(resolution, 16, 256);
  const float3 ext = hi - lo;
  const float step = std::max({ext.x, ext.y, ext.z, 1e-6f}) / resolution;
  if (!std::isfinite(step)) {
    return false;
  }
  const VoxelGrid grid{{int(std::ceil(ext.x / step)) + 4,
                        int(std::ceil(ext.y / step)) + 4,
                        int(std::ceil(ext.z / step)) + 4},
                       lo - float3(2.0f * step),
                       step};
  Array<uint8_t> cells(grid.size.x * grid.size.y * grid.size.z, Empty);
  for (const float3 p : points) {
    cells[grid.index(grid.cell(p))] = Surface;
  }
  for (const int2 edge : mesh.edges()) {
    const float3 a = points[edge.x];
    const float3 b = points[edge.y];
    const int samples =
        std::max(1, int(std::ceil(2.0f * math::distance(a, b) / step)));
    for (const int i : IndexRange(1, samples - 1)) {
      const float3 point = math::interpolate(a, b, float(i) / samples);
      cells[grid.index(grid.cell(point))] = Surface;
    }
  }
  const Span<int> corner_verts = mesh.corner_verts();
  const float margin = 0.87f * step;
  for (const int3 tri : mesh.corner_tris()) {
    const float3 a = points[corner_verts[tri.x]],
                 b = points[corner_verts[tri.y]],
                 c = points[corner_verts[tri.z]];
    float3 bb_min, bb_max;
    for (int axis = 0; axis < 3; axis++) {
      bb_min[axis] = std::min({a[axis], b[axis], c[axis]}) - margin;
      bb_max[axis] = std::max({a[axis], b[axis], c[axis]}) + margin;
    }
    const int3 from = grid.cell(bb_min), to = grid.cell(bb_max);
    for (int z = from.z; z <= to.z; z++) {
      for (int y = from.y; y <= to.y; y++) {
        for (int x = from.x; x <= to.x; x++) {
          const int3 v(x, y, z);
          const float3 p = grid.center(v);
          float3 nearest;
          closest_on_tri_to_point_v3(nearest, p, a, b, c);
          if (math::distance_squared(nearest, p) <= margin * margin) {
            cells[grid.index(v)] = Surface;
          }
        }
      }
    }
  }
  Vector<int> queue;
  if (validate_interior) {
    queue.append(0);
    cells[0] = Outside;
    for (int i = 0; i < queue.size(); i++) {
      const int3 p = grid.coord(queue[i]);
      for (const int3 d : axes) {
        const int3 q = p + d;
        if (grid.contains(q) && cells[grid.index(q)] == Empty) {
          cells[grid.index(q)] = Outside;
          queue.append(grid.index(q));
        }
      }
    }
  }
  auto occupied = [&](int i) {
    return cells[i] == Surface || (validate_interior && cells[i] == Empty);
  };
  const Array<int> surface_seed = project_to_surface(grid, cells, queue);
  queue.clear_and_shrink();

  using Distance = std::pair<float, int>;
  const float inf = std::numeric_limits<float>::infinity();
  Array<float> distance(cells.size());
  Array<Vector<Distance, 4>> best(points.size());
  const int cap = std::max(1, max_influences);
  auto insert = [&](const int v, const float cost, const int bone) {
    auto &list = best[v];
    if (list.size() == cap && list.last().first <= cost) {
      return;
    }
    const auto it =
        std::lower_bound(list.begin(), list.end(), Distance{cost, bone});
    list.insert(it - list.begin(), {cost, bone});
    if (list.size() > cap) {
      list.pop_last();
    }
  };
  selection.foreach_index([&](const int bone) {
    const float4x4 &m = armature.rest_transforms()[bone];
    const float3 head = m.location(), tail = head + float3(m.y_axis());
    const float len = math::distance(head, tail);
    if (!std::isfinite(len)) {
      return;
    }
    distance.fill(inf);
    std::priority_queue<Distance, std::vector<Distance>, std::greater<Distance>>
        open;
    const int samples =
        int(std::clamp(std::ceil(2.0f * len / step), 1.0f, 2048.0f));
    for (int i = 0; i <= samples; i++) {
      const float3 p = math::interpolate(head, tail, float(i) / samples);
      const int cell = grid.index(grid.cell(p));
      const int seed = occupied(cell) ? cell : surface_seed[cell];
      const float cost =
          segment_distance(grid.center(grid.coord(seed)), head, tail);
      if (cost < distance[seed]) {
        open.emplace(cost, seed);
        distance[seed] = cost;
      }
    }
    while (!open.empty()) {
      const auto [cost, i] = open.top();
      open.pop();
      if (cost > distance[i]) {
        continue;
      }
      const int3 p = grid.coord(i);
      for (int z = -1; z <= 1; z++) {
        for (int y = -1; y <= 1; y++) {
          for (int x = -1; x <= 1; x++) {
            if (x == 0 && y == 0 && z == 0) {
              continue;
            }
            const int3 q = p + int3(x, y, z);
            if (!grid.contains(q)) {
              continue;
            }
            const int j = grid.index(q);
            const float next =
                cost + step * std::sqrt(float(x * x + y * y + z * z));
            if (occupied(j) && next < distance[j]) {
              distance[j] = next;
              open.emplace(next, j);
            }
          }
        }
      }
    }
    for (int i : points.index_range()) {
      const float cost = distance[grid.index(grid.cell(points[i]))];
      if (std::isfinite(cost)) {
        insert(i, cost, bone);
      }
    }
  });
  const float power = std::lerp(8.0f, 2.0f, std::clamp(falloff, 0.0f, 1.0f));
  for (int i : points.index_range()) {
    weights.offsets_data[i] = weights.bone_indices.size();
    auto &list = best[i];
    if (list.is_empty()) {
      /* An open or detached island may have no occupied path to any seed. */
      selection.foreach_index([&](const int bone) {
        const auto &m = armature.rest_transforms()[bone];
        const float3 a = m.location();
        const float dist =
            segment_distance(points[i], a, a + float3(m.y_axis()));
        if (std::isfinite(dist)) {
          insert(i, dist, bone);
        }
      });
    }
    if (!list.is_empty()) {
      float total = 0.0f;
      const float closest = std::max(list.first().first, step * 0.25f);
      for (auto &[cost, bone] : list) {
        cost = std::pow(closest / std::max(cost, step * 0.25f), power);
        total += cost;
        weights.bone_indices.append(bone);
      }
      for (const auto &[cost, bone] : list) {
        weights.bone_weights.append(cost / total);
      }
    }
  }
  weights.offsets_data.last() = weights.bone_indices.size();
  return true;
}

static void smooth(const Span<int2> edges, const GroupedSpan<int> adjacency,
                   const Span<bool> pinned, const int iterations,
                   const float factor, Array<float3> &positions) {
  Array<float3> next(positions.size());
  for (int step = 0; step < iterations; step++) {
    threading::parallel_for(
        positions.index_range(), 2048, [&](const IndexRange range) {
          for (int i : range) {
            const Span<int> neighbors = adjacency[i];
            if (pinned[i] || neighbors.is_empty()) {
              next[i] = positions[i];
              continue;
            }
            float3 sum(0);
            for (int edge : neighbors) {
              sum += positions[bke::mesh::edge_other_vert(edges[edge], i)];
            }
            next[i] = math::interpolate(positions[i],
                                        sum / float(neighbors.size()), factor);
          }
        });
    std::swap(next, positions);
  }
}

static Array<float3> surface_normals(const Mesh &mesh,
                                     const Span<float3> coordinates) {
  Array<float3> normals(mesh.verts_num, float3(0));
  const Span<int> corners = mesh.corner_verts();
  for (int3 tri : mesh.corner_tris()) {
    const int a = corners[tri.x], b = corners[tri.y], c = corners[tri.z];
    const float3 n = math::cross(coordinates[b] - coordinates[a],
                                 coordinates[c] - coordinates[a]);
    normals[a] += n;
    normals[b] += n;
    normals[c] += n;
  }
  return normals;
}

static float3 tangent_for(const float3 edge, const float3 normal) {
  return math::normalize(edge - normal * math::dot(normal, edge));
}

bool apply_delta_mush(Mesh &deformed, const Mesh &rest,
                      const IndexMask &selection, const VArray<float> &blend,
                      int iterations, float factor, const bool pin_borders) {
  if (rest.verts_num != deformed.verts_num ||
      rest.edges() != deformed.edges() ||
      rest.face_offsets() != deformed.face_offsets() ||
      rest.corner_verts() != deformed.corner_verts()) {
    return false;
  }
  iterations = std::clamp(iterations, 0, 200);
  factor = std::clamp(factor, 0.0f, 1.0f);
  if (selection.is_empty() || iterations == 0 || factor == 0.0f) {
    return true;
  }
  const auto edges = rest.edges();
  Array<int> offsets, edge_indices;
  const GroupedSpan<int> adjacent = bke::mesh::build_vert_to_edge_map(
      edges, rest.verts_num, offsets, edge_indices);
  Array<bool> pinned(rest.verts_num, false);
  if (pin_borders) {
    Array<int> face_count(rest.edges_num, 0);
    for (int e : rest.corner_edges()) {
      ++face_count[e];
    }
    for (int e : edges.index_range()) {
      if (face_count[e] == 1) {
        pinned[edges[e].x] = pinned[edges[e].y] = true;
      }
    }
  }
  const Span<float3> original_rest = rest.vert_positions();
  Array<float3> a(original_rest), b(deformed.vert_positions());
  smooth(edges, adjacent, pinned, iterations, factor, a);
  smooth(edges, adjacent, pinned, iterations, factor, b);
  const Array<float3> rest_normals = surface_normals(rest, a);
  const Array<float3> def_normals = surface_normals(rest, b);
  MutableSpan<float3> result = deformed.vert_positions_for_write();
  selection.foreach_index([&](const int i) {
    if (pinned[i]) {
      return;
    }
    const float3 na = math::normalize(rest_normals[i]),
                 nb = math::normalize(def_normals[i]);
    int j = -1;
    float best = 1e-12f;
    for (const int edge : adjacent[i]) {
      const int neighbor = bke::mesh::edge_other_vert(edges[edge], i);
      const float3 v = a[neighbor] - a[i];
      const float size = math::length_squared(v - na * math::dot(na, v));
      if (size > best) {
        best = size;
        j = neighbor;
      }
    }
    if (j < 0) {
      return;
    }
    const float3 ta = tangent_for(a[j] - a[i], na),
                 tb = tangent_for(b[j] - b[i], nb);
    if (std::min({math::length_squared(na), math::length_squared(nb),
                  math::length_squared(tb)}) < 0.5f) {
      return;
    }
    const float3 delta = original_rest[i] - a[i];
    const float3 detail =
        tb * math::dot(ta, delta) +
        math::cross(nb, tb) * math::dot(math::cross(na, ta), delta) +
        nb * math::dot(na, delta);
    result[i] = math::interpolate(result[i], b[i] + detail,
                                  std::clamp(blend[i], 0.0f, 1.0f));
  });
  deformed.tag_positions_changed();
  return true;
}

} // namespace blender::geometry
