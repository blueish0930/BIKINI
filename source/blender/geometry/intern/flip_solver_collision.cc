/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "flip_solver_private.hh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"
#include "BKE_volume.hh"
#include "BKE_volume_grid.hh"

#include "BLI_index_range.hh"
#include "BLI_kdopbvh.hh"
#include "BLI_map.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "DNA_mesh_types.h"
#include "DNA_volume_types.h"

#ifdef WITH_OPENVDB
#  include <openvdb/openvdb.h>
#  include <openvdb/tools/Interpolation.h>
#endif

namespace blender::geometry {

namespace {

struct ColliderBvhData {
  Span<float3> positions;
  Span<int3> triangles;
};

static bool finite_float3(const float3 &value)
{
  return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

static float length_squared(const float3 &value)
{
  return value.x * value.x + value.y * value.y + value.z * value.z;
}

static float3 safe_normalize(const float3 &v, const float3 &fallback = float3(0.0f, 0.0f, 1.0f))
{
  const float len_sq = length_squared(v);
  if (len_sq > 1.0e-20f) {
    return v / std::sqrt(len_sq);
  }
  return fallback;
}

static uint64_t fnv1a_bytes(uint64_t hash, const void *data, const size_t length)
{
  const auto *bytes = static_cast<const unsigned char *>(data);
  for (size_t i = 0; i < length; ++i) {
    hash = (hash ^ uint64_t(bytes[i])) * 1099511628211ULL;
  }
  return hash;
}

static void nearest_triangle_callback(void *userdata,
                                      const int index,
                                      const float co[3],
                                      BVHTreeNearest *nearest)
{
  const ColliderBvhData &data = *static_cast<const ColliderBvhData *>(userdata);
  const int3 tri = data.triangles[index];
  float closest[3];
  closest_on_tri_to_point_v3(
      closest, co, data.positions[tri.x], data.positions[tri.y], data.positions[tri.z]);
  const float3 delta = float3(closest) - float3(co);
  const float distance_sq = length_squared(delta);
  if (distance_sq >= nearest->dist_sq) {
    return;
  }
  nearest->index = index;
  nearest->dist_sq = distance_sq;
  copy_v3_v3(nearest->co, closest);
  normal_tri_v3(nearest->no, data.positions[tri.x], data.positions[tri.y], data.positions[tri.z]);
}

static int ray_intersection_count(const BVHTree &tree,
                                  const ColliderBvhData &data,
                                  const float3 &origin,
                                  const float3 &direction)
{
  int intersections = 0;
  BLI_bvhtree_ray_cast_all_cpp(
      tree,
      origin,
      direction,
      0.0f,
      BVH_RAYCAST_DIST_MAX,
      [&](const int index, const BVHTreeRay &ray, BVHTreeRayHit & /*hit*/) {
        const int3 tri = data.triangles[index];
        float distance;
        if (isect_ray_tri_epsilon_v3(ray.origin,
                                     ray.direction,
                                     data.positions[tri.x],
                                     data.positions[tri.y],
                                     data.positions[tri.z],
                                     &distance,
                                     nullptr,
                                     1.0e-7f) &&
            distance > 1.0e-6f)
        {
          intersections++;
        }
      });
  return intersections;
}

/**
 * Robust watertight inside test using antipodal ray pairs.
 * Inside a closed manifold, BOTH +d and -d rays have odd intersection parity.
 * Near an open single-sheet mesh (e.g., tilted ramp), +d and -d cannot both be odd,
 * preventing false half-space interior classification on thin shells.
 */
static bool point_is_inside_closed_mesh(const BVHTree &tree,
                                        const ColliderBvhData &data,
                                        const float3 &position)
{
  const float3 d1 = math::normalize(float3(1.0f, 0.0137f, 0.0079f));
  const bool odd_p1 = (ray_intersection_count(tree, data, position, d1) & 1) != 0;
  if (!odd_p1) {
    /* Fast path for exterior points: confirm with antipodal ray only if needed. */
    return false;
  }
  const bool odd_n1 = (ray_intersection_count(tree, data, position, -d1) & 1) != 0;
  if (odd_n1) {
    return true;
  }
  /* Disagreement between +d1 and -d1 (edge graze or open sheet): tie-break with a second pair. */
  const float3 d2 = math::normalize(float3(-0.0113f, 1.0f, 0.0091f));
  const bool odd_p2 = (ray_intersection_count(tree, data, position, d2) & 1) != 0;
  const bool odd_n2 = (ray_intersection_count(tree, data, position, -d2) & 1) != 0;
  return odd_p2 && odd_n2;
}

static void set_static_fallback(const Mesh &mesh, PreparedFlipCollider &r_prepared)
{
  r_prepared.previous_positions.as_mutable_span().copy_from(mesh.vert_positions());
  r_prepared.vertex_velocities.fill(float3(0.0f));
  r_prepared.max_speed = 0.0f;
  r_prepared.animated = false;
}

static bool topology_matches_by_index(const Mesh &current, const Mesh &previous)
{
  if (current.verts_num != previous.verts_num || current.faces_num != previous.faces_num ||
      current.corners_num != previous.corners_num ||
      current.corner_tris().size() != previous.corner_tris().size())
  {
    return false;
  }
  return std::equal(current.corner_verts().begin(),
                    current.corner_verts().end(),
                    previous.corner_verts().begin()) &&
         std::equal(current.corner_tris().begin(),
                    current.corner_tris().end(),
                    previous.corner_tris().begin());
}

static bool map_previous_positions_by_id(const Mesh &current,
                                         const Mesh &previous,
                                         MutableSpan<float3> r_previous_positions)
{
  const bke::AttributeAccessor current_attributes = current.attributes();
  const bke::AttributeAccessor previous_attributes = previous.attributes();
  const bke::AttributeReader<int> current_ids = current_attributes.lookup<int>(
      "id", bke::AttrDomain::Point);
  const bke::AttributeReader<int> previous_ids = previous_attributes.lookup<int>(
      "id", bke::AttrDomain::Point);
  if (!current_ids || !previous_ids || current_ids.varray.size() != current.verts_num ||
      previous_ids.varray.size() != previous.verts_num)
  {
    return false;
  }

  Map<int, int> previous_index_by_id;
  previous_index_by_id.reserve(previous.verts_num);
  for (const int64_t i : IndexRange(previous.verts_num)) {
    const int id = previous_ids.varray[i];
    if (previous_index_by_id.contains(id)) {
      return false;
    }
    previous_index_by_id.add_new(id, int(i));
  }
  const Span<float3> previous_positions = previous.vert_positions();
  for (const int64_t i : IndexRange(current.verts_num)) {
    const int *previous_index = previous_index_by_id.lookup_ptr(current_ids.varray[i]);
    if (previous_index == nullptr) {
      return false;
    }
    r_previous_positions[i] = previous_positions[*previous_index];
  }
  return true;
}

static void extract_per_triangle_collider_attributes(const Mesh &mesh,
                                                     PreparedFlipCollider &r_prepared)
{
  const Span<int> tri_faces = mesh.corner_tri_faces();
  const int num_tris = int(r_prepared.triangles.size());
  if (num_tris == 0 || tri_faces.size() != num_tris) {
    return;
  }

  const bke::AttributeAccessor attributes = mesh.attributes();

  if (const bke::AttributeReader<float> reader = attributes.lookup<float>(
          flip_names::attr_collider_friction, bke::AttrDomain::Face))
  {
    r_prepared.tri_friction.reinitialize(num_tris);
    for (const int64_t t : IndexRange(num_tris)) {
      const float val = reader.varray[tri_faces[t]];
      r_prepared.tri_friction[t] = std::isfinite(val) ? std::clamp(val, 0.0f, 10.0f) :
                                                        r_prepared.friction;
    }
  }

  if (const bke::AttributeReader<float> reader = attributes.lookup<float>(
          flip_names::attr_collider_bounce, bke::AttrDomain::Face))
  {
    r_prepared.tri_bounce.reinitialize(num_tris);
    for (const int64_t t : IndexRange(num_tris)) {
      const float val = reader.varray[tri_faces[t]];
      r_prepared.tri_bounce[t] = std::isfinite(val) ? std::clamp(val, 0.0f, 2.0f) :
                                                      r_prepared.bounce;
    }
  }

  if (const bke::AttributeReader<float> reader = attributes.lookup<float>(
          flip_names::attr_collider_stick, bke::AttrDomain::Face))
  {
    r_prepared.tri_stick.reinitialize(num_tris);
    for (const int64_t t : IndexRange(num_tris)) {
      const float val = reader.varray[tri_faces[t]];
      r_prepared.tri_stick[t] = std::isfinite(val) ? std::clamp(val, 0.0f, 1.0f) :
                                                     r_prepared.stick;
    }
  }

  if (const bke::AttributeReader<float> reader = attributes.lookup<float>(
          flip_names::attr_collider_thickness, bke::AttrDomain::Face))
  {
    r_prepared.tri_thickness.reinitialize(num_tris);
    for (const int64_t t : IndexRange(num_tris)) {
      const float val = reader.varray[tri_faces[t]];
      r_prepared.tri_thickness[t] = std::isfinite(val) ? std::max(val, 0.0f) :
                                                         r_prepared.thickness;
    }
  }

  if (const bke::AttributeReader<bool> reader = attributes.lookup<bool>(
          flip_names::attr_collider_kill, bke::AttrDomain::Face))
  {
    r_prepared.tri_kill.reinitialize(num_tris);
    for (const int64_t t : IndexRange(num_tris)) {
      r_prepared.tri_kill[t] = uint8_t(reader.varray[tri_faces[t]] ? 1 : 0);
    }
  }
}

static float max_collider_thickness(const PreparedFlipCollider &prepared)
{
  float max_t = prepared.thickness;
  for (const float t : prepared.tri_thickness) {
    max_t = std::max(max_t, t);
  }
  return max_t;
}

static float3 apply_contact_velocity_response(const float3 &dynamic_vel,
                                              const float3 &solid_vel,
                                              const float3 &normal,
                                              const float friction,
                                              const float bounce,
                                              const float stick)
{
  const float f = std::clamp(friction, 0.0f, 10.0f);
  const float e = std::clamp(bounce, 0.0f, 2.0f);
  const float s = std::clamp(stick, 0.0f, 1.0f);

  const float3 v_rel = dynamic_vel - solid_vel;
  const float vn = math::dot(v_rel, normal);
  const float3 v_rel_t = v_rel - vn * normal;

  float3 v_rel_n_new = float3(0.0f);
  float3 v_rel_t_new = v_rel_t;

  if (vn < 0.0f) {
    v_rel_n_new = (-e * vn) * normal;
    const float vt_len = std::sqrt(length_squared(v_rel_t));
    if (vt_len > 1.0e-7f) {
      const float coulomb = std::max(0.0f, 1.0f - f * (1.0f + e) * (-vn) / vt_len);
      v_rel_t_new = (1.0f - s) * coulomb * v_rel_t;
    }
    else {
      v_rel_t_new = float3(0.0f);
    }
  }
  else {
    v_rel_n_new = vn * normal;
    const float drag_f = std::clamp(f * 0.25f, 0.0f, 1.0f);
    v_rel_t_new = (1.0f - s) * (1.0f - drag_f) * v_rel_t;
  }

  return solid_vel + v_rel_n_new + v_rel_t_new;
}

#ifdef WITH_OPENVDB

struct CollisionVdbViews {
  bke::VolumeTreeAccessToken sdf_token;
  bke::VolumeTreeAccessToken vel_token;
  const openvdb::FloatGrid *sdf_grid = nullptr;
  const openvdb::Vec3SGrid *vel_grid = nullptr;
  float sdf_voxel_size = 0.1f;

  bool init(const Volume *volume)
  {
    if (volume == nullptr) {
      return false;
    }
    const bke::VolumeGridData *sdf_data = BKE_volume_grid_find(volume, flip_names::grid_collision);
    if (sdf_data == nullptr || sdf_data->grid_type() != VolumeGridType::VOLUME_GRID_FLOAT) {
      return false;
    }
    const openvdb::GridBase &base_sdf = sdf_data->grid(this->sdf_token);
    this->sdf_grid = dynamic_cast<const openvdb::FloatGrid *>(&base_sdf);
    if (this->sdf_grid == nullptr) {
      return false;
    }
    const openvdb::Vec3d vs = this->sdf_grid->voxelSize();
    this->sdf_voxel_size = std::max(float(std::min({vs.x(), vs.y(), vs.z()})), 1.0e-5f);

    const bke::VolumeGridData *vel_data = BKE_volume_grid_find(volume,
                                                               flip_names::grid_collision_vel);
    if (vel_data != nullptr && vel_data->grid_type() == VolumeGridType::VOLUME_GRID_VECTOR_FLOAT) {
      const openvdb::GridBase &base_vel = vel_data->grid(this->vel_token);
      this->vel_grid = dynamic_cast<const openvdb::Vec3SGrid *>(&base_vel);
    }
    return true;
  }
};

static FlipColliderSample sample_vdb_collider_point(
    const openvdb::tools::GridSampler<openvdb::FloatGrid::ConstAccessor,
                                      openvdb::tools::BoxSampler> &sdf_sampler,
    const openvdb::tools::GridSampler<openvdb::Vec3SGrid::ConstAccessor,
                                      openvdb::tools::BoxSampler> *vel_sampler,
    const float sdf_voxel_size,
    const FlipCollisionSettings &defaults,
    const float3 &world_pos)
{
  FlipColliderSample result;
  const openvdb::Vec3R p(world_pos.x, world_pos.y, world_pos.z);
  const float raw_phi = sdf_sampler.wsSample(p);
  if (!std::isfinite(raw_phi)) {
    return result;
  }

  result.phi = raw_phi - std::max(defaults.thickness, 0.0f);

  const double h = double(0.5f * sdf_voxel_size);
  const float gx = sdf_sampler.wsSample(openvdb::Vec3R(p.x() + h, p.y(), p.z())) -
                   sdf_sampler.wsSample(openvdb::Vec3R(p.x() - h, p.y(), p.z()));
  const float gy = sdf_sampler.wsSample(openvdb::Vec3R(p.x(), p.y() + h, p.z())) -
                   sdf_sampler.wsSample(openvdb::Vec3R(p.x(), p.y() - h, p.z()));
  const float gz = sdf_sampler.wsSample(openvdb::Vec3R(p.x(), p.y(), p.z() + h)) -
                   sdf_sampler.wsSample(openvdb::Vec3R(p.x(), p.y(), p.z() - h));
  result.normal = safe_normalize(float3(gx, gy, gz), float3(0.0f, 0.0f, 1.0f));
  result.closest_position = world_pos - result.phi * result.normal;

  if (vel_sampler != nullptr) {
    const openvdb::Vec3f v = vel_sampler->wsSample(p);
    const float3 v3(v.x(), v.y(), v.z());
    result.velocity = finite_float3(v3) ? (v3 * defaults.velocity_scale) : float3(0.0f);
  }
  else {
    result.velocity = float3(0.0f);
  }

  result.friction = std::clamp(defaults.friction, 0.0f, 10.0f);
  result.bounce = std::clamp(defaults.bounce, 0.0f, 2.0f);
  result.stick = std::clamp(defaults.stick, 0.0f, 1.0f);
  result.kill = defaults.kill_particles;
  result.valid = true;
  return result;
}

static float compute_vdb_velocity_max_speed(const openvdb::Vec3SGrid &vel_grid,
                                            const float velocity_scale)
{
  float max_sq = 0.0f;
  for (auto iter = vel_grid.cbeginValueOn(); iter.test(); ++iter) {
    const openvdb::Vec3f v = *iter;
    const float sq = v.x() * v.x() + v.y() * v.y() + v.z() * v.z();
    if (std::isfinite(sq) && sq > max_sq) {
      max_sq = sq;
    }
  }
  return std::sqrt(max_sq) * std::abs(velocity_scale);
}

#endif /* WITH_OPENVDB */

}  // namespace

/* -------------------------------------------------------------------- */
/** \name Legacy & Shared Single-Mesh Collider Query (`FlipColliderQuery`)
 * \{ */

FlipColliderQuery::~FlipColliderQuery()
{
  if (tree_ != nullptr) {
    BLI_bvhtree_free(tree_);
    tree_ = nullptr;
  }
}

bool FlipColliderQuery::build(const PreparedFlipCollider &prepared,
                              const float alpha,
                              std::string &r_error)
{
  if (tree_ != nullptr) {
    BLI_bvhtree_free(tree_);
    tree_ = nullptr;
  }
  prepared_ = &prepared;
  if (!prepared.enabled || prepared.triangles.is_empty()) {
    return true;
  }

  positions_.reinitialize(prepared.current_positions.size());
  const float clamped_alpha = std::clamp(alpha, 0.0f, 1.0f);
  threading::parallel_for(positions_.index_range(), 2048, [&](const IndexRange range) {
    for (const int64_t i : range) {
      positions_[i] = math::interpolate(
          prepared.previous_positions[i], prepared.current_positions[i], clamped_alpha);
    }
  });

  tree_ = BLI_bvhtree_new(int(prepared.triangles.size()), 0.0f, 4, 6);
  if (tree_ == nullptr) {
    r_error = "Unable to allocate FLIP collider BVH";
    return false;
  }
  for (const int64_t i : prepared.triangles.index_range()) {
    const int3 tri = prepared.triangles[i];
    const float3 points[3] = {positions_[tri.x], positions_[tri.y], positions_[tri.z]};
    BLI_bvhtree_insert(tree_, int(i), points[0], 3);
  }
  BLI_bvhtree_balance(tree_);

  bounds_min_ = positions_.first();
  bounds_max_ = positions_.first();
  for (const float3 &position : positions_.as_span().drop_front(1)) {
    bounds_min_.x = std::min(bounds_min_.x, position.x);
    bounds_min_.y = std::min(bounds_min_.y, position.y);
    bounds_min_.z = std::min(bounds_min_.z, position.z);
    bounds_max_.x = std::max(bounds_max_.x, position.x);
    bounds_max_.y = std::max(bounds_max_.y, position.y);
    bounds_max_.z = std::max(bounds_max_.z, position.z);
  }
  const float pad = max_collider_thickness(prepared);
  bounds_min_ -= float3(pad);
  bounds_max_ += float3(pad);
  return true;
}

FlipColliderSample FlipColliderQuery::sample(const float3 &position) const
{
  FlipColliderSample result;
  if (tree_ == nullptr || prepared_ == nullptr) {
    return result;
  }

  ColliderBvhData data{positions_, prepared_->triangles};
  BVHTreeNearest nearest;
  nearest.index = -1;
  nearest.dist_sq = std::numeric_limits<float>::max();
  copy_v3_v3(nearest.co, position);
  BLI_bvhtree_find_nearest(tree_, position, &nearest, nearest_triangle_callback, &data);
  if (nearest.index < 0) {
    return result;
  }

  const bool outside_bounds = position.x < bounds_min_.x || position.x > bounds_max_.x ||
                              position.y < bounds_min_.y || position.y > bounds_max_.y ||
                              position.z < bounds_min_.z || position.z > bounds_max_.z;
  const bool inside = !outside_bounds && point_is_inside_closed_mesh(*tree_, data, position);

  const int tri_idx = nearest.index;
  const int3 tri = prepared_->triangles[tri_idx];
  float barycentric[3];
  float closest[3];
  closest_on_tri_to_point_v3(
      closest, barycentric, position, positions_[tri.x], positions_[tri.y], positions_[tri.z]);
  result.closest_position = float3(closest);

  const float local_thickness = (!prepared_->tri_thickness.is_empty()) ?
                                    prepared_->tri_thickness[tri_idx] :
                                    prepared_->thickness;
  const float unsigned_distance = std::sqrt(std::max(nearest.dist_sq, 0.0f));
  result.phi = (inside ? -unsigned_distance : unsigned_distance) - local_thickness;

  float3 normal = inside ? (result.closest_position - position) :
                           (position - result.closest_position);
  if (length_squared(normal) > 1.0e-20f) {
    result.normal = math::normalize(normal);
  }
  else {
    float tri_no[3];
    normal_tri_v3(tri_no, positions_[tri.x], positions_[tri.y], positions_[tri.z]);
    result.normal = safe_normalize(float3(tri_no));
  }

  result.velocity = prepared_->vertex_velocities[tri.x] * barycentric[0] +
                    prepared_->vertex_velocities[tri.y] * barycentric[1] +
                    prepared_->vertex_velocities[tri.z] * barycentric[2];
  result.thickness = local_thickness;
  result.friction = (!prepared_->tri_friction.is_empty()) ? prepared_->tri_friction[tri_idx] :
                                                            prepared_->friction;
  result.bounce = (!prepared_->tri_bounce.is_empty()) ? prepared_->tri_bounce[tri_idx] :
                                                        prepared_->bounce;
  result.stick = (!prepared_->tri_stick.is_empty()) ? prepared_->tri_stick[tri_idx] :
                                                      prepared_->stick;
  result.kill = (!prepared_->tri_kill.is_empty()) ? (prepared_->tri_kill[tri_idx] != 0) :
                                                    prepared_->kill_particles;
  result.valid = true;
  return result;
}

bool FlipColliderQuery::is_built() const
{
  return tree_ != nullptr;
}

const float3 &FlipColliderQuery::bounds_min() const
{
  return bounds_min_;
}

const float3 &FlipColliderQuery::bounds_max() const
{
  return bounds_max_;
}

uint64_t FlipColliderQuery::cache_key() const
{
  if (tree_ == nullptr || prepared_ == nullptr) {
    return 0;
  }
  uint64_t hash = 14695981039346656037ULL;
  const auto add_span = [&](const auto span) {
    const uint64_t size = uint64_t(span.size());
    hash = fnv1a_bytes(hash, &size, sizeof(size));
    if (!span.is_empty()) {
      hash = fnv1a_bytes(hash, span.data(), size_t(span.size_in_bytes()));
    }
  };
  add_span(positions_.as_span());
  add_span(prepared_->triangles.as_span());
  add_span(prepared_->vertex_velocities.as_span());
  add_span(prepared_->tri_thickness.as_span());
  hash = fnv1a_bytes(hash, &prepared_->thickness, sizeof(prepared_->thickness));
  return hash;
}

bool prepare_flip_collider(const FlipColliderInput &input,
                           const float frame_dt,
                           PreparedFlipCollider &r_prepared,
                           FlipSolverStats *stats,
                           std::string &r_error)
{
  r_prepared = PreparedFlipCollider();
  r_prepared.thickness = std::max(input.settings.thickness, 0.0f);
  r_prepared.friction = std::clamp(input.settings.friction, 0.0f, 10.0f);
  r_prepared.bounce = std::clamp(input.settings.bounce, 0.0f, 2.0f);
  r_prepared.stick = std::clamp(input.settings.stick, 0.0f, 1.0f);
  r_prepared.kill_particles = input.settings.kill_particles;

  if (input.settings.mode == FlipCollisionMode::Disabled) {
    return true;
  }
  if (input.current_mesh == nullptr || input.current_mesh->verts_num == 0 ||
      input.current_mesh->faces_num == 0)
  {
    if (stats != nullptr && input.collision_volume == nullptr) {
      stats->collider_missing = true;
    }
    return true;
  }

  const Mesh &current = *input.current_mesh;
  r_prepared.current_positions.reinitialize(current.verts_num);
  r_prepared.current_positions.as_mutable_span().copy_from(current.vert_positions());
  r_prepared.previous_positions.reinitialize(current.verts_num);
  r_prepared.previous_positions.as_mutable_span().copy_from(current.vert_positions());
  r_prepared.vertex_velocities.reinitialize(current.verts_num);
  r_prepared.vertex_velocities.fill(float3(0.0f));
  r_prepared.triangles.reinitialize(current.corner_tris().size());

  const Span<int> corner_verts = current.corner_verts();
  const Span<int3> corner_tris = current.corner_tris();
  for (const int64_t i : corner_tris.index_range()) {
    const int3 corners = corner_tris[i];
    r_prepared.triangles[i] = int3(
        corner_verts[corners.x], corner_verts[corners.y], corner_verts[corners.z]);
  }

  for (const float3 &position : r_prepared.current_positions) {
    if (!finite_float3(position)) {
      if (stats != nullptr) {
        stats->collider_non_finite = true;
      }
      r_error = "FLIP collider contains non-finite positions";
      return false;
    }
  }

  extract_per_triangle_collider_attributes(current, r_prepared);

  r_prepared.enabled = !r_prepared.triangles.is_empty();
  if (stats != nullptr) {
    stats->collider_triangles = int(r_prepared.triangles.size());
  }

  const float vel_scale = std::isfinite(input.settings.velocity_scale) ?
                              input.settings.velocity_scale :
                              1.0f;

  if (input.settings.mode == FlipCollisionMode::Animated && frame_dt > 0.0f) {
    if (input.settings.motion_source == FlipColliderMotionSource::PreviousGeometry) {
      if (input.previous_mesh == nullptr) {
        /* Fallback: check if `velocity` attribute was authored by `FLIP Collide` on the mesh. */
        const bke::AttributeAccessor attributes = current.attributes();
        const std::optional<bke::AttributeMetaData> vel_meta = attributes.lookup_meta_data(
            flip_names::attr_velocity);
        if (vel_meta && vel_meta->domain == bke::AttrDomain::Point &&
            vel_meta->data_type == bke::AttrType::Float3)
        {
          const VArray<float3> velocities = *attributes.lookup<float3>(
              flip_names::attr_velocity, bke::AttrDomain::Point);
          velocities.materialize(r_prepared.vertex_velocities.as_mutable_span());
          for (const int64_t i : r_prepared.current_positions.index_range()) {
            r_prepared.vertex_velocities[i] *= vel_scale;
            r_prepared.previous_positions[i] = r_prepared.current_positions[i] -
                                               frame_dt * r_prepared.vertex_velocities[i];
          }
          r_prepared.animated = true;
        }
        else {
          if (stats != nullptr) {
            stats->collider_previous_missing = true;
          }
          set_static_fallback(current, r_prepared);
        }
      }
      else {
        const Mesh &previous = *input.previous_mesh;
        bool topology_matches = current.verts_num == previous.verts_num &&
                                current.corner_tris().size() == previous.corner_tris().size();
        if (topology_matches) {
          const bool mapped_by_id = map_previous_positions_by_id(
              current, previous, r_prepared.previous_positions);
          if (!mapped_by_id) {
            topology_matches = topology_matches_by_index(current, previous);
            if (topology_matches) {
              r_prepared.previous_positions.as_mutable_span().copy_from(previous.vert_positions());
            }
          }
        }
        if (!topology_matches) {
          if (stats != nullptr) {
            stats->collider_topology_mismatch = true;
          }
          set_static_fallback(current, r_prepared);
        }
        else {
          for (const int64_t i : r_prepared.current_positions.index_range()) {
            r_prepared.vertex_velocities[i] =
                ((r_prepared.current_positions[i] - r_prepared.previous_positions[i]) / frame_dt) *
                vel_scale;
          }
          r_prepared.animated = true;
        }
      }
    }
    else {
      const bke::AttributeAccessor attributes = current.attributes();
      std::string attr_name = input.velocity_attribute;
      std::optional<bke::AttributeMetaData> meta = attributes.lookup_meta_data(attr_name);
      if (!meta && attr_name == flip_names::attr_velocity) {
        meta = attributes.lookup_meta_data(flip_names::attr_velocity_houdini);
        if (meta) {
          attr_name = std::string(flip_names::attr_velocity_houdini);
        }
      }
      if (!meta) {
        if (stats != nullptr) {
          stats->collider_velocity_missing = true;
        }
        set_static_fallback(current, r_prepared);
      }
      else if (meta->domain != bke::AttrDomain::Point || meta->data_type != bke::AttrType::Float3)
      {
        if (stats != nullptr) {
          stats->collider_velocity_invalid_type = true;
        }
        set_static_fallback(current, r_prepared);
      }
      else {
        const VArray<float3> velocities = *attributes.lookup<float3>(attr_name,
                                                                     bke::AttrDomain::Point);
        velocities.materialize(r_prepared.vertex_velocities.as_mutable_span());
        for (const int64_t i : r_prepared.current_positions.index_range()) {
          r_prepared.vertex_velocities[i] *= vel_scale;
          r_prepared.previous_positions[i] = r_prepared.current_positions[i] -
                                             frame_dt * r_prepared.vertex_velocities[i];
        }
        r_prepared.animated = true;
      }
    }
  }

  r_prepared.max_speed = 0.0f;
  for (const float3 &velocity : r_prepared.vertex_velocities) {
    if (!finite_float3(velocity)) {
      if (stats != nullptr) {
        stats->collider_non_finite = true;
      }
      r_error = "FLIP collider contains non-finite velocity";
      return false;
    }
    r_prepared.max_speed = std::max(r_prepared.max_speed, std::sqrt(length_squared(velocity)));
  }

  /* Compute swept AABB covering both previous and current keyframes plus max thickness. */
  float3 bmin = r_prepared.current_positions.first();
  float3 bmax = r_prepared.current_positions.first();
  for (const int64_t i : r_prepared.current_positions.index_range()) {
    const float3 p0 = r_prepared.previous_positions[i];
    const float3 p1 = r_prepared.current_positions[i];
    bmin.x = std::min({bmin.x, p0.x, p1.x});
    bmin.y = std::min({bmin.y, p0.y, p1.y});
    bmin.z = std::min({bmin.z, p0.z, p1.z});
    bmax.x = std::max({bmax.x, p0.x, p1.x});
    bmax.y = std::max({bmax.y, p0.y, p1.y});
    bmax.z = std::max({bmax.z, p0.z, p1.z});
  }
  const float pad = max_collider_thickness(r_prepared);
  r_prepared.bounds_min = bmin - float3(pad);
  r_prepared.bounds_max = bmax + float3(pad);

  if (stats != nullptr) {
    stats->collider_max_speed = std::max(stats->collider_max_speed, r_prepared.max_speed);
  }
  return true;
}

bool resolve_flip_particle_collision(const FlipColliderQuery &query,
                                     const float3 &old_position,
                                     float3 &position,
                                     float3 &velocity,
                                     const float margin,
                                     const float friction)
{
  if (!query.is_built()) {
    return false;
  }
  const float safe_margin = std::max(margin, 0.0f);
  const float3 bounds_min = query.bounds_min() - float3(safe_margin);
  const float3 bounds_max = query.bounds_max() + float3(safe_margin);
  if (std::max(old_position.x, position.x) < bounds_min.x ||
      std::min(old_position.x, position.x) > bounds_max.x ||
      std::max(old_position.y, position.y) < bounds_min.y ||
      std::min(old_position.y, position.y) > bounds_max.y ||
      std::max(old_position.z, position.z) < bounds_min.z ||
      std::min(old_position.z, position.z) > bounds_max.z)
  {
    return false;
  }

  FlipColliderSample sample = query.sample(position);
  if (!sample.valid || sample.phi >= safe_margin) {
    return false;
  }

  const FlipColliderSample old_sample = query.sample(old_position);
  if (old_sample.valid && old_sample.phi > safe_margin) {
    float low = 0.0f;
    float high = 1.0f;
    for ([[maybe_unused]] const int64_t iteration : IndexRange(8)) {
      const float middle = 0.5f * (low + high);
      const FlipColliderSample middle_sample = query.sample(
          math::interpolate(old_position, position, middle));
      if (middle_sample.valid && middle_sample.phi < safe_margin) {
        high = middle;
      }
      else {
        low = middle;
      }
    }
    position = math::interpolate(old_position, position, high);
    sample = query.sample(position);
  }
  if (!sample.valid || sample.phi >= safe_margin) {
    return false;
  }

  position += (safe_margin - sample.phi + std::max(1.0e-6f, safe_margin * 0.01f)) * sample.normal;
  velocity = apply_contact_velocity_response(
      velocity, sample.velocity, sample.normal, friction, sample.bounce, sample.stick);
  return true;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Houdini-Aligned Volume + Surface Multi-Collider System
 * \{ */

bool FlipMultiColliderSystem::prepare(const FlipColliderInput *collider,
                                      const float frame_dt,
                                      const float voxel_size,
                                      FlipSolverStats *stats,
                                      std::string &r_error,
                                      const bool build_cpu_bvh)
{
  mesh_collider_ = PreparedFlipCollider();
  collision_volume_ = nullptr;
  default_settings_ = FlipCollisionSettings();
  voxel_size_ = std::max(voxel_size, 1.0e-5f);
  current_alpha_ = -1.0f;
  static_cache_key_ = 0;
  has_mesh_ = false;
  has_volume_ = false;

  if (collider == nullptr || collider->settings.mode == FlipCollisionMode::Disabled) {
    return true;
  }

  default_settings_ = collider->settings;

#ifdef WITH_OPENVDB
  if (collider->collision_volume != nullptr && default_settings_.use_volume_collide) {
    CollisionVdbViews views;
    if (views.init(collider->collision_volume)) {
      collision_volume_ = collider->collision_volume;
      has_volume_ = true;
      if (views.vel_grid != nullptr) {
        const float vdb_max_speed = compute_vdb_velocity_max_speed(
            *views.vel_grid, default_settings_.velocity_scale);
        mesh_collider_.max_speed = std::max(mesh_collider_.max_speed, vdb_max_speed);
        if (stats != nullptr) {
          stats->collider_max_speed = std::max(stats->collider_max_speed, vdb_max_speed);
        }
      }
    }
  }
#endif

  if (collider->current_mesh != nullptr && collider->current_mesh->verts_num > 0 &&
      collider->current_mesh->faces_num > 0)
  {
    const float prev_max_speed = mesh_collider_.max_speed;
    if (!prepare_flip_collider(*collider, frame_dt, mesh_collider_, stats, r_error)) {
      return false;
    }
    mesh_collider_.max_speed = std::max(mesh_collider_.max_speed, prev_max_speed);
    has_mesh_ = mesh_collider_.enabled;
    if (stats != nullptr) {
      stats->collider_max_speed = std::max(stats->collider_max_speed, mesh_collider_.max_speed);
      if (max_collider_thickness(mesh_collider_) > 2.0f * voxel_size_) {
        stats->collider_thickness_large = true;
      }
    }
  }

  if (!has_mesh_ && !has_volume_) {
    if (stats != nullptr) {
      stats->collider_missing = true;
    }
    return true;
  }

  /* Pre-build static mesh BVH only when CPU path needs it; CUDA builds/caches its own GPU BVH. */
  if (has_mesh_ && !mesh_collider_.animated && build_cpu_bvh) {
    if (!update_substep(1.0f, r_error)) {
      return false;
    }
  }
  else {
    uint64_t key = 14695981039346656037ULL;
    if (has_mesh_) {
      const int64_t nv = mesh_collider_.current_positions.size();
      const int64_t nt = mesh_collider_.triangles.size();
      key = fnv1a_bytes(key, &nv, sizeof(nv));
      key = fnv1a_bytes(key, &nt, sizeof(nt));
      key = fnv1a_bytes(key, &mesh_collider_.bounds_min, sizeof(float3));
      key = fnv1a_bytes(key, &mesh_collider_.bounds_max, sizeof(float3));
      key = fnv1a_bytes(key, &mesh_collider_.thickness, sizeof(float));
    }
    const uintptr_t vol_ptr = reinterpret_cast<uintptr_t>(collision_volume_);
    key = fnv1a_bytes(key, &vol_ptr, sizeof(vol_ptr));
    key = fnv1a_bytes(key, &voxel_size_, sizeof(voxel_size_));
    static_cache_key_ = key;
  }

  return true;
}

bool FlipMultiColliderSystem::update_substep(const float alpha_end, std::string &r_error)
{
  const float clamped_alpha = std::clamp(alpha_end, 0.0f, 1.0f);
  if (has_mesh_) {
    const bool needs_build = !mesh_query_.is_built() ||
                             (mesh_collider_.animated &&
                              std::abs(clamped_alpha - current_alpha_) > 1.0e-6f);
    if (needs_build) {
      if (!mesh_query_.build(mesh_collider_, clamped_alpha, r_error)) {
        return false;
      }
    }
  }

  current_alpha_ = clamped_alpha;

  uint64_t key = mesh_query_.is_built() ? mesh_query_.cache_key() : 14695981039346656037ULL;
  const uintptr_t vol_ptr = reinterpret_cast<uintptr_t>(collision_volume_);
  key = fnv1a_bytes(key, &vol_ptr, sizeof(vol_ptr));
  key = fnv1a_bytes(key, &voxel_size_, sizeof(voxel_size_));
  static_cache_key_ = key;
  return true;
}

void FlipMultiColliderSystem::rasterize_to_sparse_grid(FlipSparseMacGrid &grid) const
{
  const int64_t total_voxels = grid.total_voxels();
  if (total_voxels <= 0) {
    return;
  }

  const float background_phi = std::max(6.0f * grid.dx, 1.0f);
  if (grid.phi_solid.size() != total_voxels) {
    grid.phi_solid.reinitialize(total_voxels);
  }
  if (grid.solid_vel_cell.size() != total_voxels) {
    grid.solid_vel_cell.reinitialize(total_voxels);
  }
  for (int a = 0; a < 3; ++a) {
    if (grid.solid_vel[a].size() != total_voxels) {
      grid.solid_vel[a].reinitialize(total_voxels);
    }
  }

  threading::parallel_for(IndexRange(total_voxels), 8192, [&](const IndexRange range) {
    for (const int64_t idx : range) {
      grid.phi_solid[idx] = background_phi;
      grid.solid_vel_cell[idx] = float3(0.0f);
      grid.solid_vel[0][idx] = 0.0f;
      grid.solid_vel[1][idx] = 0.0f;
      grid.solid_vel[2][idx] = 0.0f;
    }
  });

  if (!is_enabled()) {
    return;
  }

  const bool use_animated_mesh_only = has_mesh_ && mesh_collider_.animated &&
                                      mesh_query_.is_built();
  bool rasterized_vdb = false;

  /* 1. Evaluate prebuilt OpenVDB `collision` & `collisionvel` across active tiles.
   *    Skipped when an animated mesh collider is active, since the frame-end VDB (`alpha = 1.0`)
   *    would otherwise create a stationary phantom wall during intermediate substeps. */
#ifdef WITH_OPENVDB
  if (has_collision_volume() && !use_animated_mesh_only) {
    CollisionVdbViews views;
    if (views.init(collision_volume_)) {
      rasterized_vdb = true;
      const float thickness = std::max(default_settings_.thickness, 0.0f);
      const float vel_scale = std::isfinite(default_settings_.velocity_scale) ?
                                  default_settings_.velocity_scale :
                                  1.0f;
      threading::parallel_for(IndexRange(grid.num_tiles), 4, [&](const IndexRange tile_range) {
        const openvdb::FloatGrid::ConstAccessor sdf_acc = views.sdf_grid->getConstAccessor();
        const openvdb::tools::GridSampler<openvdb::FloatGrid::ConstAccessor,
                                          openvdb::tools::BoxSampler>
            sdf_sampler(sdf_acc, views.sdf_grid->transform());

        std::optional<openvdb::Vec3SGrid::ConstAccessor> vel_acc;
        std::optional<openvdb::tools::GridSampler<openvdb::Vec3SGrid::ConstAccessor,
                                                  openvdb::tools::BoxSampler>>
            vel_sampler;
        if (views.vel_grid != nullptr) {
          vel_acc.emplace(views.vel_grid->getConstAccessor());
          vel_sampler.emplace(*vel_acc, views.vel_grid->transform());
        }

        for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
          const int64_t base = int64_t(tid) << 9;
          for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
            const float3 pos = grid.cell_center_world(tid, loc);
            const openvdb::Vec3R wp(pos.x, pos.y, pos.z);
            const float raw_phi = sdf_sampler.wsSample(wp);
            if (!std::isfinite(raw_phi)) {
              continue;
            }
            const float phi = raw_phi - thickness;
            if (phi < grid.phi_solid[base + loc]) {
              grid.phi_solid[base + loc] = phi;
              if (vel_sampler.has_value()) {
                const openvdb::Vec3f v = vel_sampler->wsSample(wp);
                const float3 v3(v.x(), v.y(), v.z());
                grid.solid_vel_cell[base + loc] = finite_float3(v3) ? (v3 * vel_scale) :
                                                                      float3(0.0f);
              }
            }
          }
        }
      });
    }
  }
#endif

  /* 2. Rasterize triangulated mesh collider onto active tiles overlapping its padded AABB.
   *    Runs when no static VDB was rasterized (standalone mesh mode) OR when animated mesh
   *    interpolation is active. Skipped for static VDB colliders to avoid redundant BVH raycasts
   *    while keeping `mesh_query_` live for swept `resolve_particle_contact`. */
  if (has_mesh_ && mesh_query_.is_built() && (!rasterized_vdb || use_animated_mesh_only)) {
    const float narrow_band = std::max(4.5f * grid.dx, 0.5f * grid.dx);
    const float3 mesh_bmin = mesh_query_.bounds_min() - float3(narrow_band);
    const float3 mesh_bmax = mesh_query_.bounds_max() + float3(narrow_band);
    const float tile_span = float(FLIP_TILE_DIM) * grid.dx;

    threading::parallel_for(IndexRange(grid.num_tiles), 1, [&](const IndexRange tile_range) {
      for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
        const int3 tc = grid.tile_coords[tid];
        const float3 tile_min = grid.origin + float3(float(tc.x << 3),
                                                     float(tc.y << 3),
                                                     float(tc.z << 3)) *
                                                  grid.dx;
        const float3 tile_max = tile_min + float3(tile_span);
        if (tile_max.x < mesh_bmin.x || tile_min.x > mesh_bmax.x || tile_max.y < mesh_bmin.y ||
            tile_min.y > mesh_bmax.y || tile_max.z < mesh_bmin.z || tile_min.z > mesh_bmax.z)
        {
          continue;
        }

        const int64_t base = int64_t(tid) << 9;
        for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
          const float3 pos = grid.cell_center_world(tid, loc);
          if (pos.x < mesh_bmin.x || pos.x > mesh_bmax.x || pos.y < mesh_bmin.y ||
              pos.y > mesh_bmax.y || pos.z < mesh_bmin.z || pos.z > mesh_bmax.z)
          {
            continue;
          }
          const FlipColliderSample s = mesh_query_.sample(pos);
          if (s.valid && s.phi < grid.phi_solid[base + loc]) {
            grid.phi_solid[base + loc] = s.phi;
            grid.solid_vel_cell[base + loc] = s.velocity;
          }
        }
      }
    });
  }

  /* 3. Populate staggered MAC face solid velocities from cell-centered solid velocities. */
  threading::parallel_for(IndexRange(grid.num_tiles), 4, [&](const IndexRange tile_range) {
    for (const int64_t tid_i64 : tile_range) {
      const int tid = int(tid_i64);
      const int64_t base = int64_t(tid) << 9;
      for (int loc = 0; loc < FLIP_TILE_VOXELS; ++loc) {
        const int64_t v_pos = base + loc;
        const float phi_pos = grid.phi_solid[v_pos];
        const float3 vel_pos = grid.solid_vel_cell[v_pos];

        for (int a = 0; a < 3; ++a) {
          const int v_neg = grid.neighbor_voxel(
              tid, loc, -int(a == 0), -int(a == 1), -int(a == 2));
          if (v_neg < 0) {
            grid.solid_vel[a][v_pos] = vel_pos[a];
            continue;
          }
          const float phi_neg = grid.phi_solid[v_neg];
          const float3 vel_neg = grid.solid_vel_cell[v_neg];
          /* Prefer solid-side cell velocity if one side is far outside the narrow band. */
          const bool pos_near = phi_pos < 3.0f * grid.dx;
          const bool neg_near = phi_neg < 3.0f * grid.dx;
          if (pos_near && neg_near) {
            grid.solid_vel[a][v_pos] = 0.5f * (vel_neg[a] + vel_pos[a]);
          }
          else if (pos_near) {
            grid.solid_vel[a][v_pos] = vel_pos[a];
          }
          else if (neg_near) {
            grid.solid_vel[a][v_pos] = vel_neg[a];
          }
          else {
            grid.solid_vel[a][v_pos] = 0.0f;
          }
        }
      }
    }
  });
}

FlipColliderSample FlipMultiColliderSystem::sample(const float3 &world_pos) const
{
  FlipColliderSample best;
  const bool use_animated_mesh_only = has_mesh_ && mesh_collider_.animated &&
                                      mesh_query_.is_built();

#ifdef WITH_OPENVDB
  if (has_collision_volume() && !use_animated_mesh_only) {
    CollisionVdbViews views;
    if (views.init(collision_volume_)) {
      const openvdb::FloatGrid::ConstAccessor sdf_acc = views.sdf_grid->getConstAccessor();
      const openvdb::tools::GridSampler<openvdb::FloatGrid::ConstAccessor,
                                        openvdb::tools::BoxSampler>
          sdf_sampler(sdf_acc, views.sdf_grid->transform());

      std::optional<openvdb::Vec3SGrid::ConstAccessor> vel_acc;
      std::optional<openvdb::tools::GridSampler<openvdb::Vec3SGrid::ConstAccessor,
                                                openvdb::tools::BoxSampler>>
          vel_sampler;
      if (views.vel_grid != nullptr) {
        vel_acc.emplace(views.vel_grid->getConstAccessor());
        vel_sampler.emplace(*vel_acc, views.vel_grid->transform());
      }

      const FlipColliderSample vdb_sample = sample_vdb_collider_point(
          sdf_sampler,
          vel_sampler.has_value() ? &(*vel_sampler) : nullptr,
          views.sdf_voxel_size,
          default_settings_,
          world_pos);
      if (vdb_sample.valid) {
        best = vdb_sample;
      }
    }
  }
#endif

  if (has_mesh_ && mesh_query_.is_built()) {
    const FlipColliderSample mesh_sample = mesh_query_.sample(world_pos);
    if (mesh_sample.valid && (!best.valid || mesh_sample.phi < best.phi)) {
      best = mesh_sample;
    }
  }

  return best;
}

FlipContactResult FlipMultiColliderSystem::resolve_particle_contact(
    const FlipSparseMacGrid &grid,
    const float3 &old_pos,
    const float3 &candidate_pos,
    const float3 &dynamic_vel,
    const FlipParticleCollisionMode mode,
    const float margin) const
{
  FlipContactResult result;
  result.position = candidate_pos;
  result.velocity = dynamic_vel;

  if (!is_enabled()) {
    return result;
  }

  const float safe_margin = std::max(margin, 0.0f);
  const float push_eps = std::max(1.0e-5f, safe_margin * 0.05f);
  float3 pos = candidate_pos;
  float3 vel = dynamic_vel;
  bool any_hit = false;
  float3 last_normal = float3(0.0f, 0.0f, 1.0f);

  /* Phase A: Swept thin-shell / surface mesh BVH contact (when enabled and mesh present). */
  if (mode == FlipParticleCollisionMode::SweptMeshAndSDF && has_surface_mesh() &&
      mesh_query_.is_built())
  {
    const float3 bmin = mesh_query_.bounds_min() - float3(safe_margin + grid.dx);
    const float3 bmax = mesh_query_.bounds_max() + float3(safe_margin + grid.dx);
    const bool seg_overlaps_aabb = !(std::max(old_pos.x, pos.x) < bmin.x ||
                                     std::min(old_pos.x, pos.x) > bmax.x ||
                                     std::max(old_pos.y, pos.y) < bmin.y ||
                                     std::min(old_pos.y, pos.y) > bmax.y ||
                                     std::max(old_pos.z, pos.z) < bmin.z ||
                                     std::min(old_pos.z, pos.z) > bmax.z);
    if (seg_overlaps_aabb) {
      /* 1. Swept segment raycast against interpolated collider triangles to stop tunneling
       *    through thin shells or fast paddles. */
      const float3 seg = pos - old_pos;
      const float seg_len = std::sqrt(length_squared(seg));
      bool ray_hit_handled = false;

      if (seg_len > 1.0e-7f && !mesh_collider_.triangles.is_empty()) {
        const float3 dir = seg / seg_len;
        const Span<float3> interp_pos = mesh_query_.interpolated_positions();
        ColliderBvhData bvh_data{interp_pos, mesh_collider_.triangles};
        /* Perform swept ray query via nearest-hit callback on temporary raycast using
         * mesh_query_.sample bisection or direct ray test along segment. */
        const FlipColliderSample end_s = mesh_query_.sample(pos);
        const FlipColliderSample start_s = mesh_query_.sample(old_pos);

        /* Detect either penetration at endpoint OR sign/side crossing across a thin sheet
         * by checking intermediate point along the segment when segment is long. */
        bool crossed_or_hit = (end_s.valid && end_s.phi < safe_margin);
        float hit_t = 1.0f;
        if (!crossed_or_hit && start_s.valid && end_s.valid) {
          /* Check if segment crossed a zero-thickness thin shell (normal flips opposite side). */
          if (math::dot(start_s.normal, end_s.normal) < -0.25f &&
              start_s.phi < seg_len + safe_margin && end_s.phi < seg_len + safe_margin)
          {
            const int num_probes = std::clamp(int(std::ceil(seg_len / std::max(0.25f * grid.dx, 1.0e-4f))),
                                              2,
                                              16);
            for (int k = 1; k < num_probes; ++k) {
              const float t = float(k) / float(num_probes);
              const float3 probe_p = old_pos + t * seg;
              const FlipColliderSample ps = mesh_query_.sample(probe_p);
              if (ps.valid &&
                  (ps.phi < safe_margin || math::dot(ps.normal, start_s.normal) < -0.25f))
              {
                crossed_or_hit = true;
                hit_t = t;
                break;
              }
            }
          }
        }

        if (crossed_or_hit) {
          if (start_s.valid && start_s.phi > -0.5f * std::max(start_s.thickness, 0.05f * grid.dx))
          {
            float lo = 0.0f;
            float hi = hit_t;
            for (int iter = 0; iter < 8; ++iter) {
              const float mid = 0.5f * (lo + hi);
              const FlipColliderSample ms = mesh_query_.sample(old_pos + mid * seg);
              const bool bad = ms.valid &&
                               (ms.phi < safe_margin ||
                                math::dot(ms.normal, start_s.normal) < -0.25f);
              if (bad) {
                hi = mid;
              }
              else {
                lo = mid;
              }
            }
            const float3 contact_p = old_pos + lo * seg;
            FlipColliderSample cs = mesh_query_.sample(contact_p);
            if (cs.valid) {
              if (cs.kill) {
                result.collided = true;
                result.killed = true;
                result.position = contact_p;
                result.normal = cs.normal;
                return result;
              }
              float3 n = cs.normal;
              if (math::dot(n, dir) > 0.0f && math::dot(start_s.normal, dir) < 0.0f) {
                n = start_s.normal;
              }
              n = safe_normalize(n);
              const bool is_thin_cloth = (cs.thickness > 1.0e-6f && cs.collider_id < 0);
              const float pen = std::max(0.0f, safe_margin - cs.phi);
              float3 col_vel = cs.velocity;
              float push = std::max(0.0f, safe_margin - cs.phi) + push_eps;
              if (is_thin_cloth) {
                const float vlen = math::length(col_vel);
                if (vlen > 2.5f) {
                  col_vel *= (2.5f / vlen);
                }
                push = std::min(push, 0.4f * grid.dx);
              }
              const float pen_clamp = push;
              const float3 rem = (1.0f - lo) * seg;
              const float3 rem_t = rem - std::min(0.0f, math::dot(rem, n)) * n;
              const float slip = (1.0f - std::clamp(cs.stick, 0.0f, 1.0f)) *
                                 (1.0f - std::clamp(cs.friction, 0.0f, 1.0f));
              pos = contact_p + pen_clamp * n + slip * rem_t;
              vel = apply_contact_velocity_response(vel,
                                                    col_vel,
                                                    n,
                                                    cs.friction,
                                                    is_thin_cloth ? 0.0f : cs.bounce,
                                                    cs.stick);
              last_normal = n;
              any_hit = true;
              ray_hit_handled = true;
            }
          }
        }
      }

      /* 2. Direct endpoint mesh SDF push-out (handles moving collider sweeping into particle). */
      if (!ray_hit_handled) {
        const FlipColliderSample ms = mesh_query_.sample(pos);
        const float target_m = (ms.valid && ms.phi < 0.0f) ?
                                   std::max(safe_margin, 0.25f * grid.dx) :
                                   safe_margin;
        if (ms.valid && ms.phi < target_m) {
          if (ms.kill) {
            result.collided = true;
            result.killed = true;
            result.position = pos;
            result.normal = ms.normal;
            return result;
          }
          const bool is_thin_cloth = (ms.thickness > 1.0e-6f && ms.collider_id < 0);
          const float3 n = safe_normalize(ms.normal);
          float3 col_vel = ms.velocity;
          float push = target_m - ms.phi + push_eps;
          if (is_thin_cloth) {
            const float vlen = math::length(col_vel);
            if (vlen > 2.5f) {
              col_vel *= (2.5f / vlen);
            }
            push = std::min(push, 0.4f * grid.dx);
          }
          pos += push * n;
          vel = apply_contact_velocity_response(
              vel, col_vel, n, ms.friction, is_thin_cloth ? 0.0f : ms.bounce, ms.stick);
          last_normal = n;
          any_hit = true;
        }
      }
    }
  }

  /* Phase B: Volume / Grid SDF `movetoiso` Newton push-out (up to 6 iterations).
   * Strictly projects any particle with solid SDF < 0 out to >= 0.25*dx along grad(phi_s). */
  if (!grid.phi_solid.is_empty() && grid.num_tiles > 0) {
    const float bg_phi = std::max(6.0f * grid.dx, 1.0f);
    for (int iter = 0; iter < 6; ++iter) {
      const float phi = grid.sample_cell_scalar(grid.phi_solid, pos, bg_phi);
      const float target_m = (phi < 0.0f) ? std::max(safe_margin, 0.25f * grid.dx) : safe_margin;
      if (!std::isfinite(phi) || phi >= target_m) {
        break;
      }

      if (default_settings_.kill_particles && !has_surface_mesh()) {
        result.collided = true;
        result.killed = true;
        result.position = pos;
        return result;
      }

      const float3 grad = grid.sample_cell_gradient(grid.phi_solid, pos, bg_phi);
      float3 n = safe_normalize(grad, last_normal);
      float3 u_solid = grid.sample_cell_vec3(grid.solid_vel_cell, pos, float3(0.0f));
      float friction = default_settings_.friction;
      float bounce = default_settings_.bounce;
      float stick = default_settings_.stick;

      /* If mesh surface is present, query per-face interaction parameters at contact point. */
      if (has_surface_mesh() && mesh_query_.is_built()) {
        const FlipColliderSample ms = mesh_query_.sample(pos);
        if (ms.valid && ms.phi < target_m + grid.dx) {
          if (ms.kill) {
            result.collided = true;
            result.killed = true;
            result.position = pos;
            result.normal = ms.normal;
            return result;
          }
          friction = ms.friction;
          bounce = ms.bounce;
          stick = ms.stick;
          if (length_squared(grad) <= 1.0e-12f) {
            n = safe_normalize(ms.normal, last_normal);
          }
          if (length_squared(u_solid) <= 1.0e-12f) {
            u_solid = ms.velocity;
          }
        }
      }

      pos += (target_m - phi + push_eps) * n;
      vel = apply_contact_velocity_response(vel, u_solid, n, friction, bounce, stick);
      last_normal = n;
      any_hit = true;
    }
  }

  result.collided = any_hit;
  result.position = pos;
  result.velocity = vel;
  result.velocity_impulse = vel - dynamic_vel;
  result.normal = last_normal;
  return result;
}

/** \} */

}  // namespace blender::geometry
