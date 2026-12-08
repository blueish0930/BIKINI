/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup bke
 */

#include <algorithm>
#include <deque>

#include "BLI_bounds.hh"
#include "BLI_index_mask.hh"
#include "BLI_listbase.hh"
#include "BLI_math_matrix.hh"
#include "BLI_memory_counter.hh"

#include "DNA_action_types.h"
#include "DNA_armature_types.h"
#include "DNA_object_types.h"

#include "BKE_action.hh"
#include "BKE_armature.hh"
#include "BKE_armature_geometry.hh"
#include "BKE_attribute.hh"

#include "attribute_storage_access.hh"

namespace blender::bke {

ArmatureGeometry::ArmatureGeometry() = default;

ArmatureGeometry::ArmatureGeometry(const int bones_num) {
  this->resize(bones_num);
}

ArmatureGeometry::ArmatureGeometry(const ArmatureGeometry &other)
    : bones_num_(other.bones_num_), names_(other.names_),
      attributes_(other.attributes_),
      custom_shape_geometries_(other.custom_shape_geometries_),
      name_to_index_cache_(other.name_to_index_cache_),
      topological_order_cache_(other.topological_order_cache_),
      children_cache_(other.children_cache_) {}

ArmatureGeometry::ArmatureGeometry(ArmatureGeometry &&other)
    : bones_num_(other.bones_num_), names_(std::move(other.names_)),
      attributes_(std::move(other.attributes_)),
      custom_shape_geometries_(std::move(other.custom_shape_geometries_)),
      name_to_index_cache_(std::move(other.name_to_index_cache_)),
      topological_order_cache_(std::move(other.topological_order_cache_)),
      children_cache_(std::move(other.children_cache_)) {
  other.bones_num_ = 0;
}

ArmatureGeometry::~ArmatureGeometry() = default;

ArmatureGeometry &ArmatureGeometry::operator=(const ArmatureGeometry &other) {
  if (this == &other) {
    return *this;
  }
  std::destroy_at(this);
  new (this) ArmatureGeometry(other);
  return *this;
}

ArmatureGeometry &ArmatureGeometry::operator=(ArmatureGeometry &&other) {
  if (this == &other) {
    return *this;
  }
  std::destroy_at(this);
  new (this) ArmatureGeometry(std::move(other));
  return *this;
}

void ArmatureGeometry::resize(const int bones_num) {
  BLI_assert(bones_num >= 0);
  const int old_num = bones_num_;
  names_.resize(bones_num);
  attributes_.resize(AttrDomain::Bone, bones_num);
  bones_num_ = bones_num;

  if (bones_num > old_num) {
    const IndexRange new_range(old_num, bones_num - old_num);
    this->parent_indices_for_write().slice(new_range).fill(-1);
    this->rest_transforms_for_write().slice(new_range).fill(
        float4x4::identity());
    this->world_transforms_for_write().slice(new_range).fill(
        float4x4::identity());
  }

  this->tag_names_changed();
  this->tag_topology_changed();
}

int ArmatureGeometry::add_bone(std::string name, const int parent_index,
                               const float4x4 &rest_transform,
                               const float4x4 &world_transform) {
  const int index = bones_num_;
  this->resize(bones_num_ + 1);
  names_[index] = std::move(name);
  this->parent_indices_for_write()[index] = parent_index;
  this->rest_transforms_for_write()[index] = rest_transform;
  this->world_transforms_for_write()[index] = world_transform;
  this->tag_names_changed();
  this->tag_topology_changed();
  return index;
}

int ArmatureGeometry::add_bone(std::string name, const int parent_index,
                               const float4x4 &rest_transform) {
  return this->add_bone(std::move(name), parent_index, rest_transform,
                        rest_transform);
}

void ArmatureGeometry::remove(const IndexMask &mask,
                              const AttributeFilter &attribute_filter) {
  const int old_num = bones_num_;
  const int new_num = mask.size();

  if (new_num == old_num) {
    return;
  }

  Array<int> old_to_new(old_num, -1);
  mask.foreach_index(
      [&](const int old_i, const int new_i) { old_to_new[old_i] = new_i; });

  ArmatureGeometry new_armature(new_num);
  new_armature.custom_shape_geometries_ = custom_shape_geometries_;

  /* Copy names. */
  MutableSpan<std::string> new_names = new_armature.names_for_write();
  mask.foreach_index([&](const int old_i, const int new_i) {
    new_names[new_i] = names_[old_i];
  });

  /* Gather all attributes (including custom attributes allowed by filter). */
  gather_attributes(this->attributes(), AttrDomain::Bone, AttrDomain::Bone,
                    attribute_filter, mask,
                    new_armature.attributes_for_write());

  /* Always ensure built-in transforms and remapped parent indices are valid. */
  const Span<int> old_parents = this->parent_indices();
  const Span<float4x4> old_rest = this->rest_transforms();
  const Span<float4x4> old_world = this->world_transforms();

  MutableSpan<int> new_parents = new_armature.parent_indices_for_write();
  MutableSpan<float4x4> new_rest = new_armature.rest_transforms_for_write();
  MutableSpan<float4x4> new_world = new_armature.world_transforms_for_write();

  mask.foreach_index([&](const int old_i, const int new_i) {
    const int old_parent =
        (old_i < old_parents.size()) ? old_parents[old_i] : -1;
    new_parents[new_i] =
        (old_parent >= 0 && old_parent < old_num) ? old_to_new[old_parent] : -1;
    if (old_i < old_rest.size()) {
      new_rest[new_i] = old_rest[old_i];
    }
    if (old_i < old_world.size()) {
      new_world[new_i] = old_world[old_i];
    }
  });

  new_armature.tag_names_changed();
  new_armature.tag_topology_changed();

  *this = std::move(new_armature);
}

Span<std::string> ArmatureGeometry::names() const { return names_; }

MutableSpan<std::string> ArmatureGeometry::names_for_write() {
  this->tag_names_changed();
  return names_;
}

StringRefNull ArmatureGeometry::bone_name(const int bone_index) const {
  BLI_assert(bone_index >= 0 && bone_index < bones_num_);
  return names_[bone_index];
}

void ArmatureGeometry::set_bone_name(const int bone_index, std::string name) {
  BLI_assert(bone_index >= 0 && bone_index < bones_num_);
  names_[bone_index] = std::move(name);
  this->tag_names_changed();
}

int ArmatureGeometry::find_bone_index(const StringRef name) const {
  name_to_index_cache_.ensure([&](Map<std::string, int> &r_map) {
    r_map.clear();
    r_map.reserve(bones_num_);
    for (const int i : IndexRange(bones_num_)) {
      r_map.add(names_[i], i);
    }
  });
  const int *found = name_to_index_cache_.data().lookup_ptr_as(name);
  return found ? *found : -1;
}

Span<int> ArmatureGeometry::parent_indices() const {
  return get_span_attribute<int>(attributes_, AttrDomain::Bone, "parent_index",
                                 bones_num_)
      .value_or(Span<int>());
}

MutableSpan<int> ArmatureGeometry::parent_indices_for_write() {
  this->tag_topology_changed();
  return get_mutable_attribute<int>(attributes_, AttrDomain::Bone,
                                    "parent_index", bones_num_, -1);
}

Span<float4x4> ArmatureGeometry::rest_transforms() const {
  return get_span_attribute<float4x4>(attributes_, AttrDomain::Bone,
                                      "rest_transform", bones_num_)
      .value_or(Span<float4x4>());
}

MutableSpan<float4x4> ArmatureGeometry::rest_transforms_for_write() {
  return get_mutable_attribute<float4x4>(attributes_, AttrDomain::Bone,
                                         "rest_transform", bones_num_,
                                         float4x4::identity());
}

Span<float4x4> ArmatureGeometry::world_transforms() const {
  return get_span_attribute<float4x4>(attributes_, AttrDomain::Bone,
                                      "world_transform", bones_num_)
      .value_or(Span<float4x4>());
}

MutableSpan<float4x4> ArmatureGeometry::world_transforms_for_write() {
  return get_mutable_attribute<float4x4>(attributes_, AttrDomain::Bone,
                                         "world_transform", bones_num_,
                                         float4x4::identity());
}

bool ArmatureGeometry::has_bone_shapes() const {
  return attributes_.lookup("bone_shape_type") != nullptr ||
         attributes_.lookup("bone_shape_scale") != nullptr ||
         attributes_.lookup("bone_shape_offset") != nullptr ||
         attributes_.lookup("bone_shape_rotation") != nullptr ||
         attributes_.lookup("bone_shape_wireframe") != nullptr ||
         attributes_.lookup("bone_shape_color") != nullptr ||
         attributes_.lookup("bone_shape_geometry_index") != nullptr;
}

VArray<int8_t> ArmatureGeometry::bone_shape_types() const {
  return get_varray_attribute<int8_t>(attributes_, AttrDomain::Bone,
                                      "bone_shape_type", bones_num_,
                                      int8_t(BoneShapeType::Octahedral));
}

MutableSpan<int8_t> ArmatureGeometry::bone_shape_types_for_write() {
  return get_mutable_attribute<int8_t>(attributes_, AttrDomain::Bone,
                                       "bone_shape_type", bones_num_,
                                       int8_t(BoneShapeType::Octahedral));
}

VArray<float3> ArmatureGeometry::bone_shape_scales() const {
  return get_varray_attribute<float3>(attributes_, AttrDomain::Bone,
                                      "bone_shape_scale", bones_num_,
                                      float3(1.0f, 1.0f, 1.0f));
}

MutableSpan<float3> ArmatureGeometry::bone_shape_scales_for_write() {
  return get_mutable_attribute<float3>(attributes_, AttrDomain::Bone,
                                       "bone_shape_scale", bones_num_,
                                       float3(1.0f, 1.0f, 1.0f));
}

VArray<float3> ArmatureGeometry::bone_shape_offsets() const {
  return get_varray_attribute<float3>(attributes_, AttrDomain::Bone,
                                      "bone_shape_offset", bones_num_,
                                      float3(0.0f, 0.0f, 0.0f));
}

MutableSpan<float3> ArmatureGeometry::bone_shape_offsets_for_write() {
  return get_mutable_attribute<float3>(attributes_, AttrDomain::Bone,
                                       "bone_shape_offset", bones_num_,
                                       float3(0.0f, 0.0f, 0.0f));
}

VArray<math::Quaternion> ArmatureGeometry::bone_shape_rotations() const {
  return get_varray_attribute<math::Quaternion>(
      attributes_, AttrDomain::Bone, "bone_shape_rotation", bones_num_,
      math::Quaternion::identity());
}

MutableSpan<math::Quaternion>
ArmatureGeometry::bone_shape_rotations_for_write() {
  return get_mutable_attribute<math::Quaternion>(
      attributes_, AttrDomain::Bone, "bone_shape_rotation", bones_num_,
      math::Quaternion::identity());
}

VArray<bool> ArmatureGeometry::bone_shape_wireframes() const {
  return get_varray_attribute<bool>(attributes_, AttrDomain::Bone,
                                    "bone_shape_wireframe", bones_num_, false);
}

MutableSpan<bool> ArmatureGeometry::bone_shape_wireframes_for_write() {
  return get_mutable_attribute<bool>(attributes_, AttrDomain::Bone,
                                     "bone_shape_wireframe", bones_num_, false);
}

std::optional<VArray<ColorGeometry4f>>
ArmatureGeometry::bone_shape_colors() const {
  if (attributes_.lookup("bone_shape_color") == nullptr) {
    return std::nullopt;
  }
  return get_varray_attribute<ColorGeometry4f>(
      attributes_, AttrDomain::Bone, "bone_shape_color", bones_num_,
      ColorGeometry4f(0.0f, 0.0f, 0.0f, 0.0f));
}

MutableSpan<ColorGeometry4f> ArmatureGeometry::bone_shape_colors_for_write() {
  return get_mutable_attribute<ColorGeometry4f>(
      attributes_, AttrDomain::Bone, "bone_shape_color", bones_num_,
      ColorGeometry4f(0.0f, 0.0f, 0.0f, 0.0f));
}

VArray<int> ArmatureGeometry::bone_shape_geometry_indices() const {
  return get_varray_attribute<int>(attributes_, AttrDomain::Bone,
                                   "bone_shape_geometry_index", bones_num_, -1);
}

MutableSpan<int> ArmatureGeometry::bone_shape_geometry_indices_for_write() {
  return get_mutable_attribute<int>(attributes_, AttrDomain::Bone,
                                    "bone_shape_geometry_index", bones_num_,
                                    -1);
}

int ArmatureGeometry::add_custom_shape_geometry(GeometrySet geometry) {
  geometry.ensure_owns_direct_data();
  return custom_shape_geometries_.append_and_get_index(std::move(geometry));
}

Span<GeometrySet> ArmatureGeometry::custom_shape_geometries() const {
  return custom_shape_geometries_;
}

const GeometrySet *
ArmatureGeometry::custom_shape_geometry(const int index) const {
  if (index < 0 || index >= custom_shape_geometries_.size()) {
    return nullptr;
  }
  return &custom_shape_geometries_[index];
}

float4x4 ArmatureGeometry::compute_local_transform(const int bone_index) const {
  BLI_assert(bone_index >= 0 && bone_index < bones_num_);
  const Span<float4x4> world = this->world_transforms();
  if (bone_index >= world.size()) {
    return float4x4::identity();
  }
  const Span<int> parents = this->parent_indices();
  const int parent = (bone_index < parents.size()) ? parents[bone_index] : -1;
  if (parent >= 0 && parent < bones_num_ && parent != bone_index &&
      parent < world.size()) {
    return math::invert(world[parent]) * world[bone_index];
  }
  return world[bone_index];
}

float4x4
ArmatureGeometry::compute_local_rest_transform(const int bone_index) const {
  BLI_assert(bone_index >= 0 && bone_index < bones_num_);
  const Span<float4x4> rest = this->rest_transforms();
  if (bone_index >= rest.size()) {
    return float4x4::identity();
  }
  const Span<int> parents = this->parent_indices();
  const int parent = (bone_index < parents.size()) ? parents[bone_index] : -1;
  if (parent >= 0 && parent < bones_num_ && parent != bone_index &&
      parent < rest.size()) {
    return math::invert(rest[parent]) * rest[bone_index];
  }
  return rest[bone_index];
}

float4x4 ArmatureGeometry::compute_deform_matrix(const int bone_index) const {
  BLI_assert(bone_index >= 0 && bone_index < bones_num_);
  const Span<float4x4> world = this->world_transforms();
  const Span<float4x4> rest = this->rest_transforms();
  if (bone_index >= world.size() || bone_index >= rest.size()) {
    return float4x4::identity();
  }
  return world[bone_index] * math::invert(rest[bone_index]);
}

Span<int> ArmatureGeometry::children_of(const int bone_index) const {
  BLI_assert(bone_index >= 0 && bone_index < bones_num_);
  children_cache_.ensure([&](ChildrenCache &r_cache) {
    r_cache.offsets.reinitialize(bones_num_ + 1);
    r_cache.offsets.fill(0);

    const Span<int> parents = this->parent_indices();
    for (const int i : IndexRange(bones_num_)) {
      const int parent = (i < parents.size()) ? parents[i] : -1;
      if (parent >= 0 && parent < bones_num_ && parent != i) {
        r_cache.offsets[parent]++;
      }
    }

    const OffsetIndices<int> offsets =
        offset_indices::accumulate_counts_to_offsets(r_cache.offsets);
    r_cache.indices.reinitialize(offsets.total_size());

    Array<int> write_cursors(bones_num_, 0);
    for (const int i : IndexRange(bones_num_)) {
      const int parent = (i < parents.size()) ? parents[i] : -1;
      if (parent >= 0 && parent < bones_num_ && parent != i) {
        const int pos = offsets[parent].start() + write_cursors[parent]++;
        r_cache.indices[pos] = i;
      }
    }
  });

  const ChildrenCache &cache = children_cache_.data();
  const OffsetIndices<int> offsets(cache.offsets);
  return cache.indices.as_span().slice(offsets[bone_index]);
}

Span<int> ArmatureGeometry::topological_order() const {
  topological_order_cache_.ensure([&](Array<int> &r_order) {
    r_order.reinitialize(bones_num_);
    if (bones_num_ == 0) {
      return;
    }

    const Span<int> parents = this->parent_indices();
    Array<int> in_degree(bones_num_, 0);
    Array<bool> visited(bones_num_, false);
    std::deque<int> queue;

    for (const int i : IndexRange(bones_num_)) {
      const int parent = (i < parents.size()) ? parents[i] : -1;
      if (parent >= 0 && parent < bones_num_ && parent != i) {
        in_degree[i] = 1;
      } else {
        queue.push_back(i);
      }
    }

    int out_idx = 0;
    while (!queue.empty()) {
      const int curr = queue.front();
      queue.pop_front();
      if (visited[curr]) {
        continue;
      }
      visited[curr] = true;
      r_order[out_idx++] = curr;

      for (const int child : this->children_of(curr)) {
        if (--in_degree[child] == 0) {
          queue.push_back(child);
        }
      }
    }

    /* Cycle-safe fallback: append any remaining bones involved in cycles. */
    if (out_idx < bones_num_) {
      for (const int i : IndexRange(bones_num_)) {
        if (!visited[i]) {
          r_order[out_idx++] = i;
        }
      }
    }
  });
  return topological_order_cache_.data();
}

void ArmatureGeometry::propagate_world_delta_to_children(
    const int bone_index, const float4x4 &delta) {
  if (bone_index < 0 || bone_index >= bones_num_) {
    return;
  }

  /* Gather children before taking mutable span (children_of only reads
   * parent_indices). */
  Array<bool> visited(bones_num_, false);
  visited[bone_index] = true;

  Vector<int, 32> stack;
  for (const int child : this->children_of(bone_index)) {
    if (!visited[child]) {
      visited[child] = true;
      stack.append(child);
    }
  }

  if (stack.is_empty()) {
    return;
  }

  MutableSpan<float4x4> world = this->world_transforms_for_write();
  const Span<float4x4> rest = this->rest_transforms();
  const Span<int> parents = this->parent_indices();
  const auto attributes = this->attributes();
  const auto connected =
      *attributes.lookup_or_default<bool>("connected", AttrDomain::Bone, false);
  const auto rotation = *attributes.lookup_or_default<bool>(
      "inherit_rotation", AttrDomain::Bone, true);
  const auto scale = *attributes.lookup_or_default<int>(
      "inherit_scale", AttrDomain::Bone, BONE_INHERIT_SCALE_FULL);
  Map<int, float4x4> old_transforms;
  bool inverse_valid = false;
  const float4x4 inverse_delta = math::invert(delta, inverse_valid);
  old_transforms.add_new(bone_index, inverse_valid
                                         ? inverse_delta * world[bone_index]
                                         : world[bone_index]);
  while (!stack.is_empty()) {
    const int curr = stack.pop_last();
    const int parent = parents[curr];
    const float4x4 old_parent = old_transforms.lookup(parent);
    const float4x4 old_world = world[curr];
    old_transforms.add_new(curr, old_world);
    bool parent_valid = false;
    const float4x4 inverse_parent = math::invert(old_parent, parent_valid);
    if (rotation[curr] && scale[curr] == BONE_INHERIT_SCALE_FULL) {
      world[curr] = (parent_valid && inverse_valid)
                        ? world[parent] * inverse_parent * old_world
                        : delta * old_world;
    } else {
      const float parent_length =
          std::max(bone_length_from_transform(rest[parent]), 1e-6f);
      const float4x4 unscale =
          math::from_scale<float4x4>(float3(1.0f / parent_length));
      const float4x4 parent_rest = rest[parent] * unscale;
      const float4x4 parent_before = old_parent * unscale;
      const float4x4 parent_after = world[parent] * unscale;
      const float4x4 offset = math::invert(parent_rest) * rest[curr];
      const int flags = rotation[curr] ? 0 : BONE_HINGE;
      const int scale_mode =
          std::clamp(scale[curr], 0, int(BONE_INHERIT_SCALE_ALIGNED));
      BoneParentTransform before, after;
      BKE_bone_parent_transform_calc_from_matrices(
          flags, scale_mode, offset.ptr(), parent_rest.ptr(),
          parent_before.ptr(), &before);
      BKE_bone_parent_transform_calc_from_matrices(
          flags, scale_mode, offset.ptr(), parent_rest.ptr(),
          parent_after.ptr(), &after);
      BKE_bone_parent_transform_invert(&before);
      float4x4 local;
      BKE_bone_parent_transform_apply(&before, old_world.ptr(), local.ptr());
      BKE_bone_parent_transform_apply(&after, local.ptr(), world[curr].ptr());
    }
    if (connected[curr]) {
      world[curr].location() =
          world[parent].location() + world[parent].y_axis();
    }
    for (const int child : this->children_of(curr)) {
      if (!visited[child]) {
        visited[child] = true;
        stack.append(child);
      }
    }
  }
}

AttributeAccessor ArmatureGeometry::attributes() const {
  return AttributeAccessor(this, armature_attribute_accessor_functions());
}

MutableAttributeAccessor ArmatureGeometry::attributes_for_write() {
  return MutableAttributeAccessor(this,
                                  armature_attribute_accessor_functions());
}

std::optional<Bounds<float3>> ArmatureGeometry::bounds_min_max() const {
  if (bones_num_ == 0) {
    return std::nullopt;
  }
  const Span<float4x4> world = this->world_transforms();
  if (world.is_empty()) {
    return std::nullopt;
  }

  Bounds<float3> bounds = Bounds<float3>(world[0].location());
  for (const float4x4 &mat : world) {
    const float3 head = mat.location();
    const float3 tail = head + float3(mat[1].x, mat[1].y, mat[1].z);
    bounds.min = math::min(bounds.min, math::min(head, tail));
    bounds.max = math::max(bounds.max, math::max(head, tail));
  }
  return bounds;
}

void ArmatureGeometry::count_memory(MemoryCounter &memory) const {
  attributes_.count_memory(memory);
  int64_t names_bytes = names_.capacity() * sizeof(std::string);
  for (const std::string &name : names_) {
    names_bytes += name.capacity();
  }
  memory.add(names_bytes);
  for (const GeometrySet &shape_geo : custom_shape_geometries_) {
    shape_geo.count_memory(memory);
  }
}

static void count_bones_recursive(const ListBaseT<Bone> &bonebase,
                                  int &r_count) {
  for (const Bone &bone : bonebase) {
    r_count++;
    count_bones_recursive(bone.childbase, r_count);
  }
}

static void extract_bones_recursive(
    const ListBaseT<Bone> &bonebase, const int parent_index,
    const bArmature *arm, const bPose *pose, MutableSpan<std::string> names,
    MutableSpan<int> parents, MutableSpan<float4x4> rest_transforms,
    MutableSpan<float4x4> world_transforms, MutableSpan<bool> connected,
    MutableSpan<bool> inherit_rotation, MutableSpan<int> inherit_scale,
    int &r_cursor) {
  const bool use_pose = (pose != nullptr) && ((arm->flag & ARM_RESTPOS) == 0);
  for (const Bone &bone : bonebase) {
    const int idx = r_cursor++;
    names[idx] = bone.name;
    parents[idx] = parent_index;
    connected[idx] = (bone.flag & BONE_CONNECTED) != 0;
    inherit_rotation[idx] = (bone.flag & BONE_HINGE) == 0;
    inherit_scale[idx] = int(bone.inherit_scale_mode);

    const float bone_len = std::max(bone.length, 1e-5f);
    const float4x4 scale_mat = math::from_scale<float4x4>(float3(bone_len));
    const float4x4 rest_mat = float4x4(bone.arm_mat) * scale_mat;
    rest_transforms[idx] = rest_mat;

    const bPoseChannel *pchan =
        use_pose ? BKE_pose_channel_find_name(pose, bone.name) : nullptr;
    if (pchan != nullptr) {
      world_transforms[idx] = float4x4(pchan->pose_mat) * scale_mat;
    } else {
      world_transforms[idx] = rest_mat;
    }

    extract_bones_recursive(bone.childbase, idx, arm, pose, names, parents,
                            rest_transforms, world_transforms, connected,
                            inherit_rotation, inherit_scale, r_cursor);
  }
}

std::unique_ptr<ArmatureGeometry>
ArmatureGeometry::from_armature_object(const Object &object) {
  if (object.type != OB_ARMATURE || object.data == nullptr) {
    return nullptr;
  }
  const bArmature *arm = id_cast<const bArmature *>(object.data);

  int bones_num = 0;
  count_bones_recursive(arm->bonebase, bones_num);

  auto armature = std::make_unique<ArmatureGeometry>(bones_num);
  if (bones_num == 0) {
    return armature;
  }

  MutableSpan<std::string> names = armature->names_for_write();
  MutableSpan<int> parents = armature->parent_indices_for_write();
  MutableSpan<float4x4> rest_transforms = armature->rest_transforms_for_write();
  MutableSpan<float4x4> world_transforms =
      armature->world_transforms_for_write();
  Array<bool> connected(bones_num);
  Array<bool> inherit_rotation(bones_num);
  Array<int> inherit_scale(bones_num);

  int cursor = 0;
  extract_bones_recursive(arm->bonebase, -1, arm, object.pose, names, parents,
                          rest_transforms, world_transforms, connected,
                          inherit_rotation, inherit_scale, cursor);

  auto attributes = armature->attributes_for_write();
  if (std::any_of(connected.begin(), connected.end(),
                  [](const bool value) { return value; })) {
    attributes.add("connected", AttrDomain::Bone, AttrType::Bool,
                   AttributeInitVArray(VArray<bool>::from_span(connected)));
  }
  if (std::any_of(inherit_rotation.begin(), inherit_rotation.end(),
                  [](const bool value) { return !value; })) {
    attributes.add(
        "inherit_rotation", AttrDomain::Bone, AttrType::Bool,
        AttributeInitVArray(VArray<bool>::from_span(inherit_rotation)));
  }
  if (std::any_of(
          inherit_scale.begin(), inherit_scale.end(),
          [](const int value) { return value != BONE_INHERIT_SCALE_FULL; })) {
    attributes.add("inherit_scale", AttrDomain::Bone, AttrType::Int32,
                   AttributeInitVArray(VArray<int>::from_span(inherit_scale)));
  }

  armature->tag_names_changed();
  armature->tag_topology_changed();
  return armature;
}

static float3 get_bone_transform_position(const float4x4 &transform) {
  return transform.location();
}

static void set_bone_transform_position(float4x4 &transform,
                                        const float3 position) {
  transform.location() = position;
}

VArray<float3> armature_position_varray(const ArmatureGeometry &armature) {
  return VArray<float3>::from_derived_span<float4x4,
                                           get_bone_transform_position>(
      armature.world_transforms());
}

VMutableArray<float3>
armature_position_varray_for_write(ArmatureGeometry &armature) {
  MutableSpan<float4x4> transforms = armature.world_transforms_for_write();
  return VMutableArray<float3>::from_derived_span<
      float4x4, get_bone_transform_position, set_bone_transform_position>(
      transforms);
}

} // namespace blender::bke
