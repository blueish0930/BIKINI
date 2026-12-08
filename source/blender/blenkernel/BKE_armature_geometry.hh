/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * \ingroup bke
 *
 * #ArmatureGeometry is a lightweight, self-contained skeleton representation for Geometry Nodes.
 * Each bone is an element on `AttrDomain::Bone` with minimal, non-redundant built-in attributes:
 *  - `name` (stored in `Vector<std::string>` with O(1) cached lookup)
 *  - `parent_index` (`AttrType::Int32` in `AttributeStorage`, -1 for root bones)
 *  - `rest_transform` (`AttrType::Float4x4` in `AttributeStorage`, armature/object space)
 *  - `world_transform` (`AttrType::Float4x4` in `AttributeStorage`, posed armature/object space)
 *
 * `position` is exposed as a virtual attribute mapped to `world_transform.location()`, and bone
 * length is encoded in the transform's axis length (see `bone_length_from_transform`).
 */

#include <memory>
#include <optional>
#include <string>

#include "BLI_array.hh"
#include "BLI_bounds_types.hh"
#include "BLI_color_types.hh"
#include "BLI_index_mask_fwd.hh"
#include "BLI_map.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_math_quaternion_types.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_memory_counter_fwd.hh"
#include "BLI_offset_indices.hh"
#include "BLI_shared_cache.hh"
#include "BLI_span.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"
#include "BLI_virtual_array_fwd.hh"

#include "BKE_attribute_filter.hh"
#include "BKE_attribute_storage.hh"
#include "BKE_geometry_set.hh"

namespace blender {

struct Object;

namespace bke {

class AttributeAccessor;
class MutableAttributeAccessor;
struct AttributeAccessorFunctions;

/**
 * Viewport display shape for an individual bone in #ArmatureGeometry.
 * Stored opt-in via `"bone_shape_type"` (`AttrType::Int8`) on `AttrDomain::Bone`.
 */
enum class BoneShapeType : int8_t {
  Octahedral = 0,
  Stick = 1,
  Box = 2,
  Sphere = 3,
  Wire = 4,
  Custom = 5,
};

/**
 * Extract bone length from a bone's 4x4 transform matrix.
 * Blender bones point along local +Y. The Y column is the head-to-tail vector.
 */
inline float bone_length_from_transform(const float4x4 &m)
{
  return math::length(float3(m.y_axis()));
}

class ArmatureGeometry {
 private:
  int bones_num_ = 0;

  /** Per-bone names, always of size `bones_num_`. */
  Vector<std::string> names_;

  /** Generic and built-in bone attributes (`parent_index`, `rest_transform`, `world_transform`). */
  AttributeStorage attributes_;

  /**
   * Opt-in custom shape geometries referenced by `"bone_shape_geometry_index"` (`Int32`, -1 if
   * none) when `BoneShapeType::Custom` is used. Empty by default.
   */
  Vector<GeometrySet> custom_shape_geometries_;

  /** Cached map from bone name to bone index for O(1) lookup. */
  mutable SharedCache<Map<std::string, int>> name_to_index_cache_;

  /** Cached topological order (parent before child, cycle-safe). */
  mutable SharedCache<Array<int>> topological_order_cache_;

  /** Cached children lookup table (CSR layout: offsets + flat child indices). */
  struct ChildrenCache {
    Array<int> offsets;
    Array<int> indices;
  };
  mutable SharedCache<ChildrenCache> children_cache_;

 public:
  ArmatureGeometry();
  explicit ArmatureGeometry(int bones_num);
  ArmatureGeometry(const ArmatureGeometry &other);
  ArmatureGeometry(ArmatureGeometry &&other);
  ~ArmatureGeometry();

  ArmatureGeometry &operator=(const ArmatureGeometry &other);
  ArmatureGeometry &operator=(ArmatureGeometry &&other);

  int bones_num() const
  {
    return bones_num_;
  }

  bool is_empty() const
  {
    return bones_num_ == 0;
  }

  /**
   * Resize bone arrays and attributes. Newly added built-in attributes are initialized to safe
   * defaults (`parent_index = -1`, `rest_transform = identity`, `world_transform = identity`).
   */
  void resize(int bones_num);

  /**
   * Append a single bone and return its index.
   */
  int add_bone(std::string name,
               int parent_index,
               const float4x4 &rest_transform,
               const float4x4 &world_transform);
  int add_bone(std::string name, int parent_index, const float4x4 &rest_transform);

  /**
   * Keep only the bones in `mask`, remapping `parent_index` for remaining bones (parents not in
   * `mask` become `-1`).
   */
  void remove(const IndexMask &mask, const AttributeFilter &attribute_filter = {});

  /* Name accessors. */
  Span<std::string> names() const;
  MutableSpan<std::string> names_for_write();
  StringRefNull bone_name(int bone_index) const;
  void set_bone_name(int bone_index, std::string name);
  /** Returns bone index for `name`, or -1 if not found. O(1) via cached map. */
  int find_bone_index(StringRef name) const;

  /* Built-in attribute spans. */
  Span<int> parent_indices() const;
  MutableSpan<int> parent_indices_for_write();

  Span<float4x4> rest_transforms() const;
  MutableSpan<float4x4> rest_transforms_for_write();

  Span<float4x4> world_transforms() const;
  MutableSpan<float4x4> world_transforms_for_write();

  /* Opt-in bone display shape accessors (not allocated by default). */
  bool has_bone_shapes() const;

  VArray<int8_t> bone_shape_types() const;
  MutableSpan<int8_t> bone_shape_types_for_write();

  VArray<float3> bone_shape_scales() const;
  MutableSpan<float3> bone_shape_scales_for_write();

  VArray<float3> bone_shape_offsets() const;
  MutableSpan<float3> bone_shape_offsets_for_write();

  VArray<math::Quaternion> bone_shape_rotations() const;
  MutableSpan<math::Quaternion> bone_shape_rotations_for_write();

  VArray<bool> bone_shape_wireframes() const;
  MutableSpan<bool> bone_shape_wireframes_for_write();

  /** Returns `std::nullopt` if `"bone_shape_color"` has not been set. */
  std::optional<VArray<ColorGeometry4f>> bone_shape_colors() const;
  MutableSpan<ColorGeometry4f> bone_shape_colors_for_write();

  VArray<int> bone_shape_geometry_indices() const;
  MutableSpan<int> bone_shape_geometry_indices_for_write();

  /** Store a custom shape #GeometrySet and return its index for `"bone_shape_geometry_index"`. */
  int add_custom_shape_geometry(GeometrySet geometry);
  Span<GeometrySet> custom_shape_geometries() const;
  const GeometrySet *custom_shape_geometry(int index) const;

  /* Hierarchy & transform helpers. */
  /**
   * Compute the bone's local transform relative to its parent's `world_transform`
   * (or its own `world_transform` if it is a root bone).
   */
  float4x4 compute_local_transform(int bone_index) const;

  /**
   * Compute the bone's local rest transform relative to its parent's `rest_transform`
   * (or its own `rest_transform` if it is a root bone).
   */
  float4x4 compute_local_rest_transform(int bone_index) const;

  /**
   * Compute the skinning deform matrix `world_transform * invert(rest_transform)` in armature space.
   */
  float4x4 compute_deform_matrix(int bone_index) const;

  /**
   * Return bone indices in topological order (parents before children, cycle-safe).
   */
  Span<int> topological_order() const;

  /**
   * Return direct child bone indices of `bone_index`.
   */
  Span<int> children_of(int bone_index) const;

  /**
   * Propagate a world-space delta transform (`world_child = delta * world_child`) to all
   * descendants of `bone_index` (not including `bone_index` itself). Cycle-safe.
   */
  void propagate_world_delta_to_children(int bone_index, const float4x4 &delta);

  /* Cache invalidation. */
  void tag_names_changed()
  {
    name_to_index_cache_.tag_dirty();
  }

  void tag_topology_changed()
  {
    topological_order_cache_.tag_dirty();
    children_cache_.tag_dirty();
  }

  /* Generic attribute system integration. */
  AttributeAccessor attributes() const;
  MutableAttributeAccessor attributes_for_write();

  AttributeStorage &attribute_storage()
  {
    return attributes_;
  }
  const AttributeStorage &attribute_storage() const
  {
    return attributes_;
  }

  /* Bounds & memory. */
  std::optional<Bounds<float3>> bounds_min_max() const;

  bool owns_direct_data() const
  {
    return true;
  }
  void ensure_owns_direct_data() {}

  void count_memory(MemoryCounter &memory) const;

  /**
   * Extract an #ArmatureGeometry from a Blender `OB_ARMATURE` object (`bArmature` + `ob.pose`),
   * preserving depth-first bone order and encoding `bone->length` in the transform axes while
   * keeping `world_transform * invert(rest_transform) == identity` at rest.
   */
  static std::unique_ptr<ArmatureGeometry> from_armature_object(const Object &object);
};

VArray<float3> armature_position_varray(const ArmatureGeometry &armature);
VMutableArray<float3> armature_position_varray_for_write(ArmatureGeometry &armature);
const AttributeAccessorFunctions &armature_attribute_accessor_functions();

}  // namespace bke
}  // namespace blender
