/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup bke
 */

#include "BKE_armature_geometry.hh"

#include "BLI_math_matrix.hh"
#include "BLI_string.hh"
#include "DNA_meshdata_types.h"

#include "attribute_storage_access.hh"

namespace blender::bke {

static void tag_parent_index_changed(void *owner) {
  ArmatureGeometry &armature = *static_cast<ArmatureGeometry *>(owner);
  armature.tag_topology_changed();
}

static const auto &changed_tags() {
  static Map<StringRef, AttrUpdateOnChange> attributes{
      {"parent_index", tag_parent_index_changed},
  };
  return attributes;
}

static const auto &builtin_attributes() {
  static auto attributes = []() {
    Map<StringRef, AttrBuiltinInfo> map;

    static const MStringProperty default_name = {};
    AttrBuiltinInfo name_info(AttrDomain::Bone, AttrType::String);
    name_info.default_value =
        GPointer(CPPType::get<MStringProperty>(), &default_name);
    name_info.deletable = false;
    map.add_new("name", std::move(name_info));

    static constexpr float3 default_position(0.0f, 0.0f, 0.0f);
    AttrBuiltinInfo position_info(AttrDomain::Bone, AttrType::Float3);
    position_info.default_value =
        GPointer(CPPType::get<float3>(), &default_position);
    position_info.deletable = false;
    map.add_new("position", std::move(position_info));

    static constexpr int default_parent_index = -1;
    AttrBuiltinInfo parent_index(AttrDomain::Bone, AttrType::Int32);
    parent_index.default_value =
        GPointer(CPPType::get<int>(), &default_parent_index);
    parent_index.deletable = false;
    map.add_new("parent_index", std::move(parent_index));

    static const float4x4 default_transform = float4x4::identity();
    AttrBuiltinInfo rest_transform(AttrDomain::Bone, AttrType::Float4x4);
    rest_transform.default_value =
        GPointer(CPPType::get<float4x4>(), &default_transform);
    rest_transform.deletable = false;
    map.add_new("rest_transform", std::move(rest_transform));

    AttrBuiltinInfo world_transform(AttrDomain::Bone, AttrType::Float4x4);
    world_transform.default_value =
        GPointer(CPPType::get<float4x4>(), &default_transform);
    world_transform.deletable = false;
    map.add_new("world_transform", std::move(world_transform));

    AttrBuiltinInfo local_transform(AttrDomain::Bone, AttrType::Float4x4);
    local_transform.default_value =
        GPointer(CPPType::get<float4x4>(), &default_transform);
    local_transform.deletable = false;
    map.add_new("local_transform", std::move(local_transform));

    static constexpr bool default_connected = false;
    AttrBuiltinInfo connected(AttrDomain::Bone, AttrType::Bool);
    connected.default_value =
        GPointer(CPPType::get<bool>(), &default_connected);
    map.add_new("connected", std::move(connected));

    static constexpr bool default_inherit_rotation = true;
    AttrBuiltinInfo inherit_rotation(AttrDomain::Bone, AttrType::Bool);
    inherit_rotation.default_value =
        GPointer(CPPType::get<bool>(), &default_inherit_rotation);
    map.add_new("inherit_rotation", std::move(inherit_rotation));

    static constexpr int default_inherit_scale = 0;
    AttrBuiltinInfo inherit_scale(AttrDomain::Bone, AttrType::Int32);
    inherit_scale.default_value =
        GPointer(CPPType::get<int>(), &default_inherit_scale);
    map.add_new("inherit_scale", std::move(inherit_scale));

    /* Opt-in bone display shape attributes (deletable, not allocated by
     * default). */
    static constexpr int8_t default_shape_type =
        int8_t(BoneShapeType::Octahedral);
    AttrBuiltinInfo bone_shape_type(AttrDomain::Bone, AttrType::Int8);
    bone_shape_type.default_value =
        GPointer(CPPType::get<int8_t>(), &default_shape_type);
    map.add_new("bone_shape_type", std::move(bone_shape_type));

    static constexpr float3 default_shape_scale(1.0f, 1.0f, 1.0f);
    AttrBuiltinInfo bone_shape_scale(AttrDomain::Bone, AttrType::Float3);
    bone_shape_scale.default_value =
        GPointer(CPPType::get<float3>(), &default_shape_scale);
    map.add_new("bone_shape_scale", std::move(bone_shape_scale));

    static constexpr float3 default_shape_offset(0.0f, 0.0f, 0.0f);
    AttrBuiltinInfo bone_shape_offset(AttrDomain::Bone, AttrType::Float3);
    bone_shape_offset.default_value =
        GPointer(CPPType::get<float3>(), &default_shape_offset);
    map.add_new("bone_shape_offset", std::move(bone_shape_offset));

    static const math::Quaternion default_shape_rotation =
        math::Quaternion::identity();
    AttrBuiltinInfo bone_shape_rotation(AttrDomain::Bone, AttrType::Quaternion);
    bone_shape_rotation.default_value =
        GPointer(CPPType::get<math::Quaternion>(), &default_shape_rotation);
    map.add_new("bone_shape_rotation", std::move(bone_shape_rotation));

    static constexpr bool default_shape_wireframe = false;
    AttrBuiltinInfo bone_shape_wireframe(AttrDomain::Bone, AttrType::Bool);
    bone_shape_wireframe.default_value =
        GPointer(CPPType::get<bool>(), &default_shape_wireframe);
    map.add_new("bone_shape_wireframe", std::move(bone_shape_wireframe));

    static constexpr ColorGeometry4f default_shape_color(0.0f, 0.0f, 0.0f,
                                                         0.0f);
    AttrBuiltinInfo bone_shape_color(AttrDomain::Bone, AttrType::ColorFloat);
    bone_shape_color.default_value =
        GPointer(CPPType::get<ColorGeometry4f>(), &default_shape_color);
    map.add_new("bone_shape_color", std::move(bone_shape_color));

    static constexpr int default_shape_geom_index = -1;
    AttrBuiltinInfo bone_shape_geom_index(AttrDomain::Bone, AttrType::Int32);
    bone_shape_geom_index.default_value =
        GPointer(CPPType::get<int>(), &default_shape_geom_index);
    map.add_new("bone_shape_geometry_index", std::move(bone_shape_geom_index));

    return map;
  }();
  return attributes;
}

static const auto &array_storage_required() {
  static Set<StringRef> attributes{"parent_index", "rest_transform",
                                   "world_transform"};
  return attributes;
}

static constexpr AttributeAccessorFunctions get_armature_accessor_functions() {
  AttributeAccessorFunctions fn{};
  fn.domain_supported = [](const void * /*owner*/, const AttrDomain domain) {
    return domain == AttrDomain::Bone;
  };
  fn.domain_size = [](const void *owner, const AttrDomain domain) {
    return domain == AttrDomain::Bone
               ? static_cast<const ArmatureGeometry *>(owner)->bones_num()
               : 0;
  };
  fn.builtin_domain_and_type =
      [](const void * /*owner*/,
         const StringRef name) -> std::optional<AttributeDomainAndType> {
    const AttrBuiltinInfo *info = builtin_attributes().lookup_ptr(name);
    if (!info) {
      return std::nullopt;
    }
    return AttributeDomainAndType{info->domain, info->type};
  };
  fn.get_builtin_default = [](const void * /*owner*/,
                              StringRef name) -> GPointer {
    const AttrBuiltinInfo &info = builtin_attributes().lookup(name);
    return info.default_value;
  };
  fn.lookup_meta_data = [](const void *owner,
                           StringRef name) -> std::optional<AttributeMetaData> {
    if (name == "name") {
      return AttributeMetaData{AttrDomain::Bone, AttrType::String};
    }
    if (name == "position") {
      return AttributeMetaData{AttrDomain::Bone, AttrType::Float3};
    }
    if (name == "local_transform") {
      return AttributeMetaData{AttrDomain::Bone, AttrType::Float4x4};
    }
    const ArmatureGeometry &armature =
        *static_cast<const ArmatureGeometry *>(owner);
    const AttributeStorage &storage = armature.attribute_storage();
    const Attribute *attr = storage.lookup(name);
    if (!attr) {
      return std::nullopt;
    }
    return AttributeMetaData{attr->domain(), attr->data_type()};
  };
  fn.lookup = [](const void *owner, const StringRef name) -> GAttributeReader {
    const ArmatureGeometry &armature =
        *static_cast<const ArmatureGeometry *>(owner);
    if (name == "name") {
      const Span<std::string> names = armature.names();
      VArray<MStringProperty> varray = VArray<MStringProperty>::from_func(
          armature.bones_num(), [names](const int64_t i) {
            MStringProperty prop{};
            if (i >= 0 && i < names.size()) {
              STRNCPY(prop.s, names[i].c_str());
              prop.s_len = char(std::min<size_t>(names[i].size(), sizeof(prop.s) - 1));
            }
            return prop;
          });
      return {std::move(varray), AttrDomain::Bone, nullptr};
    }
    if (name == "position") {
      const Span<float4x4> transforms = armature.world_transforms();
      VArray<float3> varray = VArray<float3>::from_func(
          armature.bones_num(), [transforms](const int64_t i) {
            return (i >= 0 && i < transforms.size()) ? transforms[i].location() : float3(0.0f);
          });
      return {std::move(varray), AttrDomain::Bone, nullptr};
    }
    if (name == "local_transform") {
      const int n = armature.bones_num();
      const Span<float4x4> worlds = armature.world_transforms();
      const Span<int> parents = armature.parent_indices();
      VArray<float4x4> varray = VArray<float4x4>::from_func(
          n, [worlds, parents, n](const int64_t i) -> float4x4 {
            if (i < 0 || i >= n) {
              return float4x4::identity();
            }
            const int p = parents[i];
            if (p >= 0 && p < n && p != i) {
              bool ok = false;
              const float4x4 inv_p = math::invert(worlds[p], ok);
              return ok ? (inv_p * worlds[i]) : worlds[i];
            }
            return worlds[i];
          });
      return {std::move(varray), AttrDomain::Bone, nullptr};
    }
    const AttributeStorage &storage = armature.attribute_storage();
    const Attribute *attribute = storage.lookup(name);
    if (!attribute) {
      return {};
    }
    return attribute_to_reader(*attribute, AttrDomain::Bone,
                               armature.bones_num());
  };
  fn.adapt_domain = [](const void * /*owner*/, const GVArray &varray,
                       const AttrDomain from_domain,
                       const AttrDomain to_domain) {
    if (from_domain == to_domain && from_domain == AttrDomain::Bone) {
      return varray;
    }
    return GVArray{};
  };
  fn.foreach_attribute = [](const void *owner,
                            const FunctionRef<void(const AttributeIter &)> fn,
                            const AttributeAccessor &accessor) {
    const ArmatureGeometry &armature =
        *static_cast<const ArmatureGeometry *>(owner);
    {
      const auto get_name_fn = [&]() {
        const Span<std::string> names = armature.names();
        VArray<MStringProperty> varray = VArray<MStringProperty>::from_func(
            armature.bones_num(), [names](const int64_t i) {
              MStringProperty prop{};
              if (i >= 0 && i < names.size()) {
                STRNCPY(prop.s, names[i].c_str());
                prop.s_len = char(std::min<size_t>(names[i].size(), sizeof(prop.s) - 1));
              }
              return prop;
            });
        return GAttributeReader{std::move(varray), AttrDomain::Bone, nullptr};
      };
      AttributeIter name_iter("name", AttrDomain::Bone, AttrType::String, get_name_fn);
      name_iter.is_builtin = true;
      name_iter.accessor = &accessor;
      fn(name_iter);
      if (name_iter.is_stopped()) {
        return;
      }
    }
    {
      const auto get_pos_fn = [&]() {
        const Span<float4x4> transforms = armature.world_transforms();
        VArray<float3> varray = VArray<float3>::from_func(
            armature.bones_num(), [transforms](const int64_t i) {
              return (i >= 0 && i < transforms.size()) ? transforms[i].location() : float3(0.0f);
            });
        return GAttributeReader{std::move(varray), AttrDomain::Bone, nullptr};
      };
      AttributeIter pos_iter("position", AttrDomain::Bone, AttrType::Float3, get_pos_fn);
      pos_iter.is_builtin = true;
      pos_iter.accessor = &accessor;
      fn(pos_iter);
      if (pos_iter.is_stopped()) {
        return;
      }
    }
    {
      const auto get_local_fn = [&]() {
        const int n = armature.bones_num();
        const Span<float4x4> worlds = armature.world_transforms();
        const Span<int> parents = armature.parent_indices();
        VArray<float4x4> varray = VArray<float4x4>::from_func(
            n, [worlds, parents, n](const int64_t i) -> float4x4 {
              if (i < 0 || i >= n) {
                return float4x4::identity();
              }
              const int p = parents[i];
              if (p >= 0 && p < n && p != i) {
                bool ok = false;
                const float4x4 inv_p = math::invert(worlds[p], ok);
                return ok ? (inv_p * worlds[i]) : worlds[i];
              }
              return worlds[i];
            });
        return GAttributeReader{std::move(varray), AttrDomain::Bone, nullptr};
      };
      AttributeIter local_iter("local_transform", AttrDomain::Bone, AttrType::Float4x4, get_local_fn);
      local_iter.is_builtin = true;
      local_iter.accessor = &accessor;
      fn(local_iter);
      if (local_iter.is_stopped()) {
        return;
      }
    }
    const AttributeStorage &storage = armature.attribute_storage();
    for (const Attribute &attribute : storage) {
      const auto get_fn = [&]() {
        return attribute_to_reader(attribute, AttrDomain::Bone,
                                   armature.bones_num());
      };
      AttributeIter iter(attribute.name(), attribute.domain(),
                         attribute.data_type(), get_fn);
      iter.is_builtin = builtin_attributes().contains(attribute.name());
      iter.storage_type = attribute.storage_type();
      iter.accessor = &accessor;
      fn(iter);
      if (iter.is_stopped()) {
        break;
      }
    }
  };
  fn.lookup_validator = [](const void * /*owner*/,
                           const StringRef name) -> AttributeValidator {
    const AttrBuiltinInfo *info = builtin_attributes().lookup_ptr(name);
    if (!info) {
      return {};
    }
    return info->validator;
  };
  fn.lookup_for_write = [](void *owner,
                           const StringRef name) -> GAttributeWriter {
    ArmatureGeometry &armature = *static_cast<ArmatureGeometry *>(owner);
    if (name == "local_transform") {
      const int n = armature.bones_num();
      auto local_buf = std::make_shared<Array<float4x4>>(n, float4x4::identity());
      const Span<float4x4> worlds = armature.world_transforms();
      const Span<int> parents = armature.parent_indices();
      for (int i = 0; i < n; i++) {
        const int p = parents[i];
        if (p >= 0 && p < n && p != i) {
          bool ok = false;
          const float4x4 inv_p = math::invert(worlds[p], ok);
          (*local_buf)[i] = ok ? (inv_p * worlds[i]) : worlds[i];
        }
        else {
          (*local_buf)[i] = worlds[i];
        }
      }
      VMutableArray<float4x4> varray = VMutableArray<float4x4>::from_span(
          local_buf->as_mutable_span());
      ArmatureGeometry *arm_ptr = &armature;
      auto finish_fn = [arm_ptr, local_buf]() {
        const int count = arm_ptr->bones_num();
        const Span<int> p_indices = arm_ptr->parent_indices();
        const Span<int> topo = arm_ptr->topological_order();
        MutableSpan<float4x4> out_worlds = arm_ptr->world_transforms_for_write();
        for (const int i : topo) {
          if (i < 0 || i >= count) {
            continue;
          }
          const int p = p_indices[i];
          if (p >= 0 && p < count && p != i) {
            out_worlds[i] = out_worlds[p] * (*local_buf)[i];
          }
          else {
            out_worlds[i] = (*local_buf)[i];
          }
        }
      };
      return GAttributeWriter{std::move(varray), AttrDomain::Bone, std::move(finish_fn)};
    }
    AttributeStorage &storage = armature.attribute_storage();
    Attribute *attribute = storage.lookup(name);
    if (!attribute) {
      return {};
    }
    return attribute_to_writer(&armature, changed_tags(), armature.bones_num(),
                               *attribute);
  };
  fn.remove = [](void *owner, const StringRef name) -> bool {
    ArmatureGeometry &armature = *static_cast<ArmatureGeometry *>(owner);
    AttributeStorage &storage = armature.attribute_storage();
    if (const AttrBuiltinInfo *info = builtin_attributes().lookup_ptr(name)) {
      if (!info->deletable) {
        return false;
      }
    }
    const std::optional<AttrUpdateOnChange> fn =
        changed_tags().lookup_try(name);
    const bool removed = storage.remove(name);
    if (!removed) {
      return false;
    }
    if (fn) {
      (*fn)(owner);
    }
    return true;
  };
  fn.add = [](void *owner, const StringRef name, const AttrDomain domain,
              const AttrType type, const AttributeInit &initializer) {
    if (ELEM(name, "name", "position", "local_transform")) {
      return false;
    }
    ArmatureGeometry &armature = *static_cast<ArmatureGeometry *>(owner);
    const int domain_size = armature.bones_num();
    AttributeStorage &storage = armature.attribute_storage();
    if (const AttrBuiltinInfo *info = builtin_attributes().lookup_ptr(name)) {
      if (info->domain != domain || info->type != type) {
        return false;
      }
    }
    if (storage.lookup(name)) {
      return false;
    }
    const bool array = array_storage_required().contains(name);
    GList data = attribute_init_to_list(type, domain_size, initializer, array);
    storage.add(name, domain, std::move(data));
    if (initializer.type != AttributeInit::Type::Construct) {
      if (const std::optional<AttrUpdateOnChange> fn =
              changed_tags().lookup_try(name)) {
        (*fn)(owner);
      }
    }
    return true;
  };
  fn.rename = [](void *owner, const Map<StringRef, StringRef> &name_map,
                 bool overwrite) -> Set<StringRef> {
    ArmatureGeometry &armature = *static_cast<ArmatureGeometry *>(owner);
    return rename_attributes(
        armature.attribute_storage(), name_map, overwrite, builtin_attributes(),
        array_storage_required(),
        [&](const AttrDomain /*domain*/) { return armature.bones_num(); },
        std::nullopt, {});
  };
  fn.assign_data = [](void *owner, StringRef name,
                      const AttributeInit &initializer) {
    ArmatureGeometry &armature = *static_cast<ArmatureGeometry *>(owner);
    AttributeStorage &storage = armature.attribute_storage();
    Attribute *attr = storage.lookup(name);
    if (!attr) {
      return false;
    }
    GList data = attribute_init_to_list(
        attr->data_type(), armature.bones_num(), initializer,
        array_storage_required().contains(name));
    attr->assign_data(std::move(data));
    if (initializer.type != AttributeInit::Type::Construct) {
      if (const std::optional<AttrUpdateOnChange> fn =
              changed_tags().lookup_try(name)) {
        (*fn)(owner);
      }
    }
    return true;
  };

  return fn;
}

const AttributeAccessorFunctions &armature_attribute_accessor_functions() {
  static const AttributeAccessorFunctions fn =
      get_armature_accessor_functions();
  return fn;
}

} // namespace blender::bke
