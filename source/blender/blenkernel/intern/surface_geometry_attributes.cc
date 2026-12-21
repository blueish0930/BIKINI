/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup bke
 */

#include "BKE_attribute_math.hh"
#include "BKE_surface_geometry.hh"

#include "BLI_array_utils.hh"
#include "BLI_math_vector.hh"
#include "BLI_offset_indices.hh"

#include "attribute_storage_access.hh"

namespace blender::bke {

static void tag_positions_changed_cb(void *owner)
{
  static_cast<SurfaceGeometry *>(owner)->tag_positions_changed();
}

static void tag_topology_changed_cb(void *owner)
{
  static_cast<SurfaceGeometry *>(owner)->tag_topology_changed();
}

static const auto &changed_tags()
{
  static Map<StringRef, AttrUpdateOnChange> attributes{
      {"position", tag_positions_changed_cb},
      {"nurbs_weight", tag_positions_changed_cb},
      {"surface_flipped", tag_topology_changed_cb},
      {"material_index", tag_topology_changed_cb},
  };
  return attributes;
}

static const auto &builtin_attributes()
{
  static auto attributes = []() {
    Map<StringRef, AttrBuiltinInfo> map;

    static constexpr float3 default_position(0.0f, 0.0f, 0.0f);
    AttrBuiltinInfo position_info(AttrDomain::Point, AttrType::Float3);
    position_info.default_value = GPointer(CPPType::get<float3>(), &default_position);
    position_info.deletable = false;
    map.add_new("position", std::move(position_info));

    static constexpr float default_weight = 1.0f;
    AttrBuiltinInfo weight_info(AttrDomain::Point, AttrType::Float);
    weight_info.default_value = GPointer(CPPType::get<float>(), &default_weight);
    map.add_new("nurbs_weight", std::move(weight_info));

    static constexpr int default_mat_index = 0;
    AttrBuiltinInfo mat_info(AttrDomain::Face, AttrType::Int32);
    mat_info.default_value = GPointer(CPPType::get<int>(), &default_mat_index);
    map.add_new("material_index", std::move(mat_info));

    static constexpr int default_order = 4;
    AttrBuiltinInfo ord_u_info(AttrDomain::Face, AttrType::Int32);
    ord_u_info.default_value = GPointer(CPPType::get<int>(), &default_order);
    map.add_new("order_u", std::move(ord_u_info));

    AttrBuiltinInfo ord_v_info(AttrDomain::Face, AttrType::Int32);
    ord_v_info.default_value = GPointer(CPPType::get<int>(), &default_order);
    map.add_new("order_v", std::move(ord_v_info));

    static constexpr int default_count = 4;
    AttrBuiltinInfo cnt_u_info(AttrDomain::Face, AttrType::Int32);
    cnt_u_info.default_value = GPointer(CPPType::get<int>(), &default_count);
    map.add_new("count_u", std::move(cnt_u_info));

    AttrBuiltinInfo cnt_v_info(AttrDomain::Face, AttrType::Int32);
    cnt_v_info.default_value = GPointer(CPPType::get<int>(), &default_count);
    map.add_new("count_v", std::move(cnt_v_info));

    static constexpr bool default_cyclic = false;
    AttrBuiltinInfo cyc_u_info(AttrDomain::Face, AttrType::Bool);
    cyc_u_info.default_value = GPointer(CPPType::get<bool>(), &default_cyclic);
    map.add_new("cyclic_u", std::move(cyc_u_info));

    AttrBuiltinInfo cyc_v_info(AttrDomain::Face, AttrType::Bool);
    cyc_v_info.default_value = GPointer(CPPType::get<bool>(), &default_cyclic);
    map.add_new("cyclic_v", std::move(cyc_v_info));

    static constexpr bool default_flipped = false;
    AttrBuiltinInfo flipped_info(AttrDomain::Face, AttrType::Bool);
    flipped_info.default_value = GPointer(CPPType::get<bool>(), &default_flipped);
    map.add_new("surface_flipped", std::move(flipped_info));

    static constexpr int default_shell_id = -1;
    AttrBuiltinInfo shell_info(AttrDomain::Face, AttrType::Int32);
    shell_info.default_value = GPointer(CPPType::get<int>(), &default_shell_id);
    map.add_new("shell_id", std::move(shell_info));

    static constexpr int8_t default_display_mode = int8_t(SurfaceDisplayMode::Shaded);
    AttrBuiltinInfo disp_mode_info(AttrDomain::Face, AttrType::Int8);
    disp_mode_info.default_value = GPointer(CPPType::get<int8_t>(), &default_display_mode);
    map.add_new("display_mode", std::move(disp_mode_info));

    static constexpr float4 default_display_param(10.0f, 0.0f, 0.0f, 1.0f);
    AttrBuiltinInfo disp_param_info(AttrDomain::Face, AttrType::Float4);
    disp_param_info.default_value = GPointer(CPPType::get<float4>(), &default_display_param);
    map.add_new("display_param", std::move(disp_param_info));

    static constexpr float default_edge_tol = 1e-4f;
    AttrBuiltinInfo edge_tol_info(AttrDomain::Edge, AttrType::Float);
    edge_tol_info.default_value = GPointer(CPPType::get<float>(), &default_edge_tol);
    map.add_new("edge_tolerance", std::move(edge_tol_info));

    static constexpr float default_crease = 0.0f;
    AttrBuiltinInfo crease_info(AttrDomain::Edge, AttrType::Float);
    crease_info.default_value = GPointer(CPPType::get<float>(), &default_crease);
    map.add_new("crease", std::move(crease_info));

    return map;
  }();
  return attributes;
}

static const auto &array_storage_required()
{
  static Set<StringRef> attributes{"position"};
  return attributes;
}

static int surface_domain_size(const SurfaceGeometry &surface, const AttrDomain domain)
{
  switch (domain) {
    case AttrDomain::Point:
      return surface.control_points_num();
    case AttrDomain::Face:
      return surface.surfaces_num();
    case AttrDomain::Edge:
      return surface.edges_num();
    default:
      return 0;
  }
}

static GVArray adapt_surface_domain(const SurfaceGeometry &surface,
                                    const GVArray &varray,
                                    const AttrDomain from_domain,
                                    const AttrDomain to_domain)
{
  if (from_domain == to_domain) {
    return varray;
  }
  const OffsetIndices<int> cp_by_srf = surface.cp_by_surface();
  if (from_domain == AttrDomain::Face && to_domain == AttrDomain::Point) {
    const int pts_num = surface.control_points_num();
    const CPPType &type = varray.type();
    GArray<> result(type, pts_num);
    for (const int s : surface.surfaces_range()) {
      const IndexRange range = cp_by_srf[s];
      BUFFER_FOR_CPP_TYPE_VALUE(type, val);
      varray.get(s, val);
      for (const int p : range) {
        type.copy_assign(val, result[p]);
      }
      type.destruct(val);
    }
    return GVArray::from_garray(std::move(result));
  }
  if (from_domain == AttrDomain::Point && to_domain == AttrDomain::Face) {
    const int srf_num = surface.surfaces_num();
    const CPPType &type = varray.type();
    GArray<> result(type, srf_num);
    attribute_math::to_static_type(type, [&]<typename T>() {
      if constexpr (std::is_same_v<T, float> || std::is_same_v<T, float2> ||
                    std::is_same_v<T, float3> || std::is_same_v<T, ColorGeometry4f>)
      {
        const VArray<T> src = varray.typed<T>();
        MutableSpan<T> dst = result.as_mutable_span().typed<T>();
        for (const int s : surface.surfaces_range()) {
          const IndexRange range = cp_by_srf[s];
          attribute_math::DefaultMixer<T> mixer(MutableSpan<T>(&dst[s], 1));
          for (const int p : range) {
            mixer.mix_in(0, src[p], 1.0f);
          }
          mixer.finalize();
        }
      }
      else {
        for (const int s : surface.surfaces_range()) {
          const IndexRange range = cp_by_srf[s];
          if (!range.is_empty()) {
            varray.get(range.first(), result[s]);
          }
        }
      }
    });
    return GVArray::from_garray(std::move(result));
  }
  return {};
}

static constexpr AttributeAccessorFunctions get_surface_accessor_functions()
{
  AttributeAccessorFunctions fn{};
  fn.domain_supported = [](const void * /*owner*/, const AttrDomain domain) {
    return ELEM(domain, AttrDomain::Point, AttrDomain::Face, AttrDomain::Edge);
  };
  fn.domain_size = [](const void *owner, const AttrDomain domain) {
    return surface_domain_size(*static_cast<const SurfaceGeometry *>(owner), domain);
  };
  fn.builtin_domain_and_type =
      [](const void * /*owner*/, const StringRef name) -> std::optional<AttributeDomainAndType> {
    const AttrBuiltinInfo *info = builtin_attributes().lookup_ptr(name);
    if (!info) {
      return std::nullopt;
    }
    return AttributeDomainAndType{info->domain, info->type};
  };
  fn.get_builtin_default = [](const void * /*owner*/, StringRef name) -> GPointer {
    const AttrBuiltinInfo &info = builtin_attributes().lookup(name);
    return info.default_value;
  };
  fn.lookup_meta_data = [](const void *owner, StringRef name) -> std::optional<AttributeMetaData> {
    const SurfaceGeometry &surface = *static_cast<const SurfaceGeometry *>(owner);
    const Attribute *attr = surface.attributes_.lookup(name);
    if (!attr) {
      return std::nullopt;
    }
    return AttributeMetaData{attr->domain(), attr->data_type()};
  };
  fn.lookup = [](const void *owner, const StringRef name) -> GAttributeReader {
    const SurfaceGeometry &surface = *static_cast<const SurfaceGeometry *>(owner);
    const Attribute *attribute = surface.attributes_.lookup(name);
    if (!attribute) {
      return {};
    }
    return attribute_to_reader(
        *attribute, attribute->domain(), surface_domain_size(surface, attribute->domain()));
  };
  fn.adapt_domain = [](const void *owner,
                       const GVArray &varray,
                       const AttrDomain from_domain,
                       const AttrDomain to_domain) {
    return adapt_surface_domain(
        *static_cast<const SurfaceGeometry *>(owner), varray, from_domain, to_domain);
  };
  fn.foreach_attribute = [](const void *owner,
                            const FunctionRef<void(const AttributeIter &)> fn,
                            const AttributeAccessor &accessor) {
    const SurfaceGeometry &surface = *static_cast<const SurfaceGeometry *>(owner);
    for (const Attribute &attribute : surface.attributes_) {
      const auto get_fn = [&]() {
        return attribute_to_reader(
            attribute, attribute.domain(), surface_domain_size(surface, attribute.domain()));
      };
      AttributeIter iter(attribute.name(), attribute.domain(), attribute.data_type(), get_fn);
      iter.is_builtin = builtin_attributes().contains(attribute.name());
      iter.storage_type = attribute.storage_type();
      iter.accessor = &accessor;
      fn(iter);
      if (iter.is_stopped()) {
        break;
      }
    }
  };
  fn.lookup_validator = [](const void * /*owner*/, const StringRef name) -> AttributeValidator {
    const AttrBuiltinInfo *info = builtin_attributes().lookup_ptr(name);
    if (!info) {
      return {};
    }
    return info->validator;
  };
  fn.lookup_for_write = [](void *owner, const StringRef name) -> GAttributeWriter {
    SurfaceGeometry &surface = *static_cast<SurfaceGeometry *>(owner);
    Attribute *attribute = surface.attributes_.lookup(name);
    if (!attribute) {
      return {};
    }
    return attribute_to_writer(&surface,
                               changed_tags(),
                               surface_domain_size(surface, attribute->domain()),
                               *attribute);
  };
  fn.remove = [](void *owner, const StringRef name) -> bool {
    SurfaceGeometry &surface = *static_cast<SurfaceGeometry *>(owner);
    if (const AttrBuiltinInfo *info = builtin_attributes().lookup_ptr(name)) {
      if (!info->deletable) {
        return false;
      }
    }
    const std::optional<AttrUpdateOnChange> cb = changed_tags().lookup_try(name);
    const bool removed = surface.attributes_.remove(name);
    if (!removed) {
      return false;
    }
    if (cb) {
      (*cb)(owner);
    }
    return true;
  };
  fn.add = [](void *owner,
              const StringRef name,
              const AttrDomain domain,
              const AttrType type,
              const AttributeInit &initializer) {
    SurfaceGeometry &surface = *static_cast<SurfaceGeometry *>(owner);
    if (!ELEM(domain, AttrDomain::Point, AttrDomain::Face, AttrDomain::Edge)) {
      return false;
    }
    if (const AttrBuiltinInfo *info = builtin_attributes().lookup_ptr(name)) {
      if (info->domain != domain || info->type != type) {
        return false;
      }
    }
    if (surface.attributes_.lookup(name)) {
      return false;
    }
    const int domain_size = surface_domain_size(surface, domain);
    const bool array = array_storage_required().contains(name);
    GList data = attribute_init_to_list(type, domain_size, initializer, array);
    surface.attributes_.add(name, domain, std::move(data));
    if (initializer.type != AttributeInit::Type::Construct) {
      if (const std::optional<AttrUpdateOnChange> cb = changed_tags().lookup_try(name)) {
        (*cb)(owner);
      }
    }
    return true;
  };
  fn.rename = [](void *owner, const Map<StringRef, StringRef> &name_map, bool overwrite)
      -> Set<StringRef> {
    SurfaceGeometry &surface = *static_cast<SurfaceGeometry *>(owner);
    return rename_attributes(
        surface.attributes_,
        name_map,
        overwrite,
        builtin_attributes(),
        array_storage_required(),
        [&](const AttrDomain domain) { return surface_domain_size(surface, domain); },
        std::nullopt,
        {});
  };
  fn.assign_data = [](void *owner, StringRef name, const AttributeInit &initializer) {
    SurfaceGeometry &surface = *static_cast<SurfaceGeometry *>(owner);
    Attribute *attr = surface.attributes_.lookup(name);
    if (!attr) {
      return false;
    }
    const int domain_size = surface_domain_size(surface, attr->domain());
    GList data = attribute_init_to_list(
        attr->data_type(), domain_size, initializer, array_storage_required().contains(name));
    attr->assign_data(std::move(data));
    if (initializer.type != AttributeInit::Type::Construct) {
      if (const std::optional<AttrUpdateOnChange> cb = changed_tags().lookup_try(name)) {
        (*cb)(owner);
      }
    }
    return true;
  };

  return fn;
}

const AttributeAccessorFunctions &surface_attribute_accessor_functions()
{
  static const AttributeAccessorFunctions fn = get_surface_accessor_functions();
  return fn;
}

AttributeAccessor SurfaceGeometry::attributes() const
{
  return AttributeAccessor(this, surface_attribute_accessor_functions());
}

MutableAttributeAccessor SurfaceGeometry::attributes_for_write()
{
  return MutableAttributeAccessor(this, surface_attribute_accessor_functions());
}

}  // namespace blender::bke
