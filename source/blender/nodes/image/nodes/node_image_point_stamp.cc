/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Image Process: Point Stamp — full-GPU instanced quad stamper with hardware blending,
 * single-value or 2D-texture-sampled modifiers, per-point attributes, and on-demand MRT native Bundle.
 * Accepts PointCloud, Mesh (verts), Curves (control points), and Instances. */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

#include "BLI_array.hh"
#include "BLI_color.hh"
#include "BLI_color_types.hh"
#include "BLI_listbase.hh"
#include "BLI_map.hh"
#include "BLI_math_base.hh"
#include "BLI_math_euler.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_rotation.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_string_ref.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "DNA_curves_types.h"
#include "DNA_mesh_types.h"
#include "DNA_node_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_anonymous_attribute_id.hh"
#include "BKE_attribute.hh"
#include "BKE_curves.hh"
#include "BKE_instances.hh"
#include "BKE_mesh.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_pointcloud.hh"

#include "COM_bundle_item.hh"
#include "COM_domain.hh"
#include "COM_input_descriptor.hh"
#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "GPU_batch.hh"
#include "GPU_framebuffer.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"
#include "GPU_texture.hh"

#include "NOD_geometry_nodes_bundle_signature.hh"
#include "NOD_image_geometry_cache.hh"
#include "NOD_image_points.hh"
#include "NOD_menu_value.hh"
#include "NOD_socket_declarations.hh"
#include "NOD_socket_declarations_geometry.hh"

#include "BLT_translation.hh"
#include "RNA_types.hh"
#include "UI_resources.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_point_stamp_cc {

using namespace blender::compositor;
using namespace blender::nodes::image_points;

/* -------------------------------------------------------------------- */
/** \name Bundle signature from point attributes
 * \{ */

static bool attr_type_allowed(const bke::AttrType type)
{
  return ELEM(type,
              bke::AttrType::Float,
              bke::AttrType::Int32,
              bke::AttrType::Bool,
              bke::AttrType::Float2,
              bke::AttrType::Float3,
              bke::AttrType::Float4,
              bke::AttrType::ColorFloat,
              bke::AttrType::ColorByte,
              bke::AttrType::Quaternion);
}

static bool attr_name_for_bundle(const StringRef name)
{
  if (name.is_empty() || name.startswith(".") || name.startswith("_a_") ||
      bke::attribute_name_is_anonymous(name))
  {
    return false;
  }
  return name != "position" && name != "Color" && name != "Bundle";
}

struct AttrBundleItem {
  std::string name;
  bke::AttrType type = bke::AttrType::Float;
};

static eNodeSocketDatatype socket_type_for_attr(const bke::AttrType data_type)
{
  switch (data_type) {
    case bke::AttrType::Float:
    case bke::AttrType::Bool:
      return SOCK_FLOAT;
    case bke::AttrType::Int32:
      return SOCK_INT;
    case bke::AttrType::Float2:
    case bke::AttrType::Float3:
    case bke::AttrType::Float4:
    case bke::AttrType::Quaternion:
      return SOCK_VECTOR;
    case bke::AttrType::ColorFloat:
    case bke::AttrType::ColorByte:
    default:
      return SOCK_RGBA;
  }
}

static std::optional<int> vector_dimensions_for_attr(const bke::AttrType data_type)
{
  switch (data_type) {
    case bke::AttrType::Float2:
      return 2;
    case bke::AttrType::Float3:
      return 3;
    case bke::AttrType::Float4:
    case bke::AttrType::Quaternion:
      return 4;
    default:
      return std::nullopt;
  }
}

static Vector<AttrBundleItem> attributes_from_geometry(const bke::GeometrySet *geometry)
{
  Vector<AttrBundleItem> items;
  if (geometry) {
    std::optional<bke::AttributeAccessor> attrs;
    if (geometry->has_pointcloud()) {
      attrs = geometry->get_pointcloud()->attributes();
    }
    else if (geometry->has_mesh()) {
      attrs = geometry->get_mesh()->attributes();
    }
    else if (geometry->has_curves()) {
      attrs = geometry->get_curves()->geometry.wrap().attributes();
    }
    if (attrs) {
      attrs->foreach_attribute([&](const bke::AttributeIter &iter) {
        if (iter.domain != bke::AttrDomain::Point) {
          return;
        }
        if (!attr_type_allowed(iter.data_type) || !attr_name_for_bundle(iter.name)) {
          return;
        }
        items.append(AttrBundleItem{std::string(iter.name), iter.data_type});
      });
    }
    else if (geometry->has_instances()) {
      items.append(AttrBundleItem{std::string(attr_id), bke::AttrType::Int32});
    }
  }
  return items;
}

static bke::GeometrySet geometry_from_points_links(const bNode &node)
{
  if (const bke::GeometrySet *geo = lookup_upstream_geometry_for_signature(node)) {
    return *geo;
  }
  return {};
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Declaration
 * \{ */

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Points"_ustr)
      .structure_type(StructureType::Single)
      .compositor_realization_mode(CompositorInputRealizationMode::None)
      .description(
          "Geometry providing stamp points (PointCloud, Mesh vertices, Curves control points). "
          "Requires point attributes: 'scale' (Vector/Float), 'rotation' "
          "(Rotation/Quaternion/Vector/Float), 'id' (Int). Optional: 'tint' (Color, default "
          "white), 'alpha' (Float, default 1.0)");

  b.add_input<decl::Color>("Stamp"_ustr)
      .multi_input()
      .structure_type(StructureType::Dynamic)
      .compositor_realization_mode(CompositorInputRealizationMode::None)
      .description(
          "Stamp textures (multi-input). Color keeps premultiplied RGBA; Float masks become "
          "white x alpha. Points select stamp[id % count]");

  bke::GeometrySet geo_for_sig;
  if (const bNode *node = b.node_or_null()) {
    geo_for_sig = geometry_from_points_links(*node);
  }

  b.add_output<decl::Color>("Color"_ustr)
      .structure_type(StructureType::Dynamic)
      .description(
          "Stamped textures on points: full-GPU instanced perspective planes, Z-sorted alpha over");

  b.add_output<decl::Bundle>("Bundle"_ustr)
      .create_signature([](const bNode &node) {
        BundleSignature signature;
        if (node.runtime && node.runtime->owner_tree) {
          if (const auto cached = image_geometry_cache::lookup_node_bundle_signature(
                  node.runtime->owner_tree->id.session_uid, node.identifier))
          {
            for (const image_geometry_cache::BundleAttrSigItem &item : *cached) {
              if (BundleKey::from_str(item.name)) {
                signature.add(item.name,
                              eNodeSocketDatatype(item.socket_type),
                              NodeSocketInterfaceStructureType::Dynamic);
              }
            }
            if (!cached->is_empty()) {
              return signature;
            }
          }
        }
        signature.add("Color", SOCK_RGBA, NodeSocketInterfaceStructureType::Dynamic);
        const bke::GeometrySet geometry = geometry_from_points_links(node);
        for (const AttrBundleItem &item : attributes_from_geometry(&geometry)) {
          if (BundleKey::from_str(item.name)) {
            signature.add(
                item.name, socket_type_for_attr(item.type), NodeSocketInterfaceStructureType::Dynamic);
          }
        }
        return signature;
      })
      .structure_type(StructureType::Single)
      .description("Native Bundle containing Color and per-attribute stamped maps");

  /* Keep typed hidden output sockets for existing .blend compatibility. */
  for (const AttrBundleItem &item : attributes_from_geometry(
           geo_for_sig.is_empty() ? nullptr : &geo_for_sig))
  {
    switch (item.type) {
      case bke::AttrType::Float:
      case bke::AttrType::Bool:
        b.add_output<decl::Float>(UString(item.name))
            .structure_type(StructureType::Dynamic)
            .description("Internal attribute map (hidden)");
        break;
      case bke::AttrType::Int32:
        b.add_output<decl::Int>(UString(item.name))
            .structure_type(StructureType::Dynamic)
            .description("Internal attribute map (hidden)");
        break;
      case bke::AttrType::Float2:
        b.add_output<decl::Vector>(UString(item.name))
            .dimensions(2)
            .structure_type(StructureType::Dynamic)
            .description("Internal attribute map (hidden)");
        break;
      case bke::AttrType::Float3:
        b.add_output<decl::Vector>(UString(item.name))
            .dimensions(3)
            .structure_type(StructureType::Dynamic)
            .description("Internal attribute map (hidden)");
        break;
      case bke::AttrType::Float4:
      case bke::AttrType::Quaternion:
        b.add_output<decl::Vector>(UString(item.name))
            .dimensions(4)
            .structure_type(StructureType::Dynamic)
            .description("Internal attribute map (hidden)");
        break;
      default:
        b.add_output<decl::Color>(UString(item.name))
            .structure_type(StructureType::Dynamic)
            .description("Internal attribute map (hidden)");
        break;
    }
  }
}

static void node_update(bNodeTree *ntree, bNode *node)
{
  if (!ntree || !node) {
    return;
  }
  for (bNodeSocket &sock : node->outputs) {
    if (sock.type == SOCK_BUNDLE) {
      sock.flag &= ~SOCK_HIDDEN;
      continue;
    }
    if (StringRef(sock.identifier) == "Color" || StringRef(sock.name) == "Color") {
      sock.flag &= ~SOCK_HIDDEN;
    }
    else if (ELEM(sock.type, SOCK_RGBA, SOCK_FLOAT, SOCK_VECTOR, SOCK_INT, SOCK_BOOLEAN)) {
      sock.flag |= SOCK_HIDDEN;
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Point Gathering
 * \{ */

static constexpr float stamp_camera_distance = 1.0f;

struct PointStampData {
  float3 position;
  math::Quaternion rotation = math::Quaternion::identity();
  float2 size = float2(1.0f, 1.0f);
  bool has_size = true;
  float3 scale = float3(0.1f, 0.1f, 1.0f);
  int id = 0;
  float4 tint = float4(1.0f, 1.0f, 1.0f, 1.0f);
  float alpha = 1.0f;
  Vector<float4> attr_values;
};

static float4 attribute_value_to_float4(const bke::GAttributeReader &reader, const int index)
{
  if (!reader || !reader.varray) {
    return float4(0.0f, 0.0f, 0.0f, 1.0f);
  }
  const CPPType &type = reader.varray.type();
  if (type.is<float>()) {
    const float v = reader.varray.get<float>(index);
    return float4(v, v, v, 1.0f);
  }
  if (type.is<int>()) {
    const float v = float(reader.varray.get<int>(index));
    return float4(v, v, v, 1.0f);
  }
  if (type.is<bool>()) {
    const float v = reader.varray.get<bool>(index) ? 1.0f : 0.0f;
    return float4(v, v, v, 1.0f);
  }
  if (type.is<float2>()) {
    const float2 v = reader.varray.get<float2>(index);
    return float4(v.x, v.y, 0.0f, 1.0f);
  }
  if (type.is<float3>()) {
    const float3 v = reader.varray.get<float3>(index);
    return float4(v.x, v.y, v.z, 1.0f);
  }
  if (type.is<float4>()) {
    return reader.varray.get<float4>(index);
  }
  if (type.is<ColorGeometry4f>()) {
    const ColorGeometry4f c = reader.varray.get<ColorGeometry4f>(index);
    return float4(c.r, c.g, c.b, c.a);
  }
  if (type.is<ColorGeometry4b>()) {
    const ColorGeometry4b c = reader.varray.get<ColorGeometry4b>(index);
    return float4(c.r / 255.0f, c.g / 255.0f, c.b / 255.0f, c.a / 255.0f);
  }
  if (type.is<math::Quaternion>()) {
    const math::Quaternion q = reader.varray.get<math::Quaternion>(index);
    return float4(q.x, q.y, q.z, q.w);
  }
  return float4(0.0f, 0.0f, 0.0f, 1.0f);
}

static Vector<PointStampData> gather_points(const bke::GeometrySet &geometry,
                                            const Span<std::string> attr_names)
{
  Vector<PointStampData> points;
  std::optional<bke::AttributeAccessor> attrs;
  int count = 0;
  bool from_instances = false;

  if (geometry.has_pointcloud()) {
    const PointCloud &pc = *geometry.get_pointcloud();
    attrs = pc.attributes();
    count = pc.totpoint;
  }
  else if (geometry.has_mesh()) {
    const Mesh &mesh = *geometry.get_mesh();
    attrs = mesh.attributes();
    count = mesh.verts_num;
  }
  else if (geometry.has_curves()) {
    const Curves &curves_id = *geometry.get_curves();
    const bke::CurvesGeometry &curves = curves_id.geometry.wrap();
    attrs = curves.attributes();
    count = curves.points_num();
  }
  else if (geometry.has_instances()) {
    const bke::Instances &inst = *geometry.get_instances();
    count = inst.instances_num();
    from_instances = true;
  }

  if (count <= 0) {
    return points;
  }

  if (from_instances) {
    const bke::Instances &inst = *geometry.get_instances();
    const Span<float4x4> tfs = inst.transforms();
    points.reinitialize(count);
    for (int i = 0; i < count; i++) {
      PointStampData &pt = points[i];
      pt.position = tfs[i].location();
      pt.rotation = math::Quaternion::identity();
      pt.size = float2(1.0f, 1.0f);
      pt.has_size = true;
      pt.scale = float3(0.1f, 0.1f, 1.0f);
      pt.id = i;
      pt.tint = float4(1.0f, 1.0f, 1.0f, 1.0f);
      pt.alpha = 1.0f;
      pt.attr_values.reinitialize(attr_names.size());
      pt.attr_values.fill(float4(0.0f, 0.0f, 0.0f, 1.0f));
      for (const int a : attr_names.index_range()) {
        if (attr_names[a] == attr_id) {
          pt.attr_values[a] = float4(float(pt.id), float(pt.id), float(pt.id), 1.0f);
        }
      }
    }
    return points;
  }

  const VArraySpan<float3> positions = *attrs->lookup_or_default<float3>(
      "position", bke::AttrDomain::Point, float3(0.5f, 0.5f, 0.0f));

  /* Rotation attribute: Quaternion, Float3 (XYZ Euler), or Float (Z angle). */
  const std::optional<bke::AttributeMetaData> rot_meta = attrs->lookup_meta_data(attr_rotation);
  const bool rot_is_quat = rot_meta && rot_meta->data_type == bke::AttrType::Quaternion;
  const bool rot_is_euler = rot_meta && rot_meta->data_type == bke::AttrType::Float3;
  const bool rot_is_float = rot_meta && rot_meta->data_type == bke::AttrType::Float;
  const VArray<math::Quaternion> rot_quats = *attrs->lookup_or_default<math::Quaternion>(
      attr_rotation, bke::AttrDomain::Point, math::Quaternion::identity());
  const VArray<float3> rot_eulers = *attrs->lookup_or_default<float3>(
      attr_rotation, bke::AttrDomain::Point, float3(0.0f));
  const VArray<float> rot_floats = *attrs->lookup_or_default<float>(
      attr_rotation, bke::AttrDomain::Point, 0.0f);

  /* Scale attribute: Float3, Float2, or Float (used directly as stamp size). */
  const std::optional<bke::AttributeMetaData> scale_meta = attrs->lookup_meta_data("scale");
  const bool scale_is_float3 = scale_meta && scale_meta->data_type == bke::AttrType::Float3;
  const bool scale_is_float2 = scale_meta && scale_meta->data_type == bke::AttrType::Float2;
  const bool scale_is_float = scale_meta && scale_meta->data_type == bke::AttrType::Float;
  const VArray<float3> scales3 = *attrs->lookup_or_default<float3>(
      "scale", bke::AttrDomain::Point, float3(1.0f));
  const VArray<float2> scales2 = *attrs->lookup_or_default<float2>(
      "scale", bke::AttrDomain::Point, float2(1.0f));
  const VArray<float> scales1 = *attrs->lookup_or_default<float>(
      "scale", bke::AttrDomain::Point, 1.0f);

  /* ID attribute. */
  const VArray<int> ids = *attrs->lookup_or_default<int>(attr_id, bke::AttrDomain::Point, 0);

  /* Tint attribute: ColorFloat, ColorByte, Float4, or Float3. */
  const std::optional<bke::AttributeMetaData> tint_meta = attrs->lookup_meta_data("tint");
  const bool has_tint = tint_meta.has_value();
  const VArray<ColorGeometry4f> tints = *attrs->lookup_or_default<ColorGeometry4f>(
      "tint", bke::AttrDomain::Point, ColorGeometry4f(1.0f, 1.0f, 1.0f, 1.0f));

  /* Alpha attribute. */
  const VArray<float> alphas = *attrs->lookup_or_default<float>(
      attr_alpha, bke::AttrDomain::Point, 1.0f);

  Vector<bke::GAttributeReader> attr_readers;
  attr_readers.reserve(attr_names.size());
  for (const std::string &name : attr_names) {
    attr_readers.append(attrs->lookup(name, bke::AttrDomain::Point));
  }

  points.reinitialize(count);
  threading::parallel_for(IndexRange(count), 1024, [&](const IndexRange range) {
    for (const int i : range) {
      PointStampData &pt = points[i];
      pt.position = positions[i];

      if (rot_is_quat) {
        pt.rotation = math::normalize(rot_quats[i]);
      }
      else if (rot_is_euler) {
        pt.rotation = math::to_quaternion(math::EulerXYZ(rot_eulers[i]));
      }
      else if (rot_is_float) {
        pt.rotation = math::to_quaternion(math::AxisAngle(float3(0.0f, 0.0f, 1.0f), rot_floats[i]));
      }
      else {
        pt.rotation = math::Quaternion::identity();
      }

      /* Unit base size so 'scale' directly controls stamp size in canvas/world units. */
      pt.size = float2(1.0f, 1.0f);
      pt.has_size = true;

      if (scale_is_float3) {
        pt.scale = scales3[i];
      }
      else if (scale_is_float2) {
        const float2 s2 = scales2[i];
        pt.scale = float3(s2.x, s2.y, 1.0f);
      }
      else if (scale_is_float) {
        const float s1 = scales1[i];
        pt.scale = float3(s1, s1, s1);
      }
      else {
        pt.scale = float3(1.0f, 1.0f, 1.0f);
      }

      pt.id = ids[i];
      if (has_tint) {
        const ColorGeometry4f c = tints[i];
        pt.tint = float4(c.r, c.g, c.b, c.a);
      }
      else {
        pt.tint = float4(1.0f, 1.0f, 1.0f, 1.0f);
      }
      pt.alpha = math::clamp(alphas[i], 0.0f, 1.0f);

      pt.attr_values.reinitialize(attr_names.size());
      for (const int a : attr_names.index_range()) {
        pt.attr_values[a] = attribute_value_to_float4(attr_readers[a], i);
      }
    }
  });
  return points;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Full-GPU Point Stamp Operation
 * \{ */

class PointStampOperation : public NodeOperation {
 public:
  PointStampOperation(Context &context, const bNode &node) : NodeOperation(context, node)
  {
    InputDescriptor &points_desc = this->get_input_descriptor("Points"_ustr);
    points_desc.skip_type_conversion = true;
    points_desc.expects_single_value = true;
    points_desc.realization_mode = InputRealizationMode::None;

    for (const int i : IndexRange(32)) {
      const std::string id = (i == 0) ? std::string("Stamp") : ("Stamp__" + std::to_string(i));
      InputDescriptor &desc = this->get_input_descriptor(UString(id));
      desc.realization_mode = InputRealizationMode::None;
      desc.skip_type_conversion = true;
    }
  }

  Domain compute_domain() override
  {
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    Result &color_out = this->get_result("Color"_ustr);
    Result &bundle_out = this->get_result("Bundle"_ustr);
    const bool need_bundle = this->is_result_needed("Bundle"_ustr);
    const bool need_color = this->is_result_needed("Color"_ustr) || need_bundle;

    const bke::GeometrySet *geometry = nullptr;
    const bke::GeometrySet empty;
    const bool points_input_ok = this->has_input("Points");
    bool points_type_error = false;
    if (points_input_ok) {
      const Result &points = this->get_input("Points"_ustr);
      if (points.type() == ResultType::Geometry && points.is_allocated()) {
        geometry = points.get_single_value<GeometryPtr>().get();
      }
      else {
        points_type_error = true;
        this->add_warning(nodes::NodeWarningType::Error, TIP_("Points expects a geometry input"));
      }
    }
    if (!geometry) {
      geometry = &empty;
    }

    /* Gather connected multi-input Stamp textures (max 32, matching logical link order). */
    Vector<const Result *> stamps;
    {
      const bNodeSocket *stamp_sock = nullptr;
      for (const bNodeSocket *input : this->node().input_sockets()) {
        if (input->type == SOCK_RGBA && input->is_multi_input()) {
          stamp_sock = input;
          break;
        }
      }
      const bool has_any_link = stamp_sock && stamp_sock->is_logically_linked();
      if (has_any_link) {
        for (const int i : IndexRange(32)) {
          const std::string id = (i == 0) ? std::string("Stamp") : ("Stamp__" + std::to_string(i));
          if (!this->has_input(id)) {
            break;
          }
          const Result &stamp = this->get_input(UString(id));
          if (!stamp.is_allocated()) {
            continue;
          }
          if (ELEM(stamp.type(),
                   ResultType::Color,
                   ResultType::Float,
                   ResultType::Float3,
                   ResultType::Float4))
          {
            stamps.append(&stamp);
          }
        }
      }
    }

    const Domain domain = this->context().get_compositing_domain();
    const int2 res = math::max(domain.data_size, int2(1));

    const Vector<AttrBundleItem> attr_items = attributes_from_geometry(geometry);
    Vector<std::string> attr_names;
    Map<std::string, int> attr_name_to_src;
    attr_names.reserve(attr_items.size());
    for (const int i : attr_items.index_range()) {
      attr_names.append(attr_items[i].name);
      attr_name_to_src.add(attr_items[i].name, i);
    }

    Vector<std::string> attr_outputs_needed;
    for (const std::string &name : attr_names) {
      bool needed = need_bundle;
      if (!needed && this->has_result(name)) {
        needed = this->is_result_needed(UString(name));
      }
      if (needed) {
        attr_outputs_needed.append(name);
      }
    }

    if (!this->context().use_gpu() ||
        GPU_shader_create_info_get("compositor_point_stamp") == nullptr)
    {
      this->allocate_empty_outputs(domain, need_color, need_bundle, attr_outputs_needed, attr_items, attr_name_to_src);
      return;
    }

    gpu::Shader *stamp_shader = this->context().get_shader("compositor_point_stamp");
    if (!stamp_shader) {
      this->allocate_empty_outputs(domain, need_color, need_bundle, attr_outputs_needed, attr_items, attr_name_to_src);
      return;
    }

    /* Validate required point attributes on non-empty geometry: scale, rotation, id. */
    if (points_input_ok && !points_type_error && !geometry->is_empty()) {
      std::optional<bke::AttributeAccessor> req_attrs;
      int pt_count = 0;
      if (geometry->has_pointcloud()) {
        req_attrs = geometry->get_pointcloud()->attributes();
        pt_count = geometry->get_pointcloud()->totpoint;
      }
      else if (geometry->has_mesh()) {
        req_attrs = geometry->get_mesh()->attributes();
        pt_count = geometry->get_mesh()->verts_num;
      }
      else if (geometry->has_curves()) {
        req_attrs = geometry->get_curves()->geometry.wrap().attributes();
        pt_count = geometry->get_curves()->geometry.wrap().points_num();
      }
      if (pt_count > 0 && req_attrs) {
        std::string missing;
        for (const StringRef req_name :
             {StringRef("scale"), StringRef(attr_rotation), StringRef(attr_id)})
        {
          const std::optional<bke::AttributeMetaData> meta = req_attrs->lookup_meta_data(req_name);
          if (!meta || meta->domain != bke::AttrDomain::Point) {
            if (!missing.empty()) {
              missing += ", ";
            }
            missing += "'";
            missing += req_name;
            missing += "'";
          }
        }
        if (!missing.empty()) {
          this->add_warning(
              nodes::NodeWarningType::Error,
              std::string(TIP_("Points geometry is missing required point attributes")) + ": " +
                  missing);
          this->allocate_empty_outputs(
              domain, need_color, need_bundle, attr_outputs_needed, attr_items, attr_name_to_src);
          return;
        }
      }
    }

    Vector<PointStampData> points = (points_input_ok && !points_type_error) ?
                                        gather_points(*geometry, attr_names) :
                                        Vector<PointStampData>{};

    /* Far -> near by point Z (higher Z is closer to camera at +Z). */
    std::sort(points.begin(), points.end(), [](const PointStampData &a, const PointStampData &b) {
      return a.position.z < b.position.z;
    });

    const bool do_draw = !points.is_empty() && (need_color || !attr_outputs_needed.is_empty()) &&
                         (!stamps.is_empty() || !attr_outputs_needed.is_empty());
    if (!do_draw) {
      this->allocate_empty_outputs(domain, need_color, need_bundle, attr_outputs_needed, attr_items, attr_name_to_src);
      return;
    }

    /* 1x1 fallback GPU texture for unbound sampler slots & single-value stamp inputs. */
    const float4 zero_px(0.0f, 0.0f, 0.0f, 0.0f);
    gpu::Texture *dummy_tx = GPU_texture_create_2d(
        "point_stamp_dummy", 1, 1, 1, gpu::TextureFormat::SFLOAT_32_32_32_32, GPU_TEXTURE_USAGE_SHADER_READ, &zero_px.x);

    Vector<gpu::Texture *> owned_single_textures;
    Vector<gpu::Texture *> stamp_gpu_textures;
    Vector<bool> stamp_is_float;
    stamp_gpu_textures.reserve(stamps.size());
    stamp_is_float.reserve(stamps.size());

    for (const Result *stamp : stamps) {
      const bool is_flt = (stamp->type() == ResultType::Float);
      stamp_is_float.append(is_flt);
      if (stamp->is_single_value()) {
        float4 px(0.0f);
        if (stamp->type() == ResultType::Color) {
          const Color c = stamp->get_single_value_default<Color>();
          px = float4(c.r, c.g, c.b, c.a);
        }
        else if (stamp->type() == ResultType::Float) {
          const float v = stamp->get_single_value_default<float>();
          px = float4(v, v, v, v);
        }
        else if (stamp->type() == ResultType::Float3) {
          const float3 v = stamp->get_single_value_default<float3>();
          px = float4(v.x, v.y, v.z, 1.0f);
        }
        else if (stamp->type() == ResultType::Float4) {
          px = stamp->get_single_value_default<float4>();
        }
        gpu::Texture *t = GPU_texture_create_2d(
            "point_stamp_single", 1, 1, 1, gpu::TextureFormat::SFLOAT_32_32_32_32, GPU_TEXTURE_USAGE_SHADER_READ, &px.x);
        owned_single_textures.append(t);
        stamp_gpu_textures.append(t);
      }
      else {
        stamp_gpu_textures.append(stamp->gpu_texture() ? stamp->gpu_texture() : dummy_tx);
      }
    }

    /* Identity uniforms — all transforms/tint/alpha/id come from per-point attributes. */
    const int tex_flags = 0;
    const float u_size = 0.1f;
    const float4 u_rot(0.0f, 0.0f, 0.0f, 1.0f); /* (x, y, z, w) */
    const float4 u_scale(1.0f, 1.0f, 1.0f, 0.0f);
    const int u_id = 0;
    const float4 u_tint(1.0f, 1.0f, 1.0f, 1.0f);
    const float u_alpha = 1.0f;
    gpu::Texture *mod_tx[6] = {dummy_tx, dummy_tx, dummy_tx, dummy_tx, dummy_tx, dummy_tx};

    /* Pack point transform SSBO (5 float4 per point). */
    const int n_points = int(points.size());
    Array<float4> point_data(n_points * 5);
    for (int i = 0; i < n_points; i++) {
      const PointStampData &pt = points[i];
      point_data[i * 5 + 0] = float4(pt.position.x, pt.position.y, pt.position.z, pt.size.x);
      point_data[i * 5 + 1] = float4(pt.rotation.x, pt.rotation.y, pt.rotation.z, pt.rotation.w);
      point_data[i * 5 + 2] = float4(pt.scale.x, pt.scale.y, float(pt.id), pt.alpha);
      point_data[i * 5 + 3] = pt.tint;
      point_data[i * 5 + 4] = float4(pt.size.y, pt.has_size ? 1.0f : 0.0f, 0.0f, 0.0f);
    }
    gpu::StorageBuf *point_ssbo = GPU_storagebuf_create_ex(
        size_t(point_data.size()) * sizeof(float4),
        point_data.data(),
        GPU_USAGE_STATIC,
        "point_stamp_points");

    /* Allocate Color MRT result and per-attribute RGBA MRT results. */
    Result color_mrt = this->context().create_result(ResultType::Color);
    color_mrt.allocate_texture(domain, true, ResultStorageType::GPUImage);

    Vector<Result> attr_mrts;
    attr_mrts.reserve(attr_outputs_needed.size());
    for (const int i : attr_outputs_needed.index_range()) {
      UNUSED_VARS(i);
      Result r = this->context().create_result(ResultType::Color);
      r.allocate_texture(domain, true, ResultStorageType::GPUImage);
      attr_mrts.append(std::move(r));
    }

    /* Procedural 6-vertex quad batch (zero VBO allocation). */
    gpu::Batch *quad_batch = GPU_batch_create_procedural(GPU_PRIM_TRIS, 6);

    const GPUDepthTest prev_depth = GPU_depth_test_get();
    const GPUFaceCullTest prev_cull = GPU_face_culling_get();
    const GPUBlend prev_blend = GPU_blend_get();

    /* Run multi-pass MRT: 4 attributes per pass (Pass 0 also writes Color). */
    const int num_passes = math::max(1, (int(attr_outputs_needed.size()) + 3) / 4);
    const int stamp_batches = math::max(1, (int(stamp_gpu_textures.size()) + 7) / 8);

    Array<float4> attr_ssbo_data(n_points * 4);
    gpu::StorageBuf *attr_ssbo = GPU_storagebuf_create_ex(
        size_t(attr_ssbo_data.size()) * sizeof(float4),
        nullptr,
        GPU_USAGE_DYNAMIC,
        "point_stamp_attrs");

    for (int pass = 0; pass < num_passes; pass++) {
      const int attr_base = pass * 4;
      int attr_alpha_mask = 0;
      gpu::Texture *att_tex[4] = {nullptr, nullptr, nullptr, nullptr};
      int src_indices[4] = {-1, -1, -1, -1};

      for (int slot = 0; slot < 4; slot++) {
        const int ai = attr_base + slot;
        if (ai < attr_outputs_needed.size()) {
          att_tex[slot] = attr_mrts[ai].gpu_texture();
          src_indices[slot] = attr_name_to_src.lookup_default(attr_outputs_needed[ai], -1);
        }
      }

      for (int i = 0; i < n_points; i++) {
        const PointStampData &pt = points[i];
        for (int slot = 0; slot < 4; slot++) {
          const int si = src_indices[slot];
          attr_ssbo_data[i * 4 + slot] = (si >= 0 && si < pt.attr_values.size()) ?
                                             pt.attr_values[si] :
                                             float4(0.0f);
        }
      }
      GPU_storagebuf_update(attr_ssbo, attr_ssbo_data.data());

      auto color_att = [](gpu::Texture *tex) {
        return tex ? GPU_ATTACHMENT_TEXTURE(tex) : GPU_ATTACHMENT_NONE;
      };
      gpu::FrameBuffer *fb = nullptr;
      GPU_framebuffer_ensure_config(
          &fb,
          {
              GPU_ATTACHMENT_NONE,
              color_att(pass == 0 ? color_mrt.gpu_texture() : nullptr),
              color_att(att_tex[0]),
              color_att(att_tex[1]),
              color_att(att_tex[2]),
              color_att(att_tex[3]),
          });
      GPU_framebuffer_bind(fb);
      GPU_framebuffer_clear_color(fb, double4(0.0, 0.0, 0.0, 0.0));

      GPU_clip_control_unit_range(false);
      GPU_scissor_test(false);
      GPU_depth_test(GPU_DEPTH_NONE);
      GPU_face_culling(GPU_CULL_NONE);
      GPU_blend(GPU_BLEND_ALPHA_PREMULT);

      GPU_shader_bind(stamp_shader);
      GPU_batch_set_shader(quad_batch, stamp_shader);
      GPU_storagebuf_bind(point_ssbo, 0);
      GPU_storagebuf_bind(attr_ssbo, 1);

      /* Bind modifier textures using shader sampler bindings. */
      static const char *mod_names[6] = {
          "size_tx", "rotation_tx", "scale_tx", "index_tx", "tint_tx", "alpha_tx"};
      for (int m = 0; m < 6; m++) {
        const int binding = GPU_shader_get_sampler_binding(stamp_shader, mod_names[m]);
        if (binding >= 0) {
          GPU_texture_bind(mod_tx[m], binding);
        }
      }

      GPU_shader_uniform_2iv(stamp_shader, "u_res", &res.x);
      const float4 size_alpha_cam(u_size, u_alpha, stamp_camera_distance, 0.0f);
      GPU_shader_uniform_4fv(stamp_shader, "u_size_alpha_cam", &size_alpha_cam.x);
      GPU_shader_uniform_4fv(stamp_shader, "u_rot", &u_rot.x);
      GPU_shader_uniform_4fv(stamp_shader, "u_scale", &u_scale.x);
      GPU_shader_uniform_4fv(stamp_shader, "u_tint", &u_tint.x);
      const int4 modes(u_id, tex_flags, 0, 0);
      GPU_shader_uniform_int_ex(
          stamp_shader, GPU_shader_get_uniform(stamp_shader, "u_modes"), 4, 1, &modes.x);

      static const char *stamp_names[8] = {"stamp_tx0",
                                           "stamp_tx1",
                                           "stamp_tx2",
                                           "stamp_tx3",
                                           "stamp_tx4",
                                           "stamp_tx5",
                                           "stamp_tx6",
                                           "stamp_tx7"};
      for (int sb = 0; sb < stamp_batches; sb++) {
        const int batch_off = sb * 8;
        int float_mask = 0;
        for (int k = 0; k < 8; k++) {
          const int si = batch_off + k;
          const int binding = GPU_shader_get_sampler_binding(stamp_shader, stamp_names[k]);
          if (si < stamp_gpu_textures.size()) {
            if (binding >= 0) {
              GPU_texture_bind(stamp_gpu_textures[si], binding);
            }
            if (stamp_is_float[si]) {
              float_mask |= (1 << k);
            }
          }
          else if (binding >= 0) {
            GPU_texture_bind(dummy_tx, binding);
          }
        }
        const int4 stamp_info(int(stamp_gpu_textures.size()), batch_off, float_mask, attr_alpha_mask);
        GPU_shader_uniform_int_ex(stamp_shader,
                                  GPU_shader_get_uniform(stamp_shader, "u_stamp_info"),
                                  4,
                                  1,
                                  &stamp_info.x);
        GPU_shader_uniform_1i(stamp_shader, "u_instance_offset", 0);

        GPU_batch_draw_advanced(quad_batch, 0, 6, 0, n_points);
      }

      GPU_texture_unbind_all();
      GPU_shader_unbind();
      GPU_storagebuf_unbind(point_ssbo);
      GPU_storagebuf_unbind(attr_ssbo);
      GPU_framebuffer_restore();
      GPU_framebuffer_free(fb);
    }

    GPU_depth_test(prev_depth);
    GPU_face_culling(prev_cull);
    GPU_blend(prev_blend);
    GPU_batch_discard(quad_batch);
    GPU_storagebuf_free(point_ssbo);
    GPU_storagebuf_free(attr_ssbo);
    GPU_texture_free(dummy_tx);
    for (gpu::Texture *t : owned_single_textures) {
      GPU_texture_free(t);
    }

    GPU_memory_barrier(GPUBarrier(GPU_BARRIER_FRAMEBUFFER | GPU_BARRIER_TEXTURE_FETCH |
                                  GPU_BARRIER_SHADER_IMAGE_ACCESS));

    /* Publish Color and extract typed attribute Results on GPU -> native Bundle. */
    BundlePtr bundle = need_bundle ? Bundle::create() : BundlePtr();
    const auto add_item = [&](const StringRef name, Result &value) {
      if (bundle && value.is_allocated()) {
        if (const std::optional<BundleKey> key = BundleKey::from_str(name)) {
          bundle.ensure_mutable_inplace().add(
              *key, BundleItem::new_bundle_item_value(context(), value));
        }
      }
    };

    if (need_color) {
      if (this->is_result_needed("Color"_ustr)) {
        color_out.share_data(color_mrt);
      }
      add_item("Color", color_mrt);
    }
    color_mrt.reset();

    for (const int i : attr_outputs_needed.index_range()) {
      const std::string &name = attr_outputs_needed[i];
      const AttrBundleItem &item = attr_items[attr_name_to_src.lookup(name)];
      const ResultType type = socket_data_type_to_result_type(
          socket_type_for_attr(item.type), vector_dimensions_for_attr(item.type).value_or(3));
      const ResultPrecision precision = type == ResultType::Int ? ResultPrecision::Full :
                                                                  context().get_precision();
      Result extracted = context().create_result(type, precision);
      this->extract_attr_gpu(attr_mrts[i], extracted, false);
      attr_mrts[i].reset();

      if (this->has_result(name)) {
        Result &out = this->get_result(UString(name));
        if (this->is_result_needed(UString(name)) && out.type() == type) {
          out.share_data(extracted);
        }
      }
      add_item(name, extracted);
      extracted.reset();
    }

    if (need_bundle) {
      if (this->node().runtime && this->node().runtime->owner_tree) {
        Vector<image_geometry_cache::BundleAttrSigItem> sig_items;
        sig_items.append({"Color", int(SOCK_RGBA)});
        for (const AttrBundleItem &item : attr_items) {
          sig_items.append({item.name, int(socket_type_for_attr(item.type))});
        }
        image_geometry_cache::store_node_bundle_signature(
            this->node().runtime->owner_tree->id.session_uid, this->node().identifier, sig_items);
      }
      bundle_out.allocate_single_value();
      bundle_out.set_single_value(std::move(bundle));
    }
    this->allocate_default_remaining_outputs();
  }

 private:
  void extract_attr_gpu(const Result &premul_rgba, Result &out, const bool is_alpha_mask)
  {
    if (out.type() == ResultType::Color) {
      out.share_data(premul_rgba);
      return;
    }
    const char *shader_name = nullptr;
    if (is_alpha_mask) {
      shader_name = "compositor_point_stamp_extract_alpha";
    }
    else {
      switch (out.type()) {
        case ResultType::Float:
          shader_name = "compositor_point_stamp_extract_float";
          break;
        case ResultType::Float2:
          shader_name = "compositor_point_stamp_extract_float2";
          break;
        case ResultType::Float3:
          shader_name = "compositor_point_stamp_extract_float3";
          break;
        case ResultType::Float4:
          shader_name = "compositor_point_stamp_extract_float4";
          break;
        case ResultType::Int:
          shader_name = "compositor_point_stamp_extract_int";
          break;
        default:
          out.share_data(premul_rgba);
          return;
      }
    }
    gpu::Shader *shader = this->context().get_shader(shader_name, out.precision());
    if (!shader) {
      out.allocate_invalid();
      return;
    }
    GPU_shader_bind(shader);
    premul_rgba.bind_as_texture(shader, "input_tx");
    out.allocate_texture(premul_rgba.domain());
    out.bind_as_image(shader, "output_img");
    compute_dispatch_threads_at_least(shader, premul_rgba.domain().data_size);
    premul_rgba.unbind_as_texture();
    out.unbind_as_image();
    GPU_shader_unbind();
    GPU_memory_barrier(GPUBarrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH));
  }

  void allocate_empty_outputs(const Domain &domain,
                              const bool need_color,
                              const bool need_bundle,
                              const Span<std::string> attr_outputs_needed,
                              const Span<AttrBundleItem> attr_items,
                              const Map<std::string, int> &attr_name_to_src)
  {
    BundlePtr bundle = need_bundle ? Bundle::create() : BundlePtr();
    auto add_zero_item = [&](const StringRef name, const ResultType type) {
      Result r = this->context().create_result(type);
      r.allocate_single_value();
      switch (type) {
        case ResultType::Float:
          r.set_single_value(0.0f);
          break;
        case ResultType::Int:
          r.set_single_value(0);
          break;
        case ResultType::Float2:
          r.set_single_value(float2(0.0f));
          break;
        case ResultType::Float3:
          r.set_single_value(float3(0.0f));
          break;
        case ResultType::Float4:
          r.set_single_value(float4(0.0f));
          break;
        case ResultType::Color:
        default:
          r.set_single_value(Color(0.0f, 0.0f, 0.0f, 0.0f));
          break;
      }
      if (bundle) {
        if (const std::optional<BundleKey> key = BundleKey::from_str(name)) {
          bundle.ensure_mutable_inplace().add(
              *key, BundleItem::new_bundle_item_value(this->context(), r));
        }
      }
      if (this->has_result(name)) {
        Result &out = this->get_result(UString(name));
        if (this->is_result_needed(UString(name)) && out.type() == type) {
          out.share_data(r);
        }
      }
      r.reset();
    };

    UNUSED_VARS(domain);
    if (need_color) {
      add_zero_item("Color", ResultType::Color);
    }
    for (const std::string &name : attr_outputs_needed) {
      const AttrBundleItem &item = attr_items[attr_name_to_src.lookup(name)];
      const ResultType type = socket_data_type_to_result_type(
          socket_type_for_attr(item.type), vector_dimensions_for_attr(item.type).value_or(3));
      add_zero_item(name, type);
    }
    if (need_bundle) {
      Result &bundle_out = this->get_result("Bundle"_ustr);
      bundle_out.allocate_single_value();
      bundle_out.set_single_value(std::move(bundle));
    }
    this->allocate_default_remaining_outputs();
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new PointStampOperation(context, node);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Registration
 * \{ */

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodePointStamp"_ustr);
  ntype.ui_name = "Point Stamp";
  ntype.ui_description =
      "Full-GPU instanced texture stamper on geometry points (PointCloud, Mesh, Curves, "
      "Instances) with per-point attributes, single-value or 2D-texture modifiers, and Bundle "
      "output";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.updatefunc = node_update;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

/** \} */

}  // namespace blender::nodes::node_image_point_stamp_cc
