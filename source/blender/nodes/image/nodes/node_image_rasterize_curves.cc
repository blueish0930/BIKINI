/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Image Process: Rasterize Curves — full-GPU ribbon curve rasterizer with analytical AA,
 * Round/Sharp joints, Flat/Round endpoints, uniform arc-length resampling, optional Camera,
 * and dynamic intrinsic + point/curve attributes packed into a native Bundle. */

#include <algorithm>
#include <cctype>
#include <cmath>
#include <optional>
#include <string>

#include "BLI_array.hh"
#include "BLI_color_types.hh"
#include "BLI_listbase.hh"
#include "BLI_map.hh"
#include "BLI_math_base.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_offset_indices.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "DNA_curves_types.h"
#include "DNA_mesh_types.h"
#include "DNA_node_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"

#include "BKE_anonymous_attribute_id.hh"
#include "BKE_attribute.hh"
#include "BKE_curves.hh"
#include "BKE_geometry_set.hh"
#include "BKE_layer.hh"
#include "BKE_main.hh"
#include "BKE_mesh.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_scene.hh"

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

#include "RE_pipeline.h"
#include "render_types.h"

#include "NOD_geometry_nodes_bundle_signature.hh"
#include "NOD_image_geometry_cache.hh"
#include "NOD_image_points.hh"
#include "NOD_menu_value.hh"
#include "NOD_socket_declarations.hh"
#include "NOD_socket_declarations_geometry.hh"

#include "BLT_translation.hh"
#include "RNA_types.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_rasterize_curves_cc {

using namespace blender::compositor;
using namespace blender::nodes::image_points;
using namespace blender::nodes::image_geometry_cache;

enum class CurveRasterMode : int {
  World = 0,
  Camera = 1,
};

enum class CurveJointMode : int {
  Round = 0,
  Sharp = 1,
};

enum class CurveEndpointMode : int {
  Flat = 0,
  Round = 1,
};

static const EnumPropertyItem curve_mode_items[] = {
    {int(CurveRasterMode::World),
     "WORLD",
     0,
     N_("World Space"),
     N_("Orthographic projection along Ray Direction")},
    {int(CurveRasterMode::Camera),
     "CAMERA",
     0,
     N_("Camera Space"),
     N_("Project through a Blender Camera object (empty uses scene camera)")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem joint_items[] = {
    {int(CurveJointMode::Round), "ROUND", 0, N_("Round"), N_("Smooth circular joins between segments")},
    {int(CurveJointMode::Sharp), "SHARP", 0, N_("Sharp"), N_("Mitered sharp joins clamped by Max Joint Scale")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem endpoint_items[] = {
    {int(CurveEndpointMode::Flat), "FLAT", 0, N_("Flat"), N_("Butt/flat curve endpoints")},
    {int(CurveEndpointMode::Round), "ROUND", 0, N_("Round"), N_("Semicircular rounded curve endpoints")},
    {0, nullptr, 0, nullptr, nullptr},
};

/* -------------------------------------------------------------------- */
/** \name Attribute Auto-Discovery & Signature Helpers
 * \{ */

static bool curve_attr_allowed_for_bundle(const StringRef name, const bke::AttrDomain domain)
{
  if (!ELEM(domain, bke::AttrDomain::Point, bke::AttrDomain::Curve)) {
    return false;
  }
  if (name.is_empty() || name.startswith(".") || bke::attribute_name_is_anonymous(name)) {
    return false;
  }
  return !ELEM(name,
               "position",
               "curve_type",
               "cyclic",
               "resolution",
               "handle_left",
               "handle_right",
               "handle_type_left",
               "handle_type_right",
               "nurbs_order",
               "nurbs_weight",
               "knots_mode",
               "normal_mode");
}

static Vector<std::string> collect_all_curve_attributes(const bke::GeometrySet *geometry)
{
  Vector<std::string> out;
  if (!geometry) {
    return out;
  }
  std::optional<bke::AttributeAccessor> attrs;
  if (geometry->has_curves()) {
    attrs = geometry->get_curves()->geometry.wrap().attributes();
  }
  else if (geometry->has_mesh()) {
    attrs = geometry->get_mesh()->attributes();
  }
  if (!attrs) {
    return out;
  }
  attrs->foreach_attribute([&](const bke::AttributeIter &iter) {
    if (!curve_attr_allowed_for_bundle(iter.name, iter.domain)) {
      return;
    }
    const std::string name(iter.name);
    if (!out.contains(name)) {
      out.append(name);
    }
  });
  return out;
}

static CurveRasterMode curve_mode_from_node(const bNode *node)
{
  if (!node) {
    return CurveRasterMode::World;
  }
  for (const bNodeSocket &s : node->inputs) {
    if (s.type == SOCK_MENU && StringRef(s.identifier) == "Mode" && s.default_value) {
      return CurveRasterMode(s.default_value_typed<bNodeSocketValueMenu>()->value);
    }
  }
  return CurveRasterMode::World;
}

static ImageCameraData build_curve_world_camera(const float3 &ray_origin,
                                                const float3 &ray_dir,
                                                const float size,
                                                const int2 res)
{
  ImageCameraData cam{};
  cam.resolution = math::max(res, int2(1));
  cam.is_ortho = true;
  float3 forward = math::normalize(ray_dir);
  if (math::length_squared(forward) < 1e-12f) {
    forward = float3(0.0f, 0.0f, -1.0f);
  }
  const float3 up_ref = (math::abs(forward.z) < 0.999f) ? float3(0.0f, 0.0f, 1.0f) :
                                                          float3(0.0f, 1.0f, 0.0f);
  const float3 right = math::normalize(math::cross(forward, up_ref));
  const float3 true_up = math::normalize(math::cross(right, forward));

  float4x4 cam_to_world = float4x4::identity();
  cam_to_world[0] = float4(right, 0.0f);
  cam_to_world[1] = float4(true_up, 0.0f);
  cam_to_world[2] = float4(-forward, 0.0f);
  cam_to_world[3] = float4(ray_origin, 1.0f);
  cam.view_matrix = math::invert(cam_to_world);

  const float half_w = math::max(size, 1e-6f) * 0.5f;
  const float aspect = float(cam.resolution.x) / float(cam.resolution.y);
  const float half_h = half_w / math::max(aspect, 1e-6f);
  const float z_half = math::max(size * 50.0f, 1000.0f);
  cam.near_clip = -z_half;
  cam.far_clip = z_half;

  float4x4 proj = float4x4::zero();
  proj[0][0] = 1.0f / half_w;
  proj[1][1] = 1.0f / half_h;
  proj[2][2] = -1.0f / z_half;
  proj[3][3] = 1.0f;
  cam.proj_matrix = proj;
  cam.view_proj_matrix = cam.proj_matrix * cam.view_matrix;
  return cam;
}

static const bke::GeometrySet *linked_geometry_from_node(const bNode &node)
{
  return lookup_upstream_geometry_for_signature(node);
}

static eNodeSocketDatatype socket_type_for_attr(const bke::AttrType dt)
{
  switch (dt) {
    case bke::AttrType::Float:
    case bke::AttrType::Int8:
    case bke::AttrType::Int32:
    case bke::AttrType::Bool:
      return SOCK_FLOAT;
    case bke::AttrType::Float2:
    case bke::AttrType::Float3:
    case bke::AttrType::Float4:
      return SOCK_VECTOR;
    default:
      return SOCK_RGBA;
  }
}

static ResultType result_type_for_attr(const std::optional<bke::AttrType> dt)
{
  if (!dt) {
    return ResultType::Color;
  }
  switch (*dt) {
    case bke::AttrType::Float:
    case bke::AttrType::Int8:
    case bke::AttrType::Int32:
    case bke::AttrType::Bool:
      return ResultType::Float;
    case bke::AttrType::Float2:
      return ResultType::Float2;
    case bke::AttrType::Float3:
      return ResultType::Float3;
    default:
      return ResultType::Color;
  }
}

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  const bNode *node = b.node_or_null();
  const CurveRasterMode mode = curve_mode_from_node(node);

  b.add_output<decl::Float>("Alpha"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Analytically antialiased curve coverage [0, 1]");

  b.add_output<decl::Vector>("UV"_ustr)
      .dimensions(2)
      .structure_type(StructureType::Dynamic)
      .description("Curve parametric UV: U = normalized arc length [0,1], V = cross-width [0,1]");

  b.add_output<decl::Bundle>("Bundle"_ustr)
      .create_signature([](const bNode &n) {
        BundleSignature sig;
        if (n.runtime && n.runtime->owner_tree) {
          if (const auto cached = lookup_node_bundle_signature(
                  n.runtime->owner_tree->id.session_uid, n.identifier))
          {
            for (const BundleAttrSigItem &item : *cached) {
              if (BundleKey::from_str(item.name)) {
                sig.add(item.name,
                        eNodeSocketDatatype(item.socket_type),
                        NodeSocketInterfaceStructureType::Dynamic);
              }
            }
            if (!cached->is_empty()) {
              return sig;
            }
          }
        }
        const bke::GeometrySet *geo = linked_geometry_from_node(n);
        const Vector<std::string> names = collect_all_curve_attributes(geo);
        std::optional<bke::AttributeAccessor> attrs;
        if (geo && geo->has_curves()) {
          attrs = geo->get_curves()->geometry.wrap().attributes();
        }
        else if (geo && geo->has_mesh()) {
          attrs = geo->get_mesh()->attributes();
        }
        for (const std::string &name : names) {
          if (!BundleKey::from_str(name)) {
            continue;
          }
          eNodeSocketDatatype stype = SOCK_RGBA;
          if (attrs) {
            if (const auto meta = attrs->lookup_meta_data(name)) {
              stype = socket_type_for_attr(meta->data_type);
            }
          }
          sig.add(name, stype, NodeSocketInterfaceStructureType::Dynamic);
        }
        return sig;
      })
      .structure_type(StructureType::Single)
      .description("Native Bundle containing all point/curve attributes on the input geometry");

  b.add_input<decl::Geometry>("Geometry"_ustr)
      .structure_type(StructureType::Single)
      .compositor_realization_mode(CompositorInputRealizationMode::None)
      .description(
          "Curves geometry (requires a 'width' point attribute; optionally configured via "
          "Rasterize Setup) to rasterize onto the image");

  b.add_input<decl::Menu>("Joints"_ustr)
      .default_value(CurveJointMode::Round)
      .static_items(joint_items)
      .structure_type(StructureType::Single)
      .description("Join style between consecutive curve segments");

  b.add_input<decl::Float>("Max Joint Scale"_ustr)
      .default_value(2.0f)
      .min(1.0f)
      .max(10.0f)
      .structure_type(StructureType::Single)
      .description("Miter length clamp for Sharp joints (multiple of half-width)");

  b.add_input<decl::Menu>("Endpoints"_ustr)
      .default_value(CurveEndpointMode::Round)
      .static_items(endpoint_items)
      .structure_type(StructureType::Single)
      .description("Cap style for open curve endpoints");
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Curve Segment Builder
 * \{ */

struct CurveSegCPU {
  float3 p0;
  float3 p1;
  float3 prev;
  float3 next;
  float w0 = 0.02f;
  float w1 = 0.02f;
  float u0 = 0.0f;
  float u1 = 1.0f;
  bool has_prev = false;
  bool has_next = false;
  bool is_start = false;
  bool is_end = false;
  float mean_eye_depth = 0.0f;
  Vector<float4> attr_start;
  Vector<float4> attr_end;
};

static float4 read_attr_value_f4(const bke::GAttributeReader &reader, const int idx)
{
  if (!reader || !reader.varray || idx < 0 || idx >= reader.varray.size()) {
    return float4(0.0f, 0.0f, 0.0f, 1.0f);
  }
  const CPPType &ty = reader.varray.type();
  if (ty.is<float>()) {
    const float v = reader.varray.get<float>(idx);
    return float4(v, v, v, 1.0f);
  }
  if (ty.is<int>()) {
    const float v = float(reader.varray.get<int>(idx));
    return float4(v, v, v, 1.0f);
  }
  if (ty.is<bool>()) {
    const float v = reader.varray.get<bool>(idx) ? 1.0f : 0.0f;
    return float4(v, v, v, 1.0f);
  }
  if (ty.is<float2>()) {
    const float2 v = reader.varray.get<float2>(idx);
    return float4(v.x, v.y, 0.0f, 1.0f);
  }
  if (ty.is<float3>()) {
    const float3 v = reader.varray.get<float3>(idx);
    return float4(v.x, v.y, v.z, 1.0f);
  }
  if (ty.is<float4>()) {
    return reader.varray.get<float4>(idx);
  }
  if (ty.is<ColorGeometry4f>()) {
    const ColorGeometry4f c = reader.varray.get<ColorGeometry4f>(idx);
    return float4(c.r, c.g, c.b, c.a);
  }
  return float4(0.0f, 0.0f, 0.0f, 1.0f);
}

static Vector<CurveSegCPU> build_curve_segments(const bke::GeometrySet &geometry,
                                                const ImageCameraData &cam,
                                                const Span<std::string> dynamic_attrs,
                                                bool &r_missing_width)
{
  r_missing_width = false;
  Vector<CurveSegCPU> segs;

  const float4 view_row2(cam.view_matrix[0][2],
                         cam.view_matrix[1][2],
                         cam.view_matrix[2][2],
                         cam.view_matrix[3][2]);
  auto eye_depth = [&](const float3 &p) {
    return -(view_row2.x * p.x + view_row2.y * p.y + view_row2.z * p.z + view_row2.w);
  };

  if (const Curves *curves_id = geometry.get_curves()) {
    const bke::CurvesGeometry &curves = curves_id->geometry.wrap();
    if (curves.points_num() == 0) {
      return segs;
    }
    const OffsetIndices<int> pts_by_curve = curves.evaluated_points_by_curve();
    const OffsetIndices<int> ctrl_by_curve = curves.points_by_curve();
    const Span<float3> eval_pos = curves.evaluated_positions();
    const VArray<bool> cyclic = curves.cyclic();
    const bke::AttributeAccessor attrs = curves.attributes();

    const bke::GAttributeReader width_reader = attrs.lookup("width");
    if (!width_reader || width_reader.domain != bke::AttrDomain::Point) {
      r_missing_width = true;
      return segs;
    }

    Vector<bke::GAttributeReader> dyn_readers;
    dyn_readers.reserve(dynamic_attrs.size());
    for (const std::string &name : dynamic_attrs) {
      dyn_readers.append(attrs.lookup(name));
    }

    auto sample_ctrl_attr = [&](const bke::GAttributeReader &rd,
                                const int curve_i,
                                const float t_norm) -> float4 {
      if (!rd || !rd.varray) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
      }
      if (rd.domain == bke::AttrDomain::Curve) {
        return read_attr_value_f4(rd, curve_i);
      }
      const IndexRange c_pts = ctrl_by_curve[curve_i];
      if (c_pts.is_empty()) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
      }
      if (c_pts.size() == 1) {
        return read_attr_value_f4(rd, c_pts[0]);
      }
      const float f = math::clamp(t_norm, 0.0f, 1.0f) * float(c_pts.size() - 1);
      const int i0 = math::clamp(int(std::floor(f)), 0, int(c_pts.size()) - 1);
      const int i1 = math::min(i0 + 1, int(c_pts.size()) - 1);
      const float frac = f - float(i0);
      return math::interpolate(
          read_attr_value_f4(rd, c_pts[i0]), read_attr_value_f4(rd, c_pts[i1]), frac);
    };

    for (const int curve_i : pts_by_curve.index_range()) {
      const IndexRange range = pts_by_curve[curve_i];
      if (range.size() < 2) {
        continue;
      }
      const bool is_cyc = cyclic[curve_i];

      /* Build raw polyline + cumulative arc lengths. */
      Vector<float3> poly;
      poly.reserve(range.size() + (is_cyc ? 1 : 0));
      for (const int idx : range) {
        poly.append(eval_pos[idx]);
      }
      if (is_cyc) {
        poly.append(eval_pos[range[0]]);
      }

      Array<float> arc(poly.size(), 0.0f);
      for (int i = 1; i < poly.size(); i++) {
        arc[i] = arc[i - 1] + math::distance(poly[i - 1], poly[i]);
      }
      const float total_len = arc.last();
      const float inv_total = (total_len > 1e-8f) ? (1.0f / total_len) : 0.0f;

      Vector<float> sampled_u(poly.size());
      for (int i = 0; i < poly.size(); i++) {
        sampled_u[i] = (inv_total > 0.0f) ?
                           (arc[i] * inv_total) :
                           (float(i) / float(math::max(1, int(poly.size()) - 1)));
      }

      const int seg_count = int(poly.size()) - 1;
      for (int s = 0; s < seg_count; s++) {
        CurveSegCPU seg;
        seg.p0 = poly[s];
        seg.p1 = poly[s + 1];
        seg.u0 = sampled_u[s];
        seg.u1 = sampled_u[s + 1];

        seg.w0 = math::max(sample_ctrl_attr(width_reader, curve_i, seg.u0).x, 0.0f);
        seg.w1 = math::max(sample_ctrl_attr(width_reader, curve_i, seg.u1).x, 0.0f);

        if (s > 0) {
          seg.has_prev = true;
          seg.prev = poly[s - 1];
        }
        else if (is_cyc && seg_count >= 2) {
          seg.has_prev = true;
          seg.prev = poly[seg_count - 1];
        }
        else {
          seg.is_start = true;
          seg.prev = seg.p0;
        }

        if (s + 1 < seg_count) {
          seg.has_next = true;
          seg.next = poly[s + 2];
        }
        else if (is_cyc && seg_count >= 2) {
          seg.has_next = true;
          seg.next = poly[1];
        }
        else {
          seg.is_end = true;
          seg.next = seg.p1;
        }

        seg.mean_eye_depth = 0.5f * (eye_depth(seg.p0) + eye_depth(seg.p1));

        seg.attr_start.reinitialize(dynamic_attrs.size());
        seg.attr_end.reinitialize(dynamic_attrs.size());
        for (const int a : dynamic_attrs.index_range()) {
          seg.attr_start[a] = sample_ctrl_attr(dyn_readers[a], curve_i, seg.u0);
          seg.attr_end[a] = sample_ctrl_attr(dyn_readers[a], curve_i, seg.u1);
        }
        segs.append(std::move(seg));
      }
    }
  }
  else if (const Mesh *mesh = geometry.get_mesh()) {
    if (mesh->verts_num == 0 || mesh->edges_num == 0) {
      return segs;
    }
    const Span<float3> pos = mesh->vert_positions();
    const Span<int2> edges = mesh->edges();
    const bke::AttributeAccessor attrs = mesh->attributes();
    const bke::GAttributeReader width_reader = attrs.lookup("width");
    if (!width_reader || width_reader.domain != bke::AttrDomain::Point) {
      r_missing_width = true;
      return segs;
    }
    Vector<bke::GAttributeReader> dyn_readers;
    for (const std::string &name : dynamic_attrs) {
      dyn_readers.append(attrs.lookup(name));
    }
    segs.reserve(edges.size());
    for (const int2 e : edges) {
      CurveSegCPU seg;
      seg.p0 = pos[e.x];
      seg.p1 = pos[e.y];
      seg.prev = seg.p0;
      seg.next = seg.p1;
      seg.w0 = math::max(read_attr_value_f4(width_reader, e.x).x, 0.0f);
      seg.w1 = math::max(read_attr_value_f4(width_reader, e.y).x, 0.0f);
      seg.u0 = 0.0f;
      seg.u1 = 1.0f;
      seg.is_start = true;
      seg.is_end = true;
      seg.mean_eye_depth = 0.5f * (eye_depth(seg.p0) + eye_depth(seg.p1));
      seg.attr_start.reinitialize(dynamic_attrs.size());
      seg.attr_end.reinitialize(dynamic_attrs.size());
      for (const int a : dynamic_attrs.index_range()) {
        seg.attr_start[a] = read_attr_value_f4(dyn_readers[a], e.x);
        seg.attr_end[a] = read_attr_value_f4(dyn_readers[a], e.y);
      }
      segs.append(std::move(seg));
    }
  }

  /* Sort far -> near by eye depth (larger eye_depth = farther) for clean AA alpha-over blending. */
  std::sort(segs.begin(), segs.end(), [](const CurveSegCPU &a, const CurveSegCPU &b) {
    return a.mean_eye_depth > b.mean_eye_depth;
  });

  return segs;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Full-GPU Rasterize Curves Operation
 * \{ */

class RasterizeCurvesOperation : public NodeOperation {
 public:
  RasterizeCurvesOperation(Context &context, const bNode &node) : NodeOperation(context, node)
  {
    InputDescriptor &geo_desc = this->get_input_descriptor("Geometry");
    geo_desc.skip_type_conversion = true;
    geo_desc.expects_single_value = true;
    geo_desc.realization_mode = InputRealizationMode::None;
  }

  Domain compute_domain() override
  {
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    const bool need_alpha = this->get_result("Alpha").should_compute();
    const bool need_uv = this->get_result("UV").should_compute();
    const bool need_bundle = this->get_result("Bundle").should_compute();

    if (!need_alpha && !need_uv && !need_bundle) {
      return;
    }

    const Domain domain = this->compute_domain();
    const int2 res = math::max(domain.data_size, int2(1));

    const bke::GeometrySet *geometry = nullptr;
    if (this->has_input("Geometry")) {
      const Result &geo_in = this->get_input("Geometry");
      if (geo_in.type() == ResultType::Geometry && geo_in.is_allocated()) {
        geometry = geo_in.get_single_value<GeometryPtr>().get();
      }
    }

    if (!geometry || geometry->is_empty() || !this->context().use_gpu() ||
        GPU_shader_create_info_get("compositor_rasterize_curves") == nullptr)
    {
      this->allocate_empty(need_alpha, need_uv, need_bundle);
      return;
    }

    gpu::Shader *shader = this->context().get_shader("compositor_rasterize_curves");
    if (!shader) {
      this->allocate_empty(need_alpha, need_uv, need_bundle);
      return;
    }

    const RasterizeSetupData setup = lookup_rasterize_setup(geometry).value_or(
        RasterizeSetupData{});

    ImageCameraData cam{};
    if (setup.space == RasterizeSpace::Camera) {
      const Scene &scene = this->context().get_scene();
      const Object *use_cam = setup.camera ? setup.camera : scene.camera;
      Depsgraph *dg = nullptr;
      if (use_cam) {
        if (Render *render = RE_GetSceneRender(&scene); render && render->pipeline_depsgraph) {
          dg = render->pipeline_depsgraph;
        }
        else if (ViewLayer *vl = BKE_view_layer_default_view(&const_cast<Scene &>(scene))) {
          dg = BKE_scene_get_depsgraph(&const_cast<Scene &>(scene), vl);
        }
      }
      cam = image_camera_from_object(use_cam, res, dg);
    }
    else if (setup.fit_mode != RasterizeFitMode::Manual) {
      float3 bmin(FLT_MAX);
      float3 bmax(-FLT_MAX);
      bool has_pts = false;
      if (geometry->has_curves()) {
        for (const float3 &p : geometry->get_curves()->geometry.wrap().positions()) {
          bmin = math::min(bmin, p);
          bmax = math::max(bmax, p);
          has_pts = true;
        }
      }
      else if (geometry->has_mesh()) {
        for (const float3 &p : geometry->get_mesh()->vert_positions()) {
          bmin = math::min(bmin, p);
          bmax = math::max(bmax, p);
          has_pts = true;
        }
      }
      if (has_pts) {
        const int fit_idx = (setup.fit_mode == RasterizeFitMode::Stretch) ? 1 : 0;
        cam = image_camera_ortho_bounds(
            bmin, bmax, setup.ray_direction, float3(0.0f, 0.0f, 1.0f), res, 1.05f, fit_idx);
      }
      else {
        cam = build_curve_world_camera(setup.ray_origin, setup.ray_direction, setup.size, res);
      }
    }
    else {
      cam = build_curve_world_camera(setup.ray_origin, setup.ray_direction, setup.size, res);
    }

    const int joint_mode = this->get_input("Joints").get_single_value_default<MenuValue>().value;
    const float max_joint_scale = math::clamp(
        this->get_input("Max Joint Scale").get_single_value_default<float>(), 1.0f, 10.0f);
    const int endpoint_mode =
        this->get_input("Endpoints").get_single_value_default<MenuValue>().value;

    const Vector<std::string> dynamic_attrs = collect_all_curve_attributes(geometry);

    /* Record runtime Bundle signature so Separate Bundle Sync immediately sees all point & curve
     * attributes even when Rasterize Setup / Reroute / Object mode sits upstream. */
    if (this->node().runtime && this->node().runtime->owner_tree) {
      std::optional<bke::AttributeAccessor> sig_attrs;
      if (geometry->has_curves()) {
        sig_attrs = geometry->get_curves()->geometry.wrap().attributes();
      }
      else if (geometry->has_mesh()) {
        sig_attrs = geometry->get_mesh()->attributes();
      }
      Vector<BundleAttrSigItem> sig_items;
      sig_items.reserve(dynamic_attrs.size());
      for (const std::string &name : dynamic_attrs) {
        eNodeSocketDatatype stype = SOCK_RGBA;
        if (sig_attrs) {
          if (const auto meta = sig_attrs->lookup_meta_data(name)) {
            stype = socket_type_for_attr(meta->data_type);
          }
        }
        sig_items.append(BundleAttrSigItem{name, int(stype)});
      }
      store_node_bundle_signature(
          this->node().runtime->owner_tree->id.session_uid, this->node().identifier, sig_items);
    }

    bool missing_width = false;
    const Vector<CurveSegCPU> segs = build_curve_segments(
        *geometry, cam, dynamic_attrs, missing_width);
    if (missing_width) {
      this->add_warning(nodes::NodeWarningType::Error,
                        TIP_("Curve geometry is missing required 'width' point attribute"));
      this->allocate_empty(need_alpha, need_uv, need_bundle);
      return;
    }
    if (segs.is_empty()) {
      this->allocate_empty(need_alpha, need_uv, need_bundle);
      return;
    }

    /* Upload curve segment SSBO (5 float4 per segment). */
    const int n_segs = int(segs.size());
    Array<float4> seg_data(n_segs * 5);
    for (int i = 0; i < n_segs; i++) {
      const CurveSegCPU &s = segs[i];
      seg_data[i * 5 + 0] = float4(s.p0.x, s.p0.y, s.p0.z, s.w0);
      seg_data[i * 5 + 1] = float4(s.p1.x, s.p1.y, s.p1.z, s.w1);
      seg_data[i * 5 + 2] = float4(s.prev.x, s.prev.y, s.prev.z, s.u0);
      seg_data[i * 5 + 3] = float4(s.next.x, s.next.y, s.next.z, s.u1);
      seg_data[i * 5 + 4] = float4(s.has_prev ? 1.0f : 0.0f,
                                   s.has_next ? 1.0f : 0.0f,
                                   s.is_start ? 1.0f : 0.0f,
                                   s.is_end ? 1.0f : 0.0f);
    }
    gpu::StorageBuf *seg_ssbo = GPU_storagebuf_create_ex(
        size_t(seg_data.size()) * sizeof(float4),
        seg_data.data(),
        GPU_USAGE_STATIC,
        "rasterize_curves_segs");

    Array<float4> attr_data(n_segs * 8, float4(0.0f));
    gpu::StorageBuf *attr_ssbo = GPU_storagebuf_create_ex(
        size_t(attr_data.size()) * sizeof(float4),
        nullptr,
        GPU_USAGE_DYNAMIC,
        "rasterize_curves_attrs");

    /* Allocate MRT targets (Alpha, UV + dynamic attrs). Unused MRT slots use NONE. */
    Result alpha_mrt = this->context().create_result(ResultType::Color);
    Result uv_mrt = this->context().create_result(ResultType::Color);
    alpha_mrt.allocate_texture(domain, true, ResultStorageType::GPUImage);
    uv_mrt.allocate_texture(domain, true, ResultStorageType::GPUImage);

    Vector<Result> dyn_mrts;
    if (need_bundle) {
      dyn_mrts.reserve(dynamic_attrs.size());
      for (const int i : dynamic_attrs.index_range()) {
        UNUSED_VARS(i);
        Result r = this->context().create_result(ResultType::Color);
        r.allocate_texture(domain, true, ResultStorageType::GPUImage);
        dyn_mrts.append(std::move(r));
      }
    }

    gpu::Batch *quad_batch = GPU_batch_create_procedural(GPU_PRIM_TRIS, 6);
    const GPUDepthTest prev_depth = GPU_depth_test_get();
    const GPUFaceCullTest prev_cull = GPU_face_culling_get();
    const GPUBlend prev_blend = GPU_blend_get();

    const int num_passes = need_bundle ? math::max(1, (int(dynamic_attrs.size()) + 3) / 4) : 1;
    const float4 view_row2(cam.view_matrix[0][2],
                           cam.view_matrix[1][2],
                           cam.view_matrix[2][2],
                           cam.view_matrix[3][2]);
    const float proj_scale_y = math::abs(cam.proj_matrix[1][1]);
    const float4 params(float(res.x), float(res.y), max_joint_scale, proj_scale_y);

    for (int pass = 0; pass < num_passes; pass++) {
      const int base_attr = pass * 4;
      gpu::Texture *att_tex[4] = {nullptr, nullptr, nullptr, nullptr};
      if (need_bundle) {
        for (int slot = 0; slot < 4; slot++) {
          const int ai = base_attr + slot;
          if (ai < dyn_mrts.size()) {
            att_tex[slot] = dyn_mrts[ai].gpu_texture();
          }
        }
        for (int i = 0; i < n_segs; i++) {
          const CurveSegCPU &s = segs[i];
          for (int slot = 0; slot < 4; slot++) {
            const int ai = base_attr + slot;
            if (ai < dynamic_attrs.size()) {
              attr_data[i * 8 + slot * 2 + 0] = s.attr_start[ai];
              attr_data[i * 8 + slot * 2 + 1] = s.attr_end[ai];
            }
            else {
              attr_data[i * 8 + slot * 2 + 0] = float4(0.0f);
              attr_data[i * 8 + slot * 2 + 1] = float4(0.0f);
            }
          }
        }
      }
      GPU_storagebuf_update(attr_ssbo, attr_data.data());

      auto color_att = [](gpu::Texture *tex) {
        return tex ? GPU_ATTACHMENT_TEXTURE(tex) : GPU_ATTACHMENT_NONE;
      };
      gpu::FrameBuffer *fb = nullptr;
      GPU_framebuffer_ensure_config(
          &fb,
          {
              GPU_ATTACHMENT_NONE,
              color_att(pass == 0 ? alpha_mrt.gpu_texture() : nullptr),
              color_att(pass == 0 ? uv_mrt.gpu_texture() : nullptr),
              GPU_ATTACHMENT_NONE,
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

      GPU_shader_bind(shader);
      GPU_batch_set_shader(quad_batch, shader);
      GPU_storagebuf_bind(seg_ssbo, 0);
      GPU_storagebuf_bind(attr_ssbo, 1);

      GPU_shader_uniform_mat4(shader, "u_view_proj", cam.view_proj_matrix.ptr());
      GPU_shader_uniform_4fv(shader, "u_view_row2", &view_row2.x);
      GPU_shader_uniform_4fv(shader, "u_params", &params.x);
      const int4 modes(joint_mode, endpoint_mode, cam.is_ortho ? 1 : 0, pass);
      GPU_shader_uniform_int_ex(
          shader, GPU_shader_get_uniform(shader, "u_modes"), 4, 1, &modes.x);

      GPU_batch_draw_advanced(quad_batch, 0, 6, 0, n_segs);

      GPU_shader_unbind();
      GPU_storagebuf_unbind(seg_ssbo);
      GPU_storagebuf_unbind(attr_ssbo);
      GPU_framebuffer_restore();
      GPU_framebuffer_free(fb);
    }

    GPU_depth_test(prev_depth);
    GPU_face_culling(prev_cull);
    GPU_blend(prev_blend);
    GPU_batch_discard(quad_batch);
    GPU_storagebuf_free(seg_ssbo);
    GPU_storagebuf_free(attr_ssbo);

    GPU_memory_barrier(GPUBarrier(GPU_BARRIER_FRAMEBUFFER | GPU_BARRIER_TEXTURE_FETCH |
                                  GPU_BARRIER_SHADER_IMAGE_ACCESS));

    /* Extract typed GPU results via compute shaders (zero CPU readback). */
    BundlePtr bundle = need_bundle ? Bundle::create() : BundlePtr();
    auto add_bundle = [&](const StringRef key_str, Result &val) {
      if (bundle && val.is_allocated()) {
        if (const std::optional<BundleKey> key = BundleKey::from_str(key_str)) {
          bundle.ensure_mutable_inplace().add(
              *key, BundleItem::new_bundle_item_value(this->context(), val));
        }
      }
    };

    if (need_alpha) {
      Result alpha_f = this->context().create_result(ResultType::Float);
      this->extract_gpu(alpha_mrt, alpha_f, "compositor_point_stamp_extract_alpha");
      this->get_result("Alpha").share_data(alpha_f);
      alpha_f.release();
    }
    alpha_mrt.release();

    if (need_uv) {
      Result uv_f2 = this->context().create_result(ResultType::Float2);
      this->extract_gpu(uv_mrt, uv_f2, "compositor_point_stamp_extract_float2");
      this->get_result("UV").share_data(uv_f2);
      uv_f2.release();
    }
    uv_mrt.release();

    if (need_bundle) {
      const bke::CurvesGeometry *curves =
          geometry->has_curves() ? &geometry->get_curves()->geometry.wrap() : nullptr;
      for (const int i : dynamic_attrs.index_range()) {
        std::optional<bke::AttrType> dt;
        if (curves) {
          if (const auto meta = curves->attributes().lookup_meta_data(dynamic_attrs[i])) {
            dt = meta->data_type;
          }
        }
        const ResultType rtype = result_type_for_attr(dt);
        Result val = this->context().create_result(rtype);
        if (rtype == ResultType::Float) {
          this->extract_gpu(dyn_mrts[i], val, "compositor_point_stamp_extract_float");
        }
        else if (rtype == ResultType::Float2) {
          this->extract_gpu(dyn_mrts[i], val, "compositor_point_stamp_extract_float2");
        }
        else if (rtype == ResultType::Float3) {
          this->extract_gpu(dyn_mrts[i], val, "compositor_point_stamp_extract_float3");
        }
        else {
          val.share_data(dyn_mrts[i]);
        }
        dyn_mrts[i].release();
        add_bundle(dynamic_attrs[i], val);
        val.release();
      }
      Result &bundle_out = this->get_result("Bundle");
      bundle_out.allocate_single_value();
      bundle_out.set_single_value(std::move(bundle));
    }

    this->allocate_default_remaining_outputs();
  }

 private:
  void extract_gpu(const Result &src_rgba, Result &dst, const char *shader_name)
  {
    gpu::Shader *shader = this->context().get_shader(shader_name, dst.precision());
    if (!shader) {
      dst.allocate_invalid();
      return;
    }
    GPU_shader_bind(shader);
    src_rgba.bind_as_texture(shader, "input_tx");
    dst.allocate_texture(src_rgba.domain());
    dst.bind_as_image(shader, "output_img");
    compute_dispatch_threads_at_least(shader, src_rgba.domain().data_size);
    src_rgba.unbind_as_texture();
    dst.unbind_as_image();
    GPU_shader_unbind();
    GPU_memory_barrier(GPUBarrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH));
  }

  void allocate_empty(const bool need_alpha, const bool need_uv, const bool need_bundle)
  {
    if (need_alpha) {
      Result &r = this->get_result("Alpha");
      r.allocate_single_value();
      r.set_single_value(0.0f);
    }
    if (need_uv) {
      Result &r = this->get_result("UV");
      r.allocate_single_value();
      r.set_single_value(float2(0.0f));
    }
    if (need_bundle) {
      BundlePtr bundle = Bundle::create();
      Result &out = this->get_result("Bundle");
      out.allocate_single_value();
      out.set_single_value(std::move(bundle));
    }
    this->allocate_default_remaining_outputs();
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new RasterizeCurvesOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeRasterizeCurves"_ustr);
  ntype.ui_name = "Rasterize Curves";
  ntype.ui_description =
      "Full-GPU antialiased ribbon curve rasterizer with Round/Sharp joints, Flat/Round "
      "endpoints, optional Camera, resampling, and dynamic attribute Bundle output";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_rasterize_curves_cc
