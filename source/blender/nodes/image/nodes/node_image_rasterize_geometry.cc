/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Image Process: Rasterize Geometry
 * Outputs Position (Vector), Normal (Vector), Alpha (Float), and Attributes (Bundle).
 * Primary path: GPU hardware triangle rasterization (VBO + depth + MRT).
 * CPU path is fallback only when GPU is unavailable. */

#include <cctype>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>

#include "BLI_color.hh"
#include "BLI_hash.hh"
#include "BLI_listbase.hh"
#include "BLI_map.hh"
#include "BLI_set.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_string.hh"
#include "BLI_string_ref.hh"
#include "BLI_string_utf8.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"
#include "DNA_modifier_types.h"
#include "DNA_node_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"
#include "DNA_screen_types.h"
#include "DNA_space_types.h"

#include "MEM_guardedalloc.h"

#include "BKE_anonymous_attribute_id.hh"
#include "BKE_attribute.hh"
#include "BKE_attribute_legacy_convert.hh"
#include "BKE_context.hh"
#include "BKE_global.hh"
#include "BKE_layer.hh"
#include "BKE_main.hh"
#include "BKE_mesh.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_tree_update.hh"
#include "BKE_object.hh"
#include "BKE_scene.hh"

#include "BLT_translation.hh"

#include "COM_algorithm_extract_alpha.hh"
#include "COM_bundle_item.hh"
#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_query.hh"

#include "GPU_batch.hh"
#include "GPU_context.hh"
#include "GPU_framebuffer.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"
#include "GPU_texture.hh"
#include "GPU_vertex_buffer.hh"
#include "GPU_vertex_format.hh"

#include "ED_screen.hh"
#include "ED_undo.hh"

#include "RE_pipeline.h"
#include "render_types.h"

#include "NOD_geometry_nodes_bundle_signature.hh"
#include "NOD_geometry_nodes_bundle.hh"
#include "NOD_image.hh"
#include "NOD_image_geometry_cache.hh"
#include "NOD_image_points.hh"
#include "NOD_menu_value.hh"
#include "NOD_socket_declarations.hh"
#include "NOD_socket_declarations_geometry.hh"

#include "RNA_access.hh"
#include "RNA_builder.hh"
#include "RNA_define.hh"

#include "UI_interface.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_rasterize_geometry_cc {

using namespace blender::compositor;
using namespace blender::nodes::image_points;
using namespace blender::nodes::image_geometry_cache;

enum class RasterizeMode : int { World = 0, UV = 1, Camera = 2 };
enum class UpAxis : int { ZUp = 0, YUp = 1 };
enum class FitMode : int { Manual = 0, FitUniform = 1, Stretch = 2, FitX = 3, FitY = 4 };
enum class FaceCullMode : int { None = 0, Back = 1, Front = 2 };
enum class DepthMode : int { Closest = 0, Farthest = 1 };

static const EnumPropertyItem mode_items[] = {
    {int(RasterizeMode::World),
     "WORLD",
     0,
     N_("World Space"),
     N_("Orthographic projection along a world-space ray or auto-fitted bounds")},
    {int(RasterizeMode::UV),
     "UV",
     0,
     N_("UV Space"),
     N_("Unwrap the mesh onto the image using a UV map")},
    {int(RasterizeMode::Camera),
     "CAMERA",
     0,
     N_("Camera Space"),
     N_("Project using a Blender Camera object (perspective or orthographic)")},
};

static const EnumPropertyItem up_axis_items[] = {
    {int(UpAxis::ZUp), "Z_UP", 0, N_("Z-Up"), N_("Blender standard Z-up orientation")},
    {int(UpAxis::YUp), "Y_UP", 0, N_("Y-Up"), N_("Y-up orientation (e.g. imported glTF/USD assets)")},
};

static const EnumPropertyItem fit_mode_items[] = {
    {int(FitMode::Manual),
     "MANUAL",
     0,
     N_("Manual"),
     N_("Use Ray Origin, Ray Direction, and Size")},
    {int(FitMode::FitUniform),
     "FIT_UNIFORM",
     0,
     N_("Fit Uniform"),
     N_("Auto-fit mesh bounds along Ray Direction preserving aspect ratio")},
    {int(FitMode::Stretch),
     "STRETCH",
     0,
     N_("Stretch"),
     N_("Auto-fit mesh bounds along Ray Direction stretching to fill canvas")},
};

static const EnumPropertyItem face_cull_items[] = {
    {int(FaceCullMode::None), "NONE", 0, N_("None"), N_("Render both front and back faces")},
    {int(FaceCullMode::Back), "BACK", 0, N_("Back"), N_("Cull back-facing triangles")},
    {int(FaceCullMode::Front), "FRONT", 0, N_("Front"), N_("Cull front-facing triangles")},
};

static const EnumPropertyItem depth_mode_items[] = {
    {int(DepthMode::Closest), "CLOSEST", 0, N_("Closest"), N_("Keep surfaces closest to the viewer")},
    {int(DepthMode::Farthest), "FARTHEST", 0, N_("Farthest"), N_("Keep surfaces farthest from the viewer")},
};

/* -------------------------------------------------------------------- */
/*  Attribute-name helpers                                              */
/* -------------------------------------------------------------------- */

static Vector<std::string> parse_attribute_list(const StringRef text)
{
  Vector<std::string> names;
  std::string cur;
  auto flush = [&]() {
    size_t s = 0, e = cur.size();
    while (s < e && std::isspace(uchar(cur[s]))) { s++; }
    while (e > s && std::isspace(uchar(cur[e - 1]))) { e--; }
    if (e > s) {
      const std::string n = cur.substr(s, e - s);
      if (!ELEM(StringRef(n), "p", "n", "a", "Type", "Bundle",
                "position", "normal", "alpha"))
      { names.append(n); }
    }
    cur.clear();
  };
  for (char c : text) {
    if (c == ',' || std::isspace(uchar(c))) { flush(); }
    else { cur.push_back(c); }
  }
  flush();
  return names;
}

static std::string attributes_string_from_node(const bNode &node)
{
  for (const bNodeSocket *s : node.input_sockets()) {
    if (!s || !s->is_available() || StringRef(s->name) != "Attributes") { continue; }
    if (s->type == SOCK_STRING) {
      return s->default_value_typed<bNodeSocketValueString>()->value;
    }
    return {};
  }
  return {};
}

static const Object *object_from_node(const bNode &node)
{
  for (const bNodeSocket &s : node.inputs) {
    if (s.type == SOCK_OBJECT && StringRef(s.identifier) == "Object" && s.default_value) {
      if (const Object *ob = s.default_value_typed<bNodeSocketValueObject>()->value) {
        return ob;
      }
    }
  }
  /* Pre-first-eval discovery: if linked to Import Geometry in Object mode, inspect its Object. */
  if (node.runtime && node.runtime->owner_tree && node.runtime->owner_tree->runtime) {
    node.runtime->owner_tree->ensure_topology_cache();
    for (const bNodeSocket *s : node.input_sockets()) {
      if (!s || s->type != SOCK_GEOMETRY || !s->is_available()) {
        continue;
      }
      for (const bNodeLink *link : s->directly_linked_links()) {
        if (!link || !link->is_used() || !link->fromnode) {
          continue;
        }
        const bNode &from = *link->fromnode;
        if (!from.is_type("ImageNodeImportGeo"_ustr)) {
          continue;
        }
        for (const bNodeSocket &fs : from.inputs) {
          if (fs.type == SOCK_OBJECT && StringRef(fs.identifier) == "Object" && fs.default_value) {
            if (const Object *ob = fs.default_value_typed<bNodeSocketValueObject>()->value) {
              return ob;
            }
          }
        }
      }
    }
  }
  return nullptr;
}

static bool geometry_input_is_linked(const bNode &node)
{
  /* File-load / declare can run before topology cache wires owner_tree. */
  if (!node.runtime || !node.runtime->owner_tree || !node.runtime->owner_tree->runtime) {
    return false;
  }
  node.runtime->owner_tree->ensure_topology_cache();
  for (const bNodeSocket *s : node.input_sockets()) {
    if (!s || !s->is_available() || s->type != SOCK_GEOMETRY) {
      continue;
    }
    for (const bNodeLink *link : s->directly_linked_links()) {
      if (link && link->is_used() && !link->is_muted()) {
        return true;
      }
    }
  }
  return false;
}

/** Last cooked Import Geo / Import Points geometry linked into Rasterize Geometry. */
static const bke::GeometrySet *imported_geometry_from_node(const bNode &node)
{
  return lookup_upstream_geometry_for_signature(node);
}

/* -------------------------------------------------------------------- */
/*  Attribute‑type mapping (Float / Vector / Color)                     */
/* -------------------------------------------------------------------- */

static eNodeSocketDatatype socket_type_for_attrtype(const bke::AttrType type)
{
  switch (type) {
    case bke::AttrType::Float:
    case bke::AttrType::Int8:
    case bke::AttrType::Int32:
    case bke::AttrType::Bool:   return SOCK_FLOAT;
    case bke::AttrType::Float2:
    case bke::AttrType::Float3:  return SOCK_VECTOR;
    default:                     return SOCK_RGBA; /* Color, Float4, Quat, Matrix */
  }
}

static std::optional<bke::AttrType> attrtype_from_mesh(const Mesh *mesh, const StringRef name)
{
  if (!mesh) {
    return std::nullopt;
  }
  const auto meta = mesh->attributes().lookup_meta_data(name);
  return meta ? std::optional(meta->data_type) : std::nullopt;
}

static std::optional<bke::AttrType> attrtype_from_object(const Object *obj,
                                                          const StringRef name,
                                                          Depsgraph *dg = nullptr)
{
  if (!obj || obj->type != OB_MESH) { return std::nullopt; }
  auto find = [&](const Mesh *m) -> std::optional<bke::AttrType> {
    if (!m) { return std::nullopt; }
    const auto meta = m->attributes().lookup_meta_data(name);
    return meta ? std::optional(meta->data_type) : std::nullopt;
  };
  /* Use evaluated mesh from depsgraph when available (necessary for GN attributes). */
  if (dg) {
    if (const Object *o_eval = DEG_get_evaluated(dg, const_cast<Object *>(obj))) {
      if (const Mesh *m = BKE_object_get_evaluated_mesh_no_subsurf_unchecked(o_eval)) {
        if (auto t = find(m)) { return t; }
      }
      if (o_eval->runtime->geometry_set_eval) {
        if (const Mesh *m = o_eval->runtime->geometry_set_eval->get_mesh()) {
          if (auto t = find(m)) { return t; }
        }
      }
    }
  }
  if (obj->runtime->geometry_set_eval) {
    if (const Mesh *m = obj->runtime->geometry_set_eval->get_mesh()) {
      if (auto t = find(m)) { return t; }
    }
  }
  if (const Mesh *m = BKE_object_get_evaluated_mesh_no_subsurf_unchecked(obj)) {
    if (auto t = find(m)) { return t; }
  }
  return find(BKE_object_get_original_mesh(const_cast<Object *>(obj)));
}

/* -------------------------------------------------------------------- */
/*  Per‑triangle attribute sampling                                     */
/* -------------------------------------------------------------------- */

static float4 col_from(float v)      { return float4(v, v, v, 1.0f); }
static float4 col_from(const float3 &v) { return float4(v.x, v.y, v.z, 1.0f); }

/** Cached mesh attribute reader — lookup once per cook, not once per triangle. */
struct AttrSampleSrc {
  std::string name;
  bke::GAttributeReader reader;
  bke::AttrDomain domain = bke::AttrDomain::Point;
  const CPPType *type = nullptr;
  bool valid = false;
};

static Vector<AttrSampleSrc> build_attr_sample_srcs(const Mesh &mesh,
                                                    const Span<std::string> attr_names)
{
  Vector<AttrSampleSrc> srcs;
  srcs.reserve(attr_names.size());
  const bke::AttributeAccessor attrs = mesh.attributes();
  for (const std::string &name : attr_names) {
    AttrSampleSrc src;
    src.name = name;
    src.reader = attrs.lookup(name);
    if (src.reader) {
      src.domain = src.reader.domain;
      src.type = &src.reader.varray.type();
      src.valid = true;
    }
    srcs.append(std::move(src));
  }
  return srcs;
}

static void sample_attribute_on_tri_cached(const AttrSampleSrc &src,
                                           const Mesh &mesh,
                                           const int3 tri,
                                           const int face_i,
                                           float4 out_vals[3])
{
  out_vals[0] = out_vals[1] = out_vals[2] = float4(0);
  if (!src.valid || src.type == nullptr) {
    return;
  }
  const CPPType &ty = *src.type;
  const Span<int> cv = mesh.corner_verts();
  const GVArray &varray = src.reader.varray;

  auto read = [&](int idx, float4 &o) {
    if (ty.is<float>()) {
      o = col_from(varray.get<float>(idx));
    }
    else if (ty.is<int>()) {
      o = col_from(float(varray.get<int>(idx)));
    }
    else if (ty.is<bool>()) {
      o = col_from(varray.get<bool>(idx) ? 1.0f : 0.0f);
    }
    else if (ty.is<float2>()) {
      const float2 v = varray.get<float2>(idx);
      o = float4(v.x, v.y, 0, 1);
    }
    else if (ty.is<float3>()) {
      o = col_from(varray.get<float3>(idx));
    }
    else if (ty.is<float4>()) {
      o = varray.get<float4>(idx);
    }
    else if (ty.is<ColorGeometry4f>()) {
      const ColorGeometry4f c = varray.get<ColorGeometry4f>(idx);
      o = float4(c.r, c.g, c.b, c.a);
    }
    else if (ty.is<ColorGeometry4b>()) {
      const ColorGeometry4b c = varray.get<ColorGeometry4b>(idx);
      o = float4(c.r / 255.f, c.g / 255.f, c.b / 255.f, c.a / 255.f);
    }
    else if (ty.is<int8_t>()) {
      o = col_from(float(varray.get<int8_t>(idx)));
    }
    else if (ty.is<math::Quaternion>()) {
      const math::Quaternion q = varray.get<math::Quaternion>(idx);
      o = float4(q.x, q.y, q.z, q.w);
    }
  };

  switch (src.domain) {
    case bke::AttrDomain::Point:
      for (const int i : {0, 1, 2}) {
        read(cv[tri[i]], out_vals[i]);
      }
      break;
    case bke::AttrDomain::Corner:
      for (const int i : {0, 1, 2}) {
        read(tri[i], out_vals[i]);
      }
      break;
    case bke::AttrDomain::Face:
      if (face_i >= 0) {
        float4 c;
        read(face_i, c);
        out_vals[0] = out_vals[1] = out_vals[2] = c;
      }
      break;
    default:
      break;
  }
}

static void sample_attribute_on_tri(const Mesh &mesh,
                                    const StringRef name,
                                    const int3 tri,
                                    const int face_i,
                                    float4 out_vals[3])
{
  AttrSampleSrc src;
  src.name = name;
  src.reader = mesh.attributes().lookup(name);
  if (src.reader) {
    src.domain = src.reader.domain;
    src.type = &src.reader.varray.type();
    src.valid = true;
  }
  sample_attribute_on_tri_cached(src, mesh, tri, face_i, out_vals);
}

/* -------------------------------------------------------------------- */
/*  Raster buffers                                                      */
/* -------------------------------------------------------------------- */

struct RasterBuffers {
  int2 size = int2(1);
  Array<float>  depth;
  Array<float3> position;
  Array<float3> normal;
  Array<float>  alpha;
  Vector<std::string> attr_names;
  Vector<Array<float4>> attrs;

  void allocate(const int2 res, const Span<std::string> names) {
    size = math::max(res, int2(1));
    int64_t n = int64_t(size.x) * int64_t(size.y);
    depth.reinitialize(n);       depth.fill(std::numeric_limits<float>::infinity());
    position.reinitialize(n);    position.fill(float3(0));
    normal.reinitialize(n);      normal.fill(float3(0));
    alpha.reinitialize(n);       alpha.fill(0);
    attr_names.clear(); attr_names.extend(names);
    attrs.reinitialize(names.size());
    for (auto &a : attrs) { a.reinitialize(n); a.fill(float4(0)); }
  }

  int64_t idx(int x, int y) const { return int64_t(y) * int64_t(size.x) + int64_t(x); }

  bool additive = false;

  void write(int x, int y, float z, const float3 &pos, const float3 &nor,
             const Span<float4> av)
  {
    if (x < 0 || y < 0 || x >= size.x || y >= size.y) { return; }
    const int64_t i = idx(x, y);
    if (additive) {
      if (z < 0.0f) { return; }
      position[i] += pos;
      normal[i] += math::normalize(nor);
      alpha[i] += 1.0f;
      for (int a = 0; a < av.size(); a++) { attrs[a][i] += av[a]; }
      return;
    }
    if (z < 0.0f || !(z < depth[i])) { return; }
    depth[i] = z;
    position[i] = pos;
    normal[i] = math::normalize(nor);
    alpha[i] = 1.0f;
    for (int a = 0; a < av.size(); a++) { attrs[a][i] = av[a]; }
  }
};

/* -------------------------------------------------------------------- */
/*  Projection helpers                                                  */
/* -------------------------------------------------------------------- */

static void ortho_basis(const float3 n, float3 &r_t, float3 &r_b)
{
  const float3 z = math::normalize(n);
  float3 y(0, 0, 1);
  y = y - math::dot(y, z) * z;
  if (math::length_squared(y) < 1e-12f) { y = float3(0, 1, 0); y -= math::dot(y, z) * z; }
  y = math::normalize(y);
  r_t = math::cross(z, y);
  r_b = y;
}

static bool bary_2d(const float2 p, const float2 a, const float2 b, const float2 c, float3 &r_w)
{
  const float2 v0 = b - a, v1 = c - a, v2 = p - a;
  const float den = v0.x * v1.y - v1.x * v0.y;
  if (math::abs(den) < 1e-12f) { return false; }
  const float inv = 1.0f / den;
  const float w1 = (v2.x * v1.y - v1.x * v2.y) * inv;
  const float w2 = (v0.x * v2.y - v2.x * v0.y) * inv;
  const float w0 = 1.0f - w1 - w2;
  if (w0 < -1e-5f || w1 < -1e-5f || w2 < -1e-5f) { return false; }
  r_w = float3(w0, w1, w2);
  return true;
}

static void raster_tri(RasterBuffers &buf,
                       const float2 p0, const float2 p1, const float2 p2,
                       const float3 pos0, const float3 pos1, const float3 pos2,
                       const float3 n0, const float3 n1, const float3 n2,
                       float z0, float z1, float z2,
                       const Span<float4> a0, const Span<float4> a1, const Span<float4> a2)
{
  const int ac = a0.size();
  float2 lo = math::min(math::min(p0, p1), p2);
  float2 hi = math::max(math::max(p0, p1), p2);
  int2 b0 = math::clamp(int2(lo), int2(0), buf.size - 1);
  int2 b1 = math::clamp(int2(math::ceil(hi)), int2(0), buf.size - 1);

  Array<float4> attrs(ac);
  for (int y = b0.y; y <= b1.y; y++) {
    for (int x = b0.x; x <= b1.x; x++) {
      float3 w;
      if (!bary_2d(float2(x + 0.5f, y + 0.5f), p0, p1, p2, w)) { continue; }
      float3 pos = pos0 * w.x + pos1 * w.y + pos2 * w.z;
      float3 nor = n0 * w.x + n1 * w.y + n2 * w.z;
      if (math::length_squared(nor) < 1e-12f) { nor = float3(0, 0, 1); }
      float z = z0 * w.x + z1 * w.y + z2 * w.z;
      for (int a = 0; a < ac; a++) {
        attrs[a] = float4(a0[a].x * w.x + a1[a].x * w.y + a2[a].x * w.z,
                          a0[a].y * w.x + a1[a].y * w.y + a2[a].y * w.z,
                          a0[a].z * w.x + a1[a].z * w.y + a2[a].z * w.z,
                          a0[a].w * w.x + a1[a].w * w.y + a2[a].w * w.z);
      }
      buf.write(x, y, z, pos, nor, attrs);
    }
  }
}

/* -------------------------------------------------------------------- */
/*  Evaluated‑mesh helper                                               */
/* -------------------------------------------------------------------- */

static std::pair<const Mesh *, const Object *>
get_eval_mesh(const Object *obj, Depsgraph *dg)
{
  if (!obj || obj->type != OB_MESH) { return {nullptr, obj}; }
  const Object *o_eval = obj;
  if (dg) { o_eval = DEG_get_evaluated(dg, const_cast<Object *>(obj)); }
  if (!o_eval) { o_eval = obj; }
  if (o_eval->runtime->geometry_set_eval) {
    if (const Mesh *m = o_eval->runtime->geometry_set_eval->get_mesh()) { return {m, o_eval}; }
  }
  if (const Mesh *m = BKE_object_get_evaluated_mesh_no_subsurf_unchecked(o_eval)) {
    return {m, o_eval};
  }
  if (Mesh *m = BKE_object_get_evaluated_mesh(o_eval)) { return {m, o_eval}; }
  return {BKE_object_get_original_mesh(const_cast<Object *>(obj)), obj};
}

/**
 * Mesh used for UV / Attributes dropdowns: prefer evaluated (GN attributes),
 * fall back to original mesh when depsgraph is unavailable.
 */
static const Mesh *mesh_for_ui(const bContext *C, const Object *object)
{
  if (!object || object->type != OB_MESH) {
    return nullptr;
  }
  if (C) {
    if (Depsgraph *dg = CTX_data_depsgraph_pointer(C)) {
      auto [mesh, /*o_eval*/ _] = get_eval_mesh(object, dg);
      if (mesh) {
        return mesh;
      }
    }
  }
  if (object->runtime->geometry_set_eval) {
    if (const Mesh *m = object->runtime->geometry_set_eval->get_mesh()) {
      return m;
    }
  }
  return BKE_object_get_original_mesh(const_cast<Object *>(object));
}

/** True for Face Corner vector-like attributes usable as UV / 2D coords. */
static bool is_corner_vector_attr(const bke::AttrType type, const bke::AttrDomain domain)
{
  if (domain != bke::AttrDomain::Corner) {
    return false;
  }
  return ELEM(type,
              bke::AttrType::Float2,
              bke::AttrType::Float3,
              bke::AttrType::Int16_2D,
              bke::AttrType::Int32_2D);
}

/** Max user attributes rasterized per GPU hardware MRT pass (matches shader). */
static constexpr int RASTER_GPU_ATTR_SLOTS = 4;

/* -------------------------------------------------------------------- */
/*  Main rasterize (CPU fallback)                                       */
/* -------------------------------------------------------------------- */

static void rasterize_geometry(const Mesh *mesh,
                               const float4x4 &object_to_world,
                               RasterizeMode mode, float3 plane_pos, float3 plane_dir,
                               float plane_size, const StringRef uv_map,
                               int2 resolution, const Span<std::string> attr_names,
                               RasterBuffers &buf)
{
  buf.allocate(resolution, attr_names);
  if (!mesh || mesh->verts_num == 0 || mesh->faces_num == 0) { return; }

  const float4x4 o2w = object_to_world;
  bool inv_ok; const float3x3 nm = math::transpose(math::invert(float3x3(o2w), inv_ok));
  UNUSED_VARS(inv_ok);

  const Span<float3> lpos = mesh->vert_positions();
  const Span<float3> cnorm = mesh->corner_normals();
  const Span<int> cv = mesh->corner_verts();
  const Span<int3> tris = mesh->corner_tris();
  const Span<int> tfaces = mesh->corner_tri_faces();

  Array<float3> wpos(mesh->verts_num);
  threading::parallel_for(IndexRange(mesh->verts_num), 1024, [&](IndexRange r) {
    for (int i : r) { wpos[i] = math::transform_point(o2w, lpos[i]); }
  });

  /* UV mode: Face Corner vector attribute (traditional UV Map = Float2 corner, or GN
   * Store Named Attribute as Float2/Float3 on Face Corner). */
  Array<float2> uv_storage;
  VArraySpan<float2> uvs;
  bool have_uv = false;
  if (mode == RasterizeMode::UV) {
    const bke::AttributeAccessor attrs = mesh->attributes();
    std::string uvn_own;
    StringRefNull uvn;
    if (!uv_map.is_empty()) {
      uvn_own = uv_map;
      uvn = uvn_own;
    }
    else {
      uvn = mesh->active_or_default_uv_map_name();
    }
    if (!uvn.is_empty()) {
      if (auto rd = attrs.lookup<float2>(uvn, bke::AttrDomain::Corner)) {
        uvs = *rd;
        have_uv = true;
      }
      else if (auto rd3 = attrs.lookup<float3>(uvn, bke::AttrDomain::Corner)) {
        const VArraySpan<float3> v3 = *rd3;
        uv_storage.reinitialize(v3.size());
        for (const int64_t i : v3.index_range()) {
          uv_storage[i] = float2(v3[i].x, v3[i].y);
        }
        uvs = VArraySpan(VArray<float2>::from_span(uv_storage.as_span()));
        have_uv = true;
      }
      else if (auto rd_i2 = attrs.lookup<int2>(uvn, bke::AttrDomain::Corner)) {
        const VArraySpan<int2> v2 = *rd_i2;
        uv_storage.reinitialize(v2.size());
        for (const int64_t i : v2.index_range()) {
          uv_storage[i] = float2(float(v2[i].x), float(v2[i].y));
        }
        uvs = VArraySpan(VArray<float2>::from_span(uv_storage.as_span()));
        have_uv = true;
      }
    }
    if (!have_uv) {
      return;
    }
  }

  float3 tang, bitang, pn;
  float hs = math::max(plane_size, 1e-6f) * 0.5f;
  if (mode == RasterizeMode::World) {
    pn = math::normalize(plane_dir);
    if (math::length_squared(pn) < 1e-12f) { pn = float3(0, 0, 1); }
    ortho_basis(pn, tang, bitang);
  }

  const int ac = int(attr_names.size());
  const Vector<AttrSampleSrc> attr_srcs = build_attr_sample_srcs(*mesh, attr_names);
  for (int ti : tris.index_range()) {
    int3 t = tris[ti];
    int v0 = cv[t[0]], v1 = cv[t[1]], v2 = cv[t[2]];
    float3 p0 = wpos[v0], p1 = wpos[v1], p2 = wpos[v2];
    float3 n0 = nm * cnorm[t[0]], n1 = nm * cnorm[t[1]], n2 = nm * cnorm[t[2]];

    float2 s0, s1, s2; float z0, z1, z2;
    if (mode == RasterizeMode::World) {
      auto proj = [&](float3 p, float2 &s, float &z) {
        float3 d = p - plane_pos;
        z = math::dot(d, pn);
        s.x = ((math::dot(d, tang) / hs) * 0.5f + 0.5f) * float(buf.size.x);
        s.y = ((math::dot(d, bitang) / hs) * 0.5f + 0.5f) * float(buf.size.y);
      };
      proj(p0, s0, z0); proj(p1, s1, z1); proj(p2, s2, z2);
    } else {
      s0 = float2(uvs[t[0]].x * buf.size.x, uvs[t[0]].y * buf.size.y);
      s1 = float2(uvs[t[1]].x * buf.size.x, uvs[t[1]].y * buf.size.y);
      s2 = float2(uvs[t[2]].x * buf.size.x, uvs[t[2]].y * buf.size.y);
      z0 = p0.z; z1 = p1.z; z2 = p2.z;
    }

    int fi = tfaces[ti];
    Array<float4> a0(ac), a1(ac), a2(ac);
    for (int a = 0; a < ac; a++) {
      float4 vv[3];
      sample_attribute_on_tri_cached(attr_srcs[a], *mesh, t, fi, vv);
      a0[a] = vv[0]; a1[a] = vv[1]; a2[a] = vv[2];
    }
    raster_tri(buf, s0, s1, s2, p0, p1, p2, n0, n1, n2, z0, z1, z2, a0, a1, a2);
  }
}

/* -------------------------------------------------------------------- */
/*  UV Map / Attributes string UI                                       */
/*  UV: SearchMenu (Face Corner vectors on evaluated mesh).             */
/*  Attributes: dropdown multi-select checklist (Menu multi look),      */
/*  storage remains a comma-separated String — not Menu type.           */
/*  Scoped to this node only via custom_draw — never is_attribute_name. */
/* -------------------------------------------------------------------- */

/** Skip internal/hidden mesh attributes (leading '.' and common builtins). */
static bool attr_name_selectable(const StringRef name)
{
  if (name.is_empty() || name.startswith(".")) {
    return false;
  }
  if (bke::attribute_name_is_anonymous(name)) {
    return false;
  }
  return !ELEM(name, "position", "normal", "Type", "Bundle");
}

/** Collect all rasterizable attributes on the mesh across Point, Edge, Face, and Corner domains. */
static Vector<std::string> collect_all_mesh_attributes(const Mesh *mesh)
{
  Vector<std::string> names;
  if (!mesh) {
    return names;
  }
  mesh->attributes().foreach_attribute([&](const bke::AttributeIter &iter) {
    if (!ELEM(iter.domain,
              bke::AttrDomain::Point,
              bke::AttrDomain::Edge,
              bke::AttrDomain::Face,
              bke::AttrDomain::Corner))
    {
      return;
    }
    if (!attr_name_selectable(iter.name)) {
      return;
    }
    const std::string name(iter.name);
    if (!names.contains(name)) {
      names.append(name);
    }
  });
  return names;
}

static std::string csv_from_selected(const Span<std::string> names)
{
  std::string csv;
  for (const int i : names.index_range()) {
    if (i > 0) {
      csv += ", ";
    }
    csv += names[i];
  }
  return csv;
}

static constexpr int ATTR_LIST_MAX = 128;

/** Shared name-list payload for UV single-select and Attributes multi-select popups. */
struct AttrListPopupArgs {
  int32_t node_id = 0;
  /** "UV Map" or "Attributes". */
  char socket_id[64] = {};
  bool multi_select = false;
  int count = 0;
  int flags[ATTR_LIST_MAX] = {};
  char names[ATTR_LIST_MAX][64] = {};
};

/**
 * Session-stable storage for the open multi-select popup.
 *
 * uiDefBlockButN owns a heap AttrListPopupArgs and frees it when the outer button is
 * destroyed. NC_NODE notifiers (and area redraws) rebuild the node layout while the
 * popup is still open; button update-from-old then frees the args that the checkboxes
 * still point at. Subsequent toggles write UAF / zeroed flags, so only the last click
 * appears to stick after the popup closes.
 *
 * Checkboxes and writebacks always use this live copy for the lifetime of one open.
 */
static AttrListPopupArgs g_attr_list_popup_live;
/** Multi-select: defer NC_NODE|NA_EDITED until the popup closes (one cook, not per checkbox). */
static bool g_attr_list_eval_pending = false;
static int g_attr_list_eval_pending_node_id = 0;

static void attr_list_fill_from_mesh(AttrListPopupArgs &args,
                                     const Mesh *mesh,
                                     const bool corner_vectors_only)
{
  args.count = 0;
  if (!mesh) {
    return;
  }
  mesh->attributes().foreach_attribute([&](const bke::AttributeIter &iter) {
    if (args.count >= ATTR_LIST_MAX) {
      return;
    }
    if (!attr_name_selectable(iter.name)) {
      return;
    }
    if (corner_vectors_only && !is_corner_vector_attr(iter.data_type, iter.domain)) {
      return;
    }
    const int i = args.count++;
    BLI_strncpy(args.names[i], std::string(iter.name).c_str(), sizeof(args.names[i]));
    args.flags[i] = 0;
  });
}

/** Redraw outer dropdown label after the multi-select popup is no longer holding live flags.
 * Prefer not to call this on every multi-toggle (it rebuilds the node layout). */
static void attr_list_tag_ui_refresh(bContext &C, const bool redraw_area)
{
  if (ARegion *popup = CTX_wm_region_popup(&C)) {
    ED_region_tag_redraw(popup);
  }
  /* uiDefBlockBut popups open with can_refresh=false so region_popup is often unset. */
  if (bScreen *screen = CTX_wm_screen(&C)) {
    for (ARegion *region = static_cast<ARegion *>(screen->regionbase.first()); region;
         region = region->next)
    {
      if (region->regiontype == RGN_TYPE_TEMPORARY) {
        ED_region_tag_redraw(region);
      }
    }
  }
  if (redraw_area) {
    if (ARegion *region = CTX_wm_region(&C)) {
      ED_region_tag_redraw(region);
    }
    if (ScrArea *area = CTX_wm_area(&C)) {
      ED_area_tag_redraw(area);
    }
  }
}

static void attr_list_write_socket(bContext &C, AttrListPopupArgs &args)
{
  SpaceNode *snode = CTX_wm_space_node(&C);
  if (!snode || !snode->edittree) {
    return;
  }
  bNodeTree *ntree = snode->edittree;
  bNode *node = ntree->node_by_id(args.node_id);
  if (!node) {
    return;
  }
  bNodeSocket *sock = bke::node_find_enabled_input_socket(*node, args.socket_id);
  if (!sock || sock->type != SOCK_STRING) {
    return;
  }
  std::string value;
  if (args.multi_select) {
    Vector<std::string> selected;
    for (int i = 0; i < args.count; i++) {
      if (args.flags[i]) {
        selected.append(args.names[i]);
      }
    }
    value = csv_from_selected(selected);
  }
  else {
    for (int i = 0; i < args.count; i++) {
      if (args.flags[i]) {
        value = args.names[i];
        break;
      }
    }
  }
  auto *val = sock->default_value_typed<bNodeSocketValueString>();
  if (!val) {
    return;
  }
  BLI_strncpy_utf8(val->value, value.c_str(), sizeof(val->value));
  BKE_ntree_update_tag_node_property(ntree, node);
  if (args.multi_select) {
    /* Do NOT fire NA_EDITED per checkbox — that re-declares sockets + full Image Process cook
     * (~250ms) on every click. Commit once when the outer layout redraws after popup closes. */
    g_attr_list_eval_pending = true;
    g_attr_list_eval_pending_node_id = args.node_id;
    attr_list_tag_ui_refresh(C, false);
  }
  else {
    WM_main_add_notifier(NC_NODE | NA_EDITED, &ntree->id);
    attr_list_tag_ui_refresh(C, true);
  }
}

static ui::Block *attr_list_popup(bContext *C, ARegion *region, void *args_v)
{
  using namespace ui;
  /* Promote button-owned args into session-stable storage before any checkbox poin is set. */
  AttrListPopupArgs *src = static_cast<AttrListPopupArgs *>(args_v);
  if (src != &g_attr_list_popup_live) {
    g_attr_list_popup_live = *src;
  }
  AttrListPopupArgs *args = &g_attr_list_popup_live;

  /* Re-sync flags from current socket string once when the popup is created. */
  {
    SpaceNode *snode = CTX_wm_space_node(C);
    if (snode && snode->edittree) {
      if (bNode *node = snode->edittree->node_by_id(args->node_id)) {
        if (bNodeSocket *sock = bke::node_find_enabled_input_socket(*node, args->socket_id)) {
          if (sock->type == SOCK_STRING) {
            const char *cur = sock->default_value_typed<bNodeSocketValueString>()->value;
            if (args->multi_select) {
              const Vector<std::string> selected = parse_attribute_list(cur);
              for (int i = 0; i < args->count; i++) {
                args->flags[i] = selected.contains(std::string(args->names[i])) ? 1 : 0;
              }
            }
            else {
              for (int i = 0; i < args->count; i++) {
                args->flags[i] = (StringRef(cur) == args->names[i]) ? 1 : 0;
              }
            }
          }
        }
      }
    }
  }

  Block *block = block_begin(C, region, __func__, EmbossType::Emboss);
  block_flag_enable(block, BLOCK_KEEP_OPEN);

  Layout &layout = block_layout(block,
                                LayoutDirection::Vertical,
                                LayoutType::Panel,
                                0,
                                0,
                                UI_UNIT_X * 10,
                                UI_UNIT_Y,
                                0,
                                style_get())
                       .column(true);

  if (args->count == 0) {
    layout.label(IFACE_("No attributes on evaluated mesh"), ICON_INFO);
  }
  else if (args->multi_select) {
    for (int i = 0; i < args->count; i++) {
      Button *but = uiDefButV(block,
                              ButtonType::Checkbox,
                              args->names[i],
                              0,
                              0,
                              short(UI_UNIT_X * 10),
                              UI_UNIT_Y,
                              &args->flags[i],
                              0.0f,
                              0.0f,
                              std::nullopt);
      button_flag_enable(but, BUT_DRAG_LOCK);
      /* Capture args pointer to the live session storage (not the freeable button argN). */
      button_func_set(but, [args](bContext &C) {
        attr_list_write_socket(C, *args);
        ED_undo_push(&C, "Select Rasterize Attributes");
      });
    }
  }
  else {
    layout.label(IFACE_("Internal error"), ICON_ERROR);
  }

  block_bounds_set_normal(block, int(0.3f * U.widget_unit));
  block_direction_set(block, UI_DIR_DOWN);
  return block;
}

/**
 * UV Map: same SearchMenu UX as traditional UV Map / Named Attribute (single select),
 * but items = all Face Corner vector attributes on the *evaluated* mesh (GN UVs included).
 * Node-local custom_draw only — does not use Geometry Nodes attribute/portal search.
 */
struct UvCornerSearchData {
  int32_t node_id;
  int count;
  char names[ATTR_LIST_MAX][64];
};
static_assert(std::is_trivially_destructible_v<UvCornerSearchData>);

static void uv_corner_search_refill(const bContext *C, UvCornerSearchData &data)
{
  data.count = 0;
  SpaceNode *snode = CTX_wm_space_node(C);
  if (!snode || !snode->edittree) {
    return;
  }
  bNode *node = snode->edittree->node_by_id(data.node_id);
  if (!node) {
    return;
  }
  const Mesh *mesh = nullptr;
  if (const bke::GeometrySet *geo = imported_geometry_from_node(*node)) {
    mesh = geo->get_mesh();
  }
  if (!mesh) {
    mesh = mesh_for_ui(C, object_from_node(*node));
  }
  if (!mesh) {
    return;
  }
  mesh->attributes().foreach_attribute([&](const bke::AttributeIter &iter) {
    if (data.count >= ATTR_LIST_MAX) {
      return;
    }
    if (!attr_name_selectable(iter.name)) {
      return;
    }
    if (!is_corner_vector_attr(iter.data_type, iter.domain)) {
      return;
    }
    const int i = data.count++;
    BLI_strncpy(data.names[i], std::string(iter.name).c_str(), sizeof(data.names[i]));
  });
}

static void uv_corner_search_update(const bContext *C,
                                    void *arg,
                                    const char *str,
                                    ui::SearchItems *items,
                                    const bool is_first)
{
  using namespace ui;
  /* Always fill items — including while the timeline is playing.
   * Returning empty here makes button_search_refresh set BUT_REDALERT on the UV Map
   * SearchMenu (classic single-select validates drawstr against the item list). */
  UvCornerSearchData *data = static_cast<UvCornerSearchData *>(arg);
  uv_corner_search_refill(C, *data);

  const char *search = (is_first || str == nullptr) ? "" : str;
  if (search[0] == '\0' && !is_first) {
    search_item_add(items, "", nullptr, ICON_X, 0, 0);
  }
  bool any = false;
  for (int i = 0; i < data->count; i++) {
    if (search[0] != '\0' && BLI_strcasestr(data->names[i], search) == nullptr) {
      continue;
    }
    if (!search_item_add(items, data->names[i], data->names[i], ICON_GROUP_UVS, 0, 0)) {
      break;
    }
    any = true;
  }
  /* Fallback: keep the current socket string valid for red-alert checks even if the
   * mesh/attrs temporarily fail to resolve (e.g. object not evaluated yet this frame).
   * button_search_refresh flags BUT_REDALERT when totitem==0 or drawstr is missing. */
  if (!any && search[0] != '\0') {
    search_item_add(items, search, nullptr, ICON_GROUP_UVS, 0, 0);
  }
}

static void uv_corner_search_exec(bContext *C, void *data_v, void *item_v)
{
  /* Allow picking UV during playback; mesh list is always refreshed above. */
  UvCornerSearchData *data = static_cast<UvCornerSearchData *>(data_v);
  SpaceNode *snode = CTX_wm_space_node(C);
  if (!snode || !snode->edittree) {
    return;
  }
  bNode *node = snode->edittree->node_by_id(data->node_id);
  if (!node) {
    return;
  }
  bNodeSocket *sock = bke::node_find_enabled_input_socket(*node, "UV Map");
  if (!sock || sock->type != SOCK_STRING) {
    return;
  }
  auto *val = sock->default_value_typed<bNodeSocketValueString>();
  if (item_v) {
    BLI_strncpy_utf8(val->value, static_cast<const char *>(item_v), sizeof(val->value));
  }
  /* String RNA button already holds the value when suggestions=false; still write for safety. */
  BKE_ntree_update_tag_node_property(snode->edittree, node);
  /* Do not full-area redraw here — that rebuilds the SearchMenu and leaves a ghost list open. */
  WM_main_add_notifier(NC_NODE | NA_EDITED, &snode->edittree->id);
  ED_undo_push(C, "Assign UV Attribute");
}

static void draw_uv_map_socket(CustomSocketDrawParams &params)
{
  using namespace ui;
  params.layout.alignment_set(LayoutAlign::Expand);

  Block *block = params.layout.block();
  Button *but = uiDefIconTextButR(block,
                                  ButtonType::SearchMenu,
                                  ICON_NONE,
                                  "",
                                  0,
                                  0,
                                  short(10 * UI_UNIT_X),
                                  UI_UNIT_Y,
                                  &params.socket_ptr,
                                  "default_value",
                                  0,
                                  "");
  button_placeholder_set(but, IFACE_("UV / Corner Vector"));

  UvCornerSearchData *data = MEM_new<UvCornerSearchData>(__func__);
  memset(data, 0, sizeof(*data));
  data->node_id = params.node.identifier;
  uv_corner_search_refill(&params.C, *data);

  /* false = classic single-select: pick one item → value commits and popup closes.
   * true (suggestions) keeps the search field open like free-form autocomplete. */
  button_func_search_set_results_are_suggestions(but, false);
  button_func_search_set(but,
                         nullptr,
                         uv_corner_search_update,
                         data,
                         uv_corner_search_exec,
                         nullptr);
}

static void draw_attributes_socket(CustomSocketDrawParams &params)
{
  using namespace ui;
  params.layout.alignment_set(LayoutAlign::Expand);

  /* Popup closed → outer layout rebuilds here: flush one deferred full cook. */
  if (g_attr_list_eval_pending && g_attr_list_eval_pending_node_id == params.node.identifier) {
    g_attr_list_eval_pending = false;
    g_attr_list_eval_pending_node_id = 0;
    if (bNodeTree *ntree = const_cast<bNodeTree *>(&params.node.owner_tree())) {
      WM_main_add_notifier(NC_NODE | NA_EDITED, &ntree->id);
    }
  }

  const Object *object = object_from_node(params.node);
  const Mesh *imported_mesh = nullptr;
  if (const bke::GeometrySet *geo = imported_geometry_from_node(params.node)) {
    imported_mesh = geo->get_mesh();
  }
  bNodeSocketValueString *str_val = params.socket.default_value_typed<bNodeSocketValueString>();
  if (!str_val) {
    params.draw_standard(params.layout);
    return;
  }

  const Vector<std::string> selected = parse_attribute_list(str_val->value);
  std::string summary = selected.is_empty() ? IFACE_("(None)") : csv_from_selected(selected);

  AttrListPopupArgs *args = MEM_new<AttrListPopupArgs>(__func__);
  args->node_id = params.node.identifier;
  BLI_strncpy(args->socket_id, "Attributes", sizeof(args->socket_id));
  args->multi_select = true;
  const Mesh *mesh = imported_mesh ? imported_mesh : mesh_for_ui(&params.C, object);
  attr_list_fill_from_mesh(*args, mesh, false);
  for (int i = 0; i < args->count; i++) {
    args->flags[i] = selected.contains(std::string(args->names[i])) ? 1 : 0;
  }

  Block *block = params.layout.block();
  block_align_begin(block);
  uiDefBlockButN(block,
                 attr_list_popup,
                 args,
                 summary,
                 0,
                 0,
                 short(UI_UNIT_X * 10),
                 UI_UNIT_Y,
                 TIP_("Attributes on evaluated mesh (includes Geometry Nodes)"),
                 but_func_argN_free<AttrListPopupArgs>,
                 but_func_argN_copy<AttrListPopupArgs>);
  block_align_end(block);
}

/* -------------------------------------------------------------------- */
/*  Node declaration                                                    */
/* -------------------------------------------------------------------- */

static RasterizeMode mode_from_node(const bNode *node)
{
  if (!node) {
    return RasterizeMode::World;
  }
  for (const bNodeSocket &s : node->inputs) {
    if (s.type == SOCK_MENU && StringRef(s.identifier) == "Mode" && s.default_value) {
      return RasterizeMode(s.default_value_typed<bNodeSocketValueMenu>()->value);
    }
  }
  return RasterizeMode::World;
}

static FitMode fit_mode_from_node(const bNode *node)
{
  if (!node) {
    return FitMode::Manual;
  }
  for (const bNodeSocket &s : node->inputs) {
    if (s.type == SOCK_MENU && StringRef(s.identifier) == "Fit Mode" && s.default_value) {
      return FitMode(s.default_value_typed<bNodeSocketValueMenu>()->value);
    }
  }
  return FitMode::Manual;
}

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  const bNode *node = b.node_or_null();
  const RasterizeMode mode = mode_from_node(node);
  const FitMode fit_mode = fit_mode_from_node(node);

  b.add_output<decl::Vector>("Position"_ustr)
      .dimensions(3)
      .structure_type(StructureType::Dynamic)
      .description("World-space position of the surface hit");
  b.add_output<decl::Vector>("Normal"_ustr)
      .dimensions(3)
      .structure_type(StructureType::Dynamic)
      .description("World-space shading normal of the surface hit");
  b.add_output<decl::Float>("Alpha"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Coverage (1 = hit, 0 = miss)");
  b.add_output<decl::Bundle>("Attributes"_ustr)
      .create_signature([](const bNode &n) {
        BundleSignature signature;
        if (n.runtime && n.runtime->owner_tree) {
          if (const auto cached = lookup_node_bundle_signature(
                  n.runtime->owner_tree->id.session_uid, n.identifier))
          {
            for (const BundleAttrSigItem &item : *cached) {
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
        const Mesh *imported_mesh = nullptr;
        if (const bke::GeometrySet *geo = imported_geometry_from_node(n)) {
          imported_mesh = geo->get_mesh();
        }
        for (const std::string &name : collect_all_mesh_attributes(imported_mesh)) {
          if (!BundleKey::from_str(name)) {
            continue;
          }
          eNodeSocketDatatype st = SOCK_RGBA;
          if (std::optional<bke::AttrType> at = attrtype_from_mesh(imported_mesh, name)) {
            st = socket_type_for_attrtype(*at);
          }
          signature.add(name, st, NodeSocketInterfaceStructureType::Dynamic);
        }
        return signature;
      })
      .structure_type(StructureType::Single)
      .description("All mesh attributes (Point, Edge, Face, Corner) rasterized into a Bundle");

  b.add_input<decl::Geometry>("Geometry"_ustr)
      .structure_type(StructureType::Single)
      .compositor_realization_mode(CompositorInputRealizationMode::None)
      .description(
          "Mesh geometry from Import Geometry (optionally configured via Rasterize Setup)");
}

/* -------------------------------------------------------------------- */
/*  Socket visibility                                                  */
/* -------------------------------------------------------------------- */

static void node_update(bNodeTree *ntree, bNode *node)
{
  if (!ntree || !node) {
    return;
  }
  /* Hide dynamic attribute outputs (they exist via declare + declaration rebuild).
   * Avoid manual node_add_socket / node_remove_socket here — that races with declare()
   * and the multi-select popup free path. */
  for (bNodeSocket *s : node->output_sockets()) {
    if (!s) {
      continue;
    }
    if (s->type == SOCK_BUNDLE) {
      s->flag &= ~SOCK_HIDDEN;
      continue;
    }
    if (StringRef(s->identifier) == "Position" || StringRef(s->identifier) == "Normal" ||
        StringRef(s->identifier) == "Alpha")
    {
      s->flag &= ~SOCK_HIDDEN;
    }
    else {
      s->flag |= SOCK_HIDDEN;
    }
  }
}

/* -------------------------------------------------------------------- */
/*  COM evaluation                                                      */
/* -------------------------------------------------------------------- */

/* Cache last raster so static meshes are not re-rasterized every Image Process cook.
 * Key covers object identity, mesh topology, mode/params, resolution, attributes. */
struct RasterizeResultCache {
  uint64_t key = 0;
  RasterBuffers buf;
};
static Map<int32_t, RasterizeResultCache> &rasterize_result_caches()
{
  static Map<int32_t, RasterizeResultCache> map;
  return map;
}

static uint64_t rasterize_cache_key(const Object *object,
                                    const Mesh *mesh,
                                    const float4x4 &object_to_world,
                                    Depsgraph *dg,
                                    RasterizeMode mode,
                                    const float3 &plane_pos,
                                    const float3 &plane_dir,
                                    float plane_size,
                                    const StringRef uv_map,
                                    const int2 res,
                                    const Span<std::string> attr_names)
{
  uint64_t h = get_default_hash(int(mode), res.x, res.y);
  h = get_default_hash(h, plane_pos.x, plane_pos.y, plane_pos.z);
  h = get_default_hash(h, plane_dir.x, plane_dir.y, plane_dir.z, plane_size);
  h = get_default_hash(h, uv_map);
  for (const std::string &n : attr_names) {
    h = get_default_hash(h, n);
  }
  h = get_default_hash(h, object_to_world[3].x, object_to_world[3].y, object_to_world[3].z);
  h = get_default_hash(h, object_to_world[0].x, object_to_world[1].y, object_to_world[2].z);
  const Mesh *use_mesh = mesh;
  if (!use_mesh && object) {
    h = get_default_hash(h, object->id.session_uid);
    auto [eval_mesh, obj_xf] = get_eval_mesh(object, dg);
    use_mesh = eval_mesh;
    if (obj_xf && obj_xf != object) {
      const float4x4 &eo2w = obj_xf->object_to_world();
      h = get_default_hash(h, eo2w[3].x, eo2w[3].y, eo2w[3].z);
    }
  }
  if (use_mesh) {
    h = get_default_hash(h, use_mesh->verts_num, use_mesh->faces_num, use_mesh->corners_num);
    h = get_default_hash(h, uintptr_t(use_mesh));
    const Span<float3> pos = use_mesh->vert_positions();
    if (!pos.is_empty()) {
      h = get_default_hash(h, pos[0].x, pos[0].y, pos[0].z);
      h = get_default_hash(h, pos[pos.size() / 2].x, pos.last().x, pos.last().z);
    }
  }
  else {
    h = get_default_hash(h, uint64_t(0xdead));
  }
  return h;
}

/* -------------------------------------------------------------------- */
/*  Quick Setups Operator & Node Buttons                                */
/* -------------------------------------------------------------------- */

static wmOperatorStatus rasterize_quick_setup_exec(bContext *C, wmOperator *op)
{
  SpaceNode *snode = CTX_wm_space_node(C);
  if (!snode || !snode->edittree || snode->edittree->type != NTREE_IMAGE) {
    return OPERATOR_CANCELLED;
  }
  bNode *node = bke::node_get_active(*snode->edittree);
  if (!node || !node->is_type("ImageNodeRasterizeGeometry"_ustr)) {
    return OPERATOR_CANCELLED;
  }
  const int preset = RNA_int_get(op->ptr, "preset");
  auto set_menu = [&](const StringRef id, const int val) {
    for (bNodeSocket &s : node->inputs) {
      if (s.type == SOCK_MENU && StringRef(s.identifier) == id && s.default_value) {
        s.default_value_typed<bNodeSocketValueMenu>()->value = val;
      }
    }
  };
  auto set_bool = [&](const StringRef id, const bool val) {
    for (bNodeSocket &s : node->inputs) {
      if (s.type == SOCK_BOOLEAN && StringRef(s.identifier) == id && s.default_value) {
        s.default_value_typed<bNodeSocketValueBoolean>()->value = val ? 1 : 0;
      }
    }
  };
  auto set_vec = [&](const StringRef id, const float3 v) {
    for (bNodeSocket &s : node->inputs) {
      if (s.type == SOCK_VECTOR && StringRef(s.identifier) == id && s.default_value) {
        float *dst = s.default_value_typed<bNodeSocketValueVector>()->value;
        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
      }
    }
  };

  if (preset == 0) {
    /* UV Bake */
    set_menu("Mode", int(RasterizeMode::UV));
    set_bool("Flatten UV Z", true);
    set_menu("Face Culling", int(FaceCullMode::None));
  }
  else if (preset == 1) {
    /* Top-Down Fit */
    set_menu("Mode", int(RasterizeMode::World));
    set_menu("Fit Mode", int(FitMode::FitUniform));
    set_vec("Ray Direction", float3(0.0f, 0.0f, -1.0f));
    set_menu("Depth Mode", int(DepthMode::Closest));
  }
  else if (preset == 2) {
    /* Camera Projection */
    set_menu("Mode", int(RasterizeMode::Camera));
    set_menu("Face Culling", int(FaceCullMode::Back));
    set_menu("Depth Mode", int(DepthMode::Closest));
  }

  BKE_ntree_update_tag_node_property(snode->edittree, node);
  WM_main_add_notifier(NC_NODE | NA_EDITED, &snode->edittree->id);
  return OPERATOR_FINISHED;
}

static void NODE_OT_image_rasterize_quick_setup(wmOperatorType *ot)
{
  ot->name = "Rasterize Quick Setup";
  ot->idname = "NODE_OT_image_rasterize_quick_setup";
  ot->description = "Apply a quick projection preset to the active Rasterize Geometry node";
  ot->exec = rasterize_quick_setup_exec;
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
  rna::StructBuilder srna = ot->srna;
  srna.add_int("preset")
      .default_value(0)
      .range(0, 2)
      .soft_range(0, 2)
      .label("Preset")
      .description("0=UV Bake, 1=Top-Down Fit, 2=Camera");
}

static void node_operators()
{
  WM_operatortype_append(NODE_OT_image_rasterize_quick_setup);
}

static void node_draw_buttons(ui::Layout &layout, bContext * /*C*/, PointerRNA * /*ptr*/)
{
  ui::Layout &row = layout.row(true);
  PointerRNA op0 = row.op("node.image_rasterize_quick_setup", IFACE_("UV Bake"), ICON_UV);
  RNA_int_set(&op0, "preset", 0);
  PointerRNA op1 = row.op("node.image_rasterize_quick_setup", IFACE_("Top Fit"), ICON_AXIS_TOP);
  RNA_int_set(&op1, "preset", 1);
  PointerRNA op2 = row.op("node.image_rasterize_quick_setup", IFACE_("Camera"), ICON_CAMERA_DATA);
  RNA_int_set(&op2, "preset", 2);
}

/* -------------------------------------------------------------------- */
/*  Standalone Cross-Cook GPU Result Cache & Pooled Depth Texture       */
/* -------------------------------------------------------------------- */

struct RasterizeGPUCacheEntry {
  uint64_t key = 0;
  int2 res = int2(0);
  gpu::Texture *pos_tex = nullptr;
  gpu::Texture *nor_tex = nullptr;
  gpu::Texture *alpha_tex = nullptr;
  Map<std::string, gpu::Texture *> attr_tex;

  void release()
  {
    const bool gpu_alive = GPU_context_active_get() != nullptr;
    auto drop = [&](gpu::Texture *&t) {
      if (t) {
        if (gpu_alive) {
          GPU_texture_free(t);
        }
        t = nullptr;
      }
    };
    drop(pos_tex);
    drop(nor_tex);
    drop(alpha_tex);
    for (gpu::Texture *&t : attr_tex.values()) {
      drop(t);
    }
    attr_tex.clear();
    key = 0;
    res = int2(0);
  }
};

struct RasterizeGPUCacheState {
  Map<int32_t, RasterizeGPUCacheEntry> entries;
  gpu::Texture *pooled_depth = nullptr;
  int2 pooled_depth_res = int2(0);
  gpu::StorageBuf *dummy_ssbo = nullptr;
};

static RasterizeGPUCacheState &rasterize_gpu_cache()
{
  static RasterizeGPUCacheState *state = new RasterizeGPUCacheState();
  return *state;
}

static gpu::Texture *acquire_pooled_depth(const int2 res)
{
  RasterizeGPUCacheState &state = rasterize_gpu_cache();
  if (state.pooled_depth && state.pooled_depth_res == res) {
    return state.pooled_depth;
  }
  if (state.pooled_depth && GPU_context_active_get() != nullptr) {
    GPU_texture_free(state.pooled_depth);
    state.pooled_depth = nullptr;
  }
  state.pooled_depth = GPU_texture_create_2d("gte_raster_depth",
                                             res.x,
                                             res.y,
                                             1,
                                             gpu::TextureFormat::SFLOAT_32_DEPTH,
                                             GPU_TEXTURE_USAGE_ATTACHMENT,
                                             nullptr);
  state.pooled_depth_res = state.pooled_depth ? res : int2(0);
  return state.pooled_depth;
}

static gpu::StorageBuf *acquire_dummy_ssbo()
{
  RasterizeGPUCacheState &state = rasterize_gpu_cache();
  if (!state.dummy_ssbo && GPU_context_active_get() != nullptr) {
    const float4 zero(0.0f);
    state.dummy_ssbo = GPU_storagebuf_create_ex(
        sizeof(float4), &zero.x, GPU_USAGE_STATIC, "gte_raster_dummy");
  }
  return state.dummy_ssbo;
}

void free_session_caches()
{
  RasterizeGPUCacheState &state = rasterize_gpu_cache();
  for (RasterizeGPUCacheEntry &e : state.entries.values()) {
    e.release();
  }
  state.entries.clear();
  if (state.pooled_depth) {
    if (GPU_context_active_get() != nullptr) {
      GPU_texture_free(state.pooled_depth);
    }
    state.pooled_depth = nullptr;
    state.pooled_depth_res = int2(0);
  }
  if (state.dummy_ssbo) {
    if (GPU_context_active_get() != nullptr) {
      GPU_storagebuf_free(state.dummy_ssbo);
    }
    state.dummy_ssbo = nullptr;
  }
  rasterize_result_caches().clear();
}

static float4x4 build_manual_world_view_proj(const float3 &plane_pos,
                                             const float3 &plane_dir,
                                             const float plane_size,
                                             const int2 res)
{
  float3 forward = math::normalize(plane_dir);
  if (math::length_squared(forward) < 1e-12f) {
    forward = float3(0.0f, 0.0f, -1.0f);
  }
  /* Z-up right-handed ortho basis matching image_camera_ortho_bounds.
   * For top-down forward=(0,0,-1): right=(1,0,0), true_up=(0,1,0). */
  const float3 up_ref = (math::abs(forward.z) < 0.999f) ? float3(0.0f, 0.0f, 1.0f) :
                                                          float3(0.0f, 1.0f, 0.0f);
  const float3 right = math::normalize(math::cross(forward, up_ref));
  const float3 true_up = math::normalize(math::cross(right, forward));

  const float half_w = math::max(plane_size, 1e-6f) * 0.5f;
  const float aspect = (res.y > 0) ? (float(res.x) / float(res.y)) : 1.0f;
  const float half_h = half_w / math::max(aspect, 1e-6f);
  const float z_half = math::max(plane_size * 10.0f, 100.0f);

  /* Symmetric depth [-z_half, +z_half] -> NDC [-1, +1] so geometry centered on plane_pos is
   * never half-clipped, and depth increases monotonically along forward (Closest = nearest). */
  float4x4 m = float4x4::identity();
  const float inv_hw = 1.0f / half_w;
  const float inv_hh = 1.0f / half_h;
  const float inv_zh = 1.0f / z_half;
  m[0] = float4(right.x * inv_hw, true_up.x * inv_hh, forward.x * inv_zh, 0.0f);
  m[1] = float4(right.y * inv_hw, true_up.y * inv_hh, forward.y * inv_zh, 0.0f);
  m[2] = float4(right.z * inv_hw, true_up.z * inv_hh, forward.z * inv_zh, 0.0f);
  m[3] = float4(-math::dot(plane_pos, right) * inv_hw,
                -math::dot(plane_pos, true_up) * inv_hh,
                -math::dot(plane_pos, forward) * inv_zh,
                1.0f);
  return m;
}

class RasterizeGeometryOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  void execute() override
  {
    const Domain dom = context().get_compositing_domain();
    const int2 res = math::max(int2(1), dom.data_size);
    Depsgraph *dg = this->get_depsgraph_readonly();

    const bke::GeometrySet *imported = nullptr;
    if (this->has_input("Geometry")) {
      const Result &geo_in = this->get_input("Geometry"_ustr);
      if (geo_in.type() == ResultType::Geometry && geo_in.is_allocated()) {
        imported = geo_in.get_single_value<GeometryPtr>().get();
      }
    }

    const RasterizeSetupData setup = lookup_rasterize_setup(imported).value_or(
        RasterizeSetupData{});
    const RasterizeMode mode = RasterizeMode(int(setup.space));
    const FitMode fit_mode = FitMode(int(setup.fit_mode));
    const float3 plane_pos = setup.ray_origin;
    const float3 plane_dir = setup.ray_direction;
    const float plane_size = setup.size;
    const std::string uv_map = setup.uv_map;
    const bool flatten_uv_z = setup.flatten_uv_z;
    const Object *camera_ob = setup.camera;
    const FaceCullMode face_cull = FaceCullMode(int(setup.face_cull));
    const DepthMode depth_mode = DepthMode(int(setup.depth_mode));
    const RasterizeBlendMode blend_mode = setup.blend_mode;

    const Mesh *mesh = imported ? imported->get_mesh() : nullptr;
    const float4x4 object_to_world = float4x4::identity();
    const Vector<std::string> attr_names = collect_all_mesh_attributes(mesh);

    if (this->node().runtime && this->node().runtime->owner_tree) {
      Vector<BundleAttrSigItem> sig_items;
      sig_items.reserve(attr_names.size());
      for (const std::string &name : attr_names) {
        eNodeSocketDatatype st = SOCK_RGBA;
        if (std::optional<bke::AttrType> at = attrtype_from_mesh(mesh, name)) {
          st = socket_type_for_attrtype(*at);
        }
        sig_items.append(BundleAttrSigItem{name, int(st)});
      }
      store_node_bundle_signature(
          this->node().runtime->owner_tree->id.session_uid, this->node().identifier, sig_items);
    }

    if (context().use_gpu() &&
        GPU_shader_create_info_get("compositor_rasterize_geometry") != nullptr)
    {
      if (gpu::Shader *shader = context().get_shader("compositor_rasterize_geometry")) {
        if (this->execute_gpu(shader,
                              nullptr,
                              camera_ob,
                              mesh,
                              object_to_world,
                              dg,
                              mode,
                              plane_pos,
                              plane_dir,
                              plane_size,
                              uv_map,
                              flatten_uv_z,
                              UpAxis::ZUp,
                              fit_mode,
                              false,
                              face_cull,
                              depth_mode,
                              blend_mode,
                              res,
                              attr_names))
        {
          return;
        }
      }
    }
    this->execute_cpu(nullptr,
                      mesh,
                      object_to_world,
                      dg,
                      mode == RasterizeMode::UV ? RasterizeMode::UV : RasterizeMode::World,
                      plane_pos,
                      plane_dir,
                      plane_size,
                      uv_map,
                      blend_mode,
                      res,
                      attr_names);
  }

 private:
  Depsgraph *get_depsgraph_readonly()
  {
    /* Prefer an already-evaluated depsgraph. Never re-tag geometry every cook. */
    const Scene &scene = context().get_scene();
    Render *render = RE_GetSceneRender(&scene);
    if (render && render->pipeline_depsgraph) {
      return render->pipeline_depsgraph;
    }
    Main &main = const_cast<Main &>(context().get_main());
    ViewLayer *vl = BKE_view_layer_default_view(&const_cast<Scene &>(scene));
    if (!vl) {
      return nullptr;
    }
    Depsgraph *dg = BKE_scene_get_depsgraph(&const_cast<Scene &>(scene), vl);
    if (!dg) {
      dg = BKE_scene_ensure_depsgraph(&main, &const_cast<Scene &>(scene), vl);
      if (dg) {
        BKE_scene_graph_evaluated_ensure(dg, &main);
      }
    }
    return dg;
  }

  const bNodeSocket *find_out(const StringRef id) const
  {
    for (const bNodeSocket *s : node().output_sockets()) {
      if (s->identifier == id) {
        return s;
      }
    }
    return nullptr;
  }

  Vector<std::string> requested_attributes(const Span<std::string> names, const bool need_bundle)
  {
    Vector<std::string> requested;
    for (const std::string &name : names) {
      if ((need_bundle && BundleKey::from_str(name)) || this->should_compute_attr(name)) {
        requested.append(name);
      }
    }
    return requested;
  }

  ResultType attribute_result_type(const Mesh *mesh, const StringRef name) const
  {
    const std::optional<bke::AttrType> type = attrtype_from_mesh(mesh, name);
    return type ? socket_data_type_to_result_type(socket_type_for_attrtype(*type)) :
                  ResultType::Color;
  }

  void publish_attribute(const StringRef name, Result &value, BundlePtr &bundle)
  {
    if (this->should_compute_attr(name)) {
      Result &output = this->get_result(UString(name));
      if (output.type() == value.type()) {
        output.share_data(value);
      }
    }
    if (bundle) {
      if (const std::optional<BundleKey> key = BundleKey::from_str(name)) {
        bundle.ensure_mutable_inplace().add(*key, BundleItem::new_bundle_item_value(context(), value));
      }
    }
  }

  void publish_bundle(BundlePtr bundle)
  {
    if (bundle) {
      Result &output = this->get_result("Attributes"_ustr);
      output.allocate_single_value();
      output.set_single_value(std::move(bundle));
    }
  }

  /** Full-GPU VS projection + Multi-Pass MRT + Standalone GPU Result Cache. */
  bool execute_gpu(gpu::Shader *shader,
                   const Object *object,
                   const Object *camera_ob,
                   const Mesh *mesh,
                   const float4x4 &object_to_world,
                   Depsgraph *dg,
                   const RasterizeMode mode,
                   const float3 plane_pos,
                   const float3 plane_dir,
                   const float plane_size,
                   const StringRef uv_map,
                   const bool flatten_uv_z,
                   const UpAxis up_axis,
                   const FitMode fit_mode,
                   const bool auto_normals,
                   const FaceCullMode face_cull,
                   const DepthMode depth_mode,
                   const RasterizeBlendMode blend_mode,
                   const int2 res,
                   const Span<std::string> attr_names)
  {
    UNUSED_VARS(object);
    const Domain rdom(res);
    const bool need_pos = this->should_compute_out("Position");
    const bool need_nor = this->should_compute_out("Normal");
    const bool need_alpha = this->should_compute_out("Alpha");
    const bool need_bundle = this->should_compute_out("Attributes");
    const Vector<std::string> active_attrs = this->requested_attributes(attr_names, need_bundle);

    if (!mesh || mesh->verts_num == 0 || mesh->faces_num == 0) {
      /* Empty mesh: publish cleared GPU outputs. */
      if (need_pos) {
        Result &out = get_result("Position"_ustr);
        out.allocate_single_value();
        out.set_single_value(float3(0.0f));
      }
      if (need_nor) {
        Result &out = get_result("Normal"_ustr);
        out.allocate_single_value();
        out.set_single_value(float3(0.0f));
      }
      if (need_alpha) {
        Result &out = get_result("Alpha"_ustr);
        out.allocate_single_value();
        out.set_single_value(0.0f);
      }
      BundlePtr bundle = need_bundle ? Bundle::create() : BundlePtr();
      this->publish_bundle(std::move(bundle));
      this->allocate_default_remaining_outputs();
      return true;
    }

    /* 1) Fetch or upload persistent indexed GPU mesh from ImageGeometryCache. */
    uint64_t mesh_hash = 0;
    std::shared_ptr<GPUMeshCacheEntry> gpu_mesh = get_or_create_gpu_mesh(*mesh, &mesh_hash);
    if (!gpu_mesh || !gpu_mesh->base_vbo || !gpu_mesh->ibo) {
      return false;
    }

    gpu::StorageBuf *dummy_ssbo = acquire_dummy_ssbo();
    if (!dummy_ssbo) {
      return false;
    }

    gpu::StorageBuf *uv_ssbo = dummy_ssbo;
    if (mode == RasterizeMode::UV) {
      uv_ssbo = gpu_mesh->ensure_uv_ssbo(*mesh, uv_map);
      if (!uv_ssbo) {
        /* Mesh lacks requested UV map: clear outputs cleanly on GPU. */
        if (need_pos) {
          Result &out = get_result("Position"_ustr);
          out.allocate_single_value();
          out.set_single_value(float3(0.0f));
        }
        if (need_nor) {
          Result &out = get_result("Normal"_ustr);
          out.allocate_single_value();
          out.set_single_value(float3(0.0f));
        }
        if (need_alpha) {
          Result &out = get_result("Alpha"_ustr);
          out.allocate_single_value();
          out.set_single_value(0.0f);
        }
        BundlePtr bundle = need_bundle ? Bundle::create() : BundlePtr();
        this->publish_bundle(std::move(bundle));
        this->allocate_default_remaining_outputs();
        return true;
      }
    }

    /* 2) Build projection matrix (Camera / World Auto-Fit / World Manual). */
    float4x4 view_proj = float4x4::identity();
    bool clip_behind_plane = false;
    if (mode == RasterizeMode::Camera) {
      const Object *use_cam = camera_ob ? camera_ob : this->context().get_scene().camera;
      const ImageCameraData cam = image_camera_from_object(use_cam, res, dg);
      view_proj = cam.view_proj_matrix;
    }
    else if (mode == RasterizeMode::World) {
      if (fit_mode == FitMode::Manual) {
        view_proj = build_manual_world_view_proj(plane_pos, plane_dir, plane_size, res);
        clip_behind_plane = false;
      }
      else {
        /* Transform mesh local bounds to world bounds for auto-fit camera. */
        float3 wbmin(FLT_MAX);
        float3 wbmax(-FLT_MAX);
        for (int i = 0; i < 8; i++) {
          const float3 c((i & 1) ? gpu_mesh->bounds_max.x : gpu_mesh->bounds_min.x,
                         (i & 2) ? gpu_mesh->bounds_max.y : gpu_mesh->bounds_min.y,
                         (i & 4) ? gpu_mesh->bounds_max.z : gpu_mesh->bounds_min.z);
          const float3 wc = math::transform_point(object_to_world, c);
          wbmin = math::min(wbmin, wc);
          wbmax = math::max(wbmax, wc);
        }
        const float3 up_vec = (up_axis == UpAxis::YUp) ? float3(0.0f, 1.0f, 0.0f) :
                                                         float3(0.0f, 0.0f, 1.0f);
        const int fit_idx = int(fit_mode) - 1; /* 0=FitUniform, 1=Stretch, 2=FitX, 3=FitY */
        const ImageCameraData cam = image_camera_ortho_bounds(
            wbmin, wbmax, plane_dir, up_vec, res, 1.05f, fit_idx);
        view_proj = cam.view_proj_matrix;
      }
    }

    /* 3) Compute GPU Result Cache key. */
    uint64_t gkey = get_default_hash(mesh_hash, int(mode), res.x, res.y);
    gkey = get_default_hash(gkey, flatten_uv_z, int(up_axis), int(fit_mode));
    gkey = get_default_hash(gkey, auto_normals, int(face_cull), int(depth_mode));
    gkey = get_default_hash(gkey, int(blend_mode));
    gkey = get_default_hash(gkey, uv_map, clip_behind_plane);
    for (int col = 0; col < 4; col++) {
      gkey = get_default_hash(gkey,
                              object_to_world[col].x,
                              object_to_world[col].y,
                              object_to_world[col].z,
                              object_to_world[col].w);
      gkey = get_default_hash(
          gkey, view_proj[col].x, view_proj[col].y, view_proj[col].z, view_proj[col].w);
    }
    for (const std::string &a : active_attrs) {
      gkey = get_default_hash(gkey, a);
    }

    RasterizeGPUCacheState &gcache = rasterize_gpu_cache();
    RasterizeGPUCacheEntry &centry = gcache.entries.lookup_or_add_default(this->node().identifier);
    bool gcache_hit = (centry.key == gkey && centry.res == res && centry.pos_tex &&
                       centry.nor_tex && centry.alpha_tex);
    if (gcache_hit) {
      for (const std::string &a : active_attrs) {
        if (!centry.attr_tex.contains(a)) {
          gcache_hit = false;
          break;
        }
      }
    }

    Result pos_tex = context().create_result(ResultType::Float3);
    Result nor_tex = context().create_result(ResultType::Float3);
    Result alpha_tex = context().create_result(ResultType::Float);

    Vector<Result> attr_results;
    attr_results.reserve(active_attrs.size());

    if (gcache_hit) {
      /* Zero-copy reuse of cached standalone GPU textures (avoids 144 MB+ VRAM blits/frame). */
      pos_tex.share_data(centry.pos_tex, nullptr);
      nor_tex.share_data(centry.nor_tex, nullptr);
      alpha_tex.share_data(centry.alpha_tex, nullptr);
      for (const int i : active_attrs.index_range()) {
        Result r = context().create_result(ResultType::Color);
        r.share_data(centry.attr_tex.lookup(active_attrs[i]), nullptr);
        attr_results.append(std::move(r));
      }
    }
    else {
      pos_tex.allocate_texture(rdom, true, ResultStorageType::GPUImage);
      nor_tex.allocate_texture(rdom, true, ResultStorageType::GPUImage);
      alpha_tex.allocate_texture(rdom, true, ResultStorageType::GPUImage);
      for (const int i : active_attrs.index_range()) {
        UNUSED_VARS(i);
        Result r = context().create_result(ResultType::Color);
        r.allocate_texture(rdom, true, ResultStorageType::GPUImage);
        attr_results.append(std::move(r));
      }
      /* Cache miss: run hardware multi-pass MRT rasterization using ImageGeometryCache VBO/IBO. */
      gpu::Texture *depth_tx = acquire_pooled_depth(res);
      if (!depth_tx || !pos_tex.gpu_texture() || !nor_tex.gpu_texture() ||
          !alpha_tex.gpu_texture())
      {
        pos_tex.reset();
        nor_tex.reset();
        alpha_tex.reset();
        for (Result &r : attr_results) {
          r.reset();
        }
        return false;
      }

      /* Prepare transform SSBO (13 float4). */
      bool inv_ok = false;
      const float3x3 nm = math::transpose(math::invert(float3x3(object_to_world), inv_ok));
      UNUSED_VARS(inv_ok);
      float3 pn = math::normalize(plane_dir);
      if (math::length_squared(pn) < 1e-12f) {
        pn = float3(0.0f, 0.0f, 1.0f);
      }
      const float z_range = math::max(plane_size * 4.0f, 1e-3f);

      float4 xform_data[13];
      for (int c = 0; c < 4; c++) {
        xform_data[0 + c] = object_to_world[c];
        xform_data[4 + c] = view_proj[c];
      }
      xform_data[8] = float4(nm[0], 0.0f);
      xform_data[9] = float4(nm[1], 0.0f);
      xform_data[10] = float4(nm[2], 0.0f);
      xform_data[11] = float4(plane_pos, z_range);
      xform_data[12] = float4(pn, clip_behind_plane ? 1.0f : 0.0f);

      gpu::StorageBuf *xform_ssbo = GPU_storagebuf_create_ex(
          sizeof(xform_data), xform_data, GPU_USAGE_STATIC, "gte_raster_xform");

      /* Gather cached attribute SSBOs (zero vertex re-packing). */
      Vector<gpu::StorageBuf *> attr_ssbos;
      attr_ssbos.reserve(active_attrs.size());
      for (const std::string &name : active_attrs) {
        gpu::StorageBuf *sb = gpu_mesh->ensure_attribute_ssbo(*mesh, name);
        attr_ssbos.append(sb ? sb : dummy_ssbo);
      }

      /* Non-owning indexed batch referencing persistent GPUMeshCacheEntry VBO + IBO. */
      gpu::Batch *batch = GPU_batch_create_ex(
          GPU_PRIM_TRIS, gpu_mesh->base_vbo, gpu_mesh->ibo, GPUBatchFlag(0));

      auto color_att = [](gpu::Texture *tex) {
        return tex ? GPU_ATTACHMENT_TEXTURE(tex) : GPU_ATTACHMENT_NONE;
      };

      const GPUDepthTest prev_depth = GPU_depth_test_get();
      const bool prev_depth_mask = GPU_depth_mask_get();
      const GPUFaceCullTest prev_cull = GPU_face_culling_get();
      const GPUBlend prev_blend = GPU_blend_get();

      const bool is_additive = (blend_mode == RasterizeBlendMode::Additive);
      const GPUFaceCullTest hw_cull = (face_cull == FaceCullMode::Back) ? GPU_CULL_BACK :
                                      (face_cull == FaceCullMode::Front) ? GPU_CULL_FRONT :
                                                                           GPU_CULL_NONE;
      const GPUDepthTest pass0_depth = is_additive ? GPU_DEPTH_NONE :
                                       (depth_mode == DepthMode::Farthest) ?
                                                     GPU_DEPTH_GREATER_EQUAL :
                                                     GPU_DEPTH_LESS_EQUAL;
      const GPUBlend hw_blend = is_additive ? GPU_BLEND_ADDITIVE_PREMULT : GPU_BLEND_NONE;
      const float depth_clear = (depth_mode == DepthMode::Farthest) ? 0.0f : 1.0f;

      /* --- Pass 0: Depth + Position + Normal + R-channel Alpha + first 4 attributes --- */
      {
        gpu::Texture *a_tex[4] = {nullptr, nullptr, nullptr, nullptr};
        gpu::StorageBuf *a_sb[4] = {dummy_ssbo, dummy_ssbo, dummy_ssbo, dummy_ssbo};
        int attr_mask = 0;
        for (int s = 0; s < 4; s++) {
          if (s < attr_results.size()) {
            a_tex[s] = attr_results[s].gpu_texture();
            a_sb[s] = attr_ssbos[s];
            if (a_sb[s] != dummy_ssbo) {
              attr_mask |= (1 << s);
            }
          }
        }

        gpu::FrameBuffer *fb = nullptr;
        GPU_framebuffer_ensure_config(
            &fb,
            {
                GPU_ATTACHMENT_TEXTURE(depth_tx),
                GPU_ATTACHMENT_TEXTURE(pos_tex.gpu_texture()),
                GPU_ATTACHMENT_TEXTURE(nor_tex.gpu_texture()),
                GPU_ATTACHMENT_TEXTURE(alpha_tex.gpu_texture()),
                color_att(a_tex[0]),
                color_att(a_tex[1]),
                color_att(a_tex[2]),
                color_att(a_tex[3]),
            });
        /* Ensure write masks, scissor, and OpenGL [-1, 1] clip control are set BEFORE clearing
         * depth + color and drawing (no-op on Vulkan which auto-patches gl_Position.z). */
        GPU_clip_control_unit_range(false);
        GPU_scissor_test(false);
        GPU_color_mask(true, true, true, true);
        GPU_depth_mask(true);
        GPU_framebuffer_bind(fb);
        GPU_framebuffer_clear_color_depth(fb, double4(0.0, 0.0, 0.0, 0.0), depth_clear);

        GPU_depth_test(pass0_depth);
        GPU_depth_mask(!is_additive);
        GPU_face_culling(hw_cull);
        GPU_blend(hw_blend);

        GPU_shader_bind(shader);
        GPU_batch_set_shader(batch, shader);
        GPU_storagebuf_bind(xform_ssbo, 0);
        GPU_storagebuf_bind(uv_ssbo, 1);
        GPU_storagebuf_bind(a_sb[0], 2);
        GPU_storagebuf_bind(a_sb[1], 3);
        GPU_storagebuf_bind(a_sb[2], 4);
        GPU_storagebuf_bind(a_sb[3], 5);

        const int4 modes(int(mode), flatten_uv_z ? 1 : 0, auto_normals ? 1 : 0, attr_mask);
        GPU_shader_uniform_int_ex(
            shader, GPU_shader_get_uniform(shader, "u_modes"), 4, 1, &modes.x);

        GPU_batch_draw(batch);
        GPU_shader_unbind();

        GPU_storagebuf_unbind(xform_ssbo);
        GPU_storagebuf_unbind(uv_ssbo);
        for (int s = 0; s < 4; s++) {
          GPU_storagebuf_unbind(a_sb[s]);
        }
        GPU_framebuffer_restore();
        GPU_framebuffer_free(fb);
      }

      /* --- Overflow Passes (Pass 1+): attrs 4..N reusing SFLOAT_32_DEPTH with DEPTH_EQUAL --- */
      if (attr_results.size() > 4) {
        gpu::Shader *attr_shader = context().get_shader("compositor_rasterize_geometry_attr_pass");
        if (attr_shader) {
          for (int base = 4; base < attr_results.size(); base += 4) {
            gpu::Texture *a_tex[4] = {nullptr, nullptr, nullptr, nullptr};
            gpu::StorageBuf *a_sb[4] = {dummy_ssbo, dummy_ssbo, dummy_ssbo, dummy_ssbo};
            int attr_mask = 0;
            for (int s = 0; s < 4; s++) {
              const int idx = base + s;
              if (idx < attr_results.size()) {
                a_tex[s] = attr_results[idx].gpu_texture();
                a_sb[s] = attr_ssbos[idx];
                if (a_sb[s] != dummy_ssbo) {
                  attr_mask |= (1 << s);
                }
              }
            }

            gpu::FrameBuffer *fb = nullptr;
            GPU_framebuffer_ensure_config(&fb,
                                          {
                                              GPU_ATTACHMENT_TEXTURE(depth_tx),
                                              color_att(a_tex[0]),
                                              color_att(a_tex[1]),
                                              color_att(a_tex[2]),
                                              color_att(a_tex[3]),
                                          });
            GPU_framebuffer_bind(fb);
            /* Clear ONLY color attachments; preserve Pass 0 depth buffer! */
            GPU_framebuffer_clear_color(fb, double4(0.0, 0.0, 0.0, 0.0));

            GPU_depth_test(is_additive ? GPU_DEPTH_NONE : GPU_DEPTH_EQUAL);
            GPU_depth_mask(false);
            GPU_face_culling(hw_cull);
            GPU_blend(hw_blend);

            GPU_shader_bind(attr_shader);
            GPU_batch_set_shader(batch, attr_shader);
            GPU_storagebuf_bind(xform_ssbo, 0);
            GPU_storagebuf_bind(uv_ssbo, 1);
            GPU_storagebuf_bind(a_sb[0], 2);
            GPU_storagebuf_bind(a_sb[1], 3);
            GPU_storagebuf_bind(a_sb[2], 4);
            GPU_storagebuf_bind(a_sb[3], 5);

            const int4 modes(int(mode), flatten_uv_z ? 1 : 0, auto_normals ? 1 : 0, attr_mask);
            GPU_shader_uniform_int_ex(
                attr_shader, GPU_shader_get_uniform(attr_shader, "u_modes"), 4, 1, &modes.x);

            GPU_batch_draw(batch);
            GPU_shader_unbind();

            GPU_storagebuf_unbind(xform_ssbo);
            GPU_storagebuf_unbind(uv_ssbo);
            for (int s = 0; s < 4; s++) {
              GPU_storagebuf_unbind(a_sb[s]);
            }
            GPU_framebuffer_restore();
            GPU_framebuffer_free(fb);
          }
        }
      }

      GPU_depth_test(prev_depth);
      GPU_depth_mask(prev_depth_mask);
      GPU_face_culling(prev_cull);
      GPU_blend(prev_blend);
      GPU_batch_discard(batch);
      GPU_storagebuf_free(xform_ssbo);

      GPU_memory_barrier(GPUBarrier(GPU_BARRIER_FRAMEBUFFER | GPU_BARRIER_TEXTURE_FETCH |
                                    GPU_BARRIER_SHADER_IMAGE_ACCESS));

      /* Store standalone GPU textures into cross-cook cache (never pooled / never Result). */
      centry.release();
      const eGPUTextureUsage usage = GPU_TEXTURE_USAGE_SHADER_READ |
                                     GPU_TEXTURE_USAGE_ATTACHMENT;
      auto clone_standalone = [&](gpu::Texture *src) -> gpu::Texture * {
        if (!src) {
          return nullptr;
        }
        gpu::Texture *dst = GPU_texture_create_2d(
            "gte_raster_cache", res.x, res.y, 1, GPU_texture_format(src), usage, nullptr);
        if (dst) {
          GPU_texture_copy(dst, src);
        }
        return dst;
      };
      centry.key = gkey;
      centry.res = res;
      centry.pos_tex = clone_standalone(pos_tex.gpu_texture());
      centry.nor_tex = clone_standalone(nor_tex.gpu_texture());
      centry.alpha_tex = clone_standalone(alpha_tex.gpu_texture());
      for (const int i : active_attrs.index_range()) {
        if (gpu::Texture *t = clone_standalone(attr_results[i].gpu_texture())) {
          centry.attr_tex.add_overwrite(active_attrs[i], t);
        }
      }
      /* Cap cache map size to avoid unbounded VRAM growth across many deleted nodes. */
      if (gcache.entries.size() > 16) {
        int32_t evict_key = 0;
        bool found_evict = false;
        for (const auto &item : gcache.entries.items()) {
          if (item.key != this->node().identifier) {
            evict_key = item.key;
            found_evict = true;
            break;
          }
        }
        if (found_evict) {
          gcache.entries.lookup(evict_key).release();
          gcache.entries.remove(evict_key);
        }
      }
    }

    /* 4) Publish Position / Normal / R-channel Alpha / Attributes Bundle. */
    if (need_pos) {
      get_result("Position"_ustr).share_data(pos_tex);
    }
    if (need_nor) {
      get_result("Normal"_ustr).share_data(nor_tex);
    }
    if (need_alpha) {
      get_result("Alpha"_ustr).share_data(alpha_tex);
    }

    BundlePtr bundle = need_bundle ? Bundle::create() : BundlePtr();
    for (const int i : active_attrs.index_range()) {
      const std::string &name = active_attrs[i];
      const ResultType type = this->attribute_result_type(mesh, name);
      Result value = context().create_result(type);
      switch (type) {
        case ResultType::Float:
          this->color_to_float_gpu(attr_results[i], value);
          break;
        case ResultType::Float3:
          this->color_to_vector_gpu(attr_results[i], value);
          break;
        default:
          value.share_data(attr_results[i]);
          break;
      }
      this->publish_attribute(name, value, bundle);
      value.reset();
    }
    this->publish_bundle(std::move(bundle));
    this->allocate_default_remaining_outputs();

    pos_tex.reset();
    nor_tex.reset();
    alpha_tex.reset();
    for (Result &r : attr_results) {
      r.reset();
    }
    return true;
  }

  bool should_compute_out(const StringRef id)
  {
    const bNodeSocket *sock = find_out(id);
    if (!sock || !sock->is_available() || !this->has_result(id)) {
      return false;
    }
    return this->is_result_needed(UString(id));
  }

  bool should_compute_attr(const StringRef name)
  {
    if (!this->has_result(name)) {
      return false;
    }
    const bNodeSocket *sock = find_out(name);
    if (!sock || !sock->is_available()) {
      return false;
    }
    return this->is_result_needed(UString(name));
  }

  void color_to_float_gpu(const Result &color_in, Result &float_out)
  {
    /* Prefer .r (scalar attrs store value in rgb via col_from). Use convert with R-only luma. */
    gpu::Shader *shader = context().get_shader("compositor_convert_color_to_float");
    if (!shader) {
      float_out.allocate_invalid();
      return;
    }
    GPU_shader_bind(shader);
    const float luma[3] = {1.0f, 0.0f, 0.0f};
    GPU_shader_uniform_3fv(shader, "luminance_coefficients_u", luma);
    color_in.bind_as_texture(shader, "input_tx");
    float_out.allocate_texture(color_in.domain());
    float_out.bind_as_image(shader, "output_img");
    compute_dispatch_threads_at_least(shader, color_in.domain().data_size);
    color_in.unbind_as_texture();
    float_out.unbind_as_image();
    GPU_shader_unbind();
    GPU_memory_barrier(GPUBarrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH));
  }

  void color_to_vector_gpu(const Result &color_in, Result &vec_out)
  {
    const char *info = (vec_out.type() == ResultType::Float2) ?
                           "compositor_convert_color_to_float2" :
                       (vec_out.type() == ResultType::Float4) ?
                           "compositor_convert_color_to_float4" :
                           "compositor_convert_color_to_float3";
    gpu::Shader *shader = context().get_shader(info);
    if (!shader) {
      vec_out.allocate_invalid();
      return;
    }
    GPU_shader_bind(shader);
    color_in.bind_as_texture(shader, "input_tx");
    vec_out.allocate_texture(color_in.domain());
    vec_out.bind_as_image(shader, "output_img");
    compute_dispatch_threads_at_least(shader, color_in.domain().data_size);
    color_in.unbind_as_texture();
    vec_out.unbind_as_image();
    GPU_shader_unbind();
    GPU_memory_barrier(GPUBarrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH));
  }

  void execute_cpu(const Object *object,
                   const Mesh *mesh,
                   const float4x4 &object_to_world,
                   Depsgraph *dg,
                   RasterizeMode mode,
                   const float3 plane_pos,
                   const float3 plane_dir,
                   float plane_size,
                   const StringRef uv_map,
                   const RasterizeBlendMode blend_mode,
                   const int2 res,
                   const Span<std::string> attr_names)
  {
    const bool need_bundle = this->should_compute_out("Attributes");
    const Vector<std::string> active_attrs = this->requested_attributes(attr_names, need_bundle);

    const uint64_t cache_key = get_default_hash(rasterize_cache_key(object,
                                                                    mesh,
                                                                    object_to_world,
                                                                    dg,
                                                                    mode,
                                                                    plane_pos,
                                                                    plane_dir,
                                                                    plane_size,
                                                                    uv_map,
                                                                    res,
                                                                    active_attrs),
                                                int(blend_mode));
    RasterizeResultCache &r_cache = rasterize_result_caches().lookup_or_add_default(
        this->node().identifier);

    const bool cache_hit = (r_cache.key == cache_key && r_cache.buf.size == res &&
                            !r_cache.buf.alpha.is_empty());
    if (!cache_hit) {
      r_cache.buf.additive = (blend_mode == RasterizeBlendMode::Additive);
      rasterize_geometry(mesh,
                         object_to_world,
                         mode,
                         plane_pos,
                         plane_dir,
                         plane_size,
                         uv_map,
                         res,
                         active_attrs,
                         r_cache.buf);
      r_cache.key = cache_key;
    }
    const RasterBuffers &buf = r_cache.buf;
    const Domain rdom(buf.size);

    if (const bNodeSocket *sock = find_out("Position")) {
      if (sock->is_available()) {
        Result &out = get_result("Position"_ustr);
        if (this->is_result_needed("Position"_ustr)) {
          Result cpu = context().create_result(ResultType::Float3);
          cpu.allocate_texture(rdom, false, ResultStorageType::CPUImage);
          parallel_for(buf.size, [&](int2 t) {
            cpu.store_pixel(t, buf.position[buf.idx(t.x, t.y)]);
          });
          if (context().use_gpu()) {
            Result g = cpu.upload_to_gpu(true);
            out.share_data(g);
            g.reset();
          }
          else {
            out.share_data(cpu);
          }
          cpu.reset();
        }
      }
    }
    if (const bNodeSocket *sock = find_out("Normal")) {
      if (sock->is_available()) {
        Result &out = get_result("Normal"_ustr);
        if (this->is_result_needed("Normal"_ustr)) {
          Result cpu = context().create_result(ResultType::Float3);
          cpu.allocate_texture(rdom, false, ResultStorageType::CPUImage);
          parallel_for(buf.size, [&](int2 t) {
            cpu.store_pixel(t, buf.normal[buf.idx(t.x, t.y)]);
          });
          if (context().use_gpu()) {
            Result g = cpu.upload_to_gpu(true);
            out.share_data(g);
            g.reset();
          }
          else {
            out.share_data(cpu);
          }
          cpu.reset();
        }
      }
    }
    if (const bNodeSocket *sock = find_out("Alpha")) {
      if (sock->is_available()) {
        Result &out = get_result("Alpha"_ustr);
        if (this->is_result_needed("Alpha"_ustr)) {
          Result cpu = context().create_result(ResultType::Float);
          cpu.allocate_texture(rdom, false, ResultStorageType::CPUImage);
          parallel_for(buf.size, [&](int2 t) {
            cpu.store_pixel(t, buf.alpha[buf.idx(t.x, t.y)]);
          });
          if (context().use_gpu()) {
            Result g = cpu.upload_to_gpu(true);
            out.share_data(g);
            g.reset();
          }
          else {
            out.share_data(cpu);
          }
          cpu.reset();
        }
      }
    }
    BundlePtr bundle = need_bundle ? Bundle::create() : BundlePtr();
    for (const int i : buf.attr_names.index_range()) {
      const std::string &name = buf.attr_names[i];
      const ResultType type = this->attribute_result_type(mesh, name);
      Result cpu = context().create_result(type);
      cpu.allocate_texture(rdom, false, ResultStorageType::CPUImage);
      parallel_for(buf.size, [&](const int2 texel) {
        const float4 value = buf.attrs[i][buf.idx(texel.x, texel.y)];
        switch (type) {
          case ResultType::Float:
            cpu.store_pixel(texel, value.x);
            break;
          case ResultType::Float3:
            cpu.store_pixel(texel, value.xyz());
            break;
          default:
            cpu.store_pixel(texel, Color(value.x * value.w, value.y * value.w, value.z * value.w, value.w));
            break;
        }
      });
      if (context().use_gpu()) {
        Result gpu = cpu.upload_to_gpu(true);
        this->publish_attribute(name, gpu, bundle);
        gpu.reset();
      }
      else {
        this->publish_attribute(name, cpu, bundle);
      }
      cpu.reset();
    }
    this->publish_bundle(std::move(bundle));
    this->allocate_default_remaining_outputs();
  }
};

static NodeOperation *get_compositor_operation(Context &ctx, const bNode &node)
{
  return new RasterizeGeometryOperation(ctx, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeRasterizeGeometry"_ustr);
  ntype.ui_name = "Rasterize Geometry";
  ntype.ui_description =
      "Rasterize mesh to image-space textures (GPU hardware raster + depth). "
      "Outputs Position, Normal, Alpha, and a Bundle of all mesh attributes.";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  ntype.updatefunc = node_update;
  ntype.register_operators = node_operators;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_rasterize_geometry_cc
