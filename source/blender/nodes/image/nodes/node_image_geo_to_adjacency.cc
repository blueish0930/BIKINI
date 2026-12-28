/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Image Process: Geometry to Adjacency — rasterizes UV islands and seam-crossing neighbor
 * adjacency maps (partner UV + tangent-frame rotation angle) into an Adjacency Bundle. */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

#include "BLI_array.hh"
#include "BLI_hash.hh"
#include "BLI_map.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"
#include "DNA_node_types.h"

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"

#include "COM_bundle_item.hh"
#include "COM_domain.hh"
#include "COM_input_descriptor.hh"
#include "COM_node_operation.hh"
#include "COM_result.hh"

#include "GPU_context.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "NOD_geometry_nodes_bundle_signature.hh"
#include "NOD_socket_declarations.hh"
#include "NOD_socket_declarations_geometry.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_geo_to_adjacency_cc {

using namespace blender::compositor;

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .structure_type(StructureType::Single)
      .compositor_realization_mode(CompositorInputRealizationMode::None)
      .description("Mesh geometry with a UV map to build cross-seam UV adjacency from");

  b.add_input<decl::String>("UV Map"_ustr)
      .default_value("UVMap")
      .structure_type(StructureType::Single)
      .description("Name of the Face Corner UV attribute (falls back to active UV map if empty)");

  b.add_input<decl::Int>("Padding"_ustr)
      .default_value(16)
      .min(1)
      .max(256)
      .structure_type(StructureType::Single)
      .description("Seam margin width in pixels around UV island boundaries");

  b.add_output<decl::Bundle>("Adjacency"_ustr)
      .create_signature([](const bNode & /*node*/) {
        BundleSignature sig;
        sig.add("AdjacencyUV", SOCK_VECTOR, NodeSocketInterfaceStructureType::Dynamic);
        sig.add("Mask", SOCK_FLOAT, NodeSocketInterfaceStructureType::Dynamic);
        sig.add("SeamMask", SOCK_FLOAT, NodeSocketInterfaceStructureType::Dynamic);
        sig.add("SeamAngle", SOCK_FLOAT, NodeSocketInterfaceStructureType::Dynamic);
        return sig;
      })
      .structure_type(StructureType::Single)
      .description(
          "Adjacency Bundle containing cross-seam partner UV lookup, tangent-frame seam rotation, "
          "and island/seam masks");

  b.add_output<decl::Float>("Mask"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("UV island coverage mask (1 inside islands, 0 outside)");

  b.add_output<decl::Float>("Seam Mask"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Mask of seam-margin pixels that map across a paired UV seam");
}

struct HalfEdgeUV {
  int vert_a = 0;
  int vert_b = 0;
  float2 uv_a;
  float2 uv_b;
  float2 inward_normal; /* Unit normal in UV space pointing into the face. */
};

struct BoundaryEdge {
  float2 uv_a;
  float2 uv_b;
  float2 outward_normal;
  bool has_partner = false;
  float2 partner_uv_a;
  float2 partner_uv_b;
  float2 partner_inward_normal;
  float seam_angle = 0.0f;
};

static inline float cross2(const float2 a, const float2 b)
{
  return a.x * b.y - a.y * b.x;
}

/* -------------------------------------------------------------------- */
/*  Standalone Cross-Cook GPU Result Cache                              */
/* -------------------------------------------------------------------- */

struct GeoToAdjacencyGPUCacheEntry {
  uint64_t key = 0;
  int2 res = int2(0);
  gpu::Texture *adj_tex = nullptr;
  gpu::Texture *mask_tex = nullptr;
  gpu::Texture *seam_mask_tex = nullptr;
  gpu::Texture *seam_angle_tex = nullptr;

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
    drop(adj_tex);
    drop(mask_tex);
    drop(seam_mask_tex);
    drop(seam_angle_tex);
    key = 0;
    res = int2(0);
  }
};

struct GeoToAdjacencyGPUCacheState {
  Map<int32_t, GeoToAdjacencyGPUCacheEntry> entries;
};

static GeoToAdjacencyGPUCacheState &geo_to_adjacency_gpu_cache()
{
  static GeoToAdjacencyGPUCacheState *state = new GeoToAdjacencyGPUCacheState();
  return *state;
}

static uint64_t compute_adjacency_cache_key(const Mesh *mesh,
                                            const StringRef uv_name,
                                            const int2 res,
                                            const int padding)
{
  uint64_t h = get_default_hash(res.x, res.y, padding, uv_name);
  if (!mesh || mesh->faces_num == 0 || mesh->corners_num == 0) {
    return get_default_hash(h, uint64_t(0xdeadbeefULL));
  }
  h = get_default_hash(h, mesh->verts_num, mesh->edges_num, mesh->faces_num, mesh->corners_num);
  const bke::AttributeAccessor attrs = mesh->attributes();
  std::string resolved_uv = std::string(uv_name);
  if (resolved_uv.empty() || !attrs.contains(resolved_uv)) {
    const StringRef active = mesh->active_uv_map_name();
    if (!active.is_empty() && attrs.contains(active)) {
      resolved_uv = std::string(active);
    }
  }
  h = get_default_hash(h, resolved_uv);
  const VArray<float2> uv_map = *attrs.lookup_or_default<float2>(
      resolved_uv, bke::AttrDomain::Corner, float2(0.0f));
  const int64_t n = uv_map.size();
  if (n > 0) {
    const int64_t stride = math::max<int64_t>(1, n / 2048);
    for (int64_t i = 0; i < n; i += stride) {
      const float2 uv = uv_map[i];
      h = get_default_hash(h, uv.x, uv.y);
    }
    const float2 uv_first = uv_map[0];
    const float2 uv_last = uv_map[n - 1];
    h = get_default_hash(h, uv_first.x, uv_first.y, uv_last.x, uv_last.y);
  }
  return h;
}

class GeoToAdjacencyOperation : public NodeOperation {
 public:
  GeoToAdjacencyOperation(Context &context, const bNode &node) : NodeOperation(context, node)
  {
    InputDescriptor &geo_desc = this->get_input_descriptor("Geometry"_ustr);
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
    const Domain domain = this->context().get_compositing_domain();
    const int2 res = math::max(domain.data_size, int2(1));
    const int padding = math::clamp(
        this->get_input("Padding"_ustr).get_single_value_default<int>(), 1, 256);
    std::string uv_name = this->get_input("UV Map"_ustr).get_single_value_default<std::string>();

    const Mesh *mesh = nullptr;
    const Result &geo_in = this->get_input("Geometry"_ustr);
    if (geo_in.type() == ResultType::Geometry && geo_in.is_allocated()) {
      if (const bke::GeometrySet *gs = geo_in.get_single_value<GeometryPtr>().get()) {
        mesh = gs->get_mesh();
      }
    }

    auto publish_results = [&](Result &adj_res,
                               Result &mask_res,
                               Result &seam_mask_res,
                               Result &seam_angle_res) {
      Result &bundle_out = this->get_result("Adjacency"_ustr);
      if (this->is_result_needed("Adjacency"_ustr)) {
        BundlePtr bundle = Bundle::create();
        auto add_item = [&](const StringRef key_str, Result &val) {
          if (const std::optional<BundleKey> key = BundleKey::from_str(key_str)) {
            bundle.ensure_mutable_inplace().add(
                *key, BundleItem::new_bundle_item_value(this->context(), val));
          }
        };
        add_item("AdjacencyUV", adj_res);
        add_item("Mask", mask_res);
        add_item("SeamMask", seam_mask_res);
        add_item("SeamAngle", seam_angle_res);
        bundle_out.allocate_single_value();
        bundle_out.set_single_value(std::move(bundle));
      }

      Result &mask_out = this->get_result("Mask"_ustr);
      if (this->is_result_needed("Mask"_ustr)) {
        mask_out.share_data(mask_res);
      }

      Result &seam_out = this->get_result("Seam Mask"_ustr);
      if (this->is_result_needed("Seam Mask"_ustr)) {
        seam_out.share_data(seam_mask_res);
      }
    };

    /* Fast path: reuse GPU-resident standalone Adjacency textures across frames when mesh UV
     * topology, resolution, and padding are unchanged (avoids ~200 ms/frame CPU rebuild + upload). */
    const bool use_gpu = this->context().use_gpu();
    const uint64_t gkey = use_gpu ? compute_adjacency_cache_key(mesh, uv_name, res, padding) : 0;
    if (use_gpu) {
      GeoToAdjacencyGPUCacheState &gcache = geo_to_adjacency_gpu_cache();
      GeoToAdjacencyGPUCacheEntry &centry = gcache.entries.lookup_or_add_default(
          this->node().identifier);
      if (centry.key == gkey && centry.res == res && centry.adj_tex && centry.mask_tex &&
          centry.seam_mask_tex && centry.seam_angle_tex)
      {
        auto share_from_cache = [&](ResultType rtype, gpu::Texture *src) -> Result {
          Result r = this->context().create_result(rtype, ResultPrecision::Full);
          r.share_data(src, nullptr);
          return r;
        };
        Result adj_res = share_from_cache(ResultType::Float3, centry.adj_tex);
        Result mask_res = share_from_cache(ResultType::Float, centry.mask_tex);
        Result seam_mask_res = share_from_cache(ResultType::Float, centry.seam_mask_tex);
        Result seam_angle_res = share_from_cache(ResultType::Float, centry.seam_angle_tex);

        publish_results(adj_res, mask_res, seam_mask_res, seam_angle_res);
        adj_res.reset();
        mask_res.reset();
        seam_mask_res.reset();
        seam_angle_res.reset();
        return;
      }
    }

    const int n_px = res.x * res.y;
    Array<float3> adj_buf(n_px, float3(0.0f));
    Array<float> mask_buf(n_px, 0.0f);
    Array<float> seam_mask_buf(n_px, 0.0f);
    Array<float> seam_angle_buf(n_px, 0.0f);

    if (mesh && mesh->faces_num > 0 && mesh->corners_num > 0) {
      const bke::AttributeAccessor attrs = mesh->attributes();
      if (uv_name.empty()) {
        uv_name = mesh->active_uv_map_name();
      }
      VArray<float2> uv_map = *attrs.lookup_or_default<float2>(
          uv_name, bke::AttrDomain::Corner, float2(0.0f));
      if (!attrs.contains(uv_name)) {
        const StringRef active = mesh->active_uv_map_name();
        if (!active.is_empty() && attrs.contains(active)) {
          uv_map = *attrs.lookup_or_default<float2>(active, bke::AttrDomain::Corner, float2(0.0f));
        }
      }

      const OffsetIndices<int> faces = mesh->faces();
      const Span<int> corner_verts = mesh->corner_verts();
      const Span<int> corner_edges = mesh->corner_edges();
      const Span<int3> corner_tris = mesh->corner_tris();

      /* 1. Rasterize UV triangles into island Mask. */
      for (const int3 &tri : corner_tris) {
        const float2 p0 = uv_map[tri.x] * float2(res);
        const float2 p1 = uv_map[tri.y] * float2(res);
        const float2 p2 = uv_map[tri.z] * float2(res);
        const float area = cross2(p1 - p0, p2 - p0);
        if (std::abs(area) < 1e-8f) {
          continue;
        }
        const int min_x = math::clamp(
            int(std::floor(math::min(p0.x, math::min(p1.x, p2.x)))), 0, res.x - 1);
        const int max_x = math::clamp(
            int(std::ceil(math::max(p0.x, math::max(p1.x, p2.x)))), 0, res.x - 1);
        const int min_y = math::clamp(
            int(std::floor(math::min(p0.y, math::min(p1.y, p2.y)))), 0, res.y - 1);
        const int max_y = math::clamp(
            int(std::ceil(math::max(p0.y, math::max(p1.y, p2.y)))), 0, res.y - 1);
        const float inv_area = 1.0f / area;
        for (int y = min_y; y <= max_y; y++) {
          for (int x = min_x; x <= max_x; x++) {
            const float2 p(float(x) + 0.5f, float(y) + 0.5f);
            const float w0 = cross2(p1 - p0, p - p0) * inv_area;
            const float w1 = cross2(p2 - p1, p - p1) * inv_area;
            const float w2 = cross2(p0 - p2, p - p2) * inv_area;
            if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f) {
              mask_buf[y * res.x + x] = 1.0f;
            }
          }
        }
      }

      /* 2. Collect mesh edges -> incident UV half-edges and detect UV seams / boundaries. */
      Map<int, Vector<HalfEdgeUV, 2>> edge_map;
      edge_map.reserve(mesh->edges_num);
      for (const int f : faces.index_range()) {
        const IndexRange face = faces[f];
        if (face.size() < 3) {
          continue;
        }
        float2 centroid(0.0f);
        for (const int c : face) {
          centroid += uv_map[c];
        }
        centroid /= float(face.size());

        for (int li = 0; li < face.size(); li++) {
          const int c0 = face[li];
          const int c1 = face[(li + 1) % face.size()];
          const int edge_idx = corner_edges[c0];
          const float2 uv0 = uv_map[c0];
          const float2 uv1 = uv_map[c1];
          const float2 d = uv1 - uv0;
          const float len = math::length(d);
          if (len < 1e-8f) {
            continue;
          }
          float2 n(-d.y / len, d.x / len);
          if (math::dot(n, centroid - (uv0 + uv1) * 0.5f) < 0.0f) {
            n = -n;
          }
          HalfEdgeUV he;
          he.vert_a = corner_verts[c0];
          he.vert_b = corner_verts[c1];
          he.uv_a = uv0;
          he.uv_b = uv1;
          he.inward_normal = n;
          edge_map.lookup_or_add_default(edge_idx).append(he);
        }
      }

      Vector<BoundaryEdge> boundary_edges;
      for (const auto &item : edge_map.items()) {
        const Span<HalfEdgeUV> hes = item.value;
        if (hes.size() == 1) {
          BoundaryEdge be;
          be.uv_a = hes[0].uv_a;
          be.uv_b = hes[0].uv_b;
          be.outward_normal = -hes[0].inward_normal;
          be.has_partner = false;
          boundary_edges.append(be);
        }
        else if (hes.size() == 2) {
          const HalfEdgeUV &h0 = hes[0];
          const HalfEdgeUV &h1 = hes[1];
          /* Align partner endpoints to match shared 3D vertex IDs. */
          const bool same_dir = (h0.vert_a == h1.vert_a);
          const float2 p1_a = same_dir ? h1.uv_a : h1.uv_b;
          const float2 p1_b = same_dir ? h1.uv_b : h1.uv_a;
          const bool is_seam = (math::length_squared(h0.uv_a - p1_a) > 1e-9f) ||
                               (math::length_squared(h0.uv_b - p1_b) > 1e-9f);
          if (!is_seam) {
            continue;
          }
          const float2 dir0 = math::normalize(h0.uv_b - h0.uv_a);
          const float2 dir1 = math::normalize(p1_b - p1_a);
          const float angle_0_to_1 = std::atan2(cross2(dir0, dir1), math::dot(dir0, dir1));

          BoundaryEdge be0;
          be0.uv_a = h0.uv_a;
          be0.uv_b = h0.uv_b;
          be0.outward_normal = -h0.inward_normal;
          be0.has_partner = true;
          be0.partner_uv_a = p1_a;
          be0.partner_uv_b = p1_b;
          be0.partner_inward_normal = h1.inward_normal;
          be0.seam_angle = angle_0_to_1;
          boundary_edges.append(be0);

          BoundaryEdge be1;
          be1.uv_a = p1_a;
          be1.uv_b = p1_b;
          be1.outward_normal = -h1.inward_normal;
          be1.has_partner = true;
          be1.partner_uv_a = h0.uv_a;
          be1.partner_uv_b = h0.uv_b;
          be1.partner_inward_normal = h0.inward_normal;
          be1.seam_angle = -angle_0_to_1;
          boundary_edges.append(be1);
        }
      }

      /* 3. Fill interior pixels with identity UV mapping. */
      const float2 inv_res(1.0f / float(res.x), 1.0f / float(res.y));
      threading::parallel_for(IndexRange(res.y), 32, [&](const IndexRange y_range) {
        for (const int y : y_range) {
          for (int x = 0; x < res.x; x++) {
            const int idx = y * res.x + x;
            if (mask_buf[idx] > 0.5f) {
              adj_buf[idx] = float3(
                  (float(x) + 0.5f) * inv_res.x, (float(y) + 0.5f) * inv_res.y, 0.0f);
            }
          }
        }
      });

      /* 4. Rasterize seam/boundary margin pixels within Padding radius. */
      Array<float> best_dist_sq(n_px, std::numeric_limits<float>::max());
      const float max_dist_px_sq = float(padding * padding);

      for (const BoundaryEdge &be : boundary_edges) {
        const float2 a_px = be.uv_a * float2(res);
        const float2 b_px = be.uv_b * float2(res);
        const float2 ab_px = b_px - a_px;
        const float ab_len_sq = math::length_squared(ab_px);
        if (ab_len_sq < 1e-8f) {
          continue;
        }
        const float edge_uv_len = math::max(math::length(be.uv_b - be.uv_a), 1e-6f);
        const float partner_uv_len = be.has_partner ?
                                         math::max(math::length(be.partner_uv_b - be.partner_uv_a),
                                                   1e-6f) :
                                         edge_uv_len;
        const float uv_scale_ratio = math::clamp(partner_uv_len / edge_uv_len, 0.25f, 4.0f);

        const int min_x = math::clamp(int(std::floor(math::min(a_px.x, b_px.x))) - padding, 0, res.x - 1);
        const int max_x = math::clamp(int(std::ceil(math::max(a_px.x, b_px.x))) + padding, 0, res.x - 1);
        const int min_y = math::clamp(int(std::floor(math::min(a_px.y, b_px.y))) - padding, 0, res.y - 1);
        const int max_y = math::clamp(int(std::ceil(math::max(a_px.y, b_px.y))) + padding, 0, res.y - 1);

        for (int y = min_y; y <= max_y; y++) {
          for (int x = min_x; x <= max_x; x++) {
            const int idx = y * res.x + x;
            if (mask_buf[idx] > 0.5f) {
              continue;
            }
            const float2 p_px(float(x) + 0.5f, float(y) + 0.5f);
            const float t = math::clamp(math::dot(p_px - a_px, ab_px) / ab_len_sq, 0.0f, 1.0f);
            const float2 closest_px = a_px + ab_px * t;
            const float dist_sq = math::length_squared(p_px - closest_px);
            if (dist_sq > max_dist_px_sq || dist_sq >= best_dist_sq[idx]) {
              continue;
            }
            best_dist_sq[idx] = dist_sq;
            const float2 closest_uv = math::interpolate(be.uv_a, be.uv_b, t);
            if (be.has_partner) {
              const float perp_uv = math::length((p_px - closest_px) * inv_res) * uv_scale_ratio;
              const float2 partner_base = math::interpolate(be.partner_uv_a, be.partner_uv_b, t);
              const float2 partner_uv = math::clamp(
                  partner_base + be.partner_inward_normal * perp_uv, float2(0.0f), float2(1.0f));
              adj_buf[idx] = float3(partner_uv.x, partner_uv.y, 0.0f);
              seam_mask_buf[idx] = 1.0f;
              seam_angle_buf[idx] = be.seam_angle;
            }
            else {
              adj_buf[idx] = float3(closest_uv.x, closest_uv.y, 0.0f);
              seam_mask_buf[idx] = 0.5f;
              seam_angle_buf[idx] = 0.0f;
            }
          }
        }
      }
    }

    auto upload_float3 = [&](const Span<float3> data) -> Result {
      Result r = this->context().create_result(ResultType::Float3, ResultPrecision::Full);
      if (this->context().use_gpu()) {
        r.allocate_texture(domain, true, ResultStorageType::GPUImage);
        if (r.gpu_texture()) {
          Array<float4> padded(data.size());
          threading::parallel_for(data.index_range(), 16384, [&](const IndexRange range) {
            for (const int64_t i : range) {
              padded[i] = float4(data[i].x, data[i].y, data[i].z, 1.0f);
            }
          });
          GPU_texture_update(r.gpu_texture(), GPU_DATA_FLOAT, padded.data());
        }
      }
      else {
        r.allocate_texture(domain, false, ResultStorageType::CPUImage);
        std::memcpy(r.cpu_data_for_write().data(), data.data(), data.size_in_bytes());
      }
      return r;
    };

    auto upload_float = [&](const Span<float> data) -> Result {
      Result r = this->context().create_result(ResultType::Float, ResultPrecision::Full);
      if (this->context().use_gpu()) {
        r.allocate_texture(domain, true, ResultStorageType::GPUImage);
        if (r.gpu_texture()) {
          GPU_texture_update(r.gpu_texture(), GPU_DATA_FLOAT, data.data());
        }
      }
      else {
        r.allocate_texture(domain, false, ResultStorageType::CPUImage);
        std::memcpy(r.cpu_data_for_write().data(), data.data(), data.size_in_bytes());
      }
      return r;
    };

    Result adj_res = upload_float3(adj_buf);
    Result mask_res = upload_float(mask_buf);
    Result seam_mask_res = upload_float(seam_mask_buf);
    Result seam_angle_res = upload_float(seam_angle_buf);

    /* Store standalone GPU copies into cross-cook cache for instant reuse on subsequent frames. */
    if (use_gpu) {
      GeoToAdjacencyGPUCacheState &gcache = geo_to_adjacency_gpu_cache();
      GeoToAdjacencyGPUCacheEntry &centry = gcache.entries.lookup_or_add_default(
          this->node().identifier);
      centry.release();
      const eGPUTextureUsage usage = GPU_TEXTURE_USAGE_SHADER_READ |
                                     GPU_TEXTURE_USAGE_ATTACHMENT;
      auto clone_standalone = [&](gpu::Texture *src) -> gpu::Texture * {
        if (!src) {
          return nullptr;
        }
        gpu::Texture *dst = GPU_texture_create_2d(
            "gte_adj_cache", res.x, res.y, 1, GPU_texture_format(src), usage, nullptr);
        if (dst) {
          GPU_texture_copy(dst, src);
        }
        return dst;
      };
      centry.key = gkey;
      centry.res = res;
      centry.adj_tex = clone_standalone(adj_res.gpu_texture());
      centry.mask_tex = clone_standalone(mask_res.gpu_texture());
      centry.seam_mask_tex = clone_standalone(seam_mask_res.gpu_texture());
      centry.seam_angle_tex = clone_standalone(seam_angle_res.gpu_texture());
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

    publish_results(adj_res, mask_res, seam_mask_res, seam_angle_res);

    adj_res.reset();
    mask_res.reset();
    seam_mask_res.reset();
    seam_angle_res.reset();
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new GeoToAdjacencyOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeGeoToAdjacency"_ustr);
  ntype.ui_name = "Geometry to Adjacency";
  ntype.ui_description =
      "Build cross-seam UV adjacency maps (partner UV lookup and seam tangent-frame rotation) "
      "from mesh geometry into an Adjacency Bundle";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

void free_session_caches()
{
  GeoToAdjacencyGPUCacheState &gcache = geo_to_adjacency_gpu_cache();
  for (GeoToAdjacencyGPUCacheEntry &entry : gcache.entries.values()) {
    entry.release();
  }
  gcache.entries.clear();
}

}  // namespace blender::nodes::node_image_geo_to_adjacency_cc
