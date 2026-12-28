/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "NOD_image_geometry_cache.hh"

#include <cfloat>
#include <cstring>
#include <list>
#include <mutex>

#include "BLI_array.hh"
#include "BLI_color.hh"
#include "BLI_color_types.hh"
#include "BLI_hash.hh"
#include "BLI_listbase.hh"
#include "BLI_math_base.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion_types.hh"
#include "BLI_math_vector.hh"
#include "BLI_set.hh"
#include "BLI_string_ref.hh"

#include "MEM_guardedalloc.h"

#include "DNA_ID.h"
#include "DNA_camera_types.h"
#include "DNA_collection_types.h"
#include "DNA_color_types.h"
#include "DNA_curves_types.h"
#include "DNA_mesh_types.h"
#include "DNA_modifier_types.h"
#include "DNA_node_types.h"
#include "DNA_object_types.h"
#include "DNA_pointcloud_types.h"
#include "DNA_scene_types.h"

#include "BKE_attribute.hh"
#include "BKE_camera.h"
#include "BKE_collection.hh"
#include "BKE_curves.hh"
#include "BKE_geometry_set.hh"
#include "BKE_instances.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_runtime.hh"
#include "BKE_mesh_wrapper.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"
#include "BKE_object.hh"
#include "BKE_pointcloud.hh"
#include "BKE_scene.hh"

#include "DEG_depsgraph_query.hh"

#include "GPU_context.hh"
#include "GPU_index_buffer.hh"
#include "GPU_vertex_buffer.hh"
#include "GPU_vertex_format.hh"

namespace blender::nodes::image_geometry_cache {

/* -------------------------------------------------------------------- */
/** \name Hash Helpers
 * \{ */

static inline uint64_t fnv1a_init()
{
  return 14695981039346656037ULL;
}

static inline uint64_t hash_combine_u64(uint64_t h, const uint64_t v)
{
  h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  return h;
}

static inline uint64_t hash_bytes(uint64_t h, const void *data, const size_t size)
{
  if (!data || size == 0) {
    return h;
  }
  const uint8_t *bytes = static_cast<const uint8_t *>(data);
  /* Process 8 bytes at a time for speed on large geometry buffers. */
  size_t i = 0;
  for (; i + 8 <= size; i += 8) {
    uint64_t chunk = 0;
    std::memcpy(&chunk, bytes + i, sizeof(uint64_t));
    h = hash_combine_u64(h, chunk);
  }
  for (; i < size; i++) {
    h ^= uint64_t(bytes[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

template<typename T> static inline uint64_t hash_pod(uint64_t h, const T &val)
{
  return hash_bytes(h, &val, sizeof(T));
}

template<typename T> static inline uint64_t hash_span_sampled(uint64_t h, const Span<T> span)
{
  h = hash_combine_u64(h, uint64_t(span.size()));
  if (span.is_empty()) {
    return h;
  }
  /* Full hash up to 8192 elements; strided + head/tail hash for huge meshes to stay < 0.2 ms. */
  const int64_t n = span.size();
  if (n <= 8192) {
    return hash_bytes(h, span.data(), size_t(n) * sizeof(T));
  }
  const int64_t stride = math::max<int64_t>(1, n / 4096);
  for (int64_t i = 0; i < n; i += stride) {
    h = hash_pod(h, span[i]);
  }
  h = hash_pod(h, span.first());
  h = hash_pod(h, span.last());
  return h;
}

static uint64_t hash_socket_default(uint64_t h, const bNodeSocket &sock)
{
  h = hash_combine_u64(h, uint64_t(sock.type));
  if (!sock.default_value) {
    return h;
  }
  switch (eNodeSocketDatatype(sock.type)) {
    case SOCK_FLOAT:
      return hash_pod(h, sock.default_value_typed<bNodeSocketValueFloat>()->value);
    case SOCK_INT:
      return hash_pod(h, sock.default_value_typed<bNodeSocketValueInt>()->value);
    case SOCK_BOOLEAN:
      return hash_pod(h, sock.default_value_typed<bNodeSocketValueBoolean>()->value);
    case SOCK_VECTOR:
      return hash_bytes(
          h, sock.default_value_typed<bNodeSocketValueVector>()->value, sizeof(float[4]));
    case SOCK_INT_VECTOR:
      return hash_bytes(
          h, sock.default_value_typed<bNodeSocketValueIntVector>()->value, sizeof(int[3]));
    case SOCK_RGBA:
      return hash_bytes(
          h, sock.default_value_typed<bNodeSocketValueRGBA>()->value, sizeof(float[4]));
    case SOCK_ROTATION:
      return hash_bytes(
          h, sock.default_value_typed<bNodeSocketValueRotation>()->value_euler, sizeof(float[3]));
    case SOCK_STRING: {
      const char *str = sock.default_value_typed<bNodeSocketValueString>()->value;
      return hash_bytes(h, str, std::strlen(str));
    }
    case SOCK_MENU:
      return hash_pod(h, sock.default_value_typed<bNodeSocketValueMenu>()->value);
    case SOCK_OBJECT: {
      const Object *ob = sock.default_value_typed<bNodeSocketValueObject>()->value;
      return hash_combine_u64(h, ob ? uint64_t(ob->id.session_uid) : 0ULL);
    }
    case SOCK_COLLECTION: {
      const Collection *col = sock.default_value_typed<bNodeSocketValueCollection>()->value;
      return hash_combine_u64(h, col ? uint64_t(col->id.session_uid) : 0ULL);
    }
    case SOCK_IMAGE: {
      const Image *ima = sock.default_value_typed<bNodeSocketValueImage>()->value;
      return hash_combine_u64(h, ima ? uint64_t(ima->id.session_uid) : 0ULL);
    }
    default:
      return h;
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Unified ImageCameraData
 * \{ */

uint64_t ImageCameraData::hash() const
{
  uint64_t h = fnv1a_init();
  h = hash_pod(h, view_matrix);
  h = hash_pod(h, proj_matrix);
  h = hash_pod(h, near_clip);
  h = hash_pod(h, far_clip);
  h = hash_pod(h, resolution);
  h = hash_pod(h, is_ortho);
  h = hash_pod(h, is_image_space);
  return h;
}

static float4x4 make_ortho_matrix(const float left,
                                  const float right,
                                  const float bottom,
                                  const float top,
                                  const float near_clip,
                                  const float far_clip)
{
  float4x4 m = float4x4::identity();
  const float dx = right - left;
  const float dy = top - bottom;
  const float dz = far_clip - near_clip;
  if (math::abs(dx) > 1e-8f) {
    m[0][0] = 2.0f / dx;
    m[3][0] = -(right + left) / dx;
  }
  if (math::abs(dy) > 1e-8f) {
    m[1][1] = 2.0f / dy;
    m[3][1] = -(top + bottom) / dy;
  }
  if (math::abs(dz) > 1e-8f) {
    m[2][2] = -2.0f / dz;
    m[3][2] = -(far_clip + near_clip) / dz;
  }
  return m;
}

ImageCameraData image_camera_ortho_image_space(const int2 resolution,
                                               const float near_clip,
                                               const float far_clip)
{
  ImageCameraData cam;
  cam.resolution = math::max(resolution, int2(1));
  cam.near_clip = near_clip;
  cam.far_clip = far_clip;
  cam.is_ortho = true;
  cam.is_image_space = true;
  cam.view_matrix = float4x4::identity();
  cam.proj_matrix = make_ortho_matrix(-1.0f, 1.0f, -1.0f, 1.0f, near_clip, far_clip);
  cam.view_proj_matrix = cam.proj_matrix * cam.view_matrix;
  cam.inv_view_proj_matrix = math::invert(cam.view_proj_matrix);
  cam.camera_pos = float3(0.0f, 0.0f, 0.0f);
  cam.camera_forward = float3(0.0f, 0.0f, -1.0f);
  return cam;
}

ImageCameraData image_camera_ortho_unit_square(const int2 resolution,
                                               const float near_clip,
                                               const float far_clip)
{
  ImageCameraData cam;
  cam.resolution = math::max(resolution, int2(1));
  cam.near_clip = near_clip;
  cam.far_clip = far_clip;
  cam.is_ortho = true;
  cam.is_image_space = true;
  cam.view_matrix = float4x4::identity();
  cam.proj_matrix = make_ortho_matrix(0.0f, 1.0f, 0.0f, 1.0f, near_clip, far_clip);
  cam.view_proj_matrix = cam.proj_matrix * cam.view_matrix;
  cam.inv_view_proj_matrix = math::invert(cam.view_proj_matrix);
  cam.camera_pos = float3(0.5f, 0.5f, 0.0f);
  cam.camera_forward = float3(0.0f, 0.0f, -1.0f);
  return cam;
}

ImageCameraData image_camera_from_object(const Object *camera_ob,
                                         const int2 resolution,
                                         const Depsgraph *depsgraph)
{
  const int2 res = math::max(resolution, int2(1));
  if (!camera_ob || camera_ob->type != OB_CAMERA || !camera_ob->data) {
    return image_camera_ortho_image_space(res);
  }

  const Object *cam_eval = depsgraph ? DEG_get_evaluated(depsgraph, camera_ob) : camera_ob;
  if (!cam_eval || cam_eval->type != OB_CAMERA || !cam_eval->data) {
    cam_eval = camera_ob;
  }

  CameraParams params;
  BKE_camera_params_init(&params);
  BKE_camera_params_from_object(&params, cam_eval);
  BKE_camera_params_compute_viewplane(&params, res.x, res.y, 1.0f, 1.0f);
  BKE_camera_params_compute_matrix(&params);

  float4x4 cam_mat = cam_eval->object_to_world();
  /* Normalize basis columns (matches normalize_m4) while keeping camera location intact. */
  for (int col = 0; col < 3; col++) {
    const float3 axis = math::normalize(float3(cam_mat[col].x, cam_mat[col].y, cam_mat[col].z));
    cam_mat[col] = float4(axis, 0.0f);
  }
  const float4x4 view_mat = math::invert(cam_mat);

  ImageCameraData cam;
  cam.resolution = res;
  cam.view_matrix = view_mat;
  cam.proj_matrix = float4x4(params.winmat);
  cam.view_proj_matrix = cam.proj_matrix * cam.view_matrix;
  cam.inv_view_proj_matrix = math::invert(cam.view_proj_matrix);
  cam.near_clip = params.clip_start;
  cam.far_clip = params.clip_end;
  cam.is_ortho = params.is_ortho;
  cam.is_image_space = false;
  cam.camera_pos = float3(cam_mat[3][0], cam_mat[3][1], cam_mat[3][2]);
  cam.camera_forward = -math::normalize(float3(cam_mat[2][0], cam_mat[2][1], cam_mat[2][2]));
  return cam;
}

ImageCameraData image_camera_ortho_bounds(const float3 &bounds_min,
                                          const float3 &bounds_max,
                                          const float3 &view_dir,
                                          const float3 &up_dir,
                                          const int2 resolution,
                                          const float padding,
                                          const int fit_mode)
{
  const int2 res = math::max(resolution, int2(1));
  const float3 center = (bounds_min + bounds_max) * 0.5f;

  float3 forward = math::normalize(view_dir);
  if (math::length_squared(forward) < 1e-12f) {
    forward = float3(0.0f, 0.0f, -1.0f);
  }
  float3 up = math::normalize(up_dir);
  if (math::length_squared(up) < 1e-12f || math::abs(math::dot(forward, up)) > 0.999f) {
    up = (math::abs(forward.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) : float3(0.0f, 1.0f, 0.0f);
  }
  const float3 right = math::normalize(math::cross(forward, up));
  const float3 true_up = math::normalize(math::cross(right, forward));

  /* Camera basis: +X = right, +Y = true_up, -Z = forward (OpenGL/Blender camera convention). */
  float4x4 cam_to_world = float4x4::identity();
  cam_to_world[0] = float4(right, 0.0f);
  cam_to_world[1] = float4(true_up, 0.0f);
  cam_to_world[2] = float4(-forward, 0.0f);
  cam_to_world[3] = float4(center, 1.0f);
  const float4x4 view_mat = math::invert(cam_to_world);

  /* Project the 8 bounding box corners into view space to compute exact ortho extents. */
  float3 vmin(FLT_MAX);
  float3 vmax(-FLT_MAX);
  for (int i = 0; i < 8; i++) {
    const float3 corner((i & 1) ? bounds_max.x : bounds_min.x,
                        (i & 2) ? bounds_max.y : bounds_min.y,
                        (i & 4) ? bounds_max.z : bounds_min.z);
    const float3 v = math::transform_point(view_mat, corner);
    vmin = math::min(vmin, v);
    vmax = math::max(vmax, v);
  }

  const float pad = math::max(padding, 1.0f);
  float half_w = math::max((vmax.x - vmin.x) * 0.5f * pad, 1e-4f);
  float half_h = math::max((vmax.y - vmin.y) * 0.5f * pad, 1e-4f);
  const float aspect = float(res.x) / float(res.y);

  if (fit_mode == 0) {
    /* Fit Uniform: preserve aspect ratio, entire bbox fits inside frame. */
    if (half_w / half_h < aspect) {
      half_w = half_h * aspect;
    }
    else {
      half_h = half_w / aspect;
    }
  }
  else if (fit_mode == 2) {
    /* Fit X */
    half_h = half_w / aspect;
  }
  else if (fit_mode == 3) {
    /* Fit Y */
    half_w = half_h * aspect;
  }
  /* fit_mode == 1: Stretch / Fill independently using half_w and half_h as-is. */

  const float z_extent = math::max((vmax.z - vmin.z) * 0.5f * pad, 0.5f);
  const float near_clip = -vmax.z - z_extent;
  const float far_clip = -vmin.z + z_extent;

  ImageCameraData cam;
  cam.resolution = res;
  cam.view_matrix = view_mat;
  cam.proj_matrix = make_ortho_matrix(-half_w, half_w, -half_h, half_h, near_clip, far_clip);
  cam.view_proj_matrix = cam.proj_matrix * cam.view_matrix;
  cam.inv_view_proj_matrix = math::invert(cam.view_proj_matrix);
  cam.near_clip = near_clip;
  cam.far_clip = far_clip;
  cam.is_ortho = true;
  cam.is_image_space = false;
  cam.camera_pos = center - forward * (-near_clip);
  cam.camera_forward = forward;
  return cam;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Content Hashing Implementation
 * \{ */

static uint64_t hash_node_storage(uint64_t h, const bNode &node)
{
  if (!node.storage) {
    return h;
  }
  const StringRef idname(node.idname);
  if (idname == "FunctionNodeInputString") {
    const auto *s = static_cast<const NodeInputString *>(node.storage);
    if (s->string) {
      h = hash_bytes(h, s->string, std::strlen(s->string));
    }
    return h;
  }
  if (idname == "ShaderNodeValToRGB") {
    const auto *coba = static_cast<const ColorBand *>(node.storage);
    h = hash_pod(h, coba->tot);
    h = hash_pod(h, coba->ipotype);
    h = hash_pod(h, coba->ipotype_hue);
    h = hash_pod(h, coba->color_mode);
    const int max_tot = int(sizeof(coba->data) / sizeof(coba->data[0]));
    const int tot = math::clamp(int(coba->tot), 0, max_tot);
    h = hash_bytes(h, coba->data, size_t(tot) * sizeof(CBData));
    return h;
  }
  if (ELEM(idname, "ShaderNodeFloatCurve", "ShaderNodeVectorCurve", "ShaderNodeRGBCurve")) {
    const auto *cm = static_cast<const CurveMapping *>(node.storage);
    h = hash_pod(h, cm->flag);
    h = hash_pod(h, cm->curr);
    h = hash_pod(h, cm->clipr);
    for (int i = 0; i < CM_TOT; i++) {
      const CurveMap &map = cm->cm[i];
      h = hash_pod(h, map.totpoint);
      if (map.curve && map.totpoint > 0) {
        h = hash_bytes(h, map.curve, size_t(map.totpoint) * sizeof(CurveMapPoint));
      }
    }
    return h;
  }
  /* Generic POD storage fallback (covers NodeInputInt/Bool/Vector/Color/Rotation,
   * NodeGeometryStoreNamedAttribute, Noise/Voronoi/Math storage structs, etc.). */
  const size_t storage_len = MEM_allocN_len(node.storage);
  if (storage_len > 0 && storage_len <= 4096) {
    h = hash_bytes(h, node.storage, storage_len);
  }
  return h;
}

static uint64_t compute_node_tree_content_hash_rec(const bNodeTree &tree, Set<uint> &visited)
{
  uint64_t h = fnv1a_init();
  h = hash_combine_u64(h, uint64_t(tree.id.session_uid));
  if (!visited.add(tree.id.session_uid)) {
    return h;
  }
  tree.ensure_topology_cache();
  tree.ensure_interface_cache();

  h = hash_combine_u64(h, uint64_t(tree.interface_inputs().size()));
  for (const bNodeTreeInterfaceSocket *sock : tree.interface_inputs()) {
    if (!sock) {
      continue;
    }
    if (sock->identifier) {
      h = hash_bytes(h, sock->identifier, std::strlen(sock->identifier));
    }
    if (sock->socket_type) {
      h = hash_bytes(h, sock->socket_type, std::strlen(sock->socket_type));
    }
  }

  const Span<const bNode *> nodes = tree.all_nodes();
  h = hash_combine_u64(h, uint64_t(nodes.size()));
  for (const bNode *node : nodes) {
    if (!node) {
      continue;
    }
    h = hash_combine_u64(h, uint64_t(node->identifier));
    h = hash_bytes(h, node->idname, std::strlen(node->idname));
    h = hash_combine_u64(h, uint64_t(node->flag));
    h = hash_combine_u64(h, uint64_t(node->custom1));
    h = hash_combine_u64(h, uint64_t(node->custom2));
    h = hash_node_storage(h, *node);
    if (node->id) {
      h = hash_combine_u64(h, uint64_t(node->id->session_uid));
      if (GS(node->id->name) == ID_NT && node->id != &tree.id) {
        const bNodeTree &sub = *reinterpret_cast<const bNodeTree *>(node->id);
        h = hash_combine_u64(h, compute_node_tree_content_hash_rec(sub, visited));
      }
    }
    for (const bNodeSocket *sock : node->input_sockets()) {
      if (sock && !sock->is_directly_linked()) {
        h = hash_socket_default(h, *sock);
      }
    }
    for (const bNodeSocket *sock : node->output_sockets()) {
      if (sock && sock->default_value) {
        h = hash_socket_default(h, *sock);
      }
    }
  }

  const Span<const bNodeLink *> links = tree.all_links();
  h = hash_combine_u64(h, uint64_t(links.size()));
  for (const bNodeLink *link : links) {
    if (!link || !link->is_used() || link->is_muted()) {
      continue;
    }
    if (link->fromnode) {
      h = hash_combine_u64(h, uint64_t(link->fromnode->identifier));
    }
    if (link->tonode) {
      h = hash_combine_u64(h, uint64_t(link->tonode->identifier));
    }
    if (link->fromsock) {
      h = hash_bytes(h, link->fromsock->identifier, std::strlen(link->fromsock->identifier));
    }
    if (link->tosock) {
      h = hash_bytes(h, link->tosock->identifier, std::strlen(link->tosock->identifier));
    }
  }

  return h;
}

uint64_t compute_node_tree_content_hash(const bNodeTree &tree)
{
  Set<uint> visited;
  return compute_node_tree_content_hash_rec(tree, visited);
}

uint64_t compute_host_node_inputs_hash(const bNode &host_node)
{
  uint64_t h = fnv1a_init();
  h = hash_combine_u64(h, uint64_t(host_node.identifier));
  h = hash_combine_u64(h, uint64_t(host_node.custom1));
  h = hash_combine_u64(h, uint64_t(host_node.custom2));
  for (const bNodeSocket *sock : host_node.input_sockets()) {
    if (!sock || !sock->is_available()) {
      continue;
    }
    h = hash_bytes(h, sock->identifier, std::strlen(sock->identifier));
    h = hash_socket_default(h, *sock);
  }
  return h;
}

static uint64_t hash_object_state(uint64_t h, const Object *ob, const Depsgraph *depsgraph)
{
  if (!ob) {
    return hash_combine_u64(h, 0ULL);
  }
  const Object *eval_ob = depsgraph ? DEG_get_evaluated(depsgraph, ob) : ob;
  if (!eval_ob) {
    eval_ob = ob;
  }
  h = hash_combine_u64(h, uint64_t(eval_ob->id.session_uid));
  h = hash_combine_u64(h, uint64_t(eval_ob->type));
  h = hash_pod(h, eval_ob->object_to_world());
  h = hash_combine_u64(h, uint64_t(eval_ob->visibility_flag));
  /* Hash modifier stack (including Subsurf levels/flags) so adding/editing modifiers invalidates
   * cached geometry even when GPU Subdivision wraps the base mesh. */
  for (const ModifierData &md : ob->modifiers) {
    h = hash_combine_u64(h, uint64_t(md.type));
    h = hash_combine_u64(h, uint64_t(md.mode));
    h = hash_bytes(h, md.name, std::strlen(md.name));
    if (md.type == eModifierType_Subsurf) {
      const auto &smd = reinterpret_cast<const SubsurfModifierData &>(md);
      h = hash_combine_u64(h, uint64_t(smd.levels));
      h = hash_combine_u64(h, uint64_t(smd.renderLevels));
      h = hash_combine_u64(h, uint64_t(smd.flags));
      h = hash_combine_u64(h, uint64_t(smd.subdivType));
    }
  }
  if (eval_ob->type == OB_MESH) {
    if (const Mesh *mesh = BKE_object_get_evaluated_mesh(eval_ob)) {
      const Mesh *subd = BKE_mesh_wrapper_ensure_subdivision(mesh);
      h = hash_combine_u64(h, compute_mesh_hash(subd ? *subd : *mesh));
    }
    else if (const Mesh *orig_mesh = id_cast<const Mesh *>(eval_ob->data)) {
      h = hash_combine_u64(h, compute_mesh_hash(*orig_mesh));
    }
  }
  else if (eval_ob->runtime && eval_ob->runtime->geometry_set_eval) {
    h = hash_combine_u64(h, compute_geometry_hash(*eval_ob->runtime->geometry_set_eval));
  }
  return h;
}

static uint64_t hash_collection_state(uint64_t h,
                                      const Collection *col,
                                      const Depsgraph *depsgraph)
{
  if (!col) {
    return hash_combine_u64(h, 0ULL);
  }
  h = hash_combine_u64(h, uint64_t(col->id.session_uid));
  FOREACH_COLLECTION_OBJECT_RECURSIVE_BEGIN (const_cast<Collection *>(col), ob) {
    h = hash_object_state(h, ob, depsgraph);
  }
  FOREACH_COLLECTION_OBJECT_RECURSIVE_END;
  return h;
}

uint64_t compute_scene_deps_hash(const Scene *scene,
                                 const Depsgraph *depsgraph,
                                 const bNodeTree *geo_tree,
                                 const Object *explicit_object,
                                 const Collection *explicit_collection)
{
  uint64_t h = fnv1a_init();
  if (scene) {
    h = hash_combine_u64(h, uint64_t(scene->id.session_uid));
    const float ctime = BKE_scene_ctime_get(scene);
    h = hash_pod(h, ctime);
  }
  if (explicit_object) {
    h = hash_object_state(h, explicit_object, depsgraph);
  }
  if (explicit_collection) {
    h = hash_collection_state(h, explicit_collection, depsgraph);
  }
  if (geo_tree) {
    geo_tree->ensure_topology_cache();
    for (const bNode *node : geo_tree->all_nodes()) {
      if (!node || node->is_muted()) {
        continue;
      }
      for (const bNodeSocket *sock : node->input_sockets()) {
        if (!sock || sock->is_directly_linked() || !sock->default_value) {
          continue;
        }
        if (sock->type == SOCK_OBJECT) {
          h = hash_object_state(
              h, sock->default_value_typed<bNodeSocketValueObject>()->value, depsgraph);
        }
        else if (sock->type == SOCK_COLLECTION) {
          h = hash_collection_state(
              h, sock->default_value_typed<bNodeSocketValueCollection>()->value, depsgraph);
        }
      }
    }
  }
  return h;
}

static uint64_t hash_attribute_values_sampled(uint64_t h, const bke::AttributeAccessor &attrs)
{
  attrs.foreach_attribute([&](const bke::AttributeIter &iter) {
    if (iter.name == "position") {
      return;
    }
    h = hash_bytes(h, iter.name.data(), iter.name.size());
    h = hash_combine_u64(h, uint64_t(iter.domain));
    h = hash_combine_u64(h, uint64_t(iter.data_type));
    const bke::GAttributeReader reader = iter.get();
    if (!reader || !reader.varray) {
      return;
    }
    const GVArray &va = reader.varray;
    const int64_t n = va.size();
    h = hash_combine_u64(h, uint64_t(n));
    if (n <= 0) {
      return;
    }
    const CPPType &type = va.type();
    if (!type.is_trivial || type.size == 0 || type.size > 64) {
      return;
    }
    if (va.is_single()) {
      alignas(16) uint8_t buf[64];
      va.get_internal_single(buf);
      h = hash_bytes(h, buf, size_t(type.size));
      return;
    }
    if (va.is_span()) {
      const GSpan span = va.get_internal_span();
      const uint8_t *raw = static_cast<const uint8_t *>(span.data());
      if (n <= 2048) {
        h = hash_bytes(h, raw, size_t(n) * size_t(type.size));
      }
      else {
        const int64_t stride = math::max<int64_t>(1, n / 1024);
        for (int64_t i = 0; i < n; i += stride) {
          h = hash_bytes(h, raw + i * type.size, size_t(type.size));
        }
        h = hash_bytes(h, raw, size_t(type.size));
        h = hash_bytes(h, raw + (n - 1) * type.size, size_t(type.size));
      }
      return;
    }
    alignas(16) uint8_t buf[64];
    const int64_t stride = math::max<int64_t>(1, n / 256);
    for (int64_t i = 0; i < n; i += stride) {
      va.get(i, buf);
      h = hash_bytes(h, buf, size_t(type.size));
    }
    va.get(n - 1, buf);
    h = hash_bytes(h, buf, size_t(type.size));
  });
  return h;
}

uint64_t compute_mesh_hash(const Mesh &mesh)
{
  uint64_t h = fnv1a_init();
  h = hash_combine_u64(h, uint64_t(mesh.verts_num));
  h = hash_combine_u64(h, uint64_t(mesh.edges_num));
  h = hash_combine_u64(h, uint64_t(mesh.faces_num));
  h = hash_combine_u64(h, uint64_t(mesh.corners_num));
  h = hash_span_sampled(h, mesh.vert_positions());
  h = hash_span_sampled(h, mesh.corner_verts());
  const Span<int3> tris = mesh.corner_tris();
  h = hash_span_sampled(h, tris);

  /* Hash attribute names, types, AND sampled values so UV/attr edits invalidate GPU caches. */
  h = hash_attribute_values_sampled(h, mesh.attributes());

  return h;
}

uint64_t compute_geometry_hash(const bke::GeometrySet &geometry)
{
  uint64_t h = fnv1a_init();
  if (const Mesh *mesh = geometry.get_mesh()) {
    h = hash_combine_u64(h, 0x4D455348ULL);
    h = hash_combine_u64(h, compute_mesh_hash(*mesh));
  }
  if (const Curves *curves_id = geometry.get_curves()) {
    const bke::CurvesGeometry &curves = curves_id->geometry.wrap();
    h = hash_combine_u64(h, 0x43555256ULL);
    h = hash_combine_u64(h, uint64_t(curves.curves_num()));
    h = hash_span_sampled(h, curves.positions());
    h = hash_span_sampled(h, curves.offsets());
    h = hash_attribute_values_sampled(h, curves.attributes());
  }
  if (const PointCloud *pc = geometry.get_pointcloud()) {
    h = hash_combine_u64(h, 0x5054434CULL);
    h = hash_span_sampled(h, pc->positions());
    h = hash_attribute_values_sampled(h, pc->attributes());
  }
  if (const bke::Instances *instances = geometry.get_instances()) {
    h = hash_combine_u64(h, 0x494E5354ULL);
    h = hash_span_sampled(h, instances->transforms());
    h = hash_attribute_values_sampled(h, instances->attributes());
  }
  return h;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Cache Storage & LRU Implementation
 * \{ */

uint64_t GeometryEvalCacheKey::hash() const
{
  uint64_t h = fnv1a_init();
  h = hash_combine_u64(h, uint64_t(nested_tree_uid));
  h = hash_combine_u64(h, tree_content_hash);
  h = hash_combine_u64(h, group_input_hash);
  h = hash_combine_u64(h, scene_deps_hash);
  h = hash_combine_u64(h, as_points ? 1ULL : 0ULL);
  return h;
}

namespace {

constexpr size_t k_max_eval_entries = 32;
constexpr size_t k_max_gpu_mesh_entries = 16;
constexpr size_t k_max_geo_sdf_entries = 16;

struct EvalLRUEntry {
  GeometryEvalCacheKey key;
  bke::GeometrySet geometry;
};

struct GPUMeshLRUEntry {
  uint64_t key = 0;
  std::shared_ptr<GPUMeshCacheEntry> entry;
};

struct GeoSDFLRUEntry {
  uint64_t key = 0;
  std::shared_ptr<GeoSDFCacheEntry> entry;
};

/**
 * Heap-allocated cache singleton (never destroyed via static dtor after GPU_exit;
 * explicitly cleared in clear_all_caches() before GPU_exit).
 */
struct GeometryCacheState {
  std::mutex mutex;
  GeometryCacheStats stats;

  std::list<EvalLRUEntry> eval_lru;
  std::list<GPUMeshLRUEntry> gpu_mesh_lru;
  std::list<GeoSDFLRUEntry> geo_sdf_lru;
};

GeometryCacheState &cache_state()
{
  static GeometryCacheState *state = new GeometryCacheState();
  return *state;
}

}  // namespace

std::optional<bke::GeometrySet> lookup_eval_geometry(const GeometryEvalCacheKey &key)
{
  GeometryCacheState &state = cache_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  for (auto it = state.eval_lru.begin(); it != state.eval_lru.end(); ++it) {
    if (it->key == key) {
      state.stats.eval_hits++;
      state.eval_lru.splice(state.eval_lru.begin(), state.eval_lru, it);
      return it->geometry;
    }
  }
  state.stats.eval_misses++;
  return std::nullopt;
}

void store_eval_geometry(const GeometryEvalCacheKey &key, bke::GeometrySet geometry)
{
  /* Own direct data and strip Mesh GPU batches so cached sets are safe across scene edits
   * and never hold dangling G_MAIN draw batch caches. */
  geometry.ensure_owns_direct_data();
  if (Mesh *mesh = geometry.get_mesh_for_write()) {
    BKE_mesh_runtime_clear_cache(mesh);
  }

  GeometryCacheState &state = cache_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  for (auto it = state.eval_lru.begin(); it != state.eval_lru.end(); ++it) {
    if (it->key == key) {
      it->geometry = std::move(geometry);
      state.eval_lru.splice(state.eval_lru.begin(), state.eval_lru, it);
      return;
    }
  }
  state.eval_lru.push_front(EvalLRUEntry{key, std::move(geometry)});
  while (state.eval_lru.size() > k_max_eval_entries) {
    if (Mesh *mesh = state.eval_lru.back().geometry.get_mesh_for_write()) {
      BKE_mesh_runtime_clear_cache(mesh);
    }
    state.eval_lru.pop_back();
  }
}

void invalidate_tree_eval_cache(const uint nested_tree_uid)
{
  GeometryCacheState &state = cache_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  for (auto it = state.eval_lru.begin(); it != state.eval_lru.end();) {
    if (it->key.nested_tree_uid == nested_tree_uid) {
      if (Mesh *mesh = it->geometry.get_mesh_for_write()) {
        BKE_mesh_runtime_clear_cache(mesh);
      }
      it = state.eval_lru.erase(it);
    }
    else {
      ++it;
    }
  }
}

GeometryCacheStats get_cache_stats()
{
  GeometryCacheState &state = cache_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  return state.stats;
}

void reset_cache_stats()
{
  GeometryCacheState &state = cache_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  state.stats = {};
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Persistent GPU Mesh Cache Implementation
 * \{ */

GPUMeshCacheEntry::~GPUMeshCacheEntry()
{
  this->release_gpu_resources();
}

void GPUMeshCacheEntry::release_gpu_resources()
{
  const bool gpu_alive = GPU_context_active_get() != nullptr;
  for (gpu::VertBuf *&vbo : attr_vbos.values()) {
    if (vbo && gpu_alive) {
      GPU_vertbuf_discard(vbo);
    }
    vbo = nullptr;
  }
  attr_vbos.clear();

  for (gpu::VertBuf *&vbo : uv_vbos.values()) {
    if (vbo && gpu_alive) {
      GPU_vertbuf_discard(vbo);
    }
    vbo = nullptr;
  }
  uv_vbos.clear();

  for (gpu::StorageBuf *&ssbo : attr_ssbos.values()) {
    if (ssbo && gpu_alive) {
      GPU_storagebuf_free(ssbo);
    }
    ssbo = nullptr;
  }
  attr_ssbos.clear();

  for (gpu::StorageBuf *&ssbo : uv_ssbos.values()) {
    if (ssbo && gpu_alive) {
      GPU_storagebuf_free(ssbo);
    }
    ssbo = nullptr;
  }
  uv_ssbos.clear();

  if (base_vbo) {
    if (gpu_alive) {
      GPU_vertbuf_discard(base_vbo);
    }
    base_vbo = nullptr;
  }
  if (ibo) {
    if (gpu_alive) {
      GPU_indexbuf_discard(ibo);
    }
    ibo = nullptr;
  }
}

static void fill_corner_attr_float4(const Mesh &mesh,
                                    const StringRef attr_name,
                                    MutableSpan<float4> dst)
{
  dst.fill(float4(0.0f));
  const int corners_num = mesh.corners_num;
  if (corners_num <= 0 || dst.size() < corners_num) {
    return;
  }
  const bke::AttributeAccessor attrs = mesh.attributes();
  bke::GAttributeReader reader = attrs.lookup(attr_name);
  if (!reader) {
    return;
  }
  if (reader.domain == bke::AttrDomain::Edge) {
    reader = attrs.lookup(attr_name, bke::AttrDomain::Corner);
    if (!reader) {
      return;
    }
  }

  const Span<int> corner_verts = mesh.corner_verts();
  Array<int> corner_faces;
  if (reader.domain == bke::AttrDomain::Face) {
    corner_faces.reinitialize(corners_num);
    const OffsetIndices<int> faces = mesh.faces();
    for (const int fi : faces.index_range()) {
      for (const int c : faces[fi]) {
        corner_faces[c] = fi;
      }
    }
  }

  auto elem_index = [&](const int c) -> int {
    switch (reader.domain) {
      case bke::AttrDomain::Corner:
        return c;
      case bke::AttrDomain::Point:
        return corner_verts[c];
      case bke::AttrDomain::Face:
        return corner_faces[c];
      default:
        return -1;
    }
  };

  const bke::AttrType dt = bke::cpp_type_to_attribute_type(reader.varray.type());
  switch (dt) {
    case bke::AttrType::Float: {
      const VArray<float> va = reader.varray.typed<float>();
      for (int c = 0; c < corners_num; c++) {
        const int idx = elem_index(c);
        if (idx >= 0 && idx < va.size()) {
          const float v = va[idx];
          dst[c] = float4(v, v, v, 1.0f);
        }
      }
      break;
    }
    case bke::AttrType::Int32: {
      const VArray<int> va = reader.varray.typed<int>();
      for (int c = 0; c < corners_num; c++) {
        const int idx = elem_index(c);
        if (idx >= 0 && idx < va.size()) {
          const float v = float(va[idx]);
          dst[c] = float4(v, v, v, 1.0f);
        }
      }
      break;
    }
    case bke::AttrType::Int8: {
      const VArray<int8_t> va = reader.varray.typed<int8_t>();
      for (int c = 0; c < corners_num; c++) {
        const int idx = elem_index(c);
        if (idx >= 0 && idx < va.size()) {
          const float v = float(va[idx]);
          dst[c] = float4(v, v, v, 1.0f);
        }
      }
      break;
    }
    case bke::AttrType::Bool: {
      const VArray<bool> va = reader.varray.typed<bool>();
      for (int c = 0; c < corners_num; c++) {
        const int idx = elem_index(c);
        if (idx >= 0 && idx < va.size()) {
          const float v = va[idx] ? 1.0f : 0.0f;
          dst[c] = float4(v, v, v, 1.0f);
        }
      }
      break;
    }
    case bke::AttrType::Float2: {
      const VArray<float2> va = reader.varray.typed<float2>();
      for (int c = 0; c < corners_num; c++) {
        const int idx = elem_index(c);
        if (idx >= 0 && idx < va.size()) {
          const float2 v = va[idx];
          dst[c] = float4(v.x, v.y, 0.0f, 1.0f);
        }
      }
      break;
    }
    case bke::AttrType::Float3: {
      const VArray<float3> va = reader.varray.typed<float3>();
      for (int c = 0; c < corners_num; c++) {
        const int idx = elem_index(c);
        if (idx >= 0 && idx < va.size()) {
          const float3 v = va[idx];
          dst[c] = float4(v.x, v.y, v.z, 1.0f);
        }
      }
      break;
    }
    case bke::AttrType::Float4: {
      const VArray<float4> va = reader.varray.typed<float4>();
      for (int c = 0; c < corners_num; c++) {
        const int idx = elem_index(c);
        if (idx >= 0 && idx < va.size()) {
          dst[c] = va[idx];
        }
      }
      break;
    }
    case bke::AttrType::ColorFloat: {
      const VArray<ColorGeometry4f> va = reader.varray.typed<ColorGeometry4f>();
      for (int c = 0; c < corners_num; c++) {
        const int idx = elem_index(c);
        if (idx >= 0 && idx < va.size()) {
          const ColorGeometry4f v = va[idx];
          dst[c] = float4(v.r, v.g, v.b, v.a);
        }
      }
      break;
    }
    case bke::AttrType::ColorByte: {
      const VArray<ColorGeometry4b> va = reader.varray.typed<ColorGeometry4b>();
      for (int c = 0; c < corners_num; c++) {
        const int idx = elem_index(c);
        if (idx >= 0 && idx < va.size()) {
          const ColorGeometry4b v = va[idx];
          dst[c] = float4(v.r / 255.0f, v.g / 255.0f, v.b / 255.0f, v.a / 255.0f);
        }
      }
      break;
    }
    default:
      break;
  }
}

gpu::VertBuf *GPUMeshCacheEntry::ensure_attribute_vbo(const Mesh &mesh,
                                                      const StringRef attr_name,
                                                      const char *vbo_attr_name)
{
  if (GPU_context_active_get() == nullptr || corners_num <= 0 || mesh.corners_num != corners_num) {
    return nullptr;
  }
  const std::string key = std::string(attr_name) + "|" + vbo_attr_name;
  if (gpu::VertBuf *const *existing = attr_vbos.lookup_ptr(key)) {
    return *existing;
  }

  Array<float4> values(corners_num, float4(0.0f));
  fill_corner_attr_float4(mesh, attr_name, values);

  GPUVertFormat format = {0};
  const uint a_slot = GPU_vertformat_attr_add(
      &format, vbo_attr_name, gpu::VertAttrType::SFLOAT_32_32_32_32);
  gpu::VertBuf *vbo = GPU_vertbuf_create_with_format(format);
  GPU_vertbuf_data_alloc(*vbo, uint(corners_num));
  GPU_vertbuf_attr_fill(vbo, a_slot, values.data());
  GPU_vertbuf_use(vbo);

  attr_vbos.add_new(key, vbo);
  return vbo;
}

gpu::StorageBuf *GPUMeshCacheEntry::ensure_attribute_ssbo(const Mesh &mesh,
                                                          const StringRef attr_name)
{
  if (GPU_context_active_get() == nullptr || corners_num <= 0 || mesh.corners_num != corners_num) {
    return nullptr;
  }
  const std::string key(attr_name);
  if (gpu::StorageBuf *const *existing = attr_ssbos.lookup_ptr(key)) {
    return *existing;
  }

  Array<float4> values(corners_num, float4(0.0f));
  fill_corner_attr_float4(mesh, attr_name, values);

  gpu::StorageBuf *ssbo = GPU_storagebuf_create_ex(
      size_t(corners_num) * sizeof(float4), values.data(), GPU_USAGE_STATIC, "gte_mesh_attr");
  attr_ssbos.add_new(key, ssbo);
  return ssbo;
}

static void fill_corner_uv_float2(const Mesh &mesh,
                                  const StringRef uv_name,
                                  MutableSpan<float2> uvs,
                                  bool &r_found)
{
  r_found = false;
  uvs.fill(float2(0.0f));
  const int corners_num = mesh.corners_num;
  if (corners_num <= 0 || uvs.size() < corners_num) {
    return;
  }
  const bke::AttributeAccessor attrs = mesh.attributes();
  const StringRef resolved_name = uv_name.is_empty() ?
                                      StringRef(mesh.active_or_default_uv_map_name()) :
                                      uv_name;
  if (resolved_name.is_empty()) {
    return;
  }
  if (const auto rd = attrs.lookup<float2>(resolved_name, bke::AttrDomain::Corner)) {
    const VArraySpan<float2> va = *rd;
    uvs.slice(0, corners_num).copy_from(va);
    r_found = true;
  }
  else if (const auto rd3 = attrs.lookup<float3>(resolved_name, bke::AttrDomain::Corner)) {
    const VArraySpan<float3> va = *rd3;
    for (int c = 0; c < corners_num; c++) {
      uvs[c] = float2(va[c].x, va[c].y);
    }
    r_found = true;
  }
  else if (const auto rdi = attrs.lookup<int2>(resolved_name, bke::AttrDomain::Corner)) {
    const VArraySpan<int2> va = *rdi;
    for (int c = 0; c < corners_num; c++) {
      uvs[c] = float2(float(va[c].x), float(va[c].y));
    }
    r_found = true;
  }
  else if (const auto pt_rd = attrs.lookup<float2>(resolved_name, bke::AttrDomain::Point)) {
    const VArraySpan<float2> va = *pt_rd;
    const Span<int> cv = mesh.corner_verts();
    for (int c = 0; c < corners_num; c++) {
      uvs[c] = va[cv[c]];
    }
    r_found = true;
  }
}

gpu::StorageBuf *GPUMeshCacheEntry::ensure_uv_ssbo(const Mesh &mesh, const StringRef uv_name)
{
  if (GPU_context_active_get() == nullptr || corners_num <= 0 || mesh.corners_num != corners_num) {
    return nullptr;
  }
  const std::string key(uv_name);
  if (gpu::StorageBuf *const *existing = uv_ssbos.lookup_ptr(key)) {
    return *existing;
  }

  Array<float2> uvs(corners_num);
  bool found = false;
  fill_corner_uv_float2(mesh, uv_name, uvs, found);
  if (!found) {
    return nullptr;
  }

  gpu::StorageBuf *ssbo = GPU_storagebuf_create_ex(
      size_t(corners_num) * sizeof(float2), uvs.data(), GPU_USAGE_STATIC, "gte_mesh_uv");
  uv_ssbos.add_new(key, ssbo);
  return ssbo;
}

gpu::VertBuf *GPUMeshCacheEntry::ensure_uv_vbo(const Mesh &mesh, const StringRef uv_name)
{
  if (GPU_context_active_get() == nullptr || corners_num <= 0 || mesh.corners_num != corners_num) {
    return nullptr;
  }
  const std::string key(uv_name);
  if (gpu::VertBuf *const *existing = uv_vbos.lookup_ptr(key)) {
    return *existing;
  }

  Array<float2> uvs(corners_num, float2(0.0f));
  const bke::AttributeAccessor attrs = mesh.attributes();
  const StringRef resolved_name = uv_name.is_empty() ? StringRef(mesh.default_uv_map_name()) :
                                                       uv_name;
  if (!resolved_name.is_empty()) {
    if (const VArray<float2> uv_va = *attrs.lookup<float2>(resolved_name,
                                                           bke::AttrDomain::Corner))
    {
      for (int c = 0; c < corners_num; c++) {
        uvs[c] = uv_va[c];
      }
    }
    else if (const VArray<float2> pt_uv = *attrs.lookup<float2>(resolved_name,
                                                                bke::AttrDomain::Point))
    {
      const Span<int> corner_verts = mesh.corner_verts();
      for (int c = 0; c < corners_num; c++) {
        uvs[c] = pt_uv[corner_verts[c]];
      }
    }
  }

  GPUVertFormat format = {0};
  const uint a_uv = GPU_vertformat_attr_add(&format, "uv", gpu::VertAttrType::SFLOAT_32_32);
  gpu::VertBuf *vbo = GPU_vertbuf_create_with_format(format);
  GPU_vertbuf_data_alloc(*vbo, uint(corners_num));
  GPU_vertbuf_attr_fill(vbo, a_uv, uvs.data());
  GPU_vertbuf_use(vbo);

  uv_vbos.add_new(key, vbo);
  return vbo;
}

std::shared_ptr<GPUMeshCacheEntry> get_or_create_gpu_mesh(const Mesh &mesh, uint64_t *r_mesh_hash)
{
  const Span<int3> tris = mesh.corner_tris();
  if (GPU_context_active_get() == nullptr || mesh.corners_num <= 0 || tris.is_empty()) {
    return nullptr;
  }

  const uint64_t h = compute_mesh_hash(mesh);
  if (r_mesh_hash) {
    *r_mesh_hash = h;
  }

  GeometryCacheState &state = cache_state();
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    for (auto it = state.gpu_mesh_lru.begin(); it != state.gpu_mesh_lru.end(); ++it) {
      if (it->key == h && it->entry && it->entry->base_vbo && it->entry->ibo) {
        state.stats.gpu_mesh_hits++;
        state.gpu_mesh_lru.splice(state.gpu_mesh_lru.begin(), state.gpu_mesh_lru, it);
        return it->entry;
      }
    }
    state.stats.gpu_mesh_misses++;
  }

  /* Build corner-indexed base VBO (pos + corner normal) and triangle IBO. */
  const int corners_num = mesh.corners_num;
  const Span<float3> vert_pos = mesh.vert_positions();
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<float3> corner_normals = mesh.corner_normals();

  Array<float3> pos_data(corners_num);
  Array<float3> nor_data(corners_num);
  float3 bmin(FLT_MAX);
  float3 bmax(-FLT_MAX);

  for (int c = 0; c < corners_num; c++) {
    const float3 p = vert_pos[corner_verts[c]];
    pos_data[c] = p;
    nor_data[c] = corner_normals[c];
    bmin = math::min(bmin, p);
    bmax = math::max(bmax, p);
  }

  GPUVertFormat format = {0};
  const uint a_pos = GPU_vertformat_attr_add(&format, "pos", gpu::VertAttrType::SFLOAT_32_32_32);
  const uint a_nor = GPU_vertformat_attr_add(&format, "nor", gpu::VertAttrType::SFLOAT_32_32_32);

  gpu::VertBuf *vbo = GPU_vertbuf_create_with_format(format);
  GPU_vertbuf_data_alloc(*vbo, uint(corners_num));
  GPU_vertbuf_attr_fill(vbo, a_pos, pos_data.data());
  GPU_vertbuf_attr_fill(vbo, a_nor, nor_data.data());
  GPU_vertbuf_use(vbo);

  Array<uint32_t> indices(tris.size() * 3);
  for (const int64_t i : tris.index_range()) {
    indices[i * 3 + 0] = uint32_t(tris[i][0]);
    indices[i * 3 + 1] = uint32_t(tris[i][1]);
    indices[i * 3 + 2] = uint32_t(tris[i][2]);
  }

  gpu::IndexBuf *ibo = GPU_indexbuf_build_from_memory(
      GPU_PRIM_TRIS, indices.data(), int32_t(tris.size()), 0, corners_num - 1, false);
  GPU_indexbuf_use(ibo);

  auto entry = std::make_shared<GPUMeshCacheEntry>();
  entry->mesh_hash = h;
  entry->corners_num = corners_num;
  entry->tris_num = int(tris.size());
  entry->bounds_min = bmin;
  entry->bounds_max = bmax;
  entry->base_vbo = vbo;
  entry->ibo = ibo;

  std::lock_guard<std::mutex> lock(state.mutex);
  state.gpu_mesh_lru.push_front(GPUMeshLRUEntry{h, entry});
  while (state.gpu_mesh_lru.size() > k_max_gpu_mesh_entries) {
    state.gpu_mesh_lru.pop_back();
  }
  return entry;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Persistent Geo SDF Cache Implementation
 * \{ */

GeoSDFCacheEntry::~GeoSDFCacheEntry()
{
  this->release_gpu_resources();
}

void GeoSDFCacheEntry::release_gpu_resources()
{
  const bool gpu_alive = GPU_context_active_get() != nullptr;
  if (fill_ndc_vbo) {
    if (gpu_alive) {
      GPU_vertbuf_discard(fill_ndc_vbo);
    }
    fill_ndc_vbo = nullptr;
  }
  auto drop_ssbo = [&](gpu::StorageBuf *&ssbo) {
    if (ssbo) {
      if (gpu_alive) {
        GPU_storagebuf_free(ssbo);
      }
      ssbo = nullptr;
    }
  };
  drop_ssbo(tri_bvh_ssbo);
  drop_ssbo(tri_vert_ssbo);
  drop_ssbo(pt_bvh_ssbo);
  drop_ssbo(pt_sphere_ssbo);
}

gpu::VertBuf *GeoSDFCacheEntry::ensure_fill_ndc_vbo()
{
  if (fill_tris.is_empty() || GPU_context_active_get() == nullptr) {
    return nullptr;
  }
  if (fill_ndc_vbo) {
    return fill_ndc_vbo;
  }

  Array<float2> ndc(fill_tris.size());
  for (const int64_t i : fill_tris.index_range()) {
    ndc[i] = fill_tris[i] * 2.0f - float2(1.0f);
  }

  GPUVertFormat format = {0};
  const uint a_ndc = GPU_vertformat_attr_add(&format, "pos_ndc", gpu::VertAttrType::SFLOAT_32_32);
  fill_ndc_vbo = GPU_vertbuf_create_with_format(format);
  GPU_vertbuf_data_alloc(*fill_ndc_vbo, uint(ndc.size()));
  GPU_vertbuf_attr_fill(fill_ndc_vbo, a_ndc, ndc.data());
  GPU_vertbuf_use(fill_ndc_vbo);
  return fill_ndc_vbo;
}

bool GeoSDFCacheEntry::ensure_3d_ssbos()
{
  if (GPU_context_active_get() == nullptr) {
    return false;
  }
  const float4 zero_vec(0.0f);
  auto ensure_buf = [&](gpu::StorageBuf *&ssbo, const Span<float4> data, const char *name) {
    if (ssbo) {
      return;
    }
    if (!data.is_empty()) {
      ssbo = GPU_storagebuf_create_ex(
          size_t(data.size()) * sizeof(float4), data.data(), GPU_USAGE_STATIC, name);
    }
    else {
      ssbo = GPU_storagebuf_create_ex(sizeof(float4), &zero_vec.x, GPU_USAGE_STATIC, name);
    }
  };

  ensure_buf(tri_bvh_ssbo, tri_bvh_nodes.as_span(), "gte_geo_sdf_tri_bvh");
  ensure_buf(tri_vert_ssbo, tri_verts.as_span(), "gte_geo_sdf_tri_verts");
  ensure_buf(pt_bvh_ssbo, pt_bvh_nodes.as_span(), "gte_geo_sdf_pt_bvh");
  ensure_buf(pt_sphere_ssbo, pt_spheres.as_span(), "gte_geo_sdf_pt_spheres");
  return tri_bvh_ssbo && tri_vert_ssbo && pt_bvh_ssbo && pt_sphere_ssbo;
}

std::shared_ptr<GeoSDFCacheEntry> lookup_geo_sdf_cache(const uint64_t geometry_hash)
{
  GeometryCacheState &state = cache_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  for (auto it = state.geo_sdf_lru.begin(); it != state.geo_sdf_lru.end(); ++it) {
    if (it->key == geometry_hash && it->entry) {
      state.stats.geo_sdf_hits++;
      state.geo_sdf_lru.splice(state.geo_sdf_lru.begin(), state.geo_sdf_lru, it);
      return it->entry;
    }
  }
  state.stats.geo_sdf_misses++;
  return nullptr;
}

void store_geo_sdf_cache(std::shared_ptr<GeoSDFCacheEntry> entry)
{
  if (!entry) {
    return;
  }
  GeometryCacheState &state = cache_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  for (auto it = state.geo_sdf_lru.begin(); it != state.geo_sdf_lru.end(); ++it) {
    if (it->key == entry->geometry_hash) {
      it->entry = std::move(entry);
      state.geo_sdf_lru.splice(state.geo_sdf_lru.begin(), state.geo_sdf_lru, it);
      return;
    }
  }
  const uint64_t key = entry->geometry_hash;
  state.geo_sdf_lru.push_front(GeoSDFLRUEntry{key, std::move(entry)});
  while (state.geo_sdf_lru.size() > k_max_geo_sdf_entries) {
    state.geo_sdf_lru.pop_back();
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Rasterize Setup Attachment Registry
 * \{ */

struct RasterizeSetupRegistry {
  std::mutex mutex;
  Map<const bke::GeometrySet *,
      std::pair<std::weak_ptr<const bke::GeometrySet>, RasterizeSetupData>>
      entries;
};

static RasterizeSetupRegistry &rasterize_setup_registry()
{
  static RasterizeSetupRegistry reg;
  return reg;
}

void store_rasterize_setup(const std::shared_ptr<const bke::GeometrySet> &geo,
                           const RasterizeSetupData &setup)
{
  if (!geo) {
    return;
  }
  RasterizeSetupRegistry &reg = rasterize_setup_registry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  Vector<const bke::GeometrySet *> expired;
  for (const auto &item : reg.entries.items()) {
    if (item.value.first.expired()) {
      expired.append(item.key);
    }
  }
  for (const bke::GeometrySet *k : expired) {
    reg.entries.remove(k);
  }
  reg.entries.add_overwrite(geo.get(), {geo, setup});
}

std::optional<RasterizeSetupData> lookup_rasterize_setup(const bke::GeometrySet *geo)
{
  if (!geo) {
    return std::nullopt;
  }
  RasterizeSetupRegistry &reg = rasterize_setup_registry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  if (const auto *entry = reg.entries.lookup_ptr(geo)) {
    if (!entry->first.expired()) {
      return entry->second;
    }
  }
  return std::nullopt;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Runtime Bundle Attribute Signature Registry
 * \{ */

struct NodeSigKey {
  uint32_t tree_uid = 0;
  int32_t node_id = 0;

  uint64_t hash() const
  {
    return get_default_hash(tree_uid, node_id);
  }
  bool operator==(const NodeSigKey &other) const = default;
};

struct BundleSigRegistry {
  std::mutex mutex;
  Map<NodeSigKey, Vector<BundleAttrSigItem>> entries;
};

static BundleSigRegistry &bundle_sig_registry()
{
  static BundleSigRegistry reg;
  return reg;
}

bool store_node_bundle_signature(const uint32_t tree_uid,
                                 const int32_t node_id,
                                 const Span<BundleAttrSigItem> items)
{
  if (node_id == 0) {
    return false;
  }
  BundleSigRegistry &reg = bundle_sig_registry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  const NodeSigKey key{tree_uid, node_id};
  if (const Vector<BundleAttrSigItem> *existing = reg.entries.lookup_ptr(key)) {
    if (existing->as_span() == items) {
      return false;
    }
  }
  Vector<BundleAttrSigItem> copy;
  copy.extend(items);
  reg.entries.add_overwrite(key, std::move(copy));
  return true;
}

std::optional<Vector<BundleAttrSigItem>> lookup_node_bundle_signature(const uint32_t tree_uid,
                                                                      const int32_t node_id)
{
  if (node_id == 0) {
    return std::nullopt;
  }
  BundleSigRegistry &reg = bundle_sig_registry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  if (const Vector<BundleAttrSigItem> *existing = reg.entries.lookup_ptr(
          NodeSigKey{tree_uid, node_id}))
  {
    return *existing;
  }
  return std::nullopt;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Lifecycle Cleanup
 * \{ */

void clear_all_caches()
{
  {
    RasterizeSetupRegistry &reg = rasterize_setup_registry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    reg.entries.clear();
  }
  {
    BundleSigRegistry &reg = bundle_sig_registry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    reg.entries.clear();
  }
  GeometryCacheState &state = cache_state();
  std::lock_guard<std::mutex> lock(state.mutex);

  for (EvalLRUEntry &e : state.eval_lru) {
    if (Mesh *mesh = e.geometry.get_mesh_for_write()) {
      BKE_mesh_runtime_clear_cache(mesh);
    }
  }
  state.eval_lru.clear();

  for (GPUMeshLRUEntry &e : state.gpu_mesh_lru) {
    if (e.entry) {
      e.entry->release_gpu_resources();
    }
  }
  state.gpu_mesh_lru.clear();

  for (GeoSDFLRUEntry &e : state.geo_sdf_lru) {
    if (e.entry) {
      e.entry->release_gpu_resources();
    }
  }
  state.geo_sdf_lru.clear();
}

/** \} */

}  // namespace blender::nodes::image_geometry_cache
