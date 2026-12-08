/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "GEO_bone_heat_weighting.hh"

#include "MEM_guardedalloc.h"

#include "BLI_map.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_ordered_edge.hh"

#include "DNA_mesh_types.h"

#include "BKE_bvhutils.hh"
#include "BKE_mesh.hh"

#include "eigen_capi.h"

namespace blender::geometry {

/************************** Laplacian System *****************************/

struct LaplacianSystem {
  LinearSolver *context; /* linear solver */

  int verts_num, faces_num;

  const float **verts;  /* vertex coordinates */
  float *varea;         /* vertex weights for laplacian computation */
  char *vpinned;        /* vertex pinning */
  int (*faces)[3];      /* face vertex indices */
  float (*fweights)[3]; /* cotangent weights per face */

  int areaweights;    /* use area in cotangent weights? */
  int storeweights;   /* store cotangent weights in fweights */
  bool variablesdone; /* variables set in linear system */

  Map<OrderedEdge, int> edgehash; /* edge hash for construction */

  struct HeatWeighting {
    const int3 *corner_tris;
    Span<int> corner_verts; /* needed to find vertices by index */
    int verts_num;
    int tris_num;
    const float (*verts)[3];  /* vertex coordinates */
    float (*vert_normals)[3]; /* vertex normals */

    const float (*root)[3]; /* bone root */
    const float (*tip)[3];  /* bone tip */
    int numsource;

    float *H;       /* diagonal H matrix */
    float *p;       /* values from all p vectors */
    float *mindist; /* minimum distance to a bone for all vertices */

    BVHTree *bvhtree;    /* ray tracing acceleration structure */
    const int3 **vltree; /* a corner_tri that the vertex belongs to */
  } heat;
};

/* Laplacian matrix construction */

/* Computation of these weights for the laplacian is based on:
 * "Discrete Differential-Geometry Operators for Triangulated 2-Manifolds",
 * Meyer et al, 2002. Section 3.5, formula (8).
 *
 * We do it a bit different by going over faces instead of going over each
 * vertex and adjacent faces, since we don't store this adjacency. Also, the
 * formulas are tweaked a bit to work for non-manifold meshes. */

static void laplacian_increase_edge_count(Map<OrderedEdge, int> &edgehash,
                                          int v1, int v2) {
  edgehash.add_or_modify(
      {v1, v2}, [](int *value) { *value = 1; }, [](int *value) { (*value)++; });
}

static int laplacian_edge_count(const Map<OrderedEdge, int> &edgehash, int v1,
                                int v2) {
  return edgehash.lookup({v1, v2});
}

static void laplacian_triangle_area(LaplacianSystem *sys, int i1, int i2,
                                    int i3) {
  float t1, t2, t3, len1, len2, len3, area;
  const float *v1, *v2, *v3;
  float *varea = sys->varea;
  int obtuse = 0;

  v1 = sys->verts[i1];
  v2 = sys->verts[i2];
  v3 = sys->verts[i3];

  t1 = cotangent_tri_weight_v3(v1, v2, v3);
  t2 = cotangent_tri_weight_v3(v2, v3, v1);
  t3 = cotangent_tri_weight_v3(v3, v1, v2);

  if (angle_v3v3v3(v2, v1, v3) > DEG2RADF(90.0f)) {
    obtuse = 1;
  } else if (angle_v3v3v3(v1, v2, v3) > DEG2RADF(90.0f)) {
    obtuse = 2;
  } else if (angle_v3v3v3(v1, v3, v2) > DEG2RADF(90.0f)) {
    obtuse = 3;
  }

  if (obtuse > 0) {
    area = area_tri_v3(v1, v2, v3);

    varea[i1] += (obtuse == 1) ? area : area * 0.5f;
    varea[i2] += (obtuse == 2) ? area : area * 0.5f;
    varea[i3] += (obtuse == 3) ? area : area * 0.5f;
  } else {
    len1 = len_v3v3(v2, v3);
    len2 = len_v3v3(v1, v3);
    len3 = len_v3v3(v1, v2);

    t1 *= len1 * len1;
    t2 *= len2 * len2;
    t3 *= len3 * len3;

    varea[i1] += (t2 + t3) * 0.25f;
    varea[i2] += (t1 + t3) * 0.25f;
    varea[i3] += (t1 + t2) * 0.25f;
  }
}

static void laplacian_triangle_weights(LaplacianSystem *sys, int f, int i1,
                                       int i2, int i3) {
  float t1, t2, t3;
  const float *v1, *v2, *v3;
  const float *varea = sys->varea;

  v1 = sys->verts[i1];
  v2 = sys->verts[i2];
  v3 = sys->verts[i3];

  /* instead of *0.5 we divided by the number of faces of the edge, it still
   * needs to be verified that this is indeed the correct thing to do! */
  t1 = cotangent_tri_weight_v3(v1, v2, v3) /
       laplacian_edge_count(sys->edgehash, i2, i3);
  t2 = cotangent_tri_weight_v3(v2, v3, v1) /
       laplacian_edge_count(sys->edgehash, i3, i1);
  t3 = cotangent_tri_weight_v3(v3, v1, v2) /
       laplacian_edge_count(sys->edgehash, i1, i2);

  EIG_linear_solver_matrix_add(sys->context, i1, i1, (t2 + t3) * varea[i1]);
  EIG_linear_solver_matrix_add(sys->context, i2, i2, (t1 + t3) * varea[i2]);
  EIG_linear_solver_matrix_add(sys->context, i3, i3, (t1 + t2) * varea[i3]);

  EIG_linear_solver_matrix_add(sys->context, i1, i2, -t3 * varea[i1]);
  EIG_linear_solver_matrix_add(sys->context, i2, i1, -t3 * varea[i2]);

  EIG_linear_solver_matrix_add(sys->context, i2, i3, -t1 * varea[i2]);
  EIG_linear_solver_matrix_add(sys->context, i3, i2, -t1 * varea[i3]);

  EIG_linear_solver_matrix_add(sys->context, i3, i1, -t2 * varea[i3]);
  EIG_linear_solver_matrix_add(sys->context, i1, i3, -t2 * varea[i1]);

  if (sys->storeweights) {
    sys->fweights[f][0] = t1 * varea[i1];
    sys->fweights[f][1] = t2 * varea[i2];
    sys->fweights[f][2] = t3 * varea[i3];
  }
}

static LaplacianSystem *
laplacian_system_construct_begin(int verts_num, int faces_num, int lsq) {
  LaplacianSystem *sys;

  sys = MEM_new<LaplacianSystem>(__func__);

  sys->verts =
      MEM_new_array_zeroed<const float *>(verts_num, "LaplacianSystemVerts");
  sys->vpinned =
      MEM_new_array_zeroed<char>(verts_num, "LaplacianSystemVpinned");
  sys->faces = MEM_new_array_zeroed<int[3]>(faces_num, "LaplacianSystemFaces");

  sys->verts_num = 0;
  sys->faces_num = 0;

  sys->areaweights = 1;
  sys->storeweights = 0;

  /* create linear solver */
  if (lsq) {
    sys->context = EIG_linear_least_squares_solver_new(0, verts_num, 1);
  } else {
    sys->context = EIG_linear_solver_new(0, verts_num, 1);
  }

  return sys;
}

static void laplacian_add_vertex(LaplacianSystem *sys, const float *co,
                                 int pinned) {
  sys->verts[sys->verts_num] = co;
  sys->vpinned[sys->verts_num] = pinned;
  sys->verts_num++;
}

static void laplacian_add_triangle(LaplacianSystem *sys, int v1, int v2,
                                   int v3) {
  sys->faces[sys->faces_num][0] = v1;
  sys->faces[sys->faces_num][1] = v2;
  sys->faces[sys->faces_num][2] = v3;
  sys->faces_num++;
}

static void laplacian_begin_solve(LaplacianSystem *sys, int index);

static void laplacian_system_construct_end(LaplacianSystem *sys) {
  int (*face)[3];
  int a, verts_num = sys->verts_num, faces_num = sys->faces_num;

  laplacian_begin_solve(sys, 0);

  sys->varea = MEM_new_array_zeroed<float>(verts_num, "LaplacianSystemVarea");

  sys->edgehash.reserve(sys->faces_num);
  for (a = 0, face = sys->faces; a < sys->faces_num; a++, face++) {
    laplacian_increase_edge_count(sys->edgehash, (*face)[0], (*face)[1]);
    laplacian_increase_edge_count(sys->edgehash, (*face)[1], (*face)[2]);
    laplacian_increase_edge_count(sys->edgehash, (*face)[2], (*face)[0]);
  }

  if (sys->areaweights) {
    for (a = 0, face = sys->faces; a < sys->faces_num; a++, face++) {
      laplacian_triangle_area(sys, (*face)[0], (*face)[1], (*face)[2]);
    }
  }

  for (a = 0; a < verts_num; a++) {
    if (sys->areaweights) {
      if (sys->varea[a] != 0.0f) {
        sys->varea[a] = 0.5f / sys->varea[a];
      }
    } else {
      sys->varea[a] = 1.0f;
    }

    /* for heat weighting */
    if (sys->heat.H) {
      EIG_linear_solver_matrix_add(sys->context, a, a, sys->heat.H[a]);
    }
  }

  if (sys->storeweights) {
    sys->fweights =
        MEM_new_array_zeroed<float[3]>(faces_num, "LaplacianFWeight");
  }

  for (a = 0, face = sys->faces; a < faces_num; a++, face++) {
    laplacian_triangle_weights(sys, a, (*face)[0], (*face)[1], (*face)[2]);
  }

  MEM_delete(sys->faces);
  sys->faces = nullptr;

  MEM_SAFE_DELETE(sys->varea);
}

static void laplacian_system_delete(LaplacianSystem *sys) {
  if (sys->verts) {
    MEM_delete(sys->verts);
  }
  if (sys->varea) {
    MEM_delete(sys->varea);
  }
  if (sys->vpinned) {
    MEM_delete(sys->vpinned);
  }
  if (sys->faces) {
    MEM_delete(sys->faces);
  }
  if (sys->fweights) {
    MEM_delete(sys->fweights);
  }

  EIG_linear_solver_delete(sys->context);
  MEM_delete(sys);
}

static void laplacian_begin_solve(LaplacianSystem *sys, int index) {
  int a;

  if (!sys->variablesdone) {
    if (index >= 0) {
      for (a = 0; a < sys->verts_num; a++) {
        if (sys->vpinned[a]) {
          EIG_linear_solver_variable_set(sys->context, 0, a,
                                         sys->verts[a][index]);
          EIG_linear_solver_variable_lock(sys->context, a);
        }
      }
    }

    sys->variablesdone = true;
  }
}

static void laplacian_add_right_hand_side(LaplacianSystem *sys, int v,
                                          float value) {
  EIG_linear_solver_right_hand_side_add(sys->context, 0, v, value);
}

static int laplacian_system_solve(LaplacianSystem *sys) {
  sys->variablesdone = false;

  return EIG_linear_solver_solve(sys->context);
}

static float laplacian_system_get_solution(LaplacianSystem *sys, int v) {
  return EIG_linear_solver_variable_get(sys->context, 0, v);
}

/************************* Heat Bone Weighting ******************************/
/* From "Automatic Rigging and Animation of 3D Characters"
 * Ilya Baran and Jovan Popovic, SIGGRAPH 2007 */

#define C_WEIGHT 1.0f
#define WEIGHT_LIMIT_START 0.05f
#define WEIGHT_LIMIT_END 0.025f
#define DISTANCE_EPSILON 1e-4f

struct BVHCallbackUserData {
  float start[3];
  float vec[3];
  LaplacianSystem *sys;
};

static void bvh_callback(void *userdata, int index, const BVHTreeRay *ray,
                         BVHTreeRayHit *hit) {
  BVHCallbackUserData *data = static_cast<BVHCallbackUserData *>(userdata);
  const int3 &tri = data->sys->heat.corner_tris[index];
  const Span<int> corner_verts = data->sys->heat.corner_verts;
  const float (*verts)[3] = data->sys->heat.verts;
  const float *vtri_co[3];
  float dist_test;

  vtri_co[0] = verts[corner_verts[tri[0]]];
  vtri_co[1] = verts[corner_verts[tri[1]]];
  vtri_co[2] = verts[corner_verts[tri[2]]];

#ifdef USE_KDOPBVH_WATERTIGHT
  if (isect_ray_tri_watertight_v3(data->start, ray->isect_precalc,
                                  UNPACK3(vtri_co), &dist_test, nullptr))
#else
  UNUSED_VARS(ray);
  if (isect_ray_tri_v3(data->start, data->vec, UNPACK3(vtri_co), &dist_test,
                       nullptr))
#endif
  {
    if (dist_test < hit->dist) {
      float n[3];
      normal_tri_v3(n, UNPACK3(vtri_co));
      if (dot_v3v3(n, data->vec) < -1e-5f) {
        hit->index = index;
        hit->dist = dist_test;
      }
    }
  }
}

/* Ray-tracing for vertex to bone/vertex visibility. */
static void heat_ray_tree_create(LaplacianSystem *sys) {
  const int3 *corner_tris = sys->heat.corner_tris;
  const Span<int> corner_verts = sys->heat.corner_verts;
  const float (*verts)[3] = sys->heat.verts;
  int tris_num = sys->heat.tris_num;
  int verts_num = sys->heat.verts_num;
  int a;

  sys->heat.bvhtree = BLI_bvhtree_new(tris_num, 0.0f, 4, 6);
  sys->heat.vltree =
      MEM_new_array_zeroed<const int3 *>(verts_num, "HeatVFaces");

  for (a = 0; a < tris_num; a++) {
    const int3 &tri = corner_tris[a];
    float bb[6];
    int vtri[3];

    vtri[0] = corner_verts[tri[0]];
    vtri[1] = corner_verts[tri[1]];
    vtri[2] = corner_verts[tri[2]];

    INIT_MINMAX(bb, bb + 3);
    minmax_v3v3_v3(bb, bb + 3, verts[vtri[0]]);
    minmax_v3v3_v3(bb, bb + 3, verts[vtri[1]]);
    minmax_v3v3_v3(bb, bb + 3, verts[vtri[2]]);

    BLI_bvhtree_insert(sys->heat.bvhtree, a, bb, 2);

    /* Setup inverse pointers to use on isect.orig */
    sys->heat.vltree[vtri[0]] = &tri;
    sys->heat.vltree[vtri[1]] = &tri;
    sys->heat.vltree[vtri[2]] = &tri;
  }

  BLI_bvhtree_balance(sys->heat.bvhtree);
}

static int heat_ray_source_visible(LaplacianSystem *sys, int vertex,
                                   int source) {
  BVHTreeRayHit hit;
  BVHCallbackUserData data;
  const int3 *lt;
  float end[3];
  int visible;

  lt = sys->heat.vltree[vertex];
  if (lt == nullptr) {
    return 1;
  }

  data.sys = sys;
  copy_v3_v3(data.start, sys->heat.verts[vertex]);

  closest_to_line_segment_v3(end, data.start, sys->heat.root[source],
                             sys->heat.tip[source]);

  sub_v3_v3v3(data.vec, end, data.start);
  madd_v3_v3v3fl(data.start, data.start, data.vec, 1e-5);
  mul_v3_fl(data.vec, 1.0f - 2e-5f);

  /* pass normalized vec + distance to bvh */
  hit.index = -1;
  hit.dist = normalize_v3(data.vec);

  visible =
      BLI_bvhtree_ray_cast(sys->heat.bvhtree, data.start, data.vec, 0.0f, &hit,
                           bvh_callback, static_cast<void *>(&data)) == -1;

  return visible;
}

static float heat_source_distance(LaplacianSystem *sys, int vertex,
                                  int source) {
  float closest[3], d[3], dist, cosine;

  /* compute Euclidean distance */
  closest_to_line_segment_v3(closest, sys->heat.verts[vertex],
                             sys->heat.root[source], sys->heat.tip[source]);

  sub_v3_v3v3(d, sys->heat.verts[vertex], closest);
  dist = normalize_v3(d);

  /* if the vertex normal does not point along the bone, increase distance */
  cosine = dot_v3v3(d, sys->heat.vert_normals[vertex]);

  return dist / (0.5f * (cosine + 1.001f));
}

static int heat_source_closest(LaplacianSystem *sys, int vertex, int source) {
  float dist;

  dist = heat_source_distance(sys, vertex, source);

  if (dist <= sys->heat.mindist[vertex] * (1.0f + DISTANCE_EPSILON)) {
    if (heat_ray_source_visible(sys, vertex, source)) {
      return 1;
    }
  }

  return 0;
}

static void heat_set_H(LaplacianSystem *sys, int vertex) {
  float dist, mindist, h;
  int j, numclosest = 0;

  mindist = 1e10;

  /* compute minimum distance */
  for (j = 0; j < sys->heat.numsource; j++) {
    dist = heat_source_distance(sys, vertex, j);

    mindist = std::min(dist, mindist);
  }

  sys->heat.mindist[vertex] = mindist;

  /* count number of sources with approximately this minimum distance */
  for (j = 0; j < sys->heat.numsource; j++) {
    if (heat_source_closest(sys, vertex, j)) {
      numclosest++;
    }
  }

  sys->heat.p[vertex] = (numclosest > 0) ? 1.0f / numclosest : 0.0f;

  /* compute H entry */
  if (numclosest > 0) {
    mindist = max_ff(mindist, 1e-4f);
    h = numclosest * C_WEIGHT / (mindist * mindist);
  } else {
    h = 0.0f;
  }

  sys->heat.H[vertex] = h;
}

static void heat_calc_vnormals(LaplacianSystem *sys) {
  float fnor[3];
  int a, v1, v2, v3, (*face)[3];

  sys->heat.vert_normals =
      MEM_new_array_zeroed<float[3]>(sys->verts_num, "HeatVNors");

  for (a = 0, face = sys->faces; a < sys->faces_num; a++, face++) {
    v1 = (*face)[0];
    v2 = (*face)[1];
    v3 = (*face)[2];

    normal_tri_v3(fnor, sys->verts[v1], sys->verts[v2], sys->verts[v3]);

    add_v3_v3(sys->heat.vert_normals[v1], fnor);
    add_v3_v3(sys->heat.vert_normals[v2], fnor);
    add_v3_v3(sys->heat.vert_normals[v3], fnor);
  }

  for (a = 0; a < sys->verts_num; a++) {
    normalize_v3(sys->heat.vert_normals[a]);
  }
}

static void heat_laplacian_create(LaplacianSystem *sys) {
  const int3 *corner_tris = sys->heat.corner_tris;
  const Span<int> corner_verts = sys->heat.corner_verts;
  int tris_num = sys->heat.tris_num;
  int verts_num = sys->heat.verts_num;
  int a;

  /* heat specific definitions */
  sys->heat.mindist = MEM_new_array_zeroed<float>(verts_num, "HeatMinDist");
  sys->heat.H = MEM_new_array_zeroed<float>(verts_num, "HeatH");
  sys->heat.p = MEM_new_array_zeroed<float>(verts_num, "HeatP");

  /* add verts and faces to laplacian */
  for (a = 0; a < verts_num; a++) {
    laplacian_add_vertex(sys, sys->heat.verts[a], 0);
  }

  for (a = 0; a < tris_num; a++) {
    int vtri[3];
    vtri[0] = corner_verts[corner_tris[a][0]];
    vtri[1] = corner_verts[corner_tris[a][1]];
    vtri[2] = corner_verts[corner_tris[a][2]];
    laplacian_add_triangle(sys, UNPACK3(vtri));
  }

  /* for distance computation in set_H */
  heat_calc_vnormals(sys);

  for (a = 0; a < verts_num; a++) {
    heat_set_H(sys, a);
  }
}

static void heat_system_free(LaplacianSystem *sys) {
  BLI_bvhtree_free(sys->heat.bvhtree);
  MEM_delete(sys->heat.vltree);
  MEM_delete(sys->heat.corner_tris);

  MEM_delete(sys->heat.mindist);
  MEM_delete(sys->heat.H);
  MEM_delete(sys->heat.p);
  MEM_delete(sys->heat.vert_normals);
}

float bone_heat_limit_weight(float weight) {
  float t;

  if (weight < WEIGHT_LIMIT_END) {
    return 0.0f;
  }
  if (weight < WEIGHT_LIMIT_START) {
    t = (weight - WEIGHT_LIMIT_END) / (WEIGHT_LIMIT_START - WEIGHT_LIMIT_END);
    return t * WEIGHT_LIMIT_START;
  }
  return weight;
}

BoneHeatWeighting::BoneHeatWeighting(const Mesh &mesh,
                                     const Span<float3> positions,
                                     const Span<float3> roots,
                                     const Span<float3> tips) {
  BLI_assert(positions.size() == mesh.verts_num);
  BLI_assert(roots.size() == tips.size());

  const int tris_num = poly_to_tri_count(mesh.faces_num, mesh.corners_num);
  system_ = laplacian_system_construct_begin(mesh.verts_num, tris_num, 1);
  int3 *corner_tris = MEM_new_array_uninitialized<int3>(tris_num, __func__);
  const Span<int> corner_verts = mesh.corner_verts();
  bke::mesh::corner_tris_calc(mesh.vert_positions(), mesh.faces(), corner_verts,
                              {corner_tris, tris_num});

  system_->heat.tris_num = tris_num;
  system_->heat.corner_tris = corner_tris;
  system_->heat.corner_verts = corner_verts;
  system_->heat.verts_num = mesh.verts_num;
  system_->heat.verts = reinterpret_cast<const float (*)[3]>(positions.data());
  system_->heat.root = reinterpret_cast<const float (*)[3]>(roots.data());
  system_->heat.tip = reinterpret_cast<const float (*)[3]>(tips.data());
  system_->heat.numsource = int(roots.size());

  heat_ray_tree_create(system_);
  heat_laplacian_create(system_);
  laplacian_system_construct_end(system_);
}

BoneHeatWeighting::~BoneHeatWeighting() {
  heat_system_free(system_);
  laplacian_system_delete(system_);
}

bool BoneHeatWeighting::solve(const int source,
                              const MutableSpan<float> weights) {
  BLI_assert(source >= 0 && source < system_->heat.numsource);
  BLI_assert(weights.size() == system_->verts_num);
  laplacian_begin_solve(system_, -1);
  for (const int vert : weights.index_range()) {
    if (heat_source_closest(system_, vert, source)) {
      laplacian_add_right_hand_side(
          system_, vert, system_->heat.H[vert] * system_->heat.p[vert]);
    }
  }
  if (!laplacian_system_solve(system_)) {
    return false;
  }
  for (const int vert : weights.index_range()) {
    weights[vert] = laplacian_system_get_solution(system_, vert);
  }
  return true;
}

} // namespace blender::geometry
