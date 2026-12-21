/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * \ingroup bke
 *
 * #SurfaceGeometry is a first-class parametric NURBS Surface and B-Rep Polysurface/Solid
 * container for Geometry Nodes.
 *
 * Architecture (3-Tier CAD / Rhino / OpenNURBS design):
 *  1. Tensor-product rational NURBS surfaces (control points on AttrDomain::Point,
 *     per-surface metadata & attributes on AttrDomain::Face).
 *  2. 2D UV trimming loops (NurbsCurve2D pcurves in surface parameter domain [u0,u1]x[v0,v1]).
 *  3. 3D B-Rep topology (Shells -> Faces -> Loops -> Trims/Coedges <-> Edges -> Vertices,
 *     with per-edge attributes on AttrDomain::Edge).
 */

#include <functional>
#include <optional>
#include <string>

#include "BLI_array.hh"
#include "BLI_bounds_types.hh"
#include "BLI_index_mask_fwd.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_memory_counter_fwd.hh"
#include "BLI_mutex.hh"
#include "BLI_offset_indices.hh"
#include "BLI_shared_cache.hh"
#include "BLI_span.hh"
#include "BLI_vector.hh"

#include "BKE_attribute_filter.hh"
#include "BKE_attribute_storage.hh"

namespace blender {

struct Mesh;

namespace bke {

class AttributeAccessor;
class MutableAttributeAccessor;
struct AttributeAccessorFunctions;

enum class SurfaceKnotMode : int8_t {
  ClampedUniform = 0,
  Periodic = 1,
  Bezier = 2,
  Custom = 3,
};

enum class SurfaceDisplayMode : int8_t {
  Shaded = 0,
  Zebra = 1,
  EnvMap = 2,
  GaussianCurvature = 3,
  MeanCurvature = 4,
  DraftAngle = 5,
};

/** Exact rational 2D NURBS curve in surface (u, v) parameter space. */
struct NurbsCurve2D {
  int8_t order = 2; /* degree + 1 */
  bool cyclic = false;
  Vector<double2> control_points;
  Vector<double> weights; /* Empty means non-rational (all weights = 1.0). */
  Vector<double> knots;   /* Length = control_points.size() + order (or periodic). */

  double2 domain() const;
  double2 evaluate(double t) const;
  double2 evaluate_derivative(double t) const;
};

/** Exact rational 3D NURBS curve for B-Rep edges. */
struct NurbsCurve3D {
  int8_t order = 2;
  bool cyclic = false;
  Vector<double3> control_points;
  Vector<double> weights;
  Vector<double> knots;

  double2 domain() const;
  double3 evaluate(double t) const;
  double3 evaluate_derivative(double t) const;
};

struct BRepVertex {
  double3 position = double3(0.0);
  double tolerance = 1e-4;
};

struct BRepEdge {
  int curve3d_index = -1;
  int vertex_start = -1;
  int vertex_end = -1;
  double tolerance_3d = 1e-4;
  Vector<int, 2> trim_indices; /* 1 = naked, 2 = manifold seam, >2 = non-manifold. */
};

struct BRepTrim {
  int pcurve_index = -1;
  int edge_index = -1; /* -1 for singular/pole trims. */
  int loop_index = -1;
  bool reversed_wrt_edge = false;
  double tolerance_uv = 1e-6;
};

struct BRepLoop {
  enum class Type : int8_t {
    Outer = 0,
    Inner = 1,
  };
  Type type = Type::Outer;
  int face_index = -1;
  int trim_start = 0;
  int trim_count = 0;
};

struct BRepShell {
  Vector<int> face_indices;
  bool is_closed_solid = false;
};

/** Result of analytical surface evaluation at (u, v). */
struct SurfaceEvalResult {
  double3 position = double3(0.0);
  double3 du = double3(0.0);
  double3 dv = double3(0.0);
  double3 duu = double3(0.0);
  double3 duv = double3(0.0);
  double3 dvv = double3(0.0);
  double3 normal = double3(0.0, 0.0, 1.0);
  bool valid = false;
};

/** Analytical differential geometry curvatures at (u, v). */
struct SurfaceCurvatureResult {
  double gaussian = 0.0; /* K = k1 * k2 */
  double mean = 0.0;     /* H = 0.5 * (k1 + k2) */
  double k1 = 0.0;       /* Max principal curvature */
  double k2 = 0.0;       /* Min principal curvature */
  double3 dir1 = double3(1.0, 0.0, 0.0);
  double3 dir2 = double3(0.0, 1.0, 0.0);
  double3 normal = double3(0.0, 0.0, 1.0);
  bool valid = false;
};

/**
 * Callback signature for overriding the render tessellator from bf_geometry
 * (for watertight CDT trimmed tessellation without circular BKE->GEO dependency).
 */
using SurfaceTessellatorFn = Mesh *(*)(const class SurfaceGeometry &surface);

class SurfaceGeometry {
 public:
  /* --- 1. Tensor-product NURBS surface arrays --- */
  int surfaces_num_ = 0;
  int control_points_num_ = 0;

  /** Offsets into control point array for each surface (size = surfaces_num_ + 1). */
  Vector<int> cp_offsets_;
  Vector<int> count_u_;
  Vector<int> count_v_;
  Vector<int8_t> order_u_;
  Vector<int8_t> order_v_;
  Vector<bool> cyclic_u_;
  Vector<bool> cyclic_v_;
  Vector<SurfaceKnotMode> knot_mode_u_;
  Vector<SurfaceKnotMode> knot_mode_v_;

  /** Flattened double-precision knot vectors per surface. */
  Vector<int> knot_u_offsets_;
  Vector<double> knots_u_;
  Vector<int> knot_v_offsets_;
  Vector<double> knots_v_;

  /**
   * Attributes across 3 domains:
   *  - AttrDomain::Point: control points ("position" float3, "nurbs_weight" float, custom...)
   *  - AttrDomain::Face:  surfaces/faces ("material_index" int, "surface_flipped" bool,
   *                       "shell_id" int, "display_mode" int8, "display_param" float4, custom...)
   *  - AttrDomain::Edge:  B-Rep edges ("edge_tolerance" float, "crease" float, custom...)
   */
  AttributeStorage attributes_;

  /* --- 2. Trimming & B-Rep topology --- */
  Vector<NurbsCurve2D> pcurves_2d_;
  Vector<NurbsCurve3D> curves_3d_;
  Vector<BRepVertex> vertices_;
  Vector<BRepEdge> edges_;
  Vector<BRepTrim> trims_;
  Vector<BRepLoop> loops_;
  /** Offsets into loops_ per face (size = surfaces_num_ + 1). */
  Vector<int> face_loop_offsets_;
  Vector<BRepShell> shells_;

  /* --- 3. Lazy caches --- */
  mutable SharedCache<std::optional<Bounds<float3>>> bounds_cache_;

 public:
  SurfaceGeometry();
  SurfaceGeometry(const SurfaceGeometry &other);
  SurfaceGeometry(SurfaceGeometry &&other) noexcept;
  ~SurfaceGeometry();

  SurfaceGeometry &operator=(const SurfaceGeometry &other);
  SurfaceGeometry &operator=(SurfaceGeometry &&other) noexcept;

  /* --- Counts & basic queries --- */
  int surfaces_num() const { return surfaces_num_; }
  int control_points_num() const { return control_points_num_; }
  int edges_num() const { return int(edges_.size()); }
  bool is_empty() const { return surfaces_num_ == 0; }

  IndexRange surfaces_range() const { return IndexRange(surfaces_num_); }
  IndexRange control_points_range() const { return IndexRange(control_points_num_); }
  OffsetIndices<int> cp_by_surface() const { return OffsetIndices<int>(cp_offsets_.as_span()); }
  OffsetIndices<int> knots_u_by_surface() const
  {
    return OffsetIndices<int>(knot_u_offsets_.as_span());
  }
  OffsetIndices<int> knots_v_by_surface() const
  {
    return OffsetIndices<int>(knot_v_offsets_.as_span());
  }
  OffsetIndices<int> loops_by_surface() const
  {
    return OffsetIndices<int>(face_loop_offsets_.as_span());
  }

  bool is_trimmed(int surface_index) const;
  int loops_num_for_surface(int surface_index) const;

  /* --- Control point & attribute spans --- */
  Span<float3> positions() const;
  MutableSpan<float3> positions_for_write();

  /** Returns optional weight span if rational weights are stored; empty span means all 1.0. */
  Span<float> weights() const;
  MutableSpan<float> weights_for_write();
  float control_point_weight(int cp_index) const;

  /** Convenience accessor for control point index (u_idx, v_idx) on surface_index. */
  int cp_index(int surface_index, int u_idx, int v_idx) const
  {
    return cp_offsets_[surface_index] + v_idx * count_u_[surface_index] + u_idx;
  }

  Span<double> surface_knots_u(int surface_index) const;
  Span<double> surface_knots_v(int surface_index) const;
  double2 domain_u(int surface_index) const;
  double2 domain_v(int surface_index) const;

  /* --- Construction helpers --- */
  /**
   * Append a tensor-product NURBS surface.
   * Control points are laid out in row-major order: `cps[v * nu + u]`.
   * If `knots_u` or `knots_v` are empty, clamped-uniform (or periodic) knots are generated.
   * Returns the index of the newly added surface.
   */
  int add_surface(int nu,
                  int nv,
                  int order_u,
                  int order_v,
                  bool cyclic_u,
                  bool cyclic_v,
                  Span<float3> cps,
                  Span<float> weights = {},
                  Span<double> knots_u = {},
                  Span<double> knots_v = {},
                  SurfaceKnotMode mode_u = SurfaceKnotMode::ClampedUniform,
                  SurfaceKnotMode mode_v = SurfaceKnotMode::ClampedUniform);

  /** Add a 2D UV trimming loop to an existing face. */
  int add_trim_loop(int face_index,
                    BRepLoop::Type type,
                    Span<NurbsCurve2D> pcurves,
                    Span<NurbsCurve3D> curves_3d = {});

  /** Remove all trimming loops on a face (or only inner hole loops). */
  void untrim_face(int face_index, bool keep_outer_loop = false);

  /** Build default boundary trims/edges for an untrimmed face (useful before B-Rep Join/Trim). */
  void ensure_boundary_loops(int face_index);

  /* --- Analytical Evaluation (double precision) --- */
  SurfaceEvalResult evaluate(int surface_index, double u, double v) const;
  SurfaceCurvatureResult evaluate_curvature(int surface_index, double u, double v) const;

  /** Test whether (u, v) lies inside the face's trimming loops (always true if untrimmed). */
  bool is_point_inside_trim(int surface_index, double u, double v) const;

  /* --- Geometry operations --- */
  void transform(const float4x4 &matrix);
  void translate(const float3 &translation);

  /** Keep only surfaces in `mask`, rebuilding control points, knots, and B-Rep topology. */
  void remove_surfaces(const IndexMask &mask, const AttributeFilter &attribute_filter = {});

  /** Merge multiple SurfaceGeometry instances into a new SurfaceGeometry. */
  static SurfaceGeometry join(Span<const SurfaceGeometry *> sources);

  /* --- Bounds, caching, memory, attributes --- */
  std::optional<Bounds<float3>> bounds_min_max() const;
  void tag_positions_changed();
  void tag_topology_changed();

  bool owns_direct_data() const;
  void ensure_owns_direct_data();
  void count_memory(MemoryCounter &memory) const;

  AttributeAccessor attributes() const;
  MutableAttributeAccessor attributes_for_write();

  /* --- Render tessellation --- */
  /** Generates a Mesh for viewport/Cycles/EEVEE rendering. Caller owns returned Mesh. */
  Mesh *tessellate_for_render() const;

  /** Register an enhanced tessellator (e.g. watertight CDT from bf_geometry). */
  static void set_render_tessellator(SurfaceTessellatorFn fn);

  /* --- Utility knot helpers --- */
  static Vector<double> generate_knots(int count, int order, bool cyclic, SurfaceKnotMode mode);
  static int find_knot_span(int n, int degree, double u, Span<double> knots);
  static void eval_basis_ders(
      int span, double u, int degree, int max_der, Span<double> knots, double *ders_out);
};

}  // namespace bke
}  // namespace blender
