/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * \ingroup geo
 *
 * Unified C++ API for the native NURBS Parametric Surface & B-Rep Solid kernel.
 */

#include <string>

#include "BLI_array.hh"
#include "BLI_index_mask.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_vector.hh"

#include "BKE_curves.hh"
#include "BKE_geometry_set.hh"
#include "BKE_surface_geometry.hh"

namespace blender::geometry::nurbs {

/* -------------------------------------------------------------------- */
/** \name Enums & Result Structs
 * \{ */

enum class CurveParamMode : int8_t {
  Uniform = 0,
  Chord = 1,
  Centripetal = 2,
};

enum class ConicType : int8_t {
  Circle = 0,
  Arc3Points = 1,
  Ellipse = 2,
  Parabola = 3,
  Hyperbola = 4,
};

enum class ExtendMode : int8_t {
  Linear = 0,
  Smooth = 1,
  Arc = 2,
};

enum class LoftType : int8_t {
  Normal = 0,
  Loose = 1,
  Tight = 2,
  Straight = 3,
  Developable = 4,
};

enum class SweepFrameMode : int8_t {
  Freeform = 0,
  RoadlikeZ = 1,
  Frenet = 2,
};

enum class QuadricType : int8_t {
  Ellipsoid = 0,
  Paraboloid = 1,
  Hyperboloid = 2,
};

enum class BorderFilter : int8_t {
  All = 0,
  Outer = 1,
  Inner = 2,
  Naked = 3,
  NonManifold = 4,
};

enum class BooleanOp : int8_t {
  Union = 0,
  Difference = 1,
  Intersection = 2,
  Split = 3,
};

enum class FilletSectionType : int8_t {
  CircularG1 = 0,
  BlendG2 = 1,
  Chordal = 2,
};

enum class DeformMode : int8_t {
  Twist = 0,
  Bend = 1,
  Taper = 2,
};

enum class TessellateMode : int8_t {
  AdaptiveCAD = 0,
  UniformUV = 1,
  QuadDominant = 2,
};

enum class SurfaceToCurvesMode : int8_t {
  Isocurves = 0,
  ControlGrid = 1,
  Borders = 2,
};

struct ClosestPointResult {
  float3 position = float3(0.0f);
  float3 normal = float3(0.0f, 0.0f, 1.0f);
  float2 uv = float2(0.0f);
  float distance = 0.0f;
  int face_index = -1;
};

struct RaycastResult {
  bool hit = false;
  float3 position = float3(0.0f);
  float3 normal = float3(0.0f, 0.0f, 1.0f);
  float2 uv = float2(0.0f);
  float distance = 0.0f;
  int face_index = -1;
};

struct SSIResult {
  bke::CurvesGeometry curves_3d;
  Vector<bke::NurbsCurve2D> pcurves_a;
  Vector<bke::NurbsCurve2D> pcurves_b;
  Vector<int> face_indices_a;
  Vector<int> face_indices_b;
  Vector<float3> intersection_points;
};

struct CSIResult {
  Vector<float3> points;
  Vector<float> curve_params;
  Vector<float2> surface_uvs;
  Vector<int> face_indices;
};

struct ContinuityCheckResult {
  float max_gap = 0.0f;
  float max_g1_angle_deg = 0.0f;
  float max_g2_rel_diff = 0.0f;
  Vector<float3> sample_points;
};

struct MassPropertiesResult {
  double area = 0.0;
  double volume = 0.0;
  double3 centroid = double3(0.0);
  double3 inertia_diag = double3(0.0);
  bool is_closed = false;
};

struct CurveDerivResult {
  float3 position = float3(0.0f);
  float3 d1 = float3(0.0f);
  float3 d2 = float3(0.0f);
  float3 d3 = float3(0.0f);
  float curvature = 0.0f;
  float torsion = 0.0f;
  float4x4 frame = float4x4::identity();
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Registration (Hooks watertight CDT tessellator into BKE)
 * \{ */

void register_surface_tessellator();

/* Exact rational 1D NURBS curve algorithms (Boehm insertion, Tiller removal, Bezier elevation). */
void nurbs_curve_insert_knot_exact(bke::NurbsCurve3D &c, double u, int multiplicity);
void nurbs_curve_remove_knots_exact(bke::NurbsCurve3D &c, double tol);
void nurbs_curve_elevate_degree_exact(bke::NurbsCurve3D &c, int times);

/** \} */

/* -------------------------------------------------------------------- */
/** \name 1. Knot, Degree & Parameterization Ops
 * \{ */

bke::SurfaceGeometry insert_knot(const bke::SurfaceGeometry &src,
                                 bool is_v,
                                 double param,
                                 int multiplicity = 1);
bke::SurfaceGeometry refine_knots(const bke::SurfaceGeometry &src,
                                  int subdivisions_u,
                                  int subdivisions_v);
bke::SurfaceGeometry remove_knot(const bke::SurfaceGeometry &src,
                                 bool is_v,
                                 double tolerance = 1e-4);
bke::SurfaceGeometry change_degree(const bke::SurfaceGeometry &src,
                                   int new_degree_u,
                                   int new_degree_v);
bke::SurfaceGeometry reparameterize(const bke::SurfaceGeometry &src,
                                    double u0,
                                    double u1,
                                    double v0,
                                    double v1,
                                    bool arc_length = false);
bke::SurfaceGeometry flip_or_swap_uv(const bke::SurfaceGeometry &src,
                                     bool flip_u,
                                     bool flip_v,
                                     bool swap_uv,
                                     bool flip_normal);
bke::SurfaceGeometry shift_seam(const bke::SurfaceGeometry &src,
                                double u_shift,
                                double v_shift);
bke::SurfaceGeometry make_periodic_or_clamped(const bke::SurfaceGeometry &src,
                                              bool periodic_u,
                                              bool periodic_v);
bke::SurfaceGeometry rebuild_surface(const bke::SurfaceGeometry &src,
                                     int new_nu,
                                     int new_nv,
                                     int new_order_u,
                                     int new_order_v,
                                     float *r_max_deviation = nullptr);
bke::SurfaceGeometry fit_surface(const bke::SurfaceGeometry &src,
                                 double tolerance,
                                 int max_u = 32,
                                 int max_v = 32);
bke::SurfaceGeometry fair_surface(const bke::SurfaceGeometry &src,
                                  int iterations,
                                  float strength,
                                  int lock_boundary_continuity = 1);
bke::SurfaceGeometry extend_surface(const bke::SurfaceGeometry &src,
                                    int side, /* 0:U-, 1:U+, 2:V-, 3:V+ */
                                    double distance,
                                    ExtendMode mode);
bke::SurfaceGeometry extract_subsurface(const bke::SurfaceGeometry &src,
                                        double u0,
                                        double u1,
                                        double v0,
                                        double v1);
bke::SurfaceGeometry shrink_trimmed_surface(const bke::SurfaceGeometry &src);

/** \} */

/* -------------------------------------------------------------------- */
/** \name 2. Analytical Primitives
 * \{ */

bke::SurfaceGeometry create_plane(float size_x,
                                  float size_y,
                                  int nu = 4,
                                  int nv = 4,
                                  int order_u = 4,
                                  int order_v = 4);
bke::SurfaceGeometry create_sphere(float radius,
                                   float u_min = 0.0f,
                                   float u_max = 6.2831853f,
                                   float v_min = -1.5707963f,
                                   float v_max = 1.5707963f);
bke::SurfaceGeometry create_cylinder(float radius,
                                     float height,
                                     float angle = 6.2831853f,
                                     bool capped = true);
bke::SurfaceGeometry create_cone(float r_bottom,
                                 float r_top,
                                 float height,
                                 float angle = 6.2831853f,
                                 bool capped = true);
bke::SurfaceGeometry create_torus(float major_r,
                                  float minor_r,
                                  float u_angle = 6.2831853f,
                                  float v_angle = 6.2831853f);
bke::SurfaceGeometry create_quadric(QuadricType type,
                                    float rx,
                                    float ry,
                                    float rz,
                                    float u_max = 6.2831853f,
                                    float v_range = 1.0f);
bke::SurfaceGeometry create_box_brep(float size_x,
                                     float size_y,
                                     float size_z,
                                     int count_x = 2,
                                     int count_y = 2,
                                     int count_z = 2,
                                     int order = 2);
bke::SurfaceGeometry create_from_4_points(float3 p00,
                                          float3 p10,
                                          float3 p11,
                                          float3 p01,
                                          bool is_triangle = false);
bke::SurfaceGeometry create_hermite_patch(const float3 corners[4],
                                          const float3 du[4],
                                          const float3 dv[4],
                                          const float3 twists[4]);

/** \} */

/* -------------------------------------------------------------------- */
/** \name 3. NURBS Curve CAD Toolkit (operates on CurvesGeometry)
 * \{ */

bke::CurvesGeometry curve_nurbs_construct(Span<float3> control_points,
                                          Span<float> weights,
                                          int order,
                                          bool cyclic,
                                          Span<float> custom_knots = {});
bke::CurvesGeometry curve_interpolate_points(Span<float3> points,
                                             int order,
                                             CurveParamMode param_mode,
                                             bool cyclic);
bke::CurvesGeometry curve_conic_arc(ConicType type,
                                    float3 p0,
                                    float3 p1,
                                    float3 p2,
                                    float rx,
                                    float ry,
                                    float start_angle,
                                    float end_angle,
                                    float rho = 0.5f);
bke::CurvesGeometry curve_blend(const bke::CurvesGeometry &c1,
                                bool end1,
                                const bke::CurvesGeometry &c2,
                                bool end2,
                                int continuity,
                                float bulge1,
                                float bulge2);
bke::CurvesGeometry curve_match(const bke::CurvesGeometry &src,
                                bool src_end,
                                const bke::CurvesGeometry &target,
                                bool target_end,
                                int continuity,
                                bool average);
bke::CurvesGeometry curve_change_degree(const bke::CurvesGeometry &src, int new_degree);
bke::CurvesGeometry curve_knot_edit(const bke::CurvesGeometry &src,
                                    bool is_remove,
                                    float insert_t,
                                    float remove_tol);
bke::CurvesGeometry curve_rebuild(const bke::CurvesGeometry &src, int new_count, int new_order);
bke::CurvesGeometry curve_fair(const bke::CurvesGeometry &src, int iterations, float strength);
bke::CurvesGeometry curve_offset(const bke::CurvesGeometry &src,
                                 float distance,
                                 float3 normal,
                                 const bke::SurfaceGeometry *on_surface = nullptr);
bke::CurvesGeometry curve_extend(const bke::CurvesGeometry &src,
                                 float start_len,
                                 float end_len,
                                 ExtendMode mode);
bke::CurvesGeometry curve_subcurve(const bke::CurvesGeometry &src, float t0, float t1);
void curve_curve_intersect(const bke::CurvesGeometry &c1,
                           const bke::CurvesGeometry &c2,
                           float tol,
                           Vector<float3> &r_points,
                           Vector<float> &r_t1,
                           Vector<float> &r_t2);
CurveDerivResult curve_eval_derivatives(const bke::CurvesGeometry &curves,
                                        int curve_index,
                                        float t);
void curve_closest_point(const bke::CurvesGeometry &curves,
                         Span<float3> queries,
                         MutableSpan<float3> r_closest,
                         MutableSpan<float> r_t,
                         MutableSpan<float> r_dist);
bke::CurvesGeometry curve_adjust_seam(const bke::CurvesGeometry &src,
                                      float t_seam,
                                      bool make_periodic);

/** \} */

/* -------------------------------------------------------------------- */
/** \name 4. Surface Builders
 * \{ */

bke::SurfaceGeometry surface_extrude(const bke::CurvesGeometry &curves,
                                     float3 direction,
                                     float distance,
                                     bool both_sides,
                                     float draft_angle,
                                     bool to_point,
                                     float3 apex,
                                     bool cap);
bke::SurfaceGeometry surface_extrude_along_curve(const bke::CurvesGeometry &profiles,
                                                 const bke::CurvesGeometry &path);
bke::SurfaceGeometry surface_revolve(const bke::CurvesGeometry &profiles,
                                     float3 axis_origin,
                                     float3 axis_dir,
                                     float start_angle,
                                     float end_angle,
                                     bool cap);
bke::SurfaceGeometry surface_rail_revolve(const bke::CurvesGeometry &profile,
                                          const bke::CurvesGeometry &rail,
                                          float3 axis_origin,
                                          float3 axis_dir);
bke::SurfaceGeometry surface_loft(const bke::CurvesGeometry &profiles,
                                  LoftType type,
                                  bool closed,
                                  bool align_seams,
                                  int order_v = 4);
bke::SurfaceGeometry surface_sweep1(const bke::CurvesGeometry &rail,
                                    const bke::CurvesGeometry &profiles,
                                    SweepFrameMode frame_mode,
                                    bool closed);
bke::SurfaceGeometry surface_sweep2(const bke::CurvesGeometry &rail1,
                                    const bke::CurvesGeometry &rail2,
                                    const bke::CurvesGeometry &profiles,
                                    bool maintain_height,
                                    bool closed);
bke::SurfaceGeometry surface_ruled_developable(const bke::CurvesGeometry &c1,
                                               const bke::CurvesGeometry &c2,
                                               bool developable);
bke::SurfaceGeometry surface_coons_patch(const bke::CurvesGeometry &boundary_curves);
bke::SurfaceGeometry surface_gordon_network(const bke::CurvesGeometry &u_curves,
                                            const bke::CurvesGeometry &v_curves);
bke::SurfaceGeometry surface_patch(const bke::CurvesGeometry *boundary_curves,
                                   Span<float3> interior_points,
                                   int nu,
                                   int nv,
                                   float stiffness,
                                   bool auto_trim = true);
bke::SurfaceGeometry surface_planar(const bke::CurvesGeometry &closed_curves, float tol = 1e-4f);
bke::SurfaceGeometry surface_pipe(const bke::CurvesGeometry &rails,
                                  float radius_start,
                                  float radius_end,
                                  int cap_mode); /* 0:None, 1:Flat, 2:Round */
bke::SurfaceGeometry surface_multipipe(Span<float3> verts,
                                       Span<int2> edges,
                                       float node_radius,
                                       float strut_size,
                                       float offset_ratio,
                                       int cap_mode = 2,
                                       float smooth = 0.5f);
bke::SurfaceGeometry surface_tween(const bke::SurfaceGeometry &srf_a,
                                   const bke::SurfaceGeometry &srf_b,
                                   float factor);
bke::SurfaceGeometry surface_ribbon(const bke::CurvesGeometry &curves,
                                    float width,
                                    float3 normal);

/** \} */

/* -------------------------------------------------------------------- */
/** \name 5. Class-A Continuity, Blending & Morph
 * \{ */

bke::SurfaceGeometry surface_match(const bke::SurfaceGeometry &src,
                                   int src_side,
                                   const bke::SurfaceGeometry &target,
                                   int target_side,
                                   int continuity, /* 0..3 */
                                   bool average,
                                   bool preserve_other);
bke::SurfaceGeometry surface_blend(const bke::SurfaceGeometry &srf_a,
                                   int side_a,
                                   const bke::SurfaceGeometry &srf_b,
                                   int side_b,
                                   int cont_a,
                                   int cont_b,
                                   float bulge_a,
                                   float bulge_b);
bke::SurfaceGeometry surface_merge(const bke::SurfaceGeometry &srf_a,
                                   int side_a,
                                   const bke::SurfaceGeometry &srf_b,
                                   int side_b,
                                   float smoothness);
bke::SurfaceGeometry surface_variable_blend(const bke::SurfaceGeometry &srf_a,
                                            int side_a,
                                            const bke::SurfaceGeometry &srf_b,
                                            int side_b,
                                            float bulge_start,
                                            float bulge_end,
                                            int continuity);
bke::SurfaceGeometry surface_nsided_blend(const bke::CurvesGeometry &boundary_curves,
                                          const bke::SurfaceGeometry *ref_surfaces,
                                          int continuity);
bke::SurfaceGeometry surface_connect(const bke::SurfaceGeometry &srf_a,
                                     const bke::SurfaceGeometry &srf_b,
                                     float tol = 1e-3f);
bke::SurfaceGeometry surface_offset(const bke::SurfaceGeometry &src,
                                    float distance,
                                    bool solid,
                                    bool loose);
bke::SurfaceGeometry surface_variable_offset(const bke::SurfaceGeometry &src,
                                             float dist_u0,
                                             float dist_u1,
                                             float dist_v0,
                                             float dist_v1);
void surface_flow_along_surface(bke::GeometrySet &geo,
                                const bke::SurfaceGeometry &base_srf,
                                const bke::SurfaceGeometry &target_srf,
                                bool rigid,
                                float normal_scale);
bke::SurfaceGeometry surface_flow_along_curve(const bke::SurfaceGeometry &src,
                                              const bke::CurvesGeometry &base_curve,
                                              const bke::CurvesGeometry &target_curve);
bke::SurfaceGeometry surface_cage_edit(const bke::SurfaceGeometry &src,
                                       Span<float3> cage_pts,
                                       int nu,
                                       int nv,
                                       int nw);
bke::SurfaceGeometry surface_deform(const bke::SurfaceGeometry &src,
                                    DeformMode mode,
                                    float factor,
                                    int axis);
void surface_uv_morph(bke::GeometrySet &geo,
                      const bke::SurfaceGeometry &target_srf,
                      float2 u_range,
                      float2 v_range,
                      float height_scale);
bke::SurfaceGeometry surface_unroll_developable(const bke::SurfaceGeometry &src);

/** \} */

/* -------------------------------------------------------------------- */
/** \name 6. Intersections, Projections & Trimming
 * \{ */

ClosestPointResult surface_closest_point(const bke::SurfaceGeometry &srf, float3 query);
RaycastResult surface_raycast(const bke::SurfaceGeometry &srf,
                              float3 origin,
                              float3 dir,
                              float max_dist);
SSIResult surface_ssi(const bke::SurfaceGeometry &srf_a,
                      const bke::SurfaceGeometry &srf_b,
                      float tol = 1e-3f);
CSIResult surface_csi(const bke::CurvesGeometry &curves,
                      const bke::SurfaceGeometry &srf,
                      float tol = 1e-3f);
void surface_project_curve(const bke::CurvesGeometry &curves,
                           const bke::SurfaceGeometry &srf,
                           float3 direction,
                           bke::CurvesGeometry &r_curves_3d,
                           Vector<bke::NurbsCurve2D> &r_pcurves);
void surface_pull_curve(const bke::CurvesGeometry &curves,
                        const bke::SurfaceGeometry &srf,
                        bke::CurvesGeometry &r_curves_3d,
                        Vector<bke::NurbsCurve2D> &r_pcurves);
bke::CurvesGeometry surface_extract_isocurve(const bke::SurfaceGeometry &srf,
                                             bool is_v,
                                             Span<float> params);
bke::CurvesGeometry surface_extract_borders(const bke::SurfaceGeometry &srf, BorderFilter filter);
bke::CurvesGeometry surface_contour_section(const bke::SurfaceGeometry &srf,
                                            float3 origin,
                                            float3 normal,
                                            float spacing,
                                            int count);
bke::CurvesGeometry surface_silhouette(const bke::SurfaceGeometry &srf,
                                       float3 view_dir,
                                       float draft_angle = 0.0f);
bke::CurvesGeometry surface_geodesic(const bke::SurfaceGeometry &srf,
                                     int face_index,
                                     float2 uv_start,
                                     float2 uv_end,
                                     int steps = 32);
bke::CurvesGeometry surface_create_uv_curves(const bke::SurfaceGeometry &srf);
bke::CurvesGeometry surface_apply_uv_curves(const bke::SurfaceGeometry &srf,
                                            const bke::CurvesGeometry &curves_2d);
bke::SurfaceGeometry surface_trim_by_curve(const bke::SurfaceGeometry &srf,
                                           const bke::CurvesGeometry &curves,
                                           float3 proj_dir,
                                           bool keep_inside);
bke::SurfaceGeometry surface_trim_by_surface(const bke::SurfaceGeometry &srf,
                                             const bke::SurfaceGeometry &cutter,
                                             bool keep_positive_side);
bke::SurfaceGeometry surface_split_by_curve(const bke::SurfaceGeometry &srf,
                                            const bke::CurvesGeometry &curves,
                                            float3 proj_dir);
bke::SurfaceGeometry surface_split_by_surface(const bke::SurfaceGeometry &srf,
                                              const bke::SurfaceGeometry &cutter);
bke::SurfaceGeometry surface_split_by_isocurve(const bke::SurfaceGeometry &srf,
                                               bool is_v,
                                               double param);
bke::SurfaceGeometry surface_copy_trim(const bke::SurfaceGeometry &src,
                                       const bke::SurfaceGeometry &dst);

/** \} */

/* -------------------------------------------------------------------- */
/** \name 7. B-Rep Topology, Booleans, Fillets & Solids
 * \{ */

bke::SurfaceGeometry brep_join(const bke::SurfaceGeometry &src, float tol = 1e-3f);
bke::SurfaceGeometry brep_explode(const bke::SurfaceGeometry &src);
bke::SurfaceGeometry brep_cap_planar_holes(const bke::SurfaceGeometry &src, float tol = 1e-3f);
bke::SurfaceGeometry brep_unify_normals(const bke::SurfaceGeometry &src, bool flip = false);
bke::SurfaceGeometry brep_boolean(const bke::SurfaceGeometry &srf_a,
                                  const bke::SurfaceGeometry &srf_b,
                                  BooleanOp op,
                                  float tol = 1e-3f);
bke::SurfaceGeometry surface_fillet(const bke::SurfaceGeometry &srf_a,
                                    const bke::SurfaceGeometry &srf_b,
                                    float radius,
                                    FilletSectionType section_type,
                                    bool trim_originals);
bke::SurfaceGeometry surface_variable_fillet(const bke::SurfaceGeometry &srf_a,
                                             const bke::SurfaceGeometry &srf_b,
                                             float radius_start,
                                             float radius_end,
                                             bool trim_originals);
bke::SurfaceGeometry surface_chamfer(const bke::SurfaceGeometry &srf_a,
                                     const bke::SurfaceGeometry &srf_b,
                                     float dist_a,
                                     float dist_b,
                                     bool trim_originals);
bke::SurfaceGeometry brep_edge_fillet(const bke::SurfaceGeometry &src,
                                      const IndexMask &edge_mask,
                                      float radius,
                                      int continuity = 1);
bke::SurfaceGeometry brep_edge_chamfer(const bke::SurfaceGeometry &src,
                                       const IndexMask &edge_mask,
                                       float distance);
bke::SurfaceGeometry brep_shell_thicken(const bke::SurfaceGeometry &src,
                                        const IndexMask &open_faces_mask,
                                        float thickness);
bke::SurfaceGeometry brep_draft_surface(const bke::CurvesGeometry &profile,
                                        float3 pull_dir,
                                        float draft_angle,
                                        float height);
bke::SurfaceGeometry brep_extract_faces(const bke::SurfaceGeometry &src,
                                        const IndexMask &face_mask,
                                        bool delete_selected);

/** \} */

/* -------------------------------------------------------------------- */
/** \name 8. Analysis, Tessellation, Conversion & CAD I/O
 * \{ */

ContinuityCheckResult surface_edge_continuity_check(const bke::SurfaceGeometry &srf_a,
                                                    const bke::SurfaceGeometry &srf_b,
                                                    int samples = 32);
MassPropertiesResult surface_mass_properties(const bke::SurfaceGeometry &srf);
int surface_point_in_solid(const bke::SurfaceGeometry &srf, float3 point);

Mesh *surface_to_mesh(const bke::SurfaceGeometry &srf,
                      TessellateMode mode = TessellateMode::AdaptiveCAD,
                      float chord_tol = 0.005f,
                      float angle_tol_deg = 15.0f,
                      int res_u = 24,
                      int res_v = 24,
                      bool mark_sharp_edges = true,
                      bool optimal_isocurve_display = false);
bke::SurfaceGeometry mesh_to_surface(const Mesh &mesh,
                                     int nu = 8,
                                     int nv = 8,
                                     int order_u = 4,
                                     int order_v = 4);
bke::SurfaceGeometry subd_to_surface(const Mesh &mesh);
bke::CurvesGeometry surface_to_curves(const bke::SurfaceGeometry &srf,
                                      SurfaceToCurvesMode mode,
                                      int iso_u = 4,
                                      int iso_v = 4);

bke::SurfaceGeometry import_cad_file(const std::string &filepath);
bool export_cad_file(const bke::SurfaceGeometry &srf, const std::string &filepath);

/** \} */

}  // namespace blender::geometry::nurbs
