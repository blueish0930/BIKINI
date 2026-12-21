/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Exact rational NURBS analytical primitives (Plane, Sphere, Cylinder, Cone, Torus, Quadrics,
 * B-Rep Box, 4-Point Patch, Bicubic Hermite Patch).
 */

#include <algorithm>
#include <cmath>

#include "BLI_math_base.hh"
#ifndef M_PI
#  define M_PI 3.14159265358979323846
#endif
#include "BLI_math_vector.hh"

#include "GEO_nurbs_surface.hh"

namespace blender::geometry::nurbs {

using bke::SurfaceGeometry;
using bke::SurfaceKnotMode;

/* Build exact rational circular arc in XY plane from angle a0 to a1 with radius r. */
static void build_rational_arc(const double r,
                               const double a0,
                               const double a1,
                               Vector<double2> &r_pts,
                               Vector<double> &r_weights,
                               Vector<double> &r_knots)
{
  const double sweep = std::clamp(a1 - a0, 1e-4, 2.0 * M_PI);
  const int n_arcs = std::max(1, int(std::ceil(sweep / (0.5 * M_PI))));
  const double dtheta = sweep / double(n_arcs);
  const double w1 = std::cos(0.5 * dtheta);

  r_pts.resize(2 * n_arcs + 1);
  r_weights.resize(2 * n_arcs + 1, 1.0);

  double angle = a0;
  double2 p0(r * std::cos(angle), r * std::sin(angle));
  double2 t0(-std::sin(angle), std::cos(angle));
  r_pts[0] = p0;
  r_weights[0] = 1.0;

  for (int i = 0; i < n_arcs; i++) {
    angle += dtheta;
    const double2 p2(r * std::cos(angle), r * std::sin(angle));
    const double2 t2(-std::sin(angle), std::cos(angle));
    /* Intersection of tangents at p0 and p2 gives exact rational midpoint p1. */
    const double det = t0.x * (-t2.y) - t0.y * (-t2.x);
    double2 p1 = 0.5 * (p0 + p2);
    if (std::abs(det) > 1e-12) {
      const double2 rhs = p2 - p0;
      const double s = (rhs.x * (-t2.y) - rhs.y * (-t2.x)) / det;
      p1 = p0 + t0 * s;
    }
    r_pts[2 * i + 1] = p1;
    r_weights[2 * i + 1] = w1;
    r_pts[2 * i + 2] = p2;
    r_weights[2 * i + 2] = 1.0;
    p0 = p2;
    t0 = t2;
  }

  /* Piecewise quadratic knots: [0,0,0, 1/n,1/n, ..., 1,1,1]. */
  r_knots.clear();
  r_knots.append(0.0);
  r_knots.append(0.0);
  r_knots.append(0.0);
  for (int i = 1; i < n_arcs; i++) {
    const double kn = double(i) / double(n_arcs);
    r_knots.append(kn);
    r_knots.append(kn);
  }
  r_knots.append(1.0);
  r_knots.append(1.0);
  r_knots.append(1.0);
}

SurfaceGeometry create_plane(const float size_x,
                             const float size_y,
                             const int nu_in,
                             const int nv_in,
                             const int order_u,
                             const int order_v)
{
  const int nu = std::clamp(nu_in, 2, 128);
  const int nv = std::clamp(nv_in, 2, 128);
  Vector<float3> cps(nu * nv);
  for (int v = 0; v < nv; v++) {
    const float y = (float(v) / float(nv - 1) - 0.5f) * size_y;
    for (int u = 0; u < nu; u++) {
      const float x = (float(u) / float(nu - 1) - 0.5f) * size_x;
      cps[v * nu + u] = float3(x, y, 0.0f);
    }
  }
  SurfaceGeometry srf;
  srf.add_surface(nu, nv, std::clamp(order_u, 2, nu), std::clamp(order_v, 2, nv), false, false, cps);
  return srf;
}

SurfaceGeometry create_sphere(const float radius,
                              const float u_min,
                              const float u_max,
                              const float v_min,
                              const float v_max)
{
  const double r = std::max(1e-5, double(radius));
  Vector<double2> arc_u, arc_v;
  Vector<double> wu, wv, ku, kv;
  build_rational_arc(1.0, double(u_min), double(u_max), arc_u, wu, ku);
  build_rational_arc(r,
                     std::clamp(double(v_min), -0.5 * M_PI, 0.5 * M_PI - 1e-4),
                     std::clamp(double(v_max), -0.5 * M_PI + 1e-4, 0.5 * M_PI),
                     arc_v,
                     wv,
                     kv);

  const int nu = int(arc_u.size());
  const int nv = int(arc_v.size());
  Vector<float3> cps(nu * nv);
  Vector<float> ws(nu * nv);

  for (int j = 0; j < nv; j++) {
    const double rad_xy = arc_v[j].x;
    const double z = arc_v[j].y;
    for (int i = 0; i < nu; i++) {
      cps[j * nu + i] = float3(float(rad_xy * arc_u[i].x), float(rad_xy * arc_u[i].y), float(z));
      ws[j * nu + i] = float(wu[i] * wv[j]);
    }
  }

  SurfaceGeometry srf;
  srf.add_surface(nu, nv, 3, 3, false, false, cps, ws, ku, kv);
  return srf;
}

static void add_disk_cap(
    SurfaceGeometry &srf, const float radius, const float z, const bool flip)
{
  /* Exact rational polar NURBS disk cap matching the cylinder/cone rational circle boundary
   * (100% smooth circular rim & watertight with the side wall, no jagged trim staircase).
   * v = 0 is the center pole (0, 0, z), v = 1 is the exact rational circle at radius r.
   * For bottom cap (flip = true, -Z normal): U runs forward (+theta) so Su x Sv and Suv x Sv both
   * point strictly along -Z. For top cap (flip = false, +Z normal): U runs reversed (-theta) so
   * both interior and center-pole L'Hopital normals point strictly along +Z. */
  const double r = std::max(1e-5, double(radius));
  Vector<double2> arc_u;
  Vector<double> wu, ku;
  build_rational_arc(r, 0.0, 2.0 * M_PI, arc_u, wu, ku);

  const int nu = int(arc_u.size());
  Vector<float3> cps(nu * 2);
  Vector<float> ws(nu * 2);
  for (int i = 0; i < nu; i++) {
    const int src_i = flip ? i : (nu - 1 - i);
    cps[0 * nu + i] = float3(0.0f, 0.0f, z);
    cps[1 * nu + i] = float3(float(arc_u[src_i].x), float(arc_u[src_i].y), z);
    ws[0 * nu + i] = float(wu[src_i]);
    ws[1 * nu + i] = float(wu[src_i]);
  }
  srf.add_surface(nu, 2, 3, 2, false, false, cps, ws, ku, {0.0, 0.0, 1.0, 1.0});
}

SurfaceGeometry create_cylinder(const float radius,
                                const float height,
                                const float angle,
                                const bool capped)
{
  const double r = std::max(1e-5, double(radius));
  const double h = std::max(1e-5, double(height));
  Vector<double2> arc_u;
  Vector<double> wu, ku;
  build_rational_arc(r, 0.0, double(angle), arc_u, wu, ku);

  const int nu = int(arc_u.size());
  const int nv = 2;
  Vector<float3> cps(nu * nv);
  Vector<float> ws(nu * nv);

  for (int i = 0; i < nu; i++) {
    cps[0 * nu + i] = float3(float(arc_u[i].x), float(arc_u[i].y), float(-0.5 * h));
    cps[1 * nu + i] = float3(float(arc_u[i].x), float(arc_u[i].y), float(0.5 * h));
    ws[0 * nu + i] = float(wu[i]);
    ws[1 * nu + i] = float(wu[i]);
  }

  SurfaceGeometry srf;
  srf.add_surface(nu, nv, 3, 2, false, false, cps, ws, ku, {0.0, 0.0, 1.0, 1.0});
  if (capped && angle >= 6.28f) {
    add_disk_cap(srf, float(r), float(-0.5 * h), true);
    add_disk_cap(srf, float(r), float(0.5 * h), false);
  }
  return srf;
}

SurfaceGeometry create_cone(const float r_bottom,
                            const float r_top,
                            const float height,
                            const float angle,
                            const bool capped)
{
  const double rb = std::max(0.0, double(r_bottom));
  const double rt = std::max(0.0, double(r_top));
  const double h = std::max(1e-5, double(height));
  Vector<double2> arc_u;
  Vector<double> wu, ku;
  build_rational_arc(1.0, 0.0, double(angle), arc_u, wu, ku);

  const int nu = int(arc_u.size());
  Vector<float3> cps(nu * 2);
  Vector<float> ws(nu * 2);
  for (int i = 0; i < nu; i++) {
    cps[0 * nu + i] = float3(float(rb * arc_u[i].x), float(rb * arc_u[i].y), float(-0.5 * h));
    cps[1 * nu + i] = float3(float(rt * arc_u[i].x), float(rt * arc_u[i].y), float(0.5 * h));
    ws[0 * nu + i] = float(wu[i]);
    ws[1 * nu + i] = float(wu[i]);
  }

  SurfaceGeometry srf;
  srf.add_surface(nu, 2, 3, 2, false, false, cps, ws, ku, {0.0, 0.0, 1.0, 1.0});
  if (capped && angle >= 6.28f) {
    if (rb > 1e-4) {
      add_disk_cap(srf, float(rb), float(-0.5 * h), true);
    }
    if (rt > 1e-4) {
      add_disk_cap(srf, float(rt), float(0.5 * h), false);
    }
  }
  return srf;
}

SurfaceGeometry create_torus(const float major_r,
                             const float minor_r,
                             const float u_angle,
                             const float v_angle)
{
  const double R = std::max(1e-4, double(major_r));
  const double r = std::max(1e-5, double(minor_r));
  Vector<double2> arc_u, arc_v;
  Vector<double> wu, wv, ku, kv;
  build_rational_arc(1.0, 0.0, double(u_angle), arc_u, wu, ku);
  build_rational_arc(r, 0.0, double(v_angle), arc_v, wv, kv);

  const int nu = int(arc_u.size());
  const int nv = int(arc_v.size());
  Vector<float3> cps(nu * nv);
  Vector<float> ws(nu * nv);

  for (int j = 0; j < nv; j++) {
    const double rad = R + arc_v[j].x;
    const double z = arc_v[j].y;
    for (int i = 0; i < nu; i++) {
      cps[j * nu + i] = float3(float(rad * arc_u[i].x), float(rad * arc_u[i].y), float(z));
      ws[j * nu + i] = float(wu[i] * wv[j]);
    }
  }
  SurfaceGeometry srf;
  srf.add_surface(nu, nv, 3, 3, false, false, cps, ws, ku, kv);
  return srf;
}

SurfaceGeometry create_quadric(const QuadricType type,
                               const float rx,
                               const float ry,
                               const float rz,
                               const float u_max,
                               const float v_range)
{
  if (type == QuadricType::Ellipsoid) {
    SurfaceGeometry s = create_sphere(1.0f, 0.0f, u_max, -1.5707963f, 1.5707963f);
    MutableSpan<float3> pos = s.positions_for_write();
    for (float3 &p : pos) {
      p *= float3(rx, ry, rz);
    }
    s.tag_positions_changed();
    return s;
  }
  const int nu = 9;
  const int nv = 5;
  Vector<float3> cps(nu * nv);
  for (int j = 0; j < nv; j++) {
    const float tv = (type == QuadricType::Paraboloid) ? (float(j) / float(nv - 1)) :
                                                         (2.0f * float(j) / float(nv - 1) - 1.0f);
    for (int i = 0; i < nu; i++) {
      const float ang = u_max * float(i) / float(nu - 1);
      if (type == QuadricType::Paraboloid) {
        const float rad = tv * v_range;
        cps[j * nu + i] = float3(rx * rad * std::cos(ang), ry * rad * std::sin(ang), rz * rad * rad);
      }
      else {
        const float s = tv * v_range;
        const float ch = std::cosh(s);
        const float sh = std::sinh(s);
        cps[j * nu + i] = float3(rx * ch * std::cos(ang), ry * ch * std::sin(ang), rz * sh);
      }
    }
  }
  SurfaceGeometry srf;
  srf.add_surface(nu, nv, 4, 4, false, false, cps);
  return srf;
}

SurfaceGeometry create_box_brep(const float size_x,
                                const float size_y,
                                const float size_z,
                                const int count_x_in,
                                const int count_y_in,
                                const int count_z_in,
                                const int order_in)
{
  const float hx = 0.5f * std::max(1e-4f, std::abs(size_x));
  const float hy = 0.5f * std::max(1e-4f, std::abs(size_y));
  const float hz = 0.5f * std::max(1e-4f, std::abs(size_z));
  const int cx = std::clamp(count_x_in, 2, 64);
  const int cy = std::clamp(count_y_in, 2, 64);
  const int cz = std::clamp(count_z_in, 2, 64);

  SurfaceGeometry srf;
  auto add_face = [&](float3 p00, float3 p10, float3 p01, float3 p11, int nu, int nv) {
    Vector<float3> cps(nu * nv);
    for (int j = 0; j < nv; j++) {
      const float tv = float(j) / float(nv - 1);
      const float3 left = math::interpolate(p00, p01, tv);
      const float3 right = math::interpolate(p10, p11, tv);
      for (int i = 0; i < nu; i++) {
        const float tu = float(i) / float(nu - 1);
        cps[j * nu + i] = math::interpolate(left, right, tu);
      }
    }
    const int ou = std::clamp(order_in, 2, nu);
    const int ov = std::clamp(order_in, 2, nv);
    srf.add_surface(nu, nv, ou, ov, false, false, cps);
  };
  /* +Z, -Z, +X, -X, +Y, -Y with consistent outward normals and matching shared edge counts. */
  add_face({-hx, -hy, hz}, {hx, -hy, hz}, {-hx, hy, hz}, {hx, hy, hz}, cx, cy);
  add_face({-hx, hy, -hz}, {hx, hy, -hz}, {-hx, -hy, -hz}, {hx, -hy, -hz}, cx, cy);
  add_face({hx, -hy, -hz}, {hx, hy, -hz}, {hx, -hy, hz}, {hx, hy, hz}, cy, cz);
  add_face({-hx, hy, -hz}, {-hx, -hy, -hz}, {-hx, hy, hz}, {-hx, -hy, hz}, cy, cz);
  add_face({hx, hy, -hz}, {-hx, hy, -hz}, {hx, hy, hz}, {-hx, hy, hz}, cx, cz);
  add_face({-hx, -hy, -hz}, {hx, -hy, -hz}, {-hx, -hy, hz}, {hx, -hy, hz}, cx, cz);

  bke::BRepShell shell;
  shell.face_indices = {0, 1, 2, 3, 4, 5};
  shell.is_closed_solid = true;
  srf.shells_.append(std::move(shell));
  return srf;
}

SurfaceGeometry create_from_4_points(const float3 p00,
                                     const float3 p10,
                                     const float3 p11,
                                     const float3 p01,
                                     const bool is_triangle)
{
  SurfaceGeometry srf;
  const float3 q01 = is_triangle ? p11 : p01;
  srf.add_surface(2, 2, 2, 2, false, false, {p00, p10, q01, p11});
  return srf;
}

SurfaceGeometry create_hermite_patch(const float3 corners[4],
                                     const float3 du[4],
                                     const float3 dv[4],
                                     const float3 twists[4])
{
  /* Convert bicubic Hermite patch (corners: 00, 10, 01, 11) to 4x4 Bezier/NURBS control grid. */
  auto hermite_to_bezier_1d = [](float3 p0, float3 p1, float3 t0, float3 t1, float3 out[4]) {
    out[0] = p0;
    out[1] = p0 + t0 / 3.0f;
    out[2] = p1 - t1 / 3.0f;
    out[3] = p1;
  };

  float3 b0[4], b3[4], d0[4], d3[4];
  hermite_to_bezier_1d(corners[0], corners[1], du[0], du[1], b0);
  hermite_to_bezier_1d(corners[2], corners[3], du[2], du[3], b3);
  hermite_to_bezier_1d(dv[0], dv[1], twists[0], twists[1], d0);
  hermite_to_bezier_1d(dv[2], dv[3], twists[2], twists[3], d3);

  Vector<float3> cps(16);
  for (int i = 0; i < 4; i++) {
    float3 col[4];
    hermite_to_bezier_1d(b0[i], b3[i], d0[i], d3[i], col);
    for (int j = 0; j < 4; j++) {
      cps[j * 4 + i] = col[j];
    }
  }
  SurfaceGeometry srf;
  srf.add_surface(4, 4, 4, 4, false, false, cps);
  return srf;
}

}  // namespace blender::geometry::nurbs
