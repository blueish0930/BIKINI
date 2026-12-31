/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Tag geometry for Jolt Solver + emit collision-shape preview.
 *
 * Mesh is recentered into an Instance so transforms match collision.
 * Shape integers 0–6 match Box Engine so tagged geometry can be reused.
 */

#include "BKE_attribute.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_instances.hh"
#include "BKE_material.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"

#ifdef WITH_BULLET
#  include "RBI_hull_api.h"
#endif

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_map.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "GEO_mesh_primitive_cuboid.hh"
#include "GEO_mesh_primitive_cylinder_cone.hh"
#include "GEO_mesh_primitive_uv_sphere.hh"

#include "box_engine_shared.hh"
#include "node_geo_rbd_world.hh"
#include "node_geometry_util.hh"

#include <string>

namespace blender::nodes::node_geo_jolt_set_rigid_body_cc {

enum class BodyType {
  Static = 0,
  Kinematic = 1,
  Dynamic = 2,
};

enum class ShapeType {
  Sphere = 0,
  Box = 1,
  Capsule = 2,
  ConvexHull = 3,
  BoundingBox = 4,
  TriangleMesh = 5,
  Compound = 6,
  TaperedCapsule = 7,
  Cylinder = 8,
  TaperedCylinder = 9,
  Plane = 10,
  HeightField = 11,
  Empty = 12,
};

enum class DOFType {
  All = 0,
  PlaneXY = 1,
  PlaneXZ = 2,
  PlaneYZ = 3,
  Translation = 4,
  Rotation = 5,
};

static const EnumPropertyItem body_type_items[] = {
    {int(BodyType::Static), "STATIC", 0, N_("Static"), N_("Immovable collider")},
    {int(BodyType::Kinematic),
     "KINEMATIC",
     0,
     N_("Kinematic"),
     N_("Driven by keyframe/node-graph transforms (not simulated); pushes Dynamic bodies with "
        "computed motion velocity")},
    {int(BodyType::Dynamic), "DYNAMIC", 0, N_("Dynamic"), N_("Simulated under gravity / forces")},
};

static const EnumPropertyItem shape_type_items[] = {
    {int(ShapeType::Box),
     "BOX",
     0,
     N_("Box"),
     N_("Box collider fitting geometry bounds (or manual full XYZ extents when Size > 0)")},
    {int(ShapeType::Sphere), "SPHERE", 0, N_("Sphere"), N_("Size.X = diameter")},
    {int(ShapeType::Capsule),
     "CAPSULE",
     0,
     N_("Capsule"),
     N_("Z-up. Size.X/Y = diameter, Size.Z = total height (falls back to Y if Z <= 0)")},
    {int(ShapeType::Cylinder),
     "CYLINDER",
     0,
     N_("Cylinder"),
     N_("Local Z is the cylinder axis. A bare two-ring wheel can recover a baked X "
        "or Y axis when its height matches Size.Z")},
    {int(ShapeType::BoundingBox),
     "BOUNDING_BOX",
     0,
     N_("Bounding Box"),
     N_("Fit a box to the mesh bounds. Preserve the edge orientation of a bare "
        "rectangular cuboid")},
    {int(ShapeType::ConvexHull),
     "CONVEX_HULL",
     0,
     N_("Convex Hull"),
     N_("Convex hull of mesh vertices")},
    {int(ShapeType::Compound),
     "COMPOUND",
     0,
     N_("Compound"),
     N_("One body: convex hull per mesh island")},
    {int(ShapeType::TriangleMesh),
     "TRIANGLE_MESH",
     0,
     N_("Triangle Mesh"),
     N_("Static collider from mesh triangles. Dynamic uses a convex hull instead")},
};

static const EnumPropertyItem dof_items[] = {
    {int(DOFType::All), "ALL", 0, N_("All"), N_("6 DOF")},
    {int(DOFType::PlaneXY), "PLANE_XY", 0, N_("Plane XY"), N_("2D: X/Y + rot Z")},
    {int(DOFType::PlaneXZ), "PLANE_XZ", 0, N_("Plane XZ"), N_("X/Z + rot Y")},
    {int(DOFType::PlaneYZ), "PLANE_YZ", 0, N_("Plane YZ"), N_("Y/Z + rot X")},
    {int(DOFType::Translation), "TRANSLATION", 0, N_("Translation"), N_("No rotation")},
    {int(DOFType::Rotation), "ROTATION", 0, N_("Rotation"), N_("No translation")},
};

namespace attr {
constexpr StringRefNull body_type = "body_type";
constexpr StringRefNull shape_type = "shape_type";
constexpr StringRefNull shape_size = "shape_size";
constexpr StringRefNull density = "density";
constexpr StringRefNull friction = "friction";
constexpr StringRefNull restitution = "restitution";
constexpr StringRefNull radius = "radius";
constexpr StringRefNull linear_damping = "linear_damping";
constexpr StringRefNull angular_damping = "angular_damping";
constexpr StringRefNull sensor = "sensor";
constexpr StringRefNull allowed_dofs = "allowed_dofs";
constexpr StringRefNull convex_radius = "convex_radius";
constexpr StringRefNull radius_top = "radius_top";
constexpr StringRefNull ccd = "ccd";
}  // namespace attr

static std::optional<ShapeType> active_shape_type(const bNode *node)
{
  if (node == nullptr) {
    return std::nullopt;
  }
  const bNodeSocket *sock = bke::node_find_socket(*node, SOCK_IN, "Shape"_ustr);
  if (sock == nullptr || sock->default_value == nullptr || sock->link != nullptr) {
    return std::nullopt;
  }
  return ShapeType(sock->default_value_typed<bNodeSocketValueMenu>()->value);
}

static void node_declare(NodeDeclarationBuilder &b)
{
  const std::optional<ShapeType> active_shape = active_shape_type(b.node_or_null());
  const char *size_desc =
      "Full XYZ extents for Box / Sphere(X) / Capsule(X/Y=diameter, Z=height) / "
      "Cylinder(X/Y=diameter, Z=height). Axes <= 0 automatically fit the geometry bounding box";
  if (active_shape.has_value()) {
    switch (*active_shape) {
      case ShapeType::Box:
        size_desc =
            "Full box width, depth, and height (XYZ) in meters. Components <= 0 automatically fit "
            "the geometry bounding box";
        break;
      case ShapeType::Sphere:
        size_desc =
            "Sphere diameter in meters (uses X component). Leave <= 0 to auto-fit from geometry "
            "bounds";
        break;
      case ShapeType::Capsule:
        size_desc =
            "Z-up capsule dimensions in meters: X/Y = diameter, Z = total height including caps "
            "(<= 0 auto-fits geometry bounds)";
        break;
      case ShapeType::Cylinder:
        size_desc =
            "Z-up cylinder dimensions in meters: X/Y = diameter, Z = total height (<= 0 auto-fits "
            "geometry bounds)";
        break;
      default:
        break;
    }
  }

  b.use_custom_socket_order();

  b.add_output<decl::Bundle>("World"_ustr)
      .bundle_type(rbd_bundles::rbd_world_bundle_type())
      .description("RBD World State Bundle fragment. Combine with Join Bundle → Jolt/Box Solver");
  b.add_output<decl::Geometry>("Collision"_ustr)
      .description("Collision-shape preview. Connect to Viewer");

  b.add_input<decl::Geometry>("Geometry"_ustr)
      .description("Body geometry: Mesh (→ centered instance), Points, or Instances");

  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field()
      .description("Which points/instances receive a rigid body");
  b.add_input<decl::String>("Name Prefix"_ustr)
      .default_value("Body")
      .description("body_name prefix. Duplicates get .001, .002, …");

  b.add_input<decl::Menu>("Body Type"_ustr)
      .static_items(body_type_items)
      .default_value(BodyType::Dynamic)
      .optional_label()
      .description("Static, kinematic, or dynamic rigid body");
  b.add_input<decl::Bool>("Animated"_ustr)
      .default_value(false)
      .evaluated_geometry_field()
      .usage_by_menu("Body Type"_ustr, int(BodyType::Dynamic))
      .description(
          "Temporarily drive this Dynamic body as Kinematic so it follows animation transforms; "
          "turn off (or keyframe/drive via Field or Custom Effector) to hand off seamlessly to "
          "physics simulation");
  b.add_input<decl::Menu>("Shape"_ustr)
      .static_items(shape_type_items)
      .default_value(ShapeType::BoundingBox)
      .optional_label()
      .description("Choose a collision shape. Use instances before rotating geometry to "
        "preserve the local axes of a custom collider");

  b.add_input<decl::Geometry>("Proxy"_ustr)
      .description("Compound only: optional collision mesh")
      .usage_by_menu("Shape"_ustr, int(ShapeType::Compound));

  b.add_input<decl::Vector>("Size"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .subtype(PROP_XYZ)
      .evaluated_geometry_field()
      .description(size_desc)
      .usage_by_menu("Shape"_ustr,
                     {int(ShapeType::Box),
                      int(ShapeType::Sphere),
                      int(ShapeType::Capsule),
                      int(ShapeType::Cylinder)});

  {
    auto &phys = b.add_panel("Physical"_ustr)
                    .default_closed(false)
                    .description("Mass density (kg/m³) and surface contact properties");
    phys.add_input<decl::Float>("Density"_ustr)
        .default_value(1000.0f)
        .min(1e-4f)
        .evaluated_geometry_field()
        .description("Mass density in kg/m³ for Dynamic bodies (water = 1000, wood ≈ 500, stone ≈ 2500)")
        .usage_by_menu("Body Type"_ustr, int(BodyType::Dynamic));
    phys.add_input<decl::Float>("Friction"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .evaluated_geometry_field()
        .description("Coulomb friction coefficient");
    phys.add_input<decl::Float>("Restitution"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .evaluated_geometry_field()
        .description("Bounce coefficient (0 = no bounce, 1 = elastic)");
  }

  {
    auto &adv = b.add_panel("Damping & Motion"_ustr)
                   .default_closed(true)
                   .description(
                       "Damping, allowed degrees of freedom, sensor, and CCD settings");
    adv.add_input<decl::Float>("Linear Damping"_ustr)
        .default_value(0.02f)
        .min(0.0f)
        .description("Linear velocity damping (low values keep falls crisp and natural)");
    adv.add_input<decl::Float>("Angular Damping"_ustr)
        .default_value(0.05f)
        .min(0.0f)
        .description("Angular velocity damping");
    adv.add_input<decl::Menu>("DOFs"_ustr)
        .static_items(dof_items)
        .default_value(DOFType::All)
        .optional_label()
        .description("Allowed translation/rotation axes");
    adv.add_input<decl::Float>("Convex Radius"_ustr)
        .default_value(0.005f)
        .min(0.0f)
        .description("Jolt convex radius (rounded edges). Small values keep stacked boxes flat");
    adv.add_input<decl::Bool>("Sensor"_ustr)
        .default_value(false)
        .description("Report contacts without resolving them");
    adv.add_input<decl::Bool>("CCD"_ustr)
        .default_value(false)
        .description("LinearCast motion quality for fast-moving bodies");
  }
}

/* Transform Geometry bakes a bare mesh's rotation into its vertices. Recover a
 * local collision frame only for unambiguous primitives. Instances already have
 * their own frame, and arbitrary meshes keep their usual axis-aligned bounds. */
static float3x3 primitive_frame(const Mesh &mesh,
                                const ShapeType shape,
                                const float3 center,
                                const float3 half,
                                const float3 requested)
{
  const float3x3 identity = float3x3::identity();
  const Span<float3> verts = mesh.vert_positions();
  if (shape == ShapeType::Cylinder && verts.size() >= 12 && requested.z > 0.0f) {
    /* A wheel extruded along X or Y has two planar ends separated by Size.Z.
     * Reject ambiguous heights, non-circular bounds and meshes with interior rings. */
    const float height = requested.z;
    const float tolerance = height * 1.0e-5f;
    const float diameter = math::max(requested.x, requested.y);
    if (diameter <= 0.0f || math::abs(2.0f * half.z - height) <= tolerance) {
      return identity;
    }
    for (const int axis : {0, 1}) {
      const float width = 2.0f * half[1 - axis];
      if (math::abs(2.0f * half[axis] - height) > tolerance ||
          math::abs(width - height) <= tolerance ||
          math::abs(width - 2.0f * half.z) > 0.05f * diameter ||
          math::abs(width - diameter) > 0.1f * diameter)
      {
        continue;
      }
      int positive = 0;
      for (const float3 &v : verts) {
        const float delta = v[axis] - center[axis];
        if (math::abs(math::abs(delta) - half[axis]) > tolerance) {
          return identity;
        }
        positive += int(delta > 0.0f);
      }
      if (positive * 2 == verts.size()) {
        float3x3 frame = identity;
        frame[axis] = identity[2];
        frame[2] = -identity[axis];
        return frame;
      }
    }
  }
  if (shape != ShapeType::BoundingBox || verts.size() != 8 || mesh.edges_num != 12 ||
      mesh.faces_num != 6)
  {
    return identity;
  }
  /* A rectangular link on a curved chain needs its own edge directions. The
   * world AABB fills the inside corner and intersects the next link and wheel. */
  float3x3 frame;
  int count = 0;
  for (const int2 edge : mesh.edges()) {
    if (edge[0] != 0 && edge[1] != 0) {
      continue;
    }
    if (count == 3) {
      return identity;
    }
    frame[count++] = math::normalize(verts[edge[0] + edge[1]] - verts[0]);
  }
  if (count != 3 || !math::is_orthonormal(frame)) {
    return identity;
  }
  const float3 local_half = math::abs(math::transpose(frame) * (verts[0] - center));
  const float tolerance = math::length(half) * 1.0e-5f;
  bool aligned = true;
  int corners = 0;
  for (const float3 &v : verts) {
    const float3 delta = v - center;
    aligned &= math::length(math::abs(delta) - half) <= tolerance;
    const float3 local = math::transpose(frame) * delta;
    if (math::length(math::abs(local) - local_half) > tolerance) {
      return identity;
    }
    corners |= 1 << (int(local.x > 0) + 2 * int(local.y > 0) + 4 * int(local.z > 0));
  }
  if (aligned || corners != 255) {
    return identity;
  }
  frame[2] = math::normalize(math::cross(frame[0], frame[1]));
  frame[1] = math::cross(frame[2], frame[0]);
  return frame;
}

static GeometrySet mesh_to_instance(GeometrySet geometry,
                                    const ShapeType shape,
                                    float3 &r_half_extents,
                                    const float3 requested = float3(0.0f))
{
  r_half_extents = float3(0.5f);
  if (geometry.has_instances() || !geometry.has_mesh()) {
    if (const Mesh *mesh = geometry.get_mesh()) {
      if (const std::optional<Bounds<float3>> bounds = mesh->bounds_min_max()) {
        r_half_extents = math::max(bounds->size() * 0.5f, float3(1e-5f));
      }
    }
    return geometry;
  }
  const Mesh *mesh_ro = geometry.get_mesh();
  if (!mesh_ro || mesh_ro->verts_num == 0) {
    return geometry;
  }
  const std::optional<Bounds<float3>> bounds = mesh_ro->bounds_min_max();
  float3 center(0.0f);
  if (bounds) {
    center = bounds->center();
    r_half_extents = math::max(bounds->size() * 0.5f, float3(1e-5f));
  }
  /* Keep the mesh read-only (zero-copy) and preserve local (0,0,0) as pivot/COM for
   * vertex-driven shapes (ConvexHull / TriangleMesh / Compound / HeightField) or meshes already
   * centered at origin. Only recenter bare meshes for primitive shapes whose vertices were
   * translated away from local (0,0,0) (e.g. Cube -> Transform Geometry -> Set Rigid Body). */
  const bool keep_local_origin = ELEM(shape,
                                      ShapeType::ConvexHull,
                                      ShapeType::TriangleMesh,
                                      ShapeType::Compound,
                                      ShapeType::HeightField);
  const float3x3 frame = primitive_frame(*mesh_ro, shape, center, r_half_extents, requested);
  const bool rotate = frame != float3x3::identity();
  GeometrySet reference = std::move(geometry);
  float4x4 inst_tf = float4x4::identity();
  if (!keep_local_origin && (rotate || math::length_squared(center) > 1e-10f)) {
    if (Mesh *mesh = reference.get_mesh_for_write()) {
      MutableSpan<float3> positions = mesh->vert_positions_for_write();
      threading::parallel_for(positions.index_range(), 4096, [&](const IndexRange range) {
        for (const int i : range) {
          positions[i] -= center;
          if (rotate) {
            positions[i] = math::transpose(frame) * positions[i];
          }
        }
      });
      mesh->tag_positions_changed();
      inst_tf = float4x4(frame);
      inst_tf.location() = center;
      if (rotate) {
        r_half_extents = mesh->bounds_min_max()->size() * 0.5f;
      }
    }
  }
  std::unique_ptr<bke::Instances> instances = std::make_unique<bke::Instances>(1);
  const int handle = instances->add_reference(bke::InstanceReference{std::move(reference)});
  instances->reference_handles_for_write().first() = handle;
  instances->transforms_for_write().first() = inst_tf;
  GeometrySet out;
  out.replace_instances(instances.release());
  return out;
}

static float3 half_from_size(const float3 full, const ShapeType shape)
{
  if (shape == ShapeType::Sphere) {
    const float r = math::max(full.x * 0.5f, 1e-5f);
    return float3(r);
  }
  if (ELEM(shape, ShapeType::Capsule, ShapeType::Cylinder, ShapeType::TaperedCapsule,
           ShapeType::TaperedCylinder))
  {
    /* x = radius, y = half-height (Z-up after the solver rotates Jolt's Y-axis). */
    return float3(math::max(full.x * 0.5f, 1e-5f),
                  math::max(full.y * 0.5f, 1e-5f),
                  math::max(full.x * 0.5f, 1e-5f));
  }
  return math::max(full * 0.5f, float3(1e-5f));
}

static Mesh *preview_box_mesh(const float3 half)
{
  return geometry::create_cuboid_mesh(
      float3(half.x * 2.0f, half.y * 2.0f, half.z * 2.0f), 2, 2, 2);
}

static Mesh *preview_sphere_mesh(const float radius)
{
  return geometry::create_uv_sphere_mesh(math::max(radius, 1e-5f), 16, 10, {});
}

static Mesh *preview_cylinder_mesh(const float radius, const float half_height)
{
  geometry::ConeAttributeOutputs dummy;
  return geometry::create_cylinder_or_cone_mesh(math::max(radius, 1e-5f),
                                                math::max(radius, 1e-5f),
                                                math::max(half_height * 2.0f, 1e-4f),
                                                16,
                                                1,
                                                1,
                                                geometry::ConeFillType::NGon,
                                                dummy);
}

static Mesh *preview_capsule_mesh(const float radius, const float half_total)
{
  /* Matches intern/jolt_bridge/jolt.cc make_capsule():
   * shape_size.x = radius, shape_size.y = half of total height (caps included), Z-up. */
  const float r = math::max(radius, 1e-4f);
  const float ht = math::max(half_total, r);
  const float half_cyl = math::max(ht - r, 0.0f);
  /* Odd ring count (11) places 5 rings above z=0 and 5 below, so shifting z>0 by +half_cyl
   * and z<0 by -half_cyl forms an exact cylindrical shaft + two hemispherical caps. */
  Mesh *mesh = geometry::create_uv_sphere_mesh(r, 16, 11, {});
  if (mesh != nullptr && half_cyl > 1e-6f) {
    MutableSpan<float3> positions = mesh->vert_positions_for_write();
    for (float3 &p : positions) {
      p.z += (p.z >= 0.0f) ? half_cyl : -half_cyl;
    }
    mesh->tag_positions_changed();
  }
  return mesh;
}

static float3 auto_fit_half_for_shape(const float3 elem_half, const ShapeType shape)
{
  if (shape == ShapeType::Sphere) {
    const float r = math::max(math::max(elem_half.x, elem_half.y), math::max(elem_half.z, 1e-5f));
    return float3(r);
  }
  if (ELEM(shape,
           ShapeType::Capsule,
           ShapeType::Cylinder,
           ShapeType::TaperedCapsule,
           ShapeType::TaperedCylinder))
  {
    /* Z-up convention: x = radius from XY, y = half-height from Z, z = radius. */
    const float r = math::max(math::max(elem_half.x, elem_half.y), 1e-5f);
    const float hh = math::max(elem_half.z, 1e-5f);
    return float3(r, hh, r);
  }
  return math::max(elem_half, float3(1e-5f));
}

static void write_attrs(bke::MutableAttributeAccessor attributes,
                        const bke::AttrDomain domain,
                        const int size,
                        const fn::FieldContext &context,
                        const Field<bool> &selection_field,
                        const Field<bool> &animated_field,
                        const int body_type,
                        const int shape_type,
                        const int dofs,
                        const Field<float3> &size_field,
                        const Field<float> &density_field,
                        const Field<float> &friction_field,
                        const Field<float> &restitution_field,
                        const float3 mesh_half,
                        const Span<float3> per_elem_half,
                        const float lin_damp,
                        const float ang_damp,
                        const float convex_r,
                        const bool sensor,
                        const bool ccd,
                        Array<bool> &r_selected)
{
  r_selected.reinitialize(math::max(size, 0));
  r_selected.fill(false);
  if (size <= 0) {
    return;
  }
  fn::FieldEvaluator evaluator{context, size};
  evaluator.set_selection(selection_field);
  evaluator.add(size_field);
  evaluator.add(density_field);
  evaluator.add(friction_field);
  evaluator.add(restitution_field);
  evaluator.add(animated_field);
  evaluator.evaluate();
  const IndexMask selection = evaluator.get_evaluated_selection_as_mask();
  selection.foreach_index([&](const int i) { r_selected[i] = true; });

  /* First tagging stamps every element (Compound pieces outside the selection must not fall
   * back to a bounding box). Once the attributes exist only the selection changes, so a second
   * node can turn some bodies kinematic / static without retagging the rest. */
  if (!attributes.contains(attr::body_type)) {
    bke::SpanAttributeWriter<int> body_all = attributes.lookup_or_add_for_write_span<int>(
        attr::body_type, domain);
    if (body_all) {
      body_all.span.fill(body_type);
      body_all.finish();
    }
  }
  if (!attributes.contains(attr::shape_type)) {
    bke::SpanAttributeWriter<int> shape_all = attributes.lookup_or_add_for_write_span<int>(
        attr::shape_type, domain);
    if (shape_all) {
      shape_all.span.fill(shape_type);
      shape_all.finish();
    }
  }
  if (selection.is_empty()) {
    return;
  }
  const VArray<float3> sizes_in = evaluator.get_evaluated<float3>(0);
  const VArray<float> densities = evaluator.get_evaluated<float>(1);
  const VArray<float> frictions = evaluator.get_evaluated<float>(2);
  const VArray<float> restitutions = evaluator.get_evaluated<float>(3);
  const VArray<bool> animated = evaluator.get_evaluated<bool>(4);

  auto span_i = [&](StringRef name) {
    return attributes.lookup_or_add_for_write_span<int>(name, domain);
  };
  auto span_f = [&](StringRef name) {
    return attributes.lookup_or_add_for_write_span<float>(name, domain);
  };
  auto span_v = [&](StringRef name) {
    return attributes.lookup_or_add_for_write_span<float3>(name, domain);
  };
  auto span_b = [&](StringRef name) {
    return attributes.lookup_or_add_for_write_span<bool>(name, domain);
  };

  bke::SpanAttributeWriter<float3> size_w = span_v(attr::shape_size);
  bke::SpanAttributeWriter<float> dens_w = span_f(attr::density);
  bke::SpanAttributeWriter<float> fric_w = span_f(attr::friction);
  bke::SpanAttributeWriter<float> rest_w = span_f(attr::restitution);
  bke::SpanAttributeWriter<float> rad_w = span_f(attr::radius);
  bke::SpanAttributeWriter<float> ld_w = span_f(attr::linear_damping);
  bke::SpanAttributeWriter<float> ad_w = span_f(attr::angular_damping);
  bke::SpanAttributeWriter<float> cr_w = span_f(attr::convex_radius);
  bke::SpanAttributeWriter<float> rt_w = span_f(attr::radius_top);
  bke::SpanAttributeWriter<bool> sensor_w = span_b(attr::sensor);
  bke::SpanAttributeWriter<bool> ccd_w = span_b(attr::ccd);
  bke::SpanAttributeWriter<int> dof_w = span_i(attr::allowed_dofs);
  bke::SpanAttributeWriter<int> body_w = span_i(attr::body_type);
  bke::SpanAttributeWriter<int> shape_w = span_i(attr::shape_type);
  bke::SpanAttributeWriter<bool> anim_w = span_b("animated");

  const bool mesh_driven = ELEM(shape_type,
                                int(ShapeType::BoundingBox),
                                int(ShapeType::ConvexHull),
                                int(ShapeType::TriangleMesh),
                                int(ShapeType::Compound),
                                int(ShapeType::HeightField));

  selection.foreach_index([&](const int i) {
    const bool is_dynamic = (body_type == int(BodyType::Dynamic));
    const bool is_anim = (body_type == int(BodyType::Kinematic)) || (is_dynamic && animated[i]);
    if (body_w) {
      body_w.span[i] = is_anim ? int(BodyType::Kinematic) : body_type;
    }
    if (anim_w) {
      anim_w.span[i] = is_anim;
    }
    if (shape_w) {
      shape_w.span[i] = shape_type;
    }
    const float3 elem_half = (i < per_elem_half.size()) ? per_elem_half[i] : mesh_half;
    float3 half = auto_fit_half_for_shape(elem_half, ShapeType(shape_type));
    if (!mesh_driven) {
      const float3 req = sizes_in[i];
      if (shape_type == int(ShapeType::Box)) {
        half = float3((req.x > 0.0f) ? (req.x * 0.5f) : elem_half.x,
                      (req.y > 0.0f) ? (req.y * 0.5f) : elem_half.y,
                      (req.z > 0.0f) ? (req.z * 0.5f) : elem_half.z);
      }
      else if (shape_type == int(ShapeType::Sphere)) {
        const float r = (req.x > 0.0f) ? (req.x * 0.5f) : half.x;
        half = float3(math::max(r, 1e-5f));
      }
      else if (ELEM(shape_type,
                    int(ShapeType::Capsule),
                    int(ShapeType::Cylinder),
                    int(ShapeType::TaperedCapsule),
                    int(ShapeType::TaperedCylinder)))
      {
        /* Z-up convention: when Z > 0, X/Y specify full diameter and Z specifies full height.
         * When Z <= 0, fall back to legacy (X = diameter, Y = height) convention. */
        const float diam = (req.z > 0.0f && req.x > 0.0f && req.y > 0.0f) ?
                               math::max(req.x, req.y) :
                               ((req.x > 0.0f) ? req.x : 0.0f);
        const float r = (diam > 0.0f) ? (diam * 0.5f) : half.x;
        const float h_full = (req.z > 0.0f) ? req.z : ((req.y > 0.0f) ? req.y : 0.0f);
        const float hh = (h_full > 0.0f) ? (h_full * 0.5f) : half.y;
        half = float3(math::max(r, 1e-5f), math::max(hh, 1e-5f), math::max(r, 1e-5f));
      }
      else if (req.x > 0.0f || req.y > 0.0f || req.z > 0.0f) {
        const float3 fallback_full = elem_half * 2.0f;
        const float3 eff_full(req.x > 0.0f ? req.x : fallback_full.x,
                              req.y > 0.0f ? req.y : fallback_full.y,
                              req.z > 0.0f ? req.z : fallback_full.z);
        half = half_from_size(eff_full, ShapeType(shape_type));
      }
    }
    half = math::max(half, float3(1e-5f));
    if (size_w) {
      size_w.span[i] = half;
    }
    if (dens_w) {
      dens_w.span[i] = math::max(densities[i], (body_type == int(BodyType::Dynamic)) ? 1e-3f : 0.0f);
    }
    if (fric_w) {
      fric_w.span[i] = frictions[i];
    }
    if (rest_w) {
      rest_w.span[i] = restitutions[i];
    }
    if (rad_w) {
      rad_w.span[i] = math::max(half.x, 1e-5f);
    }
    if (ld_w) {
      ld_w.span[i] = lin_damp;
    }
    if (ad_w) {
      ad_w.span[i] = ang_damp;
    }
    if (cr_w) {
      cr_w.span[i] = convex_r;
    }
    if (rt_w) {
      rt_w.span[i] = half.z;
    }
    if (sensor_w) {
      sensor_w.span[i] = sensor;
    }
    if (ccd_w) {
      ccd_w.span[i] = ccd;
    }
    if (dof_w) {
      dof_w.span[i] = dofs;
    }
  });
  if (size_w) {
    size_w.finish();
  }
  if (dens_w) {
    dens_w.finish();
  }
  if (fric_w) {
    fric_w.finish();
  }
  if (rest_w) {
    rest_w.finish();
  }
  if (rad_w) {
    rad_w.finish();
  }
  if (ld_w) {
    ld_w.finish();
  }
  if (ad_w) {
    ad_w.finish();
  }
  if (cr_w) {
    cr_w.finish();
  }
  if (rt_w) {
    rt_w.finish();
  }
  if (sensor_w) {
    sensor_w.finish();
  }
  if (ccd_w) {
    ccd_w.finish();
  }
  if (dof_w) {
    dof_w.finish();
  }
  if (body_w) {
    body_w.finish();
  }
  if (shape_w) {
    shape_w.finish();
  }
  if (anim_w) {
    anim_w.finish();
  }
}

#ifdef WITH_BULLET
static Mesh *hull_mesh_from_bullet(const Span<float3> coords)
{
  if (coords.size() < 3) {
    return nullptr;
  }
  plConvexHull hull = plConvexHullCompute((float (*)[3])coords.data(), int(coords.size()));
  if (!hull) {
    return nullptr;
  }
  const int verts_num = plConvexHullNumVertices(hull);
  const int faces_num = verts_num <= 2 ? 0 : plConvexHullNumFaces(hull);
  const int loops_num = verts_num <= 2 ? 0 : plConvexHullNumLoops(hull);
  const int edges_num = verts_num == 2 ? 1 : verts_num < 2 ? 0 : loops_num / 2;
  if (verts_num < 3 || faces_num < 1 || loops_num < 3) {
    plConvexHullDelete(hull);
    return nullptr;
  }
  Mesh *result = BKE_mesh_new_nomain(verts_num, edges_num, faces_num, loops_num);
  BKE_id_material_eval_ensure_default_slot(&result->id);
  bke::mesh_smooth_set(*result, false);
  MutableSpan<float3> dst_positions = result->vert_positions_for_write();
  for (const int i : IndexRange(verts_num)) {
    float3 dummy_co;
    int original_index;
    plConvexHullGetVertex(hull, i, dummy_co, &original_index);
    dst_positions[i] = coords.index_range().contains(original_index) ? coords[original_index] :
                                                                      float3(0.0f);
  }
  Array<int> corner_verts(loops_num);
  Array<int> corner_edges(loops_num);
  uint edge_index = 0;
  MutableSpan<int2> edges = result->edges_for_write();
  for (const int i : IndexRange(loops_num)) {
    int v_from, v_to;
    plConvexHullGetLoop(hull, i, &v_from, &v_to);
    corner_verts[i] = v_from;
    if (v_from < v_to) {
      edges[edge_index] = int2(v_from, v_to);
      const int reverse_index = plConvexHullGetReversedLoopIndex(hull, i);
      corner_edges[i] = int(edge_index);
      if (IndexRange(loops_num).contains(reverse_index)) {
        corner_edges[reverse_index] = int(edge_index);
      }
      edge_index++;
    }
  }
  Array<int> loops;
  int j = 0;
  MutableSpan<int> face_offsets = result->face_offsets_for_write();
  MutableSpan<int> mesh_corner_verts = result->corner_verts_for_write();
  MutableSpan<int> mesh_corner_edges = result->corner_edges_for_write();
  int dst_corner = 0;
  for (const int i : IndexRange(faces_num)) {
    const int len = plConvexHullGetFaceSize(hull, i);
    loops.reinitialize(len);
    plConvexHullGetFaceLoops(hull, i, loops.data());
    face_offsets[i] = j;
    for (const int k : IndexRange(len)) {
      mesh_corner_verts[dst_corner] = corner_verts[loops[k]];
      mesh_corner_edges[dst_corner] = corner_edges[loops[k]];
      dst_corner++;
    }
    j += len;
  }
  face_offsets[faces_num] = j;
  plConvexHullDelete(hull);
  return result;
}
#endif

static Mesh *preview_hull_mesh(const Span<float3> verts, const float3 fallback_half)
{
#ifdef WITH_BULLET
  if (Mesh *hull = hull_mesh_from_bullet(verts)) {
    return hull;
  }
#endif
  return preview_box_mesh(fallback_half);
}

static GeometrySet simple_preview(const GeometrySet &geometry,
                                  const ShapeType default_shape,
                                  const int default_body_type,
                                  const float3 fallback_half,
                                  const Span<bool> selected_mask,
                                  const bool filter_by_selection)
{
  GeometrySet preview;

  auto build_single_mesh = [&](const ShapeType shape, const float3 h) -> Mesh * {
    if (shape == ShapeType::Sphere) {
      return preview_sphere_mesh(h.x);
    }
    if (shape == ShapeType::Capsule || shape == ShapeType::TaperedCapsule) {
      return preview_capsule_mesh(h.x, h.y);
    }
    if (shape == ShapeType::Cylinder || shape == ShapeType::TaperedCylinder) {
      return preview_cylinder_mesh(h.x, h.y);
    }
    return preview_box_mesh(h);
  };

  if (const bke::Instances *src = geometry.get_instances()) {
    const int n = src->instances_num();
    if (n == 0) {
      return preview;
    }
    const Span<bke::InstanceReference> refs = src->references();
    const Span<int> src_handles = src->reference_handles();
    const Span<float4x4> src_tf = src->transforms();
    const bke::AttributeAccessor attrs = src->attributes();
    const VArray<int> shape_types = *attrs.lookup_or_default<int>(
        attr::shape_type, bke::AttrDomain::Instance, int(default_shape));
    const VArray<int> body_types = *attrs.lookup_or_default<int>(
        attr::body_type, bke::AttrDomain::Instance, default_body_type);
    const VArray<float3> shape_sizes = *attrs.lookup_or_default<float3>(
        attr::shape_size, bke::AttrDomain::Instance, fallback_half);

    /* Extract reference mesh bounds (half-extents + local center) once per unique reference. */
    Array<float3> ref_halfs(refs.size(), fallback_half);
    Array<float3> ref_centers(refs.size(), float3(0.0f));
    Array<bool> ref_has_mesh(refs.size(), false);
    for (const int r_i : refs.index_range()) {
      const GeometrySet extracted = box_engine::collision_geometry_from_reference(refs[r_i]);
      if (const Mesh *m = extracted.get_mesh(); m != nullptr && m->verts_num > 0) {
        ref_has_mesh[r_i] = true;
        if (const std::optional<Bounds<float3>> b = m->bounds_min_max()) {
          ref_halfs[r_i] = math::max(b->size() * 0.5f, float3(1e-5f));
          ref_centers[r_i] = b->center();
        }
      }
    }

    std::unique_ptr<bke::Instances> out = std::make_unique<bke::Instances>();
    int unit_box_h = -1;
    int unit_sphere_h = -1;
    int unit_cyl_h = -1;
    Array<int> hull_handles(refs.size(), -1);
    Array<int> trimesh_handles(refs.size(), -1);
    Map<int2, int> capsule_handles;

    auto ensure_unit_box = [&]() {
      if (unit_box_h < 0) {
        GeometrySet ref;
        ref.replace_mesh(preview_box_mesh(float3(1.0f)));
        unit_box_h = out->add_reference(bke::InstanceReference{std::move(ref)});
      }
      return unit_box_h;
    };
    auto ensure_unit_sphere = [&]() {
      if (unit_sphere_h < 0) {
        GeometrySet ref;
        ref.replace_mesh(preview_sphere_mesh(1.0f));
        unit_sphere_h = out->add_reference(bke::InstanceReference{std::move(ref)});
      }
      return unit_sphere_h;
    };
    auto ensure_unit_cyl = [&]() {
      if (unit_cyl_h < 0) {
        GeometrySet ref;
        ref.replace_mesh(preview_cylinder_mesh(1.0f, 1.0f));
        unit_cyl_h = out->add_reference(bke::InstanceReference{std::move(ref)});
      }
      return unit_cyl_h;
    };
    auto ensure_capsule = [&](const float r, const float ht) {
      const int2 key(int(std::lround(r * 10000.0f)), int(std::lround(ht * 10000.0f)));
      return capsule_handles.lookup_or_add_cb(key, [&]() {
        GeometrySet ref;
        ref.replace_mesh(preview_capsule_mesh(r, ht));
        return out->add_reference(bke::InstanceReference{std::move(ref)});
      });
    };
    auto ensure_hull = [&](const int r_i) {
      if (hull_handles[r_i] < 0) {
        GeometrySet extracted = box_engine::collision_geometry_from_reference(refs[r_i]);
        const Mesh *src_mesh = extracted.get_mesh();
        GeometrySet ref;
        if (src_mesh != nullptr && src_mesh->verts_num >= 3) {
          ref.replace_mesh(preview_hull_mesh(src_mesh->vert_positions(), ref_halfs[r_i]));
        }
        else {
          ref.replace_mesh(preview_box_mesh(ref_halfs[r_i]));
        }
        hull_handles[r_i] = out->add_reference(bke::InstanceReference{std::move(ref)});
      }
      return hull_handles[r_i];
    };
    auto ensure_trimesh = [&](const int r_i) {
      if (trimesh_handles[r_i] < 0) {
        GeometrySet extracted = box_engine::collision_geometry_from_reference(refs[r_i]);
        const Mesh *src_mesh = extracted.get_mesh();
        GeometrySet ref;
        if (src_mesh != nullptr && src_mesh->verts_num >= 3) {
          ref.replace_mesh(BKE_mesh_copy_for_eval(*src_mesh));
        }
        else {
          ref.replace_mesh(preview_box_mesh(ref_halfs[r_i]));
        }
        trimesh_handles[r_i] = out->add_reference(bke::InstanceReference{std::move(ref)});
      }
      return trimesh_handles[r_i];
    };

    Vector<int> out_handles;
    Vector<float4x4> out_tfs;
    out_handles.reserve(n);
    out_tfs.reserve(n);

    for (const int i : IndexRange(n)) {
      if (filter_by_selection && i < selected_mask.size() && !selected_mask[i]) {
        continue;
      }
      const int r_i = src_handles[i];
      const bool valid_ref = (r_i >= 0 && r_i < refs.size());
      const float4x4 &tf = src_tf[i];
      const float3 loc = tf.location();
      const math::Quaternion rot = math::normalized_to_quaternion_safe(
          math::normalize(float3x3(tf)));
      const float3 scale = math::max(math::abs(math::to_scale(tf)), float3(1e-5f));

      ShapeType sh = ShapeType(shape_types[i]);
      const int bt = body_types[i];
      /* Matches node_geo_jolt_solver.cc consume_collision_mesh(): Dynamic TriangleMesh uses a
       * ConvexHull in Jolt. */
      if (sh == ShapeType::TriangleMesh && bt == int(BodyType::Dynamic)) {
        sh = ShapeType::ConvexHull;
      }

      if (sh == ShapeType::ConvexHull && valid_ref) {
        out_handles.append(ensure_hull(r_i));
        out_tfs.append(tf);
        continue;
      }
      if (ELEM(sh, ShapeType::TriangleMesh, ShapeType::HeightField) && valid_ref) {
        out_handles.append(ensure_trimesh(r_i));
        out_tfs.append(tf);
        continue;
      }

      float3 sz = math::max(shape_sizes[i], float3(1e-5f));
      if (sh == ShapeType::BoundingBox) {
        const float3 rh = (valid_ref && ref_has_mesh[r_i]) ? ref_halfs[r_i] : sz;
        const float3 rc = (valid_ref && ref_has_mesh[r_i]) ? ref_centers[r_i] : float3(0.0f);
        const float3 world_center = math::transform_point(tf, rc);
        out_handles.append(ensure_unit_box());
        out_tfs.append(math::from_loc_rot_scale<float4x4>(world_center, rot, rh * scale));
      }
      else if (sh == ShapeType::Sphere) {
        const float eff_r = math::max(sz.x * ((scale.x + scale.y + scale.z) / 3.0f), 1e-5f);
        out_handles.append(ensure_unit_sphere());
        out_tfs.append(math::from_loc_rot_scale<float4x4>(loc, rot, float3(eff_r)));
      }
      else if (ELEM(sh, ShapeType::Capsule, ShapeType::TaperedCapsule)) {
        const float eff_r = math::max(sz.x * ((scale.x + scale.y) * 0.5f), 1e-5f);
        const float eff_ht = math::max(sz.y * scale.z, eff_r);
        out_handles.append(ensure_capsule(eff_r, eff_ht));
        out_tfs.append(math::from_loc_rot_scale<float4x4>(loc, rot, float3(1.0f)));
      }
      else if (ELEM(sh, ShapeType::Cylinder, ShapeType::TaperedCylinder)) {
        const float eff_r = math::max(sz.x * ((scale.x + scale.y) * 0.5f), 1e-5f);
        const float eff_hh = math::max(sz.y * scale.z, 1e-5f);
        out_handles.append(ensure_unit_cyl());
        out_tfs.append(math::from_loc_rot_scale<float4x4>(loc, rot, float3(eff_r, eff_r, eff_hh)));
      }
      else {
        /* Box (or fallback). */
        out_handles.append(ensure_unit_box());
        out_tfs.append(math::from_loc_rot_scale<float4x4>(loc, rot, sz * scale));
      }
    }

    if (!out_handles.is_empty()) {
      out->resize(out_handles.size());
      out->reference_handles_for_write().copy_from(out_handles);
      out->transforms_for_write().copy_from(out_tfs);
      preview.replace_instances(out.release());
    }
    return preview;
  }

  if (const PointCloud *points = geometry.get_pointcloud()) {
    if (points->totpoint > 0) {
      const int n = points->totpoint;
      const Span<float3> positions = points->positions();
      const bke::AttributeAccessor attributes = points->attributes();
      const VArray<int> shape_types = *attributes.lookup_or_default<int>(
          attr::shape_type, bke::AttrDomain::Point, int(default_shape));
      const VArray<float3> sizes = *attributes.lookup_or_default<float3>(
          attr::shape_size, bke::AttrDomain::Point, fallback_half);

      std::unique_ptr<bke::Instances> out = std::make_unique<bke::Instances>();
      int unit_box_h = -1;
      int unit_sphere_h = -1;
      int unit_cyl_h = -1;
      Map<int2, int> capsule_handles;
      auto ensure_unit_box = [&]() {
        if (unit_box_h < 0) {
          GeometrySet ref;
          ref.replace_mesh(preview_box_mesh(float3(1.0f)));
          unit_box_h = out->add_reference(bke::InstanceReference{std::move(ref)});
        }
        return unit_box_h;
      };
      auto ensure_unit_sphere = [&]() {
        if (unit_sphere_h < 0) {
          GeometrySet ref;
          ref.replace_mesh(preview_sphere_mesh(1.0f));
          unit_sphere_h = out->add_reference(bke::InstanceReference{std::move(ref)});
        }
        return unit_sphere_h;
      };
      auto ensure_unit_cyl = [&]() {
        if (unit_cyl_h < 0) {
          GeometrySet ref;
          ref.replace_mesh(preview_cylinder_mesh(1.0f, 1.0f));
          unit_cyl_h = out->add_reference(bke::InstanceReference{std::move(ref)});
        }
        return unit_cyl_h;
      };
      auto ensure_capsule = [&](const float r, const float ht) {
        const int2 key(int(std::lround(r * 10000.0f)), int(std::lround(ht * 10000.0f)));
        return capsule_handles.lookup_or_add_cb(key, [&]() {
          GeometrySet ref;
          ref.replace_mesh(preview_capsule_mesh(r, ht));
          return out->add_reference(bke::InstanceReference{std::move(ref)});
        });
      };

      Vector<int> out_handles;
      Vector<float4x4> out_tfs;
      out_handles.reserve(n);
      out_tfs.reserve(n);

      for (const int i : IndexRange(n)) {
        if (filter_by_selection && i < selected_mask.size() && !selected_mask[i]) {
          continue;
        }
        const float3 s = math::max(sizes[i], float3(1e-5f));
        const ShapeType sh = ShapeType(shape_types[i]);
        if (sh == ShapeType::Sphere) {
          out_handles.append(ensure_unit_sphere());
          out_tfs.append(
              math::from_loc_rot_scale<float4x4>(positions[i], math::Quaternion::identity(), float3(s.x)));
        }
        else if (ELEM(sh, ShapeType::Capsule, ShapeType::TaperedCapsule)) {
          out_handles.append(ensure_capsule(s.x, math::max(s.y, s.x)));
          out_tfs.append(math::from_location<float4x4>(positions[i]));
        }
        else if (ELEM(sh, ShapeType::Cylinder, ShapeType::TaperedCylinder)) {
          out_handles.append(ensure_unit_cyl());
          out_tfs.append(math::from_loc_rot_scale<float4x4>(
              positions[i], math::Quaternion::identity(), float3(s.x, s.x, s.y)));
        }
        else {
          out_handles.append(ensure_unit_box());
          out_tfs.append(
              math::from_loc_rot_scale<float4x4>(positions[i], math::Quaternion::identity(), s));
        }
      }

      if (!out_handles.is_empty()) {
        out->resize(out_handles.size());
        out->reference_handles_for_write().copy_from(out_handles);
        out->transforms_for_write().copy_from(out_tfs);
        preview.replace_instances(out.release());
      }
      return preview;
    }
  }
  preview.replace_mesh(build_single_mesh(default_shape, fallback_half));
  return preview;
}

static GeometrySet compound_preview(const Span<Vector<float3>> islands, const float3 fallback_half)
{
  GeometrySet preview;
  if (islands.is_empty()) {
    return preview;
  }
  std::unique_ptr<bke::Instances> out = std::make_unique<bke::Instances>();
  Vector<int> handles;
  Vector<float4x4> tfs;
  handles.reserve(islands.size());
  tfs.reserve(islands.size());
  for (const Vector<float3> &island : islands) {
    if (island.size() < 3) {
      continue;
    }
    GeometrySet ref;
    ref.replace_mesh(preview_hull_mesh(island, fallback_half));
    handles.append(out->add_reference(bke::InstanceReference{std::move(ref)}));
    tfs.append(float4x4::identity());
  }
  if (!handles.is_empty()) {
    out->resize(handles.size());
    out->reference_handles_for_write().copy_from(handles);
    out->transforms_for_write().copy_from(tfs);
    preview.replace_instances(out.release());
  }
  return preview;
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Geometry"_ustr);
  GeometrySet proxy_geo = params.extract_input<GeometrySet>("Proxy"_ustr);
  const int body_type = int(params.extract_input<BodyType>("Body Type"_ustr));
  const ShapeType shape_type = params.extract_input<ShapeType>("Shape"_ustr);
  float3 mesh_half(0.5f);
  const Field<float3> size_field = params.extract_input<Field<float3>>("Size"_ustr);
  const float3 requested = (shape_type == ShapeType::Cylinder && !size_field.depends_on_input()) ?
                               fn::evaluate_constant_field(size_field) :
                               float3(0.0f);
  geometry = mesh_to_instance(std::move(geometry), shape_type, mesh_half, requested);
  const int dofs = int(params.extract_input<DOFType>("DOFs"_ustr));
  const Field<bool> selection = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<bool> animated = params.extract_input<Field<bool>>("Animated"_ustr);
  const std::string name_prefix = params.extract_input<std::string>("Name Prefix"_ustr);
  const Field<float> density_field = params.extract_input<Field<float>>("Density"_ustr);
  const Field<float> friction = params.extract_input<Field<float>>("Friction"_ustr);
  const Field<float> restitution = params.extract_input<Field<float>>("Restitution"_ustr);
  const float lin_damp = params.extract_input<float>("Linear Damping"_ustr);
  const float ang_damp = params.extract_input<float>("Angular Damping"_ustr);
  const float convex_r = params.extract_input<float>("Convex Radius"_ustr);
  const bool sensor = params.extract_input<bool>("Sensor"_ustr);
  const bool ccd = params.extract_input<bool>("CCD"_ustr);

  Vector<Vector<float3>> compound_islands;
  Mesh *compound_proxy_mesh = nullptr;
  if (shape_type == ShapeType::Compound) {
    if (proxy_geo.has_mesh() || proxy_geo.has_instances()) {
      float3 proxy_half(0.5f);
      GeometrySet proxy_centered = mesh_to_instance(std::move(proxy_geo), shape_type, proxy_half);
      box_engine::collect_islands_from_geometry(proxy_centered, compound_islands);
      mesh_half = proxy_half;
    }
    else {
      box_engine::collect_islands_from_geometry(geometry, compound_islands);
    }
    compound_proxy_mesh = box_engine::bake_compound_islands(compound_islands);
  }

  Array<bool> selected_mask;
  const bool selection_linked = params.node().input_by_identifier("Selection"_ustr) != nullptr &&
                                params.node().input_by_identifier("Selection"_ustr)->is_logically_linked();

  if (bke::Instances *instances = geometry.get_instances_for_write()) {
    const int n = instances->instances_num();
    const Span<bke::InstanceReference> refs = instances->references();
    const Span<int> ref_handles = instances->reference_handles();
    Array<float3> ref_halfs(refs.size(), mesh_half);
    for (const int r_i : refs.index_range()) {
      const GeometrySet extracted = box_engine::collision_geometry_from_reference(refs[r_i]);
      if (const Mesh *m = extracted.get_mesh(); m != nullptr && m->verts_num > 0) {
        if (const std::optional<Bounds<float3>> b = m->bounds_min_max()) {
          ref_halfs[r_i] = math::max(b->size() * 0.5f, float3(1e-5f));
        }
      }
    }
    Array<float3> per_elem_half(n, mesh_half);
    for (const int i : IndexRange(n)) {
      const int r_i = ref_handles[i];
      if (r_i >= 0 && r_i < ref_halfs.size()) {
        per_elem_half[i] = ref_halfs[r_i];
      }
    }

    bke::InstancesFieldContext context(*instances);
    write_attrs(instances->attributes_for_write(),
                bke::AttrDomain::Instance,
                n,
                context,
                selection,
                animated,
                body_type,
                int(shape_type),
                dofs,
                size_field,
                density_field,
                friction,
                restitution,
                mesh_half,
                per_elem_half,
                lin_damp,
                ang_damp,
                convex_r,
                sensor,
                ccd,
                selected_mask);
    box_engine::ensure_unique_body_names(
        instances->attributes_for_write(), bke::AttrDomain::Instance, n, name_prefix);
  }
  else if (PointCloud *points = geometry.get_pointcloud_for_write()) {
    bke::PointCloudFieldContext context(*points);
    write_attrs(points->attributes_for_write(),
                bke::AttrDomain::Point,
                points->totpoint,
                context,
                selection,
                animated,
                body_type,
                int(shape_type),
                dofs,
                size_field,
                density_field,
                friction,
                restitution,
                mesh_half,
                {},
                lin_damp,
                ang_damp,
                convex_r,
                sensor,
                ccd,
                selected_mask);
    box_engine::ensure_unique_body_names(
        points->attributes_for_write(), bke::AttrDomain::Point, points->totpoint, name_prefix);
  }

  if (params.output_is_required("Collision"_ustr)) {
    if (shape_type == ShapeType::Compound && !compound_islands.is_empty()) {
      params.set_output("Collision"_ustr, compound_preview(compound_islands, mesh_half));
    }
    else {
      params.set_output("Collision"_ustr,
                        simple_preview(geometry,
                                       shape_type,
                                       body_type,
                                       mesh_half,
                                       selected_mask,
                                       selection_linked));
    }
  }
  if (compound_proxy_mesh) {
    geometry.replace_mesh(compound_proxy_mesh);
    compound_proxy_mesh = nullptr;
  }
  if (shape_type == ShapeType::Compound && !compound_islands.is_empty()) {
    if (PointCloud *pc = box_engine::bake_compound_points(compound_islands)) {
      geometry.replace_pointcloud(pc);
    }
  }
  if (params.output_is_required("World"_ustr)) {
    params.set_output("World"_ustr,
                      rbd_world::make_bodies_world_bundle(params, geometry, "jolt"));
  }
}

static void register_jolt_set_rigid_body()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeJoltSetRigidBody"_ustr, GEO_NODE_JOLT_SET_RIGID_BODY);
  ntype.ui_name = "RBD Set Rigid Body";
  ntype.ui_description =
      "Body type + collision shape. Static bodies are colliders in Jolt Solver. "
      "Capsule/Cylinder are Z-up. Triangle Mesh is static (Dynamic uses a hull)";
  ntype.enum_name_legacy = "JOLT_SET_RIGID_BODY";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_jolt_set_rigid_body)

}  // namespace blender::nodes::node_geo_jolt_set_rigid_body_cc
