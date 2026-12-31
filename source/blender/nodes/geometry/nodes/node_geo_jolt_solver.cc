/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Geometry Nodes: Jolt Solver — black-box rigid body step (Jolt Physics v5.6).
 *
 * Bodies: Instances (preferred), Points, or Mesh.
 * Static bodies are colliders. No separate Colliders socket.
 * Constraints: Point Cloud from Jolt Set Constraint.
 */

#include "BKE_attribute.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_instances.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_map.hh"
#include "BLI_set.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_rotation.hh"
#include "BLI_math_vector.hh"
#include "BLI_vector.hh"

#include "DNA_ID.h"
#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_object_types.h"
#include "DNA_pointcloud_types.h"

#include "DEG_depsgraph_query.hh"

#include "FN_field_evaluation.hh"

#include "box_engine_shared.hh"
#include "deformable_solver_shared.hh"
#include "node_geo_multi_physics_world.hh"
#include "node_geo_rbd_world.hh"
#include "node_geometry_util.hh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fmt/format.h>
#include <mutex>
#include <string>

#if defined(WITH_JOLT)
#  include "jolt_bridge.h"
#endif

namespace blender::nodes::node_geo_jolt_solver_cc {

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

namespace attr {
constexpr StringRefNull body_type = "body_type";
constexpr StringRefNull shape_type = "shape_type";
constexpr StringRefNull shape_size = "shape_size";
constexpr StringRefNull density = "density";
constexpr StringRefNull friction = "friction";
constexpr StringRefNull restitution = "restitution";
constexpr StringRefNull velocity = "velocity";
constexpr StringRefNull angular_velocity = "angular_velocity";
constexpr StringRefNull acceleration = "acceleration";
constexpr StringRefNull angular_acceleration = "angular_acceleration";
constexpr StringRefNull mass = "mass";
constexpr StringRefNull inertia = "inertia";
constexpr StringRefNull prev_position = "prev_position";
constexpr StringRefNull prev_rotation = "prev_rotation";
constexpr StringRefNull has_prev = "has_prev";
constexpr StringRefNull radius = "radius";
/** Point domain only. Instances carry rotation in their transform. */
constexpr StringRefNull rotation = "rotation";
constexpr StringRefNull linear_damping = "linear_damping";
constexpr StringRefNull angular_damping = "angular_damping";
constexpr StringRefNull sensor = "sensor";
constexpr StringRefNull allowed_dofs = "allowed_dofs";
constexpr StringRefNull convex_radius = "convex_radius";
constexpr StringRefNull radius_top = "radius_top";
constexpr StringRefNull ccd = "ccd";
constexpr StringRefNull body_a = "body_a";
constexpr StringRefNull body_b = "body_b";
constexpr StringRefNull body_name = "body_name";
constexpr StringRefNull joint_type = "joint_type";
constexpr StringRefNull axis = "axis";
constexpr StringRefNull axis2 = "axis2";
constexpr StringRefNull anchor2 = "anchor2";
constexpr StringRefNull pulley1 = "pulley1";
constexpr StringRefNull pulley2 = "pulley2";
constexpr StringRefNull has_pulley_points = "has_pulley_points";
constexpr StringRefNull min_limit = "min_limit";
constexpr StringRefNull max_limit = "max_limit";
constexpr StringRefNull min_limit2 = "min_limit2";
constexpr StringRefNull max_limit2 = "max_limit2";
constexpr StringRefNull ratio = "ratio";
constexpr StringRefNull frequency = "frequency";
constexpr StringRefNull damping = "damping";
constexpr StringRefNull motor_state = "motor_state";
constexpr StringRefNull motor_target = "motor_target";
constexpr StringRefNull motor_force = "motor_force";
constexpr StringRefNull path_id = "path_id";
constexpr StringRefNull wheel_radius = "wheel_radius";
constexpr StringRefNull wheel_width = "wheel_width";
constexpr StringRefNull suspension_min = "suspension_min";
constexpr StringRefNull suspension_max = "suspension_max";
constexpr StringRefNull max_steer = "max_steer";
constexpr StringRefNull num_wheels = "num_wheels";
}  // namespace attr

enum class RbdEngineKind {
  Jolt = 0,
  Box3D = 1,
  Box2D = 2,
};

static const EnumPropertyItem rbd_engine_items[] = {
    {int(RbdEngineKind::Jolt),
     "JOLT",
     0,
     N_("Jolt (3D)"),
     N_("Jolt Physics 3D rigid body engine with full 3D constraints, motors, and CCD")},
    {int(RbdEngineKind::Box3D),
     "BOX3D",
     0,
     N_("Box3D (3D)"),
     N_("Box3D TGS soft-contact 3D rigid body engine")},
    {int(RbdEngineKind::Box2D),
     "BOX2D",
     0,
     N_("Box2D (2D XY)"),
     N_("Box2D high-speed 2D rigid body engine on the XY plane")},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Bundle>("World"_ustr)
      .bundle_type(rbd_bundles::rbd_world_bundle_type())
      .description("Combined RBD World State Bundle (bodies, constraints, solver state)");
  b.add_output<decl::Bundle>("World"_ustr)
      .bundle_type(rbd_bundles::rbd_world_bundle_type())
      .pass_through_input_index(0)
      .align_with_previous()
      .description(
          "Updated RBD World State Bundle for next Simulation Zone step or Multi-Physics Solver");

  b.add_input<decl::Bundle>("Effectors"_ustr)
      .multi_input()
      .description(
          "Optional per-frame effectors (Physics Force, Physics Collider, Physics Property, "
          "Physics Custom Effector, or live RbdBodies spawners)");

  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .subtype(PROP_TIME_ABSOLUTE)
      .description(
          "Time to advance in seconds. Connect Delta Time from Simulation Input inside "
          "a simulation zone");

  b.add_input<decl::Float>("Time Scale"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .description("Simulation speed multiplier (< 1 for slow motion, > 1 for fast motion)");

  {
    auto &panel = b.add_panel("Solver"_ustr)
                      .default_closed(true)
                      .description(
                          "Rigid body backend, substeps, iterations, contact stiffness, sleeping, "
                          "and penetration slop controls");
    panel.add_input<decl::Menu>("Engine"_ustr)
        .static_items(rbd_engine_items)
        .default_value(MenuValue(int(RbdEngineKind::Jolt)))
        .optional_label()
        .description("Select rigid body physics backend: Jolt (3D), Box3D (3D), or Box2D (2D XY)");
    panel.add_input<decl::Int>("Substeps"_ustr)
        .default_value(2)
        .min(1)
        .max(24)
        .description(
            "Increase substeps for smaller integration intervals. Jolt uses at least one "
            "step per 1/60 second, up to 16 steps per frame");
    panel.add_input<decl::Int>("Velocity Steps"_ustr)
        .default_value(12)
        .min(2)
        .max(30)
        .usage_by_menu("Engine"_ustr, int(RbdEngineKind::Jolt))
        .description("Jolt constraint velocity iterations (higher = stiffer stacks, less drift)");
    panel.add_input<decl::Int>("Position Steps"_ustr)
        .default_value(4)
        .min(1)
        .max(16)
        .usage_by_menu("Engine"_ustr, int(RbdEngineKind::Jolt))
        .description("Jolt constraint position iterations (higher = less stack creep)");
    panel.add_input<decl::Float>("Contact Hertz"_ustr)
        .default_value(60.0f)
        .min(5.0f)
        .max(120.0f)
        .usage_by_menu("Engine"_ustr,
                       Array<int>{int(RbdEngineKind::Box3D), int(RbdEngineKind::Box2D)})
        .description("Box2D/Box3D soft contact stiffness in Hz (60 = crisp heavy stacks)");
    panel.add_input<decl::Float>("Contact Damping"_ustr)
        .default_value(1.0f)
        .min(0.1f)
        .max(10.0f)
        .usage_by_menu("Engine"_ustr,
                       Array<int>{int(RbdEngineKind::Box3D), int(RbdEngineKind::Box2D)})
        .description("Box2D/Box3D contact damping ratio (1.0 = critically damped)");
    panel.add_input<decl::Bool>("CCD"_ustr)
        .default_value(false)
        .description("Continuous collision detection on dynamic bodies (slower, fewer tunnels)");
    panel.add_input<decl::Bool>("Allow Sleeping"_ustr)
        .default_value(true)
        .description(
            "Allow resting contact islands to sleep after settling. Moving colliders and "
            "changes to body motion can wake them again");
    panel.add_input<decl::Float>("Sleep Threshold"_ustr)
        .default_value(0.03f)
        .min(0.001f)
        .max(1.0f)
        .description(
            "Speed threshold in m/s for sleep tests. Jolt tracks points on each body over "
            "0.35 seconds. Higher values allow earlier sleep");
    panel.add_input<decl::Float>("Penetration Slop"_ustr)
        .default_value(0.002f)
        .min(0.0001f)
        .max(0.05f)
        .usage_by_menu("Engine"_ustr, int(RbdEngineKind::Jolt))
        .description("Jolt allowed contact overlap (m) before position correction");
  }
}

struct BodyRead {
  float3 position = float3(0.0f);
  math::Quaternion rotation = math::Quaternion::identity();
  float3 velocity = float3(0.0f);
  float3 angular_velocity = float3(0.0f);
  float3 force = float3(0.0f);
  float3 torque = float3(0.0f);
  float3 accel = float3(0.0f);
  float mass = 0.0f;
  float3 inertia = float3(0.0f);
  float3 prev_position = float3(0.0f);
  math::Quaternion prev_rotation = math::Quaternion::identity();
  bool has_prev = false;
  float3 shape_size = float3(0.25f);
  float density = 1000.0f;
  float friction = 0.4f;
  float restitution = 0.05f;
  float linear_damping = 0.05f;
  float angular_damping = 0.05f;
  float convex_radius = 0.05f;
  float radius_top = 0.0f;
  int body_type = 2;
  int shape_type = int(ShapeType::BoundingBox);
  int allowed_dofs = 0;
  bool sensor = false;
  bool ccd = false;
  Vector<float3> local_mesh_verts;
  Vector<int> mesh_tri_indices;
  Vector<Vector<float3>> island_verts;
  float3 compound_rest_center = float3(0.0f);
  bool has_compound_rest = false;
  Vector<int> slave_instances;
  Vector<float4x4> slave_local_tf;
  Vector<float4x4> slave_compound_rest;
  int source_instance = -1;
  float3 instance_scale = float3(1.0f);
  std::string name;
  bool write_back = true;
  bool graph_driven = false;
};

struct JointRead {
  int body_a = 0;
  int body_b = -1;
  std::string name_a;
  std::string name_b;
  int joint_type = 3;
  float3 anchor = float3(0.0f);
  float3 axis = float3(0.0f, 0.0f, 1.0f);
  float3 axis2 = float3(1.0f, 0.0f, 0.0f);
  float3 anchor2 = float3(0.0f);
  float3 pulley1 = float3(0.0f, 0.0f, 3.0f);
  float3 pulley2 = float3(0.0f, 0.0f, 3.0f);
  bool has_pulley_points = false;
  float min_limit = 0.0f;
  float max_limit = 0.0f;
  float min_limit2 = 0.0f;
  float max_limit2 = 0.0f;
  float ratio = 1.0f;
  float frequency = 0.0f;
  float damping = 0.0f;
  int motor_state = 0;
  float motor_target = 0.0f;
  float motor_force = 0.0f;
  Vector<float3> path;
  float wheel_radius = 0.3f;
  float wheel_width = 0.1f;
  float suspension_min = 0.2f;
  float suspension_max = 0.4f;
  float max_steer = 0.0f;
  int num_wheels = 4;
  int path_id = -1;
};

static VArray<float> get_float(const bke::AttributeAccessor &attributes,
                               const StringRef name,
                               const bke::AttrDomain domain,
                               const float fallback)
{
  return *attributes.lookup_or_default<float>(name, domain, fallback);
}
static VArray<float3> get_float3(const bke::AttributeAccessor &attributes,
                                 const StringRef name,
                                 const bke::AttrDomain domain,
                                 const float3 fallback)
{
  return *attributes.lookup_or_default<float3>(name, domain, fallback);
}
static VArray<int> get_int(const bke::AttributeAccessor &attributes,
                           const StringRef name,
                           const bke::AttrDomain domain,
                           const int fallback)
{
  return *attributes.lookup_or_default<int>(name, domain, fallback);
}
static VArray<bool> get_bool(const bke::AttributeAccessor &attributes,
                             const StringRef name,
                             const bke::AttrDomain domain,
                             const bool fallback)
{
  return *attributes.lookup_or_default<bool>(name, domain, fallback);
}
static VArray<MStringProperty> get_mstring(const bke::AttributeAccessor &attributes,
                                           const StringRef name,
                                           const bke::AttrDomain domain)
{
  static const MStringProperty empty{};
  return *attributes.lookup_or_default<MStringProperty>(name, domain, empty);
}

static void fill_body_common(BodyRead &b,
                             const int i,
                             const VArray<int> &body_types,
                             const VArray<int> &shape_types,
                             const VArray<float3> &shape_sizes,
                             const VArray<float> &radii,
                             const VArray<float> &densities,
                             const VArray<float> &frictions,
                             const VArray<float> &restitutions,
                             const VArray<float3> &velocities,
                             const VArray<float> &lin_damp,
                             const VArray<float> &ang_damp,
                             const VArray<float> &convex_r,
                             const VArray<float> &radius_top,
                             const VArray<int> &dofs,
                             const VArray<bool> &sensors,
                             const VArray<bool> &ccds)
{
  b.body_type = body_types[i];
  b.shape_type = shape_types[i];
  b.shape_size = shape_sizes[i];
  if (math::length_squared(b.shape_size) < 1e-12f) {
    const float r = math::max(radii[i], 0.25f);
    b.shape_size = float3(r, r, r);
  }
  b.shape_size = math::max(b.shape_size, float3(1e-5f));
  const float dens = densities[i] > 0.0f ? densities[i] : 1000.0f;
  b.density = (b.body_type == 2) ? math::max(dens, 1e-3f) : dens;
  b.friction = frictions[i];
  b.restitution = restitutions[i];
  b.velocity = velocities[i];
  b.linear_damping = lin_damp[i];
  b.angular_damping = ang_damp[i];
  b.convex_radius = convex_r[i];
  b.radius_top = radius_top[i];
  b.allowed_dofs = dofs[i];
  b.sensor = sensors[i];
  b.ccd = ccds[i];
  b.graph_driven = (b.body_type == 1);
}

static void consume_collision_mesh(const Mesh &mesh, BodyRead &b)
{
  if (mesh.verts_num == 0) {
    return;
  }
  const std::optional<Bounds<float3>> bounds = mesh.bounds_min_max();
  if (bounds) {
    const float3 half = math::max(bounds->size() * 0.5f, float3(1e-5f));
    if (ELEM(b.shape_type,
             int(ShapeType::BoundingBox),
             int(ShapeType::ConvexHull),
             int(ShapeType::TriangleMesh),
             int(ShapeType::Compound),
             int(ShapeType::HeightField)) ||
        math::length_squared(b.shape_size) < 1e-12f)
    {
      b.shape_size = half;
    }
  }
  if (b.shape_type == int(ShapeType::ConvexHull) ||
      (b.shape_type == int(ShapeType::TriangleMesh) && b.body_type == 2))
  {
    b.local_mesh_verts.extend(mesh.vert_positions());
    if (b.shape_type == int(ShapeType::TriangleMesh)) {
      b.shape_type = int(ShapeType::ConvexHull);
    }
  }
  else if (b.shape_type == int(ShapeType::TriangleMesh)) {
    box_engine::fill_triangle_mesh_from_mesh(mesh, b.local_mesh_verts, b.mesh_tri_indices);
  }
  else if (b.shape_type == int(ShapeType::Compound)) {
    box_engine::fill_islands_from_mesh(mesh, b.island_verts);
  }
}

static void apply_mesh_shape_from_reference(const bke::InstanceReference &ref, BodyRead &b)
{
  const GeometrySet geo = box_engine::collision_geometry_from_reference(ref);
  if (const Mesh *mesh = geo.get_mesh()) {
    consume_collision_mesh(*mesh, b);
  }
}

static void read_bodies_instances(const GeometrySet &geometry_set, Vector<BodyRead> &r_bodies)
{
  const bke::Instances &instances = *geometry_set.get_instances();
  const int n = instances.instances_num();
  const Span<float4x4> transforms = instances.transforms();
  const bke::AttributeAccessor attributes = instances.attributes();
  const bke::AttrDomain domain = bke::AttrDomain::Instance;

  const VArray<int> body_types = get_int(attributes, attr::body_type, domain, 2);
  const VArray<int> shape_types = get_int(
      attributes, attr::shape_type, domain, int(ShapeType::BoundingBox));
  const VArray<float3> shape_sizes = get_float3(attributes, attr::shape_size, domain, float3(0.0f));
  const VArray<float> radii = get_float(attributes, attr::radius, domain, 0.25f);
  const VArray<float> densities = get_float(attributes, attr::density, domain, 1000.0f);
  const VArray<float> frictions = get_float(attributes, attr::friction, domain, 0.5f);
  const VArray<float> restitutions = get_float(attributes, attr::restitution, domain, 0.0f);
  const VArray<float3> velocities = get_float3(attributes, attr::velocity, domain, float3(0.0f));
  const VArray<float3> ang_vel = get_float3(
      attributes, attr::angular_velocity, domain, float3(0.0f));
  const VArray<float> masses = get_float(attributes, attr::mass, domain, 0.0f);
  const VArray<float3> inertias = get_float3(attributes, attr::inertia, domain, float3(0.0f));
  const VArray<float3> prev_positions = get_float3(
      attributes, attr::prev_position, domain, float3(0.0f));
  const VArray<math::Quaternion> prev_rots = *attributes.lookup_or_default<math::Quaternion>(
      attr::prev_rotation, domain, math::Quaternion::identity());
  const VArray<bool> has_prev_flags = get_bool(attributes, attr::has_prev, domain, false);
  const VArray<MStringProperty> body_names = get_mstring(attributes, attr::body_name, domain);
  const VArray<float> lin_damp = get_float(attributes, attr::linear_damping, domain, 0.02f);
  const VArray<float> ang_damp = get_float(attributes, attr::angular_damping, domain, 0.05f);
  const VArray<float> convex_r = get_float(attributes, attr::convex_radius, domain, 0.005f);
  const VArray<float> radius_top = get_float(attributes, attr::radius_top, domain, 0.0f);
  const VArray<int> dofs = get_int(attributes, attr::allowed_dofs, domain, 0);
  const VArray<bool> sensors = get_bool(attributes, attr::sensor, domain, false);
  const VArray<bool> ccds = get_bool(attributes, attr::ccd, domain, false);
  const VArray<bool> is_hull_inst = *attributes.lookup_or_default<bool>(
      box_engine::attr_compound_hull, domain, false);
  const bool has_compound_rest_attr = attributes.contains(box_engine::attr_compound_local_rest);
  const VArray<float4x4> compound_rests = *attributes.lookup_or_default<float4x4>(
      box_engine::attr_compound_local_rest, domain, float4x4::identity());

  const VArray<float3> previous_scales = get_float3(
      attributes, box_engine::attr_instance_scale, domain, float3(0.0f));
  const Span<int> handles = instances.reference_handles();
  const Span<bke::InstanceReference> refs = instances.references();

  Vector<int> hull_indices;
  Vector<int> compound_indices;
  for (const int i : IndexRange(n)) {
    if (is_hull_inst[i]) {
      hull_indices.append(i);
    }
    else if (shape_types[i] == int(ShapeType::Compound)) {
      compound_indices.append(i);
    }
  }

  Vector<int> all_compound_slaves;
  all_compound_slaves.extend(compound_indices);
  all_compound_slaves.extend(hull_indices);
  const int primary_compound_i = all_compound_slaves.is_empty() ? -1 : all_compound_slaves[0];
  const bool use_persisted_compound = (primary_compound_i >= 0) && has_compound_rest_attr &&
                                      has_prev_flags[primary_compound_i];

  Vector<Vector<float3>> baked_islands;
  float3 compound_center(0.0f);
  float3 compound_half(0.25f);
  auto center_and_bounds_of_islands = [&](Vector<Vector<float3>> &islands,
                                          float3 &r_center,
                                          float3 &r_half) {
    r_center = float3(0.0f);
    int count = 0;
    Vector<float3> all_pts;
    for (const Vector<float3> &island : islands) {
      all_pts.extend(island);
      for (const float3 &p : island) {
        r_center += p;
        count++;
      }
    }
    if (count > 0) {
      r_center /= float(count);
    }
    if (const std::optional<Bounds<float3>> bnds = bounds::min_max(all_pts.as_span())) {
      r_half = math::max(bnds->size() * 0.5f, float3(1.0e-5f));
    }
    for (Vector<float3> &island : islands) {
      for (float3 &p : island) {
        p -= r_center;
      }
    }
  };

  if (primary_compound_i >= 0) {
    if (use_persisted_compound) {
      /* Prefer the constant rest-space baked proxy (PointCloud/Mesh); if absent, reconstruct
       * body-local islands directly via each slave's persisted Frame-1 local transform so world
       * rotation/translation never leaks into local hull shapes. */
      box_engine::resolve_baked_compound_islands_only(geometry_set, baked_islands);
      if (!baked_islands.is_empty()) {
        center_and_bounds_of_islands(baked_islands, compound_center, compound_half);
      }
    }
    else {
      if (!hull_indices.is_empty() && compound_indices.is_empty()) {
        for (const int hi : hull_indices) {
          const int handle = handles[hi];
          if (handle < 0 || handle >= refs.size()) {
            continue;
          }
          const GeometrySet extracted = box_engine::collision_geometry_from_reference(
              refs[handle]);
          const Mesh *mesh = extracted.get_mesh();
          if (!mesh || mesh->verts_num < 3) {
            continue;
          }
          Vector<float3> verts;
          verts.reserve(mesh->verts_num);
          for (const float3 &p : mesh->vert_positions()) {
            verts.append(math::transform_point(transforms[hi], p));
          }
          baked_islands.append(std::move(verts));
        }
      }
      else {
        box_engine::resolve_compound_islands(geometry_set, compound_indices, baked_islands);
      }
      if (!baked_islands.is_empty()) {
        center_and_bounds_of_islands(baked_islands, compound_center, compound_half);
      }
    }
  }

  bool emitted_compound = false;
  for (const int i : IndexRange(n)) {
    if (primary_compound_i >= 0 && i == primary_compound_i &&
        (!baked_islands.is_empty() || use_persisted_compound))
    {
      BodyRead cb;
      fill_body_common(cb,
                       i,
                       body_types,
                       shape_types,
                       shape_sizes,
                       radii,
                       densities,
                       frictions,
                       restitutions,
                       velocities,
                       lin_damp,
                       ang_damp,
                       convex_r,
                       radius_top,
                       dofs,
                       sensors,
                       ccds);
      cb.shape_type = int(ShapeType::Compound);
      cb.has_compound_rest = true;
      cb.compound_rest_center = float3(0.0f);

      if (use_persisted_compound) {
        const float4x4 primary_local_rest = compound_rests[i];
        const float4x4 body_tf = transforms[i] * primary_local_rest;
        cb.position = body_tf.location();
        cb.rotation = math::normalize(math::to_quaternion(math::normalize(body_tf)));
        bool inv_body_ok = false;
        const float4x4 inv_body = math::invert(body_tf, inv_body_ok);
        for (const int ii : all_compound_slaves) {
          const float4x4 local_rest_ii = compound_rests[ii];
          bool rest_ok = false;
          float4x4 slave_local = math::invert(local_rest_ii, rest_ok);
          if (!rest_ok) {
            slave_local = inv_body_ok ? (inv_body * transforms[ii]) : transforms[ii];
          }
          cb.slave_instances.append(ii);
          cb.slave_local_tf.append(slave_local);
          cb.slave_compound_rest.append(local_rest_ii);
        }
        if (baked_islands.is_empty()) {
          Vector<float3> all_pts;
          for (const int k : cb.slave_instances.index_range()) {
            const int ii = cb.slave_instances[k];
            const int handle = handles[ii];
            if (handle < 0 || handle >= refs.size()) {
              continue;
            }
            const GeometrySet extracted = box_engine::collision_geometry_from_reference(
                refs[handle]);
            if (const Mesh *mesh = extracted.get_mesh()) {
              if (is_hull_inst[ii]) {
                if (mesh->verts_num >= 3) {
                  Vector<float3> verts;
                  verts.reserve(mesh->verts_num);
                  for (const float3 &p : mesh->vert_positions()) {
                    const float3 lp = math::transform_point(cb.slave_local_tf[k], p);
                    verts.append(lp);
                    all_pts.append(lp);
                  }
                  baked_islands.append(std::move(verts));
                }
              }
              else {
                const int before = baked_islands.size();
                box_engine::append_transformed_islands(*mesh, cb.slave_local_tf[k], baked_islands);
                for (int isl = before; isl < baked_islands.size(); isl++) {
                  all_pts.extend(baked_islands[isl]);
                }
              }
            }
          }
          if (const std::optional<Bounds<float3>> bnds = bounds::min_max(all_pts.as_span())) {
            compound_half = math::max(bnds->size() * 0.5f, float3(1.0e-5f));
          }
        }
      }
      else {
        const float4x4 rest_tf = math::from_location<float4x4>(compound_center);
        const float4x4 inv_rest = math::from_location<float4x4>(-compound_center);
        cb.position = compound_center;
        cb.rotation = math::Quaternion::identity();
        for (const int ii : all_compound_slaves) {
          const float4x4 slave_local = inv_rest * transforms[ii];
          bool inv_t_ok = false;
          const float4x4 inv_t = math::invert(transforms[ii], inv_t_ok);
          const float4x4 local_rest_ii = inv_t_ok ? (inv_t * rest_tf) : rest_tf;
          cb.slave_instances.append(ii);
          cb.slave_local_tf.append(slave_local);
          cb.slave_compound_rest.append(local_rest_ii);
        }
      }

      if (!baked_islands.is_empty()) {
        cb.shape_size = compound_half;
        cb.island_verts = std::move(baked_islands);
        cb.mass = masses[i];
        cb.inertia = inertias[i];
        cb.velocity = velocities[i];
        cb.angular_velocity = ang_vel[i];
        cb.prev_position = prev_positions[i];
        cb.prev_rotation = prev_rots[i];
        cb.has_prev = has_prev_flags[i];
        cb.name = box_engine::mstring_to_std(body_names[i]);
        r_bodies.append(std::move(cb));
        emitted_compound = true;
        continue;
      }
    }
    if (is_hull_inst[i]) {
      continue;
    }
    if (emitted_compound && shape_types[i] == int(ShapeType::Compound)) {
      continue;
    }

    BodyRead b;
    const float4x4 &tf = transforms[i];
    b.position = tf.location();
    b.rotation = math::normalize(math::to_quaternion(math::normalize(tf)));
    b.angular_velocity = ang_vel[i];
    b.mass = masses[i];
    b.inertia = inertias[i];
    b.prev_position = prev_positions[i];
    b.prev_rotation = prev_rots[i];
    b.has_prev = has_prev_flags[i];
    fill_body_common(b,
                     i,
                     body_types,
                     shape_types,
                     shape_sizes,
                     radii,
                     densities,
                     frictions,
                     restitutions,
                     velocities,
                     lin_damp,
                     ang_damp,
                     convex_r,
                     radius_top,
                     dofs,
                     sensors,
                     ccds);
    const int handle = handles[i];
    if (handle >= 0 && handle < refs.size()) {
      apply_mesh_shape_from_reference(refs[handle], b);
    }
    b.instance_scale = box_engine::instance_scale(tf, previous_scales[i]);
    const float3 scale = math::max(math::abs(b.instance_scale), float3(1e-5f));
    if (ELEM(b.shape_type,
             int(ShapeType::Box),
             int(ShapeType::BoundingBox),
             int(ShapeType::ConvexHull),
             int(ShapeType::TriangleMesh),
             int(ShapeType::Compound)))
    {
      b.shape_size *= scale;
      for (float3 &p : b.local_mesh_verts) {
        p *= scale;
      }
      for (Vector<float3> &island : b.island_verts) {
        for (float3 &p : island) {
          p *= scale;
        }
      }
    }
    else if (b.shape_type == int(ShapeType::Sphere)) {
      b.shape_size.x *= (scale.x + scale.y + scale.z) / 3.0f;
    }
    else if (ELEM(b.shape_type,
                 int(ShapeType::Capsule),
                 int(ShapeType::TaperedCapsule),
                 int(ShapeType::Cylinder),
                 int(ShapeType::TaperedCylinder)))
    {
      /* Capsule / cylinder are Z-up after the bridge rotates Jolt's Y-axis shape. */
      const float r_scale = (scale.x + scale.y) * 0.5f;
      b.shape_size.x *= r_scale;
      b.radius_top *= r_scale;
      b.shape_size.y *= scale.z;
    }
    b.source_instance = i;
    b.name = box_engine::mstring_to_std(body_names[i]);
    r_bodies.append(std::move(b));
  }
}

static void read_bodies_points(const PointCloud &points, Vector<BodyRead> &r_bodies)
{
  const int n = points.totpoint;
  const int start = r_bodies.size();
  r_bodies.resize(start + n);
  const Span<float3> positions = points.positions();
  const bke::AttributeAccessor attributes = points.attributes();
  const bke::AttrDomain domain = bke::AttrDomain::Point;
  const VArray<int> body_types = get_int(attributes, attr::body_type, domain, 2);
  const VArray<int> shape_types = get_int(attributes, attr::shape_type, domain, 0);
  const VArray<float3> shape_sizes = get_float3(attributes, attr::shape_size, domain, float3(0.0f));
  const VArray<float> radii = get_float(attributes, attr::radius, domain, 0.25f);
  const VArray<float> densities = get_float(attributes, attr::density, domain, 1000.0f);
  const VArray<float> frictions = get_float(attributes, attr::friction, domain, 0.5f);
  const VArray<float> restitutions = get_float(attributes, attr::restitution, domain, 0.0f);
  const VArray<float3> velocities = get_float3(attributes, attr::velocity, domain, float3(0.0f));
  const VArray<float3> ang = get_float3(attributes, attr::angular_velocity, domain, float3(0.0f));
  const VArray<float> masses = get_float(attributes, attr::mass, domain, 0.0f);
  const VArray<float3> inertias = get_float3(attributes, attr::inertia, domain, float3(0.0f));
  const VArray<float3> prev_positions = get_float3(
      attributes, attr::prev_position, domain, float3(0.0f));
  const VArray<math::Quaternion> prev_rots = *attributes.lookup_or_default<math::Quaternion>(
      attr::prev_rotation, domain, math::Quaternion::identity());
  const VArray<bool> has_prev_flags = get_bool(attributes, attr::has_prev, domain, false);
  const VArray<MStringProperty> body_names = get_mstring(attributes, attr::body_name, domain);
  const VArray<float> lin_damp = get_float(attributes, attr::linear_damping, domain, 0.02f);
  const VArray<float> ang_damp = get_float(attributes, attr::angular_damping, domain, 0.05f);
  const VArray<float> convex_r = get_float(attributes, attr::convex_radius, domain, 0.005f);
  const VArray<float> radius_top = get_float(attributes, attr::radius_top, domain, 0.0f);
  const VArray<int> dofs = get_int(attributes, attr::allowed_dofs, domain, 0);
  const VArray<bool> sensors = get_bool(attributes, attr::sensor, domain, false);
  const VArray<bool> ccds = get_bool(attributes, attr::ccd, domain, false);
  const VArray<math::Quaternion> rotations = *attributes.lookup_or_default<math::Quaternion>(
      attr::rotation, domain, math::Quaternion::identity());
  for (const int i : IndexRange(n)) {
    BodyRead &b = r_bodies[start + i];
    b.position = positions[i];
    b.rotation = rotations[i];
    b.angular_velocity = ang[i];
    b.mass = masses[i];
    b.inertia = inertias[i];
    b.prev_position = prev_positions[i];
    b.prev_rotation = prev_rots[i];
    b.has_prev = has_prev_flags[i];
    b.name = box_engine::mstring_to_std(body_names[i]);
    fill_body_common(b,
                     i,
                     body_types,
                     shape_types,
                     shape_sizes,
                     radii,
                     densities,
                     frictions,
                     restitutions,
                     velocities,
                     lin_damp,
                     ang_damp,
                     convex_r,
                     radius_top,
                     dofs,
                     sensors,
                     ccds);
  }
}

static void append_mesh_as_collider(const Mesh &mesh, Vector<BodyRead> &r_bodies)
{
  BodyRead b;
  const std::optional<Bounds<float3>> bounds = mesh.bounds_min_max();
  if (bounds) {
    b.position = bounds->center();
    b.shape_size = math::max(bounds->size() * 0.5f, float3(1e-5f));
  }
  b.body_type = 0;
  b.shape_type = int(ShapeType::TriangleMesh);
  b.graph_driven = false;
  b.write_back = false;
  box_engine::fill_triangle_mesh_from_mesh(mesh, b.local_mesh_verts, b.mesh_tri_indices);
  for (float3 &p : b.local_mesh_verts) {
    p -= b.position;
  }
  r_bodies.append(std::move(b));
}

static void read_joints(const PointCloud &points,
                       const GeometrySet &constraints_set,
                       Vector<JointRead> &r_joints)
{
  const int n = points.totpoint;
  r_joints.reinitialize(n);
  const Span<float3> positions = points.positions();
  const bke::AttributeAccessor attributes = points.attributes();
  const bke::AttrDomain domain = bke::AttrDomain::Point;
  const VArray<MStringProperty> a_names = get_mstring(attributes, attr::body_a, domain);
  const VArray<MStringProperty> b_names = get_mstring(attributes, attr::body_b, domain);
  const VArray<int> t = get_int(attributes, attr::joint_type, domain, 3);
  const VArray<float3> axes = get_float3(
      attributes, attr::axis, domain, float3(0.0f, 0.0f, 1.0f));
  const VArray<float3> axes2 = get_float3(
      attributes, attr::axis2, domain, float3(1.0f, 0.0f, 0.0f));
  const VArray<float3> anchor2 = get_float3(attributes, attr::anchor2, domain, float3(0.0f));
  const VArray<float3> pulley1 = get_float3(
      attributes, attr::pulley1, domain, float3(0.0f, 0.0f, 3.0f));
  const VArray<float3> pulley2 = get_float3(
      attributes, attr::pulley2, domain, float3(0.0f, 0.0f, 3.0f));
  const VArray<int> has_pulley = get_int(attributes, attr::has_pulley_points, domain, 0);
  const VArray<float> min_l = get_float(attributes, attr::min_limit, domain, 0.0f);
  const VArray<float> max_l = get_float(attributes, attr::max_limit, domain, 0.0f);
  const VArray<float> min_l2 = get_float(attributes, attr::min_limit2, domain, 0.0f);
  const VArray<float> max_l2 = get_float(attributes, attr::max_limit2, domain, 0.0f);
  const VArray<float> ratio = get_float(attributes, attr::ratio, domain, 1.0f);
  const VArray<float> freq = get_float(attributes, attr::frequency, domain, 0.0f);
  const VArray<float> damp = get_float(attributes, attr::damping, domain, 0.0f);
  const VArray<int> motor = get_int(attributes, attr::motor_state, domain, 0);
  const VArray<float> mtarget = get_float(attributes, attr::motor_target, domain, 0.0f);
  const VArray<float> mforce = get_float(attributes, attr::motor_force, domain, 0.0f);
  const VArray<int> path_id = get_int(attributes, attr::path_id, domain, -1);
  const VArray<float> wr = get_float(attributes, attr::wheel_radius, domain, 0.3f);
  const VArray<float> ww = get_float(attributes, attr::wheel_width, domain, 0.1f);
  const VArray<float> smin = get_float(attributes, attr::suspension_min, domain, 0.2f);
  const VArray<float> smax = get_float(attributes, attr::suspension_max, domain, 0.4f);
  const VArray<float> steer = get_float(attributes, attr::max_steer, domain, 0.0f);
  const VArray<int> nw = get_int(attributes, attr::num_wheels, domain, 4);

  Map<int, Vector<float3>> paths;
  if (const Mesh *mesh = constraints_set.get_mesh()) {
    const VArray<int> ids = *mesh->attributes().lookup_or_default<int>(
        attr::path_id, bke::AttrDomain::Point, -1);
    const Span<float3> vp = mesh->vert_positions();
    for (const int vi : vp.index_range()) {
      paths.lookup_or_add(ids[vi], {}).append(vp[vi]);
    }
  }

  for (const int i : IndexRange(n)) {
    JointRead &j = r_joints[i];
    j.name_a = box_engine::mstring_to_std(a_names[i]);
    j.name_b = box_engine::mstring_to_std(b_names[i]);
    j.joint_type = t[i];
    j.anchor = positions[i];
    j.axis = axes[i];
    j.axis2 = axes2[i];
    j.anchor2 = anchor2[i];
    j.pulley1 = pulley1[i];
    j.pulley2 = pulley2[i];
    j.has_pulley_points = (has_pulley[i] != 0);
    j.min_limit = min_l[i];
    j.max_limit = max_l[i];
    j.min_limit2 = min_l2[i];
    j.max_limit2 = max_l2[i];
    j.ratio = ratio[i];
    j.frequency = freq[i];
    j.damping = damp[i];
    j.motor_state = motor[i];
    j.motor_target = mtarget[i];
    j.motor_force = mforce[i];
    j.path_id = path_id[i];
    j.wheel_radius = wr[i];
    j.wheel_width = ww[i];
    j.suspension_min = smin[i];
    j.suspension_max = smax[i];
    j.max_steer = steer[i];
    j.num_wheels = nw[i];
    if (const Vector<float3> *pv = paths.lookup_ptr(j.path_id)) {
      j.path = *pv;
    }
  }
}

static void resolve_joint_names(const Span<BodyRead> bodies, MutableSpan<JointRead> joints)
{
  Map<std::string, int> names;
  for (const int i : bodies.index_range()) {
    if (!bodies[i].name.empty()) {
      names.add_overwrite(bodies[i].name, i);
    }
  }
  for (JointRead &j : joints) {
    if (!j.name_a.empty()) {
      if (const int *idx = names.lookup_ptr(j.name_a)) {
        j.body_a = *idx;
      }
      else {
        j.body_a = -1;
      }
    }
    if (!j.name_b.empty()) {
      if (const int *idx = names.lookup_ptr(j.name_b)) {
        j.body_b = *idx;
      }
      else {
        j.body_b = -1;
      }
    }
  }
}

static bool body_pose_from_graph(const BodyRead &b)
{
  /* Static + kinematic (and anything tagged graph_driven) keep the incoming matrix.
   * Rebuilding from pos+quat flips quaternion sign / scale polar decomposition and
   * makes a spinning platform flash when it is re-joined every frame. */
  return !b.write_back || b.graph_driven || b.body_type != 2;
}

static void mark_instance_keep(const BodyRead &b, const int n_tf, MutableSpan<char> keep)
{
  if (!b.slave_instances.is_empty()) {
    for (const int ii : b.slave_instances) {
      if (ii >= 0 && ii < n_tf) {
        keep[ii] = 1;
      }
    }
    return;
  }
  const int ii = (b.source_instance >= 0) ? b.source_instance : -1;
  if (ii >= 0 && ii < n_tf) {
    keep[ii] = 1;
  }
}

static void write_instance_results(bke::Instances &instances,
                                   const Span<BodyRead> bodies,
                                   const Span<float3> positions,
                                   const Span<math::Quaternion> rotations,
                                   const Span<float3> velocities,
                                   const Span<float3> ang_vel,
                                   const Span<float3> accelerations,
                                   const Span<float3> ang_accels,
                                   const Span<float> masses,
                                   const Span<float3> inertias)
{
  bke::SpanAttributeWriter<float3> scales =
      instances.attributes_for_write().lookup_or_add_for_write_only_span<float3>(
          box_engine::attr_instance_scale, bke::AttrDomain::Instance);
  if (scales) {
    scales.span.fill(float3(0.0f));
  }
  MutableSpan<float4x4> transforms = instances.transforms_for_write();
  const int n_tf = transforms.size();
  /* Snapshot graph-owned poses so their matrices remain bit-exact (0 ULP drift). */
  Array<char> keep(n_tf, 0);
  for (const int bi : bodies.index_range()) {
    const BodyRead &b = bodies[bi];
    if (body_pose_from_graph(b)) {
      mark_instance_keep(b, n_tf, keep);
    }
  }
  Array<float4x4> keep_tf(n_tf);
  for (int i = 0; i < n_tf; i++) {
    if (keep[i]) {
      keep_tf[i] = transforms[i];
    }
  }

  Array<float3> inst_vel(n_tf, float3(0.0f));
  Array<float3> inst_ang(n_tf, float3(0.0f));
  Array<float3> inst_accel(n_tf, float3(0.0f));
  Array<float3> inst_ang_accel(n_tf, float3(0.0f));
  Array<float> inst_mass(n_tf, 0.0f);
  Array<float3> inst_inertia(n_tf, float3(0.0f));
  Array<float3> inst_prev_pos(n_tf, float3(0.0f));
  Array<math::Quaternion> inst_prev_rot(n_tf, math::Quaternion::identity());
  Array<bool> inst_has_prev(n_tf, false);
  bool any_compound_rest = false;
  Array<float4x4> inst_compound_rest(n_tf, float4x4::identity());
  for (const BodyRead &b : bodies) {
    if (b.has_compound_rest) {
      any_compound_rest = true;
      for (const int k : b.slave_instances.index_range()) {
        const int ii = b.slave_instances[k];
        if (ii >= 0 && ii < n_tf && k < b.slave_compound_rest.size()) {
          inst_compound_rest[ii] = b.slave_compound_rest[k];
        }
      }
    }
  }
  auto stamp_state = [&](const int ii, const int bi, const BodyRead &b) {
    if (ii < 0 || ii >= n_tf) {
      return;
    }
    inst_vel[ii] = velocities[bi];
    inst_ang[ii] = ang_vel[bi];
    inst_accel[ii] = accelerations[bi];
    inst_ang_accel[ii] = ang_accels[bi];
    inst_mass[ii] = masses[bi];
    inst_inertia[ii] = inertias[bi];
    inst_prev_pos[ii] = b.position;
    inst_prev_rot[ii] = b.rotation;
    inst_has_prev[ii] = true;
  };
  for (const int bi : bodies.index_range()) {
    const BodyRead &b = bodies[bi];
    if (body_pose_from_graph(b)) {
      const int ii = (b.source_instance >= 0) ? b.source_instance : bi;
      stamp_state(ii, bi, b);
      for (const int k : b.slave_instances.index_range()) {
        stamp_state(b.slave_instances[k], bi, b);
      }
      continue;
    }
    if (!b.slave_instances.is_empty()) {
      const float4x4 body_tf = math::from_loc_rot<float4x4>(positions[bi], rotations[bi]);
      for (const int k : b.slave_instances.index_range()) {
        const int ii = b.slave_instances[k];
        if (ii < 0 || ii >= n_tf) {
          continue;
        }
        if (!keep[ii]) {
          transforms[ii] = body_tf * b.slave_local_tf[k];
        }
        stamp_state(ii, bi, b);
      }
      continue;
    }
    const int ii = (b.source_instance >= 0) ? b.source_instance : bi;
    if (ii < 0 || ii >= n_tf) {
      continue;
    }
    if (scales) {
      scales.span[ii] = b.instance_scale;
    }
    if (!keep[ii]) {
      transforms[ii] = math::from_loc_rot_scale<float4x4>(
          positions[bi], rotations[bi], b.instance_scale);
    }
    stamp_state(ii, bi, b);
  }
  for (int i = 0; i < n_tf; i++) {
    if (keep[i]) {
      transforms[i] = keep_tf[i];
    }
  }
  if (scales) {
    scales.finish();
  }
  bke::MutableAttributeAccessor attributes = instances.attributes_for_write();
  bke::SpanAttributeWriter<float3> vel = attributes.lookup_or_add_for_write_only_span<float3>(
      attr::velocity, bke::AttrDomain::Instance);
  bke::SpanAttributeWriter<float3> ang = attributes.lookup_or_add_for_write_only_span<float3>(
      attr::angular_velocity, bke::AttrDomain::Instance);
  if (vel) {
    vel.span.copy_from(inst_vel.as_span());
    vel.finish();
  }
  if (ang) {
    ang.span.copy_from(inst_ang.as_span());
    ang.finish();
  }
  bke::SpanAttributeWriter<float3> accel_w = attributes.lookup_or_add_for_write_only_span<float3>(
      attr::acceleration, bke::AttrDomain::Instance);
  bke::SpanAttributeWriter<float3> ang_accel_w =
      attributes.lookup_or_add_for_write_only_span<float3>(attr::angular_acceleration,
                                                          bke::AttrDomain::Instance);
  if (accel_w) {
    accel_w.span.copy_from(inst_accel.as_span());
    accel_w.finish();
  }
  if (ang_accel_w) {
    ang_accel_w.span.copy_from(inst_ang_accel.as_span());
    ang_accel_w.finish();
  }
  bke::SpanAttributeWriter<float> mass_w = attributes.lookup_or_add_for_write_only_span<float>(
      attr::mass, bke::AttrDomain::Instance);
  bke::SpanAttributeWriter<float3> inertia_w = attributes.lookup_or_add_for_write_only_span<float3>(
      attr::inertia, bke::AttrDomain::Instance);
  bke::SpanAttributeWriter<float3> prev_pos_w = attributes.lookup_or_add_for_write_only_span<float3>(
      attr::prev_position, bke::AttrDomain::Instance);
  bke::SpanAttributeWriter<math::Quaternion> prev_rot_w =
      attributes.lookup_or_add_for_write_only_span<math::Quaternion>(attr::prev_rotation,
                                                                    bke::AttrDomain::Instance);
  if (mass_w) {
    mass_w.span.copy_from(inst_mass.as_span());
    mass_w.finish();
  }
  if (inertia_w) {
    inertia_w.span.copy_from(inst_inertia.as_span());
    inertia_w.finish();
  }
  if (any_compound_rest) {
    bke::SpanAttributeWriter<float4x4> comp_rest_w =
        attributes.lookup_or_add_for_write_only_span<float4x4>(
            box_engine::attr_compound_local_rest, bke::AttrDomain::Instance);
    if (comp_rest_w) {
      comp_rest_w.span.copy_from(inst_compound_rest.as_span());
      comp_rest_w.finish();
    }
  }
  if (prev_pos_w) {
    prev_pos_w.span.copy_from(inst_prev_pos.as_span());
    prev_pos_w.finish();
  }
  if (prev_rot_w) {
    prev_rot_w.span.copy_from(inst_prev_rot.as_span());
    prev_rot_w.finish();
  }
  bke::SpanAttributeWriter<bool> has_prev_w = attributes.lookup_or_add_for_write_only_span<bool>(
      attr::has_prev, bke::AttrDomain::Instance);
  if (has_prev_w) {
    has_prev_w.span.copy_from(inst_has_prev.as_span());
    has_prev_w.finish();
  }
}

static uint64_t hash_topology(const Span<BodyRead> bodies, const Span<JointRead> joints)
{
  uint64_t h = uint64_t(bodies.size()) * 1000003ull ^ uint64_t(joints.size());
  for (const BodyRead &b : bodies) {
    h = h * 1000003ull ^ uint64_t(b.shape_type);
    h = h * 1000003ull ^ uint64_t(b.body_type);
    h = h * 1000003ull ^ uint64_t(b.local_mesh_verts.size());
    h = h * 1000003ull ^ uint64_t(b.mesh_tri_indices.size());
    h = h * 1000003ull ^ uint64_t(b.island_verts.size());
  }
  for (const JointRead &j : joints) {
    h = h * 1000003ull ^ uint64_t(j.joint_type);
    h = h * 1000003ull ^ uint64_t(uint32_t(j.body_a));
    h = h * 1000003ull ^ uint64_t(uint32_t(j.body_b));
    h = h * 1000003ull ^ uint64_t(j.path.size());
  }
  return h;
}

static rbd_world::RbdDomainStepResult step_jolt_domain_impl(
    GeoNodeExecParams &params,
    BundlePtr world_in,
    Span<BundlePtr> effector_bundles,
    const rbd_world::RbdDomainStepOptions &opts,
    const Span<geometry::coupling::CouplingBodyWrench> external_wrenches,
    const Span<SharedColliderProxy> extra_colliders)
{
  const auto t_start = std::chrono::steady_clock::now();
  rbd_world::RbdDomainStepResult result;

  if (opts.engine == int(RbdEngineKind::Box3D) || opts.engine == int(RbdEngineKind::Box2D)) {
    return rbd_world::step_box_engine_domain(
        params, std::move(world_in), opts, external_wrenches, extra_colliders, effector_bundles);
  }

  const rbd_world::RbdWorldForceOverrides force_ov = rbd_world::extract_world_force_overrides(
      world_in.get(), opts.gravity, /*skip_multi_physics_force=*/true);
  float3 gravity = force_ov.gravity;
  const fn::Field<float3> &force_field = opts.force_field;
  const fn::Field<float3> &torque_field = opts.torque_field;
  float dt = opts.dt;
  const int substeps = std::max(opts.substeps, 1);
  const bool ccd = opts.ccd;
  const bool allow_sleeping = opts.allow_sleeping;
  const float sleep_threshold = opts.sleep_threshold;
  const bool reset_btn = opts.reset;

  rbd_world::RbdWorldExtracted world_ext = rbd_world::extract_rbd_world(world_in.get());
  const bool carried_stepped = world_ext.state.present && !world_ext.state_bodies.is_empty();
  GeometrySet geometry_set = carried_stepped ?
                                 world_ext.state_bodies :
                                 rbd_world::resolve_world_bodies(world_ext, GeometrySet());
  GeometrySet constraints_set = carried_stepped ?
                                    world_ext.state_constraints :
                                    rbd_world::resolve_world_constraints(world_ext, GeometrySet());

  const bool has_world_in = (world_in != nullptr);
  rbd_world::RbdWorldState rbd_state = world_ext.state;
  rbd_state.present = true;
  rbd_state.engine = "Jolt";

  /* Collect unified effectors from Effectors multi-input (including domain passthrough
   * spawners) and universal effectors embedded in world_in (excluding world_in's initial
   * RbdBodies/RbdConstraints passthroughs so Frame-1 setup bundles never re-spawn). */
  multi_physics_world::UnifiedEffectors ueff;
  multi_physics_world::collect_unified_effectors(
      effector_bundles, multi_physics_world::MULTI_DOMAIN_RBD, ueff);
  if (world_in) {
    multi_physics_world::UnifiedEffectors ueff_world;
    multi_physics_world::collect_unified_effectors(
        Span<BundlePtr>(&world_in, 1), multi_physics_world::MULTI_DOMAIN_RBD, ueff_world);
    ueff.colliders.extend(ueff_world.colliders);
    ueff.forces.extend(ueff_world.forces);
    ueff.properties.extend(ueff_world.properties);
    ueff.custom_effectors.extend(ueff_world.custom_effectors);
  }

  /* Merge per-frame RbdBodies / RbdConstraints passed via Effectors (updating existing matching
   * Kinematic bodies / constraints in-place, and appending truly new spawners). */
  rbd_world::merge_effector_rbd_updates_and_spawns(
      geometry_set, constraints_set, effector_bundles, ueff.domain_passthrough_bundles);

  /* Execute Pre-Solve Geometry Physics Custom Effectors before reading bodies/constraints. */
  multi_physics_world::evaluate_physics_custom_effectors(params,
                                                         ueff.custom_effectors.as_span(),
                                                         0,
                                                         geometry_set,
                                                         &constraints_set,
                                                         rbd_state.sim_time,
                                                         dt);

  auto finish_result = [&]() -> rbd_world::RbdDomainStepResult {
    result.world_out = rbd_world::build_output_world_bundle(
        world_in.get(), geometry_set, constraints_set, rbd_state);
    result.bodies_geo = std::move(geometry_set);
    const auto t_end = std::chrono::steady_clock::now();
    result.step_ms = std::chrono::duration<float, std::milli>(t_end - t_start).count();
    return result;
  };

#ifndef WITH_JOLT
  params.error_message_add(NodeWarningType::Error, "Built without WITH_JOLT");
  return finish_result();
#else
  const int vel_steps = std::max(opts.velocity_steps, 2);
  const int pos_steps = std::max(opts.position_steps, 1);
  const float penetration_slop = opts.penetration_slop;
  const std::string cache_ns = box_engine::solver_cache_key(params, "jolt");
  const bool in_zone = box_engine::in_simulation_zone(params);
  if (rbd_state.world_token.empty()) {
    rbd_state.world_token = cache_ns;
  }
  if (!in_zone && !has_world_in) {
    params.error_message_add(
        NodeWarningType::Info,
        TIP_("Not in a Simulation Zone: state lives in a hidden world and is not cached"));
  }

  if (geometry_set.is_empty()) {
    return finish_result();
  }

  Vector<BodyRead> bodies;
  IndexRange instance_bodies(0, 0);
  IndexRange point_bodies(0, 0);
  int bare_mesh_body = -1;

  if (const bke::Instances *instances = geometry_set.get_instances()) {
    if (instances->instances_num() > 0) {
      const int start = bodies.size();
      read_bodies_instances(geometry_set, bodies);
      instance_bodies = IndexRange(start, bodies.size() - start);
    }
  }
  if (const PointCloud *points = geometry_set.get_pointcloud()) {
    if (points->totpoint > 0 && !box_engine::pointcloud_is_compound_proxy_only(*points)) {
      const int start = bodies.size();
      read_bodies_points(*points, bodies);
      point_bodies = IndexRange(start, bodies.size() - start);
    }
  }
  if (const Mesh *mesh = geometry_set.get_mesh()) {
    if (box_engine::mesh_is_compound_proxy(*mesh)) {
      if (!instance_bodies.is_empty()) {
        geometry_set.remove(GeometryComponent::Type::Mesh);
      }
    }
    else if (mesh->verts_num > 0) {
      const bool has_other_bodies = !bodies.is_empty();
      const int mesh_idx = bodies.size();
      /* Bare mesh is a static collider. Tag Dynamic via Jolt Set Rigid Body. */
      append_mesh_as_collider(*mesh, bodies);
      if (bodies.size() > mesh_idx) {
        bodies.last().write_back = false;
        bodies.last().graph_driven = false;
        bodies.last().body_type = 0;
        if (!has_other_bodies) {
          bare_mesh_body = mesh_idx;
        }
      }
    }
  }
  if (bodies.is_empty()) {
    params.error_message_add(
        NodeWarningType::Error,
        TIP_("Jolt: no bodies. Use World Bundle, Instances, Points, or Mesh (try Jolt Set Rigid Body)"));
    return finish_result();
  }

  const int num_rbd_bodies = bodies.size();

  /* Snapshot pre-step instance transforms and bare mesh for exact moving collider proxies. */
  Vector<float4x4> prev_inst_transforms;
  bke::GeometrySet prev_bare_mesh_geo;
  if (opts.extract_collider_proxies) {
    if (const bke::Instances *instances = geometry_set.get_instances()) {
      prev_inst_transforms.extend(instances->transforms());
    }
    if (const Mesh *mesh = geometry_set.get_mesh()) {
      prev_bare_mesh_geo = bke::GeometrySet::from_mesh(BKE_mesh_copy_for_eval(*mesh));
    }
  }

  /* Append cross-solver extra mesh colliders (e.g., Vellum cloth / XPBD sheets) as temporary
   * double-sided Static TriangleMesh bodies so RBD objects collide with & fall through torn cloth
   * without shifting [0, num_rbd_bodies) wrench/proxy IDs. */
  for (const int ci : extra_colliders.index_range()) {
    const SharedColliderProxy &proxy = extra_colliders[ci];
    if (proxy.curr_geo.is_empty()) {
      continue;
    }
    bke::GeometrySet realized_col = proxy.curr_geo;
    if (realized_col.has_instances()) {
      geometry::RealizeInstancesOptions r_opts;
      realized_col = geometry::realize_instances(std::move(realized_col), r_opts).geometry;
    }
    const Mesh *col_mesh = realized_col.get_mesh();
    if (col_mesh == nullptr || col_mesh->verts_num < 3 || col_mesh->faces_num < 1) {
      continue;
    }
    const Span<float3> mverts = col_mesh->vert_positions();
    const Span<int> corner_verts = col_mesh->corner_verts();
    const Span<int3> corner_tris = col_mesh->corner_tris();
    if (corner_tris.is_empty()) {
      continue;
    }

    BodyRead cb;
    cb.name = fmt::format("__extra_col_{}_{}", ci, proxy.key);
    cb.body_type = 0; /* Static TriangleMesh collider */
    cb.shape_type = int(ShapeType::TriangleMesh);
    cb.friction = 0.55f;
    cb.restitution = 0.0f;
    cb.graph_driven = false;
    cb.write_back = false;
    cb.position = float3(0.0f);
    if (const std::optional<Bounds<float3>> bnds = col_mesh->bounds_min_max()) {
      cb.shape_size = math::max(bnds->size() * 0.5f, float3(1.0e-4f));
    }

    const bool two_sided = box_engine::mesh_has_boundary_edges(*col_mesh);
    const int n_verts = mverts.size();
    if (two_sided) {
      const Span<float3> vnormals = col_mesh->vert_normals();
      constexpr float kHalfShell = 0.0015f;
      cb.local_mesh_verts.resize(n_verts * 2);
      for (int vi = 0; vi < n_verts; ++vi) {
        const float3 vn = (vi < vnormals.size() && math::length_squared(vnormals[vi]) > 1.0e-12f) ?
                              math::normalize(vnormals[vi]) :
                              float3(0.0f, 0.0f, 1.0f);
        cb.local_mesh_verts[vi] = mverts[vi] + vn * kHalfShell;
        cb.local_mesh_verts[n_verts + vi] = mverts[vi] - vn * kHalfShell;
      }
      cb.mesh_tri_indices.reserve(corner_tris.size() * 6);
      for (const int3 &ct : corner_tris) {
        const int i0 = corner_verts[ct[0]];
        const int i1 = corner_verts[ct[1]];
        const int i2 = corner_verts[ct[2]];
        if (i0 == i1 || i1 == i2 || i2 == i0) {
          continue;
        }
        cb.mesh_tri_indices.append(i0);
        cb.mesh_tri_indices.append(i1);
        cb.mesh_tri_indices.append(i2);
        cb.mesh_tri_indices.append(n_verts + i0);
        cb.mesh_tri_indices.append(n_verts + i2);
        cb.mesh_tri_indices.append(n_verts + i1);
      }
    }
    else {
      box_engine::fill_triangle_mesh_from_mesh(*col_mesh, cb.local_mesh_verts, cb.mesh_tri_indices);
    }

    if (cb.mesh_tri_indices.size() < 3) {
      continue;
    }

    /* Encode deformed vertex positions into convex_radius (unused by Jolt MeshShape) so
     * jolt.cc:shape_fp_of refreshes deformed interiors even when corner verts stay pinned. */
    uint32_t vhash = uint32_t(cb.local_mesh_verts.size()) * 2654435761u ^
                     uint32_t(cb.mesh_tri_indices.size());
    for (const float3 &p : cb.local_mesh_verts) {
      const uint32_t qx = uint32_t(int32_t(std::lround(double(p.x) * 500.0)));
      const uint32_t qy = uint32_t(int32_t(std::lround(double(p.y) * 500.0)));
      const uint32_t qz = uint32_t(int32_t(std::lround(double(p.z) * 500.0)));
      vhash = vhash * 16777619u ^ (qx ^ (qy << 10) ^ (qz << 20));
    }
    cb.convex_radius = 0.002f * float((vhash & 1023u) + 1u);
    bodies.append(std::move(cb));
  }

  /* Append Physics Collider bundles from Effectors as temporary TriangleMesh colliders. */
  for (const int ci : ueff.colliders.index_range()) {
    const multi_physics_world::PhysicsColliderData &pc = ueff.colliders[ci];
    if (!pc.enable || pc.geometry.is_empty()) {
      continue;
    }
    bke::GeometrySet realized_col = pc.geometry;
    if (realized_col.has_instances()) {
      geometry::RealizeInstancesOptions r_opts;
      realized_col = geometry::realize_instances(std::move(realized_col), r_opts).geometry;
    }
    const Mesh *col_mesh = realized_col.get_mesh();
    if (col_mesh == nullptr || col_mesh->verts_num < 3 || col_mesh->faces_num < 1) {
      continue;
    }
    const Span<float3> mverts = col_mesh->vert_positions();
    const Span<int> corner_verts = col_mesh->corner_verts();
    const Span<int3> corner_tris = col_mesh->corner_tris();
    if (corner_tris.is_empty()) {
      continue;
    }
    BodyRead cb;
    cb.name = fmt::format("__phys_col_{}_{}", ci, pc.collider_key);
    cb.body_type = 0;
    cb.shape_type = int(ShapeType::TriangleMesh);
    cb.friction = std::max(pc.friction, 0.0f);
    cb.restitution = std::clamp(pc.bounce, 0.0f, 1.0f);
    cb.graph_driven = false;
    cb.write_back = false;
    cb.position = float3(0.0f);
    if (const std::optional<Bounds<float3>> bnds = col_mesh->bounds_min_max()) {
      cb.shape_size = math::max(bnds->size() * 0.5f, float3(1.0e-4f));
    }
    const bool two_sided = pc.double_sided && box_engine::mesh_has_boundary_edges(*col_mesh);
    const int n_verts = mverts.size();
    if (two_sided) {
      const Span<float3> vnormals = col_mesh->vert_normals();
      const float half_shell = std::max(pc.thickness * 0.5f, 0.0015f);
      cb.local_mesh_verts.resize(n_verts * 2);
      for (int vi = 0; vi < n_verts; ++vi) {
        const float3 vn = (vi < vnormals.size() && math::length_squared(vnormals[vi]) > 1.0e-12f) ?
                              math::normalize(vnormals[vi]) :
                              float3(0.0f, 0.0f, 1.0f);
        cb.local_mesh_verts[vi] = mverts[vi] + vn * half_shell;
        cb.local_mesh_verts[n_verts + vi] = mverts[vi] - vn * half_shell;
      }
      cb.mesh_tri_indices.reserve(corner_tris.size() * 6);
      for (const int3 &ct : corner_tris) {
        const int i0 = corner_verts[ct[0]];
        const int i1 = corner_verts[ct[1]];
        const int i2 = corner_verts[ct[2]];
        if (i0 == i1 || i1 == i2 || i2 == i0) {
          continue;
        }
        cb.mesh_tri_indices.append(i0);
        cb.mesh_tri_indices.append(i1);
        cb.mesh_tri_indices.append(i2);
        cb.mesh_tri_indices.append(n_verts + i0);
        cb.mesh_tri_indices.append(n_verts + i2);
        cb.mesh_tri_indices.append(n_verts + i1);
      }
    }
    else {
      box_engine::fill_triangle_mesh_from_mesh(*col_mesh, cb.local_mesh_verts, cb.mesh_tri_indices);
    }
    if (cb.mesh_tri_indices.size() >= 3) {
      uint32_t vhash = uint32_t(cb.local_mesh_verts.size()) * 2654435761u ^
                       uint32_t(cb.mesh_tri_indices.size());
      for (const float3 &p : cb.local_mesh_verts) {
        const uint32_t qx = uint32_t(int32_t(std::lround(double(p.x) * 500.0)));
        const uint32_t qy = uint32_t(int32_t(std::lround(double(p.y) * 500.0)));
        const uint32_t qz = uint32_t(int32_t(std::lround(double(p.z) * 500.0)));
        vhash = vhash * 16777619u ^ (qx ^ (qy << 10) ^ (qz << 20));
      }
      cb.convex_radius = 0.002f * float((vhash & 1023u) + 1u);
      bodies.append(std::move(cb));
    }
  }

  /* Support 3-stage Anim -> Physics -> Anim (`animated` bool) and PD `target_blend` /
   * `target_transform` attributes on Instances and PointClouds. */
  auto apply_anim_and_target_attrs = [&](const GeometryComponent &comp,
                                         const bke::AttrDomain domain,
                                         const IndexRange range) {
    if (range.is_empty()) {
      return;
    }
    const std::optional<bke::AttributeAccessor> attrs = comp.attributes();
    if (!attrs) {
      return;
    }
    const int n = int(range.size());
    if (attrs->contains("animated")) {
      const VArray<bool> anim_va = *attrs->lookup_or_default<bool>("animated", domain, false);
      for (int i = 0; i < n; ++i) {
        BodyRead &b = bodies[range[i]];
        if (anim_va[i]) {
          b.body_type = 1;
          b.graph_driven = true;
        }
        else if (b.body_type == 1) {
          b.body_type = 2;
          b.graph_driven = false;
        }
      }
    }
    if (attrs->contains("target_blend") && attrs->contains("target_transform") && dt > 1.0e-6f) {
      const VArray<float> tb_va = *attrs->lookup_or_default<float>("target_blend", domain, 0.0f);
      const VArray<float4x4> tt_va = *attrs->lookup_or_default<float4x4>(
          "target_transform", domain, float4x4::identity());
      const float tau = std::max(dt * 2.0f, 0.02f);
      for (int i = 0; i < n; ++i) {
        BodyRead &b = bodies[range[i]];
        const float w = std::clamp(tb_va[i], 0.0f, 1.0f);
        if (b.body_type != 2 || w <= 1.0e-4f) {
          continue;
        }
        const float4x4 &tm = tt_va[i];
        const float3 tpos = tm.location();
        const math::Quaternion trot = math::normalize(
            math::to_quaternion(math::normalize(tm)));
        const float3 v_des = (tpos - b.position) / tau;
        b.velocity = math::interpolate(b.velocity, v_des, w);
        math::Quaternion dq = trot * math::invert(b.rotation);
        if (dq.w < 0.0f) {
          dq = -dq;
        }
        const float3 v_imag(dq.x, dq.y, dq.z);
        const float sin_half = math::length(v_imag);
        if (sin_half > 1.0e-6f) {
          const float angle = 2.0f * std::atan2(sin_half, dq.w);
          const float3 ang_des = (v_imag / sin_half) * (angle / tau);
          b.angular_velocity = math::interpolate(b.angular_velocity, ang_des, w);
        }
      }
    }
  };
  if (!instance_bodies.is_empty() && geometry_set.has_instances()) {
    apply_anim_and_target_attrs(*geometry_set.get_component<bke::InstancesComponent>(),
                                bke::AttrDomain::Instance,
                                instance_bodies);
  }
  if (!point_bodies.is_empty() && geometry_set.has_pointcloud()) {
    apply_anim_and_target_attrs(*geometry_set.get_component<bke::PointCloudComponent>(),
                                bke::AttrDomain::Point,
                                point_bodies);
  }

  /* Evaluate custom Force & Torque fields (plus optional 'force'/'torque' attributes) per body. */
  auto apply_forces_on_component = [&](const GeometryComponent &comp,
                                       const bke::AttrDomain domain,
                                       const IndexRange range) {
    if (range.is_empty()) {
      return;
    }
    const int n = int(range.size());
    const bke::GeometryFieldContext ctx{comp, domain};
    fn::FieldEvaluator eval{ctx, n};
    Array<float3> eval_f(n, float3(0.0f));
    Array<float3> eval_t(n, float3(0.0f));
    eval.add_with_destination(force_field, eval_f.as_mutable_span());
    eval.add_with_destination(torque_field, eval_t.as_mutable_span());
    eval.evaluate();
    const std::optional<bke::AttributeAccessor> attrs = comp.attributes();
    const VArray<float3> attr_f = attrs ? *attrs->lookup_or_default<float3>(
                                              "force", domain, float3(0.0f)) :
                                          VArray<float3>::from_single(float3(0.0f), n);
    const VArray<float3> attr_t = attrs ? *attrs->lookup_or_default<float3>(
                                              "torque", domain, float3(0.0f)) :
                                          VArray<float3>::from_single(float3(0.0f), n);
    for (int i = 0; i < n; i++) {
      bodies[range[i]].force = eval_f[i] + attr_f[i];
      bodies[range[i]].torque = eval_t[i] + attr_t[i];
    }
  };
  if (!instance_bodies.is_empty() && geometry_set.has_instances()) {
    apply_forces_on_component(*geometry_set.get_component<bke::InstancesComponent>(),
                              bke::AttrDomain::Instance,
                              instance_bodies);
  }
  if (!point_bodies.is_empty() && geometry_set.has_pointcloud()) {
    apply_forces_on_component(*geometry_set.get_component<bke::PointCloudComponent>(),
                              bke::AttrDomain::Point,
                              point_bodies);
  }

  /* Apply optional World-bundle force/torque overrides onto Dynamic bodies. */
  if (math::length_squared(force_ov.extra_force) > 1.0e-12f ||
      math::length_squared(force_ov.extra_torque) > 1.0e-12f)
  {
    for (BodyRead &b : bodies) {
      if (b.body_type == 2) {
        b.force += force_ov.extra_force;
        b.torque += force_ov.extra_torque;
      }
    }
  }

  /* Route global (unfiltered) Physics Force Gravity into Jolt's native world gravity so:
   * 1. Jolt applies exact per-body acceleration regardless of shape mass.
   * 2. Resting stacks can sleep cleanly instead of being force-woken every substep by AddForce.
   * 3. Physics Property gravity_scale below scales the effective world gravity properly. */
  for (const multi_physics_world::PhysicsForceData &pf : ueff.forces) {
    if (!pf.enable || pf.mode != 0 || !pf.filter.empty()) {
      continue;
    }
    gravity += pf.vector * pf.strength;
  }

  /* Apply Physics Property overrides (Common + RBD). */
  for (const multi_physics_world::PhysicsPropertyData &prop : ueff.properties) {
    if (!prop.enable) {
      continue;
    }
    if (prop.set_freeze && prop.freeze) {
      dt = 0.0f;
    }
    if (prop.set_gravity_scale && prop.filter.empty()) {
      gravity *= prop.gravity_scale;
    }
    for (int bi = 0; bi < num_rbd_bodies; ++bi) {
      BodyRead &b = bodies[bi];
      if (!prop.filter.empty() && b.name != prop.filter) {
        continue;
      }
      if (prop.set_friction) {
        b.friction = std::max(prop.friction, 0.0f);
      }
      if (prop.set_velocity_damping) {
        b.linear_damping = std::clamp(prop.velocity_damping, 0.0f, 1.0f);
      }
      if (prop.set_body_type) {
        b.body_type = std::clamp(prop.body_type, 0, 2);
        b.graph_driven = (b.body_type == 1);
      }
      const float mass_est = (b.mass > 1.0e-5f) ?
                                 b.mass :
                                 std::max(b.density * 8.0f * b.shape_size.x * b.shape_size.y *
                                              b.shape_size.z,
                                          1.0e-3f);
      if (prop.set_linear_impulse && b.body_type == 2) {
        b.velocity += prop.linear_impulse / mass_est;
      }
      if (prop.set_angular_impulse && b.body_type == 2) {
        b.angular_velocity += prop.angular_impulse / mass_est;
      }
    }
  }

  /* Apply Physics Force (analytic modes 0..5 and Custom Field mode 6) onto Dynamic bodies. */
  for (const multi_physics_world::PhysicsForceData &pf : ueff.forces) {
    if (!pf.enable) {
      continue;
    }
    if (pf.mode == 6 && (pf.custom_field.is_field() || pf.custom_field.is_single())) {
      auto eval_field_on_range = [&](const GeometryComponent &comp,
                                     const bke::AttrDomain domain,
                                     const IndexRange range) {
        if (range.is_empty()) {
          return;
        }
        const int n = int(range.size());
        const bke::GeometryFieldContext ctx{comp, domain};
        Array<float3> vecs(n, float3(0.0f));
        Array<bool> sel(n, true);
        fn::FieldEvaluator eval{ctx, n};
        bke::SocketValueVariant fc = pf.custom_field;
        const fn::Field<float3> vec_field = fc.ensure_type<fn::Field<float3>>();
        eval.add_with_destination(vec_field, vecs.as_mutable_span());
        if (pf.selection_field.is_field() || pf.selection_field.is_single()) {
          bke::SocketValueVariant sc = pf.selection_field;
          const fn::Field<bool> sel_field = sc.ensure_type<fn::Field<bool>>();
          eval.add_with_destination(sel_field, sel.as_mutable_span());
        }
        eval.evaluate();
        for (int i = 0; i < n; ++i) {
          if (!sel[i]) {
            continue;
          }
          BodyRead &b = bodies[range[i]];
          if (b.body_type != 2 || (!pf.filter.empty() && b.name != pf.filter)) {
            continue;
          }
          const float3 fval = vecs[i] * pf.strength;
          if (pf.apply_mode == 0) {
            b.accel += fval;
          }
          else if (pf.apply_mode == 1) {
            b.force += fval;
          }
          else if (pf.apply_mode == 2) {
            b.velocity = fval;
          }
          else {
            b.velocity = math::interpolate(
                b.velocity, fval, std::clamp(pf.blend_factor, 0.0f, 1.0f));
          }
        }
      };
      if (!instance_bodies.is_empty() && geometry_set.has_instances()) {
        eval_field_on_range(*geometry_set.get_component<bke::InstancesComponent>(),
                            bke::AttrDomain::Instance,
                            instance_bodies);
      }
      if (!point_bodies.is_empty() && geometry_set.has_pointcloud()) {
        eval_field_on_range(*geometry_set.get_component<bke::PointCloudComponent>(),
                            bke::AttrDomain::Point,
                            point_bodies);
      }
      continue;
    }

    if (pf.mode == 0 && pf.filter.empty()) {
      /* Global Gravity is already applied via Jolt's native world gravity above. */
      continue;
    }
    for (int bi = 0; bi < num_rbd_bodies; ++bi) {
      BodyRead &b = bodies[bi];
      if (b.body_type != 2 || (!pf.filter.empty() && b.name != pf.filter)) {
        continue;
      }
      float falloff = 1.0f;
      if (pf.radius > 1.0e-5f && (pf.mode == 4 || pf.mode == 5)) {
        const float d = math::distance(b.position, pf.position);
        if (d >= pf.radius) {
          continue;
        }
        falloff = 1.0f - (d / pf.radius);
      }
      if (pf.mode == 0) {
        b.accel += pf.vector * pf.strength;
      }
      else if (pf.mode == 1) {
        b.accel += (pf.vector * pf.strength - b.velocity);
      }
      else if (pf.mode == 2) {
        b.accel += -b.velocity * pf.strength;
      }
      else if (pf.mode == 3) {
        const float f = std::max(pf.frequency, 0.05f);
        const float s = float(pf.seed) * 0.37f;
        const float3 p = b.position * f + float3(s, s * 1.3f, s * 0.7f);
        const float3 turb(std::sin(p.y * 2.1f + p.z * 1.7f),
                          std::sin(p.z * 2.3f + p.x * 1.9f),
                          std::sin(p.x * 1.8f + p.y * 2.5f));
        b.accel += turb * pf.strength;
      }
      else if (pf.mode == 4) {
        const float3 axis = math::length_squared(pf.vector) > 1.0e-8f ?
                                math::normalize(pf.vector) :
                                float3(0.0f, 0.0f, 1.0f);
        const float3 rel = b.position - pf.position;
        const float3 tang = math::cross(axis, rel);
        b.accel += tang * (pf.strength * falloff);
      }
      else if (pf.mode == 5) {
        const float3 rel = b.position - pf.position;
        const float len = math::length(rel);
        if (len > 1.0e-5f) {
          b.accel += (rel / len) * (pf.strength * falloff);
        }
      }
    }
  }

  /* Inject coupled external wrenches onto Dynamic bodies (wake threshold > 1e-4). */
  for (const geometry::coupling::CouplingBodyWrench &w : external_wrenches) {
    if (w.collider_id < 0 || w.collider_id >= num_rbd_bodies) {
      continue;
    }
    BodyRead &b = bodies[w.collider_id];
    if (b.body_type != 2) {
      continue;
    }
    const float3 wf(std::isfinite(w.force.x) ? w.force.x : 0.0f,
                    std::isfinite(w.force.y) ? w.force.y : 0.0f,
                    std::isfinite(w.force.z) ? w.force.z : 0.0f);
    const float3 wt(std::isfinite(w.torque.x) ? w.torque.x : 0.0f,
                    std::isfinite(w.torque.y) ? w.torque.y : 0.0f,
                    std::isfinite(w.torque.z) ? w.torque.z : 0.0f);
    if (math::length_squared(wf) > 1.0e-8f) {
      b.force += wf;
    }
    if (math::length_squared(wt) > 1.0e-8f) {
      b.torque += wt;
    }
  }

  Vector<JointRead> joints;
  if (const PointCloud *cpoints = constraints_set.get_pointcloud()) {
    if (cpoints->totpoint > 0) {
      read_joints(*cpoints, constraints_set, joints);
      resolve_joint_names(bodies, joints);
    }
  }

  /* Pack mesh data so pointers stay valid across JOLT_step. */
  Vector<Vector<float>> packed_xyz(bodies.size());
  Vector<Vector<int>> packed_idx(bodies.size());
  Vector<Vector<int>> packed_islands(bodies.size());
  Vector<Vector<float>> packed_height(bodies.size());
  Vector<std::string> packed_names(bodies.size());
  Array<JoltBodyDesc> descs(bodies.size());
  Array<JoltBodyState> states(bodies.size());
  int kin_slot = 0;

  for (const int i : bodies.index_range()) {
    const BodyRead &b = bodies[i];
    JoltBodyDesc &d = descs[i];
    memset(&d, 0, sizeof(d));
    d.position = {b.position.x, b.position.y, b.position.z};
    d.rotation = {b.rotation.w, b.rotation.x, b.rotation.y, b.rotation.z};
    d.linear_velocity = {b.velocity.x, b.velocity.y, b.velocity.z};
    d.angular_velocity = {b.angular_velocity.x, b.angular_velocity.y, b.angular_velocity.z};
    d.force = {b.force.x, b.force.y, b.force.z};
    d.torque = {b.torque.x, b.torque.y, b.torque.z};
    d.acceleration = {b.accel.x, b.accel.y, b.accel.z};
    d.shape_size = {b.shape_size.x, b.shape_size.y, b.shape_size.z};
    d.density = b.density;
    d.friction = b.friction;
    d.restitution = b.restitution;
    d.linear_damping = b.linear_damping;
    d.angular_damping = b.angular_damping;
    d.convex_radius = b.convex_radius;
    d.radius_top = b.radius_top;
    d.motion_type = b.body_type;
    d.shape_type = b.shape_type;
    d.allowed_dofs = b.allowed_dofs;
    d.sensor = b.sensor ? 1 : 0;
    d.ccd = (b.ccd || ccd) ? 1 : 0;
    d.graph_driven = b.graph_driven ? 1 : 0;
    d.mass = b.mass;
    d.inertia = {b.inertia.x, b.inertia.y, b.inertia.z};
    d.prev_position = {b.prev_position.x, b.prev_position.y, b.prev_position.z};
    d.prev_rotation = {b.prev_rotation.w, b.prev_rotation.x, b.prev_rotation.y, b.prev_rotation.z};
    d.has_prev = b.has_prev ? 1 : 0;
    if (!b.name.empty()) {
      packed_names[i] = b.name;
    }
    else if (b.body_type == 1) {
      /* Stable across re-join: do not bake AABB size (a spinning plane's AABB
       * changes every frame and would destroy+create the kinematic body). */
      packed_names[i] = fmt::format("kin#{}", kin_slot++);
    }
    else {
      packed_names[i] = fmt::format("idx:{}", i);
    }
    d.name = packed_names[i].c_str();

    if (!b.local_mesh_verts.is_empty()) {
      packed_xyz[i].resize(size_t(b.local_mesh_verts.size()) * 3);
      for (const int k : b.local_mesh_verts.index_range()) {
        packed_xyz[i][size_t(k) * 3 + 0] = b.local_mesh_verts[k].x;
        packed_xyz[i][size_t(k) * 3 + 1] = b.local_mesh_verts[k].y;
        packed_xyz[i][size_t(k) * 3 + 2] = b.local_mesh_verts[k].z;
      }
      d.verts_xyz = packed_xyz[i].data();
      d.nverts = b.local_mesh_verts.size();
    }
    if (!b.mesh_tri_indices.is_empty()) {
      packed_idx[i] = Vector<int>(b.mesh_tri_indices.as_span());
      d.tri_indices = packed_idx[i].data();
      d.nindices = packed_idx[i].size();
    }
    if (!b.island_verts.is_empty() && b.shape_type == int(ShapeType::Compound)) {
      packed_xyz[i].clear();
      packed_islands[i].clear();
      const float3 rest_c = b.has_compound_rest ? b.compound_rest_center : b.position;
      for (const Vector<float3> &island : b.island_verts) {
        packed_islands[i].append(island.size());
        for (const float3 &p : island) {
          /* Island verts are baked in rest world-space; hulls must be body-local. */
          packed_xyz[i].append(p.x - rest_c.x);
          packed_xyz[i].append(p.y - rest_c.y);
          packed_xyz[i].append(p.z - rest_c.z);
        }
      }
      d.verts_xyz = packed_xyz[i].data();
      d.nverts = packed_xyz[i].size() / 3;
      d.island_counts = packed_islands[i].data();
      d.nislands = packed_islands[i].size();
    }
    if (b.shape_type == int(ShapeType::HeightField) && b.local_mesh_verts.size() >= 4) {
      const int side = int(std::floor(std::sqrt(double(b.local_mesh_verts.size()))));
      if (side >= 2) {
        packed_height[i].resize(size_t(side) * size_t(side));
        float minx = 1e30f, maxx = -1e30f, miny = 1e30f, maxy = -1e30f;
        for (const float3 &p : b.local_mesh_verts) {
          minx = std::min(minx, p.x);
          maxx = std::max(maxx, p.x);
          miny = std::min(miny, p.y);
          maxy = std::max(maxy, p.y);
        }
        for (float &s : packed_height[i]) {
          s = 0.0f;
        }
        const float dx = std::max(maxx - minx, 1e-4f);
        const float dy = std::max(maxy - miny, 1e-4f);
        for (const float3 &p : b.local_mesh_verts) {
          const int ix = std::clamp(int((p.x - minx) / dx * float(side - 1) + 0.5f), 0, side - 1);
          const int iy = std::clamp(int((p.y - miny) / dy * float(side - 1) + 0.5f), 0, side - 1);
          packed_height[i][size_t(iy) * size_t(side) + size_t(ix)] = p.z;
        }
        d.height_samples = packed_height[i].data();
        d.height_size = side;
        d.height_cell = dx / float(std::max(side - 1, 1));
      }
    }
  }

  {
    Set<std::string> used;
    for (const int i : bodies.index_range()) {
      std::string n = packed_names[i];
      if (used.contains(n)) {
        n = (bodies[i].body_type == 1) ? (n + ":kin") : fmt::format("{}#{}", n, i);
        while (used.contains(n)) {
          n += "_";
        }
      }
      used.add(n);
      packed_names[i] = std::move(n);
      descs[i].name = packed_names[i].c_str();
    }
  }

  Vector<Vector<float>> packed_path(joints.size());
  Array<JoltConstraintDesc> cdescs(joints.size());
  for (const int i : joints.index_range()) {
    const JointRead &j = joints[i];
    JoltConstraintDesc &d = cdescs[i];
    memset(&d, 0, sizeof(d));
    d.type = j.joint_type;
    d.body_a = j.body_a;
    d.body_b = j.body_b;
    d.anchor = {j.anchor.x, j.anchor.y, j.anchor.z};
    d.axis = {j.axis.x, j.axis.y, j.axis.z};
    d.axis2 = {j.axis2.x, j.axis2.y, j.axis2.z};
    d.anchor2 = {j.anchor2.x, j.anchor2.y, j.anchor2.z};
    d.pulley1 = {j.pulley1.x, j.pulley1.y, j.pulley1.z};
    d.pulley2 = {j.pulley2.x, j.pulley2.y, j.pulley2.z};
    d.has_pulley_points = j.has_pulley_points ? 1 : 0;
    d.min_limit = j.min_limit;
    d.max_limit = j.max_limit;
    d.min_limit2 = j.min_limit2;
    d.max_limit2 = j.max_limit2;
    d.ratio = j.ratio;
    d.frequency = j.frequency;
    d.damping = j.damping;
    d.motor_state = j.motor_state;
    d.motor_target = j.motor_target;
    d.motor_force = j.motor_force;
    d.wheel_radius = j.wheel_radius;
    d.wheel_width = j.wheel_width;
    d.suspension_min = j.suspension_min;
    d.suspension_max = j.suspension_max;
    d.max_steer = j.max_steer;
    d.num_wheels = j.num_wheels;
    if (!j.path.is_empty()) {
      packed_path[i].resize(size_t(j.path.size()) * 3);
      for (const int k : j.path.index_range()) {
        packed_path[i][size_t(k) * 3 + 0] = j.path[k].x;
        packed_path[i][size_t(k) * 3 + 1] = j.path[k].y;
        packed_path[i][size_t(k) * 3 + 2] = j.path[k].z;
      }
      d.path_xyz = packed_path[i].data();
      d.npath = j.path.size();
    }
  }

  JoltStepSettings settings{};
  settings.gravity = {gravity.x, gravity.y, gravity.z};
  settings.dt = dt;
  settings.collision_steps = substeps;
  settings.velocity_steps = vel_steps;
  settings.position_steps = pos_steps;
  settings.ccd = ccd ? 1 : 0;
  settings.topology_hash = hash_topology(bodies, joints);
  settings.cache_key = cache_ns.c_str();
  settings.state_from_input = (in_zone || has_world_in) ? 1 : 0;
  settings.step_index = has_world_in ? rbd_state.step_index : -1;
  settings.force_reset = reset_btn ? 1 : 0;
  settings.allow_sleeping = allow_sleeping ? 1 : 0;
  settings.sleep_threshold = sleep_threshold;
  settings.time_before_sleep = 0.35f;
  settings.penetration_slop = penetration_slop;
  settings.scene_time = 0.0f;
  if (const Depsgraph *depsgraph = params.depsgraph()) {
    settings.scene_time = float(DEG_get_ctime(depsgraph));
  }

  JoltStepStats step_stats{};
  char err[256] = {};
  std::lock_guard<std::mutex> solver_lock(deformable_solver::jolt_engine_mutex());
  const int ok = JOLT_step(&settings,
                           bodies.size(),
                           descs.data(),
                           states.data(),
                           joints.size(),
                           joints.is_empty() ? nullptr : cdescs.data(),
                           &step_stats,
                           err,
                           int(sizeof(err)));
  if (!ok) {
    params.error_message_add(NodeWarningType::Error, err[0] ? err : "Jolt step failed");
    return finish_result();
  }

  Array<float3> new_positions(bodies.size());
  Array<math::Quaternion> new_rots(bodies.size());
  Array<float3> new_vel(bodies.size());
  Array<float3> new_ang(bodies.size());
  for (const int i : bodies.index_range()) {
    const BodyRead &src = bodies[i];
    /* The step that puts a body to sleep can still change its pose. Feeding the older
     * input back next frame looks like a graph edit and wakes the entire island. */
    if (body_pose_from_graph(src)) {
      new_positions[i] = src.position;
      new_rots[i] = src.rotation;
    }
    else {
      new_positions[i] = float3(
          states[i].position.x, states[i].position.y, states[i].position.z);
      new_rots[i] = math::Quaternion(states[i].rotation.w,
                                     states[i].rotation.x,
                                     states[i].rotation.y,
                                     states[i].rotation.z);
    }
    new_vel[i] = float3(
        states[i].linear_velocity.x, states[i].linear_velocity.y, states[i].linear_velocity.z);
    new_ang[i] = float3(states[i].angular_velocity.x,
                        states[i].angular_velocity.y,
                        states[i].angular_velocity.z);
  }

  Array<float> new_mass(bodies.size(), 0.0f);
  Array<float3> new_inertia(bodies.size(), float3(0.0f));
  Array<float3> new_accel(bodies.size(), float3(0.0f));
  Array<float3> new_ang_accel(bodies.size(), float3(0.0f));
  Array<float3> new_prev_pos(bodies.size(), float3(0.0f));
  Array<math::Quaternion> new_prev_rot(bodies.size(), math::Quaternion::identity());
  Array<bool> new_has_prev(bodies.size(), true);
  for (const int i : bodies.index_range()) {
    new_mass[i] = states[i].mass > 1.0e-8f ? states[i].mass : bodies[i].mass;
    const float3 si(states[i].inertia.x, states[i].inertia.y, states[i].inertia.z);
    new_inertia[i] = math::length_squared(si) > 1.0e-16f ? si : bodies[i].inertia;
    new_accel[i] = float3(states[i].linear_acceleration.x,
                          states[i].linear_acceleration.y,
                          states[i].linear_acceleration.z);
    new_ang_accel[i] = float3(states[i].angular_acceleration.x,
                              states[i].angular_acceleration.y,
                              states[i].angular_acceleration.z);
    new_prev_pos[i] = bodies[i].position;
    new_prev_rot[i] = bodies[i].rotation;
  }

  if (!instance_bodies.is_empty()) {
    if (bke::Instances *instances = geometry_set.get_instances_for_write()) {
      write_instance_results(*instances,
                             bodies.as_span().slice(instance_bodies),
                             new_positions.as_span().slice(instance_bodies),
                             new_rots.as_span().slice(instance_bodies),
                             new_vel.as_span().slice(instance_bodies),
                             new_ang.as_span().slice(instance_bodies),
                             new_accel.as_span().slice(instance_bodies),
                             new_ang_accel.as_span().slice(instance_bodies),
                             new_mass.as_span().slice(instance_bodies),
                             new_inertia.as_span().slice(instance_bodies));
    }
  }
  if (!point_bodies.is_empty()) {
    if (PointCloud *points = geometry_set.get_pointcloud_for_write()) {
      const Span<BodyRead> pt_bodies = bodies.as_span().slice(point_bodies);
      const Span<float3> pt_pos = new_positions.as_span().slice(point_bodies);
      const Span<math::Quaternion> pt_rot = new_rots.as_span().slice(point_bodies);
      const Span<float3> pt_vel = new_vel.as_span().slice(point_bodies);
      const Span<float3> pt_ang = new_ang.as_span().slice(point_bodies);
      const Span<float3> pt_acc = new_accel.as_span().slice(point_bodies);
      const Span<float3> pt_ang_acc = new_ang_accel.as_span().slice(point_bodies);
      const Span<float> pt_mass = new_mass.as_span().slice(point_bodies);
      const Span<float3> pt_inertia = new_inertia.as_span().slice(point_bodies);
      const Span<float3> pt_prev_pos = new_prev_pos.as_span().slice(point_bodies);
      const Span<math::Quaternion> pt_prev_rot = new_prev_rot.as_span().slice(point_bodies);
      const Span<bool> pt_has_prev = new_has_prev.as_span().slice(point_bodies);
      const int n = std::min(points->totpoint, int(pt_pos.size()));
      MutableSpan<float3> pos = points->positions_for_write();
      for (int i = 0; i < n; i++) {
        if (!body_pose_from_graph(pt_bodies[i])) {
          pos[i] = pt_pos[i];
        }
      }
      deformable_solver::write_float3(
          points->attributes_for_write(), attr::velocity, bke::AttrDomain::Point, pt_vel);
      deformable_solver::write_float3(
          points->attributes_for_write(), attr::angular_velocity, bke::AttrDomain::Point, pt_ang);
      deformable_solver::write_float3(
          points->attributes_for_write(), attr::acceleration, bke::AttrDomain::Point, pt_acc);
      deformable_solver::write_float3(points->attributes_for_write(),
                                      attr::angular_acceleration,
                                      bke::AttrDomain::Point,
                                      pt_ang_acc);
      deformable_solver::write_float(
          points->attributes_for_write(), attr::mass, bke::AttrDomain::Point, pt_mass);
      deformable_solver::write_float3(
          points->attributes_for_write(), attr::inertia, bke::AttrDomain::Point, pt_inertia);
      deformable_solver::write_float3(points->attributes_for_write(),
                                      attr::prev_position,
                                      bke::AttrDomain::Point,
                                      pt_prev_pos);
      {
        bke::MutableAttributeAccessor attributes = points->attributes_for_write();
        bke::SpanAttributeWriter<math::Quaternion> rot_w =
            attributes.lookup_or_add_for_write_span<math::Quaternion>(attr::rotation,
                                                                      bke::AttrDomain::Point);
        if (rot_w) {
          for (int i = 0; i < n; i++) {
            if (!body_pose_from_graph(pt_bodies[i])) {
              rot_w.span[i] = pt_rot[i];
            }
          }
          rot_w.finish();
        }
        bke::SpanAttributeWriter<math::Quaternion> prev_rot_w =
            attributes.lookup_or_add_for_write_only_span<math::Quaternion>(attr::prev_rotation,
                                                                          bke::AttrDomain::Point);
        if (prev_rot_w) {
          const int nwrite = std::min(int(prev_rot_w.span.size()), int(pt_prev_rot.size()));
          for (int i = 0; i < nwrite; i++) {
            prev_rot_w.span[i] = pt_prev_rot[i];
          }
          prev_rot_w.finish();
        }
        bke::SpanAttributeWriter<bool> has_prev_w = attributes.lookup_or_add_for_write_only_span<bool>(
            attr::has_prev, bke::AttrDomain::Point);
        if (has_prev_w) {
          const int nwrite = std::min(int(has_prev_w.span.size()), int(pt_has_prev.size()));
          for (int i = 0; i < nwrite; i++) {
            has_prev_w.span[i] = pt_has_prev[i];
          }
          has_prev_w.finish();
        }
      }
    }
  }
  if (bare_mesh_body >= 0 && bare_mesh_body < bodies.size() &&
      !body_pose_from_graph(bodies[bare_mesh_body]))
  {
    if (Mesh *mesh = geometry_set.get_mesh_for_write()) {
      const float3 delta = new_positions[bare_mesh_body] - bodies[bare_mesh_body].position;
      MutableSpan<float3> verts = mesh->vert_positions_for_write();
      for (float3 &v : verts) {
        v += delta;
      }
      mesh->tag_positions_changed();
    }
  }

  /* Populate masses, velocities, and optional per-body realized collider proxies. */
  result.body_masses.resize(num_rbd_bodies);
  result.body_vels.resize(num_rbd_bodies);
  for (const int bi : IndexRange(num_rbd_bodies)) {
    float mass_val = 0.0f;
    if (bodies[bi].body_type == 2) {
      mass_val = new_mass[bi];
      if (mass_val <= 1.0e-6f) {
        mass_val = math::max(bodies[bi].density * 8.0f * bodies[bi].shape_size.x *
                                 bodies[bi].shape_size.y * bodies[bi].shape_size.z,
                             1.0e-3f);
      }
    }
    result.body_masses[bi] = mass_val;
    result.body_vels[bi] = geometry::coupling::CouplingVec3{
        new_vel[bi].x, new_vel[bi].y, new_vel[bi].z};
  }
  if (opts.extract_collider_proxies) {
    const bke::Instances *instances = geometry_set.get_instances();
    Vector<bke::GeometrySet> cached_ref_geos;
    Span<int> handles;
    Span<float4x4> curr_inst_transforms;
    if (instances) {
      const Span<bke::InstanceReference> refs = instances->references();
      cached_ref_geos.resize(refs.size());
      for (const int r : refs.index_range()) {
        cached_ref_geos[r] = box_engine::collision_geometry_from_reference(refs[r]);
      }
      handles = instances->reference_handles();
      curr_inst_transforms = instances->transforms();
    }

    result.body_proxies.reserve(num_rbd_bodies);
    for (const int bi : IndexRange(num_rbd_bodies)) {
      const BodyRead &b = bodies[bi];
      SharedColliderProxy proxy;
      proxy.key = !b.name.empty() ? b.name : fmt::format("rbd_body_{}", bi);
      proxy.rbd_body_id = bi;
      proxy.mass = result.body_masses[bi];
      proxy.com = new_positions[bi];
      proxy.lin_vel = new_vel[bi];
      proxy.ang_vel = new_ang[bi];
      proxy.half_extents = b.shape_size;

      if (instances && !b.slave_instances.is_empty()) {
        Vector<bke::GeometrySet> prev_parts;
        Vector<bke::GeometrySet> curr_parts;
        bool same_tf = true;
        for (const int ii : b.slave_instances) {
          if (ii < 0 || ii >= handles.size()) {
            continue;
          }
          const int h_ref = handles[ii];
          if (h_ref < 0 || h_ref >= cached_ref_geos.size()) {
            continue;
          }
          const Mesh *base_mesh = cached_ref_geos[h_ref].get_mesh();
          if (!base_mesh) {
            continue;
          }
          const float4x4 &prev_m = (ii < prev_inst_transforms.size()) ? prev_inst_transforms[ii] :
                                                                        curr_inst_transforms[ii];
          const float4x4 &curr_m = curr_inst_transforms[ii];
          if (!rbd_world::matrices_nearly_equal(prev_m, curr_m)) {
            same_tf = false;
          }
          prev_parts.append(rbd_world::make_transformed_mesh_geo(*base_mesh, prev_m));
          curr_parts.append(rbd_world::make_transformed_mesh_geo(*base_mesh, curr_m));
        }
        if (!curr_parts.is_empty()) {
          proxy.curr_geo = (curr_parts.size() == 1) ? curr_parts[0] :
                                                      geometry::join_geometries(curr_parts, {});
          proxy.prev_geo = same_tf ? proxy.curr_geo :
                                     ((prev_parts.size() == 1) ?
                                          prev_parts[0] :
                                          geometry::join_geometries(prev_parts, {}));
        }
      }
      else if (instances && b.source_instance >= 0 && b.source_instance < handles.size()) {
        const int ii = b.source_instance;
        const int h_ref = handles[ii];
        if (h_ref >= 0 && h_ref < cached_ref_geos.size()) {
          if (const Mesh *base_mesh = cached_ref_geos[h_ref].get_mesh()) {
            const float4x4 &prev_m = (ii < prev_inst_transforms.size()) ? prev_inst_transforms[ii] :
                                                                          curr_inst_transforms[ii];
            const float4x4 &curr_m = curr_inst_transforms[ii];
            proxy.curr_geo = rbd_world::make_transformed_mesh_geo(*base_mesh, curr_m);
            proxy.prev_geo = rbd_world::matrices_nearly_equal(prev_m, curr_m) ?
                                 proxy.curr_geo :
                                 rbd_world::make_transformed_mesh_geo(*base_mesh, prev_m);
          }
        }
      }
      else if (point_bodies.contains(bi)) {
        const bool same_pose =
            math::length_squared(new_positions[bi] - b.position) < 1.0e-12f &&
            (1.0f - std::fabs(math::dot(new_rots[bi], b.rotation))) < 1.0e-7f;
        proxy.curr_geo = rbd_world::make_primitive_proxy_mesh_geo(
            b.shape_type, b.shape_size, new_positions[bi], new_rots[bi]);
        proxy.prev_geo = same_pose ? proxy.curr_geo :
                                     rbd_world::make_primitive_proxy_mesh_geo(
                                         b.shape_type, b.shape_size, b.position, b.rotation);
      }
      else if (const Mesh *curr_mesh = geometry_set.get_mesh()) {
        proxy.curr_geo = bke::GeometrySet::from_mesh(BKE_mesh_copy_for_eval(*curr_mesh));
        proxy.prev_geo = prev_bare_mesh_geo.is_empty() ? proxy.curr_geo : prev_bare_mesh_geo;
      }

      if (!proxy.curr_geo.is_empty()) {
        result.body_proxies.append(std::move(proxy));
      }
    }
  }

  if (dt > 0.0f) {
    if (reset_btn) {
      rbd_state.step_index = 1;
      rbd_state.sim_time = dt;
      rbd_state.total_substeps = step_stats.substeps_run;
    }
    else {
      rbd_state.step_index += 1;
      rbd_state.sim_time += dt;
      rbd_state.total_substeps += step_stats.substeps_run;
    }
  }
  else if (reset_btn) {
    rbd_state.step_index = 0;
    rbd_state.sim_time = 0.0f;
    rbd_state.total_substeps = 0;
  }
  rbd_state.last_scene_time = settings.scene_time;
  rbd_state.active_bodies = step_stats.active_bodies;
  rbd_state.sleeping_bodies = step_stats.sleeping_bodies;

  /* Execute Post-Solve Geometry Physics Custom Effectors after writing solved state. */
  multi_physics_world::evaluate_physics_custom_effectors(params,
                                                         ueff.custom_effectors.as_span(),
                                                         1,
                                                         geometry_set,
                                                         &constraints_set,
                                                         rbd_state.sim_time,
                                                         dt);

  return finish_result();
#endif
}

static void node_geo_exec(GeoNodeExecParams params)
{
  BundlePtr world_in = params.extract_input<BundlePtr>("World"_ustr);
  List<BundlePtr> eff_list = params.extract_input<List<BundlePtr>>("Effectors"_ustr);
  Vector<BundlePtr> effector_bundles;
  if (!eff_list.is_empty()) {
    for (const BundlePtr &eb : eff_list.ensure_span_for_write()) {
      if (eb) {
        effector_bundles.append(eb);
      }
    }
  }
  const float time_scale = std::max(params.extract_input<float>("Time Scale"_ustr), 0.0f);
  rbd_world::RbdDomainStepOptions opts;
  opts.engine = params.extract_input<MenuValue>("Engine"_ustr).value;
  opts.gravity = float3(0.0f);
  opts.dt = std::max(params.extract_input<float>("Delta Time"_ustr), 0.0f) * time_scale;
  opts.substeps = std::max(params.extract_input<int>("Substeps"_ustr), 1);
  opts.ccd = params.extract_input<bool>("CCD"_ustr);
  opts.allow_sleeping = params.extract_input<bool>("Allow Sleeping"_ustr);
  opts.sleep_threshold = params.extract_input<float>("Sleep Threshold"_ustr);
  opts.reset = false;
  opts.extract_collider_proxies = false;

  if (opts.engine == int(RbdEngineKind::Box3D) || opts.engine == int(RbdEngineKind::Box2D)) {
    opts.contact_hertz = params.extract_input<float>("Contact Hertz"_ustr);
    opts.contact_damping = params.extract_input<float>("Contact Damping"_ustr);
  }
  else {
    opts.velocity_steps = std::max(params.extract_input<int>("Velocity Steps"_ustr), 2);
    opts.position_steps = std::max(params.extract_input<int>("Position Steps"_ustr), 1);
    opts.penetration_slop = params.extract_input<float>("Penetration Slop"_ustr);
  }

  if (multi_physics_world::is_world_output_deferred_to_multi_solver(params.node())) {
    if (world_in &&
        (world_in->type() == std::optional<StringRef>(multi_physics_world::world_bundle_type_name) ||
         multi_physics_world::has_canonical_multi_world_keys(*world_in)))
    {
      if (const std::optional<BundlePtr> sub = world_in->lookup_path<BundlePtr>(
              multi_physics_world::key_rbd))
      {
        world_in = *sub;
      }
      else {
        world_in = {};
      }
    }
    if (params.output_is_required("World"_ustr)) {
      BundlePtr deferred = multi_physics_world::make_deferred_rbd_world(world_in, opts);
      if (!effector_bundles.is_empty()) {
        BundlePtr editable = deferred ? deferred->copy() : Bundle::create();
        for (const int ei : effector_bundles.index_range()) {
          if (effector_bundles[ei]) {
            multi_physics_world::bundle_set_nested(
                editable.ensure_mutable_inplace(),
                fmt::format("__deferred_effector_{}", ei),
                effector_bundles[ei]);
          }
        }
        deferred = std::move(editable);
      }
      params.set_output("World"_ustr, std::move(deferred));
    }
    return;
  }

  rbd_world::RbdDomainStepResult res = step_jolt_domain_impl(
      params, std::move(world_in), effector_bundles.as_span(), opts, {}, {});
  if (params.output_is_required("World"_ustr)) {
    params.set_output("World"_ustr, std::move(res.world_out));
  }
}

static void register_jolt_solver()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeJoltSolver"_ustr, GEO_NODE_JOLT_SOLVER);
  ntype.ui_name = "RBD Solver";
  ntype.ui_description =
      "Unified rigid body solver supporting Jolt (3D), Box3D (3D), and Box2D (2D XY) with "
      "World force bundles, constraints, and sleeping";
  ntype.enum_name_legacy = "JOLT_SOLVER";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_jolt_solver)

}  // namespace blender::nodes::node_geo_jolt_solver_cc

namespace blender::nodes::rbd_world {

RbdDomainStepResult step_rbd_domain(
    GeoNodeExecParams &params,
    BundlePtr world_in,
    const RbdDomainStepOptions &opts,
    const Span<geometry::coupling::CouplingBodyWrench> external_wrenches,
    const Span<SharedColliderProxy> extra_colliders)
{
  return node_geo_jolt_solver_cc::step_jolt_domain_impl(
      params, std::move(world_in), Span<BundlePtr>{}, opts, external_wrenches, extra_colliders);
}

}  // namespace blender::nodes::rbd_world
