/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Geometry Nodes: Box Engine Solver — Box2D / Box3D black-box rigid body step.
 *
 * Bodies: Instances (preferred), Points, or Mesh.
 * Shape types: Sphere, Box, Capsule, ConvexHull, BoundingBox, TriangleMesh, Compound.
 * Density: only for Dynamic mass; Static ignores it. Internal density fallback = 1.
 * Constraints: optional Point Cloud from Set Constraint.
 *   Distance / Weld / Prismatic: two named bodies (body_a, body_b).
 *   Revolute: body_a + point position = world hinge. Always pinned to the world.
 * Compound: one convex hull per mesh island (never the overall AABB).
 * TriangleMesh (Box3D Static): real non-convex mesh contacts vs convex shapes.
 * TriangleMesh (Box2D): one convex polygon per triangle.
 * TriangleMesh (dynamic Box3D): per-island convex hulls. Mesh data kept until after world destroy.
 * The physics world is kept across frames (contact warm-start). Static / Kinematic
 * rigid bodies on Geometry are the obstacles (no separate Colliders socket).
 * Changing static count does not reset stacked dynamics. Moving obstacles: Kinematic.
 * Box2D is locked to the XY plane: 2D (x,y) = world (x,y); rotation about Z.
 * Gravity strictly uses (gx, gy) on XY (Z is out-of-plane and ignored).
 */

#include "BKE_attribute.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_instances.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_convexhull_2d.hh"
#include "BLI_math_matrix.hh"
#include "BLI_vector.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_rotation.hh"
#include "BLI_math_vector.hh"

#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_pointcloud_types.h"

#include "BLI_map.hh"
#include "BLI_set.hh"
#include "BLI_string_ref.hh"

#include "box_engine_shared.hh"
#include "deformable_solver_shared.hh"
#include "node_geo_rbd_world.hh"
#include "node_geometry_util.hh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fmt/format.h>
#include <limits>
#include <mutex>
#include <string>

#if defined(WITH_BOX2D)
#  include "box2d/box2d.h"
#endif
#if defined(WITH_BOX3D)
#  include "box3d/box3d.h"
#endif

namespace blender::nodes::node_geo_box_engine_solver_cc {

enum class EngineKind { Box2D = 0, Box3D = 1 };
enum class PlaneAxis { XY = 0, XZ = 1 };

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
enum class JointType { Distance = 0, Revolute = 1, Weld = 2, Prismatic = 3 };

static const EnumPropertyItem engine_items[] = {
    {int(EngineKind::Box2D), "BOX2D", 0, N_("Box2D"), N_("2D rigid body engine")},
    {int(EngineKind::Box3D), "BOX3D", 0, N_("Box3D"), N_("3D rigid body engine")},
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
constexpr StringRefNull linear_damping = "linear_damping";
constexpr StringRefNull angular_damping = "angular_damping";
constexpr StringRefNull ccd = "ccd";
constexpr StringRefNull prev_position = "prev_position";
constexpr StringRefNull prev_rotation = "prev_rotation";
constexpr StringRefNull has_prev = "has_prev";
constexpr StringRefNull radius = "radius";
constexpr StringRefNull radius_top = "radius_top";
constexpr StringRefNull body_a = "body_a";
constexpr StringRefNull body_b = "body_b";
constexpr StringRefNull body_name = "body_name";
constexpr StringRefNull motor_state = "motor_state";
constexpr StringRefNull motor_target = "motor_target";
constexpr StringRefNull motor_force = "motor_force";
constexpr StringRefNull joint_type = "joint_type";
constexpr StringRefNull axis = "axis";
constexpr StringRefNull anchor2 = "anchor2";
constexpr StringRefNull min_limit = "min_limit";
constexpr StringRefNull max_limit = "max_limit";
constexpr StringRefNull frequency = "frequency";
constexpr StringRefNull damping = "damping";
constexpr StringRefNull length = "length";
}  // namespace attr

static std::string mstring_to_std(const MStringProperty &p)
{
  const int n = std::clamp(int(p.s_len), 0, 127);
  if (n <= 0) {
    return {};
  }
  return std::string(p.s, p.s + n);
}

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();

  b.add_output<decl::Bundle>("World"_ustr)
      .bundle_type(rbd_bundles::rbd_world_bundle_type())
      .description("Updated RBD World State Bundle for next Simulation Zone step");
  b.add_output<decl::Geometry>("Geometry"_ustr)
      .description("Simulated bodies with updated transforms and velocity attributes");

  b.add_input<decl::Bundle>("World"_ustr)
      .bundle_type(rbd_bundles::rbd_world_bundle_type())
      .description("Combined RBD World State Bundle (bodies, constraints, solver state)");

  b.add_input<decl::Menu>("Engine"_ustr)
      .static_items(engine_items)
      .default_value(EngineKind::Box2D)
      .optional_label()
      .description("Box2D (XY) or Box3D solver");

  b.add_input<decl::Vector>("Gravity"_ustr)
      .default_value(float3(0.0f, 0.0f, -9.81f))
      .subtype(PROP_ACCELERATION)
      .description("World gravity vector. Box2D (2D XY) uses (X, Y) and ignores Z");

  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .subtype(PROP_TIME_ABSOLUTE)
      .description("Use Scene Time delta inside a Simulation Zone");

  b.add_input<decl::Int>("Substeps"_ustr)
      .default_value(8)
      .min(1)
      .max(24)
      .description(
          "Box2D/Box3D TGS solver substeps per 60 Hz step (default 8; higher = stiffer deep stacks)");

  {
    auto &panel = b.add_panel("Solver"_ustr)
                      .default_closed(true)
                      .description(
                          "Contact stiffness, sleeping, continuous collision, and reset controls");
    panel.add_input<decl::Float>("Contact Hertz"_ustr)
        .default_value(60.0f)
        .min(5.0f)
        .max(120.0f)
        .description("Box2D/Box3D soft contact stiffness in Hz (60 = crisp heavy stacks)");
    panel.add_input<decl::Float>("Contact Damping"_ustr)
        .default_value(1.0f)
        .min(0.1f)
        .max(10.0f)
        .description("Contact damping ratio (1.0 = critically damped, no micro-bounce)");
    panel.add_input<decl::Bool>("CCD"_ustr)
        .default_value(false)
        .description("Enable bullet continuous collision on all dynamic bodies (off by default)");
    panel.add_input<decl::Bool>("Allow Sleeping"_ustr)
        .default_value(true)
        .description("Put resting bodies to sleep to eliminate micro-drift");
    panel.add_input<decl::Float>("Sleep Threshold"_ustr)
        .default_value(0.05f)
        .min(0.001f)
        .max(1.0f)
        .description("Linear speed (m/s) below which a resting body can sleep");
    panel.add_input<decl::Bool>("Reset"_ustr)
        .default_value(false)
        .description("Force a clean rebuild of the Box2D/Box3D world from current inputs");
  }
}

struct BoxStepParams {
  int step_index = -1;
  bool force_reset = false;
  bool allow_sleeping = true;
  float sleep_threshold = 0.05f;
  float contact_hertz = 30.0f;
  float contact_damping = 1.0f;
  bool global_ccd = false;
};

struct BoxStepStats {
  int active_bodies = 0;
  int sleeping_bodies = 0;
  int substeps_run = 0;
};

struct BodyRead {
  float3 position = float3(0.0f);
  float3 velocity = float3(0.0f);
  float3 force = float3(0.0f);
  float3 torque = float3(0.0f);
  float3 shape_size = float3(0.25f);
  float density = 1000.0f;
  float friction = 0.5f;
  float restitution = 0.0f;
  float linear_damping = 0.02f;
  float angular_damping = 0.05f;
  float radius_top = 0.0f;
  bool ccd = false;
  float angle = 0.0f;
  math::Quaternion rotation = math::Quaternion::identity();
  float3 prev_position = float3(0.0f);
  math::Quaternion prev_rotation = math::Quaternion::identity();
  bool has_prev = false;
  bool has_compound_rest = false;
  float3 angular_velocity = float3(0.0f);
  int body_type = 2;
  int shape_type = int(ShapeType::BoundingBox);
  /** Local-space mesh verts for ConvexHull / TriangleMesh / offset bounds (empty if unused). */
  Vector<float3> local_mesh_verts;
  /** Triangle mesh (local) for TriangleMesh shape: 3 indices per triangle. */
  Vector<int> mesh_tri_indices;
  /** Per-island vertex lists for Compound (full local positions per island). */
  Vector<Vector<float3>> island_verts;
  /** Compound (and optional multi-instance) write-back: body_tf * local = instance_tf. */
  Vector<int> slave_instances;
  Vector<float4x4> slave_local_tf;
  Vector<float4x4> slave_compound_rest;
  /** Regular 1:1 body → instance (Compound uses slaves instead). */
  int source_instance = -1;
  float3 instance_scale = float3(1.0f);
  /** Instance/point body_name used by Set Constraint. */
  std::string name;
  /** Write solver pose back onto Geometry (false for Colliders / leftover mesh). */
  bool write_back = true;
  /** Pose comes from the node graph (static/kinematic); dynamics are owned by the world. */
  bool graph_driven = false;
};

struct JointDrive {
  int mode = 0;
  float target = 0.0f;
  float force = 0.0f;

  bool operator==(const JointDrive &other) const
  {
    return mode == other.mode && target == other.target && force == other.force;
  }
};

struct JointRead {
  JointDrive drive;
  int body_a = 0;
  int body_b = -1;
  std::string name_a;
  std::string name_b;
  int joint_type = int(JointType::Revolute);
  float3 anchor = float3(0.0f);
  float3 anchor2 = float3(0.0f);
  float3 axis = float3(0.0f, 0.0f, 1.0f);
  float min_limit = 0.0f;
  float max_limit = 0.0f;
  float frequency = 0.0f;
  float damping = 0.0f;
  float length = 0.0f;

  float motor_speed(const float position, const float dt) const
  {
    float speed = drive.target;
    if (drive.mode == 2) {
      /* Native Box motors limit force on a velocity row. Use implicit feedback
       * at the 2 Hz default of the RBD position motor. */
      constexpr float rate = 2.0f * 6.28318530718f;
      float error = drive.target - position;
      if (joint_type == int(JointType::Revolute) && max_limit <= min_limit) {
        error = std::remainder(error, 6.28318530718f);
      }
      speed = error * rate / (1.0f + rate * dt);
    }
    /* Avoid opposing motor and stop impulses. External forces and momentum
     * still go through the joint solver, including the actual limit rows. */
    if (max_limit > min_limit && dt > 0.0f) {
      speed = std::clamp(speed,
                         std::min(0.0f, min_limit - position) / dt,
                         std::max(0.0f, max_limit - position) / dt);
    }
    return speed;
  }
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
                             const float default_radius,
                             const float default_density)
{
  b.body_type = body_types[i];
  b.shape_type = shape_types[i];
  b.shape_size = shape_sizes[i];
  /* If shape_size was default zeros, fall back to radius. */
  if (math::length_squared(b.shape_size) < 1e-12f) {
    const float r = math::max(radii[i], math::max(default_radius, 1e-3f));
    b.shape_size = float3(r, r, r);
  }
  b.shape_size = math::max(b.shape_size, float3(1e-5f));
  /* Dynamic with density 0 → zero mass → floats forever (user Default Density=0 bug). */
  const float dens = densities[i] > 0.0f ? densities[i] : math::max(default_density, 1e-3f);
  if (b.body_type == 2) {
    b.density = math::max(dens, 1e-3f);
  }
  else {
    b.density = dens;
  }
  b.friction = frictions[i];
  b.restitution = restitutions[i];
  b.velocity = velocities[i];
  b.graph_driven = (b.body_type != 2);
}

static void consume_collision_mesh(const Mesh &mesh, BodyRead &b)
{
  if (mesh.verts_num == 0) {
    return;
  }
  const std::optional<Bounds<float3>> bounds = mesh.bounds_min_max();
  if (!bounds) {
    return;
  }
  const float3 half = math::max(bounds->size() * 0.5f, float3(1e-5f));
  const float3 local_center = bounds->center();

  if (ELEM(b.shape_type,
           int(ShapeType::BoundingBox),
           int(ShapeType::ConvexHull),
           int(ShapeType::TriangleMesh),
           int(ShapeType::Compound)) ||
      math::length_squared(b.shape_size) < 1e-12f)
  {
    b.shape_size = half;
  }

  if (b.shape_type == int(ShapeType::ConvexHull)) {
    b.local_mesh_verts.extend(mesh.vert_positions());
  }
  else if (b.shape_type == int(ShapeType::TriangleMesh)) {
    box_engine::fill_triangle_mesh_from_mesh(mesh, b.local_mesh_verts, b.mesh_tri_indices);
    /* Dynamic Box3D cannot generate mesh contacts — keep islands for hull fallback. */
    box_engine::fill_islands_from_mesh(mesh, b.island_verts);
  }
  else if (b.shape_type == int(ShapeType::Compound)) {
    box_engine::fill_islands_from_mesh(mesh, b.island_verts);
  }
  else if (ELEM(b.shape_type, int(ShapeType::BoundingBox), int(ShapeType::Box)) &&
           math::length(local_center) > 1e-4f)
  {
    b.local_mesh_verts.extend(mesh.vert_positions());
  }
}

/**
 * Pull collision geometry from an instance reference **while the GeometrySet is alive**.
 * Realizes Object / Collection / nested instances so a Mesh is actually available.
 */
static void apply_mesh_shape_from_reference(const bke::InstanceReference &ref, BodyRead &b)
{
  const GeometrySet geo = box_engine::collision_geometry_from_reference(ref);
  if (const Mesh *mesh = geo.get_mesh()) {
    consume_collision_mesh(*mesh, b);
  }
}

static void read_bodies_instances(const GeometrySet &geometry_set,
                                  const float default_radius,
                                  const float default_density,
                                  Vector<BodyRead> &r_bodies,
                                  const int default_body_type = 2)
{
  const bke::Instances &instances = *geometry_set.get_instances();
  const int n = instances.instances_num();
  const Span<float4x4> transforms = instances.transforms();
  const bke::AttributeAccessor attributes = instances.attributes();
  const bke::AttrDomain domain = bke::AttrDomain::Instance;

  const VArray<int> body_types = get_int(attributes, attr::body_type, domain, default_body_type);
  const VArray<int> shape_types = get_int(
      attributes, attr::shape_type, domain, int(ShapeType::BoundingBox));
  const VArray<float3> shape_sizes = get_float3(
      attributes, attr::shape_size, domain, float3(0.0f));
  const VArray<float> radii = get_float(attributes, attr::radius, domain, default_radius);
  const VArray<float> densities = get_float(attributes, attr::density, domain, default_density);
  const VArray<float> frictions = get_float(attributes, attr::friction, domain, 0.5f);
  const VArray<float> restitutions = get_float(attributes, attr::restitution, domain, 0.0f);
  const VArray<float> lin_damp = get_float(attributes, attr::linear_damping, domain, 0.02f);
  const VArray<float> ang_damp = get_float(attributes, attr::angular_damping, domain, 0.05f);
  const VArray<float> radius_top = get_float(attributes, attr::radius_top, domain, 0.0f);
  const VArray<bool> ccds = *attributes.lookup_or_default<bool>(attr::ccd, domain, false);
  const VArray<float3> prev_positions = get_float3(
      attributes, attr::prev_position, domain, float3(0.0f));
  const VArray<math::Quaternion> prev_rots = *attributes.lookup_or_default<math::Quaternion>(
      attr::prev_rotation, domain, math::Quaternion::identity());
  const VArray<bool> has_prev_flags = *attributes.lookup_or_default<bool>(
      attr::has_prev, domain, false);
  const VArray<float3> velocities = get_float3(attributes, attr::velocity, domain, float3(0.0f));
  const VArray<float3> ang_vel = get_float3(
      attributes, attr::angular_velocity, domain, float3(0.0f));
  const VArray<MStringProperty> body_names = get_mstring(attributes, attr::body_name, domain);

  const VArray<float3> previous_scales = get_float3(
      attributes, box_engine::attr_instance_scale, domain, float3(0.0f));
  const bool has_compound_rest_attr = attributes.contains(box_engine::attr_compound_local_rest);
  const VArray<float4x4> compound_rests = *attributes.lookup_or_default<float4x4>(
      box_engine::attr_compound_local_rest, domain, float4x4::identity());
  const Span<int> handles = instances.reference_handles();
  const Span<bke::InstanceReference> refs = instances.references();

  const VArray<bool> is_hull_inst = *attributes.lookup_or_default<bool>(
      box_engine::attr_compound_hull, domain, false);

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
  auto center_and_bounds_of_islands = [&](Vector<Vector<float3>> &islands) {
    Vector<float3> all;
    for (const Vector<float3> &island : islands) {
      all.extend(island);
    }
    if (const std::optional<Bounds<float3>> bounds = bounds::min_max(all.as_span())) {
      compound_center = bounds->center();
      compound_half = math::max(bounds->size() * 0.5f, float3(1e-5f));
      for (Vector<float3> &island : islands) {
        for (float3 &p : island) {
          p -= compound_center;
        }
      }
    }
  };

  if (primary_compound_i >= 0) {
    if (use_persisted_compound) {
      box_engine::resolve_baked_compound_islands_only(geometry_set, baked_islands);
      if (!baked_islands.is_empty()) {
        center_and_bounds_of_islands(baked_islands);
      }
    }
    else {
      if (!hull_indices.is_empty()) {
        /* Each hull instance is already one convex piece — do not merge their verts. */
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
      else if (!compound_indices.is_empty()) {
        box_engine::resolve_compound_islands(geometry_set, compound_indices, baked_islands);
      }
      if (!baked_islands.is_empty()) {
        center_and_bounds_of_islands(baked_islands);
      }
    }
  }

  bool emitted_compound = false;
  for (const int i : IndexRange(n)) {
    if (primary_compound_i >= 0 && i == primary_compound_i &&
        (!baked_islands.is_empty() || use_persisted_compound))
    {
      BodyRead cb;
      const int attr_i = compound_indices.is_empty() ? i : compound_indices[0];
      fill_body_common(cb,
                       attr_i,
                       body_types,
                       shape_types,
                       shape_sizes,
                       radii,
                       densities,
                       frictions,
                       restitutions,
                       velocities,
                       default_radius,
                       default_density);
      cb.shape_type = int(ShapeType::Compound);
      cb.linear_damping = lin_damp[attr_i];
      cb.angular_damping = ang_damp[attr_i];
      cb.radius_top = radius_top[attr_i];
      cb.ccd = ccds[attr_i];
      cb.prev_position = prev_positions[attr_i];
      cb.prev_rotation = prev_rots[attr_i];
      cb.has_prev = has_prev_flags[attr_i];
      cb.has_compound_rest = true;

      if (use_persisted_compound) {
        const float4x4 primary_local_rest = compound_rests[primary_compound_i];
        const float4x4 body_tf = transforms[primary_compound_i] * primary_local_rest;
        cb.position = body_tf.location();
        cb.rotation = math::normalize(math::to_quaternion(math::normalize(body_tf)));
        {
          const math::EulerXYZ e = math::to_euler(cb.rotation);
          cb.angle = float(e.z());
        }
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
        cb.angle = 0.0f;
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
        float3 vsum(0.0f);
        float3 asum(0.0f);
        for (const int ii : cb.slave_instances) {
          vsum += velocities[ii];
          asum += ang_vel[ii];
        }
        if (!cb.slave_instances.is_empty()) {
          const float inv_n = 1.0f / float(cb.slave_instances.size());
          cb.velocity = vsum * inv_n;
          cb.angular_velocity = asum * inv_n;
        }
        cb.name = mstring_to_std(body_names[attr_i]);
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
    {
      const math::EulerXYZ e = math::to_euler(b.rotation);
      b.angle = float(e.z());
    }
    b.angular_velocity = ang_vel[i];
    b.linear_damping = lin_damp[i];
    b.angular_damping = ang_damp[i];
    b.radius_top = radius_top[i];
    b.ccd = ccds[i];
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
                     default_radius,
                     default_density);

    const int handle = handles[i];
    if (handle >= 0 && handle < refs.size()) {
      apply_mesh_shape_from_reference(refs[handle], b);
    }

    /* Per-instance Compound fallback (no baked proxy): still hull that instance's islands. */
    if (b.shape_type == int(ShapeType::Compound) && b.island_verts.is_empty() &&
        handle >= 0 && handle < refs.size())
    {
      const GeometrySet extracted = box_engine::collision_geometry_from_reference(refs[handle]);
      if (const Mesh *mesh = extracted.get_mesh()) {
        box_engine::fill_islands_from_mesh(*mesh, b.island_verts);
      }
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
      /* RBD Set Rigid Body capsules and cylinders are Z-up (x = radius, y = half-height). */
      const float r_scale = (scale.x + scale.y) * 0.5f;
      b.shape_size.x *= r_scale;
      b.radius_top *= r_scale;
      b.shape_size.y *= scale.z;
    }
    /* 1:1 write-back via source_instance (do not use slave scale multiply — it shears). */
    b.source_instance = i;
    b.name = mstring_to_std(body_names[i]);
    r_bodies.append(std::move(b));
  }
}

static void read_bodies_points(const PointCloud &points,
                               const float default_radius,
                               const float default_density,
                               Vector<BodyRead> &r_bodies)
{
  const int n = points.totpoint;
  const int start = r_bodies.size();
  r_bodies.resize(start + n);
  const Span<float3> positions = points.positions();
  const bke::AttributeAccessor attributes = points.attributes();
  const bke::AttrDomain domain = bke::AttrDomain::Point;

  const VArray<int> body_types = get_int(attributes, attr::body_type, domain, 2);
  const VArray<int> shape_types = get_int(attributes, attr::shape_type, domain, 0);
  const VArray<float3> shape_sizes = get_float3(
      attributes, attr::shape_size, domain, float3(0.0f));
  const VArray<float> radii = get_float(attributes, attr::radius, domain, default_radius);
  const VArray<float> densities = get_float(attributes, attr::density, domain, default_density);
  const VArray<float> frictions = get_float(attributes, attr::friction, domain, 0.5f);
  const VArray<float> restitutions = get_float(attributes, attr::restitution, domain, 0.0f);
  const VArray<float> lin_damp = get_float(attributes, attr::linear_damping, domain, 0.02f);
  const VArray<float> ang_damp = get_float(attributes, attr::angular_damping, domain, 0.05f);
  const VArray<float> radius_top = get_float(attributes, attr::radius_top, domain, 0.0f);
  const VArray<bool> ccds = *attributes.lookup_or_default<bool>(attr::ccd, domain, false);
  const VArray<float3> prev_positions = get_float3(
      attributes, attr::prev_position, domain, float3(0.0f));
  const VArray<math::Quaternion> prev_rots = *attributes.lookup_or_default<math::Quaternion>(
      attr::prev_rotation, domain, math::Quaternion::identity());
  const VArray<bool> has_prev_flags = *attributes.lookup_or_default<bool>(
      attr::has_prev, domain, false);
  const VArray<float3> velocities = get_float3(attributes, attr::velocity, domain, float3(0.0f));
  const VArray<float> ang_z = get_float(attributes, attr::angular_velocity, domain, 0.0f);
  const VArray<MStringProperty> body_names = get_mstring(attributes, attr::body_name, domain);

  for (const int i : IndexRange(n)) {
    BodyRead &b = r_bodies[start + i];
    b.position = positions[i];
    b.angular_velocity = float3(0.0f, 0.0f, ang_z[i]);
    b.linear_damping = lin_damp[i];
    b.angular_damping = ang_damp[i];
    b.radius_top = radius_top[i];
    b.ccd = ccds[i];
    b.prev_position = prev_positions[i];
    b.prev_rotation = prev_rots[i];
    b.has_prev = has_prev_flags[i];
    b.name = mstring_to_std(body_names[i]);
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
                     default_radius,
                     default_density);
  }
}

static void read_bodies_mesh(const Mesh &mesh,
                             const float default_radius,
                             const float default_density,
                             Vector<BodyRead> &r_bodies)
{
  BodyRead b;
  const std::optional<Bounds<float3>> bounds = mesh.bounds_min_max();
  float3 center(0.0f);
  if (bounds) {
    center = bounds->center();
    b.position = center;
    b.shape_size = math::max(bounds->size() * 0.5f, float3(1e-5f));
  }
  else {
    b.shape_size = float3(default_radius);
  }
  b.shape_type = int(ShapeType::BoundingBox);
  b.body_type = 0; /* Static by default for bare mesh colliders. */
  b.density = default_density;
  b.friction = 0.3f;
  b.restitution = 0.1f;

  const bke::AttributeAccessor attributes = mesh.attributes();
  /* Optional overrides from point domain (first element). */
  if (mesh.verts_num > 0) {
    b.body_type = get_int(attributes, attr::body_type, bke::AttrDomain::Point, b.body_type)[0];
    b.shape_type = get_int(attributes, attr::shape_type, bke::AttrDomain::Point, b.shape_type)[0];
    const float3 ss = get_float3(
        attributes, attr::shape_size, bke::AttrDomain::Point, float3(0.0f))[0];
    if (math::length_squared(ss) > 1e-12f) {
      b.shape_size = ss;
    }
  }
  /* Mesh domain: verts are world-space; body origin is AABB center → store local verts. */
  auto to_local = [&](const float3 &p) { return p - center; };

  if (b.shape_type == int(ShapeType::ConvexHull)) {
    for (const float3 &p : mesh.vert_positions()) {
      b.local_mesh_verts.append(to_local(p));
    }
  }
  else if (b.shape_type == int(ShapeType::TriangleMesh)) {
    box_engine::fill_triangle_mesh_from_mesh(mesh, b.local_mesh_verts, b.mesh_tri_indices);
    for (float3 &p : b.local_mesh_verts) {
      p = to_local(p);
    }
    box_engine::fill_islands_from_mesh(mesh, b.island_verts);
    for (Vector<float3> &island : b.island_verts) {
      for (float3 &p : island) {
        p = to_local(p);
      }
    }
  }
  else if (b.shape_type == int(ShapeType::Compound)) {
    box_engine::fill_islands_from_mesh(mesh, b.island_verts);
    for (Vector<float3> &island : b.island_verts) {
      for (float3 &p : island) {
        p = to_local(p);
      }
    }
  }
  else if (ELEM(b.shape_type, int(ShapeType::BoundingBox), int(ShapeType::Box)) &&
           math::length(center) > 1e-4f)
  {
    /* Offset box when mesh is not already origin-centered. */
    for (const float3 &p : mesh.vert_positions()) {
      b.local_mesh_verts.append(to_local(p));
    }
  }
  b.graph_driven = (b.body_type != 2);
  r_bodies.append(std::move(b));
}

/** Leftover / Colliders mesh: real triangles, not a giant AABB that swallows the boxes. */
static void append_mesh_as_collider(const Mesh &mesh, Vector<BodyRead> &r_bodies)
{
  const int start = r_bodies.size();
  read_bodies_mesh(mesh, 0.25f, 1.0f, r_bodies);
  if (r_bodies.size() <= start) {
    return;
  }
  BodyRead &b = r_bodies.last();
  b.write_back = false;
  b.graph_driven = true;
  b.source_instance = -1;
  if (b.body_type == 2) {
    b.body_type = 0;
  }
  if (b.mesh_tri_indices.size() >= 3 && b.local_mesh_verts.size() >= 3) {
    b.shape_type = int(ShapeType::TriangleMesh);
    return;
  }
  /* No triangles stored (default BoundingBox path). Rebuild as triangle mesh / hull. */
  const float3 center = b.position;
  auto to_local = [&](const float3 &p) { return p - center; };
  b.local_mesh_verts.clear();
  b.mesh_tri_indices.clear();
  b.island_verts.clear();
  box_engine::fill_triangle_mesh_from_mesh(mesh, b.local_mesh_verts, b.mesh_tri_indices);
  for (float3 &p : b.local_mesh_verts) {
    p = to_local(p);
  }
  if (b.mesh_tri_indices.size() >= 3) {
    b.shape_type = int(ShapeType::TriangleMesh);
  }
  else {
    b.shape_type = int(ShapeType::ConvexHull);
    if (b.local_mesh_verts.is_empty()) {
      for (const float3 &p : mesh.vert_positions()) {
        b.local_mesh_verts.append(to_local(p));
      }
    }
  }
}

static void read_joints(const PointCloud &points, Vector<JointRead> &r_joints)
{
  const int n = points.totpoint;
  r_joints.reinitialize(n);
  const Span<float3> positions = points.positions();
  const bke::AttributeAccessor attributes = points.attributes();
  const bke::AttrDomain domain = bke::AttrDomain::Point;
  const VArray<int> a = get_int(attributes, attr::body_a, domain, 0);
  const VArray<int> b = get_int(attributes, attr::body_b, domain, -1);
  const VArray<MStringProperty> a_names = get_mstring(attributes, attr::body_a, domain);
  const VArray<MStringProperty> b_names = get_mstring(attributes, attr::body_b, domain);
  const VArray<int> motor = get_int(attributes, attr::motor_state, domain, 0);
  const VArray<float> target = get_float(attributes, attr::motor_target, domain, 0.0f);
  const VArray<float> force = get_float(attributes, attr::motor_force, domain, 0.0f);
  const VArray<int> t = get_int(attributes, attr::joint_type, domain, 1);
  const VArray<float> len = get_float(attributes, attr::length, domain, 0.0f);
  const VArray<float3> axes = get_float3(attributes, attr::axis, domain, float3(0.0f, 0.0f, 1.0f));
  const VArray<float3> anchor2 = get_float3(attributes, attr::anchor2, domain, float3(0.0f));
  const VArray<float> min_l = get_float(attributes, attr::min_limit, domain, 0.0f);
  const VArray<float> max_l = get_float(attributes, attr::max_limit, domain, 0.0f);
  const VArray<float> freq = get_float(attributes, attr::frequency, domain, 0.0f);
  const VArray<float> damp = get_float(attributes, attr::damping, domain, 0.0f);
  for (const int i : IndexRange(n)) {
    JointRead &j = r_joints[i];
    j.body_a = a[i];
    j.body_b = b[i];
    j.name_a = mstring_to_std(a_names[i]);
    j.name_b = mstring_to_std(b_names[i]);
    /* Map unified RBD Set Constraint (Jolt) joint_type enum to Box2D/Box3D native joints:
     * Fixed(0)->Weld, Distance(1)/Pulley(11)->Distance, Point(2)/Hinge(3)/Cone(4)/SwingTwist(6)->Revolute,
     * Slider(5)/SixDOF(7)->Prismatic. */
    const int raw_t = t[i];
    /* Motor animation must not invalidate the joint layout or its rest frames. */
    if ((raw_t == 3 || raw_t == 5) && (motor[i] == 1 || motor[i] == 2)) {
      j.drive = {motor[i], target[i], force[i] > 0.0f ? force[i] : 1.0e6f};
    }
    if (raw_t == 0) {
      j.joint_type = int(JointType::Weld);
    }
    else if (raw_t == 1 || raw_t == 11) {
      j.joint_type = int(JointType::Distance);
    }
    else if (raw_t == 5 || raw_t == 7) {
      j.joint_type = int(JointType::Prismatic);
    }
    else {
      j.joint_type = int(JointType::Revolute);
    }
    j.anchor = positions[i];
    j.anchor2 = anchor2[i];
    j.axis = axes[i];
    j.min_limit = min_l[i];
    j.max_limit = max_l[i];
    j.frequency = freq[i];
    j.damping = damp[i];
    j.length = len[i];
  }
}

static Map<std::string, int> build_body_name_map(const Span<BodyRead> bodies)
{
  Map<std::string, int> map;
  for (const int i : bodies.index_range()) {
    if (!bodies[i].name.empty()) {
      map.add_overwrite(bodies[i].name, i);
    }
  }
  return map;
}

/** Resolve constraint names onto body indices. Empty Body B pins Body A to the world (-1). */
static void resolve_joint_names(const Span<BodyRead> bodies, MutableSpan<JointRead> joints)
{
  const Map<std::string, int> names = build_body_name_map(bodies);
  const bool has_string_names = !names.is_empty();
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
    else if (has_string_names && !j.name_a.empty()) {
      /* String-addressed constraint with Body B == "" attaches Body A to the static world. */
      j.body_b = -1;
    }
  }
}

static bool body_pose_from_graph(const BodyRead &b)
{
  return !b.write_back || b.graph_driven || b.body_type != 2;
}

static void write_point_results(PointCloud &points,
                                const Span<BodyRead> bodies,
                                const Span<float3> positions,
                                const Span<float3> velocities,
                                const Span<float> ang_z)
{
  MutableSpan<float3> dst_pos = points.positions_for_write();
  const int n = std::min(int(dst_pos.size()), int(positions.size()));
  for (int i = 0; i < n; i++) {
    if (!body_pose_from_graph(bodies[i])) {
      dst_pos[i] = positions[i];
    }
  }
  bke::MutableAttributeAccessor attributes = points.attributes_for_write();
  bke::SpanAttributeWriter<float3> vel = attributes.lookup_or_add_for_write_only_span<float3>(
      attr::velocity, bke::AttrDomain::Point);
  bke::SpanAttributeWriter<float> ang = attributes.lookup_or_add_for_write_only_span<float>(
      attr::angular_velocity, bke::AttrDomain::Point);
  if (vel) {
    vel.span.copy_from(velocities);
    vel.finish();
  }
  if (ang) {
    ang.span.copy_from(ang_z);
    ang.finish();
  }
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
                                   const Span<float3> ang_vel)
{
  bke::SpanAttributeWriter<float3> scales =
      instances.attributes_for_write().lookup_or_add_for_write_only_span<float3>(
          box_engine::attr_instance_scale, bke::AttrDomain::Instance);
  if (scales) {
    scales.span.fill(float3(0.0f));
  }
  MutableSpan<float4x4> transforms = instances.transforms_for_write();
  const int n_tf = transforms.size();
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
  if (any_compound_rest) {
    bke::SpanAttributeWriter<float4x4> comp_rest_w =
        attributes.lookup_or_add_for_write_only_span<float4x4>(
            box_engine::attr_compound_local_rest, bke::AttrDomain::Instance);
    if (comp_rest_w) {
      comp_rest_w.span.copy_from(inst_compound_rest.as_span());
      comp_rest_w.finish();
    }
  }
  bke::SpanAttributeWriter<float3> prev_pos_w = attributes.lookup_or_add_for_write_only_span<float3>(
      attr::prev_position, bke::AttrDomain::Instance);
  bke::SpanAttributeWriter<math::Quaternion> prev_rot_w =
      attributes.lookup_or_add_for_write_only_span<math::Quaternion>(attr::prev_rotation,
                                                                    bke::AttrDomain::Instance);
  bke::SpanAttributeWriter<bool> has_prev_w = attributes.lookup_or_add_for_write_only_span<bool>(
      attr::has_prev, bke::AttrDomain::Instance);
  if (prev_pos_w) {
    prev_pos_w.span.copy_from(inst_prev_pos.as_span());
    prev_pos_w.finish();
  }
  if (prev_rot_w) {
    prev_rot_w.span.copy_from(inst_prev_rot.as_span());
    prev_rot_w.finish();
  }
  if (has_prev_w) {
    has_prev_w.span.copy_from(inst_has_prev.as_span());
    has_prev_w.finish();
  }
}

/** Discrete topology identity of a body subset. Continuous dimensions use tolerance checks. */
static uint64_t hash_body_indices(const Span<BodyRead> bodies, const Span<int> idx)
{
  uint64_t h = 14695981039346656037ull;
  auto mix_u = [&](uint64_t v) {
    h ^= v;
    h *= 1099511628211ull;
  };
  mix_u(uint64_t(idx.size()));
  for (const int i : idx) {
    if (i < 0 || i >= bodies.size()) {
      mix_u(0xFFFFFFFFull);
      continue;
    }
    const BodyRead &b = bodies[i];
    mix_u(uint64_t(uint8_t(b.body_type)) | (uint64_t(uint8_t(b.shape_type)) << 8) |
          (uint64_t(b.write_back) << 16));
    mix_u(uint64_t(b.local_mesh_verts.size()));
    mix_u(uint64_t(b.mesh_tri_indices.size()));
    mix_u(uint64_t(b.island_verts.size()));
    mix_u(uint64_t(b.name.size()));
    for (const char c : b.name) {
      mix_u(uint8_t(c));
    }
  }
  return h;
}

struct CachedShapeDims {
  float3 shape_size = float3(0.0f);
  float radius_top = 0.0f;
  float density = 0.0f;
  float friction = -1.0f;
  float restitution = -1.0f;
  float linear_damping = -1.0f;
  float angular_damping = -1.0f;
};

static CachedShapeDims dims_of(const BodyRead &b)
{
  CachedShapeDims d;
  d.shape_size = b.shape_size;
  d.radius_top = b.radius_top;
  d.density = b.density;
  d.friction = b.friction;
  d.restitution = b.restitution;
  d.linear_damping = b.linear_damping;
  d.angular_damping = b.angular_damping;
  return d;
}

static bool shape_dims_match(const Span<BodyRead> bodies,
                             const Span<int> idx,
                             const Span<CachedShapeDims> cached)
{
  if (idx.size() != cached.size()) {
    return false;
  }
  auto diff_f = [](const float a, const float b) {
    return std::fabs(a - b) > 1.0e-4f * std::max(1.0f, std::fabs(b));
  };
  for (const int k : idx.index_range()) {
    const BodyRead &b = bodies[idx[k]];
    const CachedShapeDims &c = cached[k];
    if (diff_f(b.shape_size.x, c.shape_size.x) || diff_f(b.shape_size.y, c.shape_size.y) ||
        diff_f(b.shape_size.z, c.shape_size.z) ||
        std::fabs(b.radius_top - c.radius_top) > 1.0e-4f ||
        (b.body_type == 2 && diff_f(b.density, c.density)))
    {
      return false;
    }
  }
  return true;
}

static bool joints_match(const Span<JointRead> a, const Span<JointRead> b)
{
  if (a.size() != b.size()) {
    return false;
  }
  auto diff_f = [](const float x, const float y) {
    return std::fabs(x - y) > 1.0e-4f * std::max(1.0f, std::fabs(y));
  };
  auto diff_v = [&](const float3 &x, const float3 &y) {
    return diff_f(x.x, y.x) || diff_f(x.y, y.y) || diff_f(x.z, y.z);
  };
  for (const int i : a.index_range()) {
    if (a[i].joint_type != b[i].joint_type || a[i].body_a != b[i].body_a ||
        a[i].body_b != b[i].body_b || diff_v(a[i].anchor, b[i].anchor) ||
        diff_v(a[i].anchor2, b[i].anchor2) || diff_v(a[i].axis, b[i].axis) ||
        diff_f(a[i].min_limit, b[i].min_limit) || diff_f(a[i].max_limit, b[i].max_limit) ||
        diff_f(a[i].frequency, b[i].frequency) || diff_f(a[i].damping, b[i].damping) ||
        diff_f(a[i].length, b[i].length))
    {
      return false;
    }
  }
  return true;
}

static uint64_t joints_layout_hash(const Span<JointRead> joints)
{
  uint64_t h = 14695981039346656037ull;
  auto mix_u = [&](uint64_t v) {
    h ^= v;
    h *= 1099511628211ull;
  };
  mix_u(uint64_t(joints.size()));
  for (const JointRead &j : joints) {
    mix_u(uint64_t(uint8_t(j.joint_type)));
    mix_u(uint64_t(uint32_t(j.body_a)));
    mix_u(uint64_t(uint32_t(j.body_b)));
  }
  return h;
}

static void collect_dyn_obs(const Span<BodyRead> bodies, Vector<int> &dyn, Vector<int> &obs)
{
  dyn.clear();
  obs.clear();
  for (const int i : bodies.index_range()) {
    if (bodies[i].body_type == 2) {
      dyn.append(i);
    }
    else {
      obs.append(i);
    }
  }
}

#if defined(WITH_BOX2D)

static void decimate_hull_2d(Vector<float2> &hull, const int max_count)
{
  while (hull.size() > max_count && hull.size() > 3) {
    int best = 0;
    float best_area = std::numeric_limits<float>::max();
    const int n = hull.size();
    for (const int i : IndexRange(n)) {
      const float2 prev = hull[(i + n - 1) % n];
      const float2 cur = hull[i];
      const float2 next = hull[(i + 1) % n];
      const float area = math::abs(prev.x * (cur.y - next.y) + cur.x * (next.y - prev.y) +
                                   next.x * (prev.y - cur.y));
      if (area < best_area) {
        best_area = area;
        best = i;
      }
    }
    hull.remove(best);
  }
}

/** Convex polygon from any number of verts. Only falls back to the *input* AABB. */
static bool attach_poly_or_box_2d(const b2BodyId body,
                                  b2ShapeDef &shape_def,
                                  const Span<float3> verts,
                                  const float3 shape_size,
                                  const PlaneAxis plane,
                                  const bool allow_box_fallback)
{
  auto project = [&](const float3 &p) -> float2 {
    return (plane == PlaneAxis::XY) ? float2(p.x, p.y) : float2(p.x, p.z);
  };

  if (verts.size() >= 3) {
    Array<float2> pts2(verts.size());
    for (const int i : verts.index_range()) {
      pts2[i] = project(verts[i]);
    }
    Array<int> hull_idx(verts.size());
    const int hcount = BLI_convexhull_2d(pts2, hull_idx.data());
    if (hcount >= 3) {
      Vector<float2> hull;
      hull.reserve(hcount);
      for (const int i : IndexRange(hcount)) {
        hull.append(pts2[hull_idx[i]]);
      }
      if (hull.size() > B2_MAX_POLYGON_VERTICES) {
        decimate_hull_2d(hull, B2_MAX_POLYGON_VERTICES);
      }
      Array<b2Vec2> b2pts(hull.size());
      for (const int i : hull.index_range()) {
        b2pts[i] = b2Vec2{hull[i].x, hull[i].y};
      }
      const b2Hull b2hull = b2ComputeHull(b2pts.data(), int(b2pts.size()));
      if (b2hull.count >= 3) {
        const b2Polygon poly = b2MakePolygon(&b2hull, 0.0f);
        b2CreatePolygonShape(body, &shape_def, &poly);
        return true;
      }
    }
  }

  if (!allow_box_fallback) {
    return false;
  }

  float hx = math::max(shape_size.x, 1e-5f);
  float hy = math::max((plane == PlaneAxis::XY) ? shape_size.y : shape_size.z, 1e-5f);
  b2Vec2 local_center = {0.0f, 0.0f};
  if (!verts.is_empty()) {
    if (const std::optional<Bounds<float3>> bounds = bounds::min_max(verts)) {
      const float2 c = project(bounds->center());
      local_center = {c.x, c.y};
      const float3 half = math::max(bounds->size() * 0.5f, float3(1e-5f));
      hx = math::max(half.x, 1e-5f);
      hy = math::max((plane == PlaneAxis::XY) ? half.y : half.z, 1e-5f);
    }
  }
  const b2Polygon box = b2MakeOffsetBox(hx, hy, local_center, b2Rot_identity);
  b2CreatePolygonShape(body, &shape_def, &box);
  return true;
}

static void attach_shape_2d(const b2BodyId body, const BodyRead &src, const PlaneAxis plane)
{
  b2ShapeDef shape_def = b2DefaultShapeDef();
  shape_def.density = (src.body_type == 2) ? math::max(src.density, 1e-3f) : 0.0f;
  shape_def.material.friction = src.friction;
  shape_def.material.restitution = src.restitution;

  if (src.shape_type == int(ShapeType::Compound)) {
    for (const Vector<float3> &island : src.island_verts) {
      attach_poly_or_box_2d(body, shape_def, island, src.shape_size, plane, true);
    }
    return;
  }

  /* Triangle mesh: one convex polygon per triangle. */
  if (src.shape_type == int(ShapeType::TriangleMesh) && src.mesh_tri_indices.size() >= 3 &&
      src.local_mesh_verts.size() >= 3)
  {
    bool any = false;
    float3 tri[3];
    for (int t = 0; t + 2 < src.mesh_tri_indices.size(); t += 3) {
      const int i0 = src.mesh_tri_indices[t];
      const int i1 = src.mesh_tri_indices[t + 1];
      const int i2 = src.mesh_tri_indices[t + 2];
      if (!src.local_mesh_verts.index_range().contains(i0) ||
          !src.local_mesh_verts.index_range().contains(i1) ||
          !src.local_mesh_verts.index_range().contains(i2))
      {
        continue;
      }
      tri[0] = src.local_mesh_verts[i0];
      tri[1] = src.local_mesh_verts[i1];
      tri[2] = src.local_mesh_verts[i2];
      any |= attach_poly_or_box_2d(body, shape_def, Span<float3>(tri, 3), src.shape_size, plane, false);
    }
    if (any) {
      return;
    }
    if (!src.island_verts.is_empty()) {
      for (const Vector<float3> &island : src.island_verts) {
        attach_poly_or_box_2d(body, shape_def, island, src.shape_size, plane, true);
      }
      return;
    }
  }

  if (ELEM(src.shape_type, int(ShapeType::ConvexHull), int(ShapeType::TriangleMesh)) &&
      !src.local_mesh_verts.is_empty())
  {
    attach_poly_or_box_2d(body, shape_def, src.local_mesh_verts, src.shape_size, plane, true);
    return;
  }

  if (ELEM(src.shape_type, int(ShapeType::Box), int(ShapeType::BoundingBox))) {
    /* Always build a true rectangular box (never a convex hull of curved mesh verts). */
    float hx = math::max(src.shape_size.x, 1e-5f);
    float hy = math::max((plane == PlaneAxis::XY) ? src.shape_size.y : src.shape_size.z, 1e-5f);
    b2Vec2 local_center = {0.0f, 0.0f};
    if (!src.local_mesh_verts.is_empty()) {
      if (const std::optional<Bounds<float3>> bounds = bounds::min_max(
              src.local_mesh_verts.as_span()))
      {
        const float3 c = bounds->center();
        local_center = (plane == PlaneAxis::XY) ? b2Vec2{c.x, c.y} : b2Vec2{c.x, c.z};
        const float3 half = math::max(bounds->size() * 0.5f, float3(1e-5f));
        hx = math::max(half.x, 1e-5f);
        hy = math::max((plane == PlaneAxis::XY) ? half.y : half.z, 1e-5f);
      }
    }
    const b2Polygon box = b2MakeOffsetBox(hx, hy, local_center, b2Rot_identity);
    b2CreatePolygonShape(body, &shape_def, &box);
  }
  else if (ELEM(src.shape_type, int(ShapeType::Capsule), int(ShapeType::TaperedCapsule))) {
    b2Capsule cap{};
    const float r = math::max(src.shape_size.x, 1e-5f);
    const float half_cyl = math::max(src.shape_size.y - r, 0.0f);
    cap.center1 = {0.0f, -half_cyl};
    cap.center2 = {0.0f, half_cyl};
    cap.radius = r;
    b2CreateCapsuleShape(body, &shape_def, &cap);
  }
  else if (ELEM(src.shape_type, int(ShapeType::Cylinder), int(ShapeType::TaperedCylinder))) {
    const float hx = math::max(src.shape_size.x, 1e-5f);
    const float hy = math::max(src.shape_size.y, 1e-5f);
    const b2Polygon box = b2MakeOffsetBox(hx, hy, {0.0f, 0.0f}, b2Rot_identity);
    b2CreatePolygonShape(body, &shape_def, &box);
  }
  else {
    b2Circle circle{};
    circle.center = {0.0f, 0.0f};
    circle.radius = math::max(src.shape_size.x, 1e-5f);
    b2CreateCircleShape(body, &shape_def, &circle);
  }
}

static float plane_angle_of(const math::Quaternion &q, const PlaneAxis plane)
{
  const math::EulerXYZ e = math::to_euler(q);
  return (plane == PlaneAxis::XY) ? float(e.z()) : float(e.y());
}

static float plane_omega_of(const float3 &w, const PlaneAxis plane)
{
  return (plane == PlaneAxis::XY) ? w.z : w.y;
}

static b2WorldTransform world_tf_2d(const float3 &p,
                                    const math::Quaternion &q,
                                    const PlaneAxis plane)
{
  b2WorldTransform xf{};
  xf.p = (plane == PlaneAxis::XY) ? b2Pos{p.x, p.y} : b2Pos{p.x, p.z};
  xf.q = b2MakeRot(plane_angle_of(q, plane));
  return xf;
}

static b2BodyId create_one_body_2d(const b2WorldId world,
                                   const BodyRead &src,
                                   const PlaneAxis plane,
                                   const BoxStepParams &sp)
{
  b2BodyDef def = b2DefaultBodyDef();
  def.type = (src.body_type == 0) ? b2_staticBody :
             (src.body_type == 1) ? b2_kinematicBody :
                                    b2_dynamicBody;
  /* Bullets must be opt-in: setting isBullet on every dynamic body destroys warm-starting
   * and causes resting stacks to jitter and drift. */
  def.isBullet = (def.type == b2_dynamicBody) && (src.ccd || sp.global_ccd);
  /* A parked kinematic must not keep the entire contact island awake. */
  def.enableSleep = sp.allow_sleeping && (def.type != b2_staticBody);
  def.sleepThreshold = math::max(sp.sleep_threshold, 1e-4f);
  def.linearDamping = math::max(src.linear_damping, 0.0f);
  def.angularDamping = math::max(src.angular_damping, 0.0f);
  def.isAwake = true;
  const float3 init_pos = (src.body_type == 1 && src.has_prev) ? src.prev_position : src.position;
  const math::Quaternion init_rot =
      (src.body_type == 1 && src.has_prev) ? src.prev_rotation : src.rotation;
  if (plane == PlaneAxis::XY) {
    def.position = {init_pos.x, init_pos.y};
    def.linearVelocity = {src.velocity.x, src.velocity.y};
  }
  else {
    def.position = {init_pos.x, init_pos.z};
    def.linearVelocity = {src.velocity.x, src.velocity.z};
  }
  def.rotation = b2MakeRot(plane_angle_of(init_rot, plane));
  def.angularVelocity = plane_omega_of(src.angular_velocity, plane);
  const b2BodyId id = b2CreateBody(world, &def);
  if (b2Body_IsValid(id)) {
    attach_shape_2d(id, src, plane);
  }
  return id;
}

/** Sweep kinematic movers. Static ground stays static so stacks can sleep.
 * Stationary kinematics do not wake sleeping stacks resting on them. */
static void drive_or_snap_2d(b2BodyId &id,
                             const b2WorldId world,
                             const BodyRead &src,
                             const PlaneAxis plane,
                             const BoxStepParams &sp,
                             const float h)
{
  if (!b2Body_IsValid(id) || src.body_type == 2) {
    return;
  }
  const b2WorldTransform target = world_tf_2d(src.position, src.rotation, plane);
  if (src.body_type == 1) {
    if (b2Body_GetType(id) != b2_kinematicBody) {
      b2Body_SetType(id, b2_kinematicBody);
    }
    if (src.has_prev) {
      const b2WorldTransform prev_tf = world_tf_2d(src.prev_position, src.prev_rotation, plane);
      const b2Pos cur_p = b2Body_GetPosition(id);
      const float pdx = float(prev_tf.p.x - cur_p.x);
      const float pdy = float(prev_tf.p.y - cur_p.y);
      const float pdang = b2RelativeAngle(b2Body_GetRotation(id), prev_tf.q);
      if (pdx * pdx + pdy * pdy > 1.0e-6f || math::abs(pdang) > 1.0e-4f) {
        b2Body_SetTransform(id, prev_tf.p, prev_tf.q);
      }
    }
    const b2Pos pp = b2Body_GetPosition(id);
    const float dx = float(target.p.x - pp.x);
    const float dy = float(target.p.y - pp.y);
    const float dang = b2RelativeAngle(b2Body_GetRotation(id), target.q);
    if (dx * dx + dy * dy < 1.0e-10f && math::abs(dang) < 1.0e-6f) {
      b2Body_SetLinearVelocity(id, b2Vec2{0.0f, 0.0f});
      b2Body_SetAngularVelocity(id, 0.0f);
      return;
    }
    /* SetTargetTransform alone ignores slow targets on a sleeping body. */
    if (!b2Body_IsAwake(id)) {
      b2Body_SetAwake(id, true);
    }
    b2Body_SetTargetTransform(id, target, h, true);
    return;
  }
  const b2Pos pp = b2Body_GetPosition(id);
  const float dx = float(target.p.x - pp.x);
  const float dy = float(target.p.y - pp.y);
  const float dang = b2RelativeAngle(b2Body_GetRotation(id), target.q);
  constexpr float pos_eps2 = 1.0e-6f; /* 1 mm */
  constexpr float ang_eps = 0.001f;
  if (dx * dx + dy * dy <= pos_eps2 && math::abs(dang) <= ang_eps) {
    if (b2Body_GetType(id) != b2_staticBody) {
      b2Body_SetType(id, b2_staticBody);
    }
    return;
  }
  /* Large jump (recycled rain slot): spawn at the new pose, do not sweep the world. */
  b2DestroyBody(id);
  id = create_one_body_2d(world, src, plane, sp);
}

static void destroy_ids_2d(Vector<b2BodyId> &ids)
{
  for (const b2BodyId id : ids) {
    if (b2Body_IsValid(id)) {
      b2DestroyBody(id);
    }
  }
  ids.clear();
}

/**
 * Inside a Simulation Zone the input is the state the last step wrote. A dynamic body that is
 * elsewhere means the zone was reset, resumed from its cache or edited, so the world must be
 * rebuilt from the input. The tolerance only absorbs the instance matrix round trip.
 */
static bool state_pose_differs(const float3 &p_in,
                               const math::Quaternion &q_in,
                               const float3 &p_out,
                               const math::Quaternion &q_out)
{
  if (math::distance_squared(p_in, p_out) > 1.0e-8f * (1.0f + math::length_squared(p_out))) {
    return true;
  }
  const float dot = math::abs(q_in.w * q_out.w + q_in.x * q_out.x + q_in.y * q_out.y +
                              q_in.z * q_out.z);
  const float n = math::sqrt(
      (q_in.w * q_in.w + q_in.x * q_in.x + q_in.y * q_in.y + q_in.z * q_in.z) *
      (q_out.w * q_out.w + q_out.x * q_out.x + q_out.y * q_out.y + q_out.z * q_out.z));
  return n > 1.0e-12f && 1.0f - dot / n > 2.0e-6f;
}

static bool state_vec_differs(const float3 &a, const float3 &b)
{
  return math::distance_squared(a, b) > 1.0e-8f * (1.0f + math::length_squared(b));
}

struct Persist2D {
  b2WorldId world = b2_nullWorldId;
  /** What the last step wrote for each dynamic body (Simulation Zone state check). */
  Vector<float3> dyn_out_pos;
  Vector<math::Quaternion> dyn_out_rot;
  Vector<float3> dyn_out_vel;
  Vector<float3> dyn_out_ang;
  Vector<float3> dyn_last_force;
  Vector<float3> dyn_last_torque;
  bool has_last_force = false;
  Vector<b2BodyId> dyn_ids;
  Vector<b2BodyId> obs_ids;
  Vector<CachedShapeDims> dyn_dims;
  Vector<CachedShapeDims> obs_dims;
  Vector<JointRead> cached_joints;
  Vector<b2JointId> drive_ids;
  uint64_t dyn_hash = 0;
  uint64_t obs_hash = 0;
  int last_step_index = -1;
};

static Map<std::string, Persist2D> &persist_2d_map()
{
  static Map<std::string, Persist2D> map;
  return map;
}

static void persist_2d_reset(Persist2D &p)
{
  if (b2World_IsValid(p.world)) {
    b2DestroyWorld(p.world);
  }
  p.world = b2_nullWorldId;
  p.dyn_out_pos.clear();
  p.dyn_out_rot.clear();
  p.dyn_out_vel.clear();
  p.dyn_out_ang.clear();
  p.dyn_last_force.clear();
  p.dyn_last_torque.clear();
  p.has_last_force = false;
  p.dyn_ids.clear();
  p.obs_ids.clear();
  p.dyn_dims.clear();
  p.obs_dims.clear();
  p.cached_joints.clear();
  p.drive_ids.clear();
  p.dyn_hash = 0;
  p.obs_hash = 0;
  p.last_step_index = -1;
}

static void refresh_body_props_2d(const b2BodyId id,
                                  const BodyRead &src,
                                  CachedShapeDims &cache)
{
  if (!b2Body_IsValid(id)) {
    return;
  }
  const float fric = math::max(src.friction, 0.0f);
  const float rest = math::max(src.restitution, 0.0f);
  if (std::fabs(fric - cache.friction) > 1.0e-5f || std::fabs(rest - cache.restitution) > 1.0e-5f)
  {
    const int n_shapes = b2Body_GetShapeCount(id);
    if (n_shapes > 0) {
      Array<b2ShapeId> shapes(n_shapes);
      const int got = b2Body_GetShapes(id, shapes.data(), n_shapes);
      for (int s = 0; s < got; s++) {
        if (b2Shape_IsValid(shapes[s])) {
          b2Shape_SetFriction(shapes[s], fric);
          b2Shape_SetRestitution(shapes[s], rest);
        }
      }
    }
    cache.friction = fric;
    cache.restitution = rest;
  }
  if (src.body_type != 0) {
    const float ld = math::max(src.linear_damping, 0.0f);
    const float ad = math::max(src.angular_damping, 0.0f);
    if (std::fabs(ld - cache.linear_damping) > 1.0e-5f) {
      b2Body_SetLinearDamping(id, ld);
      cache.linear_damping = ld;
    }
    if (std::fabs(ad - cache.angular_damping) > 1.0e-5f) {
      b2Body_SetAngularDamping(id, ad);
      cache.angular_damping = ad;
    }
  }
}

static void assemble_body_ids_2d(const Span<BodyRead> bodies,
                                 const Persist2D &p,
                                 MutableSpan<b2BodyId> out)
{
  int di = 0;
  int oi = 0;
  for (const int i : bodies.index_range()) {
    if (bodies[i].body_type == 2) {
      out[i] = (di < p.dyn_ids.size()) ? p.dyn_ids[di++] : b2_nullBodyId;
    }
    else {
      out[i] = (oi < p.obs_ids.size()) ? p.obs_ids[oi++] : b2_nullBodyId;
    }
  }
}

static bool step_box2d(const Span<BodyRead> bodies,
                       const Span<JointRead> joints,
                       const float3 gravity,
                       const float dt,
                       const int substeps,
                       const PlaneAxis plane,
                       const StringRef cache_ns,
                       const bool state_from_input,
                       const BoxStepParams &sp,
                       MutableSpan<float3> r_positions,
                       MutableSpan<float3> r_velocities,
                       MutableSpan<float> r_ang_z,
                       MutableSpan<math::Quaternion> r_rotations,
                       MutableSpan<float> r_masses,
                       BoxStepStats &r_stats,
                       std::string &r_error)
{
  r_stats = {};
  if (bodies.is_empty()) {
    r_error = "No bodies";
    return false;
  }
  if (dt <= 0.0f) {
    if (sp.force_reset || sp.step_index == 0 || sp.step_index < 0) {
      std::lock_guard<std::mutex> lock(deformable_solver::box2d_engine_mutex());
      persist_2d_reset(persist_2d_map().lookup_or_add_default(std::string(cache_ns)));
    }
    for (const int i : bodies.index_range()) {
      r_positions[i] = bodies[i].position;
      r_velocities[i] = bodies[i].velocity;
      r_ang_z[i] = plane_omega_of(bodies[i].angular_velocity, plane);
      r_rotations[i] = bodies[i].rotation;
      r_masses[i] = (bodies[i].body_type == 2) ?
                        math::max(bodies[i].density * 4.0f * bodies[i].shape_size.x *
                                      bodies[i].shape_size.y,
                                  1.0e-3f) :
                        0.0f;
    }
    return true;
  }

  /* b2_worlds[] is process-global; depsgraph may step several hosts at once. */
  std::lock_guard<std::mutex> lock(deformable_solver::box2d_engine_mutex());
  /* Keep each b2World_Step <= 1/60s and use TGS subStepCount (4..24) for crisp, drift-free stacks. */
  const float h = dt;
  const int outer_steps = math::clamp(int(std::ceil(double(dt) * 60.0 - 1.0e-4)), 1, 8);
  const int tgs_substeps = math::clamp(substeps, 4, 24);

  b2Vec2 g2;
  if (plane == PlaneAxis::XY) {
    g2 = b2Vec2{gravity.x, gravity.y};
  }
  else {
    g2 = b2Vec2{gravity.x, gravity.z};
  }

  const std::string ns(cache_ns);
  Persist2D &persist = persist_2d_map().lookup_or_add_default(ns);
  Vector<int> dyn_idx;
  Vector<int> obs_idx;
  collect_dyn_obs(bodies, dyn_idx, obs_idx);
  const uint64_t dyn_hash = hash_body_indices(bodies, dyn_idx) ^ joints_layout_hash(joints);
  const uint64_t obs_hash = hash_body_indices(bodies, obs_idx);

  const bool bundle_reset =
      sp.force_reset || (sp.step_index == 0) ||
      (sp.step_index > 0 && persist.last_step_index >= 0 &&
       sp.step_index != persist.last_step_index + 1);

  bool reuse_dyn = !bundle_reset && b2World_IsValid(persist.world) &&
                   persist.dyn_hash == dyn_hash && persist.dyn_ids.size() == dyn_idx.size() &&
                   shape_dims_match(bodies, dyn_idx, persist.dyn_dims) &&
                   joints_match(joints, persist.cached_joints);
  if (reuse_dyn) {
    int jumped_dyn = 0;
    for (const int k : dyn_idx.index_range()) {
      if (!b2Body_IsValid(persist.dyn_ids[k])) {
        reuse_dyn = false;
        break;
      }
      if (state_from_input && sp.step_index < 0) {
        const int i = dyn_idx[k];
        if (k >= persist.dyn_out_pos.size() ||
            state_pose_differs(bodies[i].position,
                               bodies[i].rotation,
                               persist.dyn_out_pos[k],
                               persist.dyn_out_rot[k]))
        {
          jumped_dyn++;
        }
      }
    }
    if (reuse_dyn && state_from_input && sp.step_index < 0 && !dyn_idx.is_empty() &&
        jumped_dyn * 2 > dyn_idx.size())
    {
      reuse_dyn = false;
    }
  }

  b2WorldId world = persist.world;
  bool reuse_obs = false;
  if (!reuse_dyn) {
    persist_2d_reset(persist);
    b2WorldDef world_def = b2DefaultWorldDef();
    world_def.workerCount = 1;
    world_def.enableSleep = sp.allow_sleeping;
    world_def.enableContinuous = true;
    world_def.contactHertz = math::clamp(sp.contact_hertz, 5.0f, 120.0f);
    world_def.contactDampingRatio = math::clamp(sp.contact_damping, 0.1f, 10.0f);
    world_def.restitutionThreshold = 1.0f;
    world_def.gravity = g2;
    world = b2CreateWorld(&world_def);
    if (!b2World_IsValid(world)) {
      r_error = "Box2D CreateWorld failed";
      return false;
    }
    persist.world = world;
    persist.dyn_ids.reserve(dyn_idx.size());
    persist.obs_ids.reserve(obs_idx.size());
    persist.dyn_dims.reserve(dyn_idx.size());
    persist.obs_dims.reserve(obs_idx.size());
    for (const int i : bodies.index_range()) {
      const b2BodyId id = create_one_body_2d(world, bodies[i], plane, sp);
      if (bodies[i].body_type == 2) {
        persist.dyn_ids.append(id);
        persist.dyn_dims.append(dims_of(bodies[i]));
      }
      else {
        persist.obs_ids.append(id);
        persist.obs_dims.append(dims_of(bodies[i]));
      }
    }
    persist.cached_joints = Vector<JointRead>(joints);
    persist.drive_ids.resize(joints.size(), b2_nullJointId);
    persist.dyn_hash = dyn_hash;
    persist.obs_hash = obs_hash;
    reuse_obs = true;
  }
  else {
    world = persist.world;
    /* Updating world gravity alone does not wake bodies resting against a joint limit. */
    const b2Vec2 previous_gravity = b2World_GetGravity(world);
    const bool gravity_changed = previous_gravity.x != g2.x || previous_gravity.y != g2.y;
    b2World_SetGravity(world, g2);
    for (const int k : dyn_idx.index_range()) {
      if (gravity_changed && !b2Body_IsAwake(persist.dyn_ids[k])) {
        b2Body_SetAwake(persist.dyn_ids[k], true);
      }
      refresh_body_props_2d(persist.dyn_ids[k], bodies[dyn_idx[k]], persist.dyn_dims[k]);
    }
    reuse_obs = persist.obs_hash == obs_hash && persist.obs_ids.size() == obs_idx.size() &&
                shape_dims_match(bodies, obs_idx, persist.obs_dims);
    if (reuse_obs) {
      for (const b2BodyId id : persist.obs_ids) {
        if (!b2Body_IsValid(id)) {
          reuse_obs = false;
          break;
        }
      }
    }
    if (reuse_obs) {
      for (const int k : obs_idx.index_range()) {
        drive_or_snap_2d(persist.obs_ids[k], world, bodies[obs_idx[k]], plane, sp, h);
        refresh_body_props_2d(persist.obs_ids[k], bodies[obs_idx[k]], persist.obs_dims[k]);
      }
    }
    else {
      destroy_ids_2d(persist.obs_ids);
      persist.obs_ids.reserve(obs_idx.size());
      persist.obs_dims.clear();
      persist.obs_dims.reserve(obs_idx.size());
      for (const int i : obs_idx) {
        b2BodyId id = create_one_body_2d(world, bodies[i], plane, sp);
        if (bodies[i].body_type == 1 && bodies[i].has_prev) {
          drive_or_snap_2d(id, world, bodies[i], plane, sp, h);
        }
        persist.obs_ids.append(id);
        persist.obs_dims.append(dims_of(bodies[i]));
      }
      persist.obs_hash = obs_hash;
    }
  }

  Array<b2BodyId> body_ids(bodies.size());
  assemble_body_ids_2d(bodies, persist, body_ids);
  const bool create_all_joints = !reuse_dyn;
  const bool create_obs_joints = reuse_dyn && !reuse_obs;
  if (create_all_joints || create_obs_joints) {
  /* World body for Revolute (single body + world Anchor). */
  b2BodyId world_body = b2_nullBodyId;
  auto ensure_world_body = [&]() {
    if (b2Body_IsValid(world_body)) {
      return world_body;
    }
    b2BodyDef def = b2DefaultBodyDef();
    def.type = b2_staticBody;
    def.position = {0.0f, 0.0f};
    world_body = b2CreateBody(world, &def);
    return world_body;
  };

  auto to_b2_pos = [&](const float3 &p) -> b2Pos {
    return (plane == PlaneAxis::XY) ? b2Pos{p.x, p.y} : b2Pos{p.x, p.z};
  };
  auto to_b2_axis = [&](const float3 &v) -> b2Vec2 {
    b2Vec2 a = (plane == PlaneAxis::XY) ? b2Vec2{v.x, v.y} : b2Vec2{v.x, v.z};
    if (b2LengthSquared(a) < 1e-12f) {
      a = {1.0f, 0.0f};
    }
    return b2Normalize(a);
  };

  for (const int i : joints.index_range()) {
    const JointRead &j = joints[i];
    if (j.body_a < 0 || j.body_a >= bodies.size()) {
      continue;
    }
    if (j.body_b >= bodies.size() || j.body_b == j.body_a) {
      continue;
    }
    const bool use_world_b = (j.body_b < 0);
    if (create_obs_joints) {
      const bool a_obs = bodies[j.body_a].body_type != 2;
      const bool b_obs = !use_world_b && bodies[j.body_b].body_type != 2;
      if (!a_obs && !b_obs) {
        continue;
      }
    }
    b2BodyId bodyA = body_ids[j.body_a];
    b2BodyId bodyB = use_world_b ? ensure_world_body() : body_ids[j.body_b];
    if (!b2Body_IsValid(bodyA) || !b2Body_IsValid(bodyB)) {
      continue;
    }

    auto fill_base = [&](b2JointDef &base, const b2Vec2 localA, const b2Vec2 localB, const b2Rot qA, const b2Rot qB) {
      base.bodyIdA = bodyA;
      base.bodyIdB = bodyB;
      base.localFrameA.p = localA;
      base.localFrameA.q = qA;
      base.localFrameB.p = localB;
      base.localFrameB.q = qB;
      base.collideConnected = false;
    };

    if (j.joint_type == int(JointType::Distance)) {
      b2DistanceJointDef def = b2DefaultDistanceJointDef();
      const bool has_anchor2 = math::length_squared(j.anchor2) > 1.0e-12f;
      const b2Pos pa = has_anchor2 ? to_b2_pos(j.anchor) : b2Body_GetPosition(bodyA);
      const b2Pos pb = has_anchor2 ?
                           to_b2_pos(j.anchor2) :
                           ((use_world_b || math::length_squared(j.anchor) > 1.0e-12f) ?
                                to_b2_pos(j.anchor) :
                                b2Body_GetPosition(bodyB));
      const float dx = float(pb.x - pa.x);
      const float dy = float(pb.y - pa.y);
      const float cur_dist = math::max(math::sqrt(dx * dx + dy * dy), 1e-4f);
      if (j.length > 0.0f) {
        def.length = j.length;
      }
      else if (j.max_limit > 0.0f) {
        if (j.min_limit > 0.0f && std::fabs(j.max_limit - j.min_limit) < 1.0e-5f) {
          def.length = j.max_limit;
        }
        else {
          def.length = std::clamp(cur_dist, std::max(j.min_limit, 1.0e-4f), j.max_limit);
          def.enableLimit = true;
          def.minLength = std::max(j.min_limit, 1.0e-4f);
          def.maxLength = j.max_limit;
        }
      }
      else if (j.min_limit > 0.0f) {
        def.length = j.min_limit;
      }
      else {
        def.length = cur_dist;
      }
      if (j.frequency > 0.0f) {
        def.enableSpring = true;
        def.hertz = j.frequency;
        def.dampingRatio = std::max(j.damping, 0.0f);
      }
      fill_base(def.base,
                b2Body_GetLocalPoint(bodyA, pa),
                b2Body_GetLocalPoint(bodyB, pb),
                b2Rot_identity,
                b2Rot_identity);
      b2CreateDistanceJoint(world, &def);
    }
    else if (j.joint_type == int(JointType::Weld)) {
      b2WeldJointDef def = b2DefaultWeldJointDef();
      const b2Pos pa = b2Body_GetPosition(bodyA);
      const b2Pos pb = use_world_b ? to_b2_pos(j.anchor) : b2Body_GetPosition(bodyB);
      const b2Pos mid = use_world_b ? pb : b2Pos{0.5f * (pa.x + pb.x), 0.5f * (pa.y + pb.y)};
      fill_base(def.base,
                b2Body_GetLocalPoint(bodyA, mid),
                b2Body_GetLocalPoint(bodyB, mid),
                b2InvertRot(b2Body_GetRotation(bodyA)),
                b2InvertRot(b2Body_GetRotation(bodyB)));
      b2CreateWeldJoint(world, &def);
    }
    else if (j.joint_type == int(JointType::Prismatic)) {
      b2PrismaticJointDef def = b2DefaultPrismaticJointDef();
      const b2Vec2 axis = to_b2_axis(j.axis);
      const b2Vec2 axis_a = b2Body_GetLocalVector(bodyA, axis);
      const b2Vec2 axis_b = b2Body_GetLocalVector(bodyB, axis);
      const b2Rot qA = (b2LengthSquared(axis_a) > 1e-12f) ?
                           b2MakeRotFromUnitVector(b2Normalize(axis_a)) :
                           b2Rot_identity;
      const b2Rot qB = (b2LengthSquared(axis_b) > 1e-12f) ?
                           b2MakeRotFromUnitVector(b2Normalize(axis_b)) :
                           b2Rot_identity;
      const b2Pos pa = b2Body_GetPosition(bodyA);
      fill_base(def.base, {0.0f, 0.0f}, b2Body_GetLocalPoint(bodyB, pa), qA, qB);
      if (j.max_limit > j.min_limit) {
        def.enableLimit = true;
        def.lowerTranslation = j.min_limit;
        def.upperTranslation = j.max_limit;
      }
      persist.drive_ids[i] = b2CreatePrismaticJoint(world, &def);
      persist.cached_joints[i].drive = {};
    }
    else {
      b2RevoluteJointDef def = b2DefaultRevoluteJointDef();
      const b2Pos anchor = to_b2_pos(j.anchor);
      fill_base(def.base,
                b2Body_GetLocalPoint(bodyA, anchor),
                b2Body_GetLocalPoint(bodyB, anchor),
                b2InvertRot(b2Body_GetRotation(bodyA)),
                b2InvertRot(b2Body_GetRotation(bodyB)));
      if (j.max_limit > j.min_limit) {
        def.enableLimit = true;
        def.lowerAngle = j.min_limit;
        def.upperAngle = j.max_limit;
      }
      persist.drive_ids[i] = b2CreateRevoluteJoint(world, &def);
      persist.cached_joints[i].drive = {};
    }
  }
  } /* create joints */

  if (state_from_input && reuse_dyn) {
    /* Per-body pose or velocity edit inside the Simulation Zone: update only that body. */
    for (const int k : dyn_idx.index_range()) {
      const BodyRead &src = bodies[dyn_idx[k]];
      if (k >= persist.dyn_out_pos.size() || !b2Body_IsValid(persist.dyn_ids[k])) {
        continue;
      }
      const bool moved = state_pose_differs(
          src.position, src.rotation, persist.dyn_out_pos[k], persist.dyn_out_rot[k]);
      const bool vel_changed =
          state_vec_differs(src.velocity, persist.dyn_out_vel[k]) ||
          state_vec_differs(src.angular_velocity, persist.dyn_out_ang[k]);
      if (moved) {
        const b2WorldTransform xf = world_tf_2d(src.position, src.rotation, plane);
        b2Body_SetTransform(persist.dyn_ids[k], xf.p, xf.q);
      }
      if (vel_changed || moved) {
        const b2Vec2 v = (plane == PlaneAxis::XY) ? b2Vec2{src.velocity.x, src.velocity.y} :
                                                    b2Vec2{src.velocity.x, src.velocity.z};
        b2Body_SetLinearVelocity(persist.dyn_ids[k], v);
        b2Body_SetAngularVelocity(persist.dyn_ids[k],
                                  plane_omega_of(src.angular_velocity, plane));
        b2Body_SetAwake(persist.dyn_ids[k], true);
      }
    }
  }

  Array<bool> force_changed_2d(dyn_idx.size(), false);
  if (persist.has_last_force && persist.dyn_last_force.size() == dyn_idx.size()) {
    for (const int k : dyn_idx.index_range()) {
      const BodyRead &src = bodies[dyn_idx[k]];
      force_changed_2d[k] = state_vec_differs(src.force, persist.dyn_last_force[k]) ||
                            state_vec_differs(src.torque, persist.dyn_last_torque[k]);
    }
  }

  const float step_h = h / float(outer_steps);
  for (int s = 0; s < outer_steps; s++) {
    for (const int i : joints.index_range()) {
      const JointDrive &drive = joints[i].drive;
      JointDrive &previous = persist.cached_joints[i].drive;
      const bool changed = !(drive == previous);
      if (!changed && drive.mode == 0) {
        continue;
      }
      const b2JointId id = persist.drive_ids[i];
      if (!b2Joint_IsValid(id)) {
        continue;
      }
      if (joints[i].joint_type == int(JointType::Revolute)) {
        b2RevoluteJoint_EnableMotor(id, drive.mode != 0);
        b2RevoluteJoint_SetMaxMotorTorque(id, drive.force);
        const float angle = b2RevoluteJoint_GetAngle(id);
        b2RevoluteJoint_SetMotorSpeed(id, joints[i].motor_speed(angle, step_h));
      }
      else {
        b2PrismaticJoint_EnableMotor(id, drive.mode != 0);
        b2PrismaticJoint_SetMaxMotorForce(id, drive.force);
        const float offset = b2PrismaticJoint_GetTranslation(id);
        b2PrismaticJoint_SetMotorSpeed(id, joints[i].motor_speed(offset, step_h));
      }
      if (changed) {
        b2Joint_WakeBodies(id);
        previous = drive;
      }
    }
    for (const int k : dyn_idx.index_range()) {
      const b2BodyId id = persist.dyn_ids[k];
      if (!b2Body_IsValid(id)) {
        continue;
      }
      const BodyRead &src = bodies[dyn_idx[k]];
      const bool wake = (s == 0 && force_changed_2d[k]);
      if (math::length_squared(src.force) > 1e-12f) {
        const b2Vec2 f2 = (plane == PlaneAxis::XY) ? b2Vec2{src.force.x, src.force.y} :
                                                     b2Vec2{src.force.x, src.force.z};
        b2Body_ApplyForceToCenter(id, f2, wake);
      }
      const float tz = (plane == PlaneAxis::XY) ? src.torque.z : src.torque.y;
      if (std::fabs(tz) > 1e-12f) {
        b2Body_ApplyTorque(id, tz, wake);
      }
    }
    b2World_Step(world, step_h, tgs_substeps);
  }
  persist.dyn_last_force.resize(dyn_idx.size());
  persist.dyn_last_torque.resize(dyn_idx.size());
  for (const int k : dyn_idx.index_range()) {
    persist.dyn_last_force[k] = bodies[dyn_idx[k]].force;
    persist.dyn_last_torque[k] = bodies[dyn_idx[k]].torque;
  }
  persist.has_last_force = true;

  persist.last_step_index = sp.step_index;
  r_stats.substeps_run = outer_steps * tgs_substeps;
  for (const b2BodyId id : persist.dyn_ids) {
    if (b2Body_IsValid(id)) {
      if (b2Body_IsAwake(id)) {
        r_stats.active_bodies++;
      }
      else {
        r_stats.sleeping_bodies++;
      }
    }
  }

  for (const int i : bodies.index_range()) {
    if (i >= body_ids.size() || !b2Body_IsValid(body_ids[i])) {
      r_positions[i] = bodies[i].position;
      r_velocities[i] = bodies[i].velocity;
      r_ang_z[i] = plane_omega_of(bodies[i].angular_velocity, plane);
      r_rotations[i] = bodies[i].rotation;
      r_masses[i] = 0.0f;
      continue;
    }
    const b2BodyId body = body_ids[i];
    const b2Pos pos = b2Body_GetPosition(body);
    const b2Vec2 vel = b2Body_GetLinearVelocity(body);
    const float ang = b2Body_GetAngularVelocity(body);
    const float angle = b2Rot_GetAngle(b2Body_GetRotation(body));
    const BodyRead &src = bodies[i];
    r_masses[i] = (src.body_type == 2) ? b2Body_GetMass(body) : 0.0f;
    /* Publish the final integrated pose even on the transition to sleep. */
    if (src.graph_driven || src.body_type != 2) {
      r_positions[i] = src.position;
      r_rotations[i] = src.rotation;
      if (plane == PlaneAxis::XY) {
        r_velocities[i] = float3(vel.x, vel.y, 0.0f);
      }
      else {
        r_velocities[i] = float3(vel.x, 0.0f, vel.y);
      }
      r_ang_z[i] = ang;
      continue;
    }
    if (plane == PlaneAxis::XY) {
      r_positions[i] = float3(float(pos.x), float(pos.y), src.position.z);
      r_velocities[i] = float3(vel.x, vel.y, 0.0f);
    }
    else {
      r_positions[i] = float3(float(pos.x), src.position.y, float(pos.y));
      r_velocities[i] = float3(vel.x, 0.0f, vel.y);
    }
    r_ang_z[i] = ang;
    if (plane == PlaneAxis::XY) {
      r_rotations[i] = math::to_quaternion(math::EulerXYZ(0.0f, 0.0f, angle));
    }
    else {
      r_rotations[i] = math::to_quaternion(math::EulerXYZ(0.0f, angle, 0.0f));
    }
  }

  persist.dyn_out_pos.resize(dyn_idx.size());
  persist.dyn_out_rot.resize(dyn_idx.size());
  persist.dyn_out_vel.resize(dyn_idx.size());
  persist.dyn_out_ang.resize(dyn_idx.size());
  for (const int k : dyn_idx.index_range()) {
    const int i = dyn_idx[k];
    persist.dyn_out_pos[k] = r_positions[i];
    persist.dyn_out_rot[k] = r_rotations[i];
    persist.dyn_out_vel[k] = r_velocities[i];
    persist.dyn_out_ang[k] = (plane == PlaneAxis::XY) ? float3(0.0f, 0.0f, r_ang_z[i]) :
                                                        float3(0.0f, r_ang_z[i], 0.0f);
  }

  /* Keep the world: contact warm-starting is what makes stacks settle. */
  return true;
}

#endif /* WITH_BOX2D */

#if defined(WITH_BOX3D)

#ifndef B3_MAX_HULL_VERTICES
#  define B3_MAX_HULL_VERTICES 128
#endif

static void subsample_points(const Span<float3> src, const int max_count, Vector<float3> &dst)
{
  dst.clear();
  if (src.size() <= max_count) {
    dst.extend(src);
    return;
  }

  if (const std::optional<Bounds<float3>> bounds = bounds::min_max(src)) {
    const float3 ext = bounds->size();
    const int axis = (ext.x >= ext.y && ext.x >= ext.z) ? 0 : (ext.y >= ext.z) ? 1 : 2;
    float min_v = src[0][axis];
    float max_v = min_v;
    int min_i = 0;
    int max_i = 0;
    for (const int i : src.index_range()) {
      if (src[i][axis] < min_v) {
        min_v = src[i][axis];
        min_i = i;
      }
      if (src[i][axis] > max_v) {
        max_v = src[i][axis];
        max_i = i;
      }
    }
    dst.append(src[min_i]);
    if (max_i != min_i) {
      dst.append(src[max_i]);
    }
  }
  else {
    dst.append(src[0]);
  }

  Array<float> min_dist(src.size(), std::numeric_limits<float>::max());
  auto refresh = [&](const float3 &p) {
    for (const int i : src.index_range()) {
      min_dist[i] = math::min(min_dist[i], math::distance_squared(src[i], p));
    }
  };
  for (const float3 &p : dst) {
    refresh(p);
  }
  while (dst.size() < max_count) {
    int best = 0;
    float best_d = -1.0f;
    for (const int i : src.index_range()) {
      if (min_dist[i] > best_d) {
        best_d = min_dist[i];
        best = i;
      }
    }
    if (best_d <= 1e-16f) {
      break;
    }
    dst.append(src[best]);
    refresh(src[best]);
  }
}

/** Convex hull of `verts`. Fallback is the AABB of those verts — never the body-wide box. */
static void attach_hull_3d(const b3BodyId body,
                           b3ShapeDef &shape_def,
                           const Span<float3> verts,
                           const float3 shape_size)
{
  Vector<float3> sampled;
  const Span<float3> use = [&]() -> Span<float3> {
    if (verts.size() > B3_MAX_HULL_VERTICES) {
      subsample_points(verts, B3_MAX_HULL_VERTICES, sampled);
      return sampled;
    }
    return verts;
  }();

  if (use.size() >= 4) {
    Array<b3Vec3> pts(use.size());
    for (const int i : use.index_range()) {
      pts[i] = {use[i].x, use[i].y, use[i].z};
    }
    b3HullData *hull = b3CreateHull(pts.data(), int(pts.size()), int(pts.size()));
    if (hull) {
      b3CreateHullShape(body, &shape_def, hull);
      b3DestroyHull(hull);
      return;
    }
  }

  float3 half = math::max(shape_size, float3(1e-5f));
  float3 center(0.0f);
  if (!verts.is_empty()) {
    if (const std::optional<Bounds<float3>> bounds = bounds::min_max(verts)) {
      center = bounds->center();
      half = math::max(bounds->size() * 0.5f, float3(1e-5f));
    }
  }
  b3BoxHull box = b3MakeOffsetBoxHull(
      math::max(half.x, 1e-5f),
      math::max(half.y, 1e-5f),
      math::max(half.z, 1e-5f),
      {center.x, center.y, center.z});
  b3CreateHullShape(body, &shape_def, &box.base);
}

static bool attach_triangle_mesh_3d(const b3BodyId body,
                                    b3ShapeDef &shape_def,
                                    const BodyRead &src,
                                    Vector<b3MeshData *> &r_owned_meshes)
{
  Array<b3Vec3> verts(src.local_mesh_verts.size());
  for (const int i : src.local_mesh_verts.index_range()) {
    verts[i] = {src.local_mesh_verts[i].x, src.local_mesh_verts[i].y, src.local_mesh_verts[i].z};
  }
  Array<int32_t> indices(src.mesh_tri_indices.size());
  for (const int i : src.mesh_tri_indices.index_range()) {
    indices[i] = int32_t(src.mesh_tri_indices[i]);
  }
  b3MeshDef def{};
  def.vertices = verts.data();
  def.indices = indices.data();
  def.materialIndices = nullptr;
  /* Don't weld: small / high-detail meshes were collapsing into nothing. */
  def.weldTolerance = 0.0f;
  def.vertexCount = int(verts.size());
  def.triangleCount = int(indices.size() / 3);
  def.weldVertices = false;
  def.useMedianSplit = false;
  def.identifyEdges = true;
  b3MeshData *mesh = b3CreateMesh(&def, nullptr, 0);
  if (!mesh) {
    return false;
  }
  const b3ShapeId shape_id = b3CreateMeshShape(body, &shape_def, mesh, {1.0f, 1.0f, 1.0f});
  if (b3Shape_IsValid(shape_id)) {
    r_owned_meshes.append(mesh);
    return true;
  }
  b3DestroyMesh(mesh);
  return false;
}

static void attach_shape_3d(const b3BodyId body,
                            const BodyRead &src,
                            Vector<b3MeshData *> &r_owned_meshes)
{
  b3ShapeDef shape_def = b3DefaultShapeDef();
  shape_def.density = (src.body_type == 2) ? math::max(src.density, 1e-3f) : 0.0f;
  shape_def.baseMaterial.friction = src.friction;
  shape_def.baseMaterial.restitution = src.restitution;

  if (src.shape_type == int(ShapeType::Compound) && !src.island_verts.is_empty()) {
    for (const Vector<float3> &island : src.island_verts) {
      attach_hull_3d(body, shape_def, island, src.shape_size);
    }
    return;
  }

  /* Triangle mesh: Box3D only generates mesh contacts on static bodies. */
  if (src.shape_type == int(ShapeType::TriangleMesh) && src.mesh_tri_indices.size() >= 3 &&
      src.local_mesh_verts.size() >= 3)
  {
    if (src.body_type == 0) {
      if (attach_triangle_mesh_3d(body, shape_def, src, r_owned_meshes)) {
        return;
      }
    }
    if (!src.island_verts.is_empty()) {
      for (const Vector<float3> &island : src.island_verts) {
        attach_hull_3d(body, shape_def, island, src.shape_size);
      }
      return;
    }
    if (!src.local_mesh_verts.is_empty()) {
      attach_hull_3d(body, shape_def, src.local_mesh_verts, src.shape_size);
      return;
    }
  }

  if (src.shape_type == int(ShapeType::Compound)) {
    /* Fallback to single local mesh hull or box if a Compound body has no disconnected islands,
     * so it never becomes a zero-collider ghost body. */
    if (!src.local_mesh_verts.is_empty()) {
      attach_hull_3d(body, shape_def, src.local_mesh_verts, src.shape_size);
    }
    else {
      const float3 half = math::max(src.shape_size, float3(0.002f));
      b3BoxHull box = b3MakeBoxHull(half.x, half.y, half.z);
      b3CreateHullShape(body, &shape_def, &box.base);
    }
    return;
  }

  if (src.shape_type == int(ShapeType::ConvexHull)) {
    if (!src.local_mesh_verts.is_empty()) {
      attach_hull_3d(body, shape_def, src.local_mesh_verts, src.shape_size);
      return;
    }
  }

  if (ELEM(src.shape_type, int(ShapeType::Box), int(ShapeType::BoundingBox))) {
    /* Always build a true box hull (never pass curved mesh verts to b3CreateHull).
     * Pad paper-thin static floors (e.g. Blender Grid with Z=0) downward by 5 mm so the top
     * surface stays flush at Z=0 while preventing thin-plane tunneling. */
    float3 half = math::max(src.shape_size, float3(1e-5f));
    float3 center(0.0f);
    if (!src.local_mesh_verts.is_empty()) {
      if (const std::optional<Bounds<float3>> bounds = bounds::min_max(
              src.local_mesh_verts.as_span()))
      {
        center = bounds->center();
        half = math::max(bounds->size() * 0.5f, float3(1e-5f));
      }
    }
    constexpr float k_min_half = 0.005f;
    if (half.z < k_min_half) {
      if (src.body_type == 0) {
        center.z -= (k_min_half - half.z);
      }
      half.z = k_min_half;
    }
    half.x = math::max(half.x, 0.002f);
    half.y = math::max(half.y, 0.002f);
    b3BoxHull box = b3MakeOffsetBoxHull(
        half.x, half.y, half.z, {center.x, center.y, center.z});
    b3CreateHullShape(body, &shape_def, &box.base);
  }
  else if (src.shape_type == int(ShapeType::Plane)) {
    b3BoxHull box = b3MakeOffsetBoxHull(500.0f, 500.0f, 0.5f, {0.0f, 0.0f, -0.5f});
    b3CreateHullShape(body, &shape_def, &box.base);
  }
  else if (ELEM(src.shape_type, int(ShapeType::Capsule), int(ShapeType::TaperedCapsule))) {
    shape_def.baseMaterial.rollingResistance = 0.03f;
    const float r_bot = math::max(src.shape_size.x, 1e-4f);
    const float r_top = (src.shape_type == int(ShapeType::TaperedCapsule) &&
                         src.radius_top > 1e-4f) ?
                            src.radius_top :
                            r_bot;
    if (std::fabs(r_top - r_bot) > 1e-4f) {
      const float half_total = math::max(src.shape_size.y, math::max(r_bot, r_top));
      const float half_cyl = math::max(half_total - 0.5f * (r_bot + r_top), 1e-4f);
      constexpr int k_sides = 16;
      constexpr float k_two_pi = 6.28318530717958647692f;
      b3Vec3 pts[k_sides * 2 + 2];
      for (int k = 0; k < k_sides; k++) {
        const float ang = (k_two_pi * float(k)) / float(k_sides);
        const float c = std::cos(ang);
        const float s = std::sin(ang);
        pts[k] = {r_bot * c, r_bot * s, -half_cyl};
        pts[k_sides + k] = {r_top * c, r_top * s, half_cyl};
      }
      pts[k_sides * 2] = {0.0f, 0.0f, -(half_cyl + r_bot)};
      pts[k_sides * 2 + 1] = {0.0f, 0.0f, half_cyl + r_top};
      b3HullData *hull = b3CreateHull(pts, k_sides * 2 + 2, k_sides * 2 + 2);
      if (hull) {
        b3CreateHullShape(body, &shape_def, hull);
        b3DestroyHull(hull);
        return;
      }
    }
    b3Capsule cap{};
    const float half_total = math::max(src.shape_size.y, r_bot);
    const float half_cyl = math::max(half_total - r_bot, 0.0f);
    /* Z-up capsule matching Jolt & RBD Set Rigid Body conventions. */
    cap.center1 = {0.0f, 0.0f, -half_cyl};
    cap.center2 = {0.0f, 0.0f, half_cyl};
    cap.radius = r_bot;
    b3CreateCapsuleShape(body, &shape_def, &cap);
  }
  else if (ELEM(src.shape_type, int(ShapeType::Cylinder), int(ShapeType::TaperedCylinder))) {
    shape_def.baseMaterial.rollingResistance = 0.03f;
    const float r_bot = math::max(src.shape_size.x, 1e-4f);
    const float r_top = (src.shape_type == int(ShapeType::TaperedCylinder) &&
                         src.radius_top > 1e-4f) ?
                            src.radius_top :
                            r_bot;
    const float hh = math::max(src.shape_size.y, 1e-4f);
    constexpr int k_sides = 16;
    constexpr float k_two_pi = 6.28318530717958647692f;
    b3Vec3 pts[k_sides * 2];
    for (int k = 0; k < k_sides; k++) {
      const float ang = (k_two_pi * float(k)) / float(k_sides);
      const float c = std::cos(ang);
      const float s = std::sin(ang);
      pts[k] = {r_bot * c, r_bot * s, -hh};
      pts[k_sides + k] = {r_top * c, r_top * s, hh};
    }
    b3HullData *hull = b3CreateHull(pts, k_sides * 2, k_sides * 2);
    if (hull) {
      b3CreateHullShape(body, &shape_def, hull);
      b3DestroyHull(hull);
    }
    else {
      const float r_max = math::max(r_bot, r_top);
      b3BoxHull box = b3MakeBoxHull(r_max, r_max, hh);
      b3CreateHullShape(body, &shape_def, &box.base);
    }
  }
  else {
    shape_def.baseMaterial.rollingResistance = 0.03f;
    b3Sphere sphere{};
    sphere.center = {0.0f, 0.0f, 0.0f};
    sphere.radius = math::max(src.shape_size.x, 1e-5f);
    b3CreateSphereShape(body, &shape_def, &sphere);
  }
}

static b3WorldTransform world_tf_3d(const BodyRead &src)
{
  b3WorldTransform xf{};
  xf.p = {src.position.x, src.position.y, src.position.z};
  xf.q = {{src.rotation.x, src.rotation.y, src.rotation.z}, src.rotation.w};
  return xf;
}

static b3BodyId create_one_body_3d(const b3WorldId world,
                                   const BodyRead &src,
                                   const BoxStepParams &sp,
                                   Vector<b3MeshData *> &r_meshes)
{
  b3BodyDef def = b3DefaultBodyDef();
  def.type = (src.body_type == 0) ? b3_staticBody :
             (src.body_type == 1) ? b3_kinematicBody :
                                    b3_dynamicBody;
  /* Bullets must be opt-in: always-bullet breaks warm-starting and causes resting drift. */
  def.isBullet = (def.type == b3_dynamicBody) && (src.ccd || sp.global_ccd);
  /* A parked kinematic must not keep the entire contact island awake. */
  def.enableSleep = sp.allow_sleeping && (def.type != b3_staticBody);
  def.sleepThreshold = math::max(sp.sleep_threshold, 1e-4f);
  def.linearDamping = math::max(src.linear_damping, 0.0f);
  def.angularDamping = math::max(src.angular_damping, 0.0f);
  def.isAwake = true;
  const float3 init_pos = (src.body_type == 1 && src.has_prev) ? src.prev_position : src.position;
  const math::Quaternion init_rot =
      (src.body_type == 1 && src.has_prev) ? src.prev_rotation : src.rotation;
  def.position = {init_pos.x, init_pos.y, init_pos.z};
  def.linearVelocity = {src.velocity.x, src.velocity.y, src.velocity.z};
  def.angularVelocity = {src.angular_velocity.x, src.angular_velocity.y, src.angular_velocity.z};
  def.rotation = {{init_rot.x, init_rot.y, init_rot.z}, init_rot.w};
  const b3BodyId id = b3CreateBody(world, &def);
  if (b3Body_IsValid(id)) {
    attach_shape_3d(id, src, r_meshes);
  }
  return id;
}

static void destroy_meshes_3d(Vector<b3MeshData *> &meshes)
{
  for (b3MeshData *mesh : meshes) {
    if (mesh) {
      b3DestroyMesh(mesh);
    }
  }
  meshes.clear();
}

static void drive_or_snap_3d(b3BodyId &id,
                             const b3WorldId world,
                             const BodyRead &src,
                             const BoxStepParams &sp,
                             Vector<b3MeshData *> &r_meshes,
                             const float h)
{
  if (!b3Body_IsValid(id) || src.body_type == 2) {
    return;
  }
  const b3WorldTransform target = world_tf_3d(src);
  if (src.body_type == 1) {
    if (b3Body_GetType(id) != b3_kinematicBody) {
      b3Body_SetType(id, b3_kinematicBody);
    }
    if (src.has_prev) {
      const b3Pos prev_p = {src.prev_position.x, src.prev_position.y, src.prev_position.z};
      const b3Quat prev_q = {
          {src.prev_rotation.x, src.prev_rotation.y, src.prev_rotation.z}, src.prev_rotation.w};
      const b3Pos cur_p = b3Body_GetPosition(id);
      const float3 pd(
          float(prev_p.x - cur_p.x), float(prev_p.y - cur_p.y), float(prev_p.z - cur_p.z));
      const b3Quat cq = b3Body_GetRotation(id);
      const float pqdot = cq.s * prev_q.s + cq.v.x * prev_q.v.x + cq.v.y * prev_q.v.y +
                          cq.v.z * prev_q.v.z;
      if (math::length_squared(pd) > 1.0e-6f || (1.0f - math::abs(pqdot)) > 1.0e-5f) {
        b3Body_SetTransform(id, prev_p, prev_q);
      }
    }
    const b3Pos pp = b3Body_GetPosition(id);
    const float3 d(float(target.p.x - pp.x), float(target.p.y - pp.y), float(target.p.z - pp.z));
    const b3Quat q = b3Body_GetRotation(id);
    const float qdot = q.s * target.q.s + q.v.x * target.q.v.x + q.v.y * target.q.v.y +
                       q.v.z * target.q.v.z;
    if (math::length_squared(d) < 1.0e-10f && (1.0f - math::abs(qdot)) < 1.0e-7f) {
      b3Body_SetLinearVelocity(id, b3Vec3{0.0f, 0.0f, 0.0f});
      b3Body_SetAngularVelocity(id, b3Vec3{0.0f, 0.0f, 0.0f});
      return;
    }
    /* SetTargetTransform alone ignores slow targets on a sleeping body. */
    if (!b3Body_IsAwake(id)) {
      b3Body_SetAwake(id, true);
    }
    b3Body_SetTargetTransform(id, target, h, true);
    return;
  }
  const b3Pos pp = b3Body_GetPosition(id);
  const float3 d(float(target.p.x - pp.x), float(target.p.y - pp.y), float(target.p.z - pp.z));
  const b3Quat q = b3Body_GetRotation(id);
  const float qdot = q.s * target.q.s + q.v.x * target.q.v.x + q.v.y * target.q.v.y +
                     q.v.z * target.q.v.z;
  constexpr float pos_eps2 = 1.0e-6f;
  if (math::length_squared(d) <= pos_eps2 && (1.0f - math::abs(qdot)) <= 5.0e-7f) {
    if (b3Body_GetType(id) != b3_staticBody) {
      b3Body_SetType(id, b3_staticBody);
    }
    return;
  }
  b3DestroyBody(id);
  id = create_one_body_3d(world, src, sp, r_meshes);
}

static void destroy_ids_3d(Vector<b3BodyId> &ids)
{
  for (const b3BodyId id : ids) {
    if (b3Body_IsValid(id)) {
      b3DestroyBody(id);
    }
  }
  ids.clear();
}

struct Persist3D {
  b3WorldId world = b3_nullWorldId;
  /** What the last step wrote for each dynamic body (Simulation Zone state check). */
  Vector<float3> dyn_out_pos;
  Vector<math::Quaternion> dyn_out_rot;
  Vector<float3> dyn_out_vel;
  Vector<float3> dyn_out_ang;
  Vector<float3> dyn_last_force;
  Vector<float3> dyn_last_torque;
  bool has_last_force = false;
  Vector<b3BodyId> dyn_ids;
  Vector<b3BodyId> obs_ids;
  Vector<CachedShapeDims> dyn_dims;
  Vector<CachedShapeDims> obs_dims;
  Vector<JointRead> cached_joints;
  Vector<b3JointId> drive_ids;
  Vector<b3MeshData *> dyn_meshes;
  Vector<b3MeshData *> obs_meshes;
  uint64_t dyn_hash = 0;
  uint64_t obs_hash = 0;
  int last_step_index = -1;
};

static Map<std::string, Persist3D> &persist_3d_map()
{
  static Map<std::string, Persist3D> map;
  return map;
}

static void persist_3d_reset(Persist3D &p)
{
  if (b3World_IsValid(p.world)) {
    b3DestroyWorld(p.world);
  }
  p.world = b3_nullWorldId;
  p.dyn_out_pos.clear();
  p.dyn_out_rot.clear();
  p.dyn_out_vel.clear();
  p.dyn_out_ang.clear();
  p.dyn_last_force.clear();
  p.dyn_last_torque.clear();
  p.has_last_force = false;
  p.dyn_ids.clear();
  p.obs_ids.clear();
  p.dyn_dims.clear();
  p.obs_dims.clear();
  p.cached_joints.clear();
  p.drive_ids.clear();
  destroy_meshes_3d(p.dyn_meshes);
  destroy_meshes_3d(p.obs_meshes);
  p.dyn_hash = 0;
  p.obs_hash = 0;
  p.last_step_index = -1;
}

static void refresh_body_props_3d(const b3BodyId id,
                                  const BodyRead &src,
                                  CachedShapeDims &cache)
{
  if (!b3Body_IsValid(id)) {
    return;
  }
  const float fric = math::max(src.friction, 0.0f);
  const float rest = math::max(src.restitution, 0.0f);
  if (std::fabs(fric - cache.friction) > 1.0e-5f || std::fabs(rest - cache.restitution) > 1.0e-5f)
  {
    const int n_shapes = b3Body_GetShapeCount(id);
    if (n_shapes > 0) {
      Array<b3ShapeId> shapes(n_shapes);
      const int got = b3Body_GetShapes(id, shapes.data(), n_shapes);
      for (int s = 0; s < got; s++) {
        if (b3Shape_IsValid(shapes[s])) {
          b3Shape_SetFriction(shapes[s], fric);
          b3Shape_SetRestitution(shapes[s], rest);
        }
      }
    }
    cache.friction = fric;
    cache.restitution = rest;
  }
  if (src.body_type != 0) {
    const float ld = math::max(src.linear_damping, 0.0f);
    const float ad = math::max(src.angular_damping, 0.0f);
    if (std::fabs(ld - cache.linear_damping) > 1.0e-5f) {
      b3Body_SetLinearDamping(id, ld);
      cache.linear_damping = ld;
    }
    if (std::fabs(ad - cache.angular_damping) > 1.0e-5f) {
      b3Body_SetAngularDamping(id, ad);
      cache.angular_damping = ad;
    }
  }
}

static void assemble_body_ids_3d(const Span<BodyRead> bodies,
                                 const Persist3D &p,
                                 MutableSpan<b3BodyId> out)
{
  int di = 0;
  int oi = 0;
  for (const int i : bodies.index_range()) {
    if (bodies[i].body_type == 2) {
      out[i] = (di < p.dyn_ids.size()) ? p.dyn_ids[di++] : b3_nullBodyId;
    }
    else {
      out[i] = (oi < p.obs_ids.size()) ? p.obs_ids[oi++] : b3_nullBodyId;
    }
  }
}

static bool step_box3d(const Span<BodyRead> bodies,
                       const Span<JointRead> joints,
                       const float3 gravity,
                       const float dt,
                       const int substeps,
                       const StringRef cache_ns,
                       const bool state_from_input,
                       const BoxStepParams &sp,
                       MutableSpan<float3> r_positions,
                       MutableSpan<float3> r_velocities,
                       MutableSpan<float3> r_ang,
                       MutableSpan<math::Quaternion> r_rotations,
                       MutableSpan<float> r_masses,
                       BoxStepStats &r_stats,
                       std::string &r_error)
{
  r_stats = {};
  if (bodies.is_empty()) {
    r_error = "No bodies";
    return false;
  }
  if (dt <= 0.0f) {
    if (sp.force_reset || sp.step_index == 0 || sp.step_index < 0) {
      std::lock_guard<std::mutex> lock(deformable_solver::box3d_engine_mutex());
      persist_3d_reset(persist_3d_map().lookup_or_add_default(std::string(cache_ns)));
    }
    for (const int i : bodies.index_range()) {
      r_positions[i] = bodies[i].position;
      r_velocities[i] = bodies[i].velocity;
      r_ang[i] = bodies[i].angular_velocity;
      r_rotations[i] = bodies[i].rotation;
      r_masses[i] = (bodies[i].body_type == 2) ?
                        math::max(bodies[i].density * 8.0f * bodies[i].shape_size.x *
                                      bodies[i].shape_size.y * bodies[i].shape_size.z,
                                  1.0e-3f) :
                        0.0f;
    }
    return true;
  }

  /* b3_worlds[] is process-global; same race as Box2D under parallel GN eval. */
  std::lock_guard<std::mutex> lock(deformable_solver::box3d_engine_mutex());
  /* Keep each b3World_Step <= 1/60s and use TGS subStepCount (4..24) for crisp, drift-free stacks. */
  const float h = dt;
  const int outer_steps = math::clamp(int(std::ceil(double(dt) * 60.0 - 1.0e-4)), 1, 8);
  const int tgs_substeps = math::clamp(substeps, 4, 24);
  const b3Vec3 g3 = {gravity.x, gravity.y, gravity.z};

  const std::string ns(cache_ns);
  Persist3D &persist = persist_3d_map().lookup_or_add_default(ns);
  Vector<int> dyn_idx;
  Vector<int> obs_idx;
  collect_dyn_obs(bodies, dyn_idx, obs_idx);
  const uint64_t dyn_hash = hash_body_indices(bodies, dyn_idx) ^ joints_layout_hash(joints);
  const uint64_t obs_hash = hash_body_indices(bodies, obs_idx);

  const bool bundle_reset =
      sp.force_reset || (sp.step_index == 0) ||
      (sp.step_index > 0 && persist.last_step_index >= 0 &&
       sp.step_index != persist.last_step_index + 1);

  bool reuse_dyn = !bundle_reset && b3World_IsValid(persist.world) &&
                   persist.dyn_hash == dyn_hash && persist.dyn_ids.size() == dyn_idx.size() &&
                   shape_dims_match(bodies, dyn_idx, persist.dyn_dims) &&
                   joints_match(joints, persist.cached_joints);
  if (reuse_dyn) {
    int jumped_dyn = 0;
    for (const int k : dyn_idx.index_range()) {
      if (!b3Body_IsValid(persist.dyn_ids[k])) {
        reuse_dyn = false;
        break;
      }
      if (state_from_input && sp.step_index < 0) {
        const BodyRead &src = bodies[dyn_idx[k]];
        if (k >= persist.dyn_out_pos.size() ||
            state_pose_differs(
                src.position, src.rotation, persist.dyn_out_pos[k], persist.dyn_out_rot[k]))
        {
          jumped_dyn++;
        }
      }
    }
    if (reuse_dyn && state_from_input && sp.step_index < 0 && !dyn_idx.is_empty() &&
        jumped_dyn * 2 > dyn_idx.size())
    {
      reuse_dyn = false;
    }
  }

  b3WorldId world = persist.world;
  bool reuse_obs = false;
  if (!reuse_dyn) {
    persist_3d_reset(persist);
    b3WorldDef world_def = b3DefaultWorldDef();
    world_def.workerCount = 1;
    world_def.enableSleep = sp.allow_sleeping;
    world_def.enableContinuous = true;
    world_def.contactHertz = math::clamp(sp.contact_hertz, 5.0f, 120.0f);
    world_def.contactDampingRatio = math::clamp(sp.contact_damping, 0.1f, 10.0f);
    world_def.restitutionThreshold = 1.0f;
    world_def.gravity = g3;
    world = b3CreateWorld(&world_def);
    if (!b3World_IsValid(world)) {
      r_error = "Box3D CreateWorld failed";
      return false;
    }
    persist.world = world;
    persist.dyn_ids.reserve(dyn_idx.size());
    persist.obs_ids.reserve(obs_idx.size());
    persist.dyn_dims.reserve(dyn_idx.size());
    persist.obs_dims.reserve(obs_idx.size());
    for (const int i : bodies.index_range()) {
      Vector<b3MeshData *> &meshes = (bodies[i].body_type == 2) ? persist.dyn_meshes :
                                                                 persist.obs_meshes;
      const b3BodyId id = create_one_body_3d(world, bodies[i], sp, meshes);
      if (bodies[i].body_type == 2) {
        persist.dyn_ids.append(id);
        persist.dyn_dims.append(dims_of(bodies[i]));
      }
      else {
        persist.obs_ids.append(id);
        persist.obs_dims.append(dims_of(bodies[i]));
      }
    }
    persist.cached_joints = Vector<JointRead>(joints);
    persist.drive_ids.resize(joints.size(), b3_nullJointId);
    persist.dyn_hash = dyn_hash;
    persist.obs_hash = obs_hash;
    reuse_obs = true;
  }
  else {
    world = persist.world;
    /* Updating world gravity alone does not wake bodies resting against a joint limit. */
    const b3Vec3 previous_gravity = b3World_GetGravity(world);
    const bool gravity_changed = previous_gravity.x != g3.x || previous_gravity.y != g3.y ||
                                 previous_gravity.z != g3.z;
    b3World_SetGravity(world, g3);
    for (const int k : dyn_idx.index_range()) {
      if (gravity_changed && !b3Body_IsAwake(persist.dyn_ids[k])) {
        b3Body_SetAwake(persist.dyn_ids[k], true);
      }
      refresh_body_props_3d(persist.dyn_ids[k], bodies[dyn_idx[k]], persist.dyn_dims[k]);
    }
    reuse_obs = persist.obs_hash == obs_hash && persist.obs_ids.size() == obs_idx.size() &&
                shape_dims_match(bodies, obs_idx, persist.obs_dims);
    if (reuse_obs) {
      for (const b3BodyId id : persist.obs_ids) {
        if (!b3Body_IsValid(id)) {
          reuse_obs = false;
          break;
        }
      }
    }
    if (reuse_obs) {
      for (const int k : obs_idx.index_range()) {
        drive_or_snap_3d(persist.obs_ids[k], world, bodies[obs_idx[k]], sp, persist.obs_meshes, h);
        refresh_body_props_3d(persist.obs_ids[k], bodies[obs_idx[k]], persist.obs_dims[k]);
      }
    }
    else {
      destroy_ids_3d(persist.obs_ids);
      destroy_meshes_3d(persist.obs_meshes);
      persist.obs_ids.reserve(obs_idx.size());
      persist.obs_dims.clear();
      persist.obs_dims.reserve(obs_idx.size());
      for (const int i : obs_idx) {
        b3BodyId id = create_one_body_3d(world, bodies[i], sp, persist.obs_meshes);
        if (bodies[i].body_type == 1 && bodies[i].has_prev) {
          drive_or_snap_3d(id, world, bodies[i], sp, persist.obs_meshes, h);
        }
        persist.obs_ids.append(id);
        persist.obs_dims.append(dims_of(bodies[i]));
      }
      persist.obs_hash = obs_hash;
    }
  }

  Array<b3BodyId> body_ids(bodies.size());
  assemble_body_ids_3d(bodies, persist, body_ids);
  const bool create_all_joints = !reuse_dyn;
  const bool create_obs_joints = reuse_dyn && !reuse_obs;
  if (create_all_joints || create_obs_joints) {
  b3BodyId world_body = b3_nullBodyId;
  auto ensure_world_body = [&]() {
    if (b3Body_IsValid(world_body)) {
      return world_body;
    }
    b3BodyDef def = b3DefaultBodyDef();
    def.type = b3_staticBody;
    world_body = b3CreateBody(world, &def);
    return world_body;
  };

  auto quat_x_to = [](const b3Vec3 &unit_axis) -> b3Quat {
    const b3Vec3 x = {1.0f, 0.0f, 0.0f};
    if (b3LengthSquared(unit_axis) < 1e-12f) {
      return b3Quat_identity;
    }
    return b3ComputeQuatBetweenUnitVectors(x, b3Normalize(unit_axis));
  };

  auto quat_z_to = [](const b3Vec3 &unit_axis) -> b3Quat {
    const b3Vec3 z = {0.0f, 0.0f, 1.0f};
    if (b3LengthSquared(unit_axis) < 1e-12f) {
      return b3Quat_identity;
    }
    return b3ComputeQuatBetweenUnitVectors(z, b3Normalize(unit_axis));
  };

  for (const int i : joints.index_range()) {
    const JointRead &j = joints[i];
    if (j.body_a < 0 || j.body_a >= bodies.size()) {
      continue;
    }
    if (j.body_b >= bodies.size() || j.body_b == j.body_a) {
      continue;
    }
    const bool use_world_b = (j.body_b < 0);
    if (create_obs_joints) {
      const bool a_obs = bodies[j.body_a].body_type != 2;
      const bool b_obs = !use_world_b && bodies[j.body_b].body_type != 2;
      if (!a_obs && !b_obs) {
        continue;
      }
    }
    b3BodyId bodyA = body_ids[j.body_a];
    b3BodyId bodyB = use_world_b ? ensure_world_body() : body_ids[j.body_b];
    if (!b3Body_IsValid(bodyA) || !b3Body_IsValid(bodyB)) {
      continue;
    }

    auto fill_base = [&](b3JointDef &base,
                         const b3Vec3 localA,
                         const b3Vec3 localB,
                         const b3Quat qA,
                         const b3Quat qB) {
      base.bodyIdA = bodyA;
      base.bodyIdB = bodyB;
      base.localFrameA.p = localA;
      base.localFrameA.q = qA;
      base.localFrameB.p = localB;
      base.localFrameB.q = qB;
      base.collideConnected = false;
    };

    if (j.joint_type == int(JointType::Distance)) {
      b3DistanceJointDef def = b3DefaultDistanceJointDef();
      const bool has_anchor2 = math::length_squared(j.anchor2) > 1.0e-12f;
      const b3Pos worldA = has_anchor2 ? b3Pos{j.anchor.x, j.anchor.y, j.anchor.z} :
                                         b3Body_GetPosition(bodyA);
      const b3Pos worldB = has_anchor2 ?
                               b3Pos{j.anchor2.x, j.anchor2.y, j.anchor2.z} :
                               ((use_world_b || math::length_squared(j.anchor) > 1.0e-12f) ?
                                    b3Pos{j.anchor.x, j.anchor.y, j.anchor.z} :
                                    b3Body_GetPosition(bodyB));
      const float3 d(
          float(worldB.x - worldA.x), float(worldB.y - worldA.y), float(worldB.z - worldA.z));
      const float cur_dist = math::max(math::length(d), 1e-4f);
      if (j.length > 0.0f) {
        def.length = j.length;
      }
      else if (j.max_limit > 0.0f) {
        if (j.min_limit > 0.0f && std::fabs(j.max_limit - j.min_limit) < 1.0e-5f) {
          def.length = j.max_limit;
        }
        else {
          def.length = std::clamp(cur_dist, std::max(j.min_limit, 1.0e-4f), j.max_limit);
          def.enableLimit = true;
          def.minLength = std::max(j.min_limit, 1.0e-4f);
          def.maxLength = j.max_limit;
        }
      }
      else if (j.min_limit > 0.0f) {
        def.length = j.min_limit;
      }
      else {
        def.length = cur_dist;
      }
      if (j.frequency > 0.0f) {
        def.enableSpring = true;
        def.hertz = j.frequency;
        def.dampingRatio = std::max(j.damping, 0.0f);
      }
      fill_base(def.base,
                b3Body_GetLocalPoint(bodyA, worldA),
                b3Body_GetLocalPoint(bodyB, worldB),
                b3Quat_identity,
                b3Quat_identity);
      b3CreateDistanceJoint(world, &def);
    }
    else if (j.joint_type == int(JointType::Weld)) {
      b3WeldJointDef def = b3DefaultWeldJointDef();
      const b3Pos pa = b3Body_GetPosition(bodyA);
      const b3Pos pb = use_world_b ? b3Pos{j.anchor.x, j.anchor.y, j.anchor.z} :
                                     b3Body_GetPosition(bodyB);
      const b3Pos mid = use_world_b ?
                            pb :
                            b3Pos{0.5f * (pa.x + pb.x), 0.5f * (pa.y + pb.y), 0.5f * (pa.z + pb.z)};
      fill_base(def.base,
                b3Body_GetLocalPoint(bodyA, mid),
                b3Body_GetLocalPoint(bodyB, mid),
                b3Conjugate(b3Body_GetRotation(bodyA)),
                b3Conjugate(b3Body_GetRotation(bodyB)));
      b3CreateWeldJoint(world, &def);
    }
    else if (j.joint_type == int(JointType::Prismatic)) {
      b3PrismaticJointDef def = b3DefaultPrismaticJointDef();
      b3Vec3 axis = {j.axis.x, j.axis.y, j.axis.z};
      if (b3LengthSquared(axis) < 1e-12f) {
        axis = {1.0f, 0.0f, 0.0f};
      }
      axis = b3Normalize(axis);
      /* Both anchors need the same initial world frame, including twist. */
      const b3Quat frame = quat_x_to(axis);
      const b3Pos pa = b3Body_GetPosition(bodyA);
      fill_base(def.base,
                {0.0f, 0.0f, 0.0f},
                b3Body_GetLocalPoint(bodyB, pa),
                b3InvMulQuat(b3Body_GetRotation(bodyA), frame),
                b3InvMulQuat(b3Body_GetRotation(bodyB), frame));
      if (j.max_limit > j.min_limit) {
        def.enableLimit = true;
        def.lowerTranslation = j.min_limit;
        def.upperTranslation = j.max_limit;
      }
      persist.drive_ids[i] = b3CreatePrismaticJoint(world, &def);
      persist.cached_joints[i].drive = {};
    }
    else {
      b3RevoluteJointDef def = b3DefaultRevoluteJointDef();
      const b3Pos anchor = {j.anchor.x, j.anchor.y, j.anchor.z};
      b3Vec3 axis = {j.axis.x, j.axis.y, j.axis.z};
      if (b3LengthSquared(axis) < 1e-12f) {
        axis = {0.0f, 0.0f, 1.0f};
      }
      axis = b3Normalize(axis);
      /* Both anchors need the same initial world frame, including twist. */
      const b3Quat frame = quat_z_to(axis);
      fill_base(def.base,
                b3Body_GetLocalPoint(bodyA, anchor),
                b3Body_GetLocalPoint(bodyB, anchor),
                b3InvMulQuat(b3Body_GetRotation(bodyA), frame),
                b3InvMulQuat(b3Body_GetRotation(bodyB), frame));
      if (j.max_limit > j.min_limit) {
        def.enableLimit = true;
        def.lowerAngle = j.min_limit;
        def.upperAngle = j.max_limit;
      }
      persist.drive_ids[i] = b3CreateRevoluteJoint(world, &def);
      persist.cached_joints[i].drive = {};
    }
  }
  } /* create joints */

  if (state_from_input && reuse_dyn) {
    /* Per-body pose or velocity edit inside the Simulation Zone: update only that body. */
    for (const int k : dyn_idx.index_range()) {
      const BodyRead &src = bodies[dyn_idx[k]];
      if (k >= persist.dyn_out_pos.size() || !b3Body_IsValid(persist.dyn_ids[k])) {
        continue;
      }
      const bool moved = state_pose_differs(
          src.position, src.rotation, persist.dyn_out_pos[k], persist.dyn_out_rot[k]);
      const bool vel_changed =
          state_vec_differs(src.velocity, persist.dyn_out_vel[k]) ||
          state_vec_differs(src.angular_velocity, persist.dyn_out_ang[k]);
      if (moved) {
        const b3WorldTransform xf = world_tf_3d(src);
        b3Body_SetTransform(persist.dyn_ids[k], xf.p, xf.q);
      }
      if (vel_changed || moved) {
        b3Body_SetLinearVelocity(persist.dyn_ids[k],
                                 {src.velocity.x, src.velocity.y, src.velocity.z});
        b3Body_SetAngularVelocity(
            persist.dyn_ids[k],
            {src.angular_velocity.x, src.angular_velocity.y, src.angular_velocity.z});
        b3Body_SetAwake(persist.dyn_ids[k], true);
      }
    }
  }

  Array<bool> force_changed_3d(dyn_idx.size(), false);
  if (persist.has_last_force && persist.dyn_last_force.size() == dyn_idx.size()) {
    for (const int k : dyn_idx.index_range()) {
      const BodyRead &src = bodies[dyn_idx[k]];
      force_changed_3d[k] = state_vec_differs(src.force, persist.dyn_last_force[k]) ||
                            state_vec_differs(src.torque, persist.dyn_last_torque[k]);
    }
  }

  const float step_h = h / float(outer_steps);
  for (int s = 0; s < outer_steps; s++) {
    for (const int i : joints.index_range()) {
      const JointDrive &drive = joints[i].drive;
      JointDrive &previous = persist.cached_joints[i].drive;
      const bool changed = !(drive == previous);
      if (!changed && drive.mode == 0) {
        continue;
      }
      const b3JointId id = persist.drive_ids[i];
      if (!b3Joint_IsValid(id)) {
        continue;
      }
      if (joints[i].joint_type == int(JointType::Revolute)) {
        b3RevoluteJoint_EnableMotor(id, drive.mode != 0);
        b3RevoluteJoint_SetMaxMotorTorque(id, drive.force);
        const float angle = b3RevoluteJoint_GetAngle(id);
        b3RevoluteJoint_SetMotorSpeed(id, joints[i].motor_speed(angle, step_h));
      }
      else {
        b3PrismaticJoint_EnableMotor(id, drive.mode != 0);
        b3PrismaticJoint_SetMaxMotorForce(id, drive.force);
        const float offset = b3PrismaticJoint_GetTranslation(id);
        b3PrismaticJoint_SetMotorSpeed(id, joints[i].motor_speed(offset, step_h));
      }
      if (changed) {
        b3Joint_WakeBodies(id);
        previous = drive;
      }
    }
    for (const int k : dyn_idx.index_range()) {
      const b3BodyId id = persist.dyn_ids[k];
      if (!b3Body_IsValid(id)) {
        continue;
      }
      const BodyRead &src = bodies[dyn_idx[k]];
      const bool wake = (s == 0 && force_changed_3d[k]);
      if (math::length_squared(src.force) > 1e-12f) {
        b3Body_ApplyForceToCenter(id, b3Vec3{src.force.x, src.force.y, src.force.z}, wake);
      }
      if (math::length_squared(src.torque) > 1e-12f) {
        b3Body_ApplyTorque(id, b3Vec3{src.torque.x, src.torque.y, src.torque.z}, wake);
      }
    }
    b3World_Step(world, step_h, tgs_substeps);
  }
  persist.dyn_last_force.resize(dyn_idx.size());
  persist.dyn_last_torque.resize(dyn_idx.size());
  for (const int k : dyn_idx.index_range()) {
    persist.dyn_last_force[k] = bodies[dyn_idx[k]].force;
    persist.dyn_last_torque[k] = bodies[dyn_idx[k]].torque;
  }
  persist.has_last_force = true;

  persist.last_step_index = sp.step_index;
  r_stats.substeps_run = outer_steps * tgs_substeps;
  for (const b3BodyId id : persist.dyn_ids) {
    if (b3Body_IsValid(id)) {
      if (b3Body_IsAwake(id)) {
        r_stats.active_bodies++;
      }
      else {
        r_stats.sleeping_bodies++;
      }
    }
  }

  for (const int i : bodies.index_range()) {
    if (i >= body_ids.size() || !b3Body_IsValid(body_ids[i])) {
      r_positions[i] = bodies[i].position;
      r_velocities[i] = bodies[i].velocity;
      r_ang[i] = bodies[i].angular_velocity;
      r_rotations[i] = bodies[i].rotation;
      r_masses[i] = 0.0f;
      continue;
    }
    const b3BodyId body = body_ids[i];
    const b3Pos pos = b3Body_GetPosition(body);
    const b3Vec3 vel = b3Body_GetLinearVelocity(body);
    const b3Vec3 ang = b3Body_GetAngularVelocity(body);
    const b3Quat rot = b3Body_GetRotation(body);
    const BodyRead &src = bodies[i];
    r_masses[i] = (src.body_type == 2) ? b3Body_GetMass(body) : 0.0f;
    /* Publish the final integrated pose even on the transition to sleep. */
    if (src.graph_driven || src.body_type != 2) {
      r_positions[i] = src.position;
      r_rotations[i] = src.rotation;
      r_velocities[i] = float3(vel.x, vel.y, vel.z);
      r_ang[i] = float3(ang.x, ang.y, ang.z);
      continue;
    }
    r_positions[i] = float3(float(pos.x), float(pos.y), float(pos.z));
    r_velocities[i] = float3(vel.x, vel.y, vel.z);
    r_ang[i] = float3(ang.x, ang.y, ang.z);
    r_rotations[i] = math::Quaternion(rot.s, rot.v.x, rot.v.y, rot.v.z);
  }

  persist.dyn_out_pos.resize(dyn_idx.size());
  persist.dyn_out_rot.resize(dyn_idx.size());
  persist.dyn_out_vel.resize(dyn_idx.size());
  persist.dyn_out_ang.resize(dyn_idx.size());
  for (const int k : dyn_idx.index_range()) {
    const int i = dyn_idx[k];
    persist.dyn_out_pos[k] = r_positions[i];
    persist.dyn_out_rot[k] = r_rotations[i];
    persist.dyn_out_vel[k] = r_velocities[i];
    persist.dyn_out_ang[k] = r_ang[i];
  }

  return true;
}

#endif /* WITH_BOX3D */

static rbd_world::RbdDomainStepResult step_box_engine_impl(
    GeoNodeExecParams &params,
    BundlePtr world_in,
    const EngineKind engine,
    const float3 &gravity,
    const fn::Field<float3> &force_field,
    const fn::Field<float3> &torque_field,
    const float dt,
    const int substeps,
    BoxStepParams sp,
    const bool extract_collider_proxies,
    const Span<geometry::coupling::CouplingBodyWrench> external_wrenches,
    const Span<SharedColliderProxy> extra_colliders = {},
    const Span<BundlePtr> effector_bundles = {})
{
  const auto t_start = std::chrono::steady_clock::now();
  constexpr PlaneAxis plane = PlaneAxis::XY;

  rbd_world::RbdDomainStepResult result;
  rbd_world::RbdWorldForceOverrides force_ov = rbd_world::extract_world_force_overrides(
      world_in.get(), gravity);
  float3 eff_gravity = force_ov.gravity;
  for (const BundlePtr &eb : effector_bundles) {
    const rbd_world::RbdWorldForceOverrides eff_fov = rbd_world::extract_world_force_overrides(
        eb.get(), eff_gravity);
    if (eff_fov.has_gravity_override) {
      eff_gravity = eff_fov.gravity;
    }
    force_ov.extra_force += eff_fov.extra_force;
    force_ov.extra_torque += eff_fov.extra_torque;
  }
  rbd_world::RbdWorldExtracted world_ext = rbd_world::extract_rbd_world(world_in.get());
  GeometrySet geometry_set = rbd_world::resolve_world_bodies(world_ext, GeometrySet());
  GeometrySet constraints_set = rbd_world::resolve_world_constraints(world_ext, GeometrySet());
  if (!effector_bundles.is_empty()) {
    rbd_world::merge_effector_rbd_updates_and_spawns(
        geometry_set, constraints_set, effector_bundles);
  }

  const bool has_world_in = (world_in != nullptr);
  rbd_world::RbdWorldState rbd_state = world_ext.state;
  rbd_state.present = true;
  rbd_state.engine = (engine == EngineKind::Box2D) ? "Box2D" : "Box3D";
  sp.step_index = has_world_in ? rbd_state.step_index : -1;

  /* Fallbacks only if Set Rigid Body attributes are missing. */
  const float default_radius = 0.25f;
  const float default_density = 1000.0f;
  const std::string cache_ns = box_engine::solver_cache_key(params, "box");
  const bool in_zone = box_engine::in_simulation_zone(params);
  if (rbd_state.world_token.empty()) {
    rbd_state.world_token = cache_ns;
  }

  auto finish_result = [&]() -> rbd_world::RbdDomainStepResult {
    result.world_out = rbd_world::build_output_world_bundle(
        world_in.get(), geometry_set, constraints_set, rbd_state);
    result.bodies_geo = std::move(geometry_set);
    const auto t_end = std::chrono::steady_clock::now();
    result.step_ms = std::chrono::duration<float, std::milli>(t_end - t_start).count();
    return result;
  };

  if (geometry_set.is_empty()) {
    return finish_result();
  }

  Vector<BodyRead> bodies;
  IndexRange instance_bodies(0, 0);
  IndexRange point_bodies(0, 0);
  int bare_mesh_body = -1;

  /* Read both Instances and PointCloud bodies if present so mixed setups (e.g. Static Instance
   * colliders + PointCloud dynamic spheres) simulate together in one world. */
  if (const bke::Instances *instances = geometry_set.get_instances()) {
    if (instances->instances_num() > 0) {
      const int start = bodies.size();
      read_bodies_instances(geometry_set, default_radius, default_density, bodies);
      instance_bodies = IndexRange(start, bodies.size() - start);
    }
  }
  if (const PointCloud *points = geometry_set.get_pointcloud()) {
    if (points->totpoint > 0 && !box_engine::pointcloud_is_compound_proxy_only(*points)) {
      const int start = bodies.size();
      read_bodies_points(*points, default_radius, default_density, bodies);
      point_bodies = IndexRange(start, bodies.size() - start);
    }
  }
  if (const Mesh *mesh = geometry_set.get_mesh()) {
    if (box_engine::mesh_is_compound_proxy(*mesh)) {
      if (!instance_bodies.is_empty()) {
        /* Drop collision-proxy mesh so Geometry output keeps visual instances & any points. */
        geometry_set.remove(GeometryComponent::Type::Mesh);
      }
    }
    else if (mesh->verts_num > 0) {
      if (!bodies.is_empty()) {
        /* Join Geometry(instances/points, static wall mesh). */
        append_mesh_as_collider(*mesh, bodies);
      }
      else {
        bare_mesh_body = bodies.size();
        read_bodies_mesh(*mesh, default_radius, default_density, bodies);
      }
    }
  }

  if (bodies.is_empty()) {
    params.error_message_add(
        NodeWarningType::Error,
        TIP_("Box Engine: no bodies. Use World Bundle, Instances, Points, or Mesh (try Set Rigid Body)"));
    return finish_result();
  }

  const int num_rbd_bodies = bodies.size();

  /* Snapshot pre-step instance transforms and bare mesh for exact moving collider proxies. */
  Vector<float4x4> prev_inst_transforms;
  bke::GeometrySet prev_bare_mesh_geo;
  if (extract_collider_proxies) {
    if (const bke::Instances *instances = geometry_set.get_instances()) {
      prev_inst_transforms.extend(instances->transforms());
    }
    if (const Mesh *mesh = geometry_set.get_mesh()) {
      prev_bare_mesh_geo = bke::GeometrySet::from_mesh(BKE_mesh_copy_for_eval(*mesh));
    }
  }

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
    if (const Mesh *col_mesh = realized_col.get_mesh();
        col_mesh != nullptr && col_mesh->verts_num >= 3 && col_mesh->faces_num >= 1)
    {
      append_mesh_as_collider(*col_mesh, bodies);
      bodies.last().name = fmt::format("__extra_col_{}_{}", ci, proxy.key);
    }
  }

  int tri_missing = 0;
  int compound_empty = 0;
  for (const BodyRead &b : bodies) {
    if (b.shape_type == int(ShapeType::TriangleMesh) && b.mesh_tri_indices.size() < 3) {
      tri_missing++;
    }
    if (b.shape_type == int(ShapeType::Compound) && b.island_verts.is_empty()) {
      compound_empty++;
    }
  }
  if (tri_missing > 0) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("Triangle Mesh: no triangles on some bodies — check the mesh input "
             "(Box3D Static uses the real mesh; otherwise per-island hulls)"));
  }
  if (compound_empty > 0) {
    params.error_message_add(
        NodeWarningType::Warning,
        TIP_("Compound: no mesh islands found — connect a mesh (or Proxy) with "
             "disconnected pieces"));
  }
  else {
    int compound_hulls = 0;
    for (const BodyRead &b : bodies) {
      if (b.shape_type == int(ShapeType::Compound)) {
        compound_hulls += b.island_verts.size();
      }
    }
    if (compound_hulls > 0) {
      const std::string msg = fmt::format(
          fmt::runtime(TIP_("Box Engine: Compound using {} hulls")), compound_hulls);
      params.error_message_add(NodeWarningType::Info, msg);
    }
  }

  /* Evaluate custom Force & Torque fields (and optional 'force'/'torque' attributes) per body. */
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
      read_joints(*cpoints, joints);
      resolve_joint_names(bodies, joints);
    }
  }

  Array<float3> new_positions(bodies.size());
  Array<float3> new_velocities(bodies.size());
  Array<float> new_ang_z(bodies.size());
  Array<float3> new_ang(bodies.size());
  Array<math::Quaternion> new_rots(bodies.size());
  Array<float> new_masses(bodies.size(), 0.0f);
  BoxStepStats step_stats{};
  std::string error;
  bool ok = false;
  const bool state_from_input = in_zone || has_world_in;

  if (engine == EngineKind::Box2D) {
#if defined(WITH_BOX2D)
    ok = step_box2d(bodies,
                    joints,
                    eff_gravity,
                    dt,
                    substeps,
                    plane,
                    cache_ns,
                    state_from_input,
                    sp,
                    new_positions,
                    new_velocities,
                    new_ang_z,
                    new_rots,
                    new_masses,
                    step_stats,
                    error);
    /* XY: ω about world Z. XZ: ω about world Y. */
    for (const int i : bodies.index_range()) {
      if (plane == PlaneAxis::XY) {
        new_ang[i] = float3(0.0f, 0.0f, new_ang_z[i]);
      }
      else {
        new_ang[i] = float3(0.0f, new_ang_z[i], 0.0f);
      }
    }
#else
    error = "Built without WITH_BOX2D";
#endif
  }
  else {
#if defined(WITH_BOX3D)
    ok = step_box3d(bodies,
                    joints,
                    eff_gravity,
                    dt,
                    substeps,
                    cache_ns,
                    state_from_input,
                    sp,
                    new_positions,
                    new_velocities,
                    new_ang,
                    new_rots,
                    new_masses,
                    step_stats,
                    error);
    for (const int i : bodies.index_range()) {
      new_ang_z[i] = new_ang[i].z;
    }
#else
    error = "Built without WITH_BOX3D";
#endif
  }

  if (!ok) {
    params.error_message_add(NodeWarningType::Error, error.c_str());
    return finish_result();
  }

  if (!instance_bodies.is_empty()) {
    if (bke::Instances *instances = geometry_set.get_instances_for_write()) {
      write_instance_results(*instances,
                             bodies.as_span().slice(instance_bodies),
                             new_positions.as_span().slice(instance_bodies),
                             new_rots.as_span().slice(instance_bodies),
                             new_velocities.as_span().slice(instance_bodies),
                             new_ang.as_span().slice(instance_bodies));
    }
  }
  if (!point_bodies.is_empty()) {
    if (PointCloud *points = geometry_set.get_pointcloud_for_write()) {
      write_point_results(*points,
                          bodies.as_span().slice(point_bodies),
                          new_positions.as_span().slice(point_bodies),
                          new_velocities.as_span().slice(point_bodies),
                          new_ang_z.as_span().slice(point_bodies));
    }
  }
  if (bare_mesh_body >= 0 && bare_mesh_body < bodies.size() &&
      !body_pose_from_graph(bodies[bare_mesh_body]))
  {
    /* Mesh-as-single-body: only write velocity attrs if present; transform via points not mesh. */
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
    result.body_masses[bi] = (bodies[bi].body_type == 2) ? new_masses[bi] : 0.0f;
    result.body_vels[bi] = geometry::coupling::CouplingVec3{
        new_velocities[bi].x, new_velocities[bi].y, new_velocities[bi].z};
  }
  if (extract_collider_proxies) {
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
      proxy.lin_vel = new_velocities[bi];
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
    if (sp.force_reset) {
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
  else if (sp.force_reset) {
    rbd_state.step_index = 0;
    rbd_state.sim_time = 0.0f;
    rbd_state.total_substeps = 0;
  }
  if (const Depsgraph *depsgraph = params.depsgraph()) {
    rbd_state.last_scene_time = float(DEG_get_ctime(depsgraph));
  }
  rbd_state.active_bodies = step_stats.active_bodies;
  rbd_state.sleeping_bodies = step_stats.sleeping_bodies;

  return finish_result();
}

}  // namespace blender::nodes::node_geo_box_engine_solver_cc

namespace blender::nodes::rbd_world {

RbdDomainStepResult step_box_engine_domain(
    GeoNodeExecParams &params,
    BundlePtr world_in,
    const RbdDomainStepOptions &opts,
    const Span<geometry::coupling::CouplingBodyWrench> external_wrenches,
    const Span<SharedColliderProxy> extra_colliders,
    const Span<BundlePtr> effector_bundles)
{
  using namespace node_geo_box_engine_solver_cc;
  BoxStepParams sp;
  sp.allow_sleeping = opts.allow_sleeping;
  sp.sleep_threshold = opts.sleep_threshold;
  sp.contact_hertz = opts.contact_hertz;
  sp.contact_damping = opts.contact_damping;
  sp.global_ccd = opts.ccd;
  sp.force_reset = opts.reset;
  return step_box_engine_impl(params,
                              std::move(world_in),
                              (opts.engine == 2) ? EngineKind::Box2D : EngineKind::Box3D,
                              opts.gravity,
                              opts.force_field,
                              opts.torque_field,
                              opts.dt,
                              std::max(opts.substeps, 1),
                              sp,
                              opts.extract_collider_proxies,
                              external_wrenches,
                              extra_colliders,
                              effector_bundles);
}

void execute_box_engine_from_rbd_solver(GeoNodeExecParams &params,
                                        BundlePtr world_in,
                                        const bool is_box2d,
                                        const float3 &gravity,
                                        const fn::Field<float3> &force_field,
                                        const fn::Field<float3> &torque_field,
                                        const float dt,
                                        const int substeps,
                                        const float contact_hertz,
                                        const float contact_damping,
                                        const bool ccd,
                                        const bool allow_sleeping,
                                        const float sleep_threshold,
                                        const bool reset_btn)
{
  RbdDomainStepOptions opts;
  opts.engine = is_box2d ? 2 : 1;
  opts.gravity = gravity;
  opts.force_field = force_field;
  opts.torque_field = torque_field;
  opts.dt = dt;
  opts.substeps = std::max(substeps, 1);
  opts.contact_hertz = contact_hertz;
  opts.contact_damping = contact_damping;
  opts.ccd = ccd;
  opts.allow_sleeping = allow_sleeping;
  opts.sleep_threshold = sleep_threshold;
  opts.reset = reset_btn;
  opts.extract_collider_proxies = false;
  RbdDomainStepResult res = step_box_engine_domain(params, std::move(world_in), opts);
  if (params.output_is_required("World"_ustr)) {
    params.set_output("World"_ustr, std::move(res.world_out));
  }
}

}  // namespace blender::nodes::rbd_world
