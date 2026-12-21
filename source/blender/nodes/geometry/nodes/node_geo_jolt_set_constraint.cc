/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Append one Jolt constraint (point-cloud record) for Jolt Solver.
 *
 * Types match Jolt's constraint set:
 *   https://jrouwe.github.io/JoltPhysics/index.html#constraints
 *
 * Body names match instance-domain `body_name` from Jolt Set Rigid Body.
 * Empty Body B = world (Body::sFixedToWorld).
 */

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"

#include "BLI_array.hh"
#include "BLI_math_vector.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_pointcloud_types.h"

#include "box_engine_shared.hh"
#include "node_geo_rbd_world.hh"
#include "node_geometry_util.hh"

#include <string>

namespace blender::nodes::node_geo_jolt_set_constraint_cc {

enum class JointType {
  Fixed = 0,
  Distance = 1,
  Point = 2,
  Hinge = 3,
  Cone = 4,
  Slider = 5,
  SwingTwist = 6,
  SixDOF = 7,
  Path = 8,
  Gear = 9,
  RackAndPinion = 10,
  Pulley = 11,
  Vehicle = 12,
};

enum class MotorState {
  Off = 0,
  Velocity = 1,
  Position = 2,
};

static const EnumPropertyItem joint_type_items[] = {
    {int(JointType::Fixed), "FIXED", 0, N_("Fixed"), N_("Weld two bodies (or a body to the world)")},
    {int(JointType::Distance),
     "DISTANCE",
     0,
     N_("Distance"),
     N_("Body A's origin to Anchor (or Anchor to Anchor 2): rod at the current distance, or "
        "a rope up to Max Limit (Min..Max, optional spring)")},
    {int(JointType::Hinge),
     "HINGE",
     0,
     N_("Hinge"),
     N_("One rotation axis (door / wheel axle). Min = Max = free")},
    {int(JointType::Slider),
     "SLIDER",
     0,
     N_("Slider"),
     N_("Prismatic: slide along Axis, no relative rotation")},
    {int(JointType::SwingTwist),
     "SWING_TWIST",
     0,
     N_("Swing Twist"),
     N_("Ball / ragdoll joint: free ball when Max Limit = 0, or cone swing + twist limits")},
    {int(JointType::SixDOF),
     "SIX_DOF",
     0,
     N_("Six DOF"),
     N_("Slides along and turns about Axis (Min/Max Limit = travel, Twist Min/Max = angle, "
        "equal = free). The other axes are locked")},
    {int(JointType::Gear),
     "GEAR",
     0,
     N_("Gear"),
     N_("Couple two world hinges (Ratio = teeth_B / teeth_A)")},
    {int(JointType::Pulley),
     "PULLEY",
     0,
     N_("Pulley"),
     N_("Rope from Anchor (on A) over Anchor + Axis and Anchor 2 + Axis down to Anchor 2 "
        "(on B). Max Limit = rope length (0 = current)")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem motor_items[] = {
    {int(MotorState::Off), "OFF", 0, N_("Off"), N_("No motor")},
    {int(MotorState::Velocity), "VELOCITY", 0, N_("Velocity"), N_("Drive to a target speed")},
    {int(MotorState::Position), "POSITION", 0, N_("Position"), N_("Drive to a target angle / offset")},
    {0, nullptr, 0, nullptr, nullptr},
};

namespace attr {
constexpr StringRefNull body_a = "body_a";
constexpr StringRefNull body_b = "body_b";
constexpr StringRefNull joint_type = "joint_type";
constexpr StringRefNull axis = "axis";
constexpr StringRefNull axis2 = "axis2";
constexpr StringRefNull anchor2 = "anchor2";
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

static bool uses_body_b(const JointType type)
{
  return ELEM(type,
              JointType::Fixed,
              JointType::Distance,
              JointType::Point,
              JointType::Hinge,
              JointType::Cone,
              JointType::Slider,
              JointType::SwingTwist,
              JointType::SixDOF,
              JointType::Path,
              JointType::Gear,
              JointType::RackAndPinion,
              JointType::Pulley);
}

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_output<decl::Bundle>("World"_ustr)
      .bundle_type(rbd_bundles::rbd_world_bundle_type())
      .description("RBD World State Bundle fragment. Combine with Join Bundle → Jolt Solver");

  b.add_input<decl::String>("Body A"_ustr)
      .default_value("Body")
      .description("Matches instance/point attribute body_name");
  b.add_input<decl::String>("Body B"_ustr)
      .default_value("")
      .description("Second body_name. Empty = attach to world");

  b.add_input<decl::Menu>("Type"_ustr)
      .static_items(joint_type_items)
      .default_value(JointType::Hinge)
      .optional_label()
      .description("Jolt joint type");

  b.add_input<decl::Vector>("Anchor"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .subtype(PROP_TRANSLATION)
      .description("World-space attachment point");

  b.add_input<decl::Vector>("Axis"_ustr)
      .default_value(float3(0.0f, 0.0f, 1.0f))
      .subtype(PROP_XYZ)
      .description("Primary axis (hinge / slider / twist / gear / pulley)")
      .usage_by_menu("Type"_ustr,
                     Array<int>{int(JointType::Hinge),
                                int(JointType::Slider),
                                int(JointType::SwingTwist),
                                int(JointType::SixDOF),
                                int(JointType::Gear),
                                int(JointType::Pulley)});

  {
    auto &sec = b.add_panel("Secondary Frame"_ustr)
                   .default_closed(true)
                   .description("Secondary attachment point and axis");
    sec.add_input<decl::Vector>("Anchor 2"_ustr)
        .default_value(float3(0.0f, 0.0f, 0.0f))
        .subtype(PROP_TRANSLATION)
        .description("Second point: pulley / distance on Body B, or gear B hinge")
        .usage_by_menu("Type"_ustr,
                       Array<int>{int(JointType::Pulley),
                                  int(JointType::Gear),
                                  int(JointType::Distance)});
    sec.add_input<decl::Vector>("Axis 2"_ustr)
        .default_value(float3(1.0f, 0.0f, 0.0f))
        .subtype(PROP_XYZ)
        .description("Secondary axis (hinge normal / gear B / pulley B)")
        .usage_by_menu("Type"_ustr,
                       Array<int>{int(JointType::Hinge),
                                  int(JointType::SwingTwist),
                                  int(JointType::SixDOF),
                                  int(JointType::Gear),
                                  int(JointType::Pulley)});
  }

  {
    auto &lim = b.add_panel("Limits & Spring"_ustr)
                   .default_closed(true)
                   .description("Joint travel, angle, ratio, and spring settings");
    lim.add_input<decl::Float>("Min Limit"_ustr)
        .default_value(0.0f)
        .description("Hinge / slider / six-DOF minimum (rad or m). Distance / pulley "
                     "minimum length. Min = Max = no limit")
        .usage_by_menu("Type"_ustr,
                       Array<int>{int(JointType::Distance),
                                  int(JointType::Hinge),
                                  int(JointType::Slider),
                                  int(JointType::SixDOF),
                                  int(JointType::Pulley)});
    lim.add_input<decl::Float>("Max Limit"_ustr)
        .default_value(0.0f)
        .description("Hinge / slider / six-DOF maximum. Swing half-angle (rad, 0 = free ball). "
                     "Distance / pulley maximum length (0 = current length)")
        .usage_by_menu("Type"_ustr,
                       Array<int>{int(JointType::Distance),
                                  int(JointType::Hinge),
                                  int(JointType::Slider),
                                  int(JointType::SwingTwist),
                                  int(JointType::SixDOF),
                                  int(JointType::Pulley)});
    lim.add_input<decl::Float>("Twist Min"_ustr)
        .default_value(0.0f)
        .subtype(PROP_ANGLE)
        .description("Rotation about Axis, minimum. Twist Min = Twist Max = free")
        .usage_by_menu("Type"_ustr,
                       Array<int>{int(JointType::SwingTwist), int(JointType::SixDOF)});
    lim.add_input<decl::Float>("Twist Max"_ustr)
        .default_value(0.0f)
        .subtype(PROP_ANGLE)
        .description("Rotation about Axis, maximum")
        .usage_by_menu("Type"_ustr,
                       Array<int>{int(JointType::SwingTwist), int(JointType::SixDOF)});
    lim.add_input<decl::Float>("Ratio"_ustr)
        .default_value(1.0f)
        .description("Gear or pulley ratio")
        .usage_by_menu("Type"_ustr,
                       Array<int>{int(JointType::Gear), int(JointType::Pulley)});
    lim.add_input<decl::Float>("Frequency"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description("Distance limit spring Hz (0 = hard)")
        .usage_by_menu("Type"_ustr, int(JointType::Distance));
    lim.add_input<decl::Float>("Damping"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description("Distance limit spring damping")
        .usage_by_menu("Type"_ustr, int(JointType::Distance));
  }

  {
    auto &mot = b.add_panel("Motor"_ustr)
                   .default_closed(true)
                   .description("Joint motor drive settings");
    mot.add_input<decl::Menu>("Motor"_ustr)
        .static_items(motor_items)
        .default_value(MotorState::Off)
        .optional_label()
        .description("Hinge / slider / gear motor: off, velocity, or position. Motor values "
                     "may be animated")
        .usage_by_menu("Type"_ustr,
                       Array<int>{int(JointType::Hinge),
                                  int(JointType::Slider),
                                  int(JointType::Gear)});
    mot.add_input<decl::Float>("Motor Target"_ustr)
        .default_value(0.0f)
        .description("Hinge / gear target angle (rad) or speed (rad/s). Slider offset (m) or speed (m/s)")
        .usage_by_menu("Type"_ustr,
                       Array<int>{int(JointType::Hinge),
                                  int(JointType::Slider),
                                  int(JointType::Gear)});
    mot.add_input<decl::Float>("Motor Force"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description("Maximum motor force or torque")
        .usage_by_menu("Type"_ustr,
                       Array<int>{int(JointType::Hinge),
                                  int(JointType::Slider),
                                  int(JointType::Gear)});
  }
}

static void ensure_constraint_attrs(PointCloud &points)
{
  bke::MutableAttributeAccessor attributes = points.attributes_for_write();
  attributes.lookup_or_add_for_write_span<MStringProperty>(attr::body_a, bke::AttrDomain::Point)
      .finish();
  attributes.lookup_or_add_for_write_span<MStringProperty>(attr::body_b, bke::AttrDomain::Point)
      .finish();
  attributes.lookup_or_add_for_write_span<int>(attr::joint_type, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float3>(attr::axis, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float3>(attr::axis2, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float3>(attr::anchor2, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float>(attr::min_limit, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float>(attr::max_limit, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float>(attr::min_limit2, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float>(attr::max_limit2, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float>(attr::ratio, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float>(attr::frequency, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float>(attr::damping, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<int>(attr::motor_state, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float>(attr::motor_target, bke::AttrDomain::Point)
      .finish();
  attributes.lookup_or_add_for_write_span<float>(attr::motor_force, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<int>(attr::path_id, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float>(attr::wheel_radius, bke::AttrDomain::Point)
      .finish();
  attributes.lookup_or_add_for_write_span<float>(attr::wheel_width, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float>(attr::suspension_min, bke::AttrDomain::Point)
      .finish();
  attributes.lookup_or_add_for_write_span<float>(attr::suspension_max, bke::AttrDomain::Point)
      .finish();
  attributes.lookup_or_add_for_write_span<float>(attr::max_steer, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<int>(attr::num_wheels, bke::AttrDomain::Point).finish();
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry;
  const std::string body_a = params.extract_input<std::string>("Body A"_ustr);
  const std::string body_b_in = params.extract_input<std::string>("Body B"_ustr);
  const JointType joint_type = params.extract_input<JointType>("Type"_ustr);
  const float3 anchor = params.extract_input<float3>("Anchor"_ustr);
  const float3 axis = params.extract_input<float3>("Axis"_ustr);
  const float3 axis2 = params.extract_input<float3>("Axis 2"_ustr);
  const float3 anchor2 = params.extract_input<float3>("Anchor 2"_ustr);
  const float min_limit = params.extract_input<float>("Min Limit"_ustr);
  const float max_limit = params.extract_input<float>("Max Limit"_ustr);
  const float twist_min = params.extract_input<float>("Twist Min"_ustr);
  const float twist_max = params.extract_input<float>("Twist Max"_ustr);
  const float ratio = params.extract_input<float>("Ratio"_ustr);
  const float frequency = params.extract_input<float>("Frequency"_ustr);
  const float damping = params.extract_input<float>("Damping"_ustr);
  const MotorState motor = params.extract_input<MotorState>("Motor"_ustr);
  const float motor_target = params.extract_input<float>("Motor Target"_ustr);
  const float motor_force = params.extract_input<float>("Motor Force"_ustr);

  const std::string body_b = uses_body_b(joint_type) ? body_b_in : std::string();

  PointCloud *points = geometry.get_pointcloud_for_write();
  if (!points) {
    points = BKE_pointcloud_new_nomain(PointCloudType::Points, 0);
    geometry.replace_pointcloud(points);
  }

  const int old_n = points->totpoint;
  pointcloud_resize(*points, old_n + 1);
  ensure_constraint_attrs(*points);

  const int i = old_n;
  MutableSpan<float3> positions = points->positions_for_write();
  bke::MutableAttributeAccessor attributes = points->attributes_for_write();

  auto write_str = [&](StringRef name, const std::string &value) {
    bke::SpanAttributeWriter<MStringProperty> w =
        attributes.lookup_or_add_for_write_span<MStringProperty>(name, bke::AttrDomain::Point);
    if (w) {
      box_engine::std_to_mstring(w.span[i], value);
      w.finish();
    }
  };
  auto write_i = [&](StringRef name, const int value) {
    bke::SpanAttributeWriter<int> w = attributes.lookup_or_add_for_write_span<int>(
        name, bke::AttrDomain::Point);
    if (w) {
      w.span[i] = value;
      w.finish();
    }
  };
  auto write_f = [&](StringRef name, const float value) {
    bke::SpanAttributeWriter<float> w = attributes.lookup_or_add_for_write_span<float>(
        name, bke::AttrDomain::Point);
    if (w) {
      w.span[i] = value;
      w.finish();
    }
  };
  auto write_v = [&](StringRef name, const float3 value) {
    bke::SpanAttributeWriter<float3> w = attributes.lookup_or_add_for_write_span<float3>(
        name, bke::AttrDomain::Point);
    if (w) {
      w.span[i] = value;
      w.finish();
    }
  };

  positions[i] = anchor;
  write_str(attr::body_a, body_a);
  write_str(attr::body_b, body_b);
  write_i(attr::joint_type, int(joint_type));
  write_v(attr::axis, math::length_squared(axis) > 1e-12f ? axis : float3(0.0f, 0.0f, 1.0f));
  write_v(attr::axis2, math::length_squared(axis2) > 1e-12f ? axis2 : float3(1.0f, 0.0f, 0.0f));
  write_v(attr::anchor2, anchor2);
  write_f(attr::min_limit, min_limit);
  write_f(attr::max_limit, max_limit);
  write_f(attr::min_limit2, twist_min);
  write_f(attr::max_limit2, twist_max);
  write_f(attr::ratio, ratio);
  write_f(attr::frequency, frequency);
  write_f(attr::damping, damping);
  write_i(attr::motor_state, int(motor));
  write_f(attr::motor_target, motor_target);
  write_f(attr::motor_force, motor_force);
  write_i(attr::path_id, -1);
  write_f(attr::wheel_radius, 0.3f);
  write_f(attr::wheel_width, 0.1f);
  write_f(attr::suspension_min, 0.2f);
  write_f(attr::suspension_max, 0.4f);
  write_f(attr::max_steer, 0.0f);
  write_i(attr::num_wheels, 4);

  if (params.output_is_required("World"_ustr)) {
    params.set_output("World"_ustr,
                      rbd_world::make_constraints_world_bundle(params, geometry, "jolt"));
  }
}

static void register_jolt_set_constraint()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeJoltSetConstraint"_ustr, GEO_NODE_JOLT_SET_CONSTRAINT);
  ntype.ui_name = "Jolt Set Constraint";
  ntype.ui_description =
      "Add one Jolt constraint (fixed, distance, hinge, slider, swing-twist, six-DOF, gear, "
      "or pulley). Plug into Jolt Solver";
  ntype.enum_name_legacy = "JOLT_SET_CONSTRAINT";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_jolt_set_constraint)

}  // namespace blender::nodes::node_geo_jolt_set_constraint_cc
