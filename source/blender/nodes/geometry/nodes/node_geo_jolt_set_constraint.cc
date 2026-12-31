/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Append one Jolt/Box RBD constraint (point-cloud record) for RBD Solver.
 *
 * Each constraint type exposes dedicated, properly unit-typed sockets (meters for distances and
 * slides, degrees/radians for angles, world coordinates for pulley wheels, N vs N·m for linear
 * vs angular motors) and hides unrelated sockets automatically.
 *
 * Body names match instance-domain `body_name` from RBD Set Rigid Body.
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

#include "NOD_socket_usage_inference.hh"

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
    {int(JointType::Fixed),
     "FIXED",
     0,
     N_("Fixed"),
     N_("Glue/weld two bodies together so they move as one solid piece (leave Body B empty to "
        "nail Body A in place). Welded parts ignore collisions with each other")},
    {int(JointType::Distance),
     "DISTANCE",
     0,
     N_("Distance"),
     N_("Rigid rod, hanging rope, or elastic spring between two points: keeps a fixed length, "
        "limits max stretch like a rope, or bounces like a spring when Frequency > 0")},
    {int(JointType::Hinge),
     "HINGE",
     0,
     N_("Hinge"),
     N_("Like a door hinge, wheel axle, or seesaw: rotates around a single pin axis at Anchor. "
        "Supports angle limits and motorized spinning")},
    {int(JointType::Slider),
     "SLIDER",
     0,
     N_("Slider"),
     N_("Like a drawer rail or hydraulic piston: slides straight back and forth along Axis "
        "without rotating. Supports travel limits and a push/pull motor")},
    {int(JointType::SwingTwist),
     "SWING_TWIST",
     0,
     N_("Swing Twist"),
     N_("Like a shoulder, ragdoll joint, or chain link: swings freely in any direction around "
        "Anchor (cone limit) and spins around Axis (twist limit)")},
    {int(JointType::SixDOF),
     "SIX_DOF",
     0,
     N_("Six DOF"),
     N_("Like a telescoping swivel pole: slides back and forth along Axis and also spins around "
        "Axis, while locking all sideways movement and tilting")},
    {int(JointType::Gear),
     "GEAR",
     0,
     N_("Gear"),
     N_("Meshes two spinning gears on fixed axles: turning Gear A automatically spins Gear B in "
        "the opposite direction at the set speed ratio (no tooth collision needed)")},
    {int(JointType::Pulley),
     "PULLEY",
     0,
     N_("Pulley"),
     N_("Like an elevator counterweight or crane pulley: links two bodies by a rope over two "
        "fixed overhead pulley wheels so when one drops, the other is pulled up")},
};

static const EnumPropertyItem motor_items[] = {
    {int(MotorState::Off), "OFF", 0, N_("Off"), N_("Motor disabled (joint moves freely)")},
    {int(MotorState::Velocity),
     "VELOCITY",
     0,
     N_("Velocity"),
     N_("Keep driving the joint at a constant target speed")},
    {int(MotorState::Position),
     "POSITION",
     0,
     N_("Position"),
     N_("Drive and hold the joint at a target angle or slide position")},
};

namespace attr {
constexpr StringRefNull body_a = "body_a";
constexpr StringRefNull body_b = "body_b";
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

static std::optional<JointType> active_joint_type(const bNode *node)
{
  if (node == nullptr) {
    return std::nullopt;
  }
  const bNodeSocket *sock = bke::node_find_socket(*node, SOCK_IN, "Type"_ustr);
  if (sock == nullptr || sock->default_value == nullptr || sock->link != nullptr) {
    return std::nullopt;
  }
  return JointType(sock->default_value_typed<bNodeSocketValueMenu>()->value);
}

static void set_type_and_motor_usage(BaseSocketDeclarationBuilder &sb,
                                     const Array<int> joint_types,
                                     const Array<int> motor_states)
{
  sb.usage_inference(
      [joint_types, motor_states](
          const socket_usage_inference::SocketUsageParams &params) -> std::optional<bool> {
        if (const std::optional<bool> any_out = params.any_output_is_used()) {
          if (!*any_out) {
            return false;
          }
        }
        else {
          return std::nullopt;
        }
        bool type_ok = false;
        for (const int t : joint_types) {
          if (params.menu_input_may_be("Type"_ustr, t)) {
            type_ok = true;
            break;
          }
        }
        if (!type_ok) {
          return false;
        }
        for (const int m : motor_states) {
          if (params.menu_input_may_be("Motor"_ustr, m)) {
            return true;
          }
        }
        return false;
      });
}

static void node_declare(NodeDeclarationBuilder &b)
{
  const bNode *node = b.node_or_null();
  const std::optional<JointType> jt = active_joint_type(node);

  const char *body_b_desc =
      "Name of the second body to connect to (leave empty to anchor Body A directly to the "
      "world)";
  const char *anchor_desc = "World-space position of the joint pivot or attachment point";
  const char *axis_desc = "Main direction axis of the joint in world space";
  const char *anchor2_desc = "World-space attachment point on Body B";
  const char *ratio_desc = "Speed or movement ratio between Body A and Body B";
  const char *lim_panel_desc = "Movement range limits and spring settings";
  const char *mot_panel_desc = "Motor settings to actively spin or push this joint";
  const char *mot_mode_desc = "Choose Off, Velocity (constant speed), or Position (target pose)";
  const char *ang_speed_desc = "Target spinning speed around Axis (radians per second)";
  const char *ang_target_desc = "Target rotation angle around Axis relative to its starting pose";
  const char *ang_torque_desc =
      "Maximum turning strength (torque in N·m) the motor can apply (0 = no power)";

  if (jt.has_value()) {
    switch (*jt) {
      case JointType::Fixed:
        anchor_desc =
            "World-space nail point when Body B is empty (not needed when gluing two bodies "
            "together—they stay locked at their starting positions)";
        break;
      case JointType::Distance:
        anchor_desc =
            "Where the rod/rope attaches on the world or Body B (if Anchor 2 is set, this point "
            "attaches to Body A instead)";
        anchor2_desc =
            "Optional second endpoint on Body B in world space (leave at (0, 0, 0) to attach from "
            "Body A's center to Anchor)";
        lim_panel_desc = "Rope/rod length limits and optional elastic spring bounce";
        break;
      case JointType::Hinge:
        anchor_desc = "Position of the hinge pin / wheel axle center in world space";
        axis_desc =
            "Direction the hinge pin points—the body spins around this axis (in Box2D 2D XY mode, "
            "rotation is always around Z and this vector is ignored)";
        lim_panel_desc = "Allowed forward and backward swing angles of the hinge";
        mot_panel_desc = "Motor to spin the hinge like a fan, wheel, or motorized door";
        mot_mode_desc =
            "Off = free hinge, Velocity = spin at constant speed, Position = turn to a target "
            "angle (can be animated)";
        break;
      case JointType::Slider:
        anchor_desc = "Reference point along the sliding rail in world space";
        axis_desc = "Direction the body slides along (like the track of a drawer or piston)";
        lim_panel_desc = "How far the body can slide forward and backward along Axis";
        mot_panel_desc = "Motor to push or pull the slider like a hydraulic piston";
        mot_mode_desc =
            "Off = free slider, Velocity = push at constant speed, Position = move to a target "
            "distance (can be animated)";
        break;
      case JointType::SwingTwist:
        anchor_desc =
            "Center of the ball joint where the two bodies pivot (e.g. shoulder or chain link)";
        axis_desc =
            "Center direction of the swing cone—also the axis Body A spins/twists around";
        lim_panel_desc = "How wide the joint can swing (cone) and how much it can twist (roll)";
        break;
      case JointType::SixDOF:
        anchor_desc = "Pivot point of the telescoping/swivel axis in world space";
        axis_desc =
            "Axis along which Body A can both slide in/out and spin around (all sideways movement "
            "and tilting are locked)";
        lim_panel_desc = "Sliding distance limits and spinning angle limits along Axis";
        break;
      case JointType::Gear:
        body_b_desc = "Name of the second spinning gear (must be another Dynamic body)";
        anchor_desc = "Axle center of Gear A in world space (pinned to the world automatically)";
        axis_desc = "Spinning axle direction of Gear A";
        anchor2_desc = "Axle center of Gear B in world space (pinned to the world automatically)";
        ratio_desc =
            "Gear ratio (teeth_B / teeth_A): 1 = same speed in opposite directions, 2 = Gear A "
            "spins twice as fast as Gear B";
        mot_panel_desc =
            "Motor that spins Gear A (which automatically drives Gear B through Ratio)";
        mot_mode_desc =
            "Drive motor on Gear A: Off = free spinning, Velocity = constant spin speed, Position "
            "= target angle (can be animated)";
        ang_speed_desc = "Target spinning speed of Gear A (radians per second)";
        ang_target_desc = "Target rotation angle of Gear A from its starting pose";
        ang_torque_desc =
            "Maximum turning strength (torque in N·m) applied to Gear A (0 = no power)";
        break;
      case JointType::Pulley:
        body_b_desc = "Name of the second body hanging on the other end of the pulley rope";
        anchor_desc = "Where the rope ties onto Body A in world space";
        anchor2_desc = "Where the rope ties onto Body B in world space";
        ratio_desc =
            "Pulley leverage ratio: 1 = both sides move equally; 2 = Body A moves twice as far "
            "as Body B with half the pull";
        lim_panel_desc = "Total rope length limits between both sides of the pulley";
        break;
      default:
        break;
    }
  }

  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_output<decl::Bundle>("World"_ustr)
      .bundle_type(rbd_bundles::rbd_world_bundle_type())
      .description(
          "RBD World State Bundle fragment containing this constraint. Combine with Join Bundle "
          "into RBD Solver");

  b.add_input<decl::String>("Body A"_ustr)
      .default_value("Body")
      .description(
          "Name of the first rigid body (matches its body_name attribute from RBD Set Rigid "
          "Body)");
  b.add_input<decl::String>("Body B"_ustr).default_value("").description(body_b_desc);

  b.add_input<decl::Menu>("Type"_ustr)
      .static_items(joint_type_items)
      .default_value(JointType::Hinge)
      .optional_label()
      .description(
          "Constraint joint type controlling how Body A and Body B move relative to each other");

  b.add_input<decl::Vector>("Anchor"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .subtype(PROP_TRANSLATION)
      .description(anchor_desc);

  b.add_input<decl::Vector>("Axis"_ustr)
      .default_value(float3(0.0f, 0.0f, 1.0f))
      .subtype(PROP_XYZ)
      .description(axis_desc)
      .usage_by_menu("Type"_ustr,
                     Array<int>{int(JointType::Hinge),
                                int(JointType::Slider),
                                int(JointType::SwingTwist),
                                int(JointType::SixDOF),
                                int(JointType::Gear)});

  b.add_input<decl::Vector>("Anchor 2"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .subtype(PROP_TRANSLATION)
      .description(anchor2_desc)
      .usage_by_menu("Type"_ustr,
                     Array<int>{int(JointType::Distance),
                                int(JointType::Gear),
                                int(JointType::Pulley)});

  b.add_input<decl::Vector>("Axis 2"_ustr)
      .default_value(float3(0.0f, 0.0f, 1.0f))
      .subtype(PROP_XYZ)
      .description("Spinning axle direction of Gear B (uses Gear A's Axis if left at zero)")
      .usage_by_menu("Type"_ustr, int(JointType::Gear));

  b.add_input<decl::Vector>("Pulley 1"_ustr)
      .default_value(float3(0.0f, 0.0f, 3.0f))
      .subtype(PROP_TRANSLATION)
      .description(
          "World-space position of fixed overhead pulley wheel 1 (place directly above Anchor for "
          "a vertical rope on Body A)")
      .usage_by_menu("Type"_ustr, int(JointType::Pulley));

  b.add_input<decl::Vector>("Pulley 2"_ustr)
      .default_value(float3(0.0f, 0.0f, 3.0f))
      .subtype(PROP_TRANSLATION)
      .description(
          "World-space position of fixed overhead pulley wheel 2 (place directly above Anchor 2 "
          "for a vertical rope on Body B)")
      .usage_by_menu("Type"_ustr, int(JointType::Pulley));

  b.add_input<decl::Float>("Ratio"_ustr)
      .default_value(1.0f)
      .description(ratio_desc)
      .usage_by_menu("Type"_ustr, Array<int>{int(JointType::Gear), int(JointType::Pulley)});

  {
    auto &lim = b.add_panel("Limits & Spring"_ustr)
                    .default_closed(true)
                    .description(lim_panel_desc);

    /* Distance sockets (meters + spring) */
    lim.add_input<decl::Float>("Min Distance"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .description(
            "Shortest allowed length (0 = rope can go slack when Max Distance > 0; if only Min "
            "Distance > 0, keeps a fixed rod length)")
        .usage_by_menu("Type"_ustr, int(JointType::Distance));
    lim.add_input<decl::Float>("Max Distance"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .description(
            "Longest allowed length (0 = lock to the starting distance between both endpoints)")
        .usage_by_menu("Type"_ustr, int(JointType::Distance));
    lim.add_input<decl::Float>("Frequency"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description(
            "Spring bounciness/stiffness in Hz (higher = stiffer spring, e.g. 2–8 Hz). Set to 0 "
            "for a rigid rod or non-stretchy rope")
        .usage_by_menu("Type"_ustr, int(JointType::Distance));
    lim.add_input<decl::Float>("Damping"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description(
            "How quickly the spring stops bouncing (only active when Frequency > 0): 0 = bounces "
            "forever, 0.2–0.5 = gentle bounce, 1.0 = stops smoothly without bouncing")
        .usage_by_menu("Type"_ustr, int(JointType::Distance));

    /* Hinge angle limits (degrees in UI, radians internally) */
    lim.add_input<decl::Float>("Min Angle"_ustr)
        .default_value(0.0f)
        .subtype(PROP_ANGLE)
        .description(
            "How far the hinge can swing backward (negative, e.g. -90°). Same as Max Angle = "
            "spins freely 360°")
        .usage_by_menu("Type"_ustr, int(JointType::Hinge));
    lim.add_input<decl::Float>("Max Angle"_ustr)
        .default_value(0.0f)
        .subtype(PROP_ANGLE)
        .description(
            "How far the hinge can swing forward (positive, e.g. +90°). Same as Min Angle = "
            "spins freely 360°")
        .usage_by_menu("Type"_ustr, int(JointType::Hinge));

    /* Slider & Six DOF linear travel limits (meters) */
    lim.add_input<decl::Float>("Min Slide"_ustr)
        .default_value(0.0f)
        .subtype(PROP_DISTANCE)
        .description(
            "Maximum backward slide distance along Axis (negative or 0). Same as Max Slide = "
            "slides freely")
        .usage_by_menu("Type"_ustr, Array<int>{int(JointType::Slider), int(JointType::SixDOF)});
    lim.add_input<decl::Float>("Max Slide"_ustr)
        .default_value(0.0f)
        .subtype(PROP_DISTANCE)
        .description(
            "Maximum forward slide distance along Axis (positive or 0). Same as Min Slide = "
            "slides freely")
        .usage_by_menu("Type"_ustr, Array<int>{int(JointType::Slider), int(JointType::SixDOF)});

    /* Swing Twist cone limit + Twist limits (degrees in UI) */
    lim.add_input<decl::Float>("Swing Limit"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .subtype(PROP_ANGLE)
        .description(
            "How wide Body A can swing away from Axis (cone half-angle; 0° = free 360° ball "
            "joint)")
        .usage_by_menu("Type"_ustr, int(JointType::SwingTwist));
    lim.add_input<decl::Float>("Twist Min"_ustr)
        .default_value(0.0f)
        .subtype(PROP_ANGLE)
        .description(
            "How far Body A can twist/spin backward around Axis. Same as Twist Max = spins freely")
        .usage_by_menu("Type"_ustr,
                       Array<int>{int(JointType::SwingTwist), int(JointType::SixDOF)});
    lim.add_input<decl::Float>("Twist Max"_ustr)
        .default_value(0.0f)
        .subtype(PROP_ANGLE)
        .description(
            "How far Body A can twist/spin forward around Axis. Same as Twist Min = spins freely")
        .usage_by_menu("Type"_ustr,
                       Array<int>{int(JointType::SwingTwist), int(JointType::SixDOF)});

    /* Pulley rope length limits (meters) */
    lim.add_input<decl::Float>("Min Length"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .description("Shortest allowed total rope length (used when Max Length > 0)")
        .usage_by_menu("Type"_ustr, int(JointType::Pulley));
    lim.add_input<decl::Float>("Max Length"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .description("Longest allowed total rope length (0 = keep the starting rope length)")
        .usage_by_menu("Type"_ustr, int(JointType::Pulley));
  }

  {
    auto &mot = b.add_panel("Motor"_ustr).default_closed(true).description(mot_panel_desc);
    mot.add_input<decl::Menu>("Motor"_ustr)
        .static_items(motor_items)
        .default_value(MotorState::Off)
        .optional_label()
        .description(mot_mode_desc)
        .usage_by_menu("Type"_ustr,
                       Array<int>{int(JointType::Hinge),
                                  int(JointType::Slider),
                                  int(JointType::Gear)});

    /* Angular motor controls (Hinge & Gear) */
    auto &ang_speed = mot.add_input<decl::Float>("Target Speed"_ustr)
                          .default_value(0.0f)
                          .description(ang_speed_desc);
    set_type_and_motor_usage(ang_speed,
                             Array<int>{int(JointType::Hinge), int(JointType::Gear)},
                             Array<int>{int(MotorState::Velocity)});

    auto &ang_target = mot.add_input<decl::Float>("Target Angle"_ustr)
                           .default_value(0.0f)
                           .subtype(PROP_ANGLE)
                           .description(ang_target_desc);
    set_type_and_motor_usage(ang_target,
                             Array<int>{int(JointType::Hinge), int(JointType::Gear)},
                             Array<int>{int(MotorState::Position)});

    auto &ang_torque = mot.add_input<decl::Float>("Max Torque"_ustr)
                           .default_value(0.0f)
                           .min(0.0f)
                           .description(ang_torque_desc);
    set_type_and_motor_usage(ang_torque,
                             Array<int>{int(JointType::Hinge), int(JointType::Gear)},
                             Array<int>{int(MotorState::Velocity), int(MotorState::Position)});

    /* Linear motor controls (Slider) */
    auto &lin_speed = mot.add_input<decl::Float>("Slide Speed"_ustr)
                          .default_value(0.0f)
                          .description("Target sliding speed along Axis (meters per second)");
    set_type_and_motor_usage(
        lin_speed, Array<int>{int(JointType::Slider)}, Array<int>{int(MotorState::Velocity)});

    auto &lin_target = mot.add_input<decl::Float>("Target Offset"_ustr)
                           .default_value(0.0f)
                           .subtype(PROP_DISTANCE)
                           .description(
                               "Target slide position along Axis relative to where it started");
    set_type_and_motor_usage(
        lin_target, Array<int>{int(JointType::Slider)}, Array<int>{int(MotorState::Position)});

    auto &lin_force = mot.add_input<decl::Float>("Max Force"_ustr)
                          .default_value(0.0f)
                          .min(0.0f)
                          .description(
                              "Maximum push/pull strength (force in Newtons) the motor can apply "
                              "(0 = no power)");
    set_type_and_motor_usage(lin_force,
                             Array<int>{int(JointType::Slider)},
                             Array<int>{int(MotorState::Velocity), int(MotorState::Position)});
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
  attributes.lookup_or_add_for_write_span<float3>(attr::pulley1, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float3>(attr::pulley2, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<int>(attr::has_pulley_points, bke::AttrDomain::Point)
      .finish();
  attributes.lookup_or_add_for_write_span<float>(attr::min_limit, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float>(attr::max_limit, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float>(attr::min_limit2, bke::AttrDomain::Point)
      .finish();
  attributes.lookup_or_add_for_write_span<float>(attr::max_limit2, bke::AttrDomain::Point)
      .finish();
  attributes.lookup_or_add_for_write_span<float>(attr::ratio, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float>(attr::frequency, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float>(attr::damping, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<int>(attr::motor_state, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float>(attr::motor_target, bke::AttrDomain::Point)
      .finish();
  attributes.lookup_or_add_for_write_span<float>(attr::motor_force, bke::AttrDomain::Point)
      .finish();
  attributes.lookup_or_add_for_write_span<int>(attr::path_id, bke::AttrDomain::Point).finish();
  attributes.lookup_or_add_for_write_span<float>(attr::wheel_radius, bke::AttrDomain::Point)
      .finish();
  attributes.lookup_or_add_for_write_span<float>(attr::wheel_width, bke::AttrDomain::Point)
      .finish();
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
  const float3 anchor2 = params.extract_input<float3>("Anchor 2"_ustr);
  const float3 axis2 = params.extract_input<float3>("Axis 2"_ustr);
  const float3 pulley1 = params.extract_input<float3>("Pulley 1"_ustr);
  const float3 pulley2 = params.extract_input<float3>("Pulley 2"_ustr);
  const float ratio = params.extract_input<float>("Ratio"_ustr);

  const float min_dist = params.extract_input<float>("Min Distance"_ustr);
  const float max_dist = params.extract_input<float>("Max Distance"_ustr);
  const float frequency = params.extract_input<float>("Frequency"_ustr);
  const float damping = params.extract_input<float>("Damping"_ustr);
  const float min_angle = params.extract_input<float>("Min Angle"_ustr);
  const float max_angle = params.extract_input<float>("Max Angle"_ustr);
  const float min_slide = params.extract_input<float>("Min Slide"_ustr);
  const float max_slide = params.extract_input<float>("Max Slide"_ustr);
  const float swing_limit = params.extract_input<float>("Swing Limit"_ustr);
  const float twist_min = params.extract_input<float>("Twist Min"_ustr);
  const float twist_max = params.extract_input<float>("Twist Max"_ustr);
  const float min_len = params.extract_input<float>("Min Length"_ustr);
  const float max_len = params.extract_input<float>("Max Length"_ustr);

  const MotorState motor = params.extract_input<MotorState>("Motor"_ustr);
  const float target_speed = params.extract_input<float>("Target Speed"_ustr);
  const float target_angle = params.extract_input<float>("Target Angle"_ustr);
  const float max_torque = params.extract_input<float>("Max Torque"_ustr);
  const float slide_speed = params.extract_input<float>("Slide Speed"_ustr);
  const float target_offset = params.extract_input<float>("Target Offset"_ustr);
  const float max_force = params.extract_input<float>("Max Force"_ustr);

  float min_limit = 0.0f;
  float max_limit = 0.0f;
  switch (joint_type) {
    case JointType::Distance:
      min_limit = min_dist;
      max_limit = max_dist;
      break;
    case JointType::Hinge:
      min_limit = min_angle;
      max_limit = max_angle;
      break;
    case JointType::Slider:
    case JointType::SixDOF:
      min_limit = min_slide;
      max_limit = max_slide;
      break;
    case JointType::SwingTwist:
      max_limit = swing_limit;
      break;
    case JointType::Pulley:
      min_limit = min_len;
      max_limit = max_len;
      break;
    default:
      break;
  }

  float motor_target = 0.0f;
  float motor_force = 0.0f;
  if (joint_type == JointType::Slider) {
    motor_target = (motor == MotorState::Position) ? target_offset : slide_speed;
    motor_force = max_force;
  }
  else if (ELEM(joint_type, JointType::Hinge, JointType::Gear)) {
    motor_target = (motor == MotorState::Position) ? target_angle : target_speed;
    motor_force = max_torque;
  }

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
  write_v(attr::axis2, math::length_squared(axis2) > 1e-12f ? axis2 : float3(0.0f, 0.0f, 1.0f));
  write_v(attr::anchor2, anchor2);
  write_v(attr::pulley1, pulley1);
  write_v(attr::pulley2, pulley2);
  write_i(attr::has_pulley_points, (joint_type == JointType::Pulley) ? 1 : 0);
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
  ntype.ui_name = "RBD Set Constraint";
  ntype.ui_description =
      "Connect two rigid bodies (or pin one to the world) with a joint such as a hinge, slider, "
      "rope/spring, gear, pulley, or weld. Combine with Join Bundle into RBD Solver";
  ntype.enum_name_legacy = "JOLT_SET_CONSTRAINT";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(register_jolt_set_constraint)

}  // namespace blender::nodes::node_geo_jolt_set_constraint_cc
