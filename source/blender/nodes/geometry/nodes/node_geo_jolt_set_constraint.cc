/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Append one Jolt/Box RBD constraint (point-cloud record) for RBD Solver.
 *
 * Every constraint type exposes its own dedicated, non-shared sockets (pivot/anchor, axis,
 * limits, springs, ratio, and domain-specific motor menu & parameters) with proper Blender unit
 * subtypes (meters for distances/slides, degrees/radians for angles, world coordinates for pivots
 * and pulley wheels) and hides all sockets belonging to other constraint types automatically.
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
        "limits max stretch like a rope, or bounces like a spring when Spring Frequency > 0")},
    {int(JointType::Hinge),
     "HINGE",
     0,
     N_("Hinge"),
     N_("Like a door hinge, wheel axle, or seesaw: rotates ONLY around a single pin axis at "
        "Hinge Pivot (no sliding or tilting). Supports angle limits and an angular motor")},
    {int(JointType::Slider),
     "SLIDER",
     0,
     N_("Slider"),
     N_("Like a drawer rail or hydraulic piston: slides straight back and forth along Slide Axis "
        "without rotating. Supports travel limits and a linear push/pull motor")},
    {int(JointType::SwingTwist),
     "SWING_TWIST",
     0,
     N_("Swing Twist"),
     N_("Like a shoulder, ragdoll joint, or chain link: swings freely in any direction around "
        "Joint Pivot (cone limit) and spins around Swing Axis (twist limit)")},
    {int(JointType::SixDOF),
     "SIX_DOF",
     0,
     N_("Six DOF"),
     N_("Like a telescoping swivel rail: slides back and forth along Slide & Spin Axis AND spins "
        "around that same axis, while locking sideways movement and tilting")},
    {int(JointType::Gear),
     "GEAR",
     0,
     N_("Gear"),
     N_("Meshes two spinning gears on fixed axles: turning Gear A automatically spins Gear B in "
        "the opposite direction at Gear Ratio (no tooth collision needed)")},
    {int(JointType::Pulley),
     "PULLEY",
     0,
     N_("Pulley"),
     N_("Like an elevator counterweight or block-and-tackle crane: links two bodies by a rope over "
        "two fixed overhead pulley wheels so when one drops, the other is pulled up")},
};

static const EnumPropertyItem angular_motor_items[] = {
    {int(MotorState::Off),
     "OFF",
     0,
     N_("Off"),
     N_("Motor disabled (rotates freely under gravity and collisions)")},
    {int(MotorState::Velocity),
     "ANGULAR_SPEED",
     0,
     N_("Angular Speed"),
     N_("Spin continuously around the rotation axis at a constant target angular speed (rad/s)")},
    {int(MotorState::Position),
     "TARGET_ANGLE",
     0,
     N_("Target Angle"),
     N_("Rotate and hold at a specific target angle around the rotation axis (animatable via "
        "Effectors)")},
};

static const EnumPropertyItem linear_motor_items[] = {
    {int(MotorState::Off),
     "OFF",
     0,
     N_("Off"),
     N_("Motor disabled (slides freely under gravity and collisions)")},
    {int(MotorState::Velocity),
     "SLIDE_SPEED",
     0,
     N_("Slide Speed"),
     N_("Push or pull continuously along Slide Axis at a constant target speed (m/s)")},
    {int(MotorState::Position),
     "TARGET_TRAVEL",
     0,
     N_("Target Travel"),
     N_("Push or pull and hold at a specific slide offset along Slide Axis (animatable via "
        "Effectors)")},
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

static void set_type_and_motor_usage(BaseSocketDeclarationBuilder &sb,
                                     const JointType joint_type,
                                     const UString motor_socket_id,
                                     const Array<int> motor_states)
{
  sb.usage_inference(
      [joint_type, motor_socket_id, motor_states](
          const socket_usage_inference::SocketUsageParams &params) -> std::optional<bool> {
        if (const std::optional<bool> any_out = params.any_output_is_used()) {
          if (!*any_out) {
            return false;
          }
        }
        else {
          return std::nullopt;
        }
        if (!params.menu_input_may_be("Type"_ustr, int(joint_type))) {
          return false;
        }
        for (const int m : motor_states) {
          if (params.menu_input_may_be(motor_socket_id, m)) {
            return true;
          }
        }
        return false;
      });
}

static void node_declare(NodeDeclarationBuilder &b)
{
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
  b.add_input<decl::String>("Body B"_ustr)
      .default_value("")
      .description(
          "Name of the second rigid body to connect to (leave empty to anchor Body A to the "
          "world; required for Gear and Pulley)");

  b.add_input<decl::Menu>("Type"_ustr)
      .static_items(joint_type_items)
      .default_value(JointType::Hinge)
      .optional_label()
      .description(
          "Constraint joint type controlling how Body A and Body B move relative to each other");

  /* -------------------------------------------------------------------- */
  /* 1. FIXED (dedicated sockets) */
  /* -------------------------------------------------------------------- */
  b.add_input<decl::Vector>("Weld Anchor"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .subtype(PROP_TRANSLATION)
      .description(
          "World-space nail point when Body B is empty (not needed when gluing two bodies "
          "together—they stay locked at their starting poses)")
      .usage_by_menu("Type"_ustr, int(JointType::Fixed));

  /* -------------------------------------------------------------------- */
  /* 2. DISTANCE (dedicated sockets) */
  /* -------------------------------------------------------------------- */
  b.add_input<decl::Vector>("Point A"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .subtype(PROP_TRANSLATION)
      .description(
          "World-space attachment point for the rod/rope/spring (attaches to the world or Body B "
          "when Point B is zero; attaches to Body A when Point B is non-zero)")
      .usage_by_menu("Type"_ustr, int(JointType::Distance));

  b.add_input<decl::Vector>("Point B"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .subtype(PROP_TRANSLATION)
      .description(
          "Optional second world-space attachment point on Body B (leave at (0, 0, 0) to connect "
          "Body A's center directly to Point A)")
      .usage_by_menu("Type"_ustr, int(JointType::Distance));

  /* -------------------------------------------------------------------- */
  /* 3. HINGE (dedicated sockets) */
  /* -------------------------------------------------------------------- */
  b.add_input<decl::Vector>("Hinge Pivot"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .subtype(PROP_TRANSLATION)
      .description("World-space position of the hinge pin / rotation axle center")
      .usage_by_menu("Type"_ustr, int(JointType::Hinge));

  b.add_input<decl::Vector>("Hinge Axis"_ustr)
      .default_value(float3(0.0f, 0.0f, 1.0f))
      .subtype(PROP_XYZ)
      .description(
          "Single pin axis the body rotates around—all sliding and tilting in other directions "
          "are locked (in Box2D 2D XY mode, rotation is always around Z and this vector is "
          "ignored)")
      .usage_by_menu("Type"_ustr, int(JointType::Hinge));

  /* -------------------------------------------------------------------- */
  /* 4. SLIDER (dedicated sockets) */
  /* -------------------------------------------------------------------- */
  b.add_input<decl::Vector>("Slide Anchor"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .subtype(PROP_TRANSLATION)
      .description("World-space reference point along the straight sliding rail")
      .usage_by_menu("Type"_ustr, int(JointType::Slider));

  b.add_input<decl::Vector>("Slide Axis"_ustr)
      .default_value(float3(1.0f, 0.0f, 0.0f))
      .subtype(PROP_XYZ)
      .description(
          "Direction of the straight rail along which Body A slides back and forth without "
          "rotating")
      .usage_by_menu("Type"_ustr, int(JointType::Slider));

  /* -------------------------------------------------------------------- */
  /* 5. SWING TWIST (dedicated sockets) */
  /* -------------------------------------------------------------------- */
  b.add_input<decl::Vector>("Joint Pivot"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .subtype(PROP_TRANSLATION)
      .description(
          "World-space center of the ball joint where the two bodies pivot (e.g. shoulder or "
          "chain link)")
      .usage_by_menu("Type"_ustr, int(JointType::SwingTwist));

  b.add_input<decl::Vector>("Swing Axis"_ustr)
      .default_value(float3(0.0f, 0.0f, -1.0f))
      .subtype(PROP_XYZ)
      .description(
          "Center direction of the swing cone—also the axis Body A twists/rolls around")
      .usage_by_menu("Type"_ustr, int(JointType::SwingTwist));

  /* -------------------------------------------------------------------- */
  /* 6. SIX DOF (dedicated sockets) */
  /* -------------------------------------------------------------------- */
  b.add_input<decl::Vector>("Rail Anchor"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .subtype(PROP_TRANSLATION)
      .description("World-space center point of the telescoping/swivel rail")
      .usage_by_menu("Type"_ustr, int(JointType::SixDOF));

  b.add_input<decl::Vector>("Slide & Spin Axis"_ustr)
      .default_value(float3(0.0f, 0.0f, 1.0f))
      .subtype(PROP_XYZ)
      .description(
          "Single axis along which Body A can both slide straight in/out and spin around (the "
          "other 2 translation axes and 2 tilt axes are locked)")
      .usage_by_menu("Type"_ustr, int(JointType::SixDOF));

  /* -------------------------------------------------------------------- */
  /* 7. GEAR (dedicated sockets) */
  /* -------------------------------------------------------------------- */
  b.add_input<decl::Vector>("Gear A Pivot"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .subtype(PROP_TRANSLATION)
      .description("World-space axle center of Gear A (automatically pinned to the world)")
      .usage_by_menu("Type"_ustr, int(JointType::Gear));

  b.add_input<decl::Vector>("Gear A Axis"_ustr)
      .default_value(float3(0.0f, 1.0f, 0.0f))
      .subtype(PROP_XYZ)
      .description("Spinning axle direction of Gear A in world space")
      .usage_by_menu("Type"_ustr, int(JointType::Gear));

  b.add_input<decl::Vector>("Gear B Pivot"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .subtype(PROP_TRANSLATION)
      .description("World-space axle center of Gear B (automatically pinned to the world)")
      .usage_by_menu("Type"_ustr, int(JointType::Gear));

  b.add_input<decl::Vector>("Gear B Axis"_ustr)
      .default_value(float3(0.0f, 1.0f, 0.0f))
      .subtype(PROP_XYZ)
      .description("Spinning axle direction of Gear B (uses Gear A Axis if left at zero)")
      .usage_by_menu("Type"_ustr, int(JointType::Gear));

  b.add_input<decl::Float>("Gear Ratio"_ustr)
      .default_value(1.0f)
      .description(
          "Angular speed ratio (teeth_B / teeth_A): 1.0 = same speed in opposite directions; 0.5 "
          "= Gear B spins 2x faster than Gear A; 2.0 = Gear A spins 2x faster than Gear B")
      .usage_by_menu("Type"_ustr, int(JointType::Gear));

  /* -------------------------------------------------------------------- */
  /* 8. PULLEY (dedicated sockets) */
  /* -------------------------------------------------------------------- */
  b.add_input<decl::Vector>("Rope Anchor A"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .subtype(PROP_TRANSLATION)
      .description("World-space point where the pulley rope ties onto Body A")
      .usage_by_menu("Type"_ustr, int(JointType::Pulley));

  b.add_input<decl::Vector>("Rope Anchor B"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.0f))
      .subtype(PROP_TRANSLATION)
      .description("World-space point where the pulley rope ties onto Body B")
      .usage_by_menu("Type"_ustr, int(JointType::Pulley));

  b.add_input<decl::Vector>("Pulley Wheel 1"_ustr)
      .default_value(float3(0.0f, 0.0f, 3.0f))
      .subtype(PROP_TRANSLATION)
      .description(
          "World-space position of fixed overhead pulley wheel 1 (place directly above Rope "
          "Anchor A for a vertical rope on Body A)")
      .usage_by_menu("Type"_ustr, int(JointType::Pulley));

  b.add_input<decl::Vector>("Pulley Wheel 2"_ustr)
      .default_value(float3(0.0f, 0.0f, 3.0f))
      .subtype(PROP_TRANSLATION)
      .description(
          "World-space position of fixed overhead pulley wheel 2 (place directly above Rope "
          "Anchor B for a vertical rope on Body B)")
      .usage_by_menu("Type"_ustr, int(JointType::Pulley));

  b.add_input<decl::Float>("Pulley Ratio"_ustr)
      .default_value(1.0f)
      .min(0.01f)
      .description(
          "Block-and-tackle mechanical advantage ratio (L1 + Ratio * L2 = constant): 1.0 = simple "
          "fixed pulley (1:1 travel and equal force); 2.0 = 2-strand movable pulley on Body B "
          "(half the pull force on Body A, so Body A travels 2x as far as Body B)")
      .usage_by_menu("Type"_ustr, int(JointType::Pulley));

  /* -------------------------------------------------------------------- */
  /* LIMITS & SPRING PANEL (every constraint type has its own sockets) */
  /* -------------------------------------------------------------------- */
  {
    auto &lim = b.add_panel("Limits & Spring"_ustr)
                    .default_closed(true)
                    .description(
                        "Movement range limits and optional elastic spring settings for the "
                        "active constraint type");

    /* Distance limits & spring */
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
    lim.add_input<decl::Float>("Spring Frequency"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description(
            "Spring stiffness/bounciness in Hz (higher = stiffer spring, e.g. 2–8 Hz). Set to 0 "
            "for a rigid rod or non-stretchy rope")
        .usage_by_menu("Type"_ustr, int(JointType::Distance));
    lim.add_input<decl::Float>("Spring Damping"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description(
            "How quickly the spring stops bouncing (only active when Spring Frequency > 0): 0 = "
            "bounces forever, 0.2–0.5 = gentle bounce, 1.0 = stops smoothly without bouncing")
        .usage_by_menu("Type"_ustr, int(JointType::Distance));

    /* Hinge angle limits */
    lim.add_input<decl::Float>("Hinge Min Angle"_ustr)
        .default_value(0.0f)
        .subtype(PROP_ANGLE)
        .description(
            "How far the hinge can rotate backward around Hinge Axis (negative, e.g. -90°). Equal "
            "to Hinge Max Angle = spins freely 360°")
        .usage_by_menu("Type"_ustr, int(JointType::Hinge));
    lim.add_input<decl::Float>("Hinge Max Angle"_ustr)
        .default_value(0.0f)
        .subtype(PROP_ANGLE)
        .description(
            "How far the hinge can rotate forward around Hinge Axis (positive, e.g. +90°). Equal "
            "to Hinge Min Angle = spins freely 360°")
        .usage_by_menu("Type"_ustr, int(JointType::Hinge));

    /* Slider linear travel limits */
    lim.add_input<decl::Float>("Slider Min Travel"_ustr)
        .default_value(0.0f)
        .subtype(PROP_DISTANCE)
        .description(
            "Maximum backward slide distance along Slide Axis (negative or 0). Equal to Slider "
            "Max Travel = slides freely")
        .usage_by_menu("Type"_ustr, int(JointType::Slider));
    lim.add_input<decl::Float>("Slider Max Travel"_ustr)
        .default_value(0.0f)
        .subtype(PROP_DISTANCE)
        .description(
            "Maximum forward slide distance along Slide Axis (positive or 0). Equal to Slider Min "
            "Travel = slides freely")
        .usage_by_menu("Type"_ustr, int(JointType::Slider));

    /* Swing Twist cone + twist limits */
    lim.add_input<decl::Float>("Swing Cone Angle"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .subtype(PROP_ANGLE)
        .description(
            "Maximum swing cone half-angle away from Swing Axis (0° = unrestricted 360° ball "
            "joint)")
        .usage_by_menu("Type"_ustr, int(JointType::SwingTwist));
    lim.add_input<decl::Float>("Twist Min Angle"_ustr)
        .default_value(0.0f)
        .subtype(PROP_ANGLE)
        .description(
            "Maximum backward twist/roll angle around Swing Axis. Equal to Twist Max Angle = "
            "twists freely")
        .usage_by_menu("Type"_ustr, int(JointType::SwingTwist));
    lim.add_input<decl::Float>("Twist Max Angle"_ustr)
        .default_value(0.0f)
        .subtype(PROP_ANGLE)
        .description(
            "Maximum forward twist/roll angle around Swing Axis. Equal to Twist Min Angle = "
            "twists freely")
        .usage_by_menu("Type"_ustr, int(JointType::SwingTwist));

    /* Six DOF slide + spin limits (separate from Slider and Swing Twist!) */
    lim.add_input<decl::Float>("Slide Min"_ustr)
        .default_value(0.0f)
        .subtype(PROP_DISTANCE)
        .description(
            "Maximum backward slide distance along Slide & Spin Axis (negative or 0). Equal to "
            "Slide Max = slides freely")
        .usage_by_menu("Type"_ustr, int(JointType::SixDOF));
    lim.add_input<decl::Float>("Slide Max"_ustr)
        .default_value(0.0f)
        .subtype(PROP_DISTANCE)
        .description(
            "Maximum forward slide distance along Slide & Spin Axis (positive or 0). Equal to "
            "Slide Min = slides freely")
        .usage_by_menu("Type"_ustr, int(JointType::SixDOF));
    lim.add_input<decl::Float>("Spin Min Angle"_ustr)
        .default_value(0.0f)
        .subtype(PROP_ANGLE)
        .description(
            "Maximum backward rotation angle around Slide & Spin Axis. Equal to Spin Max Angle = "
            "spins freely 360°")
        .usage_by_menu("Type"_ustr, int(JointType::SixDOF));
    lim.add_input<decl::Float>("Spin Max Angle"_ustr)
        .default_value(0.0f)
        .subtype(PROP_ANGLE)
        .description(
            "Maximum forward rotation angle around Slide & Spin Axis. Equal to Spin Min Angle = "
            "spins freely 360°")
        .usage_by_menu("Type"_ustr, int(JointType::SixDOF));

    /* Pulley total rope length limits */
    lim.add_input<decl::Float>("Rope Min Length"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .description("Shortest allowed total rope length (used when Rope Max Length > 0)")
        .usage_by_menu("Type"_ustr, int(JointType::Pulley));
    lim.add_input<decl::Float>("Rope Max Length"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .description("Longest allowed total rope length (0 = keep the starting rope length)")
        .usage_by_menu("Type"_ustr, int(JointType::Pulley));
  }

  /* -------------------------------------------------------------------- */
  /* MOTOR PANEL (dedicated menu & sockets per motorized constraint type) */
  /* -------------------------------------------------------------------- */
  {
    auto &mot = b.add_panel("Motor"_ustr)
                    .default_closed(true)
                    .description(
                        "Motor settings to actively spin a Hinge/Gear or push/pull a Slider");

    /* Hinge Angular Motor */
    mot.add_input<decl::Menu>("Hinge Motor"_ustr)
        .static_items(angular_motor_items)
        .default_value(MotorState::Off)
        .optional_label()
        .description(
            "Hinge drive mode: Off = free swing, Angular Speed = spin continuously around Hinge "
            "Axis, Target Angle = turn and hold at an animated angle")
        .usage_by_menu("Type"_ustr, int(JointType::Hinge));

    auto &h_speed = mot.add_input<decl::Float>("Hinge Target Speed"_ustr)
                        .default_value(0.0f)
                        .description(
                            "Target angular speed around Hinge Axis (radians per second)");
    set_type_and_motor_usage(
        h_speed, JointType::Hinge, "Hinge Motor"_ustr, Array<int>{int(MotorState::Velocity)});

    auto &h_angle = mot.add_input<decl::Float>("Hinge Target Angle"_ustr)
                        .default_value(0.0f)
                        .subtype(PROP_ANGLE)
                        .description(
                            "Target rotation angle around Hinge Axis relative to its starting "
                            "pose");
    set_type_and_motor_usage(
        h_angle, JointType::Hinge, "Hinge Motor"_ustr, Array<int>{int(MotorState::Position)});

    auto &h_torque = mot.add_input<decl::Float>("Hinge Max Torque"_ustr)
                         .default_value(0.0f)
                         .min(0.0f)
                         .description(
                             "Maximum rotational torque (N·m) the hinge motor can apply (0 = no "
                             "power)");
    set_type_and_motor_usage(h_torque,
                             JointType::Hinge,
                             "Hinge Motor"_ustr,
                             Array<int>{int(MotorState::Velocity), int(MotorState::Position)});

    /* Slider Linear Motor */
    mot.add_input<decl::Menu>("Slider Motor"_ustr)
        .static_items(linear_motor_items)
        .default_value(MotorState::Off)
        .optional_label()
        .description(
            "Slider drive mode: Off = free slide, Slide Speed = push/pull at constant linear "
            "speed, Target Travel = move and hold at an animated slide offset")
        .usage_by_menu("Type"_ustr, int(JointType::Slider));

    auto &s_speed = mot.add_input<decl::Float>("Slider Target Speed"_ustr)
                        .default_value(0.0f)
                        .description(
                            "Target linear sliding speed along Slide Axis (meters per second)");
    set_type_and_motor_usage(
        s_speed, JointType::Slider, "Slider Motor"_ustr, Array<int>{int(MotorState::Velocity)});

    auto &s_travel = mot.add_input<decl::Float>("Slider Target Travel"_ustr)
                         .default_value(0.0f)
                         .subtype(PROP_DISTANCE)
                         .description(
                             "Target slide offset along Slide Axis relative to where Body A "
                             "started");
    set_type_and_motor_usage(
        s_travel, JointType::Slider, "Slider Motor"_ustr, Array<int>{int(MotorState::Position)});

    auto &s_force = mot.add_input<decl::Float>("Slider Max Force"_ustr)
                        .default_value(0.0f)
                        .min(0.0f)
                        .description(
                            "Maximum push/pull force (Newtons) the slider motor can apply (0 = no "
                            "power)");
    set_type_and_motor_usage(s_force,
                             JointType::Slider,
                             "Slider Motor"_ustr,
                             Array<int>{int(MotorState::Velocity), int(MotorState::Position)});

    /* Gear Angular Motor (drives Gear A; Gear B follows via Gear Ratio) */
    mot.add_input<decl::Menu>("Gear Motor"_ustr)
        .static_items(angular_motor_items)
        .default_value(MotorState::Off)
        .optional_label()
        .description(
            "Drive mode on Gear A (Gear B follows automatically via Gear Ratio): Off = free, "
            "Angular Speed = constant spin speed, Target Angle = turn to an animated angle")
        .usage_by_menu("Type"_ustr, int(JointType::Gear));

    auto &g_speed = mot.add_input<decl::Float>("Gear Target Speed"_ustr)
                        .default_value(0.0f)
                        .description("Target angular speed of Gear A (radians per second)");
    set_type_and_motor_usage(
        g_speed, JointType::Gear, "Gear Motor"_ustr, Array<int>{int(MotorState::Velocity)});

    auto &g_angle = mot.add_input<decl::Float>("Gear Target Angle"_ustr)
                        .default_value(0.0f)
                        .subtype(PROP_ANGLE)
                        .description(
                            "Target rotation angle of Gear A relative to its starting pose");
    set_type_and_motor_usage(
        g_angle, JointType::Gear, "Gear Motor"_ustr, Array<int>{int(MotorState::Position)});

    auto &g_torque = mot.add_input<decl::Float>("Gear Max Torque"_ustr)
                         .default_value(0.0f)
                         .min(0.0f)
                         .description(
                             "Maximum turning torque (N·m) applied to Gear A (0 = no power)");
    set_type_and_motor_usage(g_torque,
                             JointType::Gear,
                             "Gear Motor"_ustr,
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

  float3 anchor(0.0f, 0.0f, 0.0f);
  float3 axis(0.0f, 0.0f, 1.0f);
  float3 anchor2(0.0f, 0.0f, 0.0f);
  float3 axis2(0.0f, 0.0f, 1.0f);
  float3 pulley1(0.0f, 0.0f, 3.0f);
  float3 pulley2(0.0f, 0.0f, 3.0f);
  float min_limit = 0.0f;
  float max_limit = 0.0f;
  float min_limit2 = 0.0f;
  float max_limit2 = 0.0f;
  float ratio = 1.0f;
  float frequency = 0.0f;
  float damping = 0.0f;
  MotorState motor = MotorState::Off;
  float motor_target = 0.0f;
  float motor_force = 0.0f;

  switch (joint_type) {
    case JointType::Fixed: {
      anchor = params.extract_input<float3>("Weld Anchor"_ustr);
      break;
    }
    case JointType::Distance: {
      anchor = params.extract_input<float3>("Point A"_ustr);
      anchor2 = params.extract_input<float3>("Point B"_ustr);
      min_limit = params.extract_input<float>("Min Distance"_ustr);
      max_limit = params.extract_input<float>("Max Distance"_ustr);
      frequency = params.extract_input<float>("Spring Frequency"_ustr);
      damping = params.extract_input<float>("Spring Damping"_ustr);
      break;
    }
    case JointType::Hinge: {
      anchor = params.extract_input<float3>("Hinge Pivot"_ustr);
      axis = params.extract_input<float3>("Hinge Axis"_ustr);
      min_limit = params.extract_input<float>("Hinge Min Angle"_ustr);
      max_limit = params.extract_input<float>("Hinge Max Angle"_ustr);
      motor = params.extract_input<MotorState>("Hinge Motor"_ustr);
      if (motor == MotorState::Velocity) {
        motor_target = params.extract_input<float>("Hinge Target Speed"_ustr);
        motor_force = params.extract_input<float>("Hinge Max Torque"_ustr);
      }
      else if (motor == MotorState::Position) {
        motor_target = params.extract_input<float>("Hinge Target Angle"_ustr);
        motor_force = params.extract_input<float>("Hinge Max Torque"_ustr);
      }
      break;
    }
    case JointType::Slider: {
      anchor = params.extract_input<float3>("Slide Anchor"_ustr);
      axis = params.extract_input<float3>("Slide Axis"_ustr);
      min_limit = params.extract_input<float>("Slider Min Travel"_ustr);
      max_limit = params.extract_input<float>("Slider Max Travel"_ustr);
      motor = params.extract_input<MotorState>("Slider Motor"_ustr);
      if (motor == MotorState::Velocity) {
        motor_target = params.extract_input<float>("Slider Target Speed"_ustr);
        motor_force = params.extract_input<float>("Slider Max Force"_ustr);
      }
      else if (motor == MotorState::Position) {
        motor_target = params.extract_input<float>("Slider Target Travel"_ustr);
        motor_force = params.extract_input<float>("Slider Max Force"_ustr);
      }
      break;
    }
    case JointType::SwingTwist: {
      anchor = params.extract_input<float3>("Joint Pivot"_ustr);
      axis = params.extract_input<float3>("Swing Axis"_ustr);
      max_limit = params.extract_input<float>("Swing Cone Angle"_ustr);
      min_limit2 = params.extract_input<float>("Twist Min Angle"_ustr);
      max_limit2 = params.extract_input<float>("Twist Max Angle"_ustr);
      break;
    }
    case JointType::SixDOF: {
      anchor = params.extract_input<float3>("Rail Anchor"_ustr);
      axis = params.extract_input<float3>("Slide & Spin Axis"_ustr);
      min_limit = params.extract_input<float>("Slide Min"_ustr);
      max_limit = params.extract_input<float>("Slide Max"_ustr);
      min_limit2 = params.extract_input<float>("Spin Min Angle"_ustr);
      max_limit2 = params.extract_input<float>("Spin Max Angle"_ustr);
      break;
    }
    case JointType::Gear: {
      anchor = params.extract_input<float3>("Gear A Pivot"_ustr);
      axis = params.extract_input<float3>("Gear A Axis"_ustr);
      anchor2 = params.extract_input<float3>("Gear B Pivot"_ustr);
      axis2 = params.extract_input<float3>("Gear B Axis"_ustr);
      ratio = params.extract_input<float>("Gear Ratio"_ustr);
      motor = params.extract_input<MotorState>("Gear Motor"_ustr);
      if (motor == MotorState::Velocity) {
        motor_target = params.extract_input<float>("Gear Target Speed"_ustr);
        motor_force = params.extract_input<float>("Gear Max Torque"_ustr);
      }
      else if (motor == MotorState::Position) {
        motor_target = params.extract_input<float>("Gear Target Angle"_ustr);
        motor_force = params.extract_input<float>("Gear Max Torque"_ustr);
      }
      break;
    }
    case JointType::Pulley: {
      anchor = params.extract_input<float3>("Rope Anchor A"_ustr);
      anchor2 = params.extract_input<float3>("Rope Anchor B"_ustr);
      pulley1 = params.extract_input<float3>("Pulley Wheel 1"_ustr);
      pulley2 = params.extract_input<float3>("Pulley Wheel 2"_ustr);
      ratio = params.extract_input<float>("Pulley Ratio"_ustr);
      min_limit = params.extract_input<float>("Rope Min Length"_ustr);
      max_limit = params.extract_input<float>("Rope Max Length"_ustr);
      break;
    }
    default:
      break;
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
  write_f(attr::min_limit2, min_limit2);
  write_f(attr::max_limit2, max_limit2);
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
